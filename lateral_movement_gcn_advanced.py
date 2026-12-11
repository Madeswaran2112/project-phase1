#!/usr/bin/env python3
"""Real-Time Lateral Movement Detection on NetFlow Telemetry via Graph Learning.

Implements the complete evaluation and detection framework described in:
"Graph Based Learning for Real Time Lateral Movement Detection in Enterprise
Networks Using NetFlow Telemetry".

Upgrades prototype scripts (EdgeLvlGCNClassifier.py, GCNtraining2.py,
RandomForestOnNetflow.py) with:
- Auto-detection of NetFlow v2/v3 CSVs (including zip-stream reading) + synthetic
  enterprise lateral-movement testbed fallback.
- Strict chronological 60/20/20 train/val/test splitting with boundary buffers
  and strictly causal trailing history (zero look-ahead or window self-leakage).
- Vectorized sliding-window directed host-graph construction with collapsed
  log-count weighted adjacency, 11 log-scaled flow edge features, and 14
  behavioural/topological node features (including time-ordered DP chain depth).
- Two-layer GCN encoder with edge-level head [z_u || z_v || x_f], optional
  residual self-feature path, class-weighted CE / focal loss, gradient clipping,
  early stopping on validation malicious F1, and dual validation calibration
  (F1-maximising and alert-budget-based).
- Benchmarks: 10-seed comparisons against Random Forest, XGBoost (or
  HistGradientBoosting fallback), graph-free feature-matched MLP, GAT, and
  E-GraphSAGE with paired Wilcoxon signed-rank tests.
- Studies: component & window ablations, leave-one-attack-type-out (LOAO),
  latency/memory scaling, problem-space adversarial evasion & augmentation,
  drift detection & SOC-verdict retraining, and incident aggregation/explanations.
"""

from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import defaultdict
from dataclasses import asdict, dataclass, field
import io
import ipaddress
import json
import logging
import math
from pathlib import Path
import random
import time
import tracemalloc
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
import warnings
import zipfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    matthews_corrcoef,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Batch, Data
from torch_geometric.nn import GATConv, GCNConv
from torch_geometric.nn.conv.gcn_conv import gcn_norm

try:
    from xgboost import XGBClassifier

    HAS_XGBOOST = True
except ImportError:
    XGBClassifier = None
    HAS_XGBOOST = False


# ==============================================================================
# CONSTANTS & FEATURE DEFINITIONS
# ==============================================================================

ADMIN_PORTS: frozenset[int] = frozenset({22, 135, 445, 3389, 5985, 5986})
SERVER_PORTS: frozenset[int] = frozenset(
    {21, 22, 53, 80, 135, 139, 443, 445, 1433, 3306, 3389, 5432, 5985, 5986, 8080}
)
DC_PORTS: frozenset[int] = frozenset({88, 389, 636, 3268})

EDGE_FEATURE_NAMES: Tuple[str, ...] = (
    "proto_tcp",
    "admin_port",
    "log_duration",
    "log_in_bytes",
    "log_out_bytes",
    "log_in_pkts",
    "log_out_pkts",
    "n_tcp_flags",
    "log_pkt_size",
    "log_rate",
    "is_new_pair",
)

NODE_FEATURE_NAMES: Tuple[str, ...] = (
    "log_in_deg",
    "log_out_deg",
    "log_fanout",
    "log_admin_out",
    "log_bytes_mean",
    "log_bytes_var",
    "fail_ratio",
    "novelty",
    "cold_start",
    "chain_depth",
    "role_ws",
    "role_srv",
    "role_dc",
    "role_ext",
)

LM_EDGE_INDICES: Tuple[int, ...] = (
    EDGE_FEATURE_NAMES.index("admin_port"),
    EDGE_FEATURE_NAMES.index("is_new_pair"),
)
LM_NODE_INDICES: Tuple[int, ...] = (
    NODE_FEATURE_NAMES.index("log_fanout"),
    NODE_FEATURE_NAMES.index("log_admin_out"),
    NODE_FEATURE_NAMES.index("novelty"),
    NODE_FEATURE_NAMES.index("chain_depth"),
)

ROLE_TO_OFFSET: Dict[str, int] = {"ws": 0, "srv": 1, "dc": 2, "ext": 3}

V3_PREFERRED_CSVS: Tuple[str, ...] = (
    "NF-UNSW-NB15-v3.csv",
    "NF-ToN-IoT-v3.csv",
    "NF-CICIDS2018-v3.csv",
    "NF-BoT-IoT-v3.csv",
)


# ==============================================================================
# CONFIGURATION & REPRODUCIBILITY
# ==============================================================================


@dataclass
class PipelineConfig:
    """Centralized configuration for data loading, graph building, training, and studies."""

    csv_path: Optional[str] = None
    nrows: Optional[int] = 50000
    synthetic: bool = False
    output_dir: str = "outputs_lateral_movement"
    external_agg: str = "auto"  # "auto" | "always" | "never"

    window_sec: float = 60.0
    stride_sec: float = 10.0
    train_ratio: float = 0.60
    val_ratio: float = 0.20
    buffer_sec: Optional[float] = None
    max_flows_per_window: int = 8000

    hidden_dim: int = 32
    num_layers: int = 2
    dropout: float = 0.3
    use_residual_self: bool = True
    loss_type: str = "weighted_ce"  # "weighted_ce" | "focal"
    focal_gamma: float = 2.0
    lr: float = 2e-3
    weight_decay: float = 5e-4
    grad_clip: float = 2.0
    epochs: int = 60
    patience: int = 10
    batch_windows: int = 64

    alert_budget_per_hour: float = 10.0
    seed: int = 42
    n_seeds: int = 10
    force_cpu: bool = False

    run_ablations: bool = True
    run_loao: bool = True
    run_scalability: bool = True
    run_adversarial: bool = True
    run_drift: bool = True
    max_scale_nodes: int = 50000
    incident_gap_sec: float = 120.0

    def resolved_buffer_sec(self) -> float:
        return self.window_sec if self.buffer_sec is None else float(self.buffer_sec)


def setup_logging(output_dir: Path) -> logging.Logger:
    """Configure console and file logging."""
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("LateralMovementGCN")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%H:%M:%S")
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    fh = logging.FileHandler(output_dir / "pipeline.log", mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    return logger


def set_global_seed(seed: int) -> None:
    """Fix Python, NumPy, and PyTorch seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(force_cpu: bool = False) -> torch.device:
    """Select CPU by default if forced or unavailable, otherwise GPU."""
    if not force_cpu and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# ==============================================================================
# DATA AUTO-DETECTION, LOADING, & SYNTHETIC ENTERPRISE TESTBED
# ==============================================================================


def discover_netflow_source(
    cfg: PipelineConfig, logger: logging.Logger
) -> Tuple[str, Optional[str], Optional[str]]:
    """Auto-detect an extracted NetFlow CSV, a zipped CSV, or fall back to synthetic.

    Returns (mode, primary_path, zip_member), where mode is 'csv', 'zip', or 'synthetic'.
    """
    if cfg.synthetic:
        logger.info("Synthetic enterprise testbed explicitly requested.")
        return "synthetic", None, None

    if cfg.csv_path:
        if "::" in cfg.csv_path:
            zpath, member = cfg.csv_path.split("::", 1)
            return "zip", str(Path(zpath).resolve()), member
        p = Path(cfg.csv_path)
        if p.suffix.lower() == ".zip":
            with zipfile.ZipFile(p, "r") as zf:
                members = [m for m in zf.namelist() if m.lower().endswith(".csv") and "features" not in m.lower()]
                if not members:
                    raise FileNotFoundError(f"No data CSV found inside zip archive: {p}")
                chosen = next((pref for pref in V3_PREFERRED_CSVS if pref in members), members[0])
                return "zip", str(p.resolve()), chosen
        if not p.exists():
            raise FileNotFoundError(f"Specified CSV not found: {p}")
        return "csv", str(p.resolve()), None

    script_dir = Path(__file__).resolve().parent
    search_roots = []
    for cand in (
        Path.cwd(),
        script_dir,
        Path.cwd() / "dataset",
        script_dir / "dataset",
        script_dir.parent / "dataset",
        script_dir.parent,
    ):
        rcand = cand.resolve()
        if rcand.exists() and rcand not in search_roots:
            search_roots.append(rcand)

    # 1) Look for extracted NetFlow CSVs (skipping Feature schema & output files)
    ignore_tokens = ("features", "model_comparison", "ablation", "loao", "scalability", "adversarial", "drift", "predictions")
    csv_candidates: List[Path] = []
    for root in search_roots:
        for f in sorted(root.rglob("*.csv")):
            lower = f.name.lower()
            if any(tok in lower for tok in ignore_tokens):
                continue
            if "outputs_" in str(f):
                continue
            csv_candidates.append(f)

    if csv_candidates:
        # Prefer v3 files with timestamps if present
        for pref in V3_PREFERRED_CSVS:
            for c in csv_candidates:
                if c.name == pref:
                    logger.info("Auto-detected NetFlow CSV: %s", c)
                    return "csv", str(c), None
        logger.info("Auto-detected NetFlow CSV: %s", csv_candidates[0])
        return "csv", str(csv_candidates[0]), None

    # 2) Look inside *.zip files (e.g., dataset/dataset1.zip) without extracting 3 GB to disk
    zip_candidates: List[Path] = []
    for root in search_roots:
        for zf_path in sorted(root.glob("*.zip")):
            if zf_path not in zip_candidates:
                zip_candidates.append(zf_path)

    zip_entries: List[Tuple[Path, str]] = []
    for zpath in zip_candidates:
        try:
            with zipfile.ZipFile(zpath, "r") as zf:
                for member in zf.namelist():
                    if member.lower().endswith(".csv") and "features" not in member.lower():
                        zip_entries.append((zpath, member))
        except zipfile.BadZipFile:
            continue

    if zip_entries:
        for pref in V3_PREFERRED_CSVS:
            for zpath, member in zip_entries:
                if Path(member).name == pref:
                    logger.info("Auto-detected NetFlow CSV inside archive: %s::%s", zpath, member)
                    return "zip", str(zpath), member
        zpath, member = zip_entries[0]
        logger.info("Auto-detected NetFlow CSV inside archive: %s::%s", zpath, member)
        return "zip", str(zpath), member

    logger.warning("No NetFlow CSV or zip archive found; falling back to synthetic enterprise testbed.")
    return "synthetic", None, None


def _pick_column(col_map: Dict[str, str], candidates: Sequence[str], default: Optional[str] = None) -> Optional[str]:
    for cand in candidates:
        if cand.lower() in col_map:
            return col_map[cand.lower()]
    return default


def _parse_tcp_flags_series(df: pd.DataFrame, col_map: Dict[str, str]) -> np.ndarray:
    """Extract numeric bitmask TCP flags or synthesize from boolean flag columns."""
    tcp_col = _pick_column(col_map, ("TCP_FLAGS", "tcp_flags", "FLAGS"))
    if tcp_col is not None:
        raw = pd.to_numeric(df[tcp_col], errors="coerce").fillna(0).astype(np.int64).values
        return np.clip(raw, 0, 255)

    # CICFlowMeter fallback (FIN, SYN, RST, PSH, ACK, URG)
    flag_bits = (
        (("FIN Flag Cnt", "fin_flag_cnt"), 1),
        (("SYN Flag Cnt", "syn_flag_cnt"), 2),
        (("RST Flag Cnt", "rst_flag_cnt"), 4),
        (("PSH Flag Cnt", "psh_flag_cnt"), 8),
        (("ACK Flag Cnt", "ack_flag_cnt"), 16),
        (("URG Flag Cnt", "urg_flag_cnt"), 32),
    )
    mask = np.zeros(len(df), dtype=np.int64)
    for names, bit in flag_bits:
        col = _pick_column(col_map, names)
        if col is not None:
            vals = pd.to_numeric(df[col], errors="coerce").fillna(0).values > 0
            mask |= np.where(vals, bit, 0)
    return mask


def generate_synthetic_enterprise_netflow(
    seed: int = 42, duration_sec: float = 21600.0
) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """Generate controlled synthetic enterprise NetFlow telemetry (Topology A, 5 attack scenarios).

    Mirrors Section 7.1 / Table 8 of the manuscript:
    - 18 internal hosts (12 workstations, 1 admin WS, 2 file servers, 2 DB servers, 1 web server, 1 DC)
    - Benign traffic + 5 scripted lateral movement scenarios (S1..S5)
    Returns (normalized_df, role_map).
    """
    rng = np.random.default_rng(seed)
    ws_hosts = [f"10.0.1.{i}" for i in range(10, 22)]  # 12 workstations (index 0 = admin ws)
    admin_ws = ws_hosts[0]
    file_srvs = ["10.0.2.10", "10.0.2.11"]
    db_srvs = ["10.0.2.20", "10.0.2.21"]
    web_srv = ["10.0.2.30"]
    dc_host = "10.0.2.5"
    ext_peers = [f"198.51.100.{i}" for i in range(1, 25)]

    role_map: Dict[str, str] = {}
    for h in ws_hosts:
        role_map[h] = "ws"
    for h in file_srvs + db_srvs + web_srv:
        role_map[h] = "srv"
    role_map[dc_host] = "dc"
    for h in ext_peers:
        role_map[h] = "ext"

    rows: List[Tuple[float, str, str, int, int, float, float, float, float, float, int, int, str]] = []

    def add_flow(
        t: float,
        src: str,
        dst: str,
        port: int,
        proto: int,
        dur: float,
        in_b: float,
        out_b: float,
        in_p: float,
        out_p: float,
        flags: int,
        label: int,
        attack: str,
    ) -> None:
        rows.append(
            (
                float(max(0.0, min(t, duration_sec - 0.1))),
                src,
                dst,
                int(port),
                int(proto),
                float(max(0.01, dur)),
                float(max(0.0, in_b)),
                float(max(0.0, out_b)),
                float(max(1.0, in_p)),
                float(max(0.0, out_p)),
                int(flags),
                int(label),
                attack,
            )
        )

    # 1. Benign background (~7,200 flows over 6h)
    n_benign = 7200
    benign_times = rng.uniform(0.0, duration_sec, size=n_benign)
    for t in benign_times:
        r = rng.random()
        if r < 0.42:
            # Workstation -> external web (HTTPS/HTTP)
            src = ws_hosts[int(rng.integers(0, len(ws_hosts)))]
            dst = ext_peers[int(rng.integers(0, len(ext_peers)))]
            add_flow(
                t, src, dst, 443 if rng.random() < 0.8 else 80, 6,
                rng.exponential(1.2), rng.lognormal(7.2, 1.0), rng.lognormal(8.4, 1.1),
                rng.integers(3, 18), rng.integers(3, 25), 27, 0, "Benign"
            )
        elif r < 0.68:
            # Workstation -> file server (SMB)
            src = ws_hosts[int(rng.integers(0, len(ws_hosts)))]
            dst = file_srvs[int(rng.integers(0, len(file_srvs)))]
            add_flow(
                t, src, dst, 445, 6,
                rng.exponential(2.0), rng.lognormal(7.6, 1.1), rng.lognormal(8.6, 1.2),
                rng.integers(4, 30), rng.integers(4, 35), 24, 0, "Benign"
            )
        elif r < 0.82:
            # Web server -> DB server
            dst = db_srvs[int(rng.integers(0, len(db_srvs)))]
            add_flow(
                t, web_srv[0], dst, 1433, 6,
                rng.exponential(0.5), rng.lognormal(6.8, 0.8), rng.lognormal(7.5, 0.9),
                rng.integers(2, 12), rng.integers(2, 14), 24, 0, "Benign"
            )
        elif r < 0.92:
            # Routine DC <-> workstations & servers (Kerberos/DNS/scheduled admin)
            peer = (ws_hosts + file_srvs + db_srvs)[int(rng.integers(0, len(ws_hosts) + 4))]
            if rng.random() < 0.7:
                add_flow(t, peer, dc_host, 88, 6, 0.25, 950.0, 1400.0, 4.0, 5.0, 27, 0, "Benign")
            else:
                add_flow(t, dc_host, peer, 445, 6, 0.8, 1200.0, 900.0, 6.0, 5.0, 24, 0, "Benign")
        elif r < 0.97:
            # Legitimate interactive admin & helpdesk RDP + jump host
            if rng.random() < 0.65:
                tgt = (file_srvs + db_srvs + web_srv)[int(rng.integers(0, 5))]
                port = int(rng.choice([22, 3389, 5985]))
                add_flow(
                    t, admin_ws, tgt, port, 6,
                    rng.uniform(1.0, 12.0), rng.lognormal(7.5, 0.9), rng.lognormal(7.8, 0.9),
                    rng.integers(6, 40), rng.integers(5, 35), 27, 0, "Benign"
                )
            else:
                # Helpdesk RDP between workstations
                s_idx, d_idx = rng.choice(len(ws_hosts), size=2, replace=False)
                add_flow(
                    t, ws_hosts[s_idx], ws_hosts[d_idx], 3389, 6,
                    rng.uniform(2.0, 18.0), rng.lognormal(7.4, 0.8), rng.lognormal(8.0, 0.8),
                    rng.integers(8, 35), rng.integers(8, 35), 24, 0, "Benign"
                )
        else:
            # External inbound background scanning noise (with occasional RST/short failures)
            src = ext_peers[int(rng.integers(0, len(ext_peers)))]
            dst = web_srv[0] if rng.random() < 0.7 else ws_hosts[int(rng.integers(1, len(ws_hosts)))]
            add_flow(t, src, dst, int(rng.choice([22, 80, 443, 3389])), 6, 0.08, 120.0, 0.0, 2.0, 0.0, 6, 0, "Benign")

    # 2. Interleaved Lateral Movement Scenarios across train (0-60%), val (60-80%), test (80-100%)
    split_windows = [
        (300.0, duration_sec * 0.58),
        (duration_sec * 0.62, duration_sec * 0.78),
        (duration_sec * 0.81, duration_sec * 0.98),
    ]
    scenario_counts = [(6, 6, 4, 4, 4), (2, 2, 2, 2, 2), (2, 2, 2, 2, 2)]

    for (t_lo, t_hi), (n1, n2, n3, n4, n5) in zip(split_windows, scenario_counts):
        # S1: Single-hop SMB/PsExec client -> server
        for _ in range(n1):
            t0 = rng.uniform(t_lo, t_hi - 30)
            ws = ws_hosts[int(rng.integers(1, len(ws_hosts)))]
            srv = (file_srvs + db_srvs)[int(rng.integers(0, 4))]
            for k in range(3):
                add_flow(t0 + k * 2.5, ws, srv, 445, 6, rng.uniform(0.3, 2.5), rng.uniform(1200, 9000), rng.uniform(800, 6000), rng.integers(6, 20), rng.integers(5, 18), 27, 1, "S1_SMB_SingleHop")

        # S2: Multi-hop chain WS -> intermediate host -> server -> DC
        for _ in range(n2):
            t0 = rng.uniform(t_lo, t_hi - 50)
            w1, w2 = rng.choice(ws_hosts[1:], size=2, replace=False)
            srv = file_srvs[int(rng.integers(0, len(file_srvs)))]
            add_flow(t0, w1, w2, 445, 6, 0.9, 2400.0, 1800.0, 10, 9, 27, 1, "S2_MultiHop_Chain")
            add_flow(t0 + 6.0, w2, srv, 135, 6, 0.4, 1600.0, 1100.0, 8, 6, 27, 1, "S2_MultiHop_Chain")
            add_flow(t0 + 14.0, srv, dc_host, 445, 6, 1.3, 3800.0, 2900.0, 14, 12, 27, 1, "S2_MultiHop_Chain")

        # S3: Credential-reuse spread across clients (RDP/WinRM)
        for _ in range(n3):
            t0 = rng.uniform(t_lo, t_hi - 40)
            foothold = ws_hosts[int(rng.integers(1, len(ws_hosts)))]
            targets = rng.choice([h for h in ws_hosts[1:] if h != foothold], size=3, replace=False)
            for idx, tgt in enumerate(targets):
                port = 3389 if idx % 2 == 0 else 5985
                add_flow(t0 + idx * 4.5, foothold, tgt, port, 6, rng.uniform(0.8, 3.5), 2200.0, 2600.0, 11, 12, 27, 1, "S3_CredReuse_Spread")

        # S4: Low-and-slow pivoting (gaps 180-320s)
        for _ in range(n4):
            t0 = rng.uniform(t_lo, t_hi - 450)
            w1 = ws_hosts[int(rng.integers(1, len(ws_hosts)))]
            srv = db_srvs[int(rng.integers(0, len(db_srvs)))]
            add_flow(t0, w1, srv, 22, 6, 2.2, 3100.0, 2400.0, 12, 10, 27, 1, "S4_LowAndSlow")
            add_flow(t0 + rng.uniform(180, 260), srv, dc_host, 3389, 6, 1.8, 2800.0, 2100.0, 11, 9, 27, 1, "S4_LowAndSlow")

        # S5: Fan-out probe + selected hops (leaves failed probes + successful hop)
        for _ in range(n5):
            t0 = rng.uniform(t_lo, t_hi - 40)
            foothold = ws_hosts[int(rng.integers(1, len(ws_hosts)))]
            scan_targets = rng.choice([h for h in ws_hosts[1:] if h != foothold], size=4, replace=False)
            for idx, tgt in enumerate(scan_targets):
                flags = 4 if idx < 2 else 27
                dur = 0.05 if idx < 2 else 1.4
                add_flow(t0 + idx * 1.5, foothold, tgt, 445, 6, dur, 180.0 if idx < 2 else 2900.0, 0.0 if idx < 2 else 2100.0, 2 if idx < 2 else 12, 0 if idx < 2 else 10, flags, 1, "S5_FanOut_Scan")

    df = pd.DataFrame(
        rows,
        columns=[
            "timestamp_s",
            "src_ip",
            "dst_ip",
            "dst_port",
            "protocol",
            "duration_s",
            "in_bytes",
            "out_bytes",
            "in_pkts",
            "out_pkts",
            "tcp_flags",
            "label",
            "attack_type",
        ],
    )
    df = df.sort_values("timestamp_s").reset_index(drop=True)
    return df, role_map


def load_and_normalize_netflow(
    mode: str,
    primary_path: Optional[str],
    zip_member: Optional[str],
    cfg: PipelineConfig,
    logger: logging.Logger,
) -> Tuple[pd.DataFrame, Optional[Dict[str, str]]]:
    """Load NetFlow records and normalize to canonical schema sorted chronologically."""
    if mode == "synthetic":
        df_syn, role_map = generate_synthetic_enterprise_netflow(seed=cfg.seed)
        logger.info(
            "Generated synthetic enterprise NetFlow: %d flows (%d malicious, %.2f%%)",
            len(df_syn),
            int(df_syn["label"].sum()),
            100.0 * df_syn["label"].mean(),
        )
        return df_syn, role_map

    nrows = None if (cfg.nrows is None or cfg.nrows <= 0) else int(cfg.nrows)
    if mode == "csv":
        assert primary_path is not None
        raw = pd.read_csv(primary_path, nrows=nrows, low_memory=False)
    elif mode == "zip":
        assert primary_path is not None and zip_member is not None
        with zipfile.ZipFile(primary_path, "r") as zf:
            with zf.open(zip_member) as f:
                raw = pd.read_csv(f, nrows=nrows, low_memory=False)
    else:
        raise ValueError(f"Unsupported data mode: {mode}")

    # Strip whitespace in column names and drop repeated header rows if present
    raw.columns = [str(c).strip() for c in raw.columns]
    col_map: Dict[str, str] = {c.lower(): c for c in raw.columns}

    src_col = _pick_column(col_map, ("IPV4_SRC_ADDR", "Src IP", "src_ip", "source_ip"), raw.columns[0])
    dst_col = _pick_column(col_map, ("IPV4_DST_ADDR", "Dst IP", "dst_ip", "dest_ip"), raw.columns[1])
    port_col = _pick_column(col_map, ("L4_DST_PORT", "Dst Port", "dst_port", "port"))
    proto_col = _pick_column(col_map, ("PROTOCOL", "Protocol", "protocol"))
    in_b_col = _pick_column(col_map, ("IN_BYTES", "TotLen Fwd Pkts", "in_bytes", "bytes"))
    out_b_col = _pick_column(col_map, ("OUT_BYTES", "TotLen Bwd Pkts", "out_bytes"))
    in_p_col = _pick_column(col_map, ("IN_PKTS", "Tot Fwd Pkts", "in_pkts", "packets"))
    out_p_col = _pick_column(col_map, ("OUT_PKTS", "Tot Bwd Pkts", "out_pkts"))

    dur_ms_col = _pick_column(col_map, ("FLOW_DURATION_MILLISECONDS", "flow_duration_ms"))
    dur_us_col = _pick_column(col_map, ("Flow Duration", "flow_duration"))
    dur_s_col = _pick_column(col_map, ("duration_s", "duration"))

    ts_ms_col = _pick_column(col_map, ("FLOW_START_MILLISECONDS", "flow_start_ms"))
    ts_str_col = _pick_column(col_map, ("Timestamp", "timestamp", "StartTime", "stime"))

    label_col = _pick_column(col_map, ("Label", "label", "class"), raw.columns[-1])
    attack_col = _pick_column(col_map, ("Attack", "attack_cat", "Attack_type"))

    # Remove malformed repeated header rows if any
    if src_col in raw.columns:
        raw = raw[raw[src_col].astype(str) != src_col].copy()

    n = len(raw)
    if n == 0:
        raise ValueError("Loaded dataset has 0 valid rows.")

    # Resolve timestamps
    if ts_ms_col is not None:
        ts_vals = pd.to_numeric(raw[ts_ms_col], errors="coerce").values / 1000.0
    elif ts_str_col is not None:
        dt = pd.to_datetime(raw[ts_str_col], errors="coerce", dayfirst=True)
        ts_vals = (dt.astype("int64") / 1e9).values
        ts_vals[dt.isna().values] = np.nan
    else:
        logger.warning(
            "No timestamp column found (e.g., NetFlow v2 schema). "
            "Synthesizing uniform 10-ms sequential timestamps for chronological windowing."
        )
        ts_vals = np.arange(n, dtype=np.float64) * 0.01

    if np.isnan(ts_vals).any():
        valid_mask = ~np.isnan(ts_vals)
        if not valid_mask.any():
            ts_vals = np.arange(n, dtype=np.float64) * 0.01
        else:
            raw = raw.loc[valid_mask].copy()
            ts_vals = ts_vals[valid_mask]
            n = len(raw)

    ts_vals = ts_vals - float(np.min(ts_vals))

    # Resolve duration in seconds
    if dur_ms_col is not None:
        dur_s = pd.to_numeric(raw[dur_ms_col], errors="coerce").fillna(0.0).values / 1000.0
    elif dur_us_col is not None:
        dur_s = pd.to_numeric(raw[dur_us_col], errors="coerce").fillna(0.0).values / 1e6
    elif dur_s_col is not None:
        dur_s = pd.to_numeric(raw[dur_s_col], errors="coerce").fillna(0.0).values
    else:
        dur_s = np.full(n, 0.1, dtype=np.float64)
    # Guard uint32 overflow artefacts seen in some NetFlow exports (e.g., ~4,294,967 ms)
    dur_s = np.where((dur_s < 0) | (dur_s > 86400.0) | (~np.isfinite(dur_s)), 0.0, dur_s)

    def _num(col_name: Optional[str], fill: float = 0.0) -> np.ndarray:
        if col_name is None:
            return np.full(n, fill, dtype=np.float64)
        vals = pd.to_numeric(raw[col_name], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(fill).values
        return np.clip(vals.astype(np.float64), 0.0, 1e12)

    # Labels & attack categories
    raw_lbl = raw[label_col]
    lbl_num = pd.to_numeric(raw_lbl, errors="coerce")
    if lbl_num.notna().all():
        y_bin = (lbl_num.values > 0).astype(np.int64)
    else:
        y_bin = (~raw_lbl.astype(str).str.strip().str.lower().isin({"benign", "normal", "0", "0.0"})).astype(np.int64).values

    if attack_col is not None:
        attack_cats = raw[attack_col].astype(str).str.strip().values
        attack_cats = np.where((y_bin == 0) | (attack_cats == "") | (attack_cats == "nan"), "Benign", attack_cats)
    elif lbl_num.isna().any():
        attack_cats = raw_lbl.astype(str).str.strip().values
        attack_cats = np.where(y_bin == 0, "Benign", attack_cats)
    else:
        attack_cats = np.where(y_bin == 1, "Attack", "Benign")

    df = pd.DataFrame(
        {
            "timestamp_s": ts_vals.astype(np.float64),
            "src_ip": raw[src_col].astype(str).str.strip().values,
            "dst_ip": raw[dst_col].astype(str).str.strip().values,
            "dst_port": _num(port_col, 0.0).astype(np.int64),
            "protocol": _num(proto_col, 6.0).astype(np.int64),
            "duration_s": dur_s.astype(np.float64),
            "in_bytes": _num(in_b_col, 0.0),
            "out_bytes": _num(out_b_col, 0.0),
            "in_pkts": np.maximum(_num(in_p_col, 1.0), 0.0),
            "out_pkts": _num(out_p_col, 0.0),
            "tcp_flags": _parse_tcp_flags_series(raw, col_map),
            "label": y_bin,
            "attack_type": attack_cats,
        }
    )

    df = df.sort_values("timestamp_s", kind="mergesort").reset_index(drop=True)
    logger.info(
        "Loaded %d flows | span=%.1fs (%.2fh) | unique_src=%d | unique_dst=%d | malicious=%d (%.2f%%)",
        len(df),
        float(df["timestamp_s"].max()),
        float(df["timestamp_s"].max()) / 3600.0,
        df["src_ip"].nunique(),
        df["dst_ip"].nunique(),
        int(df["label"].sum()),
        100.0 * float(df["label"].mean()),
    )
    return df, None


# ==============================================================================
# LEAKAGE-FREE ROLE INFERENCE, EXTERNAL AGGREGATION, & SLIDING-WINDOW GRAPHS
# ==============================================================================


class WindowGraphData(Data):
    """PyG Data holding both collapsed message-passing graph and flow edges."""

    def __inc__(self, key: str, value: Any, *args: Any, **kwargs: Any) -> Any:
        if key in ("edge_index", "flow_edge_index"):
            return self.num_nodes
        return super().__inc__(key, value, *args, **kwargs)


@dataclass
class WindowSnapshot:
    """Self-contained snapshot for a single sliding window."""

    data: WindowGraphData
    w_start: float
    w_end: float
    split: str
    flow_indices: np.ndarray
    attack_types: np.ndarray
    local_ips: List[str]
    raw_edge_features: np.ndarray
    raw_node_features: np.ndarray


_RFC1918_NETS: Tuple[ipaddress.IPv4Network, ...] = (
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
)


def _is_rfc1918(ip_str: str) -> bool:
    try:
        addr = ipaddress.ip_address(ip_str)
        return isinstance(addr, ipaddress.IPv4Address) and any(addr in net for net in _RFC1918_NETS)
    except ValueError:
        return False


def apply_external_aggregation(
    df: pd.DataFrame, mode: str, logger: logging.Logger
) -> Tuple[pd.DataFrame, set[str]]:
    """Optionally collapse external non-private peers into EXT_IN / EXT_OUT aggregate nodes."""
    all_ips = pd.unique(np.concatenate([df["src_ip"].values, df["dst_ip"].values]))
    private_flags = {ip: _is_rfc1918(ip) for ip in all_ips}
    n_priv = sum(private_flags.values())
    n_ext = len(all_ips) - n_priv

    if mode == "never":
        do_agg = False
    elif mode == "always":
        do_agg = n_ext > 0
    else:  # auto: collapse only when RFC1918 hosts exist AND external IP space is large
        do_agg = (n_priv >= 3) and (n_ext > 50)

    if not do_agg:
        logger.info("External node aggregation: OFF (unique hosts=%d, private=%d)", len(all_ips), n_priv)
        return df, set()

    df_out = df.copy()
    src_priv = df_out["src_ip"].map(private_flags).values
    dst_priv = df_out["dst_ip"].map(private_flags).values
    df_out["src_ip"] = np.where(src_priv, df_out["src_ip"].values, "EXT_IN")
    df_out["dst_ip"] = np.where(dst_priv, df_out["dst_ip"].values, "EXT_OUT")
    logger.info("External node aggregation: ON (%d external IPs -> EXT_IN/EXT_OUT)", n_ext)
    return df_out, {"EXT_IN", "EXT_OUT"}


def compute_chronological_boundaries(
    timestamps: np.ndarray,
    train_ratio: float,
    val_ratio: float,
    buffer_sec: float,
) -> Tuple[float, float, float]:
    """Compute leakage-free chronological split boundaries from flow-timestamp quantiles."""
    n = len(timestamps)
    t_max = float(timestamps[-1])
    t_train_end = float(timestamps[min(n - 1, max(1, int(train_ratio * n)))])
    t_val_end = float(timestamps[min(n - 1, max(2, int((train_ratio + val_ratio) * n)))])

    # Fallback if timestamps collapse onto few discrete points
    if t_val_end - t_train_end <= 2.0 * buffer_sec:
        t_train_end = t_max * train_ratio
        t_val_end = t_max * (train_ratio + val_ratio)

    return t_train_end, t_val_end, t_max


def infer_host_roles_from_train(
    df_train: pd.DataFrame,
    ext_nodes: set[str],
    explicit_roles: Optional[Dict[str, str]] = None,
) -> Dict[str, str]:
    """Infer host roles strictly from training-period traffic (no future leakage)."""
    if explicit_roles is not None:
        return dict(explicit_roles)

    roles: Dict[str, str] = {ext: "ext" for ext in ext_nodes}
    in_counts: Dict[str, int] = defaultdict(int)
    out_counts: Dict[str, int] = defaultdict(int)
    dc_hits: Dict[str, int] = defaultdict(int)
    srv_hits: Dict[str, int] = defaultdict(int)

    for s, d, p in zip(
        df_train["src_ip"].values,
        df_train["dst_ip"].values,
        df_train["dst_port"].values,
    ):
        out_counts[s] += 1
        in_counts[d] += 1
        pi = int(p)
        if pi in DC_PORTS:
            dc_hits[d] += 1
        if pi in SERVER_PORTS:
            srv_hits[d] += 1

    all_train_hosts = set(in_counts.keys()) | set(out_counts.keys())
    for h in all_train_hosts:
        if h in roles:
            continue
        if dc_hits[h] >= 3 and in_counts[h] >= out_counts[h]:
            roles[h] = "dc"
        elif (srv_hits[h] >= 5 and in_counts[h] > out_counts[h] * 0.8) or (in_counts[h] > 2.0 * max(1, out_counts[h])):
            roles[h] = "srv"
        else:
            roles[h] = "ws"
    return roles


def _popcount_u8(arr: np.ndarray) -> np.ndarray:
    """Vectorized bit-count for 8-bit TCP flags."""
    lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.float32)
    return lut[np.clip(arr.astype(np.int64), 0, 255)]


def build_sliding_window_snapshots(
    df: pd.DataFrame,
    cfg: PipelineConfig,
    role_map: Dict[str, str],
    ext_nodes: set[str],
    t_train_end: float,
    t_val_end: float,
    t_max: float,
    logger: logging.Logger,
    max_windows_per_split: Optional[int] = None,
) -> Dict[str, List[WindowSnapshot]]:
    """Build strictly causal overlapping sliding-window directed host graphs.

    No iterrows() loops; history statistics (is_new_pair, novelty, cold_start)
    are computed strictly from timestamps < window_start so overlapping copies of
    the same flow never pollute its own history.
    """
    ts = df["timestamp_s"].values.astype(np.float64)
    src_strs = df["src_ip"].values
    dst_strs = df["dst_ip"].values
    dst_port = df["dst_port"].values.astype(np.int64)
    proto = df["protocol"].values.astype(np.int64)
    dur_s = df["duration_s"].values.astype(np.float64)
    in_b = df["in_bytes"].values.astype(np.float64)
    out_b = df["out_bytes"].values.astype(np.float64)
    in_p = df["in_pkts"].values.astype(np.float64)
    out_p = df["out_pkts"].values.astype(np.float64)
    tcp_flags = df["tcp_flags"].values.astype(np.int64)
    labels = df["label"].values.astype(np.int64)
    attacks = df["attack_type"].values

    # Global host integer mapping
    unique_hosts = pd.unique(np.concatenate([src_strs, dst_strs]))
    host_to_gid: Dict[str, int] = {h: i for i, h in enumerate(unique_hosts)}
    src_gid = np.fromiter((host_to_gid[h] for h in src_strs), dtype=np.int64, count=len(df))
    dst_gid = np.fromiter((host_to_gid[h] for h in dst_strs), dtype=np.int64, count=len(df))
    n_global_hosts = len(unique_hosts)

    # Precompute role one-hot matrix per global host (4 cols: ws, srv, dc, ext)
    host_roles_mat = np.zeros((n_global_hosts, 4), dtype=np.float32)
    for h, gid in host_to_gid.items():
        if h in ext_nodes or not _is_rfc1918(h) and h in role_map and role_map[h] == "ext":
            r = "ext"
        else:
            r = role_map.get(h, "ws")
        host_roles_mat[gid, ROLE_TO_OFFSET.get(r, 0)] = 1.0

    # Precompute flow-level invariant features vectorized across all N flows
    proto_tcp = (proto == 6).astype(np.float32)
    admin_port = np.isin(dst_port, list(ADMIN_PORTS)).astype(np.float32)
    log_dur = np.log1p(np.maximum(dur_s, 0.0)).astype(np.float32)
    log_in_b = np.log1p(np.maximum(in_b, 0.0)).astype(np.float32)
    log_out_b = np.log1p(np.maximum(out_b, 0.0)).astype(np.float32)
    log_in_p = np.log1p(np.maximum(in_p, 0.0)).astype(np.float32)
    log_out_p = np.log1p(np.maximum(out_p, 0.0)).astype(np.float32)
    n_flags = _popcount_u8(tcp_flags)
    tot_b = in_b + out_b
    tot_p = np.maximum(in_p + out_p, 1.0)
    log_pkt_size = np.log1p(tot_b / tot_p).astype(np.float32)
    log_rate = np.log1p(tot_b / np.maximum(dur_s, 0.05)).astype(np.float32)
    is_fail = (((tcp_flags & 4) != 0) | (dur_s < 0.5)).astype(np.float32)

    # Causal first-seen timestamps in O(N) chronological scan
    first_seen_triple_t = np.empty(len(df), dtype=np.float64)
    triple_first: Dict[Tuple[int, int, int], float] = {}
    first_seen_pair_t = np.empty(len(df), dtype=np.float64)
    pair_first: Dict[Tuple[int, int], float] = {}
    host_stride_bins: List[List[int]] = [[] for _ in range(n_global_hosts)]
    stride = max(cfg.stride_sec, 0.5)
    window = max(cfg.window_sec, 1.0)

    for idx in range(len(df)):
        t_i = float(ts[idx])
        u = int(src_gid[idx])
        v = int(dst_gid[idx])
        p = int(dst_port[idx])
        tkey = (u, v, p)
        if tkey not in triple_first:
            triple_first[tkey] = t_i
        first_seen_triple_t[idx] = triple_first[tkey]

        pkey = (u, v) if u <= v else (v, u)
        if pkey not in pair_first:
            pair_first[pkey] = t_i
        first_seen_pair_t[idx] = pair_first[pkey]

        sbin = int(math.floor(t_i / stride))
        if not host_stride_bins[u] or host_stride_bins[u][-1] != sbin:
            host_stride_bins[u].append(sbin)
        if v != u and (not host_stride_bins[v] or host_stride_bins[v][-1] != sbin):
            host_stride_bins[v].append(sbin)

    # Generate window start times across timeline respecting chronological buffer
    buf = cfg.resolved_buffer_sec()
    split_ranges = {
        "train": (0.0, t_train_end - window),
        "val": (t_train_end + buf, t_val_end - window),
        "test": (t_val_end + buf, t_max - window + 1e-6),
    }

    snapshots: Dict[str, List[WindowSnapshot]] = {"train": [], "val": [], "test": []}

    for split_name, (s_lo, s_hi) in split_ranges.items():
        if s_hi < s_lo:
            continue
        w_starts_all = np.arange(s_lo, s_hi + 1e-9, stride)
        i0_all = np.searchsorted(ts, w_starts_all, side="left")
        i1_all = np.searchsorted(ts, w_starts_all + window, side="left")
        valid_mask = i1_all > i0_all
        w_starts = w_starts_all[valid_mask]
        i0_valid = i0_all[valid_mask]
        i1_valid = i1_all[valid_mask]

        if max_windows_per_split and len(w_starts) > max_windows_per_split:
            keep_idx = np.linspace(0, len(w_starts) - 1, max_windows_per_split, dtype=np.int64)
            w_starts = w_starts[keep_idx]
            i0_valid = i0_valid[keep_idx]
            i1_valid = i1_valid[keep_idx]

        for w_start, i0, i1 in zip(w_starts, i0_valid, i1_valid):
            w_end = float(w_start + window)
            i0 = int(i0)
            i1 = int(i1)

            # Optional cap on massive single windows for safety
            if i1 - i0 > cfg.max_flows_per_window:
                sel = np.linspace(i0, i1 - 1, cfg.max_flows_per_window, dtype=np.int64)
            else:
                sel = np.arange(i0, i1, dtype=np.int64)

            sg = src_gid[sel]
            dg = dst_gid[sel]
            local_gids, inv = np.unique(np.concatenate([sg, dg]), return_inverse=True)
            m = len(sel)
            n_nodes = len(local_gids)
            u_loc = inv[:m]
            v_loc = inv[m:]

            # Causal edge novelty: 1.0 iff triple was never seen strictly before w_start
            is_new_pair = (first_seen_triple_t[sel] >= w_start).astype(np.float32)

            edge_feats = np.column_stack(
                [
                    proto_tcp[sel],
                    admin_port[sel],
                    log_dur[sel],
                    log_in_b[sel],
                    log_out_b[sel],
                    log_in_p[sel],
                    log_out_p[sel],
                    n_flags[sel],
                    log_pkt_size[sel],
                    log_rate[sel],
                    is_new_pair,
                ]
            ).astype(np.float32)

            # Node structural statistics (vectorized via bincount)
            in_deg = np.bincount(v_loc, minlength=n_nodes).astype(np.float32)
            out_deg = np.bincount(u_loc, minlength=n_nodes).astype(np.float32)
            adm_mask_w = admin_port[sel] > 0.5
            admin_out = np.bincount(u_loc, weights=adm_mask_w.astype(np.float32), minlength=n_nodes).astype(np.float32)

            # Fanout & novelty over unique directed/undirected edges
            dir_pairs = u_loc.astype(np.int64) * n_nodes + v_loc.astype(np.int64)
            uniq_dir, uniq_dir_idx, dir_counts = np.unique(dir_pairs, return_index=True, return_counts=True)
            uniq_u = uniq_dir // n_nodes
            uniq_v = uniq_dir % n_nodes
            fanout = np.bincount(uniq_u, minlength=n_nodes).astype(np.float32)

            # Undirected peer novelty per host strictly < w_start
            peer_a = np.minimum(u_loc, v_loc)
            peer_b = np.maximum(u_loc, v_loc)
            undir_keys = peer_a.astype(np.int64) * n_nodes + peer_b.astype(np.int64)
            _, uniq_undir_first_pos = np.unique(undir_keys, return_index=True)
            pa_u = peer_a[uniq_undir_first_pos]
            pb_u = peer_b[uniq_undir_first_pos]
            non_self = pa_u != pb_u
            pa_u, pb_u = pa_u[non_self], pb_u[non_self]
            is_peer_new = (first_seen_pair_t[sel[uniq_undir_first_pos[non_self]]] >= w_start).astype(np.float32)

            tot_peers = np.bincount(pa_u, minlength=n_nodes) + np.bincount(pb_u, minlength=n_nodes)
            new_peers = np.bincount(pa_u, weights=is_peer_new, minlength=n_nodes) + np.bincount(
                pb_u, weights=is_peer_new, minlength=n_nodes
            )
            novelty = np.where(tot_peers > 0, new_peers / np.maximum(tot_peers, 1.0), 0.0).astype(np.float32)

            # Mean & variance of incident bytes per host
            tb = tot_b[sel]
            inc_cnt = in_deg + out_deg
            b_sum = np.bincount(u_loc, weights=tb, minlength=n_nodes) + np.bincount(v_loc, weights=tb, minlength=n_nodes)
            b_sq_sum = np.bincount(u_loc, weights=tb * tb, minlength=n_nodes) + np.bincount(
                v_loc, weights=tb * tb, minlength=n_nodes
            )
            b_mean = np.where(inc_cnt > 0, b_sum / np.maximum(inc_cnt, 1.0), 0.0)
            b_var = np.where(inc_cnt > 1, np.maximum(0.0, b_sq_sum / np.maximum(inc_cnt, 1.0) - b_mean * b_mean), 0.0)

            # Fail ratio (RST or < 0.5 s)
            f_w = is_fail[sel]
            fail_cnt = np.bincount(u_loc, weights=f_w, minlength=n_nodes) + np.bincount(
                v_loc, weights=f_w, minlength=n_nodes
            )
            fail_ratio = np.where(inc_cnt > 0, fail_cnt / np.maximum(inc_cnt, 1.0), 0.0).astype(np.float32)

            # Cold-start: < 3 prior stride bins strictly before w_start
            w_start_bin = int(math.floor(w_start / stride))
            cold_start = np.zeros(n_nodes, dtype=np.float32)
            for li, gid in enumerate(local_gids):
                prior_cnt = bisect_left(host_stride_bins[int(gid)], w_start_bin)
                if prior_cnt < 3:
                    cold_start[li] = 1.0

            # Time-respecting administrative chain depth via single-pass DP (Eq. A3)
            chain_depth = np.zeros(n_nodes, dtype=np.float32)
            if np.any(adm_mask_w):
                adm_u = u_loc[adm_mask_w].tolist()
                adm_v = v_loc[adm_mask_w].tolist()
                d_arr = [0] * n_nodes
                for au, av in zip(adm_u, adm_v):
                    if au != av:
                        cand_d = d_arr[au] + 1
                        if cand_d > d_arr[av]:
                            d_arr[av] = cand_d
                chain_depth = np.asarray(d_arr, dtype=np.float32)

            node_core = np.column_stack(
                [
                    np.log1p(in_deg),
                    np.log1p(out_deg),
                    np.log1p(fanout),
                    np.log1p(admin_out),
                    np.log1p(np.maximum(b_mean, 0.0)),
                    np.log1p(np.maximum(b_var, 0.0)),
                    fail_ratio,
                    novelty,
                    cold_start,
                    chain_depth,
                ]
            ).astype(np.float32)
            node_feats = np.hstack([node_core, host_roles_mat[local_gids]]).astype(np.float32)

            # Symmetrized collapsed message-passing adjacency (Eq. A8: log(1 + count))
            # Keeps directional flow_edge_index separate for edge-level head.
            rev_pairs = v_loc.astype(np.int64) * n_nodes + u_loc.astype(np.int64)
            all_dir_pairs = np.concatenate([dir_pairs, rev_pairs])
            uniq_mp, mp_inv, mp_counts = np.unique(all_dir_pairs, return_inverse=True, return_counts=True)
            mp_u = uniq_mp // n_nodes
            mp_v = uniq_mp % n_nodes
            mp_weight = np.log1p(mp_counts.astype(np.float32))

            # Collapsed mean edge attributes for E-GraphSAGE over mp edges
            e_dim = edge_feats.shape[1]
            mp_eattr = np.zeros((len(uniq_mp), e_dim), dtype=np.float32)
            dup_e = np.vstack([edge_feats, edge_feats])
            np.add.at(mp_eattr, mp_inv, dup_e)
            mp_eattr /= mp_counts[:, None].astype(np.float32)

            data = WindowGraphData(
                x=torch.from_numpy(node_feats.copy()),
                edge_index=torch.from_numpy(np.vstack([mp_u, mp_v]).astype(np.int64)),
                edge_weight=torch.from_numpy(mp_weight),
                mp_edge_attr=torch.from_numpy(mp_eattr),
                flow_edge_index=torch.from_numpy(np.vstack([u_loc, v_loc]).astype(np.int64)),
                flow_edge_attr=torch.from_numpy(edge_feats.copy()),
                flow_y=torch.from_numpy(labels[sel].astype(np.int64)),
                num_nodes=n_nodes,
            )

            snapshots[split_name].append(
                WindowSnapshot(
                    data=data,
                    w_start=float(w_start),
                    w_end=w_end,
                    split=split_name,
                    flow_indices=sel,
                    attack_types=attacks[sel],
                    local_ips=[str(unique_hosts[g]) for g in local_gids],
                    raw_edge_features=edge_feats,
                    raw_node_features=node_feats,
                )
            )

    logger.info(
        "Built sliding-window snapshots (Δ=%.0fs, s=%.0fs, buf=%.0fs): "
        "train=%d wins (%d edges, %d pos) | val=%d wins (%d edges, %d pos) | test=%d wins (%d edges, %d pos)",
        window,
        stride,
        buf,
        len(snapshots["train"]),
        sum(s.data.flow_y.numel() for s in snapshots["train"]),
        sum(int(s.data.flow_y.sum()) for s in snapshots["train"]),
        len(snapshots["val"]),
        sum(s.data.flow_y.numel() for s in snapshots["val"]),
        sum(int(s.data.flow_y.sum()) for s in snapshots["val"]),
        len(snapshots["test"]),
        sum(s.data.flow_y.numel() for s in snapshots["test"]),
        sum(int(s.data.flow_y.sum()) for s in snapshots["test"]),
    )
    return snapshots


def fit_and_apply_scalers(
    snapshots: Dict[str, List[WindowSnapshot]],
    mask_lm_features: bool = False,
    mask_edge_attr_in_head: bool = False,
) -> Tuple[StandardScaler, StandardScaler, Dict[str, List[WindowGraphData]]]:
    """Fit StandardScalers strictly on training snapshots and return scaled PyG Data lists."""
    train_snaps = snapshots["train"]
    if not train_snaps:
        raise ValueError("Training split produced 0 window snapshots; cannot fit scalers.")

    x_train = np.vstack([s.raw_node_features for s in train_snaps])
    e_train = np.vstack([s.raw_edge_features for s in train_snaps])

    node_scaler = StandardScaler()
    node_scaler.fit(np.nan_to_num(x_train, nan=0.0, posinf=0.0, neginf=0.0))
    node_scaler.scale_ = np.where(node_scaler.scale_ < 1e-8, 1.0, node_scaler.scale_)

    edge_scaler = StandardScaler()
    edge_scaler.fit(np.nan_to_num(e_train, nan=0.0, posinf=0.0, neginf=0.0))
    edge_scaler.scale_ = np.where(edge_scaler.scale_ < 1e-8, 1.0, edge_scaler.scale_)

    scaled_data: Dict[str, List[WindowGraphData]] = {}
    for split, snap_list in snapshots.items():
        out_list: List[WindowGraphData] = []
        for s in snap_list:
            xs = node_scaler.transform(np.nan_to_num(s.raw_node_features, nan=0.0, posinf=0.0, neginf=0.0)).astype(np.float32)
            es = edge_scaler.transform(np.nan_to_num(s.raw_edge_features, nan=0.0, posinf=0.0, neginf=0.0)).astype(np.float32)
            mp_e = edge_scaler.transform(
                np.nan_to_num(s.data.mp_edge_attr.numpy(), nan=0.0, posinf=0.0, neginf=0.0)
            ).astype(np.float32)

            if mask_lm_features:
                xs[:, list(LM_NODE_INDICES)] = 0.0
                es[:, list(LM_EDGE_INDICES)] = 0.0
                mp_e[:, list(LM_EDGE_INDICES)] = 0.0

            if mask_edge_attr_in_head:
                es[:] = 0.0

            d = WindowGraphData(
                x=torch.from_numpy(xs),
                edge_index=s.data.edge_index.clone(),
                edge_weight=s.data.edge_weight.clone(),
                mp_edge_attr=torch.from_numpy(mp_e),
                flow_edge_index=s.data.flow_edge_index.clone(),
                flow_edge_attr=torch.from_numpy(es),
                flow_y=s.data.flow_y.clone(),
                num_nodes=s.data.num_nodes,
            )
            out_list.append(d)
        scaled_data[split] = out_list
    return node_scaler, edge_scaler, scaled_data


# ==============================================================================
# MODELS & LOSSES
# ==============================================================================


class FocalLoss(nn.Module):
    """Class-weighted Focal Loss for extreme positive-class rarity."""

    def __init__(self, weight: Optional[torch.Tensor] = None, gamma: float = 2.0) -> None:
        super().__init__()
        self.weight = weight
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ce_weighted = F.cross_entropy(logits, target, weight=self.weight, reduction="none")
        pt = torch.exp(-F.cross_entropy(logits, target, reduction="none"))
        return (((1.0 - pt) ** self.gamma) * ce_weighted).mean()


class EdgeClassificationHead(nn.Module):
    """Directed edge MLP head operating on [z_u || z_v || x_f]."""

    def __init__(
        self,
        node_dim: int,
        edge_dim: int,
        hidden_dim: int = 32,
        dropout: float = 0.3,
        use_edge_attr: bool = True,
    ) -> None:
        super().__init__()
        self.use_edge_attr = use_edge_attr
        in_dim = 2 * node_dim + (edge_dim if use_edge_attr else 0)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2),
        )

    def forward(
        self, z: torch.Tensor, flow_edge_index: torch.Tensor, flow_edge_attr: torch.Tensor
    ) -> torch.Tensor:
        u, v = flow_edge_index[0], flow_edge_index[1]
        parts = [z[u], z[v]]
        if self.use_edge_attr:
            parts.append(flow_edge_attr)
        return self.net(torch.cat(parts, dim=-1))


class NetFlowEdgeGCN(nn.Module):
    """L-layer GCN encoder + optional residual self-feature path + edge head."""

    def __init__(
        self,
        node_in_dim: int,
        edge_in_dim: int,
        hidden_dim: int = 32,
        num_layers: int = 2,
        dropout: float = 0.3,
        use_residual_self: bool = True,
        use_edge_attr: bool = True,
    ) -> None:
        super().__init__()
        self.dropout = dropout
        self.use_residual_self = use_residual_self
        self.convs = nn.ModuleList()
        in_d = node_in_dim
        for _ in range(num_layers):
            self.convs.append(GCNConv(in_d, hidden_dim, add_self_loops=True, normalize=True))
            in_d = hidden_dim
        self.res_proj = nn.Linear(node_in_dim, hidden_dim) if use_residual_self else None
        self.head = EdgeClassificationHead(
            hidden_dim, edge_in_dim, hidden_dim=hidden_dim, dropout=dropout, use_edge_attr=use_edge_attr
        )

    def encode(self, data: WindowGraphData) -> torch.Tensor:
        h = data.x
        for i, conv in enumerate(self.convs):
            h = conv(h, data.edge_index, data.edge_weight)
            if i < len(self.convs) - 1:
                h = F.relu(h)
                h = F.dropout(h, p=self.dropout, training=self.training)
        if self.res_proj is not None:
            h = h + self.res_proj(data.x)
        return h

    def forward(self, data: WindowGraphData) -> torch.Tensor:
        z = self.encode(data)
        return self.head(z, data.flow_edge_index, data.flow_edge_attr)


class NetFlowEdgeGAT(nn.Module):
    """Two-layer GAT encoder + identical edge classification head."""

    def __init__(
        self,
        node_in_dim: int,
        edge_in_dim: int,
        hidden_dim: int = 32,
        heads: int = 4,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.dropout = dropout
        head_dim = max(4, hidden_dim // heads)
        mid_dim = head_dim * heads
        self.conv1 = GATConv(node_in_dim, head_dim, heads=heads, dropout=dropout, add_self_loops=True)
        self.conv2 = GATConv(mid_dim, hidden_dim, heads=1, concat=False, dropout=dropout, add_self_loops=True)
        self.head = EdgeClassificationHead(hidden_dim, edge_in_dim, hidden_dim=hidden_dim, dropout=dropout)

    def encode(self, data: WindowGraphData) -> torch.Tensor:
        h = F.elu(self.conv1(data.x, data.edge_index))
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.conv2(h, data.edge_index)

    def forward(self, data: WindowGraphData) -> torch.Tensor:
        z = self.encode(data)
        return self.head(z, data.flow_edge_index, data.flow_edge_attr)


class EGraphSAGELayer(nn.Module):
    """Edge-featured GraphSAGE message passing layer (Lo et al. 2022)."""

    def __init__(self, node_dim: int, edge_dim: int, out_dim: int) -> None:
        super().__init__()
        self.msg_lin = nn.Linear(node_dim + edge_dim, out_dim)
        self.self_lin = nn.Linear(node_dim, out_dim)

    def forward(
        self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor
    ) -> torch.Tensor:
        src, dst = edge_index[0], edge_index[1]
        num_nodes = x.size(0)
        msg = F.relu(self.msg_lin(torch.cat([x[src], edge_attr], dim=-1)))

        agg = torch.zeros((num_nodes, msg.size(-1)), device=x.device, dtype=x.dtype)
        agg.index_add_(0, dst, msg)
        deg = torch.zeros((num_nodes, 1), device=x.device, dtype=x.dtype)
        deg.index_add_(0, dst, torch.ones((dst.size(0), 1), device=x.device, dtype=x.dtype))
        agg = agg / deg.clamp(min=1.0)

        out = F.relu(self.self_lin(x) + agg)
        return F.normalize(out, p=2, dim=-1)


class NetFlowEGraphSAGE(nn.Module):
    """Two-layer E-GraphSAGE encoder + identical edge classification head."""

    def __init__(
        self,
        node_in_dim: int,
        edge_in_dim: int,
        hidden_dim: int = 32,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.dropout = dropout
        self.conv1 = EGraphSAGELayer(node_in_dim, edge_in_dim, hidden_dim)
        self.conv2 = EGraphSAGELayer(hidden_dim, edge_in_dim, hidden_dim)
        self.head = EdgeClassificationHead(hidden_dim, edge_in_dim, hidden_dim=hidden_dim, dropout=dropout)

    def encode(self, data: WindowGraphData) -> torch.Tensor:
        h = self.conv1(data.x, data.edge_index, data.mp_edge_attr)
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.conv2(h, data.edge_index, data.mp_edge_attr)

    def forward(self, data: WindowGraphData) -> torch.Tensor:
        z = self.encode(data)
        return self.head(z, data.flow_edge_index, data.flow_edge_attr)


class GraphFreeMLP(nn.Module):
    """Information-matched graph-free MLP baseline on [x_u || x_v || x_f]."""

    def __init__(
        self,
        node_in_dim: int,
        edge_in_dim: int,
        hidden_dim: int = 32,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        in_dim = 2 * node_in_dim + edge_in_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, data: WindowGraphData) -> torch.Tensor:
        u, v = data.flow_edge_index[0], data.flow_edge_index[1]
        feats = torch.cat([data.x[u], data.x[v], data.flow_edge_attr], dim=-1)
        return self.net(feats)


# ==============================================================================
# TRAINING, THRESHOLD CALIBRATION, & METRICS
# ==============================================================================


def _collate_window_batch(chunk: List[WindowGraphData]) -> WindowGraphData:
    """Fast tensor collation of disjoint window graphs (avoids PyG reflection overhead)."""
    if len(chunk) == 1:
        return chunk[0]
    xs, eis, ews, mp_as, feis, feas, fys = [], [], [], [], [], [], []
    offset = 0
    for d in chunk:
        xs.append(d.x)
        eis.append(d.edge_index + offset)
        ews.append(d.edge_weight)
        mp_as.append(d.mp_edge_attr)
        feis.append(d.flow_edge_index + offset)
        feas.append(d.flow_edge_attr)
        fys.append(d.flow_y)
        offset += d.num_nodes
    return WindowGraphData(
        x=torch.cat(xs, dim=0),
        edge_index=torch.cat(eis, dim=1),
        edge_weight=torch.cat(ews, dim=0),
        mp_edge_attr=torch.cat(mp_as, dim=0),
        flow_edge_index=torch.cat(feis, dim=1),
        flow_edge_attr=torch.cat(feas, dim=0),
        flow_y=torch.cat(fys, dim=0),
        num_nodes=offset,
    )


def _make_batches(
    data_list: List[WindowGraphData], batch_size: int, shuffle: bool, rng: np.random.Generator
) -> List[WindowGraphData]:
    indices = np.arange(len(data_list))
    if shuffle:
        rng.shuffle(indices)
    batches: List[WindowGraphData] = []
    for i in range(0, len(indices), batch_size):
        chunk = [data_list[int(j)] for j in indices[i : i + batch_size]]
        batches.append(_collate_window_batch(chunk))
    return batches


@torch.no_grad()
def predict_neural_probs(
    model: nn.Module, data_list: List[WindowGraphData], device: torch.device, batch_size: int = 64
) -> Tuple[np.ndarray, np.ndarray]:
    """Run batched inference over window graphs and return (probs, targets)."""
    model.eval()
    probs_all: List[np.ndarray] = []
    y_all: List[np.ndarray] = []
    for i in range(0, len(data_list), batch_size):
        batch = _collate_window_batch(data_list[i : i + batch_size]).to(device)
        logits = model(batch)
        p = F.softmax(logits, dim=-1)[:, 1].cpu().numpy()
        probs_all.append(p)
        y_all.append(batch.flow_y.cpu().numpy())
    if not probs_all:
        return np.array([], dtype=np.float32), np.array([], dtype=np.int64)
    return np.concatenate(probs_all), np.concatenate(y_all)


def train_neural_model(
    model: nn.Module,
    train_list: List[WindowGraphData],
    val_list: List[WindowGraphData],
    cfg: PipelineConfig,
    device: torch.device,
    seed: int,
    loss_type: Optional[str] = None,
) -> nn.Module:
    """Train a PyTorch edge classifier with class weighting, Adam, grad clipping, and val-F1 early stopping."""
    set_global_seed(seed)
    rng = np.random.default_rng(seed)
    model = model.to(device)

    y_train_all = torch.cat([d.flow_y for d in train_list])
    n_pos = int((y_train_all == 1).sum().item())
    n_neg = int((y_train_all == 0).sum().item())
    pos_weight = float(min(100.0, max(1.0, n_neg / max(1, n_pos))))
    weights = torch.tensor([1.0, pos_weight], dtype=torch.float32, device=device)

    eff_loss = loss_type or cfg.loss_type
    if eff_loss == "focal":
        criterion: nn.Module = FocalLoss(weight=weights, gamma=cfg.focal_gamma)
    else:
        criterion = nn.CrossEntropyLoss(weight=weights)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_val_score = -1.0
    bad_epochs = 0

    eff_batch = min(cfg.batch_windows, max(8, len(train_list) // 4))
    min_epochs = min(8, max(1, cfg.epochs // 4))
    train_batches_fixed = _make_batches(train_list, eff_batch, shuffle=False, rng=rng)
    val_batches = _make_batches(val_list, cfg.batch_windows, shuffle=False, rng=rng)

    for epoch in range(cfg.epochs):
        model.train()
        batches = _make_batches(train_list, eff_batch, shuffle=True, rng=rng) if len(train_batches_fixed) > 1 else train_batches_fixed
        for batch in batches:
            batch = batch.to(device)
            optimizer.zero_grad()
            logits = model(batch)
            loss = criterion(logits, batch.flow_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.grad_clip)
            optimizer.step()

        # Validation evaluation on val malicious F1 (at 0.5 cutoff, Algorithm 1) + tie-break PR-AUC
        model.eval()
        vp_list, vy_list = [], []
        with torch.no_grad():
            for vb in val_batches:
                vb = vb.to(device)
                vp_list.append(F.softmax(model(vb), dim=-1)[:, 1].cpu().numpy())
                vy_list.append(vb.flow_y.cpu().numpy())
        vp = np.concatenate(vp_list)
        vy = np.concatenate(vy_list)
        if np.sum(vy == 1) > 0:
            _, _, val_f1, _ = precision_recall_fscore_support(
                vy, (vp >= 0.5).astype(int), pos_label=1, average="binary", zero_division=0
            )
            # Tiny tie-break via PR-AUC if F1 at 0.5 is 0 in early epochs
            val_score = float(val_f1) + 1e-4 * float(average_precision_score(vy, vp))
        else:
            val_score = 0.0

        if val_score > best_val_score + 1e-6:
            best_val_score = val_score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            if epoch + 1 >= min_epochs:
                bad_epochs += 1
                if bad_epochs >= cfg.patience:
                    break

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    return model


def calibrate_thresholds(
    val_probs: np.ndarray,
    val_y: np.ndarray,
    val_hours: float,
    alert_budget_per_hour: float,
) -> Tuple[float, float]:
    """Calibrate F1-maximising threshold and alert-budget threshold strictly on validation split."""
    if len(val_probs) == 0 or np.sum(val_y == 1) == 0:
        return 0.5, 0.5

    prec, rec, ths = precision_recall_curve(val_y, val_probs)
    if len(ths) > 0:
        f1s = 2.0 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-12)
        valid_ths = ths > 0.0
        if np.any(valid_ths):
            sub_idx = int(np.argmax(np.where(valid_ths, f1s, -1.0)))
            theta_f1 = float(ths[sub_idx])
        else:
            theta_f1 = float(ths[int(np.argmax(f1s))])
    else:
        theta_f1 = 0.5

    # Alert-budget calibration: lowest threshold keeping benign validation alerts/hour <= budget
    eff_hours = max(val_hours, 1e-3)
    benign_probs = val_probs[val_y == 0]
    if len(benign_probs) == 0:
        theta_budget = theta_f1
    else:
        allowed_fp = int(math.floor(alert_budget_per_hour * eff_hours))
        benign_desc = np.sort(benign_probs)[::-1]
        if allowed_fp <= 0:
            theta_budget = float(benign_desc[0] + 1e-6)
        elif allowed_fp >= len(benign_desc):
            theta_budget = 0.0
        else:
            # Take threshold just above the (allowed_fp)-th highest benign score (0-indexed)
            theta_budget = float(benign_desc[allowed_fp] + 1e-6)

    return theta_f1, theta_budget


def compute_classification_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    threshold: float,
    duration_hours: float,
) -> Dict[str, float]:
    """Compute imbalanced-aware security metrics (no accuracy-only reporting)."""
    preds = (probs >= threshold).astype(np.int64)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, preds, pos_label=1, average="binary", zero_division=0
    )
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    fpr_pct = 100.0 * float(fp) / max(1.0, float(fp + tn))
    pr_auc = float(average_precision_score(y_true, probs)) if len(np.unique(y_true)) > 1 else 0.0
    roc_auc = float(roc_auc_score(y_true, probs)) if len(np.unique(y_true)) > 1 else 0.5
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mcc = float(matthews_corrcoef(y_true, preds)) if len(np.unique(preds)) > 1 and len(np.unique(y_true)) > 1 else 0.0
    eff_hours = max(duration_hours, 1e-3)
    alerts_hr = float(tp + fp) / eff_hours
    false_alerts_hr = float(fp) / eff_hours

    return {
        "threshold": float(threshold),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "mcc": mcc,
        "fpr_pct": fpr_pct,
        "alerts_per_hr": alerts_hr,
        "false_alerts_per_hr": false_alerts_hr,
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


def _snapshots_duration_hours(snaps: List[WindowSnapshot]) -> float:
    if not snaps:
        return 1.0
    span_s = max(snaps[-1].w_end - snaps[0].w_start, 60.0)
    return span_s / 3600.0


# ==============================================================================
# TABULAR BASELINES (RANDOM FOREST & XGBOOST / HISTGB FALLBACK)
# ==============================================================================


def _build_edge_tabular_xy(data_list: List[WindowGraphData]) -> Tuple[np.ndarray, np.ndarray]:
    X = torch.cat([d.flow_edge_attr for d in data_list], dim=0).numpy()
    y = torch.cat([d.flow_y for d in data_list], dim=0).numpy()
    return X, y


def fit_and_eval_tabular_baselines(
    train_list: List[WindowGraphData],
    val_list: List[WindowGraphData],
    test_list: List[WindowGraphData],
    val_hours: float,
    test_hours: float,
    alert_budget: float,
    seed: int,
) -> Dict[str, Dict[str, Any]]:
    """Train and evaluate Random Forest and XGBoost (or HistGB fallback) on flow edge features."""
    X_tr, y_tr = _build_edge_tabular_xy(train_list)
    X_va, y_va = _build_edge_tabular_xy(val_list)
    X_te, y_te = _build_edge_tabular_xy(test_list)

    n_pos = int(np.sum(y_tr == 1))
    n_neg = int(np.sum(y_tr == 0))
    scale_pos = float(n_neg / max(1, n_pos))

    models: Dict[str, Any] = {
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
        )
    }
    if HAS_XGBOOST and XGBClassifier is not None:
        xgb_name = "XGBoost"
        models[xgb_name] = XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.05,
            scale_pos_weight=scale_pos,
            eval_metric="aucpr",
            random_state=seed,
            n_jobs=4,
        )
    else:
        xgb_name = "XGBoost (HistGB fallback)"
        models[xgb_name] = HistGradientBoostingClassifier(
            max_iter=200,
            max_depth=6,
            learning_rate=0.05,
            class_weight="balanced",
            random_state=seed,
        )

    results: Dict[str, Dict[str, Any]] = {}
    for name, clf in models.items():
        clf.fit(X_tr, y_tr)
        val_p = clf.predict_proba(X_va)[:, 1]
        test_p = clf.predict_proba(X_te)[:, 1]
        th_f1, th_b = calibrate_thresholds(val_p, y_va, val_hours, alert_budget)
        results[name] = {
            "f1_calibrated": compute_classification_metrics(y_te, test_p, th_f1, test_hours),
            "budget_calibrated": compute_classification_metrics(y_te, test_p, th_b, test_hours),
            "test_probs": test_p,
            "val_probs": val_p,
            "theta_f1": th_f1,
            "theta_budget": th_b,
        }
    return results


# ==============================================================================
# MULTI-SEED BENCHMARK & PAIRED WILCOXON SIGNIFICANCE
# ==============================================================================


def build_neural_by_name(
    name: str,
    node_dim: int,
    edge_dim: int,
    cfg: PipelineConfig,
) -> nn.Module:
    if name == "Proposed GCN":
        return NetFlowEdgeGCN(
            node_dim,
            edge_dim,
            hidden_dim=cfg.hidden_dim,
            num_layers=cfg.num_layers,
            dropout=cfg.dropout,
            use_residual_self=cfg.use_residual_self,
        )
    if name == "Graph-Free MLP":
        return GraphFreeMLP(node_dim, edge_dim, hidden_dim=cfg.hidden_dim, dropout=cfg.dropout)
    if name == "GAT":
        return NetFlowEdgeGAT(node_dim, edge_dim, hidden_dim=cfg.hidden_dim, heads=4, dropout=cfg.dropout)
    if name == "E-GraphSAGE":
        return NetFlowEGraphSAGE(node_dim, edge_dim, hidden_dim=cfg.hidden_dim, dropout=cfg.dropout)
    raise ValueError(f"Unknown neural model name: {name}")


def run_multiseed_benchmark(
    scaled_data: Dict[str, List[WindowGraphData]],
    snapshots: Dict[str, List[WindowSnapshot]],
    cfg: PipelineConfig,
    device: torch.device,
    logger: logging.Logger,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Run N-seed model comparison (Proposed GCN vs RF, XGBoost/HistGB, MLP, GAT, E-GraphSAGE)."""
    train_list = scaled_data["train"]
    val_list = scaled_data["val"]
    test_list = scaled_data["test"]

    val_hours = _snapshots_duration_hours(snapshots["val"])
    test_hours = _snapshots_duration_hours(snapshots["test"])
    node_dim = train_list[0].x.size(1)
    edge_dim = train_list[0].flow_edge_attr.size(1)

    seeds = [cfg.seed] + [100 + i for i in range(max(0, cfg.n_seeds - 1))]
    seeds = seeds[: cfg.n_seeds]

    per_seed_records: List[Dict[str, Any]] = []
    model_seed_f1: Dict[str, List[float]] = defaultdict(list)
    model_seed_prauc: Dict[str, List[float]] = defaultdict(list)
    last_probs_by_model: Dict[str, np.ndarray] = {}
    best_gcn_artifact: Dict[str, Any] = {}
    best_gcn_f1 = -1.0

    neural_names = ["Proposed GCN", "Graph-Free MLP", "GAT", "E-GraphSAGE"]
    y_val_np = torch.cat([d.flow_y for d in val_list]).numpy()
    y_test_np = torch.cat([d.flow_y for d in test_list]).numpy()

    for s_idx, s in enumerate(seeds):
        logger.info("Multi-seed run %d/%d (seed=%d)...", s_idx + 1, len(seeds), s)

        tab_res = fit_and_eval_tabular_baselines(
            train_list, val_list, test_list, val_hours, test_hours, cfg.alert_budget_per_hour, s
        )
        for mname, res in tab_res.items():
            m_f1 = res["f1_calibrated"]
            m_bd = res["budget_calibrated"]
            model_seed_f1[mname].append(m_f1["f1"])
            model_seed_prauc[mname].append(m_f1["pr_auc"])
            last_probs_by_model[mname] = res["test_probs"]
            per_seed_records.append(
                {
                    "seed": s,
                    "model": mname,
                    **{f"f1cal_{k}": v for k, v in m_f1.items()},
                    **{f"budget_{k}": v for k, v in m_bd.items()},
                }
            )

        for mname in neural_names:
            net = build_neural_by_name(mname, node_dim, edge_dim, cfg)
            net = train_neural_model(net, train_list, val_list, cfg, device, seed=s)
            val_p, _ = predict_neural_probs(net, val_list, device, cfg.batch_windows)
            test_p, _ = predict_neural_probs(net, test_list, device, cfg.batch_windows)
            th_f1, th_b = calibrate_thresholds(val_p, y_val_np, val_hours, cfg.alert_budget_per_hour)
            m_f1 = compute_classification_metrics(y_test_np, test_p, th_f1, test_hours)
            m_bd = compute_classification_metrics(y_test_np, test_p, th_b, test_hours)
            model_seed_f1[mname].append(m_f1["f1"])
            model_seed_prauc[mname].append(m_f1["pr_auc"])
            last_probs_by_model[mname] = test_p
            per_seed_records.append(
                {
                    "seed": s,
                    "model": mname,
                    **{f"f1cal_{k}": v for k, v in m_f1.items()},
                    **{f"budget_{k}": v for k, v in m_bd.items()},
                }
            )
            if mname == "Proposed GCN" and m_f1["f1"] > best_gcn_f1:
                best_gcn_f1 = m_f1["f1"]
                best_gcn_artifact = {
                    "model_state_dict": {k: v.cpu() for k, v in net.state_dict().items()},
                    "seed": s,
                    "theta_f1": th_f1,
                    "theta_budget": th_b,
                    "test_probs": test_p,
                    "test_metrics_f1": m_f1,
                    "test_metrics_budget": m_bd,
                }

    df_seeds = pd.DataFrame(per_seed_records)
    summary_rows: List[Dict[str, Any]] = []
    metric_cols = [
        "f1cal_precision",
        "f1cal_recall",
        "f1cal_f1",
        "f1cal_pr_auc",
        "f1cal_mcc",
        "f1cal_fpr_pct",
        "f1cal_alerts_per_hr",
        "f1cal_false_alerts_per_hr",
        "budget_recall",
        "budget_f1",
        "budget_fpr_pct",
        "budget_alerts_per_hr",
        "budget_false_alerts_per_hr",
    ]
    for mname in df_seeds["model"].unique():
        sub = df_seeds[df_seeds["model"] == mname]
        row: Dict[str, Any] = {"model": mname, "n_seeds": len(sub)}
        for col in metric_cols:
            vals = sub[col].values.astype(float)
            row[f"{col}_mean"] = float(np.mean(vals))
            row[f"{col}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        summary_rows.append(row)
    df_summary = pd.DataFrame(summary_rows)

    # Paired Wilcoxon signed-rank tests (Proposed GCN vs every other model)
    wilcoxon_rows: List[Dict[str, Any]] = []
    gcn_f1 = np.asarray(model_seed_f1["Proposed GCN"], dtype=float)
    gcn_pr = np.asarray(model_seed_prauc["Proposed GCN"], dtype=float)
    for mname in model_seed_f1:
        if mname == "Proposed GCN":
            continue
        other_f1 = np.asarray(model_seed_f1[mname], dtype=float)
        other_pr = np.asarray(model_seed_prauc[mname], dtype=float)
        diff_f1 = gcn_f1 - other_f1
        diff_pr = gcn_pr - other_pr
        wins_f1 = int(np.sum(diff_f1 > 1e-12))
        losses_f1 = int(np.sum(diff_f1 < -1e-12))
        wins_pr = int(np.sum(diff_pr > 1e-12))
        losses_pr = int(np.sum(diff_pr < -1e-12))

        def _safe_wilcoxon(d: np.ndarray) -> float:
            if len(d) < 2 or np.all(np.abs(d) < 1e-12):
                return 1.0
            try:
                return float(wilcoxon(d, zero_method="wilcox").pvalue)
            except ValueError:
                return 1.0

        wilcoxon_rows.append(
            {
                "comparison": f"Proposed GCN vs. {mname}",
                "n_seeds": len(gcn_f1),
                "delta_f1": float(np.mean(diff_f1)),
                "f1_wins": f"{wins_f1}/{len(gcn_f1)}",
                "f1_p_value": _safe_wilcoxon(diff_f1),
                "f1_effect_r": float((wins_f1 - losses_f1) / max(1, len(gcn_f1))),
                "delta_pr_auc": float(np.mean(diff_pr)),
                "pr_auc_wins": f"{wins_pr}/{len(gcn_pr)}",
                "pr_auc_p_value": _safe_wilcoxon(diff_pr),
                "pr_auc_effect_r": float((wins_pr - losses_pr) / max(1, len(gcn_pr))),
            }
        )
    df_wilcoxon = pd.DataFrame(wilcoxon_rows)

    extras = {
        "df_per_seed": df_seeds,
        "last_probs_by_model": last_probs_by_model,
        "y_test": y_test_np,
        "best_gcn": best_gcn_artifact,
    }
    return df_summary, df_wilcoxon, extras


# ==============================================================================
# ABLATION STUDIES (ARCHITECTURE, FEATURES, & WINDOW LENGTH)
# ==============================================================================


def run_ablation_suite(
    df: pd.DataFrame,
    snapshots: Dict[str, List[WindowSnapshot]],
    scaled_data: Dict[str, List[WindowGraphData]],
    role_map: Dict[str, str],
    ext_nodes: set[str],
    t_train_end: float,
    t_val_end: float,
    t_max: float,
    cfg: PipelineConfig,
    device: torch.device,
    logger: logging.Logger,
) -> pd.DataFrame:
    """Run architectural, feature, loss, and window-length ablations."""
    logger.info("Running ablation suite...")
    val_hours = _snapshots_duration_hours(snapshots["val"])
    test_hours = _snapshots_duration_hours(snapshots["test"])
    node_dim = scaled_data["train"][0].x.size(1)
    edge_dim = scaled_data["train"][0].flow_edge_attr.size(1)
    y_val_np = torch.cat([d.flow_y for d in scaled_data["val"]]).numpy()
    y_test_np = torch.cat([d.flow_y for d in scaled_data["test"]]).numpy()

    rows: List[Dict[str, Any]] = []

    def _eval_variant(variant_name: str, model: nn.Module, data_dict: Dict[str, List[WindowGraphData]], loss_t: str = "weighted_ce", vh: float = val_hours, th: float = test_hours) -> Dict[str, Any]:
        yv = torch.cat([d.flow_y for d in data_dict["val"]]).numpy()
        yt = torch.cat([d.flow_y for d in data_dict["test"]]).numpy()
        trained = train_neural_model(model, data_dict["train"], data_dict["val"], cfg, device, seed=cfg.seed, loss_type=loss_t)
        vp, _ = predict_neural_probs(trained, data_dict["val"], device, cfg.batch_windows)
        tp, _ = predict_neural_probs(trained, data_dict["test"], device, cfg.batch_windows)
        tf1, _ = calibrate_thresholds(vp, yv, vh, cfg.alert_budget_per_hour)
        m = compute_classification_metrics(yt, tp, tf1, th)
        return {"variant": variant_name, **m}

    # 1) Full model reference
    full_res = _eval_variant(
        "Full GCN (2L, residual)",
        NetFlowEdgeGCN(node_dim, edge_dim, cfg.hidden_dim, 2, cfg.dropout, use_residual_self=True),
        scaled_data,
    )
    ref_f1 = full_res["f1"]
    rows.append(full_res)

    # 2) Without residual self-path
    rows.append(
        _eval_variant(
            "GCN without residual self-path",
            NetFlowEdgeGCN(node_dim, edge_dim, cfg.hidden_dim, 2, cfg.dropout, use_residual_self=False),
            scaled_data,
        )
    )

    # 3) Without graph structure (graph-free MLP)
    rows.append(
        _eval_variant(
            "- graph structure (MLP only)",
            GraphFreeMLP(node_dim, edge_dim, cfg.hidden_dim, cfg.dropout),
            scaled_data,
        )
    )

    # 4) Without lateral-movement features
    _, _, no_lm_data = fit_and_apply_scalers(snapshots, mask_lm_features=True, mask_edge_attr_in_head=False)
    rows.append(
        _eval_variant(
            "- lateral-movement features",
            NetFlowEdgeGCN(node_dim, edge_dim, cfg.hidden_dim, 2, cfg.dropout, use_residual_self=cfg.use_residual_self),
            no_lm_data,
        )
    )

    # 5) Without edge features in classification head
    rows.append(
        _eval_variant(
            "- edge features in head",
            NetFlowEdgeGCN(
                node_dim, edge_dim, cfg.hidden_dim, 2, cfg.dropout,
                use_residual_self=cfg.use_residual_self, use_edge_attr=False
            ),
            scaled_data,
        )
    )

    # 6) 1 GCN layer & 3 GCN layers
    for nl in (1, 3):
        rows.append(
            _eval_variant(
                f"{nl} GCN layer(s)",
                NetFlowEdgeGCN(node_dim, edge_dim, cfg.hidden_dim, nl, cfg.dropout, use_residual_self=cfg.use_residual_self),
                scaled_data,
            )
        )

    # 7) Focal loss
    rows.append(
        _eval_variant(
            "Focal loss (gamma=2.0)",
            NetFlowEdgeGCN(node_dim, edge_dim, cfg.hidden_dim, 2, cfg.dropout, use_residual_self=cfg.use_residual_self),
            scaled_data,
            loss_t="focal",
        )
    )

    # 8) Window length sweep (30, 60, 120, 300 s, stride = delta / 6)
    for delta in (30.0, 60.0, 120.0, 300.0):
        w_cfg = PipelineConfig(**{**asdict(cfg), "window_sec": delta, "stride_sec": delta / 6.0, "buffer_sec": delta})
        w_snaps = build_sliding_window_snapshots(
            df, w_cfg, role_map, ext_nodes, t_train_end, t_val_end, t_max, logger, max_windows_per_split=600
        )
        if not w_snaps["train"] or not w_snaps["val"] or not w_snaps["test"]:
            continue
        _, _, w_data = fit_and_apply_scalers(w_snaps)
        vh_w = _snapshots_duration_hours(w_snaps["val"])
        th_w = _snapshots_duration_hours(w_snaps["test"])
        rows.append(
            _eval_variant(
                f"Window delta={int(delta)}s (s={int(delta/6)}s)",
                NetFlowEdgeGCN(node_dim, edge_dim, cfg.hidden_dim, 2, cfg.dropout, use_residual_self=cfg.use_residual_self),
                w_data,
                vh=vh_w,
                th=th_w,
            )
        )

    df_abl = pd.DataFrame(rows)
    df_abl["delta_f1_vs_full"] = df_abl["f1"] - ref_f1
    return df_abl


# ==============================================================================
# LEAVE-ONE-ATTACK-TYPE-OUT (LOAO) GENERALISATION
# ==============================================================================


def run_loao_generalization(
    df: pd.DataFrame,
    snapshots: Dict[str, List[WindowSnapshot]],
    scaled_data: Dict[str, List[WindowGraphData]],
    role_map: Dict[str, str],
    ext_nodes: set[str],
    t_train_end: float,
    t_val_end: float,
    t_max: float,
    cfg: PipelineConfig,
    device: torch.device,
    logger: logging.Logger,
) -> pd.DataFrame:
    """Evaluate zero-shot recall on attack categories withheld completely from training/validation."""
    logger.info("Running Leave-One-Attack-Type-Out (LOAO) generalisation study...")
    train_attacks = np.concatenate([s.attack_types for s in snapshots["train"]])
    test_attacks = np.concatenate([s.attack_types for s in snapshots["test"]])
    val_hours = _snapshots_duration_hours(snapshots["val"])

    # Pick up to top 5 non-benign attack categories present in both train and test
    tr_counts = pd.Series(train_attacks[train_attacks != "Benign"]).value_counts()
    te_counts = pd.Series(test_attacks[test_attacks != "Benign"]).value_counts()
    common_attacks = [a for a in te_counts.index if te_counts[a] >= 5 and tr_counts.get(a, 0) >= 5][:5]

    if not common_attacks:
        logger.warning("No common attack categories (>=5 flows in train & test) for LOAO; skipping.")
        return pd.DataFrame()

    node_dim = scaled_data["train"][0].x.size(1)
    edge_dim = scaled_data["train"][0].flow_edge_attr.size(1)

    # Full-model baseline on test split for seen reference
    full_gcn = train_neural_model(
        NetFlowEdgeGCN(node_dim, edge_dim, cfg.hidden_dim, cfg.num_layers, cfg.dropout, cfg.use_residual_self),
        scaled_data["train"],
        scaled_data["val"],
        cfg,
        device,
        seed=cfg.seed,
    )
    full_vp, full_vy = predict_neural_probs(full_gcn, scaled_data["val"], device, cfg.batch_windows)
    full_tp, _ = predict_neural_probs(full_gcn, scaled_data["test"], device, cfg.batch_windows)
    full_th, _ = calibrate_thresholds(full_vp, full_vy, val_hours, cfg.alert_budget_per_hour)

    rows: List[Dict[str, Any]] = []
    for atk in common_attacks:
        # Remove attack `atk` from training & validation period before graph construction
        keep_mask = (df["timestamp_s"].values >= t_val_end) | (df["attack_type"].values != atk)
        df_wo = df.loc[keep_mask].reset_index(drop=True)
        snaps_wo = build_sliding_window_snapshots(
            df_wo, cfg, role_map, ext_nodes, t_train_end, t_val_end, t_max, logger, max_windows_per_split=400
        )
        if not snaps_wo["train"] or not snaps_wo["val"]:
            continue
        _, _, data_wo = fit_and_apply_scalers(snaps_wo)
        if sum(int(d.flow_y.sum()) for d in data_wo["train"]) == 0:
            continue

        model_wo = train_neural_model(
            NetFlowEdgeGCN(node_dim, edge_dim, cfg.hidden_dim, cfg.num_layers, cfg.dropout, cfg.use_residual_self),
            data_wo["train"],
            data_wo["val"],
            cfg,
            device,
            seed=cfg.seed,
        )
        wo_vp, wo_vy = predict_neural_probs(model_wo, data_wo["val"], device, cfg.batch_windows)
        wo_tp, _ = predict_neural_probs(model_wo, scaled_data["test"], device, cfg.batch_windows)
        wo_th, _ = calibrate_thresholds(wo_vp, wo_vy, _snapshots_duration_hours(snaps_wo["val"]), cfg.alert_budget_per_hour)

        # Evaluate specifically on Benign + held-out attack `atk` in test edges
        eval_mask = (test_attacks == "Benign") | (test_attacks == atk)
        y_sub = (test_attacks[eval_mask] == atk).astype(np.int64)
        p_seen = full_tp[eval_mask]
        p_unseen = wo_tp[eval_mask]

        rec_seen = float(np.mean(p_seen[y_sub == 1] >= full_th))
        rec_unseen = float(np.mean(p_unseen[y_sub == 1] >= wo_th))
        pr_seen = float(average_precision_score(y_sub, p_seen))
        pr_unseen = float(average_precision_score(y_sub, p_unseen))

        rows.append(
            {
                "held_out_attack": atk,
                "test_attack_edges": int(np.sum(y_sub == 1)),
                "seen_recall": rec_seen,
                "unseen_recall": rec_unseen,
                "recall_drop": rec_seen - rec_unseen,
                "seen_pr_auc": pr_seen,
                "unseen_pr_auc": pr_unseen,
            }
        )

    return pd.DataFrame(rows)


# ==============================================================================
# LATENCY & SCALABILITY BENCHMARK
# ==============================================================================


def run_scalability_benchmark(
    node_dim: int,
    edge_dim: int,
    cfg: PipelineConfig,
    device: torch.device,
    logger: logging.Logger,
) -> pd.DataFrame:
    """Measure per-window build + inference latency, throughput, and memory on Zipf graphs."""
    logger.info("Running latency & scalability benchmark...")
    candidate_scales = [(100, 1000), (1000, 10000), (10000, 100000), (50000, 500000)]
    scales = [(v, e) for v, e in candidate_scales if v <= cfg.max_scale_nodes]
    if not scales:
        scales = [(100, 1000), (1000, 10000)]

    gcn = NetFlowEdgeGCN(node_dim, edge_dim, cfg.hidden_dim, 2, cfg.dropout, cfg.use_residual_self).to(device).eval()
    gat = NetFlowEdgeGAT(node_dim, edge_dim, cfg.hidden_dim, heads=4, dropout=cfg.dropout).to(device).eval()
    mlp = GraphFreeMLP(node_dim, edge_dim, cfg.hidden_dim, cfg.dropout).to(device).eval()

    rng = np.random.default_rng(cfg.seed)
    rows: List[Dict[str, Any]] = []

    for n_nodes, n_edges in scales:
        # Zipf destination skew (alpha ~ 1.1) mimicking enterprise server hubs
        ranks = np.arange(1, n_nodes + 1, dtype=np.float64)
        probs = (ranks ** -1.1)
        probs /= probs.sum()

        src_u = rng.integers(0, n_nodes, size=n_edges, dtype=np.int64)
        dst_v = rng.choice(n_nodes, size=n_edges, replace=True, p=probs).astype(np.int64)
        x_np = rng.normal(0.0, 1.0, size=(n_nodes, node_dim)).astype(np.float32)
        e_np = rng.normal(0.0, 1.0, size=(n_edges, edge_dim)).astype(np.float32)

        def _build_graph() -> WindowGraphData:
            pairs = src_u * n_nodes + dst_v
            uniq_p, mp_cnt = np.unique(pairs, return_counts=True)
            mp_u = uniq_p // n_nodes
            mp_v = uniq_p % n_nodes
            return WindowGraphData(
                x=torch.from_numpy(x_np),
                edge_index=torch.from_numpy(np.vstack([mp_u, mp_v])),
                edge_weight=torch.from_numpy(np.log1p(mp_cnt.astype(np.float32))),
                flow_edge_index=torch.from_numpy(np.vstack([src_u, dst_v])),
                flow_edge_attr=torch.from_numpy(e_np),
                num_nodes=n_nodes,
            )

        # Warm-up + 5 timed runs
        build_times, gcn_times, gat_times, mlp_times = [], [], [], []
        tracemalloc.start()
        for _ in range(5):
            t0 = time.perf_counter()
            d = _build_graph().to(device)
            t1 = time.perf_counter()
            with torch.no_grad():
                _ = gcn(d)
                t2 = time.perf_counter()
                _ = gat(d)
                t3 = time.perf_counter()
                _ = mlp(d)
                t4 = time.perf_counter()
            build_times.append((t1 - t0) * 1000.0)
            gcn_times.append((t2 - t1) * 1000.0)
            gat_times.append((t3 - t2) * 1000.0)
            mlp_times.append((t4 - t3) * 1000.0)
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        b_ms = float(np.median(build_times))
        gcn_inf = float(np.median(gcn_times))
        gat_inf = float(np.median(gat_times))
        mlp_inf = float(np.median(mlp_times))
        gcn_tot = b_ms + gcn_inf
        rows.append(
            {
                "num_nodes": n_nodes,
                "num_edges": n_edges,
                "graph_build_ms": b_ms,
                "gcn_infer_ms": gcn_inf,
                "gcn_total_ms": gcn_tot,
                "gat_total_ms": b_ms + gat_inf,
                "mlp_total_ms": b_ms + mlp_inf,
                "gcn_throughput_flows_per_s": float(n_edges / max(gcn_tot / 1000.0, 1e-6)),
                "peak_traced_mem_mb": float(peak_bytes / (1024.0 * 1024.0)),
            }
        )

    df_scale = pd.DataFrame(rows)
    if len(df_scale) >= 2:
        beta = float(np.polyfit(np.log(df_scale["num_edges"]), np.log(df_scale["gcn_total_ms"]), 1)[0])
        df_scale["scaling_exponent_beta"] = beta
    else:
        df_scale["scaling_exponent_beta"] = 1.0
    return df_scale


# ==============================================================================
# ADVERSARIAL EVASION & AUGMENTATION ROBUSTNESS
# ==============================================================================


def _apply_problem_space_evasion(
    df_seg: pd.DataFrame, strategy: str, rng: np.random.Generator
) -> pd.DataFrame:
    """Apply problem-space evasion perturbations strictly to malicious flows."""
    df_ev = df_seg.copy()
    atk_idx = np.where(df_ev["label"].values == 1)[0]
    if len(atk_idx) == 0 or strategy == "clean":
        return df_ev

    benign_sub = df_ev[df_ev["label"] == 0]
    if len(benign_sub) == 0:
        benign_sub = df_ev

    if strategy in ("burst_frag_x3", "combined"):
        # Space successive attack flows across separate 60s windows inside the segment bounds
        t_vals = df_ev["timestamp_s"].values.copy()
        t_lo = float(np.min(t_vals))
        t_hi = float(np.max(t_vals))
        span = max(1.0, t_hi - t_lo)
        shifts = np.arange(len(atk_idx), dtype=np.float64) * 185.0
        t_vals[atk_idx] = t_lo + np.mod((t_vals[atk_idx] - t_lo) + shifts, span)
        df_ev["timestamp_s"] = t_vals

    if strategy in ("port_blend_50", "port_blend_100", "combined"):
        frac = 1.0 if strategy == "port_blend_100" else 0.5
        n_pick = max(1, int(len(atk_idx) * frac))
        chosen = rng.choice(atk_idx, size=n_pick, replace=False)
        ports = df_ev["dst_port"].values.copy()
        ports[chosen] = rng.choice([443, 80, 53, 1433], size=n_pick)
        df_ev["dst_port"] = ports

    if strategy in ("feature_mimicry", "combined"):
        # Shape duration and packet/byte counters toward benign distribution + seen pairs
        sample_b = benign_sub.sample(n=len(atk_idx), replace=True, random_state=int(rng.integers(0, 10000)))
        for col in ("duration_s", "in_bytes", "out_bytes", "in_pkts", "out_pkts"):
            vals = df_ev[col].values.copy()
            vals[atk_idx] = sample_b[col].values
            df_ev[col] = vals

    if strategy in ("chaff_10", "combined"):
        # Emit benign-labeled decoy flows from compromised source hosts
        comp_hosts = pd.unique(df_ev.iloc[atk_idx]["src_ip"].values)
        all_dsts = pd.unique(df_ev["dst_ip"].values)
        n_decoy = min(len(comp_hosts) * 10, max(50, len(atk_idx)))
        decoy_sample = benign_sub.sample(n=n_decoy, replace=True, random_state=int(rng.integers(0, 10000))).copy()
        decoy_sample["src_ip"] = rng.choice(comp_hosts, size=n_decoy, replace=True)
        decoy_sample["dst_ip"] = rng.choice(all_dsts, size=n_decoy, replace=True)
        decoy_sample["timestamp_s"] = rng.choice(df_ev.iloc[atk_idx]["timestamp_s"].values, size=n_decoy, replace=True)
        decoy_sample["label"] = 0
        decoy_sample["attack_type"] = "Benign"
        df_ev = pd.concat([df_ev, decoy_sample], ignore_index=True)

    return df_ev.sort_values("timestamp_s", kind="mergesort").reset_index(drop=True)


def run_adversarial_robustness(
    df: pd.DataFrame,
    snapshots: Dict[str, List[WindowSnapshot]],
    scaled_data: Dict[str, List[WindowGraphData]],
    role_map: Dict[str, str],
    ext_nodes: set[str],
    t_train_end: float,
    t_val_end: float,
    t_max: float,
    cfg: PipelineConfig,
    device: torch.device,
    logger: logging.Logger,
) -> pd.DataFrame:
    """Evaluate clean-trained GCN vs adversarially-augmented GCN under test-time evasion."""
    logger.info("Running problem-space adversarial evasion & augmentation study...")
    rng = np.random.default_rng(cfg.seed + 77)
    node_dim = scaled_data["train"][0].x.size(1)
    edge_dim = scaled_data["train"][0].flow_edge_attr.size(1)
    val_hours = _snapshots_duration_hours(snapshots["val"])
    test_hours = _snapshots_duration_hours(snapshots["test"])

    # Clean GCN
    clean_gcn = train_neural_model(
        NetFlowEdgeGCN(node_dim, edge_dim, cfg.hidden_dim, cfg.num_layers, cfg.dropout, cfg.use_residual_self),
        scaled_data["train"],
        scaled_data["val"],
        cfg,
        device,
        seed=cfg.seed,
    )
    vp_c, vy_c = predict_neural_probs(clean_gcn, scaled_data["val"], device, cfg.batch_windows)
    th_clean, _ = calibrate_thresholds(vp_c, vy_c, val_hours, cfg.alert_budget_per_hour)

    # Adversarially augmented GCN: augment training segment only with mixed evasion
    df_train_only = df[df["timestamp_s"] < t_train_end].copy()
    df_train_ev = _apply_problem_space_evasion(df_train_only, "combined", rng)
    # Build snapshots on augmented training data by shifting timestamps after train or merging snapshots
    snaps_aug_only = build_sliding_window_snapshots(
        df_train_ev,
        cfg,
        role_map,
        ext_nodes,
        t_train_end=float(df_train_ev["timestamp_s"].max()) + 1.0,
        t_val_end=float(df_train_ev["timestamp_s"].max()) + 2.0,
        t_max=float(df_train_ev["timestamp_s"].max()),
        logger=logger,
        max_windows_per_split=250,
    )
    # Transform augmented training windows with the same scaler
    node_scaler, edge_scaler, _ = fit_and_apply_scalers(snapshots)
    aug_train_data: List[WindowGraphData] = list(scaled_data["train"])
    for s in snaps_aug_only["train"]:
        xs = node_scaler.transform(np.nan_to_num(s.raw_node_features, nan=0.0)).astype(np.float32)
        es = edge_scaler.transform(np.nan_to_num(s.raw_edge_features, nan=0.0)).astype(np.float32)
        mp_e = edge_scaler.transform(np.nan_to_num(s.data.mp_edge_attr.numpy(), nan=0.0)).astype(np.float32)
        aug_train_data.append(
            WindowGraphData(
                x=torch.from_numpy(xs),
                edge_index=s.data.edge_index.clone(),
                edge_weight=s.data.edge_weight.clone(),
                mp_edge_attr=torch.from_numpy(mp_e),
                flow_edge_index=s.data.flow_edge_index.clone(),
                flow_edge_attr=torch.from_numpy(es),
                flow_y=s.data.flow_y.clone(),
                num_nodes=s.data.num_nodes,
            )
        )

    aug_gcn = train_neural_model(
        NetFlowEdgeGCN(node_dim, edge_dim, cfg.hidden_dim, cfg.num_layers, cfg.dropout, cfg.use_residual_self),
        aug_train_data,
        scaled_data["val"],
        cfg,
        device,
        seed=cfg.seed,
    )
    vp_a, vy_a = predict_neural_probs(aug_gcn, scaled_data["val"], device, cfg.batch_windows)
    th_aug, _ = calibrate_thresholds(vp_a, vy_a, val_hours, cfg.alert_budget_per_hour)

    strategies = ["clean", "burst_frag_x3", "port_blend_50", "port_blend_100", "chaff_10", "feature_mimicry", "combined"]
    rows: List[Dict[str, Any]] = []
    clean_base_f1, aug_base_f1 = None, None

    df_pre_test = df[df["timestamp_s"] < t_val_end + cfg.resolved_buffer_sec()]
    df_test_only = df[df["timestamp_s"] >= t_val_end + cfg.resolved_buffer_sec()]

    for strat in strategies:
        if strat == "clean":
            test_data_ev = scaled_data["test"]
        else:
            df_ev_test = _apply_problem_space_evasion(df_test_only, strat, rng)
            df_merged = pd.concat([df_pre_test, df_ev_test], ignore_index=True).sort_values("timestamp_s", kind="mergesort").reset_index(drop=True)
            ev_snaps = build_sliding_window_snapshots(
                df_merged, cfg, role_map, ext_nodes, t_train_end, t_val_end, float(df_merged["timestamp_s"].max()), logger, max_windows_per_split=300
            )
            test_data_ev = []
            for s in ev_snaps["test"]:
                xs = node_scaler.transform(np.nan_to_num(s.raw_node_features, nan=0.0)).astype(np.float32)
                es = edge_scaler.transform(np.nan_to_num(s.raw_edge_features, nan=0.0)).astype(np.float32)
                mp_e = edge_scaler.transform(np.nan_to_num(s.data.mp_edge_attr.numpy(), nan=0.0)).astype(np.float32)
                test_data_ev.append(
                    WindowGraphData(
                        x=torch.from_numpy(xs),
                        edge_index=s.data.edge_index.clone(),
                        edge_weight=s.data.edge_weight.clone(),
                        mp_edge_attr=torch.from_numpy(mp_e),
                        flow_edge_index=s.data.flow_edge_index.clone(),
                        flow_edge_attr=torch.from_numpy(es),
                        flow_y=s.data.flow_y.clone(),
                        num_nodes=s.data.num_nodes,
                    )
                )

        if not test_data_ev:
            continue

        tp_c, yt_ev = predict_neural_probs(clean_gcn, test_data_ev, device, cfg.batch_windows)
        tp_a, _ = predict_neural_probs(aug_gcn, test_data_ev, device, cfg.batch_windows)
        m_c = compute_classification_metrics(yt_ev, tp_c, th_clean, test_hours)
        m_a = compute_classification_metrics(yt_ev, tp_a, th_aug, test_hours)

        if clean_base_f1 is None:
            clean_base_f1 = max(m_c["f1"], 1e-6)
        if aug_base_f1 is None:
            aug_base_f1 = max(m_a["f1"], 1e-6)

        rows.append(
            {
                "strategy": strat,
                "clean_gcn_f1": m_c["f1"],
                "clean_gcn_retention": m_c["f1"] / clean_base_f1,
                "clean_gcn_fpr_pct": m_c["fpr_pct"],
                "aug_gcn_f1": m_a["f1"],
                "aug_gcn_retention": m_a["f1"] / aug_base_f1,
                "aug_gcn_fpr_pct": m_a["fpr_pct"],
            }
        )

    return pd.DataFrame(rows)


# ==============================================================================
# DRIFT DETECTION & RETRAINING SIMULATION (ALGORITHM 3)
# ==============================================================================


def _compute_psi(ref: np.ndarray, cur: np.ndarray, n_bins: int = 10) -> float:
    """Compute Population Stability Index (Eq. 7) on reference decile bins."""
    if len(ref) == 0 or len(cur) == 0:
        return 0.0
    qs = np.unique(np.quantile(ref, np.linspace(0.0, 1.0, n_bins + 1)))
    if len(qs) < 3:
        return 0.0
    qs[0] = -np.inf
    qs[-1] = np.inf
    ref_cnt, _ = np.histogram(ref, bins=qs)
    cur_cnt, _ = np.histogram(cur, bins=qs)
    r_share = np.maximum(ref_cnt / max(1.0, float(ref_cnt.sum())), 1e-4)
    q_share = np.maximum(cur_cnt / max(1.0, float(cur_cnt.sum())), 1e-4)
    return float(np.sum((q_share - r_share) * np.log(q_share / r_share)))


def run_drift_simulation(
    df: pd.DataFrame,
    snapshots: Dict[str, List[WindowSnapshot]],
    scaled_data: Dict[str, List[WindowGraphData]],
    role_map: Dict[str, str],
    ext_nodes: set[str],
    t_train_end: float,
    t_val_end: float,
    cfg: PipelineConfig,
    device: torch.device,
    logger: logging.Logger,
) -> pd.DataFrame:
    """Simulate benign baseline drift in later traffic, detect via D1/D2, and recover via SOC-verdict replay."""
    logger.info("Running concept-drift detection & SOC-verdict retraining simulation...")
    rng = np.random.default_rng(cfg.seed + 123)
    node_dim = scaled_data["train"][0].x.size(1)
    edge_dim = scaled_data["train"][0].flow_edge_attr.size(1)
    val_hours = _snapshots_duration_hours(snapshots["val"])

    model = train_neural_model(
        NetFlowEdgeGCN(node_dim, edge_dim, cfg.hidden_dim, cfg.num_layers, cfg.dropout, cfg.use_residual_self),
        scaled_data["train"],
        scaled_data["val"],
        cfg,
        device,
        seed=cfg.seed,
    )
    vp, vy = predict_neural_probs(model, scaled_data["val"], device, cfg.batch_windows)
    th_init, _ = calibrate_thresholds(vp, vy, val_hours, cfg.alert_budget_per_hour)

    # Calibration rejected benign alert count a_0 (scaled to 1 hour)
    a0_raw = int(np.sum((vp >= th_init) & (vy == 0)))
    a0_hr = max(1, int(round(a0_raw / max(val_hours, 0.25))))

    # Divide test timeline into pre-drift (first 30%) and post-drift (remaining 70%: adapt 35% + eval 35%)
    df_pre_test = df[df["timestamp_s"] < t_val_end + cfg.resolved_buffer_sec()].copy()
    df_test = df[df["timestamp_s"] >= t_val_end + cfg.resolved_buffer_sec()].copy()
    if len(df_test) < 30:
        logger.warning("Too few test flows for drift simulation.")
        return pd.DataFrame()

    t0_te = float(df_test["timestamp_s"].min())
    t1_te = float(df_test["timestamp_s"].max())
    t_shift = t0_te + 0.40 * (t1_te - t0_te)
    pos_test_times = df_test.loc[df_test["label"] == 1, "timestamp_s"].values
    if len(pos_test_times) >= 4:
        # Ensure pre-drift segment covers early test attacks before drift starts
        first_atk_quarter = float(np.quantile(pos_test_times, 0.30)) + cfg.window_sec + 1.0
        t_shift = min(t0_te + 0.50 * (t1_te - t0_te), max(t_shift, first_atk_quarter))
    t_eval_start = t_shift + 0.50 * (t1_te - t_shift)

    # Inject benign baseline change after t_shift: new SMB backup fan-out + admin RDP surge
    df_test_pre = df_test[df_test["timestamp_s"] < t_shift].copy()
    df_test_post = df_test[df_test["timestamp_s"] >= t_shift].copy()
    hosts_pool = list(pd.unique(np.concatenate([df_test["src_ip"].values, df_test["dst_ip"].values])))
    if len(hosts_pool) >= 4:
        backup_srv = hosts_pool[0]
        targets = hosts_pool[1 : min(len(hosts_pool), 12)]
        n_drift_flows = max(80, int(0.15 * len(df_test_post)))
        drift_times = rng.uniform(t_shift, t1_te, size=n_drift_flows)
        drift_rows = pd.DataFrame(
            {
                "timestamp_s": drift_times,
                "src_ip": [backup_srv] * n_drift_flows,
                "dst_ip": rng.choice(targets, size=n_drift_flows, replace=True),
                "dst_port": rng.choice([445, 3389, 5985], size=n_drift_flows, p=[0.6, 0.25, 0.15]),
                "protocol": np.full(n_drift_flows, 6, dtype=np.int64),
                "duration_s": rng.uniform(0.2, 3.0, size=n_drift_flows),
                "in_bytes": rng.uniform(1500, 12000, size=n_drift_flows),
                "out_bytes": rng.uniform(1200, 9000, size=n_drift_flows),
                "in_pkts": rng.integers(5, 25, size=n_drift_flows).astype(np.float64),
                "out_pkts": rng.integers(4, 22, size=n_drift_flows).astype(np.float64),
                "tcp_flags": np.full(n_drift_flows, 27, dtype=np.int64),
                "label": np.zeros(n_drift_flows, dtype=np.int64),
                "attack_type": ["Benign"] * n_drift_flows,
            }
        )
        df_test_post = pd.concat([df_test_post, drift_rows], ignore_index=True)

    df_drift_full = (
        pd.concat([df_pre_test, df_test_pre, df_test_post], ignore_index=True)
        .sort_values("timestamp_s", kind="mergesort")
        .reset_index(drop=True)
    )
    drift_snaps = build_sliding_window_snapshots(
        df_drift_full, cfg, role_map, ext_nodes, t_train_end, t_val_end, float(df_drift_full["timestamp_s"].max()), logger, max_windows_per_split=400
    )

    node_scaler, edge_scaler, scaled_drift = fit_and_apply_scalers(
        {"train": snapshots["train"], "val": snapshots["val"], "test": drift_snaps["test"]}
    )
    test_snaps_d = drift_snaps["test"]
    test_data_d = scaled_drift["test"]

    pre_idx = [i for i, s in enumerate(test_snaps_d) if s.w_end <= t_shift]
    adapt_idx = [i for i, s in enumerate(test_snaps_d) if t_shift <= s.w_start < t_eval_start]
    eval_idx = [i for i, s in enumerate(test_snaps_d) if s.w_start >= t_eval_start]

    if not pre_idx or not adapt_idx or not eval_idx:
        logger.warning("Insufficient window segmentation for drift simulation.")
        return pd.DataFrame()

    # D1 Binomial test & D2 PSI in adaptation period
    adapt_data = [test_data_d[i] for i in adapt_idx]
    adapt_probs, adapt_y = predict_neural_probs(model, adapt_data, device, cfg.batch_windows)
    adapt_hours = max(_snapshots_duration_hours([test_snaps_d[i] for i in adapt_idx]), 0.1)
    a_h_raw = int(np.sum((adapt_probs >= th_init) & (adapt_y == 0)))
    a_h_hr = int(round(a_h_raw / adapt_hours))
    p_binom = float(binomtest(a_h_hr, max(1, a_h_hr + a0_hr), p=0.5, alternative="greater").pvalue)

    ref_e = np.vstack([d.flow_edge_attr.numpy() for d in scaled_drift["train"]])
    cur_e = np.vstack([d.flow_edge_attr.numpy() for d in adapt_data])
    ref_n = np.vstack([d.x.numpy() for d in scaled_drift["train"]])
    cur_n = np.vstack([d.x.numpy() for d in adapt_data])
    psi_scores = {EDGE_FEATURE_NAMES[j]: _compute_psi(ref_e[:, j], cur_e[:, j]) for j in range(len(EDGE_FEATURE_NAMES))}
    for j, nname in enumerate(NODE_FEATURE_NAMES):
        psi_scores[nname] = _compute_psi(ref_n[:, j], cur_n[:, j])
    top_psi = sorted(psi_scores.items(), key=lambda kv: kv[1], reverse=True)[:3]
    top_psi_str = "; ".join(f"{k}={v:.3f}" for k, v in top_psi)

    # Pre-drift & Post-drift (no retrain) metrics
    pre_data = [test_data_d[i] for i in pre_idx]
    eval_data = [test_data_d[i] for i in eval_idx]
    pre_p, pre_y = predict_neural_probs(model, pre_data, device, cfg.batch_windows)
    eval_p_no, eval_y = predict_neural_probs(model, eval_data, device, cfg.batch_windows)

    m_pre = compute_classification_metrics(pre_y, pre_p, th_init, _snapshots_duration_hours([test_snaps_d[i] for i in pre_idx]))
    m_post_no = compute_classification_metrics(eval_y, eval_p_no, th_init, _snapshots_duration_hours([test_snaps_d[i] for i in eval_idx]))

    # Retrain on original training replay + SOC-verdict-labeled adaptation windows (PU approximation)
    adapt_soc_data: List[WindowGraphData] = []
    for w_d in adapt_data:
        with torch.no_grad():
            p_w = F.softmax(model(w_d.to(device)), dim=-1)[:, 1].cpu().numpy()
        y_true_w = w_d.flow_y.numpy()
        # Analyst verdict only on alerted edges; unalerted treated as benign (0)
        y_verdict = np.where(p_w >= th_init, y_true_w, 0).astype(np.int64)
        adapt_soc_data.append(
            WindowGraphData(
                x=w_d.x.clone(),
                edge_index=w_d.edge_index.clone(),
                edge_weight=w_d.edge_weight.clone(),
                mp_edge_attr=w_d.mp_edge_attr.clone(),
                flow_edge_index=w_d.flow_edge_index.clone(),
                flow_edge_attr=w_d.flow_edge_attr.clone(),
                flow_y=torch.from_numpy(y_verdict),
                num_nodes=w_d.num_nodes,
            )
        )

    split_cut = max(1, int(0.75 * len(adapt_soc_data)))
    retrain_train = list(scaled_drift["train"]) + adapt_soc_data[:split_cut]
    retrain_val = list(scaled_drift["val"]) + adapt_soc_data[split_cut:]
    retrained = train_neural_model(
        NetFlowEdgeGCN(node_dim, edge_dim, cfg.hidden_dim, cfg.num_layers, cfg.dropout, cfg.use_residual_self),
        retrain_train,
        retrain_val,
        cfg,
        device,
        seed=cfg.seed,
    )
    rv_p, rv_y = predict_neural_probs(retrained, retrain_val, device, cfg.batch_windows)
    th_new, _ = calibrate_thresholds(rv_p, rv_y, val_hours, cfg.alert_budget_per_hour)
    eval_p_ret, _ = predict_neural_probs(retrained, eval_data, device, cfg.batch_windows)
    m_post_ret = compute_classification_metrics(eval_y, eval_p_ret, th_new, _snapshots_duration_hours([test_snaps_d[i] for i in eval_idx]))

    return pd.DataFrame(
        [
            {"condition": "Pre-drift (original model)", "d1_binom_p": 1.0, "top_psi_features": "-", **m_pre},
            {"condition": "Post-drift (no retraining)", "d1_binom_p": p_binom, "top_psi_features": top_psi_str, **m_post_no},
            {"condition": "Post-drift (SOC-verdict retrained)", "d1_binom_p": p_binom, "top_psi_features": top_psi_str, **m_post_ret},
        ]
    )


# ==============================================================================
# INCIDENT AGGREGATION & EXPLANATIONS
# ==============================================================================


def aggregate_and_explain_incidents(
    model: NetFlowEdgeGCN,
    test_snapshots: List[WindowSnapshot],
    test_scaled: List[WindowGraphData],
    train_scaled: List[WindowGraphData],
    df_raw: pd.DataFrame,
    threshold: float,
    device: torch.device,
    gap_sec: float = 120.0,
    top_k_incidents: int = 10,
) -> List[Dict[str, Any]]:
    """Merge flagged edges into time/host-connected incidents with feature & neighbor explanations."""
    model.eval()
    # Benign reference baseline in standardized space
    x_tr = torch.cat([d.x for d in train_scaled], dim=0).numpy()
    y_tr_edge = torch.cat([d.flow_y for d in train_scaled], dim=0).numpy()
    e_tr = torch.cat([d.flow_edge_attr for d in train_scaled], dim=0).numpy()
    benign_e_mean = np.mean(e_tr[y_tr_edge == 0], axis=0) if np.any(y_tr_edge == 0) else np.zeros(e_tr.shape[1])
    benign_n_mean = np.mean(x_tr, axis=0)

    # Collect flagged flow alerts (deduplicate by global flow index, keeping peak window score)
    best_per_flow: Dict[int, Dict[str, Any]] = {}
    with torch.no_grad():
        for snap, d_sc in zip(test_snapshots, test_scaled):
            d_dev = d_sc.to(device)
            probs = F.softmax(model(d_dev), dim=-1)[:, 1].cpu().numpy()
            flagged = np.where(probs >= threshold)[0]
            if len(flagged) == 0:
                continue

            # Normalized GCN adjacency weights (Eq. 2) for neighbor contribution explanation
            norm_ei, norm_ew = gcn_norm(
                d_sc.edge_index, d_sc.edge_weight, num_nodes=d_sc.num_nodes, add_self_loops=True, dtype=torch.float32
            )
            src_mp = norm_ei[0].numpy()
            dst_mp = norm_ei[1].numpy()
            w_mp = norm_ew.numpy()

            x_sc_np = d_sc.x.numpy()
            e_sc_np = d_sc.flow_edge_attr.numpy()
            u_arr = d_sc.flow_edge_index[0].numpy()
            v_arr = d_sc.flow_edge_index[1].numpy()

            for e_pos in flagged:
                f_idx = int(snap.flow_indices[e_pos])
                score = float(probs[e_pos])
                if f_idx in best_per_flow and best_per_flow[f_idx]["score"] >= score:
                    continue

                u_loc = int(u_arr[e_pos])
                v_loc = int(v_arr[e_pos])
                u_ip = snap.local_ips[u_loc]
                v_ip = snap.local_ips[v_loc]

                # Top deviating standardized features (edge + source node + dest node)
                devs: List[Tuple[str, float, float]] = []
                for j, fname in enumerate(EDGE_FEATURE_NAMES):
                    dz = float(e_sc_np[e_pos, j] - benign_e_mean[j])
                    devs.append((f"edge.{fname}", dz, float(snap.raw_edge_features[e_pos, j])))
                for j, fname in enumerate(NODE_FEATURE_NAMES[:10]):
                    dz_u = float(x_sc_np[u_loc, j] - benign_n_mean[j])
                    devs.append((f"src.{fname}", dz_u, float(snap.raw_node_features[u_loc, j])))
                devs.sort(key=lambda item: abs(item[1]), reverse=True)
                top_feats = [
                    {"feature": fn, "z_deviation": round(dz, 3), "raw_value": round(rv, 3)}
                    for fn, dz, rv in devs[:5]
                ]

                # Top contributing graph neighbors via normalized adjacency weight
                def _top_neighbors(node_loc: int) -> List[Dict[str, Any]]:
                    mask = (dst_mp == node_loc) & (src_mp != node_loc)
                    if not np.any(mask):
                        return []
                    nb_ids = src_mp[mask]
                    nb_ws = w_mp[mask]
                    order = np.argsort(-nb_ws)[:3]
                    return [
                        {"host": snap.local_ips[int(nb_ids[k])], "norm_weight": round(float(nb_ws[k]), 4)}
                        for k in order
                    ]

                row = df_raw.iloc[f_idx]
                src_depth = float(snap.raw_node_features[u_loc, NODE_FEATURE_NAMES.index("chain_depth")])
                dst_depth = float(snap.raw_node_features[v_loc, NODE_FEATURE_NAMES.index("chain_depth")])
                best_per_flow[f_idx] = {
                    "flow_index": f_idx,
                    "timestamp_s": round(float(row["timestamp_s"]), 2),
                    "src_ip": u_ip,
                    "dst_ip": v_ip,
                    "dst_port": int(row["dst_port"]),
                    "score": round(score, 4),
                    "true_label": int(row["label"]),
                    "attack_type": str(row["attack_type"]),
                    "chain_depth": int(max(src_depth, dst_depth)),
                    "top_deviating_features": top_feats,
                    "src_top_neighbors": _top_neighbors(u_loc),
                    "dst_top_neighbors": _top_neighbors(v_loc),
                }

    alerts = sorted(best_per_flow.values(), key=lambda a: a["timestamp_s"])
    if not alerts:
        return []

    # Merge alerts into incidents by shared host and time proximity (Section 5.9)
    parent = list(range(len(alerts)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    host_last: Dict[str, List[int]] = defaultdict(list)
    for idx, al in enumerate(alerts):
        for h in (al["src_ip"], al["dst_ip"]):
            for prev in reversed(host_last[h]):
                if al["timestamp_s"] - alerts[prev]["timestamp_s"] <= gap_sec:
                    union(prev, idx)
                else:
                    break
            host_last[h].append(idx)

    groups: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for idx, al in enumerate(alerts):
        groups[find(idx)].append(al)

    incidents: List[Dict[str, Any]] = []
    for grp in groups.values():
        grp_sorted = sorted(grp, key=lambda x: x["timestamp_s"])
        sum_score = sum(x["score"] for x in grp_sorted)
        max_depth = max(x["chain_depth"] for x in grp_sorted)
        hosts = sorted({x["src_ip"] for x in grp_sorted} | {x["dst_ip"] for x in grp_sorted})
        incidents.append(
            {
                "priority_score": round(sum_score + max_depth, 3),
                "start_s": grp_sorted[0]["timestamp_s"],
                "end_s": grp_sorted[-1]["timestamp_s"],
                "num_alerts": len(grp_sorted),
                "max_chain_depth": max_depth,
                "involved_hosts": hosts,
                "true_malicious_alerts": sum(x["true_label"] for x in grp_sorted),
                "hops": grp_sorted[:20],  # cap hop payload size per incident JSON
            }
        )

    incidents.sort(key=lambda inc: inc["priority_score"], reverse=True)
    top_incidents: List[Dict[str, Any]] = []
    for rank, inc in enumerate(incidents[:top_k_incidents], start=1):
        top_incidents.append({"incident_id": f"INC-{rank:03d}", **inc})
    return top_incidents


# ==============================================================================
# PLOTTING, CHECKPOINTING, & README EXPORT
# ==============================================================================


def save_plots(
    out_dir: Path,
    y_test: np.ndarray,
    probs_by_model: Dict[str, np.ndarray],
    best_gcn_metrics: Dict[str, Any],
    df_summary: pd.DataFrame,
    df_scale: Optional[pd.DataFrame],
) -> None:
    """Save PR curve, GCN confusion matrix, 10-seed comparison, and latency scaling plots."""
    plt.style.use("seaborn-v0_8-whitegrid")

    # 1. Precision-Recall Curves
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for mname, probs in probs_by_model.items():
        if len(probs) == 0 or len(np.unique(y_test)) < 2:
            continue
        prec, rec, _ = precision_recall_curve(y_test, probs)
        ap = average_precision_score(y_test, probs)
        lw = 2.4 if mname == "Proposed GCN" else 1.5
        ax.plot(rec, prec, lw=lw, label=f"{mname} (PR-AUC={ap:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Test-Split Precision-Recall Curves")
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "pr_curve.png", dpi=300)
    plt.close(fig)

    # 2. Confusion Matrix (Proposed GCN best seed)
    cm = np.array(
        [
            [best_gcn_metrics["tn"], best_gcn_metrics["fp"]],
            [best_gcn_metrics["fn"], best_gcn_metrics["tp"]],
        ]
    )
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Predicted Benign", "Predicted Malicious"])
    ax.set_yticklabels(["Actual Benign", "Actual Malicious"])
    thresh = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                f"{cm[i, j]:,}",
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=11,
                fontweight="bold",
            )
    ax.set_title(
        f"Proposed GCN Confusion Matrix\n(F1={best_gcn_metrics['f1']:.3f}, th={best_gcn_metrics['threshold']:.3f})",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png", dpi=300)
    plt.close(fig)

    # 3. Model Comparison (Multi-seed Mean +- Std F1 & PR-AUC)
    fig, ax = plt.subplots(figsize=(9, 5.2))
    models = df_summary["model"].tolist()
    x = np.arange(len(models))
    w = 0.36
    ax.bar(
        x - w / 2,
        df_summary["f1cal_f1_mean"],
        yerr=df_summary["f1cal_f1_std"],
        width=w,
        capsize=4,
        label="F1 (Malicious)",
        color="#2E86AB",
    )
    ax.bar(
        x + w / 2,
        df_summary["f1cal_pr_auc_mean"],
        yerr=df_summary["f1cal_pr_auc_std"],
        width=w,
        capsize=4,
        label="PR-AUC",
        color="#2A9D8F",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=20, ha="right", fontsize=9)
    ax.set_ylim(0.0, 1.13)
    ax.set_ylabel("Score (Mean ± SD)")
    ax.set_title(f"Multi-Seed Model Comparison ({int(df_summary['n_seeds'].iloc[0])} Seeds)")
    ax.legend(loc="upper center", ncol=2, frameon=True)
    fig.tight_layout()
    fig.savefig(out_dir / "model_comparison.png", dpi=300)
    plt.close(fig)

    # 4. Latency & Memory Scaling
    if df_scale is not None and not df_scale.empty:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.4))
        edges = df_scale["num_edges"].values
        ax1.loglog(edges, df_scale["gcn_total_ms"], "o-", label="GCN Total", lw=2)
        ax1.loglog(edges, df_scale["gat_total_ms"], "s--", label="GAT Total", lw=1.6)
        ax1.loglog(edges, df_scale["mlp_total_ms"], "^:", label="Graph-Free MLP", lw=1.6)
        ax1.set_xlabel("Flows per Window |E|")
        ax1.set_ylabel("Median Per-Window Latency (ms)")
        ax1.set_title(f"Latency Scaling (GCN beta={df_scale['scaling_exponent_beta'].iloc[0]:.2f})")
        ax1.legend()

        ax2.loglog(edges, df_scale["peak_traced_mem_mb"], "o-", color="#E76F51", lw=2)
        ax2.set_xlabel("Flows per Window |E|")
        ax2.set_ylabel("Traced Peak Memory (MB)")
        ax2.set_title("Memory Scaling vs. Window Size")
        fig.tight_layout()
        fig.savefig(out_dir / "latency_scaling.png", dpi=300)
        plt.close(fig)


def write_output_readme(
    out_dir: Path,
    cfg: PipelineConfig,
    source_desc: str,
    df_summary: pd.DataFrame,
    df_wilcoxon: pd.DataFrame,
) -> None:
    """Write a concise README documenting outputs and usage."""
    summary_md = df_summary[
        [
            "model",
            "n_seeds",
            "f1cal_precision_mean",
            "f1cal_recall_mean",
            "f1cal_f1_mean",
            "f1cal_f1_std",
            "f1cal_pr_auc_mean",
            "f1cal_mcc_mean",
            "f1cal_fpr_pct_mean",
            "f1cal_alerts_per_hr_mean",
        ]
    ].to_string(index=False)
    wilcoxon_md = df_wilcoxon.to_string(index=False) if not df_wilcoxon.empty else "N/A"

    text = f"""# Lateral Movement GCN Advanced Framework — Outputs

## Run Configuration
- **Data source**: `{source_desc}`
- **Rows loaded**: `{cfg.nrows if cfg.nrows else "all"}`
- **Window / Stride / Buffer**: `Δ={cfg.window_sec}s`, `s={cfg.stride_sec}s`, `buffer={cfg.resolved_buffer_sec()}s`
- **Model**: `{cfg.num_layers}-layer GCN`, `hidden_dim={cfg.hidden_dim}`, `residual_self={cfg.use_residual_self}`, `loss={cfg.loss_type}`
- **Seeds evaluated**: `{cfg.n_seeds}`

## Usage
```bash
python lateral_movement_gcn_advanced.py --nrows 50000 --n-seeds 10
python lateral_movement_gcn_advanced.py --csv path/to/netflow.csv --nrows 100000
python lateral_movement_gcn_advanced.py --synthetic --n-seeds 10
```

## Multi-Seed Model Comparison (F1-Calibrated)
```
{summary_md}
```

## Paired Wilcoxon Tests (Proposed GCN vs. Baselines)
```
{wilcoxon_md}
```

## Generated Artifacts
- `model_comparison_summary.csv` & `model_comparison_per_seed.csv`: Multi-seed results (F1-calibrated & alert-budget-calibrated).
- `wilcoxon_tests.csv`: Paired Wilcoxon signed-rank p-values and effect sizes.
- `ablations.csv`: Feature, layer-count, loss, residual-path, and window-length ablations.
- `loao_generalization.csv`: Leave-one-attack-type-out unseen recall & PR-AUC.
- `scalability_benchmark.csv`: Latency, throughput, memory, and scaling exponent `beta`.
- `adversarial_robustness.csv`: Clean vs. adversarially augmented GCN under evasion.
- `drift_simulation.csv`: Concept-drift detection (`D1`/`D2`) and SOC-verdict replay recovery.
- `incidents_explained.json`: Aggregated host/time incidents with top deviating features & neighbor weights.
- `gcn_lateral_movement_checkpoint.pt`: Best GCN weights, fitted scalers, role map, and calibrated thresholds.
- `pr_curve.png`, `confusion_matrix.png`, `model_comparison.png`, `latency_scaling.png`: Evaluation plots.
"""
    (out_dir / "README.md").write_text(text, encoding="utf-8")


# ==============================================================================
# CLI & MAIN ENTRY POINT
# ==============================================================================


def parse_args(argv: Optional[Sequence[str]] = None) -> PipelineConfig:
    parser = argparse.ArgumentParser(
        description="Graph-Based Learning for Real-Time Lateral Movement Detection on NetFlow Telemetry"
    )
    parser.add_argument("--csv", type=str, default=None, help="Path to CSV, .zip, or zip_path::member.csv")
    parser.add_argument("--nrows", type=int, default=50000, help="Max rows to read (<=0 for full CSV)")
    parser.add_argument("--synthetic", action="store_true", help="Run on built-in synthetic enterprise testbed")
    parser.add_argument("--output-dir", type=str, default="outputs_lateral_movement", help="Directory for outputs")
    parser.add_argument("--external-agg", choices=["auto", "always", "never"], default="auto")
    parser.add_argument("--window-sec", type=float, default=60.0)
    parser.add_argument("--stride-sec", type=float, default=10.0)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--no-residual-self", action="store_true", help="Disable residual self-feature path")
    parser.add_argument("--loss", choices=["weighted_ce", "focal"], default="weighted_ce")
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--alert-budget", type=float, default=10.0, help="Target benign false alerts/hour")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-seeds", type=int, default=10)
    parser.add_argument("--force-cpu", action="store_true")
    parser.add_argument("--max-scale-nodes", type=int, default=50000)
    parser.add_argument("--skip-ablations", action="store_true")
    parser.add_argument("--skip-loao", action="store_true")
    parser.add_argument("--skip-scalability", action="store_true")
    parser.add_argument("--skip-adversarial", action="store_true")
    parser.add_argument("--skip-drift", action="store_true")
    args = parser.parse_args(argv)

    return PipelineConfig(
        csv_path=args.csv,
        nrows=args.nrows,
        synthetic=args.synthetic,
        output_dir=args.output_dir,
        external_agg=args.external_agg,
        window_sec=args.window_sec,
        stride_sec=args.stride_sec,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        use_residual_self=not args.no_residual_self,
        loss_type=args.loss,
        lr=args.lr,
        epochs=args.epochs,
        patience=args.patience,
        alert_budget_per_hour=args.alert_budget,
        seed=args.seed,
        n_seeds=args.n_seeds,
        force_cpu=args.force_cpu,
        max_scale_nodes=args.max_scale_nodes,
        run_ablations=not args.skip_ablations,
        run_loao=not args.skip_loao,
        run_scalability=not args.skip_scalability,
        run_adversarial=not args.skip_adversarial,
        run_drift=not args.skip_drift,
    )


def main(argv: Optional[Sequence[str]] = None) -> None:
    cfg = parse_args(argv)
    out_dir = Path(cfg.output_dir)
    logger = setup_logging(out_dir)
    set_global_seed(cfg.seed)
    device = get_device(cfg.force_cpu)
    logger.info("Using device=%s | XGBoost native=%s", device, HAS_XGBOOST)

    mode, primary_path, zip_member = discover_netflow_source(cfg, logger)
    source_desc = f"{mode}:{primary_path or 'synthetic'}{'::' + zip_member if zip_member else ''}"

    df_raw, explicit_roles = load_and_normalize_netflow(mode, primary_path, zip_member, cfg, logger)
    df_proc, ext_nodes = apply_external_aggregation(df_raw, cfg.external_agg, logger)

    t_train_end, t_val_end, t_max = compute_chronological_boundaries(
        df_proc["timestamp_s"].values, cfg.train_ratio, cfg.val_ratio, cfg.resolved_buffer_sec()
    )
    df_train_only = df_proc[df_proc["timestamp_s"] < t_train_end]
    role_map = infer_host_roles_from_train(df_train_only, ext_nodes, explicit_roles)

    snapshots = build_sliding_window_snapshots(
        df_proc, cfg, role_map, ext_nodes, t_train_end, t_val_end, t_max, logger, max_windows_per_split=600
    )
    node_scaler, edge_scaler, scaled_data = fit_and_apply_scalers(snapshots)

    # 1. Multi-seed benchmark & paired Wilcoxon tests
    df_summary, df_wilcoxon, extras = run_multiseed_benchmark(scaled_data, snapshots, cfg, device, logger)
    df_summary.to_csv(out_dir / "model_comparison_summary.csv", index=False)
    extras["per_seed_saved"] = True
    extras["df_per_seed"].to_csv(out_dir / "model_comparison_per_seed.csv", index=False)
    df_wilcoxon.to_csv(out_dir / "wilcoxon_tests.csv", index=False)
    logger.info("Multi-seed summary:\n%s", df_summary[["model", "f1cal_f1_mean", "f1cal_f1_std", "f1cal_pr_auc_mean", "f1cal_mcc_mean", "f1cal_fpr_pct_mean"]].to_string(index=False))

    # 2. Ablations
    df_abl = pd.DataFrame()
    if cfg.run_ablations:
        df_abl = run_ablation_suite(
            df_proc, snapshots, scaled_data, role_map, ext_nodes, t_train_end, t_val_end, t_max, cfg, device, logger
        )
        df_abl.to_csv(out_dir / "ablations.csv", index=False)

    # 3. Leave-One-Attack-Type-Out
    df_loao = pd.DataFrame()
    if cfg.run_loao:
        df_loao = run_loao_generalization(
            df_proc, snapshots, scaled_data, role_map, ext_nodes, t_train_end, t_val_end, t_max, cfg, device, logger
        )
        if not df_loao.empty:
            df_loao.to_csv(out_dir / "loao_generalization.csv", index=False)

    # 4. Scalability benchmark
    df_scale = pd.DataFrame()
    if cfg.run_scalability:
        node_dim = scaled_data["train"][0].x.size(1)
        edge_dim = scaled_data["train"][0].flow_edge_attr.size(1)
        df_scale = run_scalability_benchmark(node_dim, edge_dim, cfg, device, logger)
        df_scale.to_csv(out_dir / "scalability_benchmark.csv", index=False)

    # 5. Adversarial evasion & augmentation
    df_adv = pd.DataFrame()
    if cfg.run_adversarial:
        df_adv = run_adversarial_robustness(
            df_proc, snapshots, scaled_data, role_map, ext_nodes, t_train_end, t_val_end, t_max, cfg, device, logger
        )
        if not df_adv.empty:
            df_adv.to_csv(out_dir / "adversarial_robustness.csv", index=False)

    # 6. Drift detection & retraining
    df_drift = pd.DataFrame()
    if cfg.run_drift:
        df_drift = run_drift_simulation(
            df_proc, snapshots, scaled_data, role_map, ext_nodes, t_train_end, t_val_end, cfg, device, logger
        )
        if not df_drift.empty:
            df_drift.to_csv(out_dir / "drift_simulation.csv", index=False)

    # 7. Checkpoint, incident aggregation & explanations, and plots
    best_gcn = extras["best_gcn"]
    node_dim = scaled_data["train"][0].x.size(1)
    edge_dim = scaled_data["train"][0].flow_edge_attr.size(1)
    gcn_for_explain = NetFlowEdgeGCN(
        node_dim, edge_dim, cfg.hidden_dim, cfg.num_layers, cfg.dropout, cfg.use_residual_self
    ).to(device)
    gcn_for_explain.load_state_dict({k: v.to(device) for k, v in best_gcn["model_state_dict"].items()})

    incidents = aggregate_and_explain_incidents(
        gcn_for_explain,
        snapshots["test"],
        scaled_data["test"],
        scaled_data["train"],
        df_proc,
        best_gcn["theta_f1"],
        device,
        gap_sec=cfg.incident_gap_sec,
    )
    (out_dir / "incidents_explained.json").write_text(json.dumps(incidents, indent=2), encoding="utf-8")

    torch.save(
        {
            "config": asdict(cfg),
            "model_state_dict": best_gcn["model_state_dict"],
            "theta_f1": best_gcn["theta_f1"],
            "theta_budget": best_gcn["theta_budget"],
            "node_scaler_mean": node_scaler.mean_,
            "node_scaler_scale": node_scaler.scale_,
            "edge_scaler_mean": edge_scaler.mean_,
            "edge_scaler_scale": edge_scaler.scale_,
            "node_feature_names": NODE_FEATURE_NAMES,
            "edge_feature_names": EDGE_FEATURE_NAMES,
            "role_map": role_map,
        },
        out_dir / "gcn_lateral_movement_checkpoint.pt",
    )

    save_plots(
        out_dir,
        extras["y_test"],
        extras["last_probs_by_model"],
        best_gcn["test_metrics_f1"],
        df_summary,
        df_scale if not df_scale.empty else None,
    )

    summary_payload = {
        "source": source_desc,
        "config": asdict(cfg),
        "xgboost_native_installed": HAS_XGBOOST,
        "model_comparison_summary": df_summary.to_dict(orient="records"),
        "wilcoxon_tests": df_wilcoxon.to_dict(orient="records"),
        "ablations": df_abl.to_dict(orient="records") if not df_abl.empty else [],
        "loao": df_loao.to_dict(orient="records") if not df_loao.empty else [],
        "scalability": df_scale.to_dict(orient="records") if not df_scale.empty else [],
        "adversarial": df_adv.to_dict(orient="records") if not df_adv.empty else [],
        "drift": df_drift.to_dict(orient="records") if not df_drift.empty else [],
        "top_incidents_count": len(incidents),
    }
    (out_dir / "summary_report.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    write_output_readme(out_dir, cfg, source_desc, df_summary, df_wilcoxon)
    logger.info("All outputs saved to: %s", out_dir.resolve())


if __name__ == "__main__":
    main()
