#!/usr/bin/env python3
"""Zero-Trust AI SOC Dashboard powered by lateral_movement_gcn_advanced.py.

Features:
- Real GCN inference via cached gcn_lateral_movement_checkpoint.pt (no hardcoded metrics).
- Chunked CSV streaming (PyArrow / Pandas chunksize) supporting local files up to 6+ GB
  without loading entire files into RAM, plus smaller-file uploader and synthetic testbed.
- Interactive 6-tab dark SOC dashboard covering live telemetry, PyVis topology, 10-seed
  benchmarks & Wilcoxon tests, ablations/LOAO/scalability, adversarial robustness & drift,
  and explained multi-hop incidents with downloadable reports.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import heapq
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Dict, Iterator, List, Optional, Tuple
import zipfile

import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pyvis.network import Network
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    matthews_corrcoef,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
import streamlit as st
import streamlit.components.v1 as components
import torch
import torch.nn.functional as F

try:
    import pyarrow.csv as pacsv

    HAS_PYARROW = True
except ImportError:
    pacsv = None
    HAS_PYARROW = False

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import lateral_movement_gcn_advanced as lm  # noqa: E402


# ==============================================================================
# PAGE CONFIG & DARK SOC STYLING
# ==============================================================================

st.set_page_config(
    page_title="Zero-Trust AI SOC Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

DARK_PLOT_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(22,27,34,0.65)",
    font=dict(color="#E6EDF3"),
    margin=dict(l=40, r=20, t=48, b=40),
)

st.markdown(
    """
    <style>
    .stApp { background-color: #0E1117; color: #E6EDF3; }
    h1, h2, h3 { color: #00E676; }
    div[data-testid="stMetric"] {
        background-color: #161B22;
        border: 1px solid #30363D;
        border-radius: 10px;
        padding: 12px 16px;
    }
    div[data-testid="stMetricValue"] { color: #00E676; }
    .soc-card {
        background-color: #161B22;
        border: 1px solid #30363D;
        border-radius: 10px;
        padding: 14px 18px;
        margin-bottom: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# DISCOVERY, CHECKPOINT & ARTIFACT LOADERS
# ==============================================================================


def discover_result_bundles() -> Dict[str, Path]:
    """Locate experiment output folders containing checkpoints and CSV/JSON results."""
    candidates = [
        APP_DIR / "outputs_unsw_subset",
        APP_DIR / "outputs_synthetic_testbed",
        APP_DIR / "outputs_lateral_movement",
        Path.cwd() / "outputs_unsw_subset",
        Path.cwd() / "outputs_synthetic_testbed",
    ]
    found: Dict[str, Path] = {}
    for p in candidates:
        rp = p.resolve()
        if rp.exists() and rp.is_dir():
            if (rp / "gcn_lateral_movement_checkpoint.pt").exists() or (
                rp / "model_comparison_summary.csv"
            ).exists():
                found[rp.name] = rp
    return found


def discover_local_datasets() -> List[Tuple[str, str]]:
    """Discover local extracted CSVs and zip::member CSVs for quick path selection."""
    roots = [APP_DIR.parent / "dataset", APP_DIR / "dataset", Path.cwd() / "dataset", Path.cwd()]
    items: List[Tuple[str, str]] = []
    seen_targets: set[str] = set()

    for root in roots:
        if not root.exists():
            continue
        for csv_p in sorted(root.rglob("*.csv")):
            name_low = csv_p.name.lower()
            if "features" in name_low or "outputs_" in str(csv_p):
                continue
            rstr = str(csv_p.resolve())
            if rstr not in seen_targets:
                seen_targets.add(rstr)
                size_mb = csv_p.stat().st_size / (1024.0 * 1024.0)
                items.append((f"{csv_p.name} ({size_mb:,.1f} MB)", rstr))

        for zip_p in sorted(root.glob("*.zip")):
            try:
                with zipfile.ZipFile(zip_p, "r") as zf:
                    for member in zf.namelist():
                        if member.lower().endswith(".csv") and "features" not in member.lower():
                            spec = f"{zip_p.resolve()}::{member}"
                            if spec not in seen_targets:
                                seen_targets.add(spec)
                                info = zf.getinfo(member)
                                size_mb = info.file_size / (1024.0 * 1024.0)
                                items.append((f"[ZIP] {zip_p.name} :: {member} ({size_mb:,.1f} MB)", spec))
            except zipfile.BadZipFile:
                continue
    pref_rank = {name: i for i, name in enumerate(lm.V3_PREFERRED_CSVS)}
    items.sort(key=lambda it: (0 if not it[0].startswith("[ZIP]") else 1, pref_rank.get(Path(it[1].split("::")[-1]).name, 99), it[0]))
    return items


@st.cache_resource(show_spinner="Loading GCN checkpoint & feature scalers...")
def load_gcn_checkpoint(ckpt_path: str) -> Dict[str, Any]:
    """Load trained NetFlowEdgeGCN, StandardScalers, role map, and calibrated thresholds."""
    p = Path(ckpt_path)
    if not p.exists():
        raise FileNotFoundError(f"Checkpoint not found: {p}")

    ckpt = torch.load(p, map_location="cpu", weights_only=False)
    cfg_dict = ckpt.get("config", {})
    valid_fields = {f.name for f in lm.PipelineConfig.__dataclass_fields__.values()}
    cfg = lm.PipelineConfig(**{k: v for k, v in cfg_dict.items() if k in valid_fields})

    node_mean = np.asarray(ckpt["node_scaler_mean"], dtype=np.float64)
    node_scale = np.asarray(ckpt["node_scaler_scale"], dtype=np.float64)
    edge_mean = np.asarray(ckpt["edge_scaler_mean"], dtype=np.float64)
    edge_scale = np.asarray(ckpt["edge_scaler_scale"], dtype=np.float64)

    node_scaler = StandardScaler()
    node_scaler.mean_ = node_mean
    node_scaler.scale_ = np.where(node_scale < 1e-8, 1.0, node_scale)
    node_scaler.var_ = node_scaler.scale_ ** 2
    node_scaler.n_features_in_ = len(node_mean)

    edge_scaler = StandardScaler()
    edge_scaler.mean_ = edge_mean
    edge_scaler.scale_ = np.where(edge_scale < 1e-8, 1.0, edge_scale)
    edge_scaler.var_ = edge_scaler.scale_ ** 2
    edge_scaler.n_features_in_ = len(edge_mean)

    device = lm.get_device(force_cpu=cfg.force_cpu)
    model = lm.NetFlowEdgeGCN(
        node_in_dim=len(node_mean),
        edge_in_dim=len(edge_mean),
        hidden_dim=cfg.hidden_dim,
        num_layers=cfg.num_layers,
        dropout=cfg.dropout,
        use_residual_self=cfg.use_residual_self,
    ).to(device)
    model.load_state_dict({k: v.to(device) for k, v in ckpt["model_state_dict"].items()})
    model.eval()

    return {
        "model": model,
        "device": device,
        "cfg": cfg,
        "node_scaler": node_scaler,
        "edge_scaler": edge_scaler,
        "theta_f1": float(ckpt.get("theta_f1", 0.5)),
        "theta_budget": float(ckpt.get("theta_budget", 0.5)),
        "role_map": dict(ckpt.get("role_map", {})),
        "ckpt_path": str(p),
    }


@st.cache_data(show_spinner=False)
def load_experiment_artifacts(bundle_dir: str) -> Dict[str, Any]:
    """Load saved CSV, JSON, and PNG artifact paths from an output directory."""
    bdir = Path(bundle_dir)
    out: Dict[str, Any] = {"dir": bdir}

    csv_names = [
        "model_comparison_summary",
        "model_comparison_per_seed",
        "wilcoxon_tests",
        "ablations",
        "loao_generalization",
        "scalability_benchmark",
        "adversarial_robustness",
        "drift_simulation",
    ]
    for name in csv_names:
        fpath = bdir / f"{name}.csv"
        out[name] = pd.read_csv(fpath) if fpath.exists() else pd.DataFrame()

    for jname in ("incidents_explained", "summary_report"):
        jpath = bdir / f"{jname}.json"
        if jpath.exists():
            out[jname] = json.loads(jpath.read_text(encoding="utf-8"))
        else:
            out[jname] = [] if jname == "incidents_explained" else {}

    out["plots"] = {
        pname: (bdir / f"{pname}.png")
        for pname in ("pr_curve", "confusion_matrix", "model_comparison", "latency_scaling")
        if (bdir / f"{pname}.png").exists()
    }
    return out


# ==============================================================================
# STREAMING CHUNK NORMALIZER & REAL GCN INFERENCE ENGINE
# ==============================================================================


def normalize_raw_chunk(raw: pd.DataFrame, base_row_offset: int = 0) -> pd.DataFrame:
    """Normalize any NetFlow chunk DataFrame into canonical schema without loading full files."""
    if raw.empty:
        return pd.DataFrame()

    raw = raw.copy()
    raw.columns = [str(c).strip() for c in raw.columns]
    col_map: Dict[str, str] = {c.lower(): c for c in raw.columns}

    src_col = lm._pick_column(col_map, ("IPV4_SRC_ADDR", "Src IP", "src_ip", "source_ip"), raw.columns[0])
    dst_col = lm._pick_column(col_map, ("IPV4_DST_ADDR", "Dst IP", "dst_ip", "dest_ip"), raw.columns[1])
    port_col = lm._pick_column(col_map, ("L4_DST_PORT", "Dst Port", "dst_port", "port"))
    proto_col = lm._pick_column(col_map, ("PROTOCOL", "Protocol", "protocol"))
    in_b_col = lm._pick_column(col_map, ("IN_BYTES", "TotLen Fwd Pkts", "in_bytes", "bytes"))
    out_b_col = lm._pick_column(col_map, ("OUT_BYTES", "TotLen Bwd Pkts", "out_bytes"))
    in_p_col = lm._pick_column(col_map, ("IN_PKTS", "Tot Fwd Pkts", "in_pkts", "packets"))
    out_p_col = lm._pick_column(col_map, ("OUT_PKTS", "Tot Bwd Pkts", "out_pkts"))

    dur_ms_col = lm._pick_column(col_map, ("FLOW_DURATION_MILLISECONDS", "flow_duration_ms"))
    dur_us_col = lm._pick_column(col_map, ("Flow Duration", "flow_duration"))
    dur_s_col = lm._pick_column(col_map, ("duration_s", "duration"))

    ts_ms_col = lm._pick_column(col_map, ("FLOW_START_MILLISECONDS", "flow_start_ms"))
    ts_s_col = lm._pick_column(col_map, ("timestamp_s", "FLOW_START_SECONDS", "flow_start_s"))
    ts_str_col = lm._pick_column(col_map, ("Timestamp", "timestamp", "StartTime", "stime"))

    label_col = lm._pick_column(col_map, ("Label", "label", "class"))
    attack_col = lm._pick_column(col_map, ("Attack", "attack_cat", "Attack_type"))

    if src_col in raw.columns:
        raw = raw[raw[src_col].astype(str) != src_col].copy()
    n = len(raw)
    if n == 0:
        return pd.DataFrame()

    if ts_ms_col is not None:
        ts_vals = pd.to_numeric(raw[ts_ms_col], errors="coerce").values / 1000.0
    elif ts_s_col is not None:
        ts_vals = pd.to_numeric(raw[ts_s_col], errors="coerce").values
    elif ts_str_col is not None:
        dt = pd.to_datetime(raw[ts_str_col], errors="coerce", dayfirst=True)
        ts_vals = (dt.astype("int64") / 1e9).values
        ts_vals[dt.isna().values] = np.nan
    else:
        ts_vals = (base_row_offset + np.arange(n, dtype=np.float64)) * 0.01

    if np.isnan(ts_vals).any():
        valid = ~np.isnan(ts_vals)
        if not valid.any():
            ts_vals = (base_row_offset + np.arange(n, dtype=np.float64)) * 0.01
        else:
            raw = raw.loc[valid].copy()
            ts_vals = ts_vals[valid]
            n = len(raw)

    if dur_ms_col is not None:
        dur_s = pd.to_numeric(raw[dur_ms_col], errors="coerce").fillna(0.0).values / 1000.0
    elif dur_us_col is not None:
        dur_s = pd.to_numeric(raw[dur_us_col], errors="coerce").fillna(0.0).values / 1e6
    elif dur_s_col is not None:
        dur_s = pd.to_numeric(raw[dur_s_col], errors="coerce").fillna(0.0).values
    else:
        dur_s = np.full(n, 0.1, dtype=np.float64)
    dur_s = np.where((dur_s < 0) | (dur_s > 86400.0) | (~np.isfinite(dur_s)), 0.0, dur_s)

    def _num(cname: Optional[str], fill: float = 0.0) -> np.ndarray:
        if cname is None:
            return np.full(n, fill, dtype=np.float64)
        vals = (
            pd.to_numeric(raw[cname], errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
            .fillna(fill)
            .values
        )
        return np.clip(vals.astype(np.float64), 0.0, 1e12)

    has_labels = label_col is not None
    if has_labels:
        raw_lbl = raw[label_col]
        lbl_num = pd.to_numeric(raw_lbl, errors="coerce")
        if lbl_num.notna().all():
            y_bin = (lbl_num.values > 0).astype(np.int64)
        else:
            y_bin = (
                ~raw_lbl.astype(str).str.strip().str.lower().isin({"benign", "normal", "0", "0.0"})
            ).astype(np.int64).values
        if attack_col is not None:
            atk = raw[attack_col].astype(str).str.strip().values
            atk = np.where((y_bin == 0) | (atk == "") | (atk == "nan"), "Benign", atk)
        elif lbl_num.isna().any():
            atk = np.where(y_bin == 0, "Benign", raw_lbl.astype(str).str.strip().values)
        else:
            atk = np.where(y_bin == 1, "Attack", "Benign")
    else:
        y_bin = np.full(n, -1, dtype=np.int64)
        atk = np.full(n, "Unlabeled", dtype=object)

    return pd.DataFrame(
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
            "tcp_flags": lm._parse_tcp_flags_series(raw, col_map),
            "label": y_bin,
            "attack_type": atk,
        }
    )


def iter_source_chunks(
    source_mode: str,
    local_path: str,
    uploaded_file: Any,
    chunk_size: int,
    max_rows: Optional[int],
    engine_choice: str,
    synthetic_seed: int,
) -> Iterator[Tuple[pd.DataFrame, float]]:
    """Yield (raw_chunk_df, progress_0_to_1) without loading full multi-GB files into RAM."""
    if source_mode == "synthetic":
        df_syn, _ = lm.generate_synthetic_enterprise_netflow(seed=synthetic_seed)
        if max_rows is not None and max_rows > 0:
            df_syn = df_syn.iloc[:max_rows]
        for start in range(0, len(df_syn), chunk_size):
            end = min(len(df_syn), start + chunk_size)
            yield df_syn.iloc[start:end].copy(), end / max(1, len(df_syn))
        return

    rows_read = 0

    def _yield_from_pd_iter(reader: Any, total_est_rows: Optional[int]) -> Iterator[Tuple[pd.DataFrame, float]]:
        nonlocal rows_read
        for chunk in reader:
            if max_rows is not None and max_rows > 0:
                rem = max_rows - rows_read
                if rem <= 0:
                    break
                if len(chunk) > rem:
                    chunk = chunk.iloc[:rem]
            rows_read += len(chunk)
            if max_rows is not None and max_rows > 0:
                prog = min(1.0, rows_read / float(max_rows))
            elif total_est_rows and total_est_rows > 0:
                prog = min(1.0, rows_read / float(total_est_rows))
            else:
                prog = 0.5
            yield chunk, prog
            if max_rows is not None and max_rows > 0 and rows_read >= max_rows:
                break

    if source_mode == "upload":
        if uploaded_file is None:
            raise ValueError("Please upload a NetFlow CSV file in the sidebar.")
        uploaded_file.seek(0)
        est = None
        reader = pd.read_csv(uploaded_file, chunksize=chunk_size, low_memory=False)
        yield from _yield_from_pd_iter(reader, est)
        return

    # Local CSV or zip::member
    spec = local_path.strip()
    if not spec:
        raise ValueError("Please specify a local CSV or zip::member path.")

    if "::" in spec:
        zpath_str, member = spec.split("::", 1)
        zpath = Path(zpath_str)
        if not zpath.exists():
            raise FileNotFoundError(f"Zip archive not found: {zpath}")
        with zipfile.ZipFile(zpath, "r") as zf:
            if member not in zf.namelist():
                raise FileNotFoundError(f"Member '{member}' not found inside {zpath}")
            fsize = zf.getinfo(member).file_size
            est_rows = max(1, int(fsize / 220))
            with zf.open(member) as f:
                reader = pd.read_csv(f, chunksize=chunk_size, low_memory=False)
                yield from _yield_from_pd_iter(reader, est_rows)
        return

    p = Path(spec)
    if not p.exists():
        raise FileNotFoundError(f"Local NetFlow file not found: {p}")

    if p.suffix.lower() == ".zip":
        with zipfile.ZipFile(p, "r") as zf:
            members = [m for m in zf.namelist() if m.lower().endswith(".csv") and "features" not in m.lower()]
            if not members:
                raise FileNotFoundError(f"No data CSV found in archive: {p}")
            chosen = next((pref for pref in lm.V3_PREFERRED_CSVS if pref in members), members[0])
            fsize = zf.getinfo(chosen).file_size
            est_rows = max(1, int(fsize / 220))
            with zf.open(chosen) as f:
                reader = pd.read_csv(f, chunksize=chunk_size, low_memory=False)
                yield from _yield_from_pd_iter(reader, est_rows)
        return

    fsize = p.stat().st_size
    est_rows = max(1, int(fsize / 220))

    # Optional PyArrow streaming for plain local CSVs, with seamless Pandas fallback
    if engine_choice == "PyArrow Stream" and HAS_PYARROW and pacsv is not None:
        try:
            read_opts = pacsv.ReadOptions(block_size=max(1 << 20, min(16 << 20, chunk_size * 256)))
            stream = pacsv.open_csv(str(p), read_options=read_opts)
            buf_dfs: List[pd.DataFrame] = []
            buf_len = 0
            for batch in stream:
                bdf = batch.to_pandas()
                buf_dfs.append(bdf)
                buf_len += len(bdf)
                while buf_len >= chunk_size:
                    merged = pd.concat(buf_dfs, ignore_index=True)
                    out_chunk = merged.iloc[:chunk_size].copy()
                    rem_df = merged.iloc[chunk_size:].copy()
                    buf_dfs = [rem_df] if len(rem_df) > 0 else []
                    buf_len = len(rem_df)

                    if max_rows is not None and max_rows > 0 and rows_read + len(out_chunk) > max_rows:
                        out_chunk = out_chunk.iloc[: max_rows - rows_read]
                    rows_read += len(out_chunk)
                    prog = min(1.0, rows_read / float(max_rows)) if (max_rows and max_rows > 0) else min(1.0, rows_read / float(est_rows))
                    yield out_chunk, prog
                    if max_rows is not None and max_rows > 0 and rows_read >= max_rows:
                        return
            if buf_dfs and (not max_rows or max_rows <= 0 or rows_read < max_rows):
                tail = pd.concat(buf_dfs, ignore_index=True)
                if max_rows is not None and max_rows > 0 and rows_read + len(tail) > max_rows:
                    tail = tail.iloc[: max_rows - rows_read]
                rows_read += len(tail)
                yield tail, 1.0
            return
        except Exception:
            rows_read = 0  # Fallback cleanly to Pandas chunked reader

    reader = pd.read_csv(p, chunksize=chunk_size, low_memory=False)
    yield from _yield_from_pd_iter(reader, est_rows)


def score_chunk_with_gcn(
    df_chunk: pd.DataFrame,
    ckpt_bundle: Dict[str, Any],
    history_state: Dict[str, Any],
    external_agg_mode: str = "auto",
) -> Tuple[np.ndarray, np.ndarray]:
    """Build causal sliding windows for a sorted chunk and run real NetFlowEdgeGCN inference.

    Returns (per_flow_gcn_probs, per_flow_edge_features_scaled).
    """
    cfg: lm.PipelineConfig = ckpt_bundle["cfg"]
    model: lm.NetFlowEdgeGCN = ckpt_bundle["model"]
    device: torch.device = ckpt_bundle["device"]
    node_scaler: StandardScaler = ckpt_bundle["node_scaler"]
    edge_scaler: StandardScaler = ckpt_bundle["edge_scaler"]
    role_map: Dict[str, str] = ckpt_bundle["role_map"]

    n = len(df_chunk)
    if n == 0:
        return np.zeros(0, dtype=np.float32), np.zeros((0, len(lm.EDGE_FEATURE_NAMES)), dtype=np.float32)

    df_chunk = df_chunk.sort_values("timestamp_s", kind="mergesort").reset_index(drop=True)
    ts = df_chunk["timestamp_s"].values.astype(np.float64)
    ts_rel = ts - float(ts[0])

    # Determine external aggregation behavior cleanly per chunk
    src_strs = df_chunk["src_ip"].values.copy()
    dst_strs = df_chunk["dst_ip"].values.copy()
    ext_nodes: set[str] = set()
    if external_agg_mode != "never":
        uniq_ips = pd.unique(np.concatenate([src_strs, dst_strs]))
        priv_flags = {ip: lm._is_rfc1918(ip) for ip in uniq_ips}
        n_priv = sum(priv_flags.values())
        n_ext = len(uniq_ips) - n_priv
        if external_agg_mode == "always" or (n_priv >= 3 and n_ext > 50):
            src_strs = np.where([priv_flags[ip] for ip in src_strs], src_strs, "EXT_IN")
            dst_strs = np.where([priv_flags[ip] for ip in dst_strs], dst_strs, "EXT_OUT")
            ext_nodes = {"EXT_IN", "EXT_OUT"}

    dst_port = df_chunk["dst_port"].values.astype(np.int64)
    proto = df_chunk["protocol"].values.astype(np.int64)
    dur_s = df_chunk["duration_s"].values.astype(np.float64)
    in_b = df_chunk["in_bytes"].values.astype(np.float64)
    out_b = df_chunk["out_bytes"].values.astype(np.float64)
    in_p = df_chunk["in_pkts"].values.astype(np.float64)
    out_p = df_chunk["out_pkts"].values.astype(np.float64)
    tcp_flags = df_chunk["tcp_flags"].values.astype(np.int64)

    proto_tcp = (proto == 6).astype(np.float32)
    admin_port = np.isin(dst_port, list(lm.ADMIN_PORTS)).astype(np.float32)
    log_dur = np.log1p(np.maximum(dur_s, 0.0)).astype(np.float32)
    log_in_b = np.log1p(np.maximum(in_b, 0.0)).astype(np.float32)
    log_out_b = np.log1p(np.maximum(out_b, 0.0)).astype(np.float32)
    log_in_p = np.log1p(np.maximum(in_p, 0.0)).astype(np.float32)
    log_out_p = np.log1p(np.maximum(out_p, 0.0)).astype(np.float32)
    n_flags = lm._popcount_u8(tcp_flags)
    tot_b = in_b + out_b
    tot_p = np.maximum(in_p + out_p, 1.0)
    log_pkt_size = np.log1p(tot_b / tot_p).astype(np.float32)
    log_rate = np.log1p(tot_b / np.maximum(dur_s, 0.05)).astype(np.float32)
    is_fail = (((tcp_flags & 4) != 0) | (dur_s < 0.5)).astype(np.float32)

    seen_triples: set[Tuple[str, str, int]] = history_state["seen_triples"]
    seen_pairs: set[Tuple[str, str]] = history_state["seen_pairs"]
    host_win_counts: Dict[str, int] = history_state["host_win_counts"]

    window = max(cfg.window_sec, 1.0)
    stride = max(cfg.stride_sec, 1.0)
    t_span = float(ts_rel[-1])
    w_starts_all = np.arange(0.0, max(0.0, t_span) + 1e-9, stride)
    if len(w_starts_all) == 0:
        w_starts_all = np.array([0.0])

    i0_all = np.searchsorted(ts_rel, w_starts_all, side="left")
    i1_all = np.searchsorted(ts_rel, w_starts_all + window, side="left")
    valid = i1_all > i0_all
    w_starts = w_starts_all[valid]
    i0_v = i0_all[valid]
    i1_v = i1_all[valid]

    # Cap windows per chunk if sparse very long span
    if len(w_starts) > 400:
        keep = np.linspace(0, len(w_starts) - 1, 400, dtype=np.int64)
        w_starts, i0_v, i1_v = w_starts[keep], i0_v[keep], i1_v[keep]

    # Ensure every flow is scored in at least one window even if sparse gaps exist
    covered = np.zeros(n, dtype=bool)
    win_ranges: List[Tuple[int, int]] = []
    for a, b in zip(i0_v, i1_v):
        ai, bi = int(a), int(b)
        if bi - ai > cfg.max_flows_per_window:
            bi = ai + cfg.max_flows_per_window
        covered[ai:bi] = True
        win_ranges.append((ai, bi))

    if not np.all(covered):
        uncov_idx = np.where(~covered)[0]
        for k in range(0, len(uncov_idx), 2000):
            s_i = int(uncov_idx[k])
            e_i = int(min(n, s_i + 2000))
            win_ranges.append((s_i, e_i))

    flow_probs = np.zeros(n, dtype=np.float32)
    batch_graphs: List[lm.WindowGraphData] = []
    batch_slices: List[np.ndarray] = []

    def _flush_batch() -> None:
        if not batch_graphs:
            return
        collated = lm._collate_window_batch(batch_graphs).to(device)
        with torch.no_grad():
            probs = F.softmax(model(collated), dim=-1)[:, 1].cpu().numpy()
        off = 0
        for sel_arr in batch_slices:
            m_len = len(sel_arr)
            p_slice = probs[off : off + m_len]
            flow_probs[sel_arr] = np.maximum(flow_probs[sel_arr], p_slice)
            off += m_len
        batch_graphs.clear()
        batch_slices.clear()

    # Pre-compute base scaled edge features (before causal is_new_pair update) for RF fallback
    raw_edge_all = np.column_stack(
        [
            proto_tcp,
            admin_port,
            log_dur,
            log_in_b,
            log_out_b,
            log_in_p,
            log_out_p,
            n_flags,
            log_pkt_size,
            log_rate,
            np.zeros(n, dtype=np.float32),
        ]
    ).astype(np.float32)

    for ai, bi in win_ranges:
        sel = np.arange(ai, bi, dtype=np.int64)
        m = len(sel)
        sg_str = src_strs[sel]
        dg_str = dst_strs[sel]

        uniq_local, inv = np.unique(np.concatenate([sg_str, dg_str]), return_inverse=True)
        n_nodes = len(uniq_local)
        u_loc = inv[:m]
        v_loc = inv[m:]

        # Causal novelty checks against cross-chunk history before adding current window
        is_new_pair = np.fromiter(
            (0.0 if (str(s), str(d), int(p)) in seen_triples else 1.0 for s, d, p in zip(sg_str, dg_str, dst_port[sel])),
            dtype=np.float32,
            count=m,
        )
        raw_edge_all[sel, -1] = np.maximum(raw_edge_all[sel, -1], is_new_pair)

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

        in_deg = np.bincount(v_loc, minlength=n_nodes).astype(np.float32)
        out_deg = np.bincount(u_loc, minlength=n_nodes).astype(np.float32)
        adm_mask_w = admin_port[sel] > 0.5
        admin_out = np.bincount(u_loc, weights=adm_mask_w.astype(np.float32), minlength=n_nodes).astype(np.float32)

        dir_pairs = u_loc.astype(np.int64) * n_nodes + v_loc.astype(np.int64)
        uniq_dir = np.unique(dir_pairs)
        fanout = np.bincount(uniq_dir // n_nodes, minlength=n_nodes).astype(np.float32)

        peer_a = np.minimum(u_loc, v_loc)
        peer_b = np.maximum(u_loc, v_loc)
        undir_keys = peer_a.astype(np.int64) * n_nodes + peer_b.astype(np.int64)
        _, uniq_undir_pos = np.unique(undir_keys, return_index=True)
        pa_u = peer_a[uniq_undir_pos]
        pb_u = peer_b[uniq_undir_pos]
        non_self = pa_u != pb_u
        pa_u, pb_u = pa_u[non_self], pb_u[non_self]
        is_peer_new = np.fromiter(
            (
                0.0
                if (
                    min(str(uniq_local[a]), str(uniq_local[b])),
                    max(str(uniq_local[a]), str(uniq_local[b])),
                )
                in seen_pairs
                else 1.0
                for a, b in zip(pa_u, pb_u)
            ),
            dtype=np.float32,
            count=len(pa_u),
        )
        tot_peers = np.bincount(pa_u, minlength=n_nodes) + np.bincount(pb_u, minlength=n_nodes)
        new_peers = np.bincount(pa_u, weights=is_peer_new, minlength=n_nodes) + np.bincount(
            pb_u, weights=is_peer_new, minlength=n_nodes
        )
        novelty = np.where(tot_peers > 0, new_peers / np.maximum(tot_peers, 1.0), 0.0).astype(np.float32)

        tb = tot_b[sel]
        inc_cnt = in_deg + out_deg
        b_sum = np.bincount(u_loc, weights=tb, minlength=n_nodes) + np.bincount(v_loc, weights=tb, minlength=n_nodes)
        b_sq_sum = np.bincount(u_loc, weights=tb * tb, minlength=n_nodes) + np.bincount(
            v_loc, weights=tb * tb, minlength=n_nodes
        )
        b_mean = np.where(inc_cnt > 0, b_sum / np.maximum(inc_cnt, 1.0), 0.0)
        b_var = np.where(inc_cnt > 1, np.maximum(0.0, b_sq_sum / np.maximum(inc_cnt, 1.0) - b_mean * b_mean), 0.0)

        f_w = is_fail[sel]
        fail_cnt = np.bincount(u_loc, weights=f_w, minlength=n_nodes) + np.bincount(
            v_loc, weights=f_w, minlength=n_nodes
        )
        fail_ratio = np.where(inc_cnt > 0, fail_cnt / np.maximum(inc_cnt, 1.0), 0.0).astype(np.float32)

        cold_start = np.fromiter(
            (1.0 if host_win_counts.get(str(h), 0) < 3 else 0.0 for h in uniq_local),
            dtype=np.float32,
            count=n_nodes,
        )

        chain_depth = np.zeros(n_nodes, dtype=np.float32)
        if np.any(adm_mask_w):
            d_arr = [0] * n_nodes
            for au, av in zip(u_loc[adm_mask_w].tolist(), v_loc[adm_mask_w].tolist()):
                if au != av:
                    cand_d = d_arr[au] + 1
                    if cand_d > d_arr[av]:
                        d_arr[av] = cand_d
            chain_depth = np.asarray(d_arr, dtype=np.float32)

        roles_mat = np.zeros((n_nodes, 4), dtype=np.float32)
        for li, h in enumerate(uniq_local):
            hs = str(h)
            r = "ext" if hs in ext_nodes else role_map.get(hs, "ws")
            roles_mat[li, lm.ROLE_TO_OFFSET.get(r, 0)] = 1.0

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
        node_raw = np.hstack([node_core, roles_mat]).astype(np.float32)

        xs = node_scaler.transform(np.nan_to_num(node_raw, nan=0.0, posinf=0.0, neginf=0.0)).astype(np.float32)
        es = edge_scaler.transform(np.nan_to_num(edge_feats, nan=0.0, posinf=0.0, neginf=0.0)).astype(np.float32)

        rev_pairs = v_loc.astype(np.int64) * n_nodes + u_loc.astype(np.int64)
        uniq_mp, mp_counts = np.unique(np.concatenate([dir_pairs, rev_pairs]), return_counts=True)
        mp_u = uniq_mp // n_nodes
        mp_v = uniq_mp % n_nodes
        mp_weight = np.log1p(mp_counts.astype(np.float32))

        batch_graphs.append(
            lm.WindowGraphData(
                x=torch.from_numpy(xs),
                edge_index=torch.from_numpy(np.vstack([mp_u, mp_v]).astype(np.int64)),
                edge_weight=torch.from_numpy(mp_weight),
                mp_edge_attr=torch.zeros((len(uniq_mp), es.shape[1]), dtype=torch.float32),
                flow_edge_index=torch.from_numpy(np.vstack([u_loc, v_loc]).astype(np.int64)),
                flow_edge_attr=torch.from_numpy(es),
                flow_y=torch.zeros(m, dtype=torch.long),
                num_nodes=n_nodes,
            )
        )
        batch_slices.append(sel)
        if len(batch_graphs) >= 32:
            _flush_batch()

        # Update bounded causal history strictly after queuing window
        if len(seen_triples) < 400000:
            for s, d, p in zip(sg_str, dg_str, dst_port[sel]):
                seen_triples.add((str(s), str(d), int(p)))
        if len(seen_pairs) < 250000:
            for a, b in zip(pa_u, pb_u):
                sa, sb = str(uniq_local[a]), str(uniq_local[b])
                seen_pairs.add((sa, sb) if sa <= sb else (sb, sa))
        if len(host_win_counts) < 200000:
            for h in uniq_local:
                hs = str(h)
                host_win_counts[hs] = host_win_counts.get(hs, 0) + 1

    _flush_batch()
    scaled_edge_all = edge_scaler.transform(
        np.nan_to_num(raw_edge_all, nan=0.0, posinf=0.0, neginf=0.0)
    ).astype(np.float32)
    return flow_probs, scaled_edge_all


def run_streaming_gcn_inference(
    source_mode: str,
    local_path: str,
    uploaded_file: Any,
    ckpt_bundle: Dict[str, Any],
    threshold: float,
    chunk_size: int,
    max_rows: Optional[int],
    engine_choice: str,
    external_agg_mode: str,
    vis_limit: int,
    synthetic_seed: int,
    progress_bar: Any = None,
    status_placeholder: Any = None,
) -> Dict[str, Any]:
    """Stream NetFlow telemetry in bounded-memory chunks and run real GCN + RF comparison."""
    t_start = time.perf_counter()
    history_state: Dict[str, Any] = {
        "seen_triples": set(),
        "seen_pairs": set(),
        "host_win_counts": {},
    }

    total_flows = 0
    labeled_flows = 0
    true_malicious = 0
    true_benign = 0
    gcn_flagged = 0

    tp = fp = tn = fn = 0
    rf_tp = rf_fp = rf_tn = rf_fn = 0
    rf_model: Optional[RandomForestClassifier] = None
    rf_has_eval = False

    unique_hosts: set[str] = set()
    attack_counts: Counter[str] = Counter()
    t_min_global: Optional[float] = None
    t_max_global: Optional[float] = None

    # Bounded reservoirs for score metrics & visuals (never exceeds ~100k items in RAM)
    max_metric_samples = 100000
    sampled_y: List[np.ndarray] = []
    sampled_p: List[np.ndarray] = []
    sampled_rf_p: List[np.ndarray] = []
    sampled_count = 0

    # Min-heap of top 250 alerts by risk score
    top_alerts_heap: List[Tuple[float, int, Dict[str, Any]]] = []
    vis_rows: List[pd.DataFrame] = []
    vis_collected = 0
    alert_seq = 0

    for chunk_idx, (raw_chunk, prog) in enumerate(
        iter_source_chunks(
            source_mode, local_path, uploaded_file, chunk_size, max_rows, engine_choice, synthetic_seed
        )
    ):
        df_c = normalize_raw_chunk(raw_chunk, base_row_offset=total_flows)
        if df_c.empty:
            continue

        # Sort chunk chronologically before window construction
        df_c = df_c.sort_values("timestamp_s", kind="mergesort").reset_index(drop=True)
        c_probs, c_edge_scaled = score_chunk_with_gcn(
            df_c, ckpt_bundle, history_state, external_agg_mode=external_agg_mode
        )

        n_c = len(df_c)
        total_flows += n_c
        c_t0 = float(df_c["timestamp_s"].min())
        c_t1 = float(df_c["timestamp_s"].max())
        t_min_global = c_t0 if t_min_global is None else min(t_min_global, c_t0)
        t_max_global = c_t1 if t_max_global is None else max(t_max_global, c_t1)

        if len(unique_hosts) < 100000:
            for h in pd.unique(np.concatenate([df_c["src_ip"].values, df_c["dst_ip"].values])):
                unique_hosts.add(str(h))
                if len(unique_hosts) >= 100000:
                    break

        attack_counts.update(df_c["attack_type"].value_counts().to_dict())

        c_y = df_c["label"].values
        has_lbl = bool(np.all(c_y >= 0))
        c_preds = (c_probs >= threshold).astype(np.int64)
        gcn_flagged += int(c_preds.sum())

        if has_lbl:
            labeled_flows += n_c
            true_malicious += int(np.sum(c_y == 1))
            true_benign += int(np.sum(c_y == 0))
            tp += int(np.sum((c_preds == 1) & (c_y == 1)))
            fp += int(np.sum((c_preds == 1) & (c_y == 0)))
            tn += int(np.sum((c_preds == 0) & (c_y == 0)))
            fn += int(np.sum((c_preds == 0) & (c_y == 1)))

            # Live RF baseline: fit on 80% of first labeled chunk, evaluate strictly out-of-sample
            c_rf_p = np.zeros(n_c, dtype=np.float32)
            if rf_model is None and len(np.unique(c_y)) > 1:
                cut = max(10, int(0.8 * n_c))
                if len(np.unique(c_y[:cut])) > 1 and cut < n_c:
                    rf_model = RandomForestClassifier(
                        n_estimators=60, min_samples_leaf=2, class_weight="balanced", random_state=42, n_jobs=-1
                    )
                    rf_model.fit(c_edge_scaled[:cut], c_y[:cut])
                    rf_probs_eval = rf_model.predict_proba(c_edge_scaled[cut:])[:, 1]
                    c_rf_p[cut:] = rf_probs_eval
                    rf_pred_eval = (rf_probs_eval >= 0.5).astype(np.int64)
                    y_eval = c_y[cut:]
                    rf_tp += int(np.sum((rf_pred_eval == 1) & (y_eval == 1)))
                    rf_fp += int(np.sum((rf_pred_eval == 1) & (y_eval == 0)))
                    rf_tn += int(np.sum((rf_pred_eval == 0) & (y_eval == 0)))
                    rf_fn += int(np.sum((rf_pred_eval == 0) & (y_eval == 1)))
                    rf_has_eval = True
            elif rf_model is not None:
                c_rf_p = rf_model.predict_proba(c_edge_scaled)[:, 1]
                rf_pred_c = (c_rf_p >= 0.5).astype(np.int64)
                rf_tp += int(np.sum((rf_pred_c == 1) & (c_y == 1)))
                rf_fp += int(np.sum((rf_pred_c == 1) & (c_y == 0)))
                rf_tn += int(np.sum((rf_pred_c == 0) & (c_y == 0)))
                rf_fn += int(np.sum((rf_pred_c == 0) & (c_y == 1)))
                rf_has_eval = True

            if sampled_count < max_metric_samples:
                take = min(n_c, max_metric_samples - sampled_count)
                idx_take = np.linspace(0, n_c - 1, take, dtype=np.int64) if take < n_c else np.arange(n_c)
                sampled_y.append(c_y[idx_take])
                sampled_p.append(c_probs[idx_take])
                sampled_rf_p.append(c_rf_p[idx_take])
                sampled_count += take
        else:
            if sampled_count < max_metric_samples:
                take = min(n_c, max_metric_samples - sampled_count)
                sampled_p.append(c_probs[:take])
                sampled_count += take

        # Keep top 250 alerts by score in bounded min-heap
        flagged_idx = np.where(c_preds == 1)[0]
        if len(flagged_idx) > 0:
            order = flagged_idx[np.argsort(-c_probs[flagged_idx])[:100]]
            for idx in order:
                sc = float(c_probs[idx])
                row = df_c.iloc[int(idx)]
                alert_seq += 1
                item = (
                    sc,
                    alert_seq,
                    {
                        "timestamp_s": round(float(row["timestamp_s"]), 2),
                        "src_ip": str(row["src_ip"]),
                        "dst_ip": str(row["dst_ip"]),
                        "dst_port": int(row["dst_port"]),
                        "protocol": int(row["protocol"]),
                        "duration_s": round(float(row["duration_s"]), 3),
                        "total_bytes": int(row["in_bytes"] + row["out_bytes"]),
                        "gcn_score": round(sc, 4),
                        "true_label": int(row["label"]),
                        "attack_type": str(row["attack_type"]),
                    },
                )
                if len(top_alerts_heap) < 250:
                    heapq.heappush(top_alerts_heap, item)
                elif sc > top_alerts_heap[0][0]:
                    heapq.heapreplace(top_alerts_heap, item)

        # Keep bounded visualization slice for PyVis graph
        if vis_collected < vis_limit:
            need = vis_limit - vis_collected
            df_vis_part = df_c.copy()
            df_vis_part["gcn_score"] = c_probs
            df_vis_part["gcn_pred"] = c_preds
            # Prioritize including some flagged flows + regular sample
            flagged_part = df_vis_part[df_vis_part["gcn_pred"] == 1].head(need // 2)
            rem_need = need - len(flagged_part)
            rest_part = df_vis_part.drop(flagged_part.index).head(rem_need)
            combined_vis = pd.concat([flagged_part, rest_part], ignore_index=True)
            vis_rows.append(combined_vis)
            vis_collected += len(combined_vis)

        elapsed = max(time.perf_counter() - t_start, 1e-3)
        if progress_bar is not None:
            progress_bar.progress(min(1.0, max(0.0, float(prog))))
        if status_placeholder is not None:
            status_placeholder.info(
                f"Chunk {chunk_idx + 1} | Streamed **{total_flows:,}** flows "
                f"| GCN flagged **{gcn_flagged:,}** alerts | **{total_flows / elapsed:,.0f} flows/s**"
            )

    elapsed_total = max(time.perf_counter() - t_start, 1e-3)
    span_hours = max(((t_max_global or 0.0) - (t_min_global or 0.0)) / 3600.0, 1e-3)

    metrics: Dict[str, Any] = {
        "has_labels": labeled_flows > 0,
        "total_flows": total_flows,
        "labeled_flows": labeled_flows,
        "true_malicious": true_malicious,
        "true_benign": true_benign,
        "gcn_flagged": gcn_flagged,
        "unique_hosts": len(unique_hosts),
        "unique_hosts_capped": len(unique_hosts) >= 100000,
        "elapsed_sec": elapsed_total,
        "throughput_flows_per_s": total_flows / elapsed_total,
        "span_hours": span_hours,
        "alerts_per_hr": gcn_flagged / span_hours,
        "threshold": threshold,
    }

    if labeled_flows > 0:
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        fpr_pct = 100.0 * fp / max(1, fp + tn)
        # MCC from exact global streaming TP/FP/TN/FN
        denom = math.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
        mcc = ((tp * tn - fp * fn) / denom) if denom > 0 else 0.0

        y_cat = np.concatenate(sampled_y) if sampled_y else np.array([], dtype=np.int64)
        p_cat = np.concatenate(sampled_p) if sampled_p else np.array([], dtype=np.float32)
        pr_auc = float(average_precision_score(y_cat, p_cat)) if len(np.unique(y_cat)) > 1 else 0.0
        roc_auc = float(roc_auc_score(y_cat, p_cat)) if len(np.unique(y_cat)) > 1 else 0.5

        metrics.update(
            {
                "precision": prec,
                "recall": rec,
                "f1": f1,
                "pr_auc": pr_auc,
                "roc_auc": roc_auc,
                "mcc": mcc,
                "fpr_pct": fpr_pct,
                "false_alerts_per_hr": fp / span_hours,
                "tp": tp,
                "fp": fp,
                "tn": tn,
                "fn": fn,
            }
        )

        if rf_has_eval:
            rf_prec = rf_tp / max(1, rf_tp + rf_fp)
            rf_rec = rf_tp / max(1, rf_tp + rf_fn)
            rf_f1 = (2.0 * rf_prec * rf_rec / (rf_prec + rf_rec)) if (rf_prec + rf_rec) > 0 else 0.0
            rf_fpr = 100.0 * rf_fp / max(1, rf_fp + rf_tn)
            rf_denom = math.sqrt(float((rf_tp + rf_fp) * (rf_tp + rf_fn) * (rf_tn + rf_fp) * (rf_tn + rf_fn)))
            rf_mcc = ((rf_tp * rf_tn - rf_fp * rf_fn) / rf_denom) if rf_denom > 0 else 0.0
            metrics["rf_live"] = {
                "precision": rf_prec,
                "recall": rf_rec,
                "f1": rf_f1,
                "mcc": rf_mcc,
                "fpr_pct": rf_fpr,
                "tp": rf_tp,
                "fp": rf_fp,
                "tn": rf_tn,
                "fn": rf_fn,
            }

    top_alerts_sorted = [item[2] for item in sorted(top_alerts_heap, key=lambda x: x[0], reverse=True)]
    vis_df = pd.concat(vis_rows, ignore_index=True) if vis_rows else pd.DataFrame()
    score_hist = np.concatenate(sampled_p) if sampled_p else np.array([], dtype=np.float32)

    return {
        "metrics": metrics,
        "attack_counts": dict(attack_counts),
        "top_alerts_df": pd.DataFrame(top_alerts_sorted),
        "vis_df": vis_df,
        "score_sample": score_hist,
    }


# ==============================================================================
# DASHBOARD UI
# ==============================================================================


def main() -> None:
    st.title("🛡️ Zero-Trust AI SOC Dashboard")
    st.markdown(
        "*Graph-Based Lateral Movement Detection on NetFlow Telemetry — Real GCN Checkpoint Inference & Empirical Evaluation*"
    )

    bundles = discover_result_bundles()
    local_datasets = discover_local_datasets()

    # ==========================================
    # SIDEBAR: CHECKPOINT, THRESHOLD & STREAMING
    # ==========================================
    with st.sidebar:
        st.header("🧠 Model & Benchmark Bundle")
        if not bundles:
            st.error("No `outputs_*` bundle folders found. Run `lateral_movement_gcn_advanced.py` first.")
            st.stop()

        bundle_names = list(bundles.keys())
        default_bundle_idx = 0
        selected_bundle = st.selectbox("Experiment / Checkpoint Bundle", bundle_names, index=default_bundle_idx)
        bundle_path = bundles[selected_bundle]

        ckpt_file = bundle_path / "gcn_lateral_movement_checkpoint.pt"
        ckpt_bundle: Optional[Dict[str, Any]] = None
        if ckpt_file.exists():
            try:
                ckpt_bundle = load_gcn_checkpoint(str(ckpt_file))
                st.success(
                    f"Loaded GCN ({ckpt_bundle['cfg'].num_layers}L, d={ckpt_bundle['cfg'].hidden_dim}, "
                    f"device={ckpt_bundle['device']})"
                )
            except Exception as exc:
                st.error(f"Failed loading checkpoint: {exc}")
        else:
            st.warning(f"No checkpoint found in `{bundle_path.name}`; inference disabled.")

        artifacts = load_experiment_artifacts(str(bundle_path))

        st.markdown("---")
        st.header("🎯 Decision Threshold")
        if ckpt_bundle is not None:
            th_mode = st.radio(
                "Calibration Mode",
                ["F1-Maximising (theta_f1)", "Alert-Budget (theta_budget)", "Custom"],
                index=0,
            )
            if th_mode == "F1-Maximising (theta_f1)":
                active_threshold = ckpt_bundle["theta_f1"]
            elif th_mode == "Alert-Budget (theta_budget)":
                active_threshold = ckpt_bundle["theta_budget"]
            else:
                active_threshold = st.slider("Custom Probability Cutoff", 0.05, 0.999, float(min(0.99, ckpt_bundle["theta_f1"])), 0.01)
            st.caption(
                f"Active cutoff: **{active_threshold:.4f}** "
                f"(val F1={ckpt_bundle['theta_f1']:.4f}, budget={ckpt_bundle['theta_budget']:.4f})"
            )
        else:
            active_threshold = 0.5

        st.markdown("---")
        st.header("📡 Telemetry Source (Up to 6 GB)")
        default_source_idx = 2 if "synthetic" in selected_bundle.lower() else 0
        source_choice = st.radio(
            "Input Mode",
            [
                "Local File Stream (Chunked — Recommended)",
                "Upload CSV (In-Memory Fallback)",
                "Synthetic Enterprise Testbed (S1–S5)",
            ],
            index=default_source_idx,
        )

        local_path_input = ""
        uploaded_file = None
        engine_choice = "PyArrow Stream"
        synthetic_seed = 42

        if source_choice.startswith("Local File"):
            if local_datasets:
                labels_ds = [d[0] for d in local_datasets] + ["Custom path..."]
                picked = st.selectbox("Detected Local Datasets", labels_ds, index=0)
                if picked == "Custom path...":
                    local_path_input = st.text_input("Local CSV / zip::member path", value="")
                else:
                    idx_ds = labels_ds.index(picked)
                    local_path_input = local_datasets[idx_ds][1]
                    st.caption(f"`{local_path_input}`")
            else:
                local_path_input = st.text_input("Local CSV / zip::member path", value="")
            engine_choice = st.selectbox("Streaming Engine", ["PyArrow Stream", "Pandas Chunked"])
        elif source_choice.startswith("Upload"):
            st.info("Tip: Streamlit's uploader buffers the file in RAM. Use **Local File Stream** for multi-GB files.")
            uploaded_file = st.file_uploader("Upload NetFlow CSV (max 6000 MB)", type=["csv"])
        else:
            synthetic_seed = int(st.number_input("Synthetic Testbed Seed", min_value=1, max_value=9999, value=42))

        chunk_size = int(st.select_slider("Chunk Size (rows)", options=[10000, 25000, 50000, 100000], value=25000))
        max_rows_opt = st.selectbox(
            "Max Rows to Stream",
            options=["25,000", "50,000", "100,000", "250,000", "500,000", "All Rows (Full Stream)"],
            index=1,
        )
        max_rows_val = None if max_rows_opt.startswith("All") else int(max_rows_opt.replace(",", ""))
        ext_agg_mode = st.selectbox("External Host Aggregation", ["auto", "never", "always"], index=0)
        vis_limit = st.slider("Max Flows for PyVis Graph", 100, 3000, 500, step=100)

        run_clicked = st.button("🚀 Run Real GCN Inference", type="primary", width="stretch")

    # Map source mode key
    mode_key = (
        "synthetic"
        if source_choice.startswith("Synthetic")
        else ("upload" if source_choice.startswith("Upload") else "local")
    )

    # Auto-run quick synthetic inference on initial startup if Synthetic mode is active
    if "inference_result" not in st.session_state and ckpt_bundle is not None and mode_key == "synthetic":
        try:
            st.session_state["inference_result"] = run_streaming_gcn_inference(
                "synthetic",
                "",
                None,
                ckpt_bundle,
                active_threshold,
                chunk_size,
                max_rows_val,
                engine_choice,
                ext_agg_mode,
                vis_limit,
                synthetic_seed,
            )
            st.session_state["last_source_desc"] = f"Synthetic Enterprise Testbed (seed={synthetic_seed})"
        except Exception as exc:
            st.error(f"Initial synthetic inference failed: {exc}")

    if run_clicked:
        if ckpt_bundle is None:
            st.error("Cannot run inference without a loaded GCN checkpoint.")
        else:
            pbar = st.progress(0.0)
            status_box = st.empty()
            try:
                res = run_streaming_gcn_inference(
                    mode_key,
                    local_path_input,
                    uploaded_file,
                    ckpt_bundle,
                    active_threshold,
                    chunk_size,
                    max_rows_val,
                    engine_choice,
                    ext_agg_mode,
                    vis_limit,
                    synthetic_seed,
                    progress_bar=pbar,
                    status_placeholder=status_box,
                )
                st.session_state["inference_result"] = res
                st.session_state["last_source_desc"] = (
                    f"Synthetic (seed={synthetic_seed})"
                    if mode_key == "synthetic"
                    else (getattr(uploaded_file, "name", "Uploaded CSV") if mode_key == "upload" else local_path_input)
                )
                pbar.progress(1.0)
            except Exception as exc:
                st.error(f"Streaming inference error: {exc}")

    # ==========================================
    # TABS
    # ==========================================
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
        [
            "📡 Live GCN Inference",
            "🕸️ Attack Path Graph",
            "📊 10-Seed & Wilcoxon",
            "🧪 Ablations, LOAO & Scale",
            "🛡️ Evasion & Drift",
            "🔍 Incidents & Reports",
        ]
    )

    # --- TAB 1: LIVE GCN INFERENCE ---
    with tab1:
        res = st.session_state.get("inference_result")
        if res is None:
            st.info(
                "Select a telemetry source in the sidebar (use **Local File Stream** for multi-GB NetFlow CSVs) "
                "and click **🚀 Run Real GCN Inference**."
            )
        else:
            m = res["metrics"]
            st.caption(
                f"Active Stream: `{st.session_state.get('last_source_desc', 'N/A')}` | "
                f"Processed in **{m['elapsed_sec']:.2f}s** (**{m['throughput_flows_per_s']:,.0f} flows/s**)"
            )

            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Streamed Flows", f"{m['total_flows']:,}")
            c2.metric("Unique Hosts", f"{m['unique_hosts']:,}{'+' if m['unique_hosts_capped'] else ''}")
            c3.metric("GCN Flagged Alerts", f"{m['gcn_flagged']:,}", f"{m['alerts_per_hr']:.1f}/hr")
            if m["has_labels"]:
                c4.metric("Real GCN F1", f"{m['f1']:.3f}", f"PR-AUC {m['pr_auc']:.3f}")
                c5.metric("Real GCN FPR", f"{m['fpr_pct']:.3f}%", f"MCC {m['mcc']:.3f}")
            else:
                c4.metric("True Attacks", "Unlabeled")
                c5.metric("Cutoff Threshold", f"{m['threshold']:.4f}")

            col_l, col_r = st.columns(2)
            with col_l:
                atk_items = sorted(res["attack_counts"].items(), key=lambda x: x[1], reverse=True)
                fig_atk = go.Figure(
                    data=[
                        go.Bar(
                            x=[k for k, _ in atk_items[:12]],
                            y=[v for _, v in atk_items[:12]],
                            marker_color=["#00E676" if k.lower() == "benign" else "#FF3D00" for k, _ in atk_items[:12]],
                        )
                    ]
                )
                fig_atk.update_layout(title="Traffic & Attack Category Distribution", yaxis_title="Flow Count", **DARK_PLOT_LAYOUT)
                st.plotly_chart(fig_atk, width="stretch")

            with col_r:
                scores = res["score_sample"]
                fig_hist = go.Figure()
                if len(scores) > 0:
                    fig_hist.add_trace(go.Histogram(x=scores, nbinsx=40, marker_color="#00B4D8", name="GCN P(malicious)"))
                    fig_hist.add_vline(
                        x=m["threshold"],
                        line_dash="dash",
                        line_color="#FF3D00",
                        annotation_text=f"Threshold ({m['threshold']:.3f})",
                    )
                fig_hist.update_layout(
                    title="Predicted Malicious Probability Distribution",
                    xaxis_title="P(malicious)",
                    yaxis_title="Flows",
                    **DARK_PLOT_LAYOUT,
                )
                st.plotly_chart(fig_hist, width="stretch")

            if m["has_labels"]:
                c_cm, c_cmp = st.columns(2)
                with c_cm:
                    cm_arr = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
                    fig_cm = go.Figure(
                        data=go.Heatmap(
                            z=cm_arr,
                            x=["Pred Benign", "Pred Malicious"],
                            y=["True Benign", "True Malicious"],
                            text=[[f"{v:,}" for v in row] for row in cm_arr],
                            texttemplate="%{text}",
                            colorscale="Blues",
                        )
                    )
                    fig_cm.update_layout(title="Real-Time GCN Confusion Matrix", **DARK_PLOT_LAYOUT)
                    st.plotly_chart(fig_cm, width="stretch")

                with c_cmp:
                    if "rf_live" in m:
                        rfm = m["rf_live"]
                        cats = ["Precision", "Recall", "F1-Score", "MCC"]
                        fig_radar = go.Figure()
                        fig_radar.add_trace(
                            go.Scatterpolar(
                                r=[m["precision"], m["recall"], m["f1"], max(0.0, m["mcc"])],
                                theta=cats,
                                fill="toself",
                                name="Real GCN (Checkpoint)",
                                line_color="#00E676",
                            )
                        )
                        fig_radar.add_trace(
                            go.Scatterpolar(
                                r=[rfm["precision"], rfm["recall"], rfm["f1"], max(0.0, rfm["mcc"])],
                                theta=cats,
                                fill="toself",
                                name="Live Random Forest (Out-of-Sample)",
                                line_color="#FFC107",
                            )
                        )
                        fig_radar.update_layout(
                            title="Live Inference: Real GCN vs. Random Forest",
                            polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
                            **DARK_PLOT_LAYOUT,
                        )
                        st.plotly_chart(fig_radar, width="stretch")
                    else:
                        st.info("RF baseline requires at least 2 classes in the first chunk for live fit.")

            alerts_df = res["top_alerts_df"]
            st.subheader("🚨 Top Flagged Flows by Real GCN Score")
            if not alerts_df.empty:
                st.dataframe(alerts_df, width="stretch", height=320)
                st.download_button(
                    "⬇️ Download Top Flagged Alerts (CSV)",
                    data=alerts_df.to_csv(index=False).encode("utf-8"),
                    file_name="live_gcn_flagged_alerts.csv",
                    mime="text/csv",
                )
            else:
                st.success("No flows exceeded the active threshold in this stream.")

    # --- TAB 2: INTERACTIVE NETWORK GRAPH ---
    with tab2:
        st.subheader("🕸️ Interactive Directed Host Graph & Attack Paths")
        res = st.session_state.get("inference_result")
        if res is None or res["vis_df"].empty:
            st.info("Run inference in the sidebar to render the interactive host topology graph.")
        else:
            vdf = res["vis_df"]
            st.markdown(
                "Red edges (`#FF3D00`) indicate flows flagged by the **Real GCN** (or labeled malicious); "
                "cyan edges (`#48CAE4`) indicate benign traffic."
            )
            g_nx = nx.DiGraph()
            for row in vdf.itertuples(index=False):
                is_alert = bool(row.gcn_pred == 1 or row.label == 1)
                g_nx.add_edge(
                    str(row.src_ip),
                    str(row.dst_ip),
                    is_alert=is_alert,
                    score=float(row.gcn_score),
                    port=int(row.dst_port),
                    attack=str(row.attack_type),
                )

            net = Network(height="600px", width="100%", bgcolor="#161B22", font_color="#E6EDF3", directed=True)
            alert_nodes = {u for u, v, d in g_nx.edges(data=True) if d.get("is_alert")} | {
                v for u, v, d in g_nx.edges(data=True) if d.get("is_alert")
            }
            for node in g_nx.nodes():
                role = ckpt_bundle["role_map"].get(node, "host") if ckpt_bundle else "host"
                color = "#FF3D00" if node in alert_nodes else ("#FFB703" if role == "dc" else "#00B4D8")
                net.add_node(node, label=node, title=f"Host: {node} | Role: {role}", color=color, size=18 if node in alert_nodes else 12)

            for u, v, edata in g_nx.edges(data=True):
                is_al = edata.get("is_alert", False)
                net.add_edge(
                    u,
                    v,
                    color="#FF3D00" if is_al else "#48CAE4",
                    value=3 if is_al else 1,
                    title=f"{u} -> {v}:{edata['port']} | P(mal)={edata['score']:.3f} | {edata['attack']}",
                )

            net.force_atlas_2based()
            with tempfile.NamedTemporaryFile(suffix=".html", delete=False, mode="w", encoding="utf-8") as tmp:
                tmp_path = tmp.name
            try:
                net.save_graph(tmp_path)
                html_src = Path(tmp_path).read_text(encoding="utf-8")
                components.html(html_src, height=640)
            finally:
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

    # --- TAB 3: 10-SEED BENCHMARK & WILCOXON ---
    with tab3:
        st.subheader(f"📊 Multi-Seed Benchmark & Paired Wilcoxon Tests (`{bundle_path.name}`)")
        df_sum = artifacts["model_comparison_summary"]
        df_seed = artifacts["model_comparison_per_seed"]
        df_wil = artifacts["wilcoxon_tests"]

        if df_sum.empty:
            st.warning("No `model_comparison_summary.csv` found in this bundle.")
        else:
            fig_cmp = go.Figure()
            fig_cmp.add_trace(
                go.Bar(
                    name="F1 (Mean ± SD)",
                    x=df_sum["model"],
                    y=df_sum["f1cal_f1_mean"],
                    error_y=dict(type="data", array=df_sum["f1cal_f1_std"]),
                    marker_color="#00E676",
                )
            )
            fig_cmp.add_trace(
                go.Bar(
                    name="PR-AUC (Mean ± SD)",
                    x=df_sum["model"],
                    y=df_sum["f1cal_pr_auc_mean"],
                    error_y=dict(type="data", array=df_sum["f1cal_pr_auc_std"]),
                    marker_color="#00B4D8",
                )
            )
            fig_cmp.update_layout(
                barmode="group",
                title=f"Model Comparison ({int(df_sum['n_seeds'].iloc[0])} Seeds, F1-Calibrated)",
                yaxis=dict(range=[0, 1.08], title="Score"),
                **DARK_PLOT_LAYOUT,
            )
            st.plotly_chart(fig_cmp, width="stretch")

            if not df_seed.empty:
                fig_box = go.Figure()
                for mname in df_sum["model"]:
                    sub = df_seed[df_seed["model"] == mname]
                    fig_box.add_trace(go.Box(y=sub["f1cal_f1"], name=mname, boxpoints="all", jitter=0.3))
                fig_box.update_layout(title="Per-Seed F1 Distribution", yaxis_title="Test F1", **DARK_PLOT_LAYOUT)
                st.plotly_chart(fig_box, width="stretch")

            st.markdown("**Summary Table (Mean ± SD across seeds)**")
            st.dataframe(df_sum, width="stretch")

            if not df_wil.empty:
                st.markdown("**Paired Wilcoxon Signed-Rank Tests (Proposed GCN vs. Baselines)**")
                st.dataframe(df_wil, width="stretch")

            with st.expander("Saved High-Resolution Benchmark Plots (PNG)"):
                pcols = st.columns(3)
                for idx, pk in enumerate(("model_comparison", "pr_curve", "confusion_matrix")):
                    if pk in artifacts["plots"]:
                        pcols[idx].image(str(artifacts["plots"][pk]), caption=f"{pk}.png", width="stretch")

    # --- TAB 4: ABLATIONS, LOAO & SCALABILITY ---
    with tab4:
        st.subheader("🧪 Component Ablations, Leave-One-Attack-Type-Out & CPU Scaling")
        df_abl = artifacts["ablations"]
        df_loao = artifacts["loao_generalization"]
        df_scale = artifacts["scalability_benchmark"]

        if not df_abl.empty:
            fig_abl = go.Figure(
                go.Bar(
                    x=df_abl["delta_f1_vs_full"],
                    y=df_abl["variant"],
                    orientation="h",
                    marker_color=["#FF3D00" if x < 0 else "#00E676" for x in df_abl["delta_f1_vs_full"]],
                    text=[f"F1={f:.3f} ({d:+.3f})" for f, d in zip(df_abl["f1"], df_abl["delta_f1_vs_full"])],
                    textposition="auto",
                )
            )
            fig_abl.update_layout(
                title="Ablation & Window-Length Impact (ΔF1 vs. Full 2L GCN)",
                xaxis_title="ΔF1 vs. Full Model",
                height=460,
                **DARK_PLOT_LAYOUT,
            )
            st.plotly_chart(fig_abl, width="stretch")
            with st.expander("Ablations Raw Data"):
                st.dataframe(df_abl, width="stretch")

        col_lo, col_sc = st.columns(2)
        with col_lo:
            if not df_loao.empty:
                fig_lo = go.Figure()
                fig_lo.add_trace(go.Bar(name="Seen Recall", x=df_loao["held_out_attack"], y=df_loao["seen_recall"], marker_color="#00E676"))
                fig_lo.add_trace(go.Bar(name="Unseen Recall (LOAO)", x=df_loao["held_out_attack"], y=df_loao["unseen_recall"], marker_color="#FF3D00"))
                fig_lo.update_layout(barmode="group", title="Leave-One-Attack-Type-Out Generalisation", yaxis=dict(range=[0, 1.05]), **DARK_PLOT_LAYOUT)
                st.plotly_chart(fig_lo, width="stretch")
                st.dataframe(df_loao, width="stretch")
            else:
                st.info("No LOAO results in this bundle.")

        with col_sc:
            if not df_scale.empty:
                beta = float(df_scale["scaling_exponent_beta"].iloc[0])
                fig_sc = make_subplots(specs=[[{"secondary_y": True}]])
                fig_sc.add_trace(go.Scatter(x=df_scale["num_edges"], y=df_scale["gcn_total_ms"], mode="lines+markers", name="GCN Total (ms)", line=dict(color="#00E676", width=3)))
                fig_sc.add_trace(go.Scatter(x=df_scale["num_edges"], y=df_scale["gat_total_ms"], mode="lines+markers", name="GAT Total (ms)", line=dict(color="#FFC107", dash="dash")))
                fig_sc.add_trace(go.Scatter(x=df_scale["num_edges"], y=df_scale["mlp_total_ms"], mode="lines+markers", name="MLP Total (ms)", line=dict(color="#00B4D8", dash="dot")))
                fig_sc.add_trace(
                    go.Scatter(x=df_scale["num_edges"], y=df_scale["peak_traced_mem_mb"], mode="lines+markers", name="Peak Mem (MB)", line=dict(color="#FF3D00")),
                    secondary_y=True,
                )
                fig_sc.update_xaxes(type="log", title_text="Flows per Window |E|")
                fig_sc.update_yaxes(type="log", title_text="Latency (ms)", secondary_y=False)
                fig_sc.update_yaxes(title_text="Memory (MB)", secondary_y=True)
                fig_sc.update_layout(title=f"CPU Scalability (GCN β={beta:.2f})", **DARK_PLOT_LAYOUT)
                st.plotly_chart(fig_sc, width="stretch")
                if "latency_scaling" in artifacts["plots"]:
                    with st.expander("Saved latency_scaling.png"):
                        st.image(str(artifacts["plots"]["latency_scaling"]), width="stretch")

    # --- TAB 5: ADVERSARIAL ROBUSTNESS & DRIFT ---
    with tab5:
        st.subheader("🛡️ Problem-Space Evasion Robustness & Concept-Drift Recovery")
        df_adv = artifacts["adversarial_robustness"]
        df_dr = artifacts["drift_simulation"]

        if not df_adv.empty:
            fig_adv = go.Figure()
            fig_adv.add_trace(
                go.Bar(
                    name="Clean-Trained GCN F1",
                    x=df_adv["strategy"],
                    y=df_adv["clean_gcn_f1"],
                    marker_color="#FF3D00",
                    text=[f"ρ={r:.2f}" for r in df_adv["clean_gcn_retention"]],
                    textposition="outside",
                )
            )
            fig_adv.add_trace(
                go.Bar(
                    name="Adversarially-Augmented GCN F1",
                    x=df_adv["strategy"],
                    y=df_adv["aug_gcn_f1"],
                    marker_color="#00E676",
                    text=[f"ρ={r:.2f}" for r in df_adv["aug_gcn_retention"]],
                    textposition="outside",
                )
            )
            fig_adv.update_layout(
                barmode="group",
                title="Evasion Robustness (F1 & Retention Ratio ρ)",
                yaxis=dict(range=[0, 1.15], title="Test F1"),
                **DARK_PLOT_LAYOUT,
            )
            st.plotly_chart(fig_adv, width="stretch")
            st.dataframe(df_adv, width="stretch")

        if not df_dr.empty:
            st.markdown("---")
            st.markdown("**Concept-Drift Detection (D1 Binomial Test + D2 PSI) & SOC-Verdict Retraining**")
            fig_dr = make_subplots(specs=[[{"secondary_y": True}]])
            fig_dr.add_trace(go.Bar(name="F1 Score", x=df_dr["condition"], y=df_dr["f1"], marker_color="#00E676"), secondary_y=False)
            fig_dr.add_trace(go.Scatter(name="FPR (%)", x=df_dr["condition"], y=df_dr["fpr_pct"], mode="lines+markers", line=dict(color="#FF3D00", width=3)), secondary_y=True)
            fig_dr.update_yaxes(range=[0, 1.08], title_text="F1 Score", secondary_y=False)
            fig_dr.update_yaxes(title_text="False Positive Rate (%)", secondary_y=True)
            fig_dr.update_layout(title="Pre-Drift vs. Post-Drift vs. Retrained Recovery", **DARK_PLOT_LAYOUT)
            st.plotly_chart(fig_dr, width="stretch")
            st.dataframe(df_dr, width="stretch")

    # --- TAB 6: MULTI-HOP INCIDENTS & DOWNLOADS ---
    with tab6:
        st.subheader("🔍 Explained Multi-Hop Incidents & Downloadable Reports")
        incidents = artifacts["incidents_explained"]
        if not incidents:
            st.info("No explained incidents saved in `incidents_explained.json` for this bundle.")
        else:
            inc_labels = [
                f"{inc.get('incident_id', f'INC-{i+1}')} | Priority={inc['priority_score']} | "
                f"Alerts={inc['num_alerts']} | MaxDepth={inc['max_chain_depth']}"
                for i, inc in enumerate(incidents)
            ]
            chosen_lbl = st.selectbox("Select Ranked Incident", inc_labels, index=0)
            inc = incidents[inc_labels.index(chosen_lbl)]

            ic1, ic2, ic3, ic4 = st.columns(4)
            ic1.metric("Priority Score", f"{inc['priority_score']:.2f}")
            ic2.metric("Max Chain Depth", f"{inc['max_chain_depth']}")
            ic3.metric("Alerted Hops", f"{inc['num_alerts']}")
            ic4.metric("True Malicious", f"{inc['true_malicious_alerts']}")
            st.caption(f"Window: `{inc['start_s']}s → {inc['end_s']}s` | Involved Hosts: `{', '.join(inc['involved_hosts'])}`")

            hops = inc.get("hops", [])
            if hops:
                hops_table = pd.DataFrame(
                    [
                        {
                            "timestamp_s": h["timestamp_s"],
                            "path": f"{h['src_ip']} → {h['dst_ip']}:{h['dst_port']}",
                            "score": h["score"],
                            "chain_depth": h["chain_depth"],
                            "attack_type": h["attack_type"],
                            "top_reason": ", ".join(f"{f['feature']}({f['z_deviation']:+.2f}σ)" for f in h.get("top_deviating_features", [])[:3]),
                        }
                        for h in hops
                    ]
                )
                st.dataframe(hops_table, width="stretch", height=240)

                hop_idx = st.slider("Inspect Hop Explanation", 0, len(hops) - 1, 0)
                hop = hops[hop_idx]
                hc1, hc2 = st.columns([3, 2])
                with hc1:
                    feats = hop.get("top_deviating_features", [])
                    if feats:
                        fig_dev = go.Figure(
                            go.Bar(
                                x=[f["z_deviation"] for f in feats],
                                y=[f["feature"] for f in feats],
                                orientation="h",
                                marker_color=["#FF3D00" if f["z_deviation"] > 0 else "#00B4D8" for f in feats],
                                text=[f"raw={f['raw_value']}" for f in feats],
                                textposition="auto",
                            )
                        )
                        fig_dev.update_layout(
                            title=f"Feature Z-Deviations: {hop['src_ip']} → {hop['dst_ip']}:{hop['dst_port']}",
                            xaxis_title="Standardized Deviation from Benign Baseline (σ)",
                            **DARK_PLOT_LAYOUT,
                        )
                        st.plotly_chart(fig_dev, width="stretch")
                with hc2:
                    st.markdown("**Normalized GCN Neighbor Weights**")
                    st.markdown(f"*Source `{hop['src_ip']}` top neighbors:*")
                    st.json(hop.get("src_top_neighbors", []))
                    st.markdown(f"*Destination `{hop['dst_ip']}` top neighbors:*")
                    st.json(hop.get("dst_top_neighbors", []))

        st.markdown("---")
        st.subheader("⬇️ Downloadable Research & SOC Reports")
        dl_cols = st.columns(4)
        downloads = [
            ("summary_report.json", json.dumps(artifacts["summary_report"], indent=2), "application/json"),
            ("incidents_explained.json", json.dumps(artifacts["incidents_explained"], indent=2), "application/json"),
            ("model_comparison_summary.csv", artifacts["model_comparison_summary"].to_csv(index=False), "text/csv"),
            ("ablations.csv", artifacts["ablations"].to_csv(index=False), "text/csv"),
        ]
        for col, (fname, content, mime) in zip(dl_cols, downloads):
            if content and content.strip() not in ("", "{}", "[]"):
                col.download_button(f"⬇️ {fname}", data=content.encode("utf-8"), file_name=fname, mime=mime, width="stretch")


if __name__ == "__main__":
    main()
