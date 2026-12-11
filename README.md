# Lateral Movement Detection with Graph Convolutional Networks

A leakage-free, graph-based Network Intrusion Detection System (NIDS) that converts NetFlow telemetry into overlapping sliding-window host graphs and classifies individual flows with a two-layer edge-level Graph Convolutional Network (GCN). Includes a reproducible multi-seed CLI benchmark suite, a built-in synthetic enterprise testbed, and a dark-themed Streamlit SOC dashboard capable of streaming multi-gigabyte NetFlow captures.

![Python](https://img.shields.io/badge/Python-3.13-blue)
![PyTorch Geometric](https://img.shields.io/badge/PyTorch-Geometric-red)
![Streamlit](https://img.shields.io/badge/Streamlit-1.61-ff4b4b)
![Task](https://img.shields.io/badge/Task-Edge%20Classification-green)

---

## Table of Contents

1. [Overview](#overview)
2. [Datasets](#datasets)
3. [Architecture](#architecture)
4. [Project Structure](#project-structure)
5. [Installation](#installation)
6. [Usage](#usage)
7. [Streamlit Dashboard](#streamlit-dashboard)
8. [Results](#results)
9. [Studies Included](#studies-included)
10. [Known Limitations](#known-limitations)
11. [Troubleshooting](#troubleshooting)
12. [Citation](#citation)
13. [Authors](#authors)

---

## Overview

Conventional flow-level classifiers inspect each NetFlow record in isolation. Lateral movement, however, is inherently relational: an intruder hops from workstation to server to domain controller using legitimate administrative protocols (SMB, WMI, RDP, WinRM, SSH), leaving behind multi-hop communication patterns that only become clear on a host graph.

This framework:
- Converts streaming NetFlow telemetry into time-ordered, overlapping sliding-window directed host graphs.
- Enriches edges and hosts with lateral-movement signals including administrative port usage, communication novelty, host fan-out, failure ratio, and time-respecting chain depth computed via dynamic programming.
- Enforces strict temporal integrity through chronological `60/20/20` splits, a `60 s` split-boundary buffer, train-only feature scaling, and strictly causal trailing history.
- Benchmarks the proposed GCN against Random Forest, gradient boosting, an information-matched graph-free MLP, GAT, and E-GraphSAGE across 10 random seeds with paired Wilcoxon signed-rank tests.
- Calibrates both F1-maximising and alert-budget operating thresholds, aggregates alerts into chronological incidents with feature-deviation and neighbour-weight explanations, and tests drift recovery and problem-space evasion.

---

## Datasets

### NF-UNSW-NB15-v3 (Primary Real-World Benchmark)

`NF-UNSW-NB15-v3` is the NetFlow v3 edition of UNSW-NB15 enriched with millisecond timestamps (`FLOW_START_MILLISECONDS`) and temporal inter-arrival statistics.

| Resource | Link |
|---|---|
| Download page (all NetFlow v3 datasets) | https://staff.itee.uq.edu.au/marius/NIDS_datasets |
| Dataset record & DOI | https://doi.org/10.48610/6e0eda1 |
| Direct file download (UQ RDM) | https://rdm.uq.edu.au/files/abd2f5d8-e268-4ff0-84fb-f2f7b3ca3e8f |
| Research Data Australia record | https://researchdata.edu.au/nf-unsw-nb15-v3/3485172 |
| Dataset paper (arXiv) | https://arxiv.org/abs/2503.04404 |
| Original UNSW-NB15 project page | https://research.unsw.edu.au/projects/unsw-nb15-dataset |

**Setup:** Download `NF-UNSW-NB15-v3.csv` (`~550.6 MB` extracted) from the UQ NIDS page and place it in a sibling `dataset/` directory or pass its path with `--csv`. Archive `*Features*.csv` schema files are skipped automatically.

### CSE-CIC-IDS2018 (Public Benchmark Reference)

Evaluated in the accompanying manuscript as a dataset-suitability and distribution-shift benchmark (844,710 cleaned flows across 10 daily CSV files; contains generic intrusion labels rather than lateral-movement hops, and 9 of 10 files omit IP endpoints):

| Resource | Link |
|---|---|
| Kaggle CSV distribution (CC BY 4.0) | https://www.kaggle.com/datasets/solarmainframe/ids-intrusion-csv |

### Synthetic Enterprise Testbed (`--synthetic`)

Because `NF-UNSW-NB15-v3` covers generic attack categories (`Exploits`, `Fuzzers`, `Generic`, `Reconnaissance`, `Shellcode`) without multi-hop internal pivoting (`max_chain_depth = 0`), the pipeline includes a built-in synthetic enterprise network generator (18 internal hosts + 24 external peers over 6 simulated hours, `7,332` flows, `1.80%` malicious):

| Scenario | Pattern |
|---|---|
| `S1` | SMB single-hop client-to-server execution |
| `S2` | Multi-hop pivot chain to the domain controller |
| `S3` | Credential-reuse spread across workstations (RDP / WinRM) |
| `S4` | Low-and-slow pivoting spaced across windows |
| `S5` | Fan-out discovery scan followed by targeted hops |

---

## Architecture

```mermaid
flowchart LR
    A[NetFlow CSV / ZIP / Synthetic] --> B[Schema auto-detection and normalization]
    B --> C[Chronological 60/20/20 split + 60 s buffer]
    C --> D[Sliding-window graph snapshots]
    D --> E[11 Edge + 14 Node causal features]
    E --> F[StandardScaler fit on train only]
    F --> G[2-layer GCNConv + residual self-path]
    G --> H["Edge head on [z_u || z_v || x_f]"]
    H --> I[Validation F1 & alert-budget calibration]
    I --> J[Incidents, explanations, and SOC dashboard]
```

- **Ingestion & Normalization:** `discover_netflow_source` and `load_and_normalize_netflow` resolve NetFlow v2/v3/CICFlowMeter columns (`IPV4_SRC_ADDR`, `IPV4_DST_ADDR`, `L4_DST_PORT`, `PROTOCOL`, `IN/OUT_BYTES`, `IN/OUT_PKTS`, `TCP_FLAGS`, `FLOW_DURATION_MILLISECONDS`, `FLOW_START_MILLISECONDS`, `Label`, `Attack`), sanitize infinities/overflows, and sort flows chronologically.
- **Leakage-Free Windowing:** Windows (`Δ = 60 s`, `stride = 10 s`) never cross split boundaries (`60 s` exclusion buffer). Message-passing graphs collapse parallel edges with `A_uv = log(1 + count(u -> v))`, while trailing-history features (`is_new_pair`, `novelty`, `cold_start`) only read timestamps strictly before `window_start`.
- **Edge Features (11):** `proto_tcp`, `admin_port`, `log_duration`, `log_in_bytes`, `log_out_bytes`, `log_in_pkts`, `log_out_pkts`, `n_tcp_flags`, `log_pkt_size`, `log_rate`, `is_new_pair`.
- **Node Features (14):** `log_in_deg`, `log_out_deg`, `log_fanout`, `log_admin_out`, `log_bytes_mean`, `log_bytes_var`, `fail_ratio`, `novelty`, `cold_start`, time-ordered DP `chain_depth`, and training-inferred role one-hots (`role_ws`, `role_srv`, `role_dc`, `role_ext`).
- **Model & Optimization:** Two-layer `GCNConv` encoder with an optional residual self-feature projection (`--no-residual-self` to disable) and a directed edge MLP head on `[z_u || z_v || x_f]`. Trained with class-weighted cross-entropy (`--loss focal` optional), Adam (`lr = 2e-3`, `weight_decay = 5e-4`), gradient clipping at `2.0`, and early stopping on validation malicious F1.
- **Comparators:** Random Forest, XGBoost (falls back to `HistGradientBoostingClassifier` when `xgboost` is absent), feature-matched Graph-Free MLP (`[x_u || x_v || x_f]`), GAT, and E-GraphSAGE.

---

## Project Structure

```text
.
├── .streamlit/
│   └── config.toml                    # Dark SOC theme and 6000 MB upload limit
├── .gitignore
├── requirements.txt
├── README.md
├── app.py                             # 6-tab Streamlit SOC dashboard (chunked streaming)
├── lateral_movement_gcn_advanced.py   # Main CLI training, benchmark, and evaluation suite
├── EdgeLvlGCNClassifier.py            # Earlier standalone edge-level GCN prototype
├── GCNtraining2.py                    # Earlier node-level GCN prototype
├── RandomForestOnNetflow.py           # Earlier Random Forest baseline
├── outputs_unsw_subset/               # Saved 10-seed UNSW-NB15-v3 results, plots & checkpoint
│   ├── gcn_lateral_movement_checkpoint.pt
│   ├── model_comparison_summary.csv
│   ├── wilcoxon_tests.csv
│   ├── ablations.csv
│   ├── loao_generalization.csv
│   ├── adversarial_robustness.csv
│   ├── drift_simulation.csv
│   ├── scalability_benchmark.csv
│   ├── incidents_explained.json
│   ├── summary_report.json
│   └── *.png
└── outputs_synthetic_testbed/         # Saved 10-seed synthetic S1–S5 results, plots & checkpoint
    └── ...
```

---

## Installation

```powershell
git clone https://github.com/Madeswaran2112/project-phase1.git
cd project-phase1

python -m venv .venv
.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

If you want native `XGBClassifier` instead of the automatic `HistGradientBoostingClassifier` fallback:

```powershell
pip install xgboost
```

> Install the PyTorch and PyTorch Geometric wheels matching your Python and CUDA/CPU environment if the default wheel resolution needs a specific index URL.

---

## Usage

### Run on `NF-UNSW-NB15-v3` (auto-detected or explicit path)

```powershell
python lateral_movement_gcn_advanced.py --nrows 20000 --n-seeds 10 --output-dir outputs_unsw_subset
python lateral_movement_gcn_advanced.py --csv path/to/NF-UNSW-NB15-v3.csv --nrows 50000
```

### Run on the Synthetic Multi-Hop Testbed

```powershell
python lateral_movement_gcn_advanced.py --synthetic --n-seeds 10 --output-dir outputs_synthetic_testbed
```

### Common CLI Flags

| Flag | Description |
|---|---|
| `--csv PATH` | Path to `.csv`, `.zip`, or `archive.zip::member.csv` |
| `--nrows N` | Number of rows to load (`<= 0` reads the entire file) |
| `--synthetic` | Run the built-in multi-hop enterprise testbed |
| `--loss focal` | Switch from class-weighted cross-entropy to focal loss (`gamma = 2.0`) |
| `--no-residual-self` | Disable the residual self-feature projection in the GCN encoder |
| `--n-seeds K` | Number of random seeds for multi-seed evaluation and Wilcoxon tests |

Run `python lateral_movement_gcn_advanced.py --help` for the complete list of options.

---

## Streamlit Dashboard

Launch from the repository root so Streamlit loads `.streamlit/config.toml`:

```powershell
python -m streamlit run app.py
```

Open http://localhost:8501 in your browser.

### Handling Multi-Gigabyte NetFlow Files (up to 6 GB)

`.streamlit/config.toml` raises `maxUploadSize = 6000`, and the dashboard supports three input modes:
- **Local File Stream (Recommended for 1–6 GB files):** Reads the CSV in chunks via PyArrow or `pandas.read_csv(..., chunksize=...)` with a progress bar and bounded score reservoirs, keeping RAM usage low.
- **File Uploader (Fallback for smaller CSVs):** Best kept for smaller files because Streamlit's uploader buffers uploaded bytes in memory.
- **Synthetic Enterprise Testbed:** Generates and scores the 6-hour S1–S5 testbed on the fly.

### Dashboard Tabs
1. **Live GCN Inference:** Real checkpoint scoring, PR-AUC/F1/MCC/FPR, out-of-sample live RF comparison, score distribution, and downloadable alert CSV.
2. **Attack Path Graph:** Interactive PyVis directed host topology highlighting flagged edges and host roles.
3. **10-Seed & Wilcoxon:** Multi-seed boxplots, summary metrics, and paired Wilcoxon tests.
4. **Ablations, LOAO & Scale:** Component/window ablations, unseen-attack recall, and CPU latency/memory scaling.
5. **Evasion & Drift:** Clean vs. adversarially augmented GCN F1 and Algorithm-3 drift recovery.
6. **Incidents & Reports:** Chronological incident path explorer with feature z-deviations, normalized GCN neighbour weights, and downloadable JSON/CSV reports.

---

## Results

All tables below come from 10-seed evaluations using F1-calibrated validation thresholds. In this environment `xgboost` was not installed (`HAS_XGBOOST=False`), so the gradient-boosted comparator ran as `HistGradientBoostingClassifier`.

### A. Real NetFlow Subset — `NF-UNSW-NB15-v3` (`20,000` flows)

Splits: train = `134` windows (`68,431` edges, `6,721` pos), val = `33` windows (`14,146` edges, `996` pos), test = `37` windows (`20,471` edges, `1,553` pos).

| Model | Precision | Recall | F1 (mean ± SD) | PR-AUC | MCC | FPR (%) | Alerts/hr |
|---|---|---|---|---|---|---|---|
| E-GraphSAGE | 0.976 | 1.000 | 0.988 ± 0.007 | 0.993 | 0.987 | 0.21 | 1179.3 |
| **Proposed GCN** | 0.969 | 0.996 | 0.982 ± 0.007 | 0.998 | 0.981 | 0.26 | 1181.9 |
| Random Forest | 0.970 | 0.953 | 0.962 ± 0.004 | 0.991 | 0.959 | 0.24 | 1129.5 |
| Graph-Free MLP | 0.953 | 0.969 | 0.961 ± 0.017 | 0.970 | 0.958 | 0.39 | 1169.5 |
| XGBoost (HistGB fallback) | 0.972 | 0.950 | 0.961 ± 0.005 | 0.991 | 0.958 | 0.22 | 1123.5 |
| GAT | 0.929 | 0.979 | 0.953 ± 0.033 | 0.953 | 0.949 | 0.63 | 1214.2 |

Paired Wilcoxon tests (`Proposed GCN` vs. baselines, 10 seeds): beats Random Forest (`+0.021` F1, `10/10`, `p = 0.0020`), HistGB (`+0.022`, `10/10`, `p = 0.0020`), Graph-Free MLP (`+0.021`, `9/10`, `p = 0.0039`), and GAT (`+0.029`, `10/10`, `p = 0.0020`); trails E-GraphSAGE slightly (`-0.005`, `p = 0.1055`, not significant).

### B. Synthetic Multi-Hop Testbed (`--synthetic`, `7,332` flows, `1.80%` malicious)

Splits: train = `600` windows (`210` pos), val = `425` windows (`180` pos), test = `429` windows (`180` pos).

| Model | Precision | Recall | F1 (mean ± SD) | PR-AUC | MCC | FPR (%) | False alerts/hr |
|---|---|---|---|---|---|---|---|
| E-GraphSAGE | 0.972 | 0.992 | 0.982 ± 0.011 | 0.999 | 0.981 | 0.064 | 4.40 |
| GAT | 0.996 | 0.946 | 0.970 ± 0.020 | 0.999 | 0.970 | 0.008 | 0.58 |
| XGBoost (HistGB fallback) | 0.940 | 0.990 | 0.964 ± 0.012 | 0.987 | 0.964 | 0.137 | 9.46 |
| Random Forest | 0.966 | 0.937 | 0.951 ± 0.020 | 0.995 | 0.950 | 0.072 | 4.98 |
| Graph-Free MLP | 0.999 | 0.889 | 0.940 ± 0.021 | 0.997 | 0.941 | 0.002 | 0.17 |
| **Proposed GCN** | 0.997 | 0.867 | 0.926 ± 0.036 | 0.998 | 0.927 | 0.007 | 0.50 |

On the synthetic testbed, `Proposed GCN` beat RF and HistGB on PR-AUC in all `10/10` seeds (`p = 0.0020`) and reached `F1 = 0.960 ± 0.035` (`0.08` false alerts/hr) under alert-budget calibration, while at the F1-calibrated threshold it did not outperform the Graph-Free MLP (`p = 0.375`), GAT (`p = 0.0195`), or E-GraphSAGE (`p = 0.0098`)—reflecting that engineered host context already captures much of the signal on compact topologies.

| Model Comparison (UNSW-NB15, 10 Seeds) | Precision-Recall Curves (UNSW-NB15) | CPU Latency & Memory Scaling |
| :---: | :---: | :---: |
| ![Model Comparison](outputs_unsw_subset/model_comparison.png) | ![PR Curve](outputs_unsw_subset/pr_curve.png) | ![Latency Scaling](outputs_synthetic_testbed/latency_scaling.png) |

---

## Studies Included

| Study | Artifact | Key Observation |
|---|---|---|
| Component & window ablations (`Δ ∈ {30, 60, 120, 300} s`) | `ablations.csv` | Removing edge features in the head caused the largest drop on synthetic data (`F1: 0.896 -> 0.743`, `PR-AUC: 0.997 -> 0.771`) |
| Leave-one-attack-type-out (LOAO) | `loao_generalization.csv` | Recall dropped sharply on unseen scenarios (`S4_LowAndSlow: 0.958 -> 0.292`, `S5_FanOut_Scan: 0.958 -> 0.500`; UNSW `Exploits: 0.973 -> 0.602`) |
| Problem-space evasion & augmentation | `adversarial_robustness.csv` | `port_blend_100` collapsed clean GCN F1 (`0.885 -> 0.032`); adversarial augmentation recovered `0.971` |
| Concept drift & SOC retraining | `drift_simulation.csv` | Synthetic post-drift F1 fell from `0.972` to `0.235` before SOC-verdict replay restored `0.871` (`0.31%` FPR) |
| CPU scalability (Zipf graphs up to `50k` nodes / `500k` edges) | `scalability_benchmark.csv` | GCN build + inference ran in `360.5–377.4 ms` (`~49.8 MB` traced peak memory), faster than GAT (`442.7–450.0 ms`) |
| Incident aggregation & explanations | `incidents_explained.json` | Ranked host/time incidents with top standardized feature deviations and normalised neighbour weights |

---

## Known Limitations

- **UNSW-NB15 is non-lateral-movement:** Because `NF-UNSW-NB15-v3` contains generic intrusion classes (`max_chain_depth = 0`), removing lateral-movement features on UNSW slightly raised single-seed F1 (`0.975 -> 0.984`); true multi-hop behavior is exercised in `--synthetic`.
- **Unseen attack techniques:** Supervised edge classification struggles to generalize zero-shot to attack strategies withheld from training (LOAO results above) and benefits from periodic purple-team replay.
- **Short UNSW pre-drift slice:** In the 20k UNSW subset drift test, the pre-drift window happened to contain 0 attack flows (`106` benign edges), while post-drift F1 dropped to `0.648` (`6.92%` FPR) before retraining restored `0.982`.
- **Gradient-boosting fallback:** When `xgboost` is absent, `HistGradientBoostingClassifier` runs as a labelled fallback.

---

## Troubleshooting

| Issue | Solution |
|---|---|
| Upload fails above 200 MB | Launch `streamlit run app.py` from inside the folder containing `.streamlit/config.toml` (`maxUploadSize = 6000`). |
| Browser slows down on multi-GB files | Switch from file upload to **Local File Stream** in the sidebar to stream chunks directly from disk. |
| `ModuleNotFoundError: torch_geometric` | Install PyTorch Geometric wheels matching your Python and PyTorch version. |
| `XGBoost (HistGB fallback)` shown in tables | Run `pip install xgboost` if you want native `XGBClassifier` results. |

---

## Citation

If you use the `NF-UNSW-NB15-v3` dataset, please cite:

- Luay, M., Layeghy, S., Sarhan, M., Hoseininoorbin, S., Moustafa, N., & Portmann, M. (2025). *NF-UNSW-NB15-v3*. The University of Queensland. Dataset. https://doi.org/10.48610/6e0eda1
- Luay, M. et al. (2025). *Temporal Analysis of NetFlow Datasets for Network Intrusion Detection Systems*. arXiv:2503.04404. https://arxiv.org/abs/2503.04404

Original UNSW-NB15 dataset by Moustafa & Slay (2015): https://research.unsw.edu.au/projects/unsw-nb15-dataset.

---

## Authors

**Gururaghav V** (`V. Guru Raghav Ponjeevith`) · P. Sundaravadivel · G. Abinaya · S. Harisha · M. Madeswaran  
Saveetha Engineering College, Chennai, Tamil Nadu, India
