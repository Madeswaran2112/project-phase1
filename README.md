# Lateral Movement Detection with Graph Convolutional Networks

A leakage-free, graph-based Network Intrusion Detection System (NIDS) that models NetFlow traffic as sliding-window host graphs and uses an edge-classifying GCN to detect multi-hop lateral movement. The project ships with a reproducible CLI training/evaluation pipeline, a built-in synthetic enterprise testbed, and a Streamlit SOC dashboard.

![Python](https://img.shields.io/badge/Python-3.13-blue)
![PyTorch Geometric](https://img.shields.io/badge/PyTorch-Geometric-red)
![Streamlit](https://img.shields.io/badge/Streamlit-1.61-ff4b4b)
![Task](https://img.shields.io/badge/Task-Edge%20Classification-green)

---

## Table of Contents

1. [Overview](#overview)
2. [Dataset](#dataset)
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
13. [Author](#author)

---

## Overview

Traditional flow-level classifiers treat every NetFlow record independently. Lateral movement, however, is a *relational* behaviour: an attacker hops from host to host, leaving a chain of connections that only makes sense when viewed as a graph. This project:

- Builds **time-ordered sliding-window host graphs** from NetFlow records.
- Classifies every **edge (flow)** as benign or malicious using a two-layer GCN encoder plus an edge head.
- Prevents **temporal leakage** through chronological splits with a boundary buffer and strictly causal trailing-history features.
- Benchmarks against Random Forest, gradient boosting, a graph-free MLP, GAT, and E-GraphSAGE over **10 seeds with paired Wilcoxon tests**.
- Reports operational metrics SOC teams care about: **false alerts per hour**, alert-budget thresholds, drift, and retraining.
- Produces **explained incidents** with top deviating features and normalised GCN neighbour weights.

---

## Dataset

### NF-UNSW-NB15-v3 (primary real-world benchmark)

NF-UNSW-NB15-v3 is the NetFlow version of UNSW-NB15, enriched with temporal features such as `FLOW_START_MILLISECONDS`, and labelled by attack category.

| Resource | Link |
|---|---|
| **Download page (all NetFlow v3 datasets)** | https://staff.itee.uq.edu.au/marius/NIDS_datasets |
| Dataset record and DOI | https://doi.org/10.48610/6e0eda1 |
| Dataset record (Research Data Australia) | https://researchdata.edu.au/nf-unsw-nb15-v3/3485172 |
| Dataset paper (arXiv) | https://arxiv.org/abs/2503.04404 |
| Original UNSW-NB15 project page | https://research.unsw.edu.au/projects/unsw-nb15-dataset |

**How to get it**

1. Open the download page above and find the **NF-UNSW-NB15-v3** section.
2. Click the download link, then extract the archive.
3. Place the extracted `NF-UNSW-NB15-v3.csv` somewhere accessible (for example `dataset1/`).

> The extracted `NF-UNSW-NB15-v3.csv` used in this project is about 550.6 MB. Other v3 datasets from the same page (for example NF-ToN-IoT-v3, NF-BoT-IoT-v3, NF-CSE-CIC-IDS2018-v3) are several GB each.

**Note on the Features file:** the archive may also contain `*Features*` schema files. The loader skips these automatically.

### Synthetic Enterprise Testbed (built in)

Because NF-UNSW-NB15-v3 contains generic intrusion classes (Exploits, Fuzzers, Generic, Reconnaissance, Shellcode) and **no multi-hop chains** (`max_chain_depth = 0`), the script includes a generator for a synthetic enterprise network covering true lateral-movement scenarios. Enable it with `--synthetic`.

| Scenario | Description |
|---|---|
| S1 | SMB single-hop |
| S2 | Multi-hop movement chain |
| S3 | Credential/admin-port pivoting |
| S4 | Low-and-slow movement |
| S5 | Fan-out scan |

The generated testbed contains 7,332 flows, of which 1.80% are malicious.

---

## Architecture

```mermaid
flowchart LR
    A[NetFlow CSV / ZIP / Synthetic] --> B[Schema auto-detection and normalisation]
    B --> C[Chronological 60/20/20 split + 60 s buffer]
    C --> D[Sliding-window graph snapshots]
    D --> E[Edge features x11 + Node features x14]
    E --> F[StandardScaler fit on train only]
    F --> G[2-layer GCNConv encoder]
    G --> H[Edge head on z_u, z_v, x_f]
    H --> I[Dual threshold calibration]
    I --> J[Alerts, incidents, reports]
```

### Ingestion and schema detection

`discover_netflow_source` and `load_and_normalize_netflow` auto-detect extracted NetFlow CSVs, stream directly from `.zip` archives, or generate the synthetic testbed. They normalise `IPV4_SRC_ADDR`, `IPV4_DST_ADDR`, `L4_DST_PORT`, `PROTOCOL`, `IN/OUT_BYTES`, `IN/OUT_PKTS`, `TCP_FLAGS`, `FLOW_DURATION_MILLISECONDS`, `FLOW_START_MILLISECONDS`, `Label` and `Attack`, strip infinities and overflows, and sort chronologically.

### Leakage-free splits and graphs

`compute_chronological_boundaries` and `build_sliding_window_snapshots` implement:

- Chronological **60/20/20** split by timestamp quantiles.
- A boundary exclusion buffer of **Δ = 60 s**, so no window straddles two splits.
- Fully vectorised graph construction (no `iterrows` loops).
- Log-weighted adjacency: `A_uv = log(1 + count(u → v))`.
- Strictly causal trailing history (`first_seen < window_start`), so overlapping window copies never leak into `is_new_pair`, `novelty`, or `cold_start`.

### Features

**11 edge features:** `proto_tcp`, `admin_port`, `log_duration`, `log_in_bytes`, `log_out_bytes`, `log_in_pkts`, `log_out_pkts`, `n_tcp_flags`, `log_pkt_size`, `log_rate`, `is_new_pair`

**14 node features:** `log_in_deg`, `log_out_deg`, `log_fanout`, `log_admin_out`, `log_bytes_mean`, `log_bytes_var`, `fail_ratio`, `novelty`, `cold_start`, time-ordered DP `chain_depth`, and training-fitted role one-hots (`role_ws`, `role_srv`, `role_dc`, `role_ext`)

`StandardScaler` is fit on **training windows only**.

### Model, training and calibration

`NetFlowEdgeGCN`, `train_neural_model` and `calibrate_thresholds`:

- Two-layer `GCNConv` encoder.
- Edge head on `[z_u ‖ z_v ‖ x_f]`.
- Optional residual self-feature projection (`use_residual_self=True`, disable with `--no-residual-self`).
- Class-weighted cross-entropy, or focal loss via `--loss focal`.
- Adam (`lr=2e-3`, `weight_decay=5e-4`), gradient clipping at 2.0, early stopping on validation malicious F1.
- Dual **validation-only** thresholds: F1-maximising (`theta_f1`) and alert-budget based (`theta_budget`).

### Baselines

Random Forest, XGBoost (falls back to `HistGradientBoostingClassifier` if `xgboost` is not installed), information-matched Graph-Free MLP (`[x_u ‖ x_v ‖ x_f]`), GAT, and E-GraphSAGE.

---

## Project Structure

```
Main/
├── lateral_movement_gcn_advanced.py   # CLI: training, benchmarks, studies, reports
├── app.py                             # Streamlit SOC dashboard
├── .streamlit/
│   └── config.toml                    # Upload limit and theme
├── outputs_unsw_subset/               # Real NetFlow subset results
│   ├── README.md
│   ├── summary_report.json
│   ├── gcn_lateral_movement_checkpoint.pt
│   ├── pr_curve.png
│   ├── confusion_matrix.png
│   ├── model_comparison.png
│   └── latency_scaling.png
└── outputs_synthetic_testbed/         # Synthetic multi-hop results
    ├── README.md
    ├── incidents_explained.json
    └── gcn_lateral_movement_checkpoint.pt
```

Study results are also written as CSV files such as `ablations.csv`, `loao_generalization.csv`, `adversarial_robustness.csv`, `drift_simulation.csv` and `scalability_benchmark.csv`.

---

## Installation

```powershell
cd "d:\Document\Studies\Project Phase 1\Project\Main"

python -m venv .venv
.venv\Scripts\Activate.ps1

pip install torch torch-geometric
pip install numpy pandas scikit-learn scipy matplotlib plotly pyarrow streamlit

# Optional: native XGBoost instead of the HistGradientBoosting fallback
pip install xgboost
```

> Install PyTorch and PyTorch Geometric using the wheel that matches your Python and CUDA/CPU setup. See the official PyTorch and PyG installation guides if the plain `pip` commands fail.

---

## Usage

### 1. Real NetFlow subset (UNSW-NB15-v3)

```powershell
python lateral_movement_gcn_advanced.py --nrows 20000
```

### 2. Synthetic multi-hop lateral-movement testbed

```powershell
python lateral_movement_gcn_advanced.py --synthetic
```

### 3. Useful options

| Flag | Purpose |
|---|---|
| `--nrows N` | Load only the first N flows of the dataset |
| `--synthetic` | Use the built-in enterprise testbed |
| `--loss focal` | Use focal loss instead of class-weighted cross-entropy |
| `--no-residual-self` | Disable the residual self-feature path |

Run `python lateral_movement_gcn_advanced.py --help` to see every available argument.

---

## Streamlit Dashboard

The dashboard reads the saved checkpoints and result files and presents them as a multi-tab SOC console.

### Run

```powershell
cd "d:\Document\Studies\Project Phase 1\Project\Main"
python -m streamlit run app.py
```

Open http://localhost:8501 in your browser. Run from inside `Main` so Streamlit picks up `.streamlit/config.toml`.

### Large files (up to 6 GB)

Set the upload limit in `.streamlit/config.toml`:

```toml
[server]
maxUploadSize = 6000
```

Streamlit's uploader holds the whole file in memory, so for multi-GB NetFlow files use the **local file path** input in the sidebar instead. It streams the CSV in chunks (pandas `chunksize` or PyArrow) with a progress bar, so the full file is never loaded into RAM. The uploader is best kept as a fallback for smaller files.

### Dashboard capabilities

- Real GCN inference from `gcn_lateral_movement_checkpoint.pt`.
- 10-seed benchmark with Wilcoxon results.
- Ablations, LOAO generalisation, adversarial robustness, drift and retraining, and scalability.
- Explained multi-hop incidents from `incidents_explained.json`.
- Toggle between the UNSW subset and the synthetic testbed.
- Downloadable reports.

---

## Results

All numbers come from post-final-edit runs with 10 seeds and F1-calibrated thresholds.

### A. Real NetFlow subset: NF-UNSW-NB15-v3 (`--nrows 20000`)

Splits: train = 134 windows (68,431 edges, 6,721 positive), val = 33 windows (14,146 edges, 996 positive), test = 37 windows (20,471 edges, 1,553 positive).

| Model | Precision | Recall | F1 (mean ± SD) | PR-AUC | MCC | FPR (%) | Alerts/hr |
|---|---|---|---|---|---|---|---|
| E-GraphSAGE | 0.976 | 1.000 | 0.988 ± 0.007 | 0.993 | 0.987 | 0.21 | 1179.3 |
| **Proposed GCN** | 0.969 | 0.996 | 0.982 ± 0.007 | 0.998 | 0.981 | 0.26 | 1181.9 |
| Random Forest | 0.970 | 0.953 | 0.962 ± 0.004 | 0.991 | 0.959 | 0.24 | 1129.5 |
| Graph-Free MLP | 0.953 | 0.969 | 0.961 ± 0.017 | 0.970 | 0.958 | 0.39 | 1169.5 |
| XGBoost (HistGB fallback) | 0.972 | 0.950 | 0.961 ± 0.005 | 0.991 | 0.958 | 0.22 | 1123.5 |
| GAT | 0.929 | 0.979 | 0.953 ± 0.033 | 0.953 | 0.949 | 0.63 | 1214.2 |

**Paired Wilcoxon (Proposed GCN vs baselines, 10 seeds):**

| Baseline | ΔF1 | Seeds won | p-value |
|---|---|---|---|
| Random Forest | +0.021 | 10/10 | 0.0020 |
| HistGB | +0.022 | 10/10 | 0.0020 |
| Graph-Free MLP | +0.021 | 9/10 | 0.0039 |
| GAT | +0.029 | 10/10 | 0.0020 |
| E-GraphSAGE | −0.005 | 2/10 | 0.1055 (not significant) |

### B. Synthetic multi-hop testbed (`--synthetic`)

Splits: 7,332 flows (1.80% malicious across S1 to S5); train = 600 windows (210 positive), val = 425 windows (180 positive), test = 429 windows (180 positive).

| Model | Precision | Recall | F1 (mean ± SD) | PR-AUC | MCC | FPR (%) | False alerts/hr |
|---|---|---|---|---|---|---|---|
| E-GraphSAGE | 0.972 | 0.992 | 0.982 ± 0.011 | 0.999 | 0.981 | 0.064 | 4.40 |
| GAT | 0.996 | 0.946 | 0.970 ± 0.020 | 0.999 | 0.970 | 0.008 | 0.58 |
| XGBoost (HistGB fallback) | 0.940 | 0.990 | 0.964 ± 0.012 | 0.987 | 0.964 | 0.137 | 9.46 |
| Random Forest | 0.966 | 0.937 | 0.951 ± 0.020 | 0.995 | 0.950 | 0.072 | 4.98 |
| Graph-Free MLP | 0.999 | 0.889 | 0.940 ± 0.021 | 0.997 | 0.941 | 0.002 | 0.17 |
| **Proposed GCN** | 0.997 | 0.867 | 0.926 ± 0.036 | 0.998 | 0.927 | 0.007 | 0.50 |

**Honest comparison:** the Proposed GCN beat RF and HistGB on PR-AUC in 10/10 seeds (p = 0.0020). Under alert-budget calibration it reached F1 = 0.960 ± 0.035 at 0.08 false alerts/hr. At the F1-calibrated threshold it did not outperform Graph-Free MLP (p = 0.375), GAT (p = 0.0195) or E-GraphSAGE (p = 0.0098), which reflects that engineered host features supply most of the signal on small topologies.

---

## Studies Included

| Study | Output file | Key finding |
|---|---|---|
| Ablations (graph, LM features, edge head, 1/2/3 layers, focal loss, no residual, Δ ∈ {30, 60, 120, 300} s) | `ablations.csv` | Removing edge features from the head hurt most (F1 0.896 → 0.743, PR-AUC 0.997 → 0.771) |
| Leave-one-attack-type-out (LOAO) | `loao_generalization.csv` | Recall on withheld techniques dropped sharply (S4_LowAndSlow 0.958 → 0.292, S5_FanOut_Scan 0.958 → 0.500) |
| Adversarial evasion and augmentation | `adversarial_robustness.csv` | `port_blend_100` collapsed clean F1 (0.885 → 0.032); augmentation recovered 0.971 |
| Drift detection and SOC-verdict retraining | `drift_simulation.csv` | F1 fell from 0.972 to 0.235 after drift; retraining recovered 0.871 (0.31% FPR) |
| CPU scalability (Zipf graphs up to 50,000 nodes / 500,000 edges) | `scalability_benchmark.csv` | GCN build + inference ≈ 360 to 377 ms, faster than GAT (≈ 443 to 450 ms) |
| Incident aggregation | `incidents_explained.json` | Top deviating features and normalised GCN neighbour weights per incident |

---

## Known Limitations

- **XGBoost fallback:** if `xgboost` is not installed (`HAS_XGBOOST=False`), the gradient-boosted baseline is `HistGradientBoostingClassifier`, labelled as such in every table. Run `pip install xgboost` for the exact `XGBClassifier` comparison.
- **UNSW is not lateral movement:** NF-UNSW-NB15-v3 has no multi-hop chains (`max_chain_depth = 0`), so only the `--synthetic` run exercises true lateral movement (S1 to S5, `chain_depth > 0`).
- **LM-feature ablation on UNSW:** removing lateral-movement features slightly raised single-seed F1 (0.975 → 0.984) because UNSW attacks are not lateral movement.
- **Unseen attack types:** on UNSW, held-out Exploits recall dropped from 0.973 to 0.602 (PR-AUC 0.989 → 0.945).
- **Drift slice on UNSW:** the short pre-drift test slice contained 0 attacks (106 benign edges). Post-drift F1 fell to 0.648 (FPR 6.92%) and SOC retraining restored F1 = 0.982.
- **Small topologies:** engineered host features carry much of the signal, so graph models show smaller gains on the synthetic testbed.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| Upload fails above 200 MB | Check that `maxUploadSize` is set in `.streamlit/config.toml` and that Streamlit is launched from inside `Main` |
| Browser slows or crashes on a multi-GB file | Use the local file path input rather than the uploader |
| `ModuleNotFoundError: torch_geometric` | Install PyTorch Geometric matching your PyTorch build |
| Different results between runs | Confirm the same seed list, and note that XGBoost vs the HistGB fallback changes the baseline numbers |
| Evasion or RFC1918 anomalies on Python 3.13 | The code uses explicit RFC1918 CIDR checks because `ipaddress.is_private` flags `198.51.100.0/24` as private in Python 3.13 |

---

## Citation

If you use the NetFlow dataset, please cite the dataset and its paper:

- Luay, M., Layeghy, S., Sarhan, M., Hoseininoorbin, S., Moustafa, N., and Portmann, M. (2025). *NF-UNSW-NB15-v3*. The University of Queensland. Dataset. https://doi.org/10.48610/6e0eda1
- Dataset paper: https://arxiv.org/abs/2503.04404

The underlying UNSW-NB15 data was created by Moustafa and Slay (2015); see https://research.unsw.edu.au/projects/unsw-nb15-dataset for the papers to cite. Free use is granted for academic research; commercial use should be agreed with the authors.

---

## Author

**Gururaghav V**, Chennai, Tamil Nadu, India

> Add your license and contact details here before publishing the repository.
