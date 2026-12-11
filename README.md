# 🛡️ Graph-Based Learning for Real-Time Lateral Movement Detection in Enterprise Networks Using NetFlow Telemetry

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C.svg)](https://pytorch.org/)
[![PyTorch Geometric](https://img.shields.io/badge/PyG-Graph%20Learning-3C2179.svg)](https://pytorch-geometric.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/Streamlit-SOC%20Dashboard-FF4B4B.svg)](https://streamlit.io/)

> **Paper:** *Graph Based Learning for Real Time Lateral Movement Detection in Enterprise Networks Using NetFlow Telemetry*  
> **Authors:** P. Sundaravadivel\*, G. Abinaya, S. Harisha, M. Madeswaran, V. Guru Raghav Ponjeevith  
> **Affiliation:** Saveetha Engineering College, Chennai, Tamil Nadu, India — 602105  
> **Corresponding Author:** P. Sundaravadivel (`sundaravadivelp641@gmail.com`)

---

## 📌 Overview

Enterprise intrusions rarely compromise high-value assets in a single hop. After initial access, adversaries rely on **living-off-the-land lateral movement (MITRE ATT&CK TA0008)**—reusing legitimate administrative channels such as **SMB (445)**, **WMI/RPC (135)**, **RDP (3389)**, **WinRM (5985/5986)**, and **SSH (22)** to pivot across hosts. Treating each NetFlow record independently discards the multi-hop topology, temporal ordering, and host-role context that separate coordinated pivoting from routine administration.

This repository provides the full, production-style Python implementation and interactive **Zero-Trust AI SOC Dashboard** for our paper:
1. **`lateral_movement_gcn_advanced.py`**: End-to-end training, chronological leakage-free evaluation, 10-seed statistical benchmarking (with Wilcoxon signed-rank tests), component & window ablations, leave-one-attack-type-out (LOAO) generalisation, CPU latency/memory scalability profiling, problem-space adversarial evasion & augmentation, concept-drift detection (`D1`/`D2`) with SOC-verdict retraining, and multi-hop incident aggregation with explanations.
2. **`app.py`**: Dark-themed 6-tab **Streamlit SOC Dashboard** wired directly to `lateral_movement_gcn_advanced.py` and trained `gcn_lateral_movement_checkpoint.pt` checkpoints, featuring bounded-memory **chunked CSV streaming (`PyArrow` / `Pandas`)** for NetFlow files up to **6 GB**.

---

## 🏗️ System Architecture

```mermaid
flowchart LR
    A["NetFlow Telemetry Stream<br/>(CSV / ZIP / Synthetic S1–S5)"] --> B["Chronological 60/20/20 Split<br/>+ Boundary Exclusion Buffer (Δ = 60 s)"]
    B --> C["Overlapping Sliding Windows<br/>(Δ = 60 s, Stride s = 10 s)"]
    C --> D["Vectorized Graph & Causal Features<br/>11 Edge Feats + 14 Node Feats + DP Chain Depth"]
    D --> E["Train-Only StandardScaler<br/>(Zero Look-Ahead Leakage)"]
    E --> F["2-Layer GCN Encoder<br/>+ Optional Residual Self-Path"]
    F --> G["Directed Edge Head<br/>MLP([z_u || z_v || x_f])"]
    G --> H["Validation Calibration<br/>(F1-Max & Alert-Budget Thresholds)"]
    H --> I["Incident Merging & Explanations<br/>(Feature Z-Deviations + GCN Neighbor Weights)"]
    I --> J["6-Tab Dark SOC Dashboard (app.py)<br/>& Checkpoint / CSV / JSON / PNG Artifacts"]
```

---

## 📂 Repository Structure

```text
Main/
├── .streamlit/
│   └── config.toml                    # Dark SOC theme & maxUploadSize = 6000 MB
├── .gitignore                         # Excludes caches, PyVis lib/, logs, and raw multi-GB archives
├── requirements.txt                   # Python dependencies
├── README.md                          # Project documentation (this file)
├── app.py                             # 6-tab Streamlit SOC Dashboard with 6 GB chunked streaming
├── lateral_movement_gcn_advanced.py   # Full CLI training, benchmark, ablation, evasion & drift suite
├── EdgeLvlGCNClassifier.py            # Earlier standalone edge-level GCN prototype
├── GCNtraining2.py                    # Earlier node-level GCN prototype
├── RandomForestOnNetflow.py           # Earlier Random Forest flow baseline
├── outputs_unsw_subset/               # Verified 10-seed results on NF-UNSW-NB15-v3 (20k flows)
│   ├── gcn_lateral_movement_checkpoint.pt
│   ├── model_comparison_summary.csv
│   ├── wilcoxon_tests.csv
│   ├── ablations.csv
│   ├── loao_generalization.csv
│   ├── adversarial_robustness.csv
│   ├── drift_simulation.csv
│   ├── scalability_benchmark.csv
│   ├── incidents_explained.json
│   └── *.png / summary_report.json
└── outputs_synthetic_testbed/         # Verified 10-seed results on Synthetic Enterprise Testbed (S1–S5)
    ├── gcn_lateral_movement_checkpoint.pt
    ├── ...
```

---

## 📊 Datasets & Links

This framework was evaluated across public standardized NetFlow / intrusion-detection corpora and a controlled multi-hop enterprise testbed:

| Dataset | Description & Role | Official Link |
| :--- | :--- | :--- |
| **CSE-CIC-IDS2018** *(Paper Data Availability)* | Public Kaggle CSV distribution (CC BY 4.0, 10 daily files, 844,710 cleaned flows used in the manuscript's dataset-suitability and distribution-shift analysis). | [Kaggle: CSE-CIC-IDS2018 CSV (`solarmainframe/ids-intrusion-csv`)](https://www.kaggle.com/datasets/solarmainframe/ids-intrusion-csv) |
| **UQ NetFlow v3 / v2 Datasets** *(Local Benchmark Suite)* | Standardized NetFlow-format NIDS corpora (`NF-UNSW-NB15-v3`, `NF-ToN-IoT-v3`, `NF-CICIDS2018-v3`, `NF-BoT-IoT-v3`, plus v2 editions) by Sarhan, Layeghy, Luay, Moustafa & Portmann (University of Queensland). | [UQ NIDS Datasets Portal](https://staff.itee.uq.edu.au/marius/NIDS_datasets/) · [NF-UNSW-NB15-v3 Record (`UQ:6f74a0c`)](https://espace.library.uq.edu.au/view/UQ:6f74a0c) · [Direct `NF-UNSW-NB15-v3.csv` (UQ RDM)](https://rdm.uq.edu.au/files/abd2f5d8-e268-4ff0-84fb-f2f7b3ca3e8f) |
| **Standardized NetFlow Feature Paper** | Feature schema standardization (`43` v2 features / `53+` v3 extended temporal features). | [Mobile Netw. Appl. 2022 (`DOI: 10.1007/s11036-021-01843-0`)](https://doi.org/10.1007/s11036-021-01843-0) |
| **Synthetic Enterprise Testbed** *(Built-in `--synthetic`)* | Controlled 18-internal-host + 24-external-peer topology over 6 simulated hours (`7,332` flows, `1.80%` malicious) implementing 5 MITRE ATT&CK lateral-movement scenarios (`S1` SMB single-hop, `S2` multi-hop chain to DC, `S3` credential reuse, `S4` low-and-slow pivoting, `S5` fan-out scan + hops). | Generated directly via `lateral_movement_gcn_advanced.py --synthetic` |

> **Important Note on Public Benchmarks:** As documented in the manuscript (Section 8.14), generic flow corpora such as CSE-CIC-IDS2018 and `NF-UNSW-NB15-v3` label attack categories (e.g., *Exploits*, *Fuzzers*, *Bot*, *Reconnaissance*) rather than multi-hop internal lateral-movement chains (`chain_depth = 0`), and 9 of 10 CSE-CIC-IDS2018 Kaggle CSVs omit host IP endpoints. Both real NetFlow streams and the `--synthetic` multi-hop testbed are therefore evaluated and reported side by side.

---

## ⚙️ Feature Engineering & Model Details

### Edge (Flow) Features (`11` features, log-scaled)
| Feature | Definition |
| :--- | :--- |
| `proto_tcp` | `1` if `PROTOCOL == 6` (TCP), else `0` |
| `admin_port` | `1` if `L4_DST_PORT` $\in \{22, 135, 445, 3389, 5985, 5986\}$ |
| `log_duration` | $\log(1 + \text{duration\_s})$ |
| `log_in_bytes`, `log_out_bytes` | $\log(1 + \text{in\_bytes})$, $\log(1 + \text{out\_bytes})$ |
| `log_in_pkts`, `log_out_pkts` | $\log(1 + \text{in\_pkts})$, $\log(1 + \text{out\_pkts})$ |
| `n_tcp_flags` | Popcount of cumulative `TCP_FLAGS` bits |
| `log_pkt_size` | $\log(1 + (\text{in\_bytes} + \text{out\_bytes}) / \max(\text{in\_pkts} + \text{out\_pkts}, 1))$ |
| `log_rate` | $\log(1 + (\text{in\_bytes} + \text{out\_bytes}) / \max(\text{duration\_s}, 0.05))$ |
| `is_new_pair` | `1` if `(src, dst, dst_port)` was **not** observed strictly before `window_start` |

### Node (Host) Features (`14` features)
| Feature | Definition |
| :--- | :--- |
| `log_in_deg`, `log_out_deg` | $\log(1 + \text{window incoming / outgoing flow count})$ |
| `log_fanout` | $\log(1 + \text{distinct destination hosts contacted in window})$ |
| `log_admin_out` | $\log(1 + \text{outgoing flows on administrative ports})$ |
| `log_bytes_mean`, `log_bytes_var` | $\log(1 + \text{mean / variance of incident bytes})$ |
| `fail_ratio` | Fraction of incident flows with TCP `RST` (`flags & 0x04`) or `duration < 0.5 s` |
| `novelty` | Fraction of current-window peers unseen before `window_start` |
| `cold_start` | `1` if host appeared in `< 3` prior windows before `window_start` |
| `chain_depth` | Longest time-respecting administrative path ending at host inside the window (single-pass DP: $\text{depth}[v] \leftarrow \max(\text{depth}[v], \text{depth}[u] + 1)$) |
| `role_ws`, `role_srv`, `role_dc`, `role_ext` | Training-fitted one-hot host role (workstation, server, domain controller, external aggregate) |

### Training & Calibration Protocol
* **Zero Leakage:** Chronological `60% / 20% / 20%` split by flow-timestamp quantiles with a `60 s` exclusion buffer across split boundaries; `StandardScaler` and host role inference fitted on training traffic only.
* **Architecture:** 2-layer `GCNConv` over collapsed weighted adjacency $A_{uv} = \log(1 + \text{count}(u \to v))$, optional residual self-feature projection (`use_residual_self=True`), and a 2-hidden-layer directed edge MLP head on $[z_u \parallel z_v \parallel x_f]$.
* **Optimization:** Class-weighted cross-entropy (or `--loss focal`), Adam (`lr=2e-3`, `weight_decay=5e-4`), gradient-norm clipping at `2.0`, early stopping on validation malicious F1.
* **Calibration:** Validation-only sweeps select both an **F1-maximising cutoff** (`theta_f1`) and an **alert-budget cutoff** (`theta_budget`) targeting configurable benign false alerts per hour.

---

## 🚀 Quick Start

### 1. Install Dependencies

```powershell
cd "Main"
pip install -r requirements.txt
# Optional: install native xgboost (if omitted, pipeline falls back cleanly to HistGradientBoostingClassifier)
# pip install xgboost
```

### 2. Run the Full Training, Benchmark & Analysis Pipeline (CLI)

```powershell
# Auto-detect local NetFlow CSV or dataset/*.zip and run 10 seeds + all studies
python lateral_movement_gcn_advanced.py --nrows 20000 --n-seeds 10 --output-dir outputs_unsw_subset

# Explicit CSV path (or zip_path::member.csv)
python lateral_movement_gcn_advanced.py --csv "../dataset/dataset1/NF-UNSW-NB15-v3.csv" --nrows 50000 --n-seeds 10

# Synthetic multi-hop lateral-movement enterprise testbed (Scenarios S1–S5)
python lateral_movement_gcn_advanced.py --synthetic --n-seeds 10 --output-dir outputs_synthetic_testbed

# Optional flags: focal loss or disabling residual self-feature path
python lateral_movement_gcn_advanced.py --synthetic --loss focal --no-residual-self
```

### 3. Launch the 6-Tab Dark SOC Streamlit Dashboard

Run from inside `Main/` so Streamlit loads `.streamlit/config.toml` (`maxUploadSize = 6000`):

```powershell
cd "Main"
python -m streamlit run app.py
```

> **Large-File Tip (Up to 6 GB):** Streamlit's `st.file_uploader` buffers uploaded bytes in RAM. For multi-GB captures (e.g., `NF-ToN-IoT-v3.csv` at `5.0 GB` or `NF-CICIDS2018-v3.csv` at `4.0 GB`), use **Local File Stream (Chunked — Recommended)** in the sidebar, which streams chunks via `PyArrow` / `Pandas chunksize` with bounded memory and a live progress bar.

---

## 📈 Verified Experimental Results (Observed Runs)

> **Transparency Note:** `xgboost` is not installed in the verification environment (`HAS_XGBOOST=False`), so gradient-boosted comparisons below used `sklearn.ensemble.HistGradientBoostingClassifier` (`XGBoost (HistGB fallback)`). All metrics are reported honestly without smoothing or inflation.

### A. Real NetFlow Subset — `NF-UNSW-NB15-v3.csv` (`20,000` flows, 10 seeds, F1-Calibrated)

| Model | Precision | Recall | F1 (Mean ± SD) | PR-AUC | MCC | FPR (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **E-GraphSAGE** | 0.976 | 1.000 | **0.988 ± 0.007** | 0.993 | 0.987 | 0.21 |
| **Proposed GCN** | 0.969 | 0.996 | **0.982 ± 0.007** | 0.998 | 0.981 | 0.26 |
| **Random Forest** | 0.970 | 0.953 | **0.962 ± 0.004** | 0.991 | 0.959 | 0.24 |
| **Graph-Free MLP** | 0.953 | 0.969 | **0.961 ± 0.017** | 0.970 | 0.958 | 0.39 |
| **XGBoost (HistGB fallback)** | 0.972 | 0.950 | **0.961 ± 0.005** | 0.991 | 0.958 | 0.22 |
| **GAT** | 0.929 | 0.979 | **0.953 ± 0.033** | 0.953 | 0.949 | 0.63 |

* **Paired Wilcoxon (10 seeds):** `Proposed GCN` outperformed `Random Forest` (`+0.021` F1, `10/10`, `p = 0.0020`), `HistGB` (`+0.022`, `10/10`, `p = 0.0020`), `Graph-Free MLP` (`+0.021`, `9/10`, `p = 0.0039`), and `GAT` (`+0.029`, `10/10`, `p = 0.0020`); it was slightly below `E-GraphSAGE` (`-0.005`, `p = 0.1055`, not significant).

### B. Synthetic Enterprise Testbed — Scenarios `S1–S5` (`7,332` flows, `1.80%` malicious, 10 seeds)

| Model | Precision | Recall | F1 (Mean ± SD) | PR-AUC | MCC | FPR (%) | False Alerts/hr |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **E-GraphSAGE** | 0.972 | 0.992 | **0.982 ± 0.011** | 0.999 | 0.981 | 0.064 | 4.40 |
| **GAT** | 0.996 | 0.946 | **0.970 ± 0.020** | 0.999 | 0.970 | 0.008 | 0.58 |
| **XGBoost (HistGB fallback)** | 0.940 | 0.990 | **0.964 ± 0.012** | 0.987 | 0.964 | 0.137 | 9.46 |
| **Random Forest** | 0.966 | 0.937 | **0.951 ± 0.020** | 0.995 | 0.950 | 0.072 | 4.98 |
| **Graph-Free MLP** | 0.999 | 0.889 | **0.940 ± 0.021** | 0.997 | 0.941 | 0.002 | 0.17 |
| **Proposed GCN** | 0.997 | 0.867 | **0.926 ± 0.036** | 0.998 | 0.927 | 0.007 | 0.50 |

* **Key Diagnostic Findings (Consistent with Manuscript):**
  * **Context vs. Message Passing:** `Proposed GCN` beat `RF` and `HistGB` on PR-AUC in `10/10` seeds (`p = 0.0020`), and under alert-budget calibration reached `F1 = 0.960 ± 0.035` (`0.08` false alerts/hr), **but** at the F1-calibrated cutoff it did not beat the feature-matched `Graph-Free MLP` (`p = 0.375`), `GAT`, or `E-GraphSAGE`—confirming that engineered host context drives much of the gain on compact topologies.
  * **Edge Features Matter Most:** Removing edge features from the head (`- edge features in head`) dropped synthetic single-seed F1 from `0.896` to `0.743` (`PR-AUC: 0.997 -> 0.771`).
  * **Leave-One-Attack-Type-Out (LOAO):** Recall on completely withheld scenarios fell sharply (e.g., `S1_SMB_SingleHop`: `0.167 -> 0.000`; `S4_LowAndSlow`: `0.958 -> 0.292`; `S5_FanOut_Scan`: `0.958 -> 0.500`), underscoring the need for purple-team scenario replay.
  * **Adversarial Robustness:** `port_blend_100` collapsed clean GCN F1 (`0.885 -> 0.032`, retention `ρ = 0.036`); adversarial augmentation recovered `0.971` (`ρ = 0.996`) and raised `combined` evasion F1 from `0.364` to `0.671` (with higher FPR under heavy chaff).
  * **Concept Drift Recovery:** Injecting a benign backup/RDP shift triggered `D1` (`p = 5.88e-245`) and flagged `novelty` via `D2` PSI (`0.410`), dropping F1 from `0.972` to `0.235` (`10.96%` FPR); SOC-verdict replay retraining restored F1 to `0.871` (`0.31%` FPR).
  * **CPU Scalability:** At `|V| = 50,000` hosts and `|E| = 500,000` flows per window, GCN build + inference ran in **`360.5–377.4 ms`** (`β ≈ 0.71–0.76`, `~49.8 MB` traced peak memory), faster than GAT (`442.7–450.0 ms`).

### Visual Summaries

| Model Comparison (UNSW-NB15, 10 Seeds) | Test PR Curves (UNSW-NB15) | CPU Latency & Memory Scaling |
| :---: | :---: | :---: |
| ![Model Comparison](outputs_unsw_subset/model_comparison.png) | ![PR Curve](outputs_unsw_subset/pr_curve.png) | ![Latency Scaling](outputs_synthetic_testbed/latency_scaling.png) |

---

## 🔒 Ethical & Operational Note

This study used a controlled synthetic enterprise testbed and publicly available benchmark datasets (`CSE-CIC-IDS2018` and UQ NetFlow corpora). It involved no human participants and no collection of personal data. In production deployments, NetFlow monitors should be paired with segmentation, least-privilege administration, and endpoint telemetry rather than relied upon in isolation.
