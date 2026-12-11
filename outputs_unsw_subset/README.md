# Lateral Movement GCN Advanced Framework — Outputs

## Run Configuration
- **Data source**: `csv:D:\Document\Studies\Project Phase 1\Project\dataset\dataset1\NF-UNSW-NB15-v3.csv`
- **Rows loaded**: `20000`
- **Window / Stride / Buffer**: `Δ=60.0s`, `s=10.0s`, `buffer=60.0s`
- **Model**: `2-layer GCN`, `hidden_dim=32`, `residual_self=True`, `loss=weighted_ce`
- **Seeds evaluated**: `10`

## Usage
```bash
python lateral_movement_gcn_advanced.py --nrows 50000 --n-seeds 10
python lateral_movement_gcn_advanced.py --csv path/to/netflow.csv --nrows 100000
python lateral_movement_gcn_advanced.py --synthetic --n-seeds 10
```

## Multi-Seed Model Comparison (F1-Calibrated)
```
                    model  n_seeds  f1cal_precision_mean  f1cal_recall_mean  f1cal_f1_mean  f1cal_f1_std  f1cal_pr_auc_mean  f1cal_mcc_mean  f1cal_fpr_pct_mean  f1cal_alerts_per_hr_mean
            Random Forest       10              0.970494           0.952865       0.961580      0.004200           0.990673        0.958517            0.237869               1129.481481
XGBoost (HistGB fallback)       10              0.972306           0.949581       0.960790      0.004887           0.990961        0.957704            0.222011               1123.481481
             Proposed GCN       10              0.969415           0.995815       0.982407      0.006894           0.998466        0.981060            0.259013               1181.851852
           Graph-Free MLP       10              0.953274           0.969028       0.960943      0.016877           0.970252        0.957839            0.390633               1169.481481
                      GAT       10              0.928801           0.978880       0.952916      0.032762           0.953050        0.949440            0.629031               1214.222222
              E-GraphSAGE       10              0.975532           0.999871       0.987513      0.006722           0.992758        0.986581            0.207210               1179.259259
```

## Paired Wilcoxon Tests (Proposed GCN vs. Baselines)
```
                                comparison  n_seeds  delta_f1 f1_wins  f1_p_value  f1_effect_r  delta_pr_auc pr_auc_wins  pr_auc_p_value  pr_auc_effect_r
            Proposed GCN vs. Random Forest       10  0.020826   10/10    0.001953          1.0      0.007792       10/10        0.001953              1.0
Proposed GCN vs. XGBoost (HistGB fallback)       10  0.021617   10/10    0.001953          1.0      0.007505       10/10        0.001953              1.0
           Proposed GCN vs. Graph-Free MLP       10  0.021464    9/10    0.003906          0.8      0.028213        9/10        0.013672              0.8
                      Proposed GCN vs. GAT       10  0.029490   10/10    0.001953          1.0      0.045416       10/10        0.001953              1.0
              Proposed GCN vs. E-GraphSAGE       10 -0.005106    2/10    0.105469         -0.6      0.005708        2/10        0.431641             -0.6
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
