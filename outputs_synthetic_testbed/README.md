# Lateral Movement GCN Advanced Framework — Outputs

## Run Configuration
- **Data source**: `synthetic:synthetic`
- **Rows loaded**: `50000`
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
            Random Forest       10              0.965590           0.936667       0.950599      0.019801           0.994636        0.949828            0.072272                144.829493
XGBoost (HistGB fallback)       10              0.940179           0.990000       0.964071      0.011608           0.986635        0.963808            0.137316                157.271889
             Proposed GCN       10              0.996721           0.866667       0.925662      0.035687           0.998335        0.927318            0.007227                129.898618
           Graph-Free MLP       10              0.998806           0.888889       0.940213      0.021150           0.997446        0.940890            0.002409                132.884793
                      GAT       10              0.995933           0.945556       0.969784      0.020198           0.998649        0.969652            0.008432                141.760369
              E-GraphSAGE       10              0.971639           0.992222       0.981685      0.011266           0.999447        0.981410            0.063840                152.543779
```

## Paired Wilcoxon Tests (Proposed GCN vs. Baselines)
```
                                comparison  n_seeds  delta_f1 f1_wins  f1_p_value  f1_effect_r  delta_pr_auc pr_auc_wins  pr_auc_p_value  pr_auc_effect_r
            Proposed GCN vs. Random Forest       10 -0.024937    2/10    0.105469         -0.6      0.003699       10/10        0.001953              1.0
Proposed GCN vs. XGBoost (HistGB fallback)       10 -0.038409    2/10    0.009766         -0.6      0.011700       10/10        0.001953              1.0
           Proposed GCN vs. Graph-Free MLP       10 -0.014550    4/10    0.375000         -0.2      0.000889        7/10        0.160156              0.4
                      Proposed GCN vs. GAT       10 -0.044121    2/10    0.019531         -0.6     -0.000314        4/10        0.431641             -0.2
              Proposed GCN vs. E-GraphSAGE       10 -0.056023    2/10    0.009766         -0.6     -0.001112        1/10        0.048828             -0.8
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
