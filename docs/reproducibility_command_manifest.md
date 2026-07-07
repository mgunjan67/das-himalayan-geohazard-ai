# Reproducibility Command Manifest

Status date: 2026-07-04

## Environment

Current verified Python environment:

- Python executable: `.venv\Scripts\python.exe`
- PyTorch: `2.11.0+cu128`
- CUDA available to PyTorch: yes
- GPU verified: `NVIDIA GeForce RTX 3070 Laptop GPU`
- Test suite: `6 passed`

Verification commands:

```powershell
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"
.\.venv\Scripts\python.exe -m pytest -q
```

## Synthetic Smoke Test

Synthetic data is only for software testing, not paper evidence.

```powershell
python scripts/create_synthetic_dataset.py
python scripts/inspect_hdf5.py --path data/raw/synthetic/synthetic_das.h5
python scripts/make_windows.py --input data/raw/synthetic/synthetic_das.h5
python scripts/extract_features.py
python scripts/train_ml.py
python scripts/run_early_warning_demo.py
```

## Hollin Hill Full Benchmark

One-command benchmark:

```powershell
python scripts/run_hollin_hill_full_benchmark.py
```

Faster rerun after data/features exist:

```powershell
python scripts/run_hollin_hill_full_benchmark.py --skip-overview-plots
```

## Core Hollin Hill Components

Transparent, ML, DL, sequence, ensemble, and paper artifacts:

```powershell
python scripts/prepare_hollin_hill.py
python scripts/generate_hollin_hill_phase_evidence.py
python scripts/run_hollin_hill_baseline_warning.py
python scripts/train_hollin_hill_ml.py
python scripts/replay_hollin_hill_ml_warning.py
python scripts/analyze_hollin_hill_thresholds.py
python scripts/make_hollin_hill_dl_windows.py
python scripts/train_hollin_hill_dl.py
python scripts/replay_hollin_hill_dl_warning.py
python scripts/analyze_hollin_hill_dl_thresholds.py
python scripts/explain_hollin_hill_dl_occlusion.py
python scripts/make_hollin_hill_sequence_dataset.py
python scripts/train_hollin_hill_sequence_model.py --epochs 6 --batch-size 32
python scripts/replay_hollin_hill_sequence_warning.py
python scripts/analyze_hollin_hill_sequence_thresholds.py
python scripts/build_hollin_hill_ensemble.py
python scripts/train_hollin_hill_leakage_controls.py
python scripts/make_hollin_hill_paper_tables.py
python scripts/make_hollin_hill_publication_figures.py
```

## Brienz Data Audit

```powershell
python scripts/catalog_brienz_envidat.py
python scripts/catalog_brienz_outputs.py
python scripts/train_brienz_feature_baseline.py
python scripts/audit_brienz_published_outputs.py
```

## Brienz-to-Hollin Single-Window Transfer

```powershell
python scripts/make_brienz_raw_tensors.py
python scripts/train_hollin_hill_brienz_transfer.py
python scripts/prepare_brienz_transfer_warning_predictions.py
python scripts/replay_hollin_hill_dl_warning.py --predictions reports/metrics/hollin_hill_brienz_transfer_warning_predictions.csv --output reports/metrics/hollin_hill_brienz_transfer_warning_comparison.csv --figure-output reports/figures/hollin_hill_brienz_transfer_warning_comparison.png
python scripts/analyze_hollin_hill_dl_thresholds.py --predictions reports/metrics/hollin_hill_brienz_transfer_warning_predictions.csv --sensitivity-output reports/metrics/hollin_hill_brienz_transfer_threshold_sensitivity.csv --operating-points-output reports/metrics/hollin_hill_brienz_transfer_operating_points.csv --figure-output reports/figures/hollin_hill_brienz_transfer_threshold_sensitivity.png
python scripts/summarize_brienz_transfer_seeds.py
```

## Brienz Frozen Temporal Transfer

```powershell
python scripts/train_hollin_hill_sequence_frozen_encoder_transfer.py
python scripts/replay_hollin_hill_sequence_warning.py --predictions reports/metrics/hollin_hill_sequence_frozen_encoder_transfer_predictions.csv --output reports/metrics/hollin_hill_sequence_frozen_encoder_transfer_warning_comparison.csv --figure-output reports/figures/hollin_hill_sequence_frozen_encoder_transfer_warning_comparison.png
python scripts/analyze_hollin_hill_sequence_thresholds.py --predictions reports/metrics/hollin_hill_sequence_frozen_encoder_transfer_predictions.csv --sensitivity-output reports/metrics/hollin_hill_sequence_frozen_encoder_transfer_threshold_sensitivity.csv --operating-points-output reports/metrics/hollin_hill_sequence_frozen_encoder_transfer_operating_points.csv --figure-output reports/figures/hollin_hill_sequence_frozen_encoder_transfer_threshold_sensitivity.png
python scripts/summarize_sequence_frozen_transfer_seeds.py
```

## Brienz End-To-End Temporal Transfer

Requires CUDA for practical runtime.

```powershell
python scripts/train_hollin_hill_sequence_brienz_transfer.py --batch-size 48 --fine-tune-epochs 8
python scripts/replay_hollin_hill_sequence_warning.py --predictions reports/metrics/hollin_hill_sequence_brienz_transfer_predictions.csv --output reports/metrics/hollin_hill_sequence_brienz_transfer_warning_comparison.csv --figure-output reports/figures/hollin_hill_sequence_brienz_transfer_warning_comparison.png
python scripts/analyze_hollin_hill_sequence_thresholds.py --predictions reports/metrics/hollin_hill_sequence_brienz_transfer_predictions.csv --sensitivity-output reports/metrics/hollin_hill_sequence_brienz_transfer_threshold_sensitivity.csv --operating-points-output reports/metrics/hollin_hill_sequence_brienz_transfer_operating_points.csv --figure-output reports/figures/hollin_hill_sequence_brienz_transfer_threshold_sensitivity.png
python scripts/summarize_sequence_brienz_transfer_seeds.py
```

Seed replication commands used for the end-to-end rainfall-fused temporal
transfer:

```powershell
python scripts/train_hollin_hill_sequence_brienz_transfer.py --models residual_sequence_cnn_gru_rain --batch-size 48 --fine-tune-epochs 8 --random-seed 7 --output-dir models/checkpoints/hollin_hill_sequence_brienz_transfer_seed7 --metrics-output reports/metrics/hollin_hill_sequence_brienz_transfer_metrics_seed7.csv --predictions-output reports/metrics/hollin_hill_sequence_brienz_transfer_predictions_seed7.csv --history-output reports/metrics/hollin_hill_sequence_brienz_transfer_history_seed7.csv --summary-output reports/metrics/hollin_hill_sequence_brienz_transfer_summary_seed7.json --figure-output reports/figures/hollin_hill_sequence_brienz_transfer_summary_seed7.png
python scripts/train_hollin_hill_sequence_brienz_transfer.py --models residual_sequence_cnn_gru_rain --batch-size 48 --fine-tune-epochs 8 --random-seed 123 --output-dir models/checkpoints/hollin_hill_sequence_brienz_transfer_seed123 --metrics-output reports/metrics/hollin_hill_sequence_brienz_transfer_metrics_seed123.csv --predictions-output reports/metrics/hollin_hill_sequence_brienz_transfer_predictions_seed123.csv --history-output reports/metrics/hollin_hill_sequence_brienz_transfer_history_seed123.csv --summary-output reports/metrics/hollin_hill_sequence_brienz_transfer_summary_seed123.json --figure-output reports/figures/hollin_hill_sequence_brienz_transfer_summary_seed123.png
```

## Manuscript Artifacts

```powershell
python scripts/make_hollin_hill_paper_tables.py
python scripts/make_hollin_hill_publication_figures.py
python scripts/build_final_journal_docx.py
python scripts/build_overleaf_package.py
```

Key outputs:

- `docs/manuscript_final_hollin_hill_landslide_das.md`
- `docs/manuscript_final_hollin_hill_landslide_das.docx`
- `docs/manuscript_journal_draft_hollin_hill_landslide_das.md`
- `docs/manuscript_draft_hollin_hill_landslide_das.md`
- `reports/tables/table_1_dataset_summary.csv` through
  `reports/tables/table_29_leakage_control_warning_replay.csv`
- `reports/tables/table_28_leakage_control_classification_metrics.csv`
- `reports/tables/table_29_leakage_control_warning_replay.csv`
- `reports/figures/publication/figure_1_hollin_phase_evidence.png`
- `reports/figures/publication/figure_2_reproducible_workflow.png`
- `reports/figures/publication/figure_3_model_classification_summary.png`
- `reports/figures/publication/figure_4_warning_tradeoff_summary.png`
- `reports/figures/publication/figure_5_brienz_transfer_summary.png`

## Validation

Final validation:

```powershell
python -m py_compile scripts/*.py
.\.venv\Scripts\python.exe -m pytest -q
```

Note: PowerShell wildcard compilation may need to be run file-by-file if shell
expansion differs. The current new scripts were compiled individually during the
2026-07-04 hardening pass.
