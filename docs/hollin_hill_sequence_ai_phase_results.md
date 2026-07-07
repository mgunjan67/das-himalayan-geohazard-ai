# Hollin Hill Temporal Sequence AI Phase Results

Status date: 2026-07-03

## Scope

This phase uses real Hollin Hill DAS strain-rate tensor windows derived from the
public `srate*.nc` files. Synthetic data is not used.

The goal is to test whether short-term temporal evolution improves landslide
warning replay beyond single-window CNN models.

## What Was Added

- A lightweight sequence dataset that references existing 5-minute DAS tensor
  windows by index.
- A compact CNN frame encoder with GRU attention over six consecutive windows.
- DAS-only and DAS + rainfall sequence variants.
- Frozen residual-frame transfer from Brienz self-supervised DAS pretraining.
- Full end-to-end residual temporal CNN-GRU transfer from Brienz initialization.
- Warning replay and threshold-sensitivity analysis for sequence probabilities.
- Paper-ready tables 12-14.

Key scripts:

- `scripts/make_hollin_hill_sequence_dataset.py`
- `scripts/train_hollin_hill_sequence_model.py`
- `scripts/train_hollin_hill_sequence_frozen_encoder_transfer.py`
- `scripts/train_hollin_hill_sequence_brienz_transfer.py`
- `scripts/summarize_sequence_frozen_transfer_seeds.py`
- `scripts/summarize_sequence_brienz_transfer_seeds.py`
- `scripts/replay_hollin_hill_sequence_warning.py`
- `scripts/analyze_hollin_hill_sequence_thresholds.py`

## Dataset

- Sequences: `5,064`
- Per-section sequences: `844`
- Sequence length: `6` windows
- Time context: `30 min`
- Per-window tensor shape: `96 x 96`
- Split: train sections `1,2,3,4`, validation section `5`, test section `6`
- Positive fraction: `0.238`

## Classification Results

| Feature set | Model | Balanced accuracy | Precision | Recall | F1 | ROC-AUC | Average precision | Brier |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| DAS sequence + rainfall | CNN-GRU + rain | 0.934 | 0.923 | 0.891 | 0.906 | 0.994 | 0.982 | 0.031 |
| DAS sequence only | CNN-GRU | 0.634 | 1.000 | 0.269 | 0.424 | 0.657 | 0.514 | 0.162 |

## Warning Replay

Fixed-threshold replay:

| Feature set | Model | Alerts | Pre-rain false alerts | WATCH lead | WARNING lead | Warning time |
|---|---|---:|---:|---:|---:|---:|
| DAS sequence + rainfall | CNN-GRU + rain | 13 | 0 | 2.35 h | 9.35 h | 15.75 h |
| DAS sequence only | CNN-GRU | 5 | 0 | 1.76 h | NA | 4.50 h |

Threshold-selected operating points:

| Feature set | Model | WATCH | WARNING | Rain gate | Pre-rain false alerts | WARNING lead | Warning time |
|---|---|---:|---:|---:|---:|---:|---:|
| DAS sequence only | CNN-GRU | 0.15 | 0.45 | 0.5 mm / 6h | 0 | 6.01 h | 5.17 h |
| DAS sequence + rainfall | CNN-GRU + rain | 0.15 | 0.55 | 0.0 mm / 6h | 0 | 9.35 h | 15.75 h |

## Interpretation

Temporal sequence modeling is now the strongest advanced-AI classifier in the
current benchmark. The hybrid CNN-GRU + rainfall model improves test-set
classification over the single-window hybrid CNN and preserves zero pre-rainfall
false alerts in warning replay.

The DAS-only sequence model is scientifically important but weaker. Its selected
operating point reaches 6.01 h WARNING lead with only 5.17 h under WARNING, but
its classification recall remains low. This should be presented as promising
strain-rate-only evidence, not as a solved prediction system.

## Frozen Brienz Temporal Transfer

We also added a frozen-encoder temporal transfer ablation. Each Hollin Hill DAS
window is encoded by a residual CNN frame encoder, then a GRU with attention is
trained on six-window embedding sequences. The encoder is frozen, so this tests
representation transfer rather than end-to-end temporal fine-tuning.

Seed-42 DAS-only test metrics:

| Initialization | Balanced accuracy | Precision | Recall | F1 | ROC-AUC | Average precision | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|
| random frozen residual | 0.612 | 0.339 | 0.572 | 0.426 | 0.747 | 0.619 | 0.189 |
| Brienz frozen residual | 0.852 | 0.772 | 0.776 | 0.774 | 0.945 | 0.821 | 0.088 |

Seed-42 warning replay for the Brienz frozen DAS-only temporal model:

- alerts: `14`
- pre-rainfall false alerts: `0`
- WATCH lead to head-scarp onset: `2.26 h`
- WARNING lead to rupture triggering: `7.76 h`
- time under WARNING: `15.25 h`

Threshold-selected Brienz frozen DAS-only temporal operating point:

- WATCH threshold: `0.55`
- WARNING threshold: `0.75`
- rain gate: `1.0 mm / 6h`
- pre-rainfall false alerts: `0`
- WARNING lead: `9.18 h`
- time under WARNING: `12.17 h`

Three-seed DAS-only frozen transfer summary:

| Initialization | Balanced accuracy | F1 | ROC-AUC | Average precision | Brier |
|---|---:|---:|---:|---:|---:|
| random frozen residual | 0.679 +/- 0.092 | 0.523 +/- 0.142 | 0.773 +/- 0.049 | 0.680 +/- 0.067 | 0.170 +/- 0.027 |
| Brienz frozen residual | 0.838 +/- 0.015 | 0.760 +/- 0.017 | 0.940 +/- 0.012 | 0.812 +/- 0.024 | 0.092 +/- 0.004 |

Mean transfer gain across seeds:

- average precision: `+0.132 +/- 0.063`
- balanced accuracy: `+0.159 +/- 0.107`
- F1: `+0.237 +/- 0.158`
- ROC-AUC: `+0.167 +/- 0.041`
- Brier score: `-0.078 +/- 0.029`

Interpretation: Brienz self-supervised residual embeddings improve DAS-only
temporal sequence learning in all three seeds. This is now the strongest
external-representation evidence for the temporal part of the paper. It remains
a frozen-encoder ablation, not full end-to-end Brienz-to-Hollin temporal
fine-tuning.

## End-To-End Brienz Temporal Transfer

With CUDA enabled, the full residual temporal CNN-GRU was fine-tuned end to end
from Brienz autoencoder initialization and compared with scratch.

Seed-42 test metrics:

| Feature set | Initialization | Balanced accuracy | F1 | ROC-AUC | Average precision | Brier |
|---|---|---:|---:|---:|---:|---:|
| DAS sequence only | scratch | 0.695 | 0.529 | 0.827 | 0.666 | 0.194 |
| DAS sequence only | Brienz | 0.541 | 0.269 | 0.580 | 0.274 | 0.269 |
| DAS sequence + rainfall | scratch | 0.612 | 0.424 | 0.741 | 0.546 | 0.276 |
| DAS sequence + rainfall | Brienz | 0.725 | 0.607 | 0.915 | 0.779 | 0.128 |

Seed-42 warning replay:

| Feature set | Initialization | Alerts | Pre-rain false alerts | WARNING lead | Warning time |
|---|---|---:|---:|---:|---:|
| DAS sequence only | scratch | 12 | 0 | 9.35 h | 12.08 h |
| DAS sequence only | Brienz | 6 | 0 | 6.60 h | 4.33 h |
| DAS sequence + rainfall | scratch | 11 | 0 | 7.76 h | 9.92 h |
| DAS sequence + rainfall | Brienz | 9 | 0 | 9.35 h | 8.42 h |

Three-seed rainfall-fused transfer:

| Initialization | Balanced accuracy | F1 | ROC-AUC | Average precision | Brier |
|---|---:|---:|---:|---:|---:|
| scratch | 0.633 +/- 0.036 | 0.440 +/- 0.053 | 0.743 +/- 0.027 | 0.502 +/- 0.040 | 0.242 +/- 0.035 |
| Brienz | 0.773 +/- 0.047 | 0.662 +/- 0.097 | 0.923 +/- 0.052 | 0.820 +/- 0.108 | 0.122 +/- 0.046 |

Mean three-seed gains:

- average precision: `+0.317 +/- 0.115`
- balanced accuracy: `+0.140 +/- 0.058`
- F1: `+0.222 +/- 0.139`
- ROC-AUC: `+0.180 +/- 0.026`
- Brier score: `-0.120 +/- 0.037`

Interpretation: end-to-end transfer is positive for the rainfall-fused residual
temporal CNN-GRU, but negative for the seed-42 DAS-only end-to-end model. The
claim must stay model-specific.

## Manuscript Use

Use these artifacts:

- `reports/tables/table_12_sequence_classification_metrics.csv`
- `reports/tables/table_13_sequence_warning_replay.csv`
- `reports/tables/table_14_sequence_operating_points.csv`
- `reports/figures/hollin_hill_sequence_training_curves.png`
- `reports/figures/hollin_hill_sequence_warning_comparison.png`
- `reports/figures/hollin_hill_sequence_threshold_sensitivity.png`
- `reports/figures/hollin_hill_sequence_frozen_encoder_transfer_summary.png`
- `reports/figures/hollin_hill_sequence_frozen_encoder_transfer_seed_summary.png`
- `reports/figures/hollin_hill_sequence_brienz_transfer_summary.png`
- `reports/figures/hollin_hill_sequence_brienz_transfer_seed_summary.png`

Claim carefully:

> Temporal real-DAS sequence learning improves retrospective Hollin Hill
> landslide warning simulation, especially when fused with rainfall context.
> DAS-only sequence learning provides weaker but useful evidence that evolving
> strain-rate structure contains warning-relevant information.

Do not claim operational readiness or event-independent generalization from this
single-event benchmark.
