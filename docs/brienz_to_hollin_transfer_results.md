# Brienz-to-Hollin Transfer Results

Status date: 2026-07-04

## Purpose

This experiment tests whether external Brienz DAS data improve Hollin Hill
DAS-only representation learning. It is a transfer-learning experiment, not
independent validation of Hollin Hill warning lead time.

## Metadata

The EnviDat metadata confirms:

- title: `Distributed Acoustic Sensing Brienz`
- DOI: `10.16904/envidat.541`
- license: `Creative Commons Zero - No Rights Reserved (CC0 1.0)`
- data collection period: `2023-05-16` to `2023-06-30`
- related paper: `Automatic Monitoring of Rock-Slope Failures Using Distributed
  Acoustic Sensing and Semi-Supervised Learning`, submitted to Geophysical
  Research Letters on 2024-06-07

The metadata states that the Brienz algorithm distinguishes rock-slope failures
from background noise, including road and train traffic, and identifies
precursory failures before and during the 2023-06-15 major collapse. The local
files still do not map C0-C3 to human-readable class names, so the manuscript
keeps C0-C3 as dataset-native classes.

## Data Products

Brienz raw-DAS tensor builder:

- `scripts/make_brienz_raw_tensors.py`
- `data/processed/brienz_envidat/raw_waterfall_tensors_300s.npz`

Transfer experiment:

- `scripts/train_hollin_hill_brienz_transfer.py`
- `scripts/train_hollin_hill_sequence_frozen_encoder_transfer.py`
- `scripts/train_hollin_hill_sequence_brienz_transfer.py`
- `scripts/summarize_sequence_frozen_transfer_seeds.py`
- `scripts/summarize_sequence_brienz_transfer_seeds.py`
- `scripts/prepare_brienz_transfer_warning_predictions.py`
- `reports/metrics/hollin_hill_brienz_transfer_metrics.csv`
- `reports/metrics/hollin_hill_brienz_transfer_summary.json`
- `reports/metrics/hollin_hill_brienz_transfer_warning_comparison.csv`
- `reports/metrics/hollin_hill_brienz_transfer_operating_points.csv`
- `reports/metrics/hollin_hill_brienz_transfer_seed_summary.csv`
- `reports/metrics/hollin_hill_brienz_transfer_seed_deltas.csv`
- `reports/metrics/hollin_hill_brienz_transfer_seed_summary.json`
- `reports/metrics/hollin_hill_sequence_frozen_encoder_transfer_metrics.csv`
- `reports/metrics/hollin_hill_sequence_frozen_encoder_transfer_warning_comparison.csv`
- `reports/metrics/hollin_hill_sequence_frozen_encoder_transfer_operating_points.csv`
- `reports/metrics/hollin_hill_sequence_frozen_encoder_transfer_seed_summary.csv`
- `reports/metrics/hollin_hill_sequence_frozen_encoder_transfer_seed_deltas.csv`
- `reports/metrics/hollin_hill_sequence_frozen_encoder_transfer_seed_summary.json`
- `reports/metrics/hollin_hill_sequence_brienz_transfer_metrics.csv`
- `reports/metrics/hollin_hill_sequence_brienz_transfer_warning_comparison.csv`
- `reports/metrics/hollin_hill_sequence_brienz_transfer_operating_points.csv`
- `reports/metrics/hollin_hill_sequence_brienz_transfer_seed_summary.csv`
- `reports/metrics/hollin_hill_sequence_brienz_transfer_seed_deltas.csv`
- `reports/metrics/hollin_hill_sequence_brienz_transfer_seed_summary.json`
- `reports/figures/hollin_hill_brienz_transfer_summary.png`
- `reports/figures/hollin_hill_brienz_transfer_seed_summary.png`
- `reports/figures/hollin_hill_brienz_transfer_warning_comparison.png`
- `reports/figures/hollin_hill_brienz_transfer_threshold_sensitivity.png`
- `reports/figures/hollin_hill_sequence_frozen_encoder_transfer_summary.png`
- `reports/figures/hollin_hill_sequence_frozen_encoder_transfer_warning_comparison.png`
- `reports/figures/hollin_hill_sequence_frozen_encoder_transfer_seed_summary.png`
- `reports/figures/hollin_hill_sequence_brienz_transfer_summary.png`
- `reports/figures/hollin_hill_sequence_brienz_transfer_warning_comparison.png`
- `reports/figures/hollin_hill_sequence_brienz_transfer_seed_summary.png`

The Brienz tensor dataset contains `1,080` external raw-DAS tensors of shape
`96 x 96`, generated as channel crops from 135 raw HDF5 files. These tensors are
used for self-supervised autoencoder pretraining of the DAS encoder.

## Protocol

Models:

- compact CNN, DAS-only
- residual CNN, DAS-only

Initializations:

- `scratch`: train on Hollin Hill only
- `brienz_autoencoder`: initialize the encoder from Brienz raw-DAS autoencoder
  pretraining, then fine-tune on Hollin Hill

Hollin Hill split:

- train sections: 1-4
- validation section: 5
- test section: 6

Training:

- Brienz pretraining epochs: `8`
- Hollin fine-tuning epochs: `8`
- device: CPU in the current run

## Classification Results

Test split metrics:

| Model | Initialization | Balanced accuracy | F1 | ROC-AUC | Average precision | Brier |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| compact CNN | scratch | `0.630` | `0.412` | `0.757` | `0.609` | `0.156` |
| compact CNN | Brienz autoencoder | `0.611` | `0.393` | `0.746` | `0.556` | `0.156` |
| residual CNN | scratch | `0.489` | `0.255` | `0.633` | `0.308` | `0.364` |
| residual CNN | Brienz autoencoder | `0.690` | `0.537` | `0.820` | `0.664` | `0.135` |

Transfer deltas:

- compact CNN:
  - average precision: `-0.053`
  - balanced accuracy: `-0.019`
  - F1: `-0.019`
- residual CNN:
  - average precision: `+0.356`
  - balanced accuracy: `+0.201`
  - F1: `+0.282`

Three-seed residual CNN replication:

| Initialization | Balanced accuracy | F1 | ROC-AUC | Average precision | Brier |
| --- | ---: | ---: | ---: | ---: | ---: |
| scratch | `0.535 +/- 0.052` | `0.267 +/- 0.096` | `0.649 +/- 0.050` | `0.371 +/- 0.119` | `0.259 +/- 0.091` |
| Brienz autoencoder | `0.684 +/- 0.027` | `0.525 +/- 0.049` | `0.817 +/- 0.058` | `0.662 +/- 0.041` | `0.137 +/- 0.018` |

Three-seed residual CNN transfer gains:

- average precision: `+0.291 +/- 0.086`
- balanced accuracy: `+0.149 +/- 0.046`
- F1: `+0.258 +/- 0.052`
- ROC-AUC: `+0.167 +/- 0.020`
- Brier score: `-0.122 +/- 0.093`

Interpretation:

- Brienz pretraining is not universally helpful.
- It slightly hurts the compact CNN, probably because the compact encoder is too
  constrained for this pretraining objective.
- It strongly improves the residual CNN, suggesting that a larger DAS encoder can
  benefit from external rock-slope waveform structure.

## Warning Replay

Fixed-threshold replay with the same Hollin DL warning logic:

| Model | Initialization | Alerts | Pre-rain false alerts | WATCH lead to head scarp | WARNING lead to rupture | Time under WARNING |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| compact CNN | scratch | `5` | `0` | `0.35 h` | none | `4.33 h` |
| compact CNN | Brienz autoencoder | `12` | `0` | `2.43 h` | `6.35 h` | `4.50 h` |
| residual CNN | scratch | `10` | `0` | `2.51 h` | `9.51 h` | `10.50 h` |
| residual CNN | Brienz autoencoder | `10` | `0` | `4.26 h` | `9.60 h` | `9.42 h` |

Threshold-selected operating points:

| Model | Initialization | WARNING lead to rupture | Time under WARNING | Pre-rain false alerts |
| --- | --- | ---: | ---: | ---: |
| compact CNN | scratch | `7.35 h` | `6.08 h` | `0` |
| compact CNN | Brienz autoencoder | `9.43 h` | `7.42 h` | `0` |
| residual CNN | scratch | `9.51 h` | `9.58 h` | `0` |
| residual CNN | Brienz autoencoder | `11.26 h` | `13.08 h` | `0` |

Interpretation:

- Brienz pretraining makes the residual CNN more discriminative and improves
  fixed-threshold warning behavior.
- Threshold selection shows a longer possible warning lead for the Brienz
  pretrained residual CNN, but with more time under warning.
- This strengthens the manuscript by adding a genuine external-representation
  result, while preserving the limitation that Hollin Hill remains a single-event
  early-warning replay.

## Frozen Temporal Encoder Transfer

The full end-to-end residual temporal CNN-GRU is too slow for the current CPU
workflow, so we added a cleaner frozen-encoder transfer ablation. Each Hollin
Hill DAS window is encoded once by a residual CNN frame encoder, then a GRU with
attention is trained on six-window embedding sequences. This tests whether the
Brienz self-supervised encoder carries useful cross-site DAS structure before
any Hollin fine-tuning of the encoder.

Initializations:

- `random`: random frozen residual encoder
- `brienz_autoencoder`: frozen residual encoder pretrained on Brienz raw DAS
- `hollin_supervised`: frozen residual encoder from a supervised Hollin
  single-window residual CNN, reported as a same-site upper-bound diagnostic

Seed-42 test split metrics:

| Feature set | Initialization | Balanced accuracy | F1 | ROC-AUC | Average precision | Brier |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| DAS sequence | random | `0.612` | `0.426` | `0.747` | `0.619` | `0.189` |
| DAS sequence | Brienz autoencoder | `0.852` | `0.774` | `0.945` | `0.821` | `0.088` |
| DAS sequence | Hollin supervised | `0.460` | `0.181` | `0.650` | `0.374` | `0.351` |
| DAS sequence + rainfall | random | `0.974` | `0.928` | `0.995` | `0.984` | `0.029` |
| DAS sequence + rainfall | Brienz autoencoder | `0.972` | `0.918` | `0.998` | `0.994` | `0.024` |
| DAS sequence + rainfall | Hollin supervised | `0.558` | `0.272` | `0.713` | `0.450` | `0.234` |

Seed-42 warning replay:

| Feature set | Initialization | Alerts | Pre-rain false alerts | WATCH lead to head scarp | WARNING lead to rupture | Time under WARNING |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| DAS sequence | Brienz autoencoder | `14` | `0` | `2.26 h` | `7.76 h` | `15.25 h` |
| DAS sequence | random | `19` | `0` | `2.43 h` | `6.43 h` | `12.83 h` |
| DAS sequence + rainfall | Brienz autoencoder | `16` | `0` | `2.35 h` | `9.35 h` | `19.33 h` |
| DAS sequence + rainfall | random | `15` | `0` | `2.35 h` | `9.35 h` | `18.75 h` |

Threshold-selected operating point for the Brienz frozen DAS-only temporal
encoder:

- WATCH threshold: `0.55`
- WARNING threshold: `0.75`
- rain gate: `1.0 mm / 6h`
- pre-rainfall false alerts: `0`
- WARNING lead to rupture: `9.18 h`
- time under WARNING: `12.17 h`

Three-seed DAS-only frozen temporal replication:

| Initialization | Balanced accuracy | F1 | ROC-AUC | Average precision | Brier |
| --- | ---: | ---: | ---: | ---: | ---: |
| random | `0.679 +/- 0.092` | `0.523 +/- 0.142` | `0.773 +/- 0.049` | `0.680 +/- 0.067` | `0.170 +/- 0.027` |
| Brienz autoencoder | `0.838 +/- 0.015` | `0.760 +/- 0.017` | `0.940 +/- 0.012` | `0.812 +/- 0.024` | `0.092 +/- 0.004` |

Three-seed mean frozen-temporal transfer gains:

- average precision: `+0.132 +/- 0.063`
- balanced accuracy: `+0.159 +/- 0.107`
- F1: `+0.237 +/- 0.158`
- ROC-AUC: `+0.167 +/- 0.041`
- Brier score: `-0.078 +/- 0.029`

Interpretation:

- Brienz frozen residual embeddings improve DAS-only temporal sequence learning
  across all three seeds.
- The gain is smaller than the single-window residual fine-tuning gain, but it is
  more directly tied to temporal warning because the downstream model is a GRU
  over real six-window sequences.
- Rainfall-fused temporal heads are already near ceiling, so the Brienz gain is
  most meaningful for the DAS-only scientific claim.
- This frozen-encoder result supports representation transfer, not operational
  generalization. It is now complemented by a full end-to-end temporal
  fine-tuning experiment below.

## End-To-End Temporal CNN-GRU Transfer

After enabling the local CUDA build of PyTorch on the RTX 3070 Laptop GPU, we
ran the full residual temporal CNN-GRU transfer benchmark. This model fine-tunes
the residual frame encoder, GRU, attention block, and classifier head on Hollin
Hill after initializing the frame encoder from Brienz autoencoder pretraining.

Seed-42 test split metrics:

| Feature set | Initialization | Balanced accuracy | F1 | ROC-AUC | Average precision | Brier |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| DAS sequence | scratch | `0.695` | `0.529` | `0.827` | `0.666` | `0.194` |
| DAS sequence | Brienz autoencoder | `0.541` | `0.269` | `0.580` | `0.274` | `0.269` |
| DAS sequence + rainfall | scratch | `0.612` | `0.424` | `0.741` | `0.546` | `0.276` |
| DAS sequence + rainfall | Brienz autoencoder | `0.725` | `0.607` | `0.915` | `0.779` | `0.128` |

Seed-42 warning replay:

| Feature set | Initialization | Alerts | Pre-rain false alerts | WATCH lead to head scarp | WARNING lead to rupture | Time under WARNING |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| DAS sequence | scratch | `12` | `0` | `2.35 h` | `9.35 h` | `12.08 h` |
| DAS sequence | Brienz autoencoder | `6` | `0` | `1.51 h` | `6.60 h` | `4.33 h` |
| DAS sequence + rainfall | scratch | `11` | `0` | `2.26 h` | `7.76 h` | `9.92 h` |
| DAS sequence + rainfall | Brienz autoencoder | `9` | `0` | `2.35 h` | `9.35 h` | `8.42 h` |

Seed-42 selected operating point for Brienz end-to-end temporal transfer with
rainfall:

- WATCH threshold: `0.35`
- WARNING threshold: `0.85`
- rain gate: `0.5 mm / 6h`
- pre-rainfall false alerts: `0`
- WARNING lead to rupture: `9.35 h`
- time under WARNING: `6.67 h`

Three-seed end-to-end rainfall-fused temporal replication:

| Initialization | Balanced accuracy | F1 | ROC-AUC | Average precision | Brier |
| --- | ---: | ---: | ---: | ---: | ---: |
| scratch | `0.633 +/- 0.036` | `0.440 +/- 0.053` | `0.743 +/- 0.027` | `0.502 +/- 0.040` | `0.242 +/- 0.035` |
| Brienz autoencoder | `0.773 +/- 0.047` | `0.662 +/- 0.097` | `0.923 +/- 0.052` | `0.820 +/- 0.108` | `0.122 +/- 0.046` |

Three-seed mean end-to-end rainfall-fused transfer gains:

- average precision: `+0.317 +/- 0.115`
- balanced accuracy: `+0.140 +/- 0.058`
- F1: `+0.222 +/- 0.139`
- ROC-AUC: `+0.180 +/- 0.026`
- Brier score: `-0.120 +/- 0.037`

Interpretation:

- End-to-end temporal transfer is model-dependent.
- Brienz initialization hurts the seed-42 DAS-only residual CNN-GRU, so we should
  not claim universal temporal transfer.
- Brienz initialization consistently improves the rainfall-fused residual
  temporal CNN-GRU across three seeds.
- This is the strongest current evidence that external rock-slope DAS
  pretraining can improve a full temporal warning model, but the claim remains
  section-held-out and single-event retrospective for Hollin Hill.

## Paper Claim

Appropriate claim:

> External Brienz rock-slope DAS pretraining improved the residual DAS-only
> Hollin Hill encoder across three seeds, increasing mean test average precision
> from 0.371 to 0.662 and mean balanced accuracy from 0.535 to 0.684. In the
> seed-42 warning replay, the Brienz-pretrained residual CNN enabled an 11.26 h
> threshold-selected WARNING lead with zero pre-rainfall false alerts, at the
> cost of 13.08 h under WARNING.

Additional temporal-transfer claim:

> A frozen Brienz self-supervised residual DAS encoder also improved DAS-only
> temporal sequence learning over a random frozen residual encoder across three
> seeds, increasing mean test average precision from 0.680 to 0.812 and mean
> balanced accuracy from 0.679 to 0.838. In the seed-42 warning replay, the
> Brienz frozen temporal model produced 7.76 h fixed-threshold WARNING lead and
> 9.18 h threshold-selected WARNING lead with zero pre-rainfall false alerts.

Additional end-to-end temporal-transfer claim:

> Full end-to-end residual temporal CNN-GRU transfer is model-dependent. In the
> rainfall-fused temporal model, Brienz initialization improved mean test average
> precision across three seeds from 0.502 to 0.820 and mean balanced accuracy
> from 0.633 to 0.773, with zero pre-rainfall false alerts in warning replay. In
> the DAS-only end-to-end seed-42 run, Brienz initialization underperformed
> scratch, so the paper should explicitly report both the positive hybrid result
> and the negative DAS-only end-to-end result.

Claim boundary:

> This is evidence for cross-site DAS representation transfer, not proof of
> operational warning generalization.
