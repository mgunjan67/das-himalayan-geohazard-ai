# Hollin Hill Advanced AI Phase Results

Status date: 2026-07-03

## Scope

This phase uses real Hollin Hill DAS strain-rate tensors only. Synthetic data is
not used for these ML/DL results.

The first manuscript remains landslide-focused only.

## What Was Added

- Real-DAS residual CNN and hybrid residual CNN model variants.
- DL threshold-sensitivity grid.
- DL operating-point selection.
- Occlusion explainability for:
  - hybrid CNN + rainfall
  - DAS-only residual CNN
- Temporal CNN-GRU sequence models over consecutive real-DAS tensor windows.
- Frozen Brienz-to-Hollin residual encoder transfer for temporal sequence GRU.
- Full end-to-end Brienz-to-Hollin residual temporal CNN-GRU transfer on CUDA.
- Temporal warning replay and threshold-sensitivity grid.
- Calibrated ensembles across ML, CNN, and temporal sequence predictions.
- Publication summary figures and first manuscript draft.

Key scripts:

- `scripts/train_hollin_hill_dl.py`
- `scripts/replay_hollin_hill_dl_warning.py`
- `scripts/analyze_hollin_hill_dl_thresholds.py`
- `scripts/explain_hollin_hill_dl_occlusion.py`
- `scripts/make_hollin_hill_sequence_dataset.py`
- `scripts/train_hollin_hill_sequence_model.py`
- `scripts/train_hollin_hill_sequence_frozen_encoder_transfer.py`
- `scripts/train_hollin_hill_sequence_brienz_transfer.py`
- `scripts/summarize_sequence_frozen_transfer_seeds.py`
- `scripts/summarize_sequence_brienz_transfer_seeds.py`
- `scripts/replay_hollin_hill_sequence_warning.py`
- `scripts/analyze_hollin_hill_sequence_thresholds.py`
- `scripts/build_hollin_hill_ensemble.py`
- `scripts/make_hollin_hill_publication_figures.py`

## Classification Results

| Feature set | Model | Balanced accuracy | F1 | ROC-AUC | Average precision | Brier |
|---|---|---:|---:|---:|---:|---:|
| DAS tensor + rainfall | Hybrid CNN + rain | 0.911 | 0.877 | 0.987 | 0.952 | 0.041 |
| DAS tensor + rainfall | Hybrid residual CNN + rain | 0.788 | 0.702 | 0.929 | 0.838 | 0.097 |
| DAS tensor only | Compact CNN | 0.630 | 0.412 | 0.757 | 0.609 | 0.156 |
| DAS tensor only | Residual CNN | 0.489 | 0.255 | 0.633 | 0.308 | 0.364 |

The compact hybrid CNN remains the strongest classifier. The residual CNN did not
improve aggregate classification, which is important negative evidence.

## Warning Replay

Fixed-threshold replay:

| Feature set | Model | Pre-rain false alerts | WARNING lead to rupture | Time under WARNING |
|---|---|---:|---:|---:|
| DAS tensor only | Residual CNN | 0 | 9.51 h | 10.50 h |
| DAS tensor + rainfall | Hybrid CNN + rain | 0 | 9.35 h | 16.17 h |
| DAS tensor + rainfall | Hybrid residual CNN + rain | 0 | 6.10 h | 11.92 h |
| DAS tensor only | Compact CNN | 0 | NA | 4.33 h |

Threshold-selected operating points:

| Feature set | Model | WATCH | WARNING | Rain gate | Pre-rain false alerts | WARNING lead | Warning time |
|---|---|---:|---:|---:|---:|---:|---:|
| DAS tensor only | Compact CNN | 0.25 | 0.35 | 0.5 mm / 6h | 0 | 7.35 h | 6.08 h |
| DAS tensor only | Residual CNN | 0.45 | 0.55 | 1.0 mm / 6h | 0 | 9.51 h | 9.58 h |
| DAS tensor + rainfall | Hybrid CNN + rain | 0.15 | 0.75 | 0.0 mm / 6h | 0 | 9.35 h | 13.17 h |
| DAS tensor + rainfall | Hybrid residual CNN + rain | 0.35 | 0.45 | 0.5 mm / 6h | 0 | 9.26 h | 12.67 h |

## Interpretability

For the selected early-warning hybrid CNN + rainfall sample:

- baseline probability: `0.842`
- occluding 30-minute rainfall drops probability by `0.342`
- occluding 1-hour rainfall drops probability by `0.320`
- occluding 24-hour rainfall drops probability by `0.030`
- occluding 6-hour rainfall slightly increases probability by `0.014`

Interpretation: the hybrid model is using recent rainfall context strongly. This
is operationally sensible for a rainfall-triggered landslide, but it means the
paper must separate hybrid warning performance from a pure DAS-only prediction
claim.

DAS-only residual CNN occlusion has no rainfall pathway, so its time-channel
occlusion figure is the key artifact for domain review:

- `reports/figures/hollin_hill_dl_explainability/das_tensor_residual_cnn_occlusion.png`

## Temporal Sequence AI

The sequence phase builds `5,064` real-DAS temporal samples. Each sample contains
six consecutive 5-minute DAS waterfall tensors, giving the model 30 minutes of
slope evolution before the target timestamp.

Classification:

| Feature set | Model | Balanced accuracy | F1 | ROC-AUC | Average precision | Brier |
|---|---|---:|---:|---:|---:|---:|
| DAS sequence + rainfall | CNN-GRU + rain | 0.934 | 0.906 | 0.994 | 0.982 | 0.031 |
| DAS sequence only | CNN-GRU | 0.634 | 0.424 | 0.657 | 0.514 | 0.162 |

Fixed-threshold warning replay:

| Feature set | Model | Pre-rain false alerts | WARNING lead to rupture | Time under WARNING |
|---|---|---:|---:|---:|
| DAS sequence + rainfall | CNN-GRU + rain | 0 | 9.35 h | 15.75 h |
| DAS sequence only | CNN-GRU | 0 | NA | 4.50 h |

Threshold-selected operating points:

| Feature set | Model | WATCH | WARNING | Rain gate | Pre-rain false alerts | WARNING lead | Warning time |
|---|---|---:|---:|---:|---:|---:|---:|
| DAS sequence only | CNN-GRU | 0.15 | 0.45 | 0.5 mm / 6h | 0 | 6.01 h | 5.17 h |
| DAS sequence + rainfall | CNN-GRU + rain | 0.15 | 0.55 | 0.0 mm / 6h | 0 | 9.35 h | 15.75 h |

Interpretation: temporal sequence modeling is now the strongest advanced-AI
classifier in the benchmark. It also shows the same scientific split as the CNN
phase: rainfall-fused models are strongest for retrospective warning performance,
while DAS-only models are more conservative evidence for strain-rate-only
prediction.

## Calibrated Ensembles

Ensembles combine selected ML, CNN, and temporal CNN-GRU probabilities. Stacked
logistic ensembles are fit on validation section 5 and evaluated on held-out test
section 6.

Classification:

| Feature set | Model | Balanced accuracy | F1 | ROC-AUC | Average precision | Brier |
|---|---|---:|---:|---:|---:|---:|
| Ensemble | Rain stacked logistic | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| Ensemble | All stacked logistic | 1.000 | 1.000 | 1.000 | 1.000 | 0.002 |
| Ensemble | Rain equal average | 0.986 | 0.971 | 0.998 | 0.994 | 0.016 |
| Ensemble | DAS-only equal average | 0.625 | 0.402 | 0.683 | 0.521 | 0.161 |

Warning replay:

| Feature set | Model | Pre-rain false alerts | WARNING lead to rupture | Time under WARNING |
|---|---|---:|---:|---:|
| Ensemble | Rain equal average | 0 | 9.35 h | 16.83 h |
| Ensemble | All stacked logistic | 0 | 6.85 h | 16.75 h |
| Ensemble | Rain stacked logistic | 0 | 6.85 h | 16.75 h |
| Ensemble | DAS-only equal average | 0 | NA | 3.92 h |

Interpretation: ensembles improve classification, but the best classifier is not
automatically the best warning replay. The rain equal-average ensemble preserves
the strongest warning lead. The perfect stacked results should be presented as
retrospective single-event evidence only.

## External Brienz Temporal Transfer

The Brienz self-supervised residual encoder was also tested as a frozen frame
encoder for Hollin Hill temporal GRU models. This gives a fast transfer ablation
that avoids end-to-end residual temporal CNN training on CPU.

DAS-only seed-42 classification:

| Initialization | Balanced accuracy | F1 | ROC-AUC | Average precision | Brier |
|---|---:|---:|---:|---:|---:|
| Random frozen residual | 0.612 | 0.426 | 0.747 | 0.619 | 0.189 |
| Brienz frozen residual | 0.852 | 0.774 | 0.945 | 0.821 | 0.088 |

DAS-only seed-42 warning replay:

| Initialization | Pre-rain false alerts | WARNING lead to rupture | Time under WARNING |
|---|---:|---:|---:|
| Random frozen residual | 0 | 6.43 h | 12.83 h |
| Brienz frozen residual | 0 | 7.76 h | 15.25 h |

Three-seed DAS-only frozen transfer:

- random frozen residual AP: `0.680 +/- 0.067`
- Brienz frozen residual AP: `0.812 +/- 0.024`
- mean AP gain: `+0.132 +/- 0.063`
- random frozen residual balanced accuracy: `0.679 +/- 0.092`
- Brienz frozen residual balanced accuracy: `0.838 +/- 0.015`
- mean balanced-accuracy gain: `+0.159 +/- 0.107`

Interpretation: this supports an external DAS representation-learning claim for
temporal sequence warning models. It should be described as frozen-encoder
transfer, not full end-to-end temporal CNN-GRU transfer.

## End-To-End Brienz Temporal Transfer

After installing the CUDA-enabled PyTorch wheel, the full residual temporal
CNN-GRU transfer benchmark was run on the RTX 3070 Laptop GPU.

Seed-42 end-to-end classification:

| Feature set | Initialization | Balanced accuracy | F1 | ROC-AUC | Average precision | Brier |
|---|---:|---:|---:|---:|---:|---:|
| DAS sequence only | Scratch | 0.695 | 0.529 | 0.827 | 0.666 | 0.194 |
| DAS sequence only | Brienz | 0.541 | 0.269 | 0.580 | 0.274 | 0.269 |
| DAS sequence + rainfall | Scratch | 0.612 | 0.424 | 0.741 | 0.546 | 0.276 |
| DAS sequence + rainfall | Brienz | 0.725 | 0.607 | 0.915 | 0.779 | 0.128 |

Seed-42 warning replay:

| Feature set | Initialization | Pre-rain false alerts | WARNING lead to rupture | Time under WARNING |
|---|---:|---:|---:|---:|
| DAS sequence only | Scratch | 0 | 9.35 h | 12.08 h |
| DAS sequence only | Brienz | 0 | 6.60 h | 4.33 h |
| DAS sequence + rainfall | Scratch | 0 | 7.76 h | 9.92 h |
| DAS sequence + rainfall | Brienz | 0 | 9.35 h | 8.42 h |

Three-seed rainfall-fused end-to-end transfer:

- scratch AP: `0.502 +/- 0.040`
- Brienz AP: `0.820 +/- 0.108`
- mean AP gain: `+0.317 +/- 0.115`
- scratch balanced accuracy: `0.633 +/- 0.036`
- Brienz balanced accuracy: `0.773 +/- 0.047`
- mean balanced-accuracy gain: `+0.140 +/- 0.058`

Interpretation: full end-to-end transfer is useful for the rainfall-fused
residual temporal CNN-GRU and consistently improves AP across three seeds. It is
not universally positive, because the seed-42 DAS-only end-to-end transfer is
worse than scratch. This is a strong but carefully bounded result.

Publication outputs:

- `reports/figures/publication/figure_1_model_classification_summary.png`
- `reports/figures/publication/figure_2_warning_tradeoff_summary.png`
- `reports/figures/publication/figure_3_reproducible_workflow.png`
- `docs/manuscript_draft_hollin_hill_landslide_das.md`

## Current Claim

The strongest defensible claim is:

> Real-DAS deep and temporal sequence models can improve retrospective Hollin Hill
> landslide warning replay compared with the transparent baseline, especially
> when rainfall context is fused with DAS waterfall tensors. Ensembles further
> improve held-out-section classification, but warning replay still favors simple,
> interpretable probability averaging in this single-event benchmark. DAS-only
> residual and sequence models produce promising zero-pre-rainfall warning
> operating points, but aggregate DAS-only classification remains weak and needs
> additional validation before strong generalization claims.

## Next AI Step

The next real novelty target is not another ordinary classifier. It should be one
of:

- confirmation of Brienz C0-C3 class semantics and source-paper citation details
- external validation or transfer testing with another public landslide DAS dataset
- saliency-guided review with a landslide/DAS domain expert
- manuscript hardening around the model-dependent transfer result
