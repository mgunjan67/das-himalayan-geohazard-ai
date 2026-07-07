# Hollin Hill DAS Warning Benchmark Status

This note records the current real-data benchmark state for the Hollin Hill
landslide DAS workstream. Synthetic data remains useful only for software tests;
the research benchmark now uses the public Hollin Hill Zenodo data.

Current manuscript scope decision: the first paper is Hollin Hill landslide-focused
only. Earthquake, flood, glacier, and multi-hazard DAS warning claims are future
workstreams.

## Data Integrated

- Source paper: https://www.nature.com/articles/s41467-024-50604-6
- Dataset: https://zenodo.org/records/8356348
- Reference code: https://github.com/smouellet/hhdas

Local inputs:

- `data/raw/hollin_hill/srate1.nc` through `srate6.nc`
- `data/raw/hollin_hill/s1.nc` through `s6.nc`
- `data/raw/hollin_hill/HOLLN-2021-01.csv`
- `data/raw/hollin_hill/SAA_eastern_lobe_new_2022_all.csv`
- `data/raw/hollin_hill/SAA_western_lobe_new_2022_all.csv`
- `data/raw/hollin_hill/SAA_coords.csv`

Processed outputs:

- `data/processed/hollin_hill/section_summary.csv`
- `data/processed/hollin_hill/rainfall_timeseries.csv`
- `data/processed/hollin_hill/saa_movement_timeseries.csv`
- `data/processed/hollin_hill/window_features_60s.csv`
- `reports/figures/hollin_hill_overview_s1.png` through `hollin_hill_overview_s6.png`

## Event Phase Labels

First-pass phase labels are stored in:

- `configs/hollin_hill_event_phases.yaml`

These are approximate literature-derived intervals, not dense expert labels.
They are anchored to reported timings in Ouellet et al. (2024):

- rainfall starts around `2021-01-13 12:00`
- head-scarp strain onset occurs after about 8 hours of rainfall
- rupture-zone triggering occurs around `2021-01-14 03:00`
- peak/minimum rupture-zone strain-rate occurs around `2021-01-14 12:00`
- retrogression and stabilization continue after the rupture-zone trigger

This is sufficient for first-pass retrospective warning metrics. Before final
publication, these labels should be refined by reproducing the original sequence
figures from the `hhdas` notebooks.

Phase evidence artifacts:

- `scripts/generate_hollin_hill_phase_evidence.py`
- `reports/metrics/hollin_hill_phase_evidence_summary.csv`
- `reports/figures/hollin_hill_phase_evidence/background.png`
- `reports/figures/hollin_hill_phase_evidence/rainfall_loading.png`
- `reports/figures/hollin_hill_phase_evidence/head_scarp_initiation.png`
- `reports/figures/hollin_hill_phase_evidence/rupture_triggering.png`
- `reports/figures/hollin_hill_phase_evidence/retrogression_and_peak_deformation.png`
- `reports/figures/hollin_hill_phase_evidence/post_peak_stabilization.png`
- `docs/hollin_hill_phase_label_review.md`

The phase evidence figures plot selected DAS sections, the current baseline risk
score, 6-hour rainfall accumulation, and interval-relative SAA displacement
around each label interval. They are intended for label review, not as final
publication figures.

Label-refinement audit artifacts:

- `scripts/refine_hollin_hill_phase_labels.py`
- `reports/metrics/hollin_hill_phase_label_refinement_candidates.csv`
- `reports/metrics/hollin_hill_phase_label_refinement_timeline.csv`
- `reports/tables/table_8_label_refinement_candidates.csv`
- `reports/figures/hollin_hill_phase_label_refinement_audit.png`
- `docs/hollin_hill_phase_label_refinement_audit.md`

Current label-refinement interpretation:

- observed rainfall onset is essentially aligned with the accepted noon rainfall
  anchor
- the peak baseline DAS-risk candidate is within minutes of the accepted
  `2021-01-14 12:00` peak/minimum rupture-zone strain-rate time
- persistent warning-state evidence appears before the accepted rupture trigger,
  supporting early-warning replay but not automatically redefining the physical
  rupture timing

The accepted phase labels remain unchanged until the original `hhdas` notebook
sequence figures are reproduced and reviewed alongside the audit.

## Current Baseline

The current primary baseline is:

```text
DAS strain-rate anomaly score + 6-hour rainfall gate + persistence rule
```

Commands:

```powershell
python scripts/make_hollin_hill_features.py --window-seconds 60 --overlap 0.5
python scripts/run_hollin_hill_baseline_warning.py
python scripts/evaluate_hollin_hill_warning.py
python scripts/compare_hollin_hill_baselines.py
```

Generated evaluation outputs:

- `reports/metrics/hollin_hill_warning_evaluation.json`
- `reports/metrics/hollin_hill_phase_timeline.csv`
- `reports/metrics/hollin_hill_baseline_comparison.csv`
- `reports/figures/hollin_hill_warning_evaluation.png`
- `reports/figures/hollin_hill_baseline_comparison.png`

## First-Pass Results

Using 60-second windows with 50% overlap:

- total real DAS windows: `54,012`
- valid replay timestamps after section aggregation: `8,718`
- excluded low-validity windows: `1,704`
- rainfall-gated DAS baseline alerts: `16`
- pre-rainfall false alerts: `0`
- first WATCH: `2021-01-13 16:01:09`
- first WARNING: `2021-01-13 23:25:09`
- WATCH lead time to approximate head-scarp onset: `3.98 h`
- WARNING lead time to approximate rupture-zone trigger: `3.58 h`

Baseline comparison:

| Baseline | Alerts | Pre-rain false alerts | WATCH lead to head scarp | WARNING lead to rupture |
|---|---:|---:|---:|---:|
| Rainfall only | 18 | 0 | 1.96 h | 0.76 h |
| DAS only | 28 | 6 | 32.02 h | 14.61 h |
| DAS + rainfall gate | 16 | 0 | 3.98 h | 3.58 h |
| DAS + stricter rainfall gate | 12 | 0 | not achieved before target | not achieved before target |

Interpretation: DAS-only warning is sensitive but overfires before rainfall.
Rainfall-only warning is clean but later. The combined DAS + rainfall gate is
the strongest first-pass baseline because it preserves useful lead time while
removing pre-rainfall false alerts.

## Classical ML Benchmark

Classical ML scripts:

- `scripts/train_hollin_hill_ml.py`
- `scripts/replay_hollin_hill_ml_warning.py`

Generated outputs:

- `models/checkpoints/hollin_hill_ml/*.joblib`
- `reports/metrics/hollin_hill_ml_metrics.csv`
- `reports/metrics/hollin_hill_ml_predictions.csv`
- `reports/metrics/hollin_hill_ml_warning_comparison.csv`
- `reports/figures/hollin_hill_ml_warning_comparison.png`

Current split:

- train sections: `1,2,3,4`
- validation section: `5`
- test section: `6`

Target label:

- positive: `head_scarp_initiation`, `rupture_triggering`,
  `retrogression_and_peak_deformation`
- negative: other approximate phases

Feature sets:

- `das_only`: strain-rate window statistics only
- `das_rain`: DAS window statistics plus rainfall history

Test-set classification summary:

| Feature set | Model | Balanced accuracy | F1 | ROC-AUC | Average precision |
|---|---|---:|---:|---:|---:|
| DAS + rainfall | Random Forest | 1.000 | 1.000 | 1.000 | 1.000 |
| DAS + rainfall | HistGradientBoosting | 1.000 | 1.000 | 1.000 | 1.000 |
| DAS + rainfall | Logistic Regression | 0.995 | 0.986 | 1.000 | 1.000 |
| DAS only | Logistic Regression | 0.626 | 0.435 | 0.814 | 0.583 |
| DAS only | HistGradientBoosting | 0.579 | 0.328 | 0.694 | 0.374 |
| DAS only | Random Forest | 0.500 | 0.389 | 0.500 | 0.241 |

Held-out-section warning replay:

| Feature set | Model | Alerts | Pre-rain false alerts | WATCH lead to head scarp | WARNING lead to rupture |
|---|---:|---:|---:|---:|---:|
| DAS + rainfall | Logistic Regression | 14 | 0 | 2.46 h | 9.46 h |
| DAS + rainfall | HistGradientBoosting | 13 | 0 | not before target | 6.96 h |
| DAS + rainfall | Random Forest | 15 | 0 | not before target | 6.96 h |
| DAS only | Logistic Regression | 23 | 0 | 6.46 h | not before target |
| DAS only | Random Forest | 23 | 0 | 6.46 h | not before target |
| DAS only | HistGradientBoosting | 11 | 0 | 1.59 h | not before target |

Important caveat: the DAS + rainfall models perform almost perfectly because this
is a single-event, section-held-out benchmark. Rainfall history strongly encodes
the event progression used in the approximate phase labels. This is still useful
as a first benchmark, but it must not be claimed as independent site/event
generalization. The DAS-only results are weaker but more diagnostic of what can
be learned from strain-rate features alone.

## Deep Learning Benchmark

Deep learning scripts:

- `scripts/make_hollin_hill_dl_windows.py`
- `scripts/train_hollin_hill_dl.py`
- `scripts/replay_hollin_hill_dl_warning.py`
- `scripts/analyze_hollin_hill_dl_thresholds.py`
- `scripts/explain_hollin_hill_dl_occlusion.py`

Generated outputs:

- `data/processed/hollin_hill/dl_windows_300s_5min.npz`
- `data/processed/hollin_hill/dl_windows_300s_5min_metadata.csv`
- `data/processed/hollin_hill/dl_windows_300s_5min_summary.json`
- `models/checkpoints/hollin_hill_dl/*.pt`
- `reports/metrics/hollin_hill_dl_metrics.csv`
- `reports/metrics/hollin_hill_dl_predictions.csv`
- `reports/metrics/hollin_hill_dl_warning_comparison.csv`
- `reports/metrics/hollin_hill_dl_threshold_sensitivity.csv`
- `reports/metrics/hollin_hill_dl_operating_points.csv`
- `reports/metrics/hollin_hill_dl_occlusion_importance.csv`
- `reports/metrics/hollin_hill_dl_rain_occlusion_importance.csv`
- `reports/metrics/hollin_hill_dl_training_history.csv`
- `reports/metrics/hollin_hill_dl_training_summary.json`
- `reports/figures/hollin_hill_dl_training_curves.png`
- `reports/figures/hollin_hill_dl_warning_comparison.png`
- `reports/figures/hollin_hill_dl_threshold_sensitivity.png`
- `reports/figures/hollin_hill_dl_explainability/das_tensor_rain_hybrid_cnn_rain_occlusion.png`
- `reports/figures/hollin_hill_dl_explainability/das_tensor_residual_cnn_occlusion.png`
- `reports/tables/table_9_dl_classification_metrics.csv`
- `reports/tables/table_10_dl_warning_replay.csv`
- `reports/tables/table_11_dl_operating_points.csv`

Current tensor dataset:

- input source: real Hollin Hill `srate*.nc` strain-rate files
- synthetic data used: no
- windows: `5,244`
- tensor shape: `96 x 96`
- context: `300 s`
- stride: `300 s`
- positive phases: `head_scarp_initiation`, `rupture_triggering`,
  `retrogression_and_peak_deformation`
- split: train sections `1,2,3,4`, validation section `5`, test section `6`

Current real-DAS DL test-set classification:

| Feature set | Model | Balanced accuracy | F1 | ROC-AUC | Average precision | Brier |
|---|---|---:|---:|---:|---:|---:|
| DAS tensor + rainfall | Hybrid CNN + rain | 0.911 | 0.877 | 0.987 | 0.952 | 0.041 |
| DAS tensor + rainfall | Hybrid residual CNN + rain | 0.788 | 0.702 | 0.929 | 0.838 | 0.097 |
| DAS tensor only | Compact CNN | 0.630 | 0.412 | 0.757 | 0.609 | 0.156 |
| DAS tensor only | Residual CNN | 0.489 | 0.255 | 0.633 | 0.308 | 0.364 |

Current real-DAS DL warning replay:

| Feature set | Model | Alerts | Pre-rain false alerts | WATCH lead to head scarp | WARNING lead to rupture | Time under WARNING |
|---|---:|---:|---:|---:|---:|---:|
| DAS tensor only | Residual CNN | 10 | 0 | 2.51 h | 9.51 h | 10.50 h |
| DAS tensor + rainfall | Hybrid CNN + rain | 15 | 0 | 2.35 h | 9.35 h | 16.17 h |
| DAS tensor + rainfall | Hybrid residual CNN + rain | 13 | 0 | 2.26 h | 6.10 h | 11.92 h |
| DAS tensor only | Compact CNN | 5 | 0 | 0.35 h | not before target | 4.33 h |

Selected DL operating points from the threshold grid:

| Feature set | Model | WATCH | WARNING | Rain gate | Pre-rain false alerts | WARNING lead to rupture | Time under WARNING |
|---|---|---:|---:|---:|---:|---:|---:|
| DAS tensor only | Compact CNN | 0.25 | 0.35 | 0.5 mm / 6h | 0 | 7.35 h | 6.08 h |
| DAS tensor only | Residual CNN | 0.45 | 0.55 | 1.0 mm / 6h | 0 | 9.51 h | 9.58 h |
| DAS tensor + rainfall | Hybrid CNN + rain | 0.15 | 0.75 | 0.0 mm / 6h | 0 | 9.35 h | 13.17 h |
| DAS tensor + rainfall | Hybrid residual CNN + rain | 0.35 | 0.45 | 0.5 mm / 6h | 0 | 9.26 h | 12.67 h |

Interpretation: the compact hybrid real-DAS CNN remains the best classifier. The
DAS-only residual CNN has weak aggregate classification metrics but can produce a
zero-pre-rainfall warning operating point with 9.51 h lead and 9.58 h under
warning. This is a promising but fragile advanced-AI finding: it must be supported
by threshold sensitivity, saliency/occlusion evidence, and ultimately another
landslide event before it can become a strong generalization claim.

Occlusion explainability currently shows that the hybrid CNN + rain warning
probability for an early test-window sample is strongly affected by recent
rainfall features: occluding 30-minute rainfall drops probability by `0.342`,
and occluding 1-hour rainfall drops probability by `0.320`. This confirms that
the hybrid model uses meaningful rainfall context, but it also means the paper
must separate hybrid warning performance from DAS-only prediction performance.

## Temporal Sequence AI Benchmark

Temporal sequence scripts:

- `scripts/make_hollin_hill_sequence_dataset.py`
- `scripts/train_hollin_hill_sequence_model.py`
- `scripts/replay_hollin_hill_sequence_warning.py`
- `scripts/analyze_hollin_hill_sequence_thresholds.py`

Generated outputs:

- `data/processed/hollin_hill/sequence_windows_30min.npz`
- `data/processed/hollin_hill/sequence_windows_30min_metadata.csv`
- `data/processed/hollin_hill/sequence_windows_30min_summary.json`
- `models/checkpoints/hollin_hill_sequence/*.pt`
- `reports/metrics/hollin_hill_sequence_metrics.csv`
- `reports/metrics/hollin_hill_sequence_predictions.csv`
- `reports/metrics/hollin_hill_sequence_warning_comparison.csv`
- `reports/metrics/hollin_hill_sequence_threshold_sensitivity.csv`
- `reports/metrics/hollin_hill_sequence_operating_points.csv`
- `reports/figures/hollin_hill_sequence_training_curves.png`
- `reports/figures/hollin_hill_sequence_warning_comparison.png`
- `reports/figures/hollin_hill_sequence_threshold_sensitivity.png`
- `reports/tables/table_12_sequence_classification_metrics.csv`
- `reports/tables/table_13_sequence_warning_replay.csv`
- `reports/tables/table_14_sequence_operating_points.csv`

Current temporal dataset:

- input source: real Hollin Hill `srate*.nc` strain-rate tensors via the existing
  5-minute DL tensor dataset
- sequences: `5,064`
- sequence length: `6` consecutive windows, equivalent to `30 min`
- tensor shape per step: `96 x 96`
- split: train sections `1,2,3,4`, validation section `5`, test section `6`

Current temporal test-set classification:

| Feature set | Model | Balanced accuracy | F1 | ROC-AUC | Average precision | Brier |
|---|---|---:|---:|---:|---:|---:|
| DAS sequence + rainfall | CNN-GRU + rain | 0.934 | 0.906 | 0.994 | 0.982 | 0.031 |
| DAS sequence only | CNN-GRU | 0.634 | 0.424 | 0.657 | 0.514 | 0.162 |

Current temporal warning replay:

| Feature set | Model | Alerts | Pre-rain false alerts | WATCH lead to head scarp | WARNING lead to rupture | Time under WARNING |
|---|---:|---:|---:|---:|---:|---:|
| DAS sequence + rainfall | CNN-GRU + rain | 13 | 0 | 2.35 h | 9.35 h | 15.75 h |
| DAS sequence only | CNN-GRU | 5 | 0 | 1.76 h | not before target | 4.50 h |

Selected temporal operating points:

| Feature set | Model | WATCH | WARNING | Rain gate | Pre-rain false alerts | WARNING lead to rupture | Time under WARNING |
|---|---|---:|---:|---:|---:|---:|---:|
| DAS sequence only | CNN-GRU | 0.15 | 0.45 | 0.5 mm / 6h | 0 | 6.01 h | 5.17 h |
| DAS sequence + rainfall | CNN-GRU + rain | 0.15 | 0.55 | 0.0 mm / 6h | 0 | 9.35 h | 15.75 h |

Interpretation: temporal sequence modeling strengthens the advanced-AI benchmark.
The hybrid CNN-GRU + rainfall model is now the strongest deep classifier, while
the DAS-only sequence model provides a cleaner but weaker signal. The manuscript
should present this as temporal representation learning for retrospective warning
simulation, not as operational forecasting proof.

## Calibrated Ensemble and Publication Figures

Ensemble and publication scripts:

- `scripts/build_hollin_hill_ensemble.py`
- `scripts/make_hollin_hill_publication_figures.py`

Generated outputs:

- `reports/metrics/hollin_hill_ensemble_metrics.csv`
- `reports/metrics/hollin_hill_ensemble_predictions.csv`
- `reports/metrics/hollin_hill_ensemble_warning_comparison.csv`
- `reports/metrics/hollin_hill_ensemble_threshold_sensitivity.csv`
- `reports/metrics/hollin_hill_ensemble_operating_points.csv`
- `reports/tables/table_15_ensemble_classification_metrics.csv`
- `reports/tables/table_16_ensemble_warning_replay.csv`
- `reports/tables/table_17_ensemble_operating_points.csv`
- `reports/figures/hollin_hill_ensemble_warning_comparison.png`
- `reports/figures/hollin_hill_ensemble_threshold_sensitivity.png`
- `reports/figures/publication/figure_1_model_classification_summary.png`
- `reports/figures/publication/figure_2_warning_tradeoff_summary.png`
- `reports/figures/publication/figure_3_reproducible_workflow.png`
- `docs/manuscript_draft_hollin_hill_landslide_das.md`

Current ensemble result:

- stacked rainfall ensemble: test balanced accuracy `1.000`, ROC-AUC `1.000`,
  average precision `1.000`
- rain equal-average ensemble: test balanced accuracy `0.986`, average precision
  `0.994`, fixed-threshold WARNING lead `9.35 h`, zero pre-rainfall false alerts,
  and `16.83 h` under WARNING
- threshold-selected rain equal-average ensemble: `9.35 h` WARNING lead and
  `15.42 h` under WARNING

Interpretation: stacked ensembles produce the strongest held-out-section
classification metrics, but the simpler rain average preserves the best warning
lead. This supports reporting classification and warning replay separately. The
perfect stacked result must be described as single-event retrospective evidence,
not operational generalization.

## Threshold Sensitivity and Calibration

Threshold and calibration script:

- `scripts/analyze_hollin_hill_thresholds.py`

Generated outputs:

- `reports/metrics/hollin_hill_threshold_sensitivity.csv`
- `reports/metrics/hollin_hill_operating_points.csv`
- `reports/metrics/hollin_hill_ml_calibration.csv`
- `reports/figures/hollin_hill_threshold_sensitivity.png`
- `reports/figures/hollin_hill_ml_calibration.png`

The sweep evaluates WATCH/WARNING thresholds, rainfall gates, alert persistence,
pre-rainfall false alerts, lead time to the approximate rupture-zone trigger, and
time under warning. It prevents the paper from relying on a single hand-picked
threshold.

Selected operating points from the current objective:

| Method | WATCH | WARNING | Rain gate | Pre-rain false alerts | WARNING lead to rupture | Time under WARNING |
|---|---:|---:|---:|---:|---:|---:|
| Baseline DAS + rain | 2.50 | 3.50 | 1.0 mm / 6h | 0 | 3.58 h | 12.30 h |
| ML DAS-only HistGradientBoosting | 0.35 | 0.45 | 1.0 mm / 6h | 0 | 8.59 h | 9.97 h |
| ML DAS-only Logistic Regression | 0.25 | 0.45 | 1.0 mm / 6h | 0 | 6.46 h | 20.88 h |
| ML DAS-only Random Forest | 0.25 | 0.45 | 0.5 mm / 6h | 0 | 13.46 h | 32.38 h |
| ML DAS + rain HistGradientBoosting | 0.25 | 0.45 | 0.0 mm / 6h | 0 | 6.96 h | 17.52 h |
| ML DAS + rain Logistic Regression | 0.25 | 0.55 | 0.0 mm / 6h | 0 | 9.46 h | 17.90 h |
| ML DAS + rain Random Forest | 0.25 | 0.55 | 0.0 mm / 6h | 0 | 6.96 h | 17.52 h |

Interpretation: some ML operating points gain lead time by keeping the system
under warning for a long period. A publication-quality comparison should report
both lead time and time under warning, because an early alert that lasts too long
may be operationally weak. The calibration plot shows that DAS + rainfall models
are very sharp on the held-out section, while DAS-only models are noisier and less
calibrated. This supports a careful claim: rainfall context improves retrospective
phase separability, but independent generalization still requires another event
or site.

## Robustness and Reproducibility

Robustness script:

- `scripts/bootstrap_hollin_hill_warning_metrics.py`

Full benchmark runner:

- `scripts/run_hollin_hill_full_benchmark.py`

Generated outputs:

- `reports/metrics/hollin_hill_uncertainty_summary.csv`
- `reports/metrics/hollin_hill_label_jitter_samples.csv`
- `reports/metrics/hollin_hill_threshold_robustness.csv`
- `reports/metrics/hollin_hill_full_benchmark_manifest.json`
- `reports/metrics/hollin_hill_phase_label_refinement_candidates.csv`
- `reports/metrics/hollin_hill_phase_label_refinement_timeline.csv`
- `reports/figures/hollin_hill_uncertainty_intervals.png`
- `reports/figures/hollin_hill_phase_label_refinement_audit.png`
- `reports/tables/table_7_warning_uncertainty.csv`
- `reports/tables/table_8_label_refinement_candidates.csv`
- `docs/hollin_hill_uncertainty_note.md`
- `docs/hollin_hill_phase_label_refinement_audit.md`
- `docs/no_compromise_research_roadmap.md`
- `docs/hollin_hill_manuscript_scaffold.md`

The uncertainty script quantifies two kinds of robustness:

- label-timing sensitivity: head-scarp and rupture event anchors are jittered
  uniformly within +/- 60 minutes, then lead times are recomputed from fixed
  alert timestamps.
- threshold-grid sensitivity: operating points are summarized only when they
  have zero pre-rainfall false alerts and positive WARNING lead.

These outputs are sensitivity intervals, not independent multi-event confidence
intervals. For the transparent DAS + rainfall-gated baseline, the accepted
WARNING lead to rupture is `3.58 h`, with a label-timing 95% interval of
`2.63-4.53 h` under the current +/- 60 minute event-anchor assumption.

The full runner now includes the temporal sequence, ensemble, and publication
figure phases by default. The latest manifest was refreshed with a real
downstream run that regenerated baseline, ensemble, threshold, paper-table, and
publication-figure outputs after model training, producing a 9-step manifest with
zero failures:

- `reports/metrics/hollin_hill_full_benchmark_manifest.json`

## Research Caveats

- These are retrospective warning-simulation metrics, not operational deployment
  results.
- The event phase labels are approximate and should be refined further before a
  final journal submission if the original sequence annotations can be reproduced.
- Alert thresholds were chosen as transparent first-pass baselines, not optimized
  or validated thresholds.
- The current benchmark is single-site and single-event; claims must be limited
  to Hollin Hill unless an external dataset is added.
- Label-jitter and threshold-grid intervals must be described as sensitivity
  intervals, not event-level statistical confidence intervals.

## Next Work

1. Reproduce the original Hollin Hill sequence figures from the public notebooks.
2. Review reproduced sequence boxes against `docs/hollin_hill_phase_label_refinement_audit.md`.
3. Decide whether any phase boundary should move; keep the current labels unless
   the notebook-level evidence is stronger than the current anchors.
4. Add stricter chronological/event-blocked splits after label refinement.
5. Improve the ML/DL target definition after sequence-label refinement.
6. Add self-supervised pretraining or calibrated ensembles as the next AI phase.
7. Add an external validation dataset or unlabeled pretraining corpus before
   making strong generalization claims.
8. Use Albula/PubDAS only as secondary validation or transfer testing after the
   Hollin Hill benchmark is stable.
