# Hollin Hill DAS Early-Warning Manuscript Scaffold

Working title:

Retrospective Distributed Acoustic Sensing Early-Warning Benchmark for Rainfall-Triggered
Landslide Deformation at Hollin Hill

## Target Claim

This manuscript should claim a reproducible retrospective early-warning benchmark
for a public rainfall-triggered landslide DAS dataset. It should not claim a
validated operational warning system or multi-hazard generalization.

## Scope Decision

The first manuscript is landslide-focused only. Broader earthquake, flood, glacier,
and multi-hazard DAS warning claims remain future work after additional public
datasets and hazard-specific labels are integrated.

## Candidate Abstract

Distributed Acoustic Sensing can observe dense strain-rate changes along
fiber-optic cables, making it a promising sensing modality for geohazard warning.
However, warning studies must report not only detection accuracy but also alert
lead time, false-alert burden, persistence rules, and threshold sensitivity. We
present a reproducible retrospective benchmark using the public Hollin Hill
landslide DAS dataset, integrating DAS strain-rate windows with rainfall and SAA
movement context. Approximate literature-derived phase labels were reviewed and
used to evaluate warning replay against head-scarp initiation and rupture-zone
triggering. A transparent DAS anomaly score with a 6-hour rainfall gate produced
zero pre-rainfall false alerts, 3.98 h WATCH lead to approximate head-scarp
onset, and 3.58 h WARNING lead to approximate rupture triggering. Classical ML
models were evaluated with section-held-out splits and warning replay; rainfall
features improved retrospective phase separability but also exposed the limits of
single-event validation. Threshold-grid and label-timing sensitivity analyses are
used to bound robustness under approximate labels. A separate label-refinement
audit compares accepted literature-derived anchors against rainfall, DAS, and SAA
candidate times. The benchmark provides a transparent foundation for future
multi-event landslide DAS warning research.

## Contributions

1. A real-data, reproducible Hollin Hill DAS warning benchmark using public data.
2. A transparent DAS + rainfall baseline with persistence and cooldown logic.
3. Warning metrics that report lead time, false alerts, and time under warning.
4. Section-held-out classical ML baselines with DAS-only and DAS + rainfall inputs.
5. Real-DAS deep learning baselines using strain-rate waterfall tensors.
6. Temporal CNN-GRU sequence models over consecutive real-DAS tensor windows.
7. Calibrated ensembles that test complementarity across ML, CNN, and sequence models.
8. Threshold-grid, calibration, and approximate-label robustness analysis.
9. A phase-label refinement audit that stress-tests accepted event anchors.
10. A clear set of limitations for moving from retrospective replay to operational
   warning research.

## Methods Outline

### Data

- Hollin Hill public DAS strain-rate and strain NetCDF files.
- Rainfall record from `HOLLN-2021-01.csv`.
- SAA movement records for eastern and western lobes.
- Six DAS sections and 836 total channels in the current processed benchmark.

### Preprocessing

- Open NetCDF with xarray/h5netcdf.
- Generate 60-second windows with 50% overlap.
- Filter low-validity windows.
- Aggregate section-level window features and align rainfall/SAA context.

### Phase Labels

- Use approximate phase intervals anchored to the Hollin Hill reference paper.
- State that labels are literature-derived and accepted for current benchmark
  review, not dense expert labels.
- Use head-scarp onset and rupture-zone triggering as warning targets.
- Report a label-refinement audit comparing current anchors with rainfall,
  DAS-risk, DAS-feature, and SAA candidate times.

### Transparent Baseline

- Robust z-score style DAS anomaly features from RMS and high-percentile
  absolute strain-rate.
- Add rainfall context through a 6-hour rainfall gate.
- Use persistence and cooldown to reduce flickering alerts.

### Classical ML

- Feature sets: DAS-only and DAS + rainfall.
- Models: logistic regression, random forest, histogram gradient boosting.
- Split: train sections 1-4, validation section 5, test section 6.
- Metrics: balanced accuracy, F1, ROC-AUC, average precision, Brier score.
- Replay probabilities through warning logic.

### Deep Learning

- Build real-DAS strain-rate tensor windows from `srate*.nc`, not synthetic data.
- Use 300-second context windows sampled every 300 seconds.
- Downsample each waterfall to a compact `96 x 96` tensor for CPU-feasible
  training and reproducibility.
- Compare DAS-only compact CNN against a hybrid CNN that fuses DAS tensors with
  rainfall context.
- Add residual CNN and hybrid residual CNN variants.
- Use the same section-held-out split as classical ML.
- Report both classification metrics and warning replay.
- Report DL threshold sensitivity and selected operating points.
- Use occlusion maps to test whether model decisions are driven by DAS waterfall
  structure, rainfall context, or both.

### Temporal Sequence AI

- Build 30-minute sequences from six consecutive 5-minute real-DAS tensor windows.
- Train a compact CNN frame encoder with GRU attention over the temporal sequence.
- Compare DAS-only sequence input against DAS sequence + rainfall fusion.
- Use the same section-held-out split as the other ML/DL experiments.
- Replay temporal probabilities through the same warning logic and threshold grid.

### Ensembles

- Combine selected ML, CNN, and temporal sequence probabilities.
- Fit stacked logistic ensembles on validation section 5 only.
- Evaluate on held-out test section 6.
- Report ensembles separately because single-event stacked classification can
  overstate generalization.

### Robustness

- Threshold-grid sensitivity over watch/warning thresholds and rain gates.
- Calibration curves for ML probabilities.
- Label-timing Monte Carlo sensitivity with event anchors jittered around the
  accepted approximate times.

## Results Outline

### R1: Dataset and Phase Evidence

Use:

- `reports/tables/table_1_dataset_summary.csv`
- `reports/tables/table_2_phase_summary.csv`
- `reports/tables/table_8_label_refinement_candidates.csv`
- `reports/figures/hollin_hill_phase_evidence/`
- `reports/figures/hollin_hill_phase_label_refinement_audit.png`

Message:

The DAS, rainfall, and SAA signals show coherent changes across accepted phases,
supporting retrospective warning evaluation while preserving label caveats. The
label-refinement audit should be described as evidence stress-testing, not as a
silent relabeling step.

### R2: Transparent Baseline Warning Replay

Use:

- `reports/tables/table_3_baseline_warning_comparison.csv`
- `reports/figures/hollin_hill_warning_evaluation.png`
- `reports/figures/hollin_hill_baseline_comparison.png`

Message:

Rainfall-only is clean but later. DAS-only is sensitive but fires before rainfall.
DAS + rainfall gating gives the best transparent compromise.

### R3: Classical ML

Use:

- `reports/tables/table_4_ml_classification_metrics.csv`
- `reports/tables/table_5_ml_warning_replay.csv`
- `reports/figures/hollin_hill_ml_warning_comparison.png`
- `reports/figures/hollin_hill_ml_calibration.png`

Message:

DAS + rainfall improves retrospective phase separability, but the single-event
split means this is not independent event generalization. DAS-only performance
is more conservative and more diagnostic.

### R4: Deep Learning

Use:

- `reports/tables/table_9_dl_classification_metrics.csv`
- `reports/tables/table_10_dl_warning_replay.csv`
- `reports/figures/hollin_hill_dl_training_curves.png`
- `reports/figures/hollin_hill_dl_warning_comparison.png`

Message:

The hybrid CNN + rainfall model is the strongest classifier: test balanced
accuracy 0.911, ROC-AUC 0.987, average precision 0.952, and zero pre-rainfall
false alerts. The fixed-threshold replay gives 9.35 h WARNING lead to rupture
with 16.17 h under WARNING. The threshold grid improves the operational comparison:
DAS-only residual CNN gives 9.51 h WARNING lead with 9.58 h under WARNING, while
hybrid CNN + rain gives 9.35 h lead with 13.17 h under WARNING. Occlusion shows
the hybrid model depends strongly on recent rainfall context, so the manuscript
should separate practical hybrid warning performance from the harder DAS-only
prediction claim.

### R5: Temporal Sequence AI

Use:

- `reports/tables/table_12_sequence_classification_metrics.csv`
- `reports/tables/table_13_sequence_warning_replay.csv`
- `reports/tables/table_14_sequence_operating_points.csv`
- `reports/figures/hollin_hill_sequence_training_curves.png`
- `reports/figures/hollin_hill_sequence_warning_comparison.png`
- `reports/figures/hollin_hill_sequence_threshold_sensitivity.png`

Message:

Temporal modeling provides the strongest deep classification result so far:
hybrid CNN-GRU + rainfall reaches test balanced accuracy 0.934, ROC-AUC 0.994,
average precision 0.982, and zero pre-rainfall false alerts. Its warning replay
gives 9.35 h WARNING lead with 15.75 h under WARNING. The DAS-only CNN-GRU is
more scientifically conservative but weaker; threshold selection gives 6.01 h
WARNING lead with 5.17 h under WARNING. This supports a novelty claim around
temporal representation learning, while preserving the caveat that rainfall
fusion remains single-event retrospective evidence.

### R6: Calibrated Ensembles

Use:

- `reports/tables/table_15_ensemble_classification_metrics.csv`
- `reports/tables/table_16_ensemble_warning_replay.csv`
- `reports/tables/table_17_ensemble_operating_points.csv`
- `reports/figures/hollin_hill_ensemble_warning_comparison.png`
- `reports/figures/hollin_hill_ensemble_threshold_sensitivity.png`

Message:

Stacked rainfall ensembles reach perfect held-out-section classification, but
the simpler rain equal-average ensemble preserves the longest warning lead.
This is a key manuscript point: classification metrics and warning utility must
be evaluated separately. The perfect stacked score is retrospective single-event
evidence, not operational generalization.

### R7: Publication Summary Figures

Use:

- `reports/figures/publication/figure_1_model_classification_summary.png`
- `reports/figures/publication/figure_2_warning_tradeoff_summary.png`
- `reports/figures/publication/figure_3_reproducible_workflow.png`
- `docs/manuscript_draft_hollin_hill_landslide_das.md`

Message:

Use the summary figures to anchor the main manuscript and keep the detailed
model-specific figures as supporting or supplementary figures.

### R8: Operating Points and Robustness

Use:

- `reports/tables/table_6_operating_points.csv`
- `reports/tables/table_7_warning_uncertainty.csv`
- `reports/figures/hollin_hill_threshold_sensitivity.png`
- `reports/figures/hollin_hill_uncertainty_intervals.png`

Message:

Warning lead must be interpreted together with alert duration and false-alert
constraints. Label-timing and threshold-grid sensitivity should be reported as
robustness, not as independent event-level uncertainty.

## Discussion Outline

- Why DAS is useful for distributed landslide deformation monitoring.
- Why rainfall gating improves alert realism in this case.
- Why transparent baselines are essential before deep learning.
- Why single-event validation is insufficient for operational claims.
- What would be required for future Himalayan transfer: local rainfall, slope, geology,
  fiber coupling, civil-protection thresholds, and multi-season data.

## Limitations

- One landslide event.
- Approximate event phase labels.
- Section-held-out, not event-held-out, validation.
- Rainfall features encode event progression.
- No operational stakeholder threshold calibration.
- No demonstrated transfer to Himalayan slopes yet.

## Submission Readiness Checklist

- Full benchmark regenerated from one command.
- Tables and figures regenerated from scripts.
- Methods include exact split, thresholds, persistence, and cooldown.
- Uncertainty language reviewed.
- Data availability section points to Zenodo and local processing scripts.
- Code availability section points to the repository and release tag.
- Claims limited to retrospective Hollin Hill benchmark evidence.
