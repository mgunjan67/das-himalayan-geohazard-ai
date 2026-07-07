# Publication Figure Captions

Status date: 2026-07-06

## Main Figures

### Figure 1

File:

- `reports/figures/publication/figure_1_hollin_phase_evidence.png`

Caption:

> Figure 1. Hollin Hill phase evidence and alert targets. Six-hour rainfall
> accumulation, DAS anomaly score, and ShapeArray relative movement are aligned
> with the accepted literature-derived phase intervals. Vertical dashed lines
> mark rainfall start, approximate head-scarp onset, rupture-zone triggering,
> and peak rupture-zone strain-rate. The lead-time evaluation targets are
> approximate head-scarp onset and rupture-zone triggering. These anchors are
> used for retrospective benchmarking and are not dense expert labels.

### Figure 2

File:

- `reports/figures/publication/figure_6_leakage_control_summary.png`

Caption:

> Figure 2. Chronology-confounding and event-clock controls. Left:
> rainfall-only, event-clock-only, and rainfall plus event-clock logistic
> controls are compared by held-out cable-section average precision and
> balanced accuracy. Rainfall-only and rainfall plus event-clock controls nearly
> solve the current single-event phase labels, while the event-clock-only
> classifier is substantially weaker. Right: validation-selected alert replay
> for the same controls shows high-alert lead time versus high-alert duration.
> The rainfall-only control reproduces the 9.35 h high-alert lead obtained by
> several rainfall-fused AI models, demonstrating that rainfall-fused results
> are strongly coupled to storm chronology rather than evidence attributable
> primarily to DAS.

### Figure 3

File:

- `reports/figures/publication/figure_4_warning_tradeoff_summary.png`

Caption:

> Figure 3. Lead-time tradeoff across model families. Points show rupture lead
> time versus high-alert duration for transparent baselines, ML, CNN, temporal
> CNN-GRU, ensemble, and Brienz-transfer models. Open-square transparent
> baseline points are all-section rule replays and are included for operational
> context rather than direct held-out-section comparison. Crossed points have
> pre-rainfall false alerts. Models in the upper-left region provide earlier
> alerts with shorter high-alert duration, but classification metrics alone are
> insufficient for landslide alert evaluation: models with high held-out
> cable-section classification scores can still produce later or longer alert
> states.

### Figure 4

File:

- `reports/figures/publication/figure_5_brienz_transfer_summary.png`

Caption:

> Figure 4. Brienz-to-Hollin DAS representation transfer. Left: three-seed mean
> average precision with standard-deviation error bars for frozen DAS-only
> temporal transfer and rainfall-fused end-to-end temporal transfer. Brienz
> self-supervised initialization improves both of these selected transfer
> settings relative to random or scratch controls. Right: seed-level
> average-precision gains show that the positive transfer effect is repeated
> across seeds for the frozen DAS-only and rainfall-fused end-to-end settings,
> while the seed-42 DAS-only end-to-end model is shown as a negative boundary
> condition. Transfer is therefore reported as model-dependent
> representation-learning evidence rather than direct external lead-time
> validation.

## Supplementary Figures

### Supplementary Figure S1

File:

- `reports/figures/publication/figure_2_reproducible_workflow.png`

Caption:

> Supplementary Figure S1. Reproducible benchmark workflow and interpretation boundary.
> Public Hollin Hill DAS, rainfall, and ShapeArray data are processed into phase
> evidence, transparent alert baselines, ML/CNN/temporal models, alert
> replay, threshold sensitivity, robustness checks, and paper artifacts.
> External Brienz DAS data are used for event-classification audit and
> representation transfer. The workflow regenerates metrics, figures, and tables
> from scripts while preserving the central limitation: Hollin Hill lead-time
> results are single-event retrospective simulations.

### Supplementary Figure S2

File:

- `reports/figures/publication/figure_3_model_classification_summary.png`

Caption:

> Supplementary Figure S2. Held-out cable-section classification performance across
> the full real-data Hollin Hill model set. Bars compare average precision and
> balanced accuracy for transparent-feature ML, single-window CNN, temporal
> CNN-GRU, ensemble, frozen Brienz-transfer, and end-to-end Brienz-transfer
> models. This model-zoo chart is retained as supplementary evidence because the
> main text emphasizes chronology controls and alert replay rather than ranking
> many classifiers by retrospective phase classification.

### Supplementary Figure S3

Candidate sources:

- `reports/figures/hollin_hill_sequence_threshold_sensitivity.png`
- `reports/figures/hollin_hill_sequence_brienz_transfer_threshold_sensitivity.png`
- `reports/figures/hollin_hill_ensemble_threshold_sensitivity.png`

Caption:

> Supplementary Figure S3. Threshold sensitivity of alert replay. Threshold
> grids vary WATCH and high-alert probabilities and rainfall gates while reporting
> pre-rainfall false alerts, high-alert lead time, and high-alert duration. The
> selected operating points prioritize zero pre-rainfall false alerts and
> positive rupture lead, then trade earlier alerting against high-alert duration.
