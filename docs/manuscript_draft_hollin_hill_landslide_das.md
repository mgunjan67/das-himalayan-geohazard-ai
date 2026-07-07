# Retrospective DAS Early-Warning Benchmark for Rainfall-Triggered Landslide Deformation at Hollin Hill

Draft date: 2026-07-04

## Target Journal Framing

This manuscript is framed as a reproducible retrospective benchmark and methods
paper. It should not be framed as an operational early-warning deployment or a
validated multi-site prediction system.

## Abstract

Distributed Acoustic Sensing (DAS) can measure dense strain and strain-rate
changes along fiber-optic cables, offering a promising route for landslide
monitoring at meter-scale spatial resolution and sub-minute temporal resolution.
However, early-warning studies must evaluate more than classification accuracy:
they must report alert lead time, false-alert burden, persistence rules, time
under warning, threshold sensitivity, and label uncertainty. We present a
reproducible retrospective early-warning benchmark using the public Hollin Hill
rainfall-triggered landslide DAS dataset. We integrate DAS strain-rate windows
with rainfall and ShapeArray displacement context, define literature-derived
phase labels, and evaluate transparent baselines, classical machine learning,
single-window deep learning, temporal sequence models, and calibrated ensembles.
A transparent DAS anomaly score with a 6-hour rainfall gate gives zero
pre-rainfall false alerts, 3.98 h WATCH lead to approximate head-scarp onset, and
3.58 h WARNING lead to approximate rupture-zone triggering. A temporal CNN-GRU
model using consecutive real-DAS tensor windows and rainfall context reaches test
balanced accuracy 0.934, ROC-AUC 0.994, and average precision 0.982 on a
held-out cable section, with 9.35 h WARNING lead and zero pre-rainfall false
alerts. A rainfall-fused ensemble reaches perfect held-out-section
classification in this retrospective benchmark, while a simpler rain-average
ensemble preserves the longest warning lead. DAS-only models provide more
conservative strain-rate-only evidence but remain weaker. We emphasize that all
results are single-event retrospective simulations with approximate phase labels;
the benchmark is a foundation for future multi-event validation, not proof of
operational generalization.

## 1. Introduction

Landslides can undergo long periods of slow deformation before rapid
acceleration or failure. Monitoring the spatial and temporal evolution of slope
strain is therefore essential for understanding failure processes and developing
warning systems. Conventional monitoring methods such as inclinometers,
piezometers, lidar, and remote sensing provide valuable information, but they may
not resolve distributed, minute-scale deformation across an entire slope.

DAS turns a fiber-optic cable into a dense array of strain-sensitive measurement
points. In the Hollin Hill study, Ouellet et al. showed that low-frequency DAS
reveals previously hidden rainfall-driven landslide processes with nanostrain-rate
sensitivity, including head-scarp strain onset, rupture-zone triggering,
retrogression, flow-lobe activity, and stabilization. This public dataset offers
a rare opportunity to test whether DAS-derived signals can support retrospective
early-warning simulation.

The central contribution of this work is not a claim of operational landslide
forecasting. Instead, we provide a reproducible benchmark that asks: given a
public DAS landslide event, how do transparent baselines, ML models, deep models,
temporal sequence models, and ensembles compare when evaluated with warning
metrics that matter operationally?

## 2. Data

We use the public Hollin Hill landslide DAS dataset and associated rainfall and
ShapeArray movement records. The processed benchmark includes six strain-rate
DAS sections and 836 total channels. The DAS data are stored in NetCDF files
(`srate1.nc` through `srate6.nc`), with rainfall from `HOLLN-2021-01.csv` and
ShapeArray displacement from eastern and western lobe CSV files.

The first manuscript is landslide-focused only. Earthquake, flood, glacier, and
multi-hazard claims are intentionally excluded from this paper.

As an external rock-slope DAS evidence track, we also integrate the Brienz
EnviDat package, `Distributed Acoustic Sensing Brienz`, DOI
`10.16904/envidat.541`. The record is CC0-licensed and covers Brienz DAS/radar
data from 2023-05-16 to 2023-06-30 associated with a GRL-submitted study titled
`Automatic Monitoring of Rock-Slope Failures Using Distributed Acoustic Sensing
and Semi-Supervised Learning`. This package includes 20 Hz DAS HDF5 files, radar
detections, published classifier outputs, noise-RMS products, 1,491 manual label
rows, and a 22,365-example labeled feature package with four dataset-native
classes C0-C3. Because the downloaded metadata does not yet define
human-readable C0-C3 semantics, Brienz results are treated as external
event-classification, detection-audit, and representation-transfer evidence, not
as direct validation of Hollin Hill warning lead time.

## 3. Labels and Warning Targets

Approximate phase labels are defined from the reference Hollin Hill interpretation:

- background
- rainfall loading
- head-scarp initiation
- rupture triggering
- retrogression and peak deformation
- post-peak stabilization

The positive class for supervised learning includes head-scarp initiation,
rupture triggering, and retrogression/peak deformation. The warning replay
focuses on two key targets:

- WATCH lead time to approximate head-scarp onset
- WARNING lead time to approximate rupture-zone triggering

These labels are literature-derived intervals, not dense expert annotations. We
therefore include a phase-label refinement audit and label-timing sensitivity
analysis. The current manuscript should state that phase labels are suitable for
retrospective benchmarking but not final physical relabeling of the event.

## 4. Methods

### 4.1 Transparent Baseline

The transparent baseline computes robust DAS strain-rate anomaly scores from
60-second windows with 50% overlap. A rainfall gate based on 6-hour accumulation
is used to suppress pre-rainfall overfiring. Alert states are generated with
WATCH/WARNING thresholds, persistence, and cooldown rules.

### 4.2 Classical ML

Classical models are trained with section-held-out splits:

- train: sections 1-4
- validation: section 5
- test: section 6

Feature sets:

- DAS-only window statistics
- DAS + rainfall context

Models:

- logistic regression
- random forest
- histogram gradient boosting

### 4.3 Single-Window Deep Learning

Real DAS strain-rate waterfall tensors are generated from 5-minute windows,
sampled every 5 minutes and downsampled to 96 x 96 arrays. Models include:

- compact CNN
- hybrid CNN + rainfall
- residual CNN
- hybrid residual CNN + rainfall

### 4.4 Temporal Sequence AI

Temporal samples contain six consecutive 5-minute DAS tensor windows, giving
30 minutes of slope evolution before the target timestamp. A compact CNN frame
encoder maps each window to an embedding. A GRU with attention aggregates the
sequence. DAS-only and DAS + rainfall variants are evaluated.

### 4.5 Calibrated Ensembles

We evaluate simple and stacked ensembles built from held-out validation-section
predictions. Equal-average ensembles test robust complementarity without extra
fit complexity. Logistic stacked ensembles are fit on validation section 5 and
evaluated on test section 6. These ensembles are reported separately because a
single-event validation split can overstate generalization.

### 4.6 Evaluation

Classification metrics:

- balanced accuracy
- precision
- recall
- F1
- ROC-AUC
- average precision
- Brier score

Warning metrics:

- number of alerts
- pre-rainfall false alerts
- first WATCH or WARNING time
- first WARNING time
- lead time to head-scarp onset
- lead time to rupture-zone triggering
- time under WATCH/WARNING
- time under WARNING

### 4.7 External Brienz Audit

For the Brienz package, we run three leakage-aware checks. First, the 15 feature
views associated with each manual label are averaged before splitting, yielding
a 1,491 x 14,336 grouped-feature matrix. We evaluate stratified label-group
cross-validation and chronological holdout. Second, we audit the published
classifier outputs against manual labels, the STA/LTA event table, radar
detections, and noise-RMS products. The downloaded notebook treats class C2 as
the DAS detection class for radar matching and uses probability thresholds near
0.70-0.75, so we reproduce that logic with a 60 s event-matching tolerance.
Third, we generate 1,080 Brienz raw-DAS 96 x 96 waterfall tensors and use them
for self-supervised autoencoder pretraining of the same DAS-only CNN encoders
used in the Hollin Hill benchmark. We then fine-tune on Hollin Hill and compare
against from-scratch training with identical section-held-out splits.

We additionally test frozen temporal transfer. A Brienz-pretrained residual
frame encoder maps each Hollin Hill DAS tensor window to a 64-dimensional
embedding without Hollin fine-tuning of the encoder. A GRU with attention is
then trained on six-window Hollin sequences. This isolates whether external
rock-slope DAS pretraining improves temporal DAS-only sequence learning, while
keeping the claim distinct from full end-to-end temporal CNN-GRU fine-tuning.

Finally, after enabling CUDA acceleration on the local RTX 3070 Laptop GPU, we
run full end-to-end residual temporal CNN-GRU transfer. In this experiment the
Brienz-pretrained residual frame encoder, GRU, attention block, and classifier
head are all fine-tuned on Hollin Hill. This tests whether external DAS
pretraining remains useful when the complete temporal model is optimized for the
target warning task.

## 5. Results

### 5.1 Dataset and Phase Evidence

The phase-evidence figures show that DAS strain-rate, rainfall accumulation, and
ShapeArray displacement evolve coherently across the accepted phase intervals.
The label-refinement audit supports the current anchors for rainfall onset and
peak deformation, while treating early warning-state candidates as warning
evidence rather than automatic physical relabeling.

Use:

- `reports/tables/table_1_dataset_summary.csv`
- `reports/tables/table_2_phase_summary.csv`
- `reports/tables/table_8_label_refinement_candidates.csv`
- `reports/figures/hollin_hill_phase_evidence/`
- `reports/figures/hollin_hill_phase_label_refinement_audit.png`

### 5.2 Transparent Baseline

The DAS + rainfall-gated baseline produced:

- alerts: 16
- pre-rainfall false alerts: 0
- WATCH lead to head-scarp onset: 3.98 h
- WARNING lead to rupture triggering: 3.58 h

Rainfall-only warning is clean but later. DAS-only warning is highly sensitive
but produces pre-rainfall false alerts. The combined DAS + rainfall gate is the
best transparent baseline because it preserves useful lead time while suppressing
early false alerts.

Use:

- `reports/tables/table_3_baseline_warning_comparison.csv`
- `reports/figures/hollin_hill_baseline_comparison.png`
- `reports/figures/hollin_hill_warning_evaluation.png`

### 5.3 Classical ML

DAS + rainfall ML models separate the approximate event phases almost perfectly
on the held-out section. The best practical warning replay from logistic
regression gives 9.46 h WARNING lead with zero pre-rainfall false alerts, but
it also spends 17.90 h under WARNING at the selected operating point. DAS-only
models are weaker but more diagnostic of strain-rate-only warning value.

Use:

- `reports/tables/table_4_ml_classification_metrics.csv`
- `reports/tables/table_5_ml_warning_replay.csv`
- `reports/tables/table_6_operating_points.csv`
- `reports/figures/hollin_hill_ml_warning_comparison.png`
- `reports/figures/hollin_hill_ml_calibration.png`

### 5.4 Single-Window Deep Learning

The hybrid CNN + rainfall model is the strongest single-window deep classifier:

- balanced accuracy: 0.911
- F1: 0.877
- ROC-AUC: 0.987
- average precision: 0.952
- Brier score: 0.041

Fixed-threshold warning replay gives 9.35 h WARNING lead and zero pre-rainfall
false alerts, but 16.17 h under WARNING. The DAS-only residual CNN has weaker
classification metrics but reaches a threshold-selected operating point with
9.51 h WARNING lead and 9.58 h under WARNING, making it scientifically
interesting for strain-rate-only warning evidence.

Use:

- `reports/tables/table_9_dl_classification_metrics.csv`
- `reports/tables/table_10_dl_warning_replay.csv`
- `reports/tables/table_11_dl_operating_points.csv`
- `reports/figures/hollin_hill_dl_warning_comparison.png`
- `reports/figures/hollin_hill_dl_threshold_sensitivity.png`
- `reports/figures/hollin_hill_dl_explainability/`

### 5.5 Temporal Sequence AI

Temporal modeling provides the strongest deep classification result:

- model: CNN-GRU + rainfall
- balanced accuracy: 0.934
- precision: 0.923
- recall: 0.891
- F1: 0.906
- ROC-AUC: 0.994
- average precision: 0.982
- Brier score: 0.031

Warning replay gives:

- alerts: 13
- pre-rainfall false alerts: 0
- WATCH lead to head-scarp onset: 2.35 h
- WARNING lead to rupture triggering: 9.35 h
- time under WARNING: 15.75 h

The DAS-only CNN-GRU is more conservative but weaker. Its selected operating
point gives 6.01 h WARNING lead with 5.17 h under WARNING.

Use:

- `reports/tables/table_12_sequence_classification_metrics.csv`
- `reports/tables/table_13_sequence_warning_replay.csv`
- `reports/tables/table_14_sequence_operating_points.csv`
- `reports/figures/hollin_hill_sequence_warning_comparison.png`
- `reports/figures/hollin_hill_sequence_threshold_sensitivity.png`

### 5.6 Ensembles

The stacked rainfall ensemble reaches perfect held-out-section classification:

- balanced accuracy: 1.000
- F1: 1.000
- ROC-AUC: 1.000
- average precision: 1.000

However, fixed-threshold warning replay shows that classification perfection does
not automatically imply the best warning behavior. The rain equal-average
ensemble preserves 9.35 h WARNING lead with zero pre-rainfall false alerts, while
the stacked ensembles warn later at the fixed threshold. This is an important
result for the paper: warning replay must be evaluated directly, not inferred
from classification metrics alone.

Use:

- `reports/tables/table_15_ensemble_classification_metrics.csv`
- `reports/tables/table_16_ensemble_warning_replay.csv`
- `reports/tables/table_17_ensemble_operating_points.csv`
- `reports/figures/hollin_hill_ensemble_warning_comparison.png`
- `reports/figures/hollin_hill_ensemble_threshold_sensitivity.png`

### 5.7 Summary Figures

### 5.8 External Brienz Rock-Slope DAS Evidence

The Brienz grouped-feature benchmark shows that the external C0-C3 labels are
learnable under leakage-aware splitting:

- SGD log-loss classifier, 5-fold stratified label-group CV balanced accuracy:
  0.941 +/- 0.007
- SGD log-loss classifier, chronological holdout balanced accuracy: 0.915
- ExtraTrees classifier, 5-fold stratified label-group CV balanced accuracy:
  0.934 +/- 0.027

The published Brienz classifier outputs agree strongly with manual labels:

- accuracy: 0.960
- balanced accuracy: 0.890
- macro F1: 0.917
- manual C2 and C3 labels are recovered perfectly by the published classifier

Using C2 with threshold 0.75, the published outputs match 346/350 STA/LTA events
without the notebook's June 15 adjustment. Radar matching is more selective:
with the notebook's June 15 adjustment, radar event recall is 0.403 but DAS
precision is 0.911. Size/noise stratification shows that high-size, lower-noise
radar subsets can reach complete detection. This is useful external evidence for
DAS event classification and detection under favorable conditions, but it is not
yet independent validation of Hollin Hill lead-time performance.

Brienz-to-Hollin transfer gives a more direct representation-learning result.
For the compact CNN, Brienz autoencoder pretraining slightly reduces Hollin Hill
test average precision from 0.609 to 0.556. For the residual CNN, however,
Brienz pretraining increases test average precision from 0.308 to 0.664,
balanced accuracy from 0.489 to 0.690, and F1 from 0.255 to 0.537. In warning
replay, the Brienz-pretrained residual CNN gives 9.60 h fixed-threshold WARNING
lead with zero pre-rainfall false alerts and 9.42 h under WARNING. Its
threshold-selected operating point gives 11.26 h WARNING lead with zero
pre-rainfall false alerts, at the cost of 13.08 h under WARNING.

The residual-CNN transfer gain is replicated across three random seeds. Mean
test average precision increases from 0.371 +/- 0.119 for from-scratch training
to 0.662 +/- 0.041 with Brienz pretraining. Mean balanced accuracy increases
from 0.535 +/- 0.052 to 0.684 +/- 0.027. The mean transfer gains are +0.291 +/-
0.086 for average precision and +0.149 +/- 0.046 for balanced accuracy.

Frozen temporal Brienz transfer strengthens the DAS-only sequential claim. In
the seed-42 frozen-encoder GRU, the Brienz residual encoder increases DAS-only
test average precision from 0.619 to 0.821, balanced accuracy from 0.612 to
0.852, and F1 from 0.426 to 0.774 relative to a random frozen residual encoder.
Fixed-threshold warning replay gives 7.76 h WARNING lead to rupture triggering
with zero pre-rainfall false alerts. The threshold-selected operating point gives
9.18 h WARNING lead with 12.17 h under WARNING. Across seeds 7, 42, and 123,
Brienz frozen temporal transfer increases mean DAS-only test average precision
from 0.680 +/- 0.067 to 0.812 +/- 0.024 and mean balanced accuracy from 0.679
+/- 0.092 to 0.838 +/- 0.015. The mean AP gain is +0.132 +/- 0.063.

Full end-to-end temporal transfer is more nuanced. In the seed-42 DAS-only
residual temporal CNN-GRU, Brienz initialization reduces average precision from
0.666 to 0.274 and balanced accuracy from 0.695 to 0.541, so external
initialization does not universally help sequential DAS-only fine-tuning. In the
rainfall-fused residual temporal CNN-GRU, however, Brienz initialization improves
seed-42 average precision from 0.546 to 0.779, balanced accuracy from 0.612 to
0.725, and Brier score from 0.276 to 0.128. Fixed-threshold warning replay gives
9.35 h WARNING lead with zero pre-rainfall false alerts and 8.42 h under
WARNING, compared with 7.76 h lead and 9.92 h under WARNING for the scratch
rainfall-fused model. The selected operating point gives 9.35 h WARNING lead
with 6.67 h under WARNING. Across seeds 7, 42, and 123, Brienz initialization
improves rainfall-fused residual temporal CNN-GRU average precision from 0.502
+/- 0.040 to 0.820 +/- 0.108 and balanced accuracy from 0.633 +/- 0.036 to
0.773 +/- 0.047. The mean AP gain is +0.317 +/- 0.115.

Use:

- `docs/brienz_feature_baseline_results.md`
- `docs/brienz_published_output_audit.md`
- `docs/brienz_to_hollin_transfer_results.md`
- `docs/brienz_class_semantics_audit.md`
- `reports/metrics/brienz_feature_baseline_summary.json`
- `reports/metrics/brienz_published_output_audit_summary.json`
- `reports/metrics/hollin_hill_brienz_transfer_summary.json`
- `reports/metrics/hollin_hill_brienz_transfer_seed_summary.json`
- `reports/metrics/hollin_hill_brienz_transfer_warning_comparison.csv`
- `reports/metrics/hollin_hill_sequence_frozen_encoder_transfer_seed_summary.json`
- `reports/metrics/hollin_hill_sequence_frozen_encoder_transfer_warning_comparison.csv`
- `reports/metrics/hollin_hill_sequence_brienz_transfer_seed_summary.json`
- `reports/metrics/hollin_hill_sequence_brienz_transfer_warning_comparison.csv`
- `reports/tables/table_18_sequence_frozen_transfer_metrics.csv`
- `reports/tables/table_19_sequence_frozen_transfer_warning_replay.csv`
- `reports/tables/table_20_sequence_frozen_transfer_operating_points.csv`
- `reports/tables/table_21_sequence_frozen_transfer_seed_summary.csv`
- `reports/tables/table_22_sequence_frozen_transfer_seed_deltas.csv`
- `reports/tables/table_23_sequence_end_to_end_transfer_metrics.csv`
- `reports/tables/table_24_sequence_end_to_end_transfer_warning_replay.csv`
- `reports/tables/table_25_sequence_end_to_end_transfer_operating_points.csv`
- `reports/tables/table_26_sequence_end_to_end_transfer_seed_summary.csv`
- `reports/tables/table_27_sequence_end_to_end_transfer_seed_deltas.csv`
- `reports/figures/brienz_feature_baseline_confusion_matrix.png`
- `reports/figures/brienz_published_output_audit_timeline.png`
- `reports/figures/hollin_hill_brienz_transfer_summary.png`
- `reports/figures/hollin_hill_brienz_transfer_seed_summary.png`
- `reports/figures/hollin_hill_sequence_frozen_encoder_transfer_seed_summary.png`
- `reports/figures/hollin_hill_sequence_brienz_transfer_seed_summary.png`

### 5.9 Summary Figures

Publication-summary figures:

- `reports/figures/publication/figure_1_model_classification_summary.png`
- `reports/figures/publication/figure_2_warning_tradeoff_summary.png`
- `reports/figures/publication/figure_3_reproducible_workflow.png`

These figures should anchor the Results section, with detailed supporting plots
used as supplementary material.

## 6. Discussion

The benchmark shows that rainfall context substantially improves retrospective
phase separability for this rainfall-triggered landslide. This is physically
reasonable but scientifically delicate: rainfall history also encodes the
single-event progression used in the phase labels. Therefore, hybrid models are
best interpreted as practical retrospective warning models for Hollin Hill, while
DAS-only models are more conservative evidence for warning-relevant strain-rate
structure.

Temporal sequence learning improves the advanced-AI result by allowing the model
to use short-term slope evolution rather than a single DAS snapshot. The CNN-GRU
result supports a novelty claim around temporal DAS representation learning.
Still, the current validation design is section-held-out, not event-held-out.

The ensemble results emphasize that classification metrics alone are insufficient
for warning research. A model can classify phases perfectly yet produce later or
longer alerts depending on threshold behavior. Warning lead, time under warning,
and false alerts must be reported together.

The Brienz external evidence improves the scientific position of the project by
showing that labeled rock-slope DAS event classes and published detections can be
audited reproducibly on a second public dataset. The Brienz-to-Hollin transfer
experiment further suggests that external rock-slope DAS pretraining can improve
a higher-capacity residual encoder, even though it does not help every model
family. The frozen temporal transfer experiment adds a sequential ablation:
Brienz residual embeddings improve DAS-only GRU warning models over random
frozen residual embeddings across three seeds. Full end-to-end transfer adds a
second nuance: Brienz initialization improves the rainfall-fused residual
temporal CNN-GRU across three seeds, but hurts the seed-42 DAS-only end-to-end
temporal run. This model-dependent result is scientifically more credible than a
blanket positive claim. The key nuance is that Brienz currently supports
external event-classification, detection-audit, and representation-transfer
claims, while Hollin Hill supports the retrospective early-warning lead-time
benchmark.

## 7. Limitations

- Single landslide event.
- Section-held-out validation, not independent event-held-out validation.
- Approximate literature-derived phase intervals.
- Rainfall features strongly encode the single-event progression.
- No operational stakeholder threshold calibration.
- No demonstrated transfer to Himalayan or Nepalese slopes.
- External Brienz rock-slope DAS evidence is integrated, but it is not yet a
  direct independent validation of Hollin Hill warning lead time.
- Brienz C0-C3 class semantics still require confirmation from the source paper,
  metadata, or authors' documentation.
- Brienz-to-Hollin transfer has been replicated for the residual single-window
  CNN, for a frozen-encoder temporal GRU, and for the rainfall-fused
  end-to-end residual temporal CNN-GRU. The DAS-only end-to-end temporal run is
  negative in seed 42 and must be reported as such.

## 8. Conclusion

We present a reproducible real-data benchmark for retrospective DAS landslide
early-warning simulation at Hollin Hill. Transparent DAS + rainfall gating
provides a strong interpretable baseline. Classical ML, CNN, temporal CNN-GRU,
and ensemble models improve retrospective warning lead under zero pre-rainfall
false-alert constraints, with the strongest deep result coming from a hybrid
temporal sequence model. The benchmark demonstrates the value of combining DAS
strain-rate tensors, temporal evolution, rainfall context, and warning-specific
evaluation. It also shows why future progress requires independent landslide
events and careful operational calibration before claims of deployed early
warning capability.

The integrated Brienz benchmark and audit move the study toward a multi-dataset
research contribution by adding external labeled rock-slope DAS evidence and a
replicated leakage-free Brienz-to-Hollin residual-CNN transfer experiment. The
frozen temporal transfer ablation further shows that Brienz self-supervised DAS
embeddings improve DAS-only sequence learning, while end-to-end transfer improves
the rainfall-fused residual temporal CNN-GRU across three seeds. The next step
toward top-tier journal readiness is confirmation of Brienz class semantics and
stronger citation grounding.

## Data and Code Availability

The source Hollin Hill DAS dataset is public on Zenodo. The reference scientific
article is published in Nature Communications. This repository contains scripts
to regenerate processed data, features, model outputs, warning metrics, figures,
tables, and the benchmark manifest.

## References To Complete Before Submission

1. Ouellet, S. M. et al. Previously hidden landslide processes revealed using
   distributed acoustic sensing with nanostrain-rate sensitivity. Nature
   Communications 15, 6239 (2024).
2. Zenodo record 8356348, Hollin Hill DAS dataset.
3. Add references on landslide early warning, fiber-optic sensing, DAS
   seismology, low-frequency DAS, and ML calibration before submission.
