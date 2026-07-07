# Brienz Feature Baseline Results

Status date: 2026-07-04

## Purpose

This note records the first supervised benchmark on the downloaded Brienz
EnviDat rock-slope DAS output package. It is external event-classification and
representation-learning evidence. It is not direct validation of Hollin Hill
early-warning lead time.

## Data

Inputs:

- labels: `data/raw/albula_rhonegletscher/data/output/labels/labels.csv`
- labeled features:
  `data/raw/albula_rhonegletscher/data/output/labels/labelled_features_15views.npz`

The labeled feature package contains `22,365` feature rows with `14,336`
features. These are `15` views for each of `1,491` manual label rows. To avoid
view leakage, the benchmark averages the 15 views per manual label before any
split. The resulting benchmark matrix is `1,491 x 14,336`.

Class labels are retained as C0-C3 until the source paper or metadata defines
their physical meaning.

Class counts:

- C0: `792`
- C1: `123`
- C2: `384`
- C3: `192`

## Protocols

Script:

- `scripts/train_brienz_feature_baseline.py`

Outputs:

- `reports/metrics/brienz_feature_baseline_metrics.csv`
- `reports/metrics/brienz_feature_baseline_predictions.csv`
- `reports/metrics/brienz_feature_baseline_summary.json`
- `reports/figures/brienz_feature_baseline_confusion_matrix.png`
- `models/checkpoints/brienz_feature_baseline/sgd_log_loss_all_label_groups.joblib`

Evaluation protocols:

- `stratified_label_cv`: 5-fold stratified cross-validation over manual label
  groups after view aggregation.
- `temporal_holdout`: first 70% of manual labels by time for training, last 30%
  for testing.

Models:

- `sgd_log_loss`: standardized elastic-net SGD logistic classifier with balanced
  class weights.
- `extra_trees`: balanced ExtraTrees classifier.

## Results

5-fold stratified label-group CV:

| Model | Balanced accuracy | Macro F1 | Weighted F1 | Log loss |
| --- | ---: | ---: | ---: | ---: |
| SGD log-loss | `0.941 +/- 0.007` | `0.928 +/- 0.012` | `0.953 +/- 0.008` | `0.326 +/- 0.137` |
| ExtraTrees | `0.934 +/- 0.027` | `0.939 +/- 0.015` | `0.961 +/- 0.009` | `0.159 +/- 0.019` |

Temporal holdout:

| Model | Accuracy | Balanced accuracy | Macro F1 | Weighted F1 | Log loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| SGD log-loss | `0.937` | `0.915` | `0.904` | `0.940` | `0.616` |
| ExtraTrees | `0.942` | `0.837` | `0.877` | `0.940` | `0.220` |

Interpretation:

- Brienz labels are learnable with strong grouped-feature performance.
- The SGD classifier gives the best balanced accuracy, including temporal
  holdout balanced accuracy.
- ExtraTrees gives better log loss, suggesting better probability calibration on
  this initial run.
- Because the four classes are still dataset-native C0-C3, these results should
  be reported as Brienz event-classification results, not yet as named physical
  landslide-process detection.

## Next Steps

1. Confirm C0-C3 class semantics from the EnviDat paper, metadata, or authors'
   documentation.
2. Audit published `result_class.npy` and `result_prob.npy` against
   `stalta_detection.csv`, radar detections, and noise-RMS channels.
3. Add a Brienz-to-Hollin transfer test:
   - pretrain or fit representation on Brienz,
   - fine-tune/evaluate on Hollin Hill warning phases,
   - compare against Hollin-only CNN-GRU and residual CNN baselines.
4. Keep Brienz event-classification results in a separate manuscript section
   unless a comparable early-warning target is defined.
