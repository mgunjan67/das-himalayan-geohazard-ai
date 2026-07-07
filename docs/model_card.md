# Model Card

## Intended Use

Research prototyping and retrospective benchmarking for DAS-based landslide
event classification, representation learning, and warning replay.

## Not Intended For

Operational public warning without local validation, calibration, redundancy,
and institutional review.

## Data

Paper-facing results use real public Hollin Hill landslide DAS, rainfall, and
ShapeArray data plus Brienz external DAS data for event-classification audit and
representation transfer. Synthetic data is retained only for software smoke
testing and is not a scientific result.

Data access and claim boundaries are documented in:

- `docs/data_access_notes.md`
- `docs/brienz_envidat_data_card.md`
- `docs/brienz_class_semantics_audit.md`

## Metrics

Classification reports include balanced accuracy, precision, recall, F1,
ROC-AUC, average precision, Brier score, and confusion matrices. Warning
evaluation reports alert counts, pre-rainfall false alerts, WATCH/WARNING lead
time, time under warning, threshold sensitivity, and selected operating points.

Current strongest warning result:

- hybrid temporal CNN-GRU plus rainfall: balanced accuracy `0.934`, ROC-AUC
  `0.994`, average precision `0.982`, zero pre-rainfall false alerts, and
  `9.35 h` WARNING lead in retrospective Hollin Hill replay.

## Risks

Data leakage, domain shift, seasonal drift, cable coupling changes, class
imbalance, incomplete labels, rainfall/event-stage confounding, and overclaiming
single-event retrospective results as operational prediction.

The reviewer-facing risk register is:

- `docs/reviewer_risk_register.md`
