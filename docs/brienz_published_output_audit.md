# Brienz Published Output Audit

Status date: 2026-07-04

## Purpose

This audit checks the downloaded Brienz EnviDat published classifier outputs
against the manual labels, radar event catalog, STA/LTA detection table, and
noise-RMS products. It supports the external rock-slope DAS evidence track, but
it is not direct validation of Hollin Hill warning lead time.

## Inputs

- published classes:
  `data/raw/albula_rhonegletscher/data/output/classification_results/result_class.npy`
- published probabilities:
  `data/raw/albula_rhonegletscher/data/output/classification_results/result_prob.npy`
- labels:
  `data/raw/albula_rhonegletscher/data/output/labels/labels.csv`
- radar detections:
  `data/raw/albula_rhonegletscher/data/input/radar/rocyx_brinzauls_611_247_20230516_20230629.csv`
- STA/LTA detections:
  `data/raw/albula_rhonegletscher/data/output/classification_results/stalta_detection.csv`
- RMS noise:
  `data/raw/albula_rhonegletscher/data/output/noise_rms_level/`

Script:

- `scripts/audit_brienz_published_outputs.py`

Outputs:

- `reports/metrics/brienz_published_output_audit_summary.json`
- `reports/metrics/brienz_published_output_audit_thresholds.csv`
- `reports/metrics/brienz_published_label_prediction_audit.csv`
- `reports/metrics/brienz_published_detection_size_noise_grid.csv`
- `reports/figures/brienz_published_output_audit_timeline.png`

## Time Grid

The downloaded notebook defines the published classification timeline as:

- start: `2023-05-16 12:50:00`
- end: `2023-06-30 04:36:51.520000`
- stride: `20.48 s`
- predictions: `188,400`

The notebook treats class C2 as the DAS detection class for radar matching and
uses thresholds near `0.70-0.75`.

Published class counts:

- C0: `144,697`
- C1: `35,218`
- C2: `1,375`
- C3: `7,110`

## Label Agreement

Published predictions against the 1,491 manual label rows:

- accuracy: `0.960`
- balanced accuracy: `0.890`
- macro F1: `0.917`

Confusion matrix, rows=true labels and columns=published predictions:

| True / Pred | C0 | C1 | C2 | C3 |
| --- | ---: | ---: | ---: | ---: |
| C0 | `785` | `0` | `0` | `7` |
| C1 | `50` | `70` | `1` | `2` |
| C2 | `0` | `0` | `384` | `0` |
| C3 | `0` | `0` | `0` | `192` |

Interpretation:

- Manual C2 and C3 labels are recovered perfectly by the published classifier.
- Most disagreement is C1 predicted as C0.
- This supports using C2 as the high-confidence DAS detection class, while still
  retaining C0-C3 as dataset-native class names until semantics are confirmed.

## Radar Matching

Using class C2 with threshold `0.75` and ±60 s event tolerance:

- radar events in timeline: `727`
- DAS detections: `960`
- radar event detection rate without June 15 notebook adjustment: `0.363`
- DAS precision without June 15 notebook adjustment: `0.748`
- radar event detection rate with June 15 notebook adjustment: `0.403`
- DAS precision with June 15 notebook adjustment: `0.911`
- F1-like score with June 15 adjustment: `0.771`

The June 15 adjustment follows the downloaded notebook convention that detections
on 2023-06-15 are treated as matches.

## STA/LTA Matching

Using class C2 with threshold `0.75` and no June 15 adjustment:

- STA/LTA events: `350`
- matched events: `346`
- event detection rate: `0.989`
- DAS precision: `0.882`
- F1-like score: `0.935`

Interpretation:

- C2 predictions almost fully reproduce the published STA/LTA event table.
- Radar recall is lower because the radar catalog includes many events that are
  not high-confidence C2 DAS detections.

## Size and Noise Dependence

The size/noise grid reproduces the notebook logic: average RMS across downloaded
channels, resample to 30 minutes, use the 2-4 Hz band, and evaluate radar
detection rate across event-size thresholds and noise quantiles.

Several high-size, lower-noise subsets reach `1.0` detection rate, for example:

- noise quantile `0.6`, size threshold `3.5`: `49/49`
- noise quantile `0.6`, size threshold `3.7`: `21/21`
- noise quantile `0.5`, size threshold `3.8`: `12/12`

This is a strong scientific nuance: the DAS classifier is not a blanket detector
for every radar event, but it is highly effective for larger events under
favorable noise conditions.

## Paper Implication

The Brienz package strengthens the project in three ways:

1. It adds a second public rock-slope DAS dataset with labels and published
   outputs.
2. It demonstrates that the feature/classification workflow is learnable under
   leakage-aware grouping and chronological holdout.
3. It gives an external detection audit against radar and STA/LTA products.

It does not yet prove that Hollin Hill warning lead time generalizes. The next
scientific step is Brienz-to-Hollin representation transfer or a carefully
separate external event-classification section.
