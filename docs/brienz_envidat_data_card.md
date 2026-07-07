# Brienz EnviDat DAS Data Card

Status date: 2026-07-04

## Important Identity Note

The user-provided URL list was intended for the Albula River / Rhonegletscher DAS
dataset, but the actual URLs and filenames point to:

- `envidat.541`
- `Brienz_20Hz_4m_*.h5`
- config path name: `BRIENZ_20Hz_ALL`

Therefore this repository must currently treat the downloaded data as a Brienz
EnviDat DAS dataset, not as Albula/Rhonegletscher. Do not cite it as
Albula/Rhonegletscher unless separate metadata confirms that relationship.

## Local Location

- URL list: `data/raw/albula_rhonegletscher/envidatS3paths.txt`
- output URL list: `data/raw/albula_rhonegletscher/envidatS3paths_input_output.txt`
- downloaded raw files: `data/raw/albula_rhonegletscher/data/raw_data/20230516/`
- downloaded source files: `data/raw/albula_rhonegletscher/src/`
- downloaded labels and outputs: `data/raw/albula_rhonegletscher/data/output/`
- downloaded radar inputs: `data/raw/albula_rhonegletscher/data/input/radar/`
- download catalog: `data/raw/albula_rhonegletscher/envidat_download_catalog.csv`
- selected output download catalog: `data/raw/albula_rhonegletscher/envidat_selected_catalog.csv`
- processed file catalog: `data/processed/brienz_envidat/file_catalog.csv`
- processed summary: `data/processed/brienz_envidat/brienz_envidat_summary.json`
- processed output catalog: `data/processed/brienz_envidat/output_artifact_catalog.csv`
- processed output summary: `data/processed/brienz_envidat/brienz_output_summary.json`

The storage folder name is historical from the project setup. The inferred data
identity is Brienz.

Confirmed EnviDat metadata:

- title: `Distributed Acoustic Sensing Brienz`
- DOI: `10.16904/envidat.541`
- license: `Creative Commons Zero - No Rights Reserved (CC0 1.0)`
- collection period: `2023-05-16` to `2023-06-30`
- related publication: `Automatic Monitoring of Rock-Slope Failures Using
  Distributed Acoustic Sensing and Semi-Supervised Learning`, submitted to
  Geophysical Research Letters on 2024-06-07
- data size in record: `160 GB`

## Download Summary

- URLs selected: `149`
- HDF5 files: `135`
- total HDF5 size: `1.546 GB`
- sampling rate: `20 Hz`
- channel spacing: `4 m`
- channels per file: `512`
- samples per file: `6000`
- duration per file: `300 s`
- total local time span: about `11.25 h`
- HDF5 datasets:
- `/Traces`: `(6000, 512)` float32
- `/Distance`: `(512, 1)` float64

## Label and Output Summary

A second user-provided path list was downloaded on 2026-07-04 for compact
metadata, labels, radar inputs, published model outputs, and noise-RMS products.
The very large `data/input/input_pixelate/*.h5` files and
`data/output/feature_set/feature_set_p*.npy` arrays were intentionally left for a
later pass.

Downloaded labeled/output assets:

- root metadata: `README.md`, `environment_result.yml`, `main.ipynb`
- labels:
  - `data/output/labels/labels.csv`
  - `data/output/labels/labelled_features_15views.npz`
- classification outputs:
  - `data/output/classification_results/result_class.npy`
  - `data/output/classification_results/result_prob.npy`
  - `data/output/classification_results/stalta_detection.csv`
- trained model artifacts:
  - `data/output/models/csdms_classification_xgb_model.pkl`
  - `data/output/models/csdms_rl_model.ckpt`
- radar inputs and noise-RMS CSV files

Cataloged label statistics:

- manual label rows: `1,491`
- manual label time span: `2023-05-31 23:59:57.120000` to
  `2023-06-19 21:26:56.960000`
- manual label counts: C0=`792`, C1=`123`, C2=`384`, C3=`192`
- labeled feature matrix: `(22,365, 14,336)` float32
- labeled feature counts: C0=`11,880`, C1=`1,845`, C2=`5,760`, C3=`2,880`
- published class predictions: `188,400` time steps
- published class probabilities: `(188,400, 4)` float32
- STA/LTA detection rows: `350`

Class-semantics caveat: the downloaded README, notebook, and source identify the
four categories as C0-C3 but do not define human-readable class names. The
notebook uses class C2 as the DAS detection class for radar comparison, but this
does not establish names for C0-C3. Do not rename those classes as physical
event types until the paper or metadata provides that mapping. See
`docs/brienz_class_semantics_audit.md`.

## Initial Feature Benchmark

The first leakage-aware supervised benchmark is recorded in:

- `scripts/train_brienz_feature_baseline.py`
- `scripts/audit_brienz_published_outputs.py`
- `docs/brienz_feature_baseline_results.md`
- `docs/brienz_published_output_audit.md`
- `docs/brienz_class_semantics_audit.md`
- `reports/metrics/brienz_feature_baseline_metrics.csv`
- `reports/metrics/brienz_feature_baseline_summary.json`
- `reports/metrics/brienz_published_output_audit_summary.json`
- `reports/metrics/brienz_published_output_audit_thresholds.csv`
- `reports/figures/brienz_feature_baseline_confusion_matrix.png`
- `reports/figures/brienz_published_output_audit_timeline.png`

The benchmark averages the 15 feature views per manual label before splitting.
This yields a `1,491 x 14,336` grouped-feature matrix.

Headline results:

- SGD log-loss classifier:
  - 5-fold stratified label-group CV balanced accuracy: `0.941 +/- 0.007`
  - temporal holdout balanced accuracy: `0.915`
- ExtraTrees classifier:
  - 5-fold stratified label-group CV balanced accuracy: `0.934 +/- 0.027`
  - temporal holdout balanced accuracy: `0.837`

These are Brienz C0-C3 event-classification results, not direct Hollin Hill
early-warning lead-time validation.

Published-output audit highlights:

- published classifier vs manual labels:
  - accuracy: `0.960`
  - balanced accuracy: `0.890`
  - macro F1: `0.917`
- C2 threshold `0.75` matches `346/350` STA/LTA events without the notebook's
  June 15 adjustment
- with the notebook's June 15 adjustment, C2 threshold `0.75` gives radar event
  recall `0.403` and DAS precision `0.911`
- high-size, lower-noise radar subsets can reach complete detection

## Brienz-to-Hollin Transfer

Transfer outputs:

- `scripts/make_brienz_raw_tensors.py`
- `scripts/train_hollin_hill_brienz_transfer.py`
- `scripts/prepare_brienz_transfer_warning_predictions.py`
- `docs/brienz_to_hollin_transfer_results.md`
- `data/processed/brienz_envidat/raw_waterfall_tensors_300s.npz`
- `reports/metrics/hollin_hill_brienz_transfer_summary.json`
- `reports/metrics/hollin_hill_brienz_transfer_seed_summary.json`
- `reports/metrics/hollin_hill_brienz_transfer_warning_comparison.csv`
- `reports/metrics/hollin_hill_brienz_transfer_operating_points.csv`
- `reports/figures/hollin_hill_brienz_transfer_summary.png`
- `reports/figures/hollin_hill_brienz_transfer_seed_summary.png`

Transfer protocol:

- pretrain a DAS encoder on `1,080` Brienz raw-DAS 96 x 96 tensors using an
  autoencoder objective
- fine-tune the same DAS-only encoder family on Hollin Hill
- compare against from-scratch training with the same Hollin section split

Headline transfer result:

- compact CNN: Brienz pretraining slightly reduces test average precision
  (`0.609` to `0.556`)
- residual CNN: Brienz pretraining improves test average precision
  (`0.308` to `0.664`) and balanced accuracy (`0.489` to `0.690`)
- across three residual-CNN seeds, Brienz pretraining improves mean test average
  precision from `0.371 +/- 0.119` to `0.662 +/- 0.041`
- threshold-selected residual CNN with Brienz pretraining reaches `11.26 h`
  WARNING lead to the rupture anchor with zero pre-rainfall false alerts, but
  spends `13.08 h` under WARNING

Claim boundary: this supports cross-site DAS representation transfer, not
independent validation of Hollin Hill operational warning performance.

## What This Can Do For The Paper

This dataset can materially improve the paper only if we use it in a scientifically
valid role.

Possible high-value roles:

- external rock-slope DAS event-classification benchmark
- external DAS representation pretraining corpus
- external domain-shift and transfer-learning test
- auxiliary evidence that the project handles a second public landslide/slope DAS
  format with labels and published outputs
- proof that our ingestion and tensor generation pipeline handles a second DAS
  acquisition format

What it cannot do yet:

- it cannot directly validate Hollin Hill early-warning lead times unless we define
  a comparable warning target and event-timing protocol
- it cannot validate Albula/Rhonegletscher glacier/runoff claims because the file
  identity does not match that dataset name
- it cannot make the paper top-tier by itself without class-semantics
  confirmation, strict train/test design, and a transfer protocol that avoids
  leakage

## Remaining Next Steps

1. Confirm C0-C3 class semantics from the source paper, supplementary materials,
   or author documentation.
2. Decide whether to download the very large pixelated input and feature-set
   arrays for deeper Brienz-only replication.
3. Report Brienz event-classification and transfer results separately from
   Hollin Hill warning lead-time claims unless target definitions are made
   comparable.
4. Include both positive and negative Brienz-to-Hollin transfer results so the
   transfer claim remains model-specific and reviewer-defensible.

## Claim Boundary

This is now a promising labeled external rock-slope DAS corpus, and it is likely
more relevant to the landslide-focused paper than the originally intended
Albula/Rhonegletscher dataset. However, until class semantics and a comparable
warning/event protocol are confirmed, it should be described as external
rock-slope DAS event-classification/transfer data, not as independent Hollin Hill
early-warning validation.
