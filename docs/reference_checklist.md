# Reference Checklist

Status date: 2026-07-04

## Purpose

This checklist tracks the reference families needed before journal submission.
The journal-facing draft now includes a seed bibliography covering the primary
datasets, DAS fundamentals, landslide early warning, rainfall thresholds,
classification metrics, calibration, residual networks, GRUs, and transfer
learning. The remaining work is target-journal formatting, software citations if
required, and final Brienz paper details.

## Primary Data And Study References

Must include:

- Ouellet et al. (2024), Hollin Hill DAS Nature Communications paper.
- Hollin Hill Zenodo record 8356348.
- Kang et al., Distributed Acoustic Sensing Brienz, EnviDat DOI
  `10.16904/envidat.541`.
- Brienz GRL paper or accepted/preprint version, once final citation details are
  available.

Status:

- Hollin Hill Nature article: identified.
- Hollin Hill Zenodo record: identified.
- Brienz EnviDat record: identified.
- Brienz final paper: still needs final bibliographic details.

## DAS Fundamentals

Seed references now included for:

- Rayleigh backscatter and phase-sensitive optical time-domain reflectometry.
- DAS gauge length, channel spacing, and axial strain sensitivity.
- Fiber-optic seismology overview.
- Low-frequency / quasi-static DAS strain monitoring.

Why it matters:

- Reviewers need confidence that the strain/strain-rate interpretation is
  grounded in DAS physics, not only ML performance.

## DAS For Landslides And Slope Monitoring

Need references for:

- distributed fiber optic sensing in slow landslides,
- DAS or fiber-optic monitoring of slope deformation,
- rockfall or rock-slope failure monitoring with DAS,
- comparison with ShapeArray, inclinometer, radar, and remote sensing methods.

Why it matters:

- This positions the paper as a natural-hazards monitoring contribution rather
  than only an AI exercise.

## Landslide Early Warning

Seed references now included for:

- landslide early-warning systems,
- rainfall thresholds,
- alert persistence / false-alarm tradeoffs,
- warning lead time and operational threshold calibration,
- uncertainty in landslide warning labels and event timing.

Why it matters:

- The paper's warning-metric emphasis needs support from early-warning
  literature.

## Machine Learning Evaluation

Seed references now included for:

- imbalanced classification metrics,
- average precision / precision-recall evaluation,
- calibration and Brier score,
- temporal and spatial leakage in environmental ML,
- threshold selection under false-alert constraints.

Why it matters:

- The paper uses AP, ROC-AUC, Brier score, section-held-out splits, and
  warning-specific threshold grids.

## Deep Learning And Transfer Learning

Seed references now included for:

- CNNs for time-frequency or image-like geophysical data,
- GRU/attention sequence models,
- self-supervised learning,
- transfer learning across geophysical sites,
- domain shift in environmental sensing.

Why it matters:

- The Brienz-to-Hollin transfer contribution needs to be framed as
  representation learning under site shift, not just another classifier.

## Citation Hygiene Rules

- Do not cite Brienz C0-C3 class names until a source defines them.
- Do not cite synthetic data as research evidence.
- Cite datasets separately from analysis papers.
- Cite software only where it materially supports reproducibility.
- Prefer primary sources over review summaries for key factual claims.

## Remaining Work

1. Convert the seed bibliography to exact target-journal reference style.
2. Add software citations if required by the journal.
3. Replace the Brienz dataset-only citation with the final GRL paper citation
   if/when it becomes available.
4. Confirm whether the target journal wants numbered citations, author-year
   citations, or BibTeX/EndNote output.
