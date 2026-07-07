# Strict Reviewer Revision Response

Status date: 2026-07-04

## Reviewer Verdict Addressed

The attached strict review rated the prior package around `5.2/10` for a
high-quality journal because the paper risked overclaiming single-event
retrospective performance as early-warning prediction.

## What Was Changed

1. Added rainfall/event-clock controls.

- Script: `scripts/train_hollin_hill_leakage_controls.py`
- Tables:
  - `reports/tables/table_28_leakage_control_classification_metrics.csv`
  - `reports/tables/table_29_leakage_control_warning_replay.csv`

2. Reframed the final manuscript.

- Source: `docs/manuscript_final_hollin_hill_landslide_das.md`
- The abstract, methods, results, discussion, limitations, and conclusion now
  state that rainfall-fused AI results are storm-chronology-sensitive
  retrospective upper bounds, not proof of DAS-only prediction.

3. Updated the submission package.

- Cover letter and highlights now include the rainfall-only control caveat.
- Reviewer-risk register now treats rainfall leakage as a measured result.
- Reproducibility manifest and full benchmark runner now include the leakage
  control script.
- Overleaf package builder now includes CSV tables and
  `supplementary_tables.tex`.

## Key New Result

The rainfall-only logistic control reaches held-out-section balanced accuracy
`0.995`, average precision `0.998`, and a selected replay with `9.35 h` WARNING
lead and zero pre-rainfall false alerts.

This is scientifically decisive: the paper cannot honestly claim that the
rainfall-fused temporal CNN-GRU result proves DAS-only prediction.

## Revised Claim

Safe claim:

> This is a leakage-aware retrospective DAS landslide-warning benchmark with
> bounded evidence for DAS representation learning and Brienz-to-Hollin transfer.

Unsafe claim:

> This is an operational landslide early-warning system.

## Current Honest Status

The project is now stronger and more defensible than before because it exposes
the main confound directly. For a high-quality journal, the best path is to
submit as a benchmark/methods and representation-learning paper, not as a fully
validated operational warning paper. Without independent multi-event validation,
the honest current rating is approximately `7.5-8/10`, not `10/10`.
