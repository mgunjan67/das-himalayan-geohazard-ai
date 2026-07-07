# Final Project Completion Report

Status date: 2026-07-04

## What Is Complete

The project is complete as a reproducible research benchmark package for a
landslide-focused first paper.

Completed technical scope:

- real Hollin Hill DAS/rainfall/ShapeArray processing,
- accepted approximate phase labels with review documentation,
- transparent DAS plus rainfall warning baseline,
- classical ML baselines,
- CNN and residual CNN models on real DAS waterfall tensors,
- temporal CNN-GRU sequence models,
- ensemble models,
- warning replay and threshold sensitivity,
- rainfall-only and event-clock leakage controls,
- label-timing uncertainty and phase-refinement audit,
- Brienz external event-classification audit,
- Brienz-to-Hollin representation-transfer experiments,
- CUDA/GPU end-to-end temporal transfer runs,
- tables 1-27,
- leakage-control tables 28-29,
- publication figures 1-5,
- final journal-facing manuscript,
- final journal-facing DOCX manuscript,
- title/declaration page, cover letter, highlights, and package index,
- reviewer-risk register,
- reference checklist and seed bibliography,
- reproducibility command manifest,
- release readiness checklist,
- environment lock and citation metadata.

## Strongest Defensible Result

The strongest paper claim is:

> Public DAS landslide data can support a reproducible retrospective
> early-warning benchmark, and external rock-slope DAS pretraining can improve
> selected Hollin Hill representation-learning models when evaluated with
> warning-specific metrics and explicit claim boundaries.

Headline numbers:

- rainfall-only control: balanced accuracy `0.995`, average precision `0.998`,
  `9.35 h` WARNING lead, zero pre-rainfall false alerts,
- transparent DAS plus rainfall baseline: `3.58 h` WARNING lead with zero
  pre-rainfall false alerts,
- hybrid temporal CNN-GRU plus rainfall: balanced accuracy `0.934`, ROC-AUC
  `0.994`, average precision `0.982`, `9.35 h` WARNING lead, zero pre-rainfall
  false alerts,
- rain equal-average ensemble: balanced accuracy `0.986`, average precision
  `0.994`, `9.35 h` WARNING lead, zero pre-rainfall false alerts,
- Brienz frozen temporal transfer: AP `0.812 +/- 0.024` versus
  `0.680 +/- 0.067` for random frozen embeddings,
- Brienz rainfall-fused end-to-end temporal transfer: AP `0.820 +/- 0.108`
  versus `0.502 +/- 0.040` for scratch.

## Not Yet Claimable

The project should not claim:

- operational landslide early-warning readiness,
- validated Himalayan/Nepal transfer,
- earthquake, flood, or glacier warning performance,
- independent external validation of Hollin Hill lead time,
- physical names for Brienz C0-C3 labels,
- universally positive transfer learning.

## Remaining External Blockers

These cannot be fully solved by code alone:

1. Target journal selection and reference style.
2. Domain-expert review of phase anchors and interpretation.
3. Final Brienz GRL paper citation or author-provided C0-C3 class dictionary.
4. Supervisor/collaborator decision on whether the main framing is geoscience
   sensing, AI representation learning, or early-warning methodology.

## Current Rating

As a reproducible project package: `9.5/10`.

As a top-journal submission package today: `7.5-8/10` if framed as a
leakage-aware retrospective benchmark and cross-site DAS representation-learning
study. It is not a `9/10` operational early-warning paper because independent
multi-event validation is still missing and rainfall-only controls explain much
of the single-event warning performance.

The technical package is strong and substantially more honest after the leakage
controls. The remaining gap is scientific validation beyond one event:
author/supervisor review, target journal style, independent event/site data if
available, and any future Brienz paper/class-semantics update if that
information becomes available.
