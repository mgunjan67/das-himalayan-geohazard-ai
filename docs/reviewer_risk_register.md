# Reviewer Risk Register

Status date: 2026-07-04

## Purpose

This document lists the strongest likely reviewer objections and the current
response strategy. It is intentionally conservative. A top-tier paper is not
made by hiding weaknesses; it is made by bounding them before reviewers do.

## Highest-Risk Issues

### 1. Single-Event Validation

Risk: The Hollin Hill warning results come from one rainfall-triggered landslide
episode. A reviewer may reject operational generalization claims.

Current mitigation:

- The manuscript frames results as retrospective benchmark simulations.
- The split is section-held-out, not random-window.
- The limitations explicitly state that this is not event-held-out validation.

Remaining action:

- Keep every lead-time claim tied to "Hollin Hill retrospective replay".
- Do not claim operational deployment or Himalayan generalization.

### 2. Rainfall Leakage Through Event Progression

Risk: Rainfall features may encode the event timeline and inflate
classification performance.

Current mitigation:

- DAS-only and DAS + rainfall results are reported separately.
- DAS-only models are discussed as the stricter strain-rate-only evidence.
- Rainfall-only, event-clock-only, and rainfall plus event-clock controls are
  implemented in `scripts/train_hollin_hill_leakage_controls.py`.
- The rainfall-only control reaches AP `0.998` and reproduces the `9.35 h`
  WARNING lead on the held-out section; this is now reported in the abstract,
  results, discussion, and generated tables.
- Rainfall-fused models are framed as storm-chronology-sensitive retrospective
  upper bounds, not proof of DAS-only prediction.

Remaining action:

- Keep rainfall-only controls in the main text or main tables. Do not move this
  result to hidden supplementary material.

### 3. Approximate Phase Labels

Risk: Labels are literature-derived intervals, not dense expert annotations.

Current mitigation:

- Phase-label review document exists.
- Label-refinement audit exists.
- Label-timing uncertainty outputs exist.

Remaining action:

- If possible, reproduce or manually review the original Hollin Hill sequence
  figures side by side with accepted labels.

### 4. Brienz C0-C3 Class Semantics

Risk: Renaming C0-C3 without source support would be a serious interpretive
error.

Current mitigation:

- `docs/brienz_class_semantics_audit.md` documents that C0-C3 names are not
  locally defined.
- Manuscript keeps C0-C3 notation.
- C2 is described only operationally as the DAS detection stream used in the
  downloaded notebook.

Remaining action:

- Confirm class dictionary from the final GRL paper, supplementary files, or
  author documentation before physical naming.

### 5. Transfer Learning Overclaim

Risk: Brienz transfer is not uniformly positive.

Current mitigation:

- The paper reports the negative DAS-only end-to-end temporal result.
- Transfer claim is explicitly model-dependent.
- Three transfer modes are separated: single-window fine-tuning, frozen temporal
  transfer, and full end-to-end temporal transfer.

Remaining action:

- Keep the headline claim precise: Brienz helps residual CNNs, frozen DAS-only
  temporal embeddings, and rainfall-fused end-to-end temporal CNN-GRU; it does
  not universally help all architectures.

### 6. Warning Metrics Versus Classification Metrics

Risk: A reviewer may object that high classification does not equal early
warning.

Current mitigation:

- Every model family has warning replay.
- Threshold sensitivity and operating points are reported.
- Time under warning and pre-rainfall false alerts are reported.

Remaining action:

- In final figures, make warning tradeoff more prominent than raw accuracy.

### 7. Ensemble Perfection

Risk: Perfect stacked-ensemble classification can look suspicious or overfit.

Current mitigation:

- Ensemble results are explicitly labeled as single-event retrospective evidence.
- The manuscript states that perfect classification is not the best warning
  behavior.

Remaining action:

- Consider moving stacked-perfect ensemble to supplementary material if target
  journal is geoscience-heavy rather than ML-heavy.

### 8. Reproducibility And Environment

Risk: Reviewers may ask whether outputs are reproducible after CUDA/PyTorch
changes.

Current mitigation:

- Tests pass.
- Scripts regenerate tables and figures.
- CUDA environment was verified.

Remaining action:

- Freeze environment files after final dependency state.
- Add a reproducibility manifest listing exact commands and expected outputs.

## Current Best Claim

Safe headline claim:

> We provide a reproducible retrospective DAS landslide early-warning benchmark
> and show that temporal DAS models, rainfall fusion, and external rock-slope DAS
> representation learning can improve held-out-section warning simulations at
> Hollin Hill, while all lead-time claims remain single-event retrospective and
> require independent event validation before operational use.

Unsafe claim:

> We built a general landslide early-warning system.

## Target-Journal Positioning

Best-fit framing:

- natural-hazards monitoring,
- geophysical sensing,
- DAS signal processing,
- reproducible benchmark,
- cross-site representation learning.

Riskier framing:

- broad AI prediction system,
- operational early warning,
- Himalayan multi-hazard forecasting.

## Before Submission

Must do:

- complete reference list,
- confirm Brienz class semantics or keep C0-C3 caveat,
- choose main versus supplementary figures,
- write publication-grade captions,
- freeze reproducibility environment,
- final human review of scientific tone.

Optional but valuable:

- domain-expert saliency review,
- additional public landslide DAS dataset if available,
- event-level validation if another labeled event is obtained.
