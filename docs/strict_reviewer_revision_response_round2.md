# Strict Reviewer Revision Response, Round 2

Status date: 2026-07-04

## Review Addressed

The second strict review rated the revised paper `6.8 / 10` and identified the
paper as close to a strong specialized-journal submission after cleanup.

## Implemented Fixes

1. Safer title.

- Old: `Cross-Site Distributed Acoustic Sensing Representation Learning for
  Retrospective Landslide Early-Warning Benchmarking`
- New: `A Leakage-Aware Retrospective Benchmark for DAS-Based Landslide Warning
  and Cross-Site Representation Transfer`

2. Figure numbering and main-figure story fixed.

- Main Figure 1: phase evidence and warning anchors.
- Main Figure 2: rainfall/event-clock leakage controls.
- Main Figure 3: warning lead-time versus warning-duration tradeoff.
- Main Figure 4: Brienz transfer summary.
- Workflow and model-zoo classification figures are now supplementary assets.

3. DAS-only CNN-GRU contradiction resolved.

- The manuscript now distinguishes fixed-threshold replay from
  validation-selected operating points.
- Fixed threshold: DAS-only CNN-GRU does not reach WARNING before rupture.
- Validation-selected operating point: DAS-only CNN-GRU gives `6.01 h` WARNING
  lead with `5.17 h` under WARNING.

4. Methods detail expanded.

- Added robust DAS tensor scaling and clipping details.
- Added rainfall standardization rule using training sections only.
- Added fixed-threshold versus validation-selected replay protocol.
- Added architecture/hyperparameter table.
- Added phase-anchor timestamp table.
- Added section/class count table.

5. Warning robustness added.

- Added label-timing and threshold-grid robustness table.
- Clarified these are sensitivity intervals, not independent multi-event
  confidence intervals.

6. Code availability wording fixed.

- Removed language implying a public repository URL already exists.
- The manuscript now says a public URL or archival DOI should be added before
  journal submission.

## Remaining Ceiling

The paper remains capped by single-event retrospective validation. The revised
version is best positioned as a leakage-aware benchmark and representation
transfer paper, not as an operational early-warning validation paper.
