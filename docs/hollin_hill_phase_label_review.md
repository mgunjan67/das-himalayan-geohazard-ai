# Hollin Hill Phase Label Evidence Review

This file is an inspection checklist for refining `configs/hollin_hill_event_phases.yaml`.
The current phase labels are approximate literature-derived labels. Use the generated figures
to decide whether each boundary should be kept, shifted, split, or merged.

## Review Status

- status: `accepted_for_current_benchmark`
- reviewed_by: `project_owner`
- reviewed_on: `2026-07-02`
- note: Phase-evidence figures in reports/figures/hollin_hill_phase_evidence were reviewed and the current approximate phase boundaries were accepted for the current retrospective warning benchmark. These labels remain approximate literature-derived labels and should be described that way in publication.

## Current Anchors

- `rainfall_start`: `2021-01-13T12:00:00` - Start of reported rainfall period.
- `approximate_head_scarp_onset`: `2021-01-13T20:00:00` - Approximate head-scarp strain onset after about 8 hours of rainfall.
- `rupture_zone_triggering`: `2021-01-14T03:00:00` - Approximate triggering of rupture zone.
- `peak_rupture_zone_strain_rate`: `2021-01-14T12:00:00` - Reported time of minimum strain-rate at the rupture zone.

## Phase Summary

- `background`: `2021-01-12T11:38:10` to `2021-01-13T12:00:00`, risk max `5.69`, rain 6h max `0.00`, SAA east max `0.31`
- `rainfall_loading`: `2021-01-13T12:00:00` to `2021-01-13T20:00:00`, risk max `5.61`, rain 6h max `2.11`, SAA east max `0.30`
- `head_scarp_initiation`: `2021-01-13T20:00:00` to `2021-01-14T03:00:00`, risk max `4.36`, rain 6h max `5.14`, SAA east max `0.28`
- `rupture_triggering`: `2021-01-14T03:00:00` to `2021-01-14T12:00:00`, risk max `6.35`, rain 6h max `9.60`, SAA east max `0.51`
- `retrogression_and_peak_deformation`: `2021-01-14T12:00:00` to `2021-01-14T15:00:00`, risk max `6.72`, rain 6h max `9.96`, SAA east max `0.78`
- `post_peak_stabilization`: `2021-01-14T15:00:00` to `2021-01-15T14:39:59`, risk max `5.68`, rain 6h max `7.26`, SAA east max `1.12`

## Figures To Inspect

- `reports/figures/hollin_hill_phase_evidence/background.png`
- `reports/figures/hollin_hill_phase_evidence/rainfall_loading.png`
- `reports/figures/hollin_hill_phase_evidence/head_scarp_initiation.png`
- `reports/figures/hollin_hill_phase_evidence/rupture_triggering.png`
- `reports/figures/hollin_hill_phase_evidence/retrogression_and_peak_deformation.png`
- `reports/figures/hollin_hill_phase_evidence/post_peak_stabilization.png`

## Decisions Needed

- Does `rainfall_loading` end at the first sustained DAS/SAA change, or should it extend later?
- Does `head_scarp_initiation` need a narrower onset interval?
- Does `rupture_triggering` begin at the first strong DAS risk rise or at the literature anchor?
- Should `retrogression_and_peak_deformation` extend beyond 15:00 based on SAA/DAS evidence?
- Which phases should be positive labels for ML: early deformation only, active movement only, or both?
