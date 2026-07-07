# Hollin Hill Phase Label Refinement Audit

This audit compares the currently accepted approximate phase anchors with data-driven candidate times from rainfall, DAS-risk, DAS-feature, and SAA evidence. It does not automatically replace `configs/hollin_hill_event_phases.yaml`.

## Scope Decision

The first manuscript is now locked as a Hollin Hill landslide-focused paper. Earthquake, flood, glacier, and broader multi-hazard claims remain future work.

## Current Accepted Anchors

- `rainfall_start`: `2021-01-13T12:00:00` - Start of reported rainfall period.
- `approximate_head_scarp_onset`: `2021-01-13T20:00:00` - Approximate head-scarp strain onset after about 8 hours of rainfall.
- `rupture_zone_triggering`: `2021-01-14T03:00:00` - Approximate triggering of rupture zone.
- `peak_rupture_zone_strain_rate`: `2021-01-14T12:00:00` - Reported time of minimum strain-rate at the rupture zone.

## Candidate Boundary Evidence

| candidate | target event | candidate time | accepted time | offset h | confidence |
| --- | --- | --- | --- | ---: | --- |
| `first_persistent_watch_state` | `approximate_head_scarp_onset` | `2021-01-13T15:59:09` | `2021-01-13T20:00:00` | -4.01 | medium |
| `saa_eastern_10pct_since_rain` | `approximate_head_scarp_onset` | `2021-01-13T17:30:09` | `2021-01-13T20:00:00` | -2.50 | low |
| `p95_abs_rolling_q95_exceedance` | `approximate_head_scarp_onset` | `2021-01-14T02:40:09` | `2021-01-13T20:00:00` | +6.67 | medium |
| `risk_rolling_q95_exceedance` | `approximate_head_scarp_onset` | `2021-01-14T03:20:39` | `2021-01-13T20:00:00` | +7.34 | medium |
| `peak_saa_eastern_velocity` | `peak_rupture_zone_strain_rate` | `2021-01-14T11:30:09` | `2021-01-14T12:00:00` | -0.50 | low |
| `peak_baseline_risk_active_window` | `peak_rupture_zone_strain_rate` | `2021-01-14T12:04:09` | `2021-01-14T12:00:00` | +0.07 | medium |
| `observed_rainfall_onset` | `rainfall_start` | `2021-01-13T12:00:09` | `2021-01-13T12:00:00` | +0.00 | high |
| `rain_6h_gate_0p5mm` | `rainfall_start` | `2021-01-13T13:30:09` | `2021-01-13T12:00:00` | +1.50 | high |
| `first_persistent_warning_state` | `rupture_zone_triggering` | `2021-01-13T23:23:09` | `2021-01-14T03:00:00` | -3.61 | medium |
| `saa_eastern_25pct_since_rain` | `rupture_zone_triggering` | `2021-01-14T11:30:09` | `2021-01-14T03:00:00` | +8.50 | low |

## Interpretation

- Negative offsets mean the data-driven candidate appears before the accepted event anchor.
- Positive offsets mean the candidate appears after the accepted event anchor.
- Early DAS-warning candidates should be interpreted as warning evidence, not automatic physical rupture-time relabeling.
- SAA candidates are lower confidence because SAA sampling is coarser than DAS and the metric is a displacement milestone, not a direct strain-rate front label.

## Recommended Label Action

Keep the current accepted labels for the benchmark until the original `hhdas` notebook figures are reproduced side by side with this audit. For the manuscript, cite this audit as evidence that labels were stress-tested rather than silently assumed.

Figure: `reports/figures/hollin_hill_phase_label_refinement_audit.png`

## Reference Notebook Status

The public reference repository currently lists `01_LF-DAS_processing.ipynb` and `02_LF-DAS_analysis.ipynb`. The next manual/external step is to reproduce the sequence figures from those notebooks and compare their annotated intervals against the candidates in this audit.
