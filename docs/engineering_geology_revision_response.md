# NHESS Revision Response Matrix

This document maps the strict methodological review to the redesigned article,
code, and generated records in the RC2 submission package.

| Review issue | Resolution in the revision | Primary evidence |
|---|---|---|
| 1. Rainfall partitions reuse the same timestamps | Recast as a descriptive leakage probe; collapse to 844 timestamps; add 6 h blocks with a 30 min purge and explicit overlap counts. | `table_2_hollin_leakage_ladder.csv`, `hollin_block_support.csv` |
| 2. A section split is same-event spatial replay | Add a six-level evaluation hierarchy and restrict Hollin claims to in-event description or same-time phase reconstruction. | Main Sections 3.3, 6.1 |
| 3. DAS-derived labels are circular | Freeze label-provenance classes, use deterministic timing scenarios, and add a separate ShapeArray-derived movement proxy with 2/3/4-MAD sensitivity. | `hollin_label_provenance.csv`, `hollin_shapearray_onset_sensitivity.csv` |
| 4. One global label is copied across spatially different sections | Replace section rows with one slope-level observation per timestamp; aggregate the two largest section scores. | `hollin_causal_replay_timeline.csv` |
| 5. Detection and forecasting targets conflict | Separate new-episode onset latency, pre-onset burden, and fixed 1/3/6/12 h pre-rupture occupancy. A pre-existing episode is never credited as detection. | `table_3_hollin_causal_replay.csv` |
| 6. Linear clock is structurally inadequate | Add cubic splines, a depth-4 tree, 1-nearest-neighbour time, and an exact timestamp oracle. | `table_2_hollin_leakage_ladder.csv` |
| 7. Thresholds were selected on the same event | Make the full 25-setting pre-rain threshold--persistence surface primary; retain q99/q99.5 traces only as illustrative orientation without rupture-time selection. | `hollin_fixed_thresholds.csv`, `hollin_alert_pareto_surface.csv` |
| 8. Windows and seeds are not independent evidence | Report events, storms, unique times, monitored hours, and overlap before windows; use ten paired seeds and call their spread algorithmic variability only. | Table 1, Supplementary Figure S2 |
| 9. Brienz classes/protocol and transfer claims | Correct C0-C3 definitions; use the June 1-14 versus June 15 date protocol; remove transfer claims and compare merged C2 episodes with the partial radar catalog. | Main Sections 3.2, 4.5, 5.4 |
| 10. Square preprocessing distorts physical axes | Add 5 s by 4 m masked tensors in s^-1, common slope orientation, no future interpolation, and physical-versus-square normalization ablations. | Figure 1, Supplementary Figure S1 |
| 11. Model zoo obscures the contribution | Remove the model zoo, ensembles, and cross-site transfer study from the article and supplement; retain their code outside this release candidate. | Main and supplement source audit |
| 12. Related work is too thin | Expand to 72 frozen references spanning DAS geohazards, warning validation, leakage, grouped/time-aware evaluation, event metrics, and interval-censored targets. | `engineering_geology_references.bib` |

## Additional Reporting Corrections

- The site/layout figure is Figure 1 and uses the public OSGB channel coordinates.
- Supplementary figures and tables use explicit S numbering.
- Brienz detections are merged only when separated by less than 60 s and matched
  one-to-one within plus or minus 60 s.
- The June 15 blanket-match adjustment is omitted.
- One Brienz label timestamp at 31 May 23:59:57.120 is excluded by the literal
  June 1 training boundary and is disclosed.
- Confidence language is limited to the observed calendar-day cluster bootstrap;
  Hollin timing ranges are scenario sensitivities, not confidence intervals.

## Strict Review Round 3 Corrections

| Review issue | Resolution in the current release candidate | Primary evidence |
|---|---|---|
| Benchmark provenance could be misattributed to the original Hollin Hill investigators. | Replaced "published benchmark" wording with "derived section-level benchmark constructed within this project"; main text now distinguishes the field study, public dataset, derived benchmark, and retrospective replay. | Main Sections 1 and 3.1 |
| "Pre-specified" language overstated retrospective design status. | Replaced with "fixed for the reported analysis and not selected using rupture timing"; added design-provenance table. | Main Methods; Supplementary Table S3 |
| Pre-rain calibration was reused as background performance. | Split pre-rain record into normalization fit, threshold calibration, and background holdout; background holdout is reported separately. | `hollin_fixed_thresholds.csv`, `hollin_causal_replay_summary.json` |
| Top-two aggregation depended on section availability. | Added timestamp-level valid-section identities, monitoring-support summaries around targets/horizons, and availability sensitivity rows. | `hollin_section_availability.csv`, `hollin_target_monitoring_support.csv`, `hollin_top_two_availability_sensitivity.csv` |
| ShapeArray was treated too strongly as independent rupture truth. | Reframed as a separate ShapeArray-derived movement proxy; clarified sensor-first p90 vector-speed aggregation and 2/3/4-MAD sensitivity. | Methods target ontology; Supplementary Tables S1-S2 |
| DAS anchor intervals were arbitrary. | Kept deterministic +/-60 min intervals explicitly as analyst scenario assumptions, not conservative measured uncertainty; an optional source-author metadata request is included. | Main Methods; `author_outreach_draft.txt` |
| Pre-existing alerts needed separate warning-coverage interpretation. | Main text now separates onset detection from active-at-onset warning coverage and pre-onset burden. | Main Results; `table_3_hollin_causal_replay.csv` |
| Brienz independence and "event-level replication" language overstated target independence. | Reframed as second-dataset triangulation; disclosed radar's role in label development and that 97 radar intervals are not 97 independent mechanisms. | Main Sections 3.2, 6.3, 6.4 |
| Brienz headline depended on matching protocol. | Added 108-row sensitivity over C2 threshold, merge gap, match tolerance, matching mode, and strict versus labelled 15 June day-level sensitivity; report separate catalog-match and episode-confirmation fractions, duration, and unmatched burden without F1. | `brienz_event_matching_sensitivity.csv`, main Brienz table, supplementary sensitivity table |
| Day-cluster uncertainty was fragile. | Added day-by-day counts and leave-one-day-out estimates to the supplement; retained only the paired exposure and event strata in main Figure 5. | `brienz_calendar_day_clusters.csv`, `brienz_leave_one_day_out.csv`, Figure 5 |
| Physical tensors were too prominent. | Demoted physical tensors to supplementary robustness/preprocessing analysis; main contribution list now centers the evaluation audit. | Introduction; Supplementary Section 3 |

## Strict Review Round 4 Corrections

| Review issue | Resolution in RC2 | Primary evidence |
|---|---|---|
| Table 3 collapsed discontinuous rupture timings. | Replaced the latency range with four exhaustive state segments: awaiting a new episode versus episode already active at onset, separately for lower and upper illustrative traces. | Main Table 4; `hollin_interval_state_summary.csv` |
| Horizon occupancy did not distinguish certainty from possibility. | Report point-anchor occupancy, guaranteed minimum, fraction of onset scenarios allowing non-zero occupancy, and maximum for every 1/3/6/12 h horizon. | Main text and supplementary horizon table; `table_3_hollin_causal_replay.csv` |
| The notebook's 896/993 result conflicted with the article's 0.957. | Reconciled the automatic 896 hits with 54 additional manual confirmations: 950/993 = 0.9567, reported as 0.957. Individual manual adjudications are explicitly unavailable, so only the automatic stage is rerun. | `brienz_published_protocol_reconciliation.csv` |
| Brienz episode construction was underspecified. | Freeze 25.6 s support windows, 20.48 s output stride, strict start-gap merging below 60 s, expanded radar support, lexicographic one-to-one assignment, separate support-start and first-window-completion offsets, and five-minute visualization-only aggregation. | `brienz_episode_protocol.json`; Methods |
| Paired leakage mixed sibling exposure with more fitting rows. | Add one fixed class-stratified partition, one evaluation view, and class/row-count-matched 1/5/14-sibling controls; report all 40 paired differences, sample SD/range, class counts, recalls, and confusion matrices. Seeds are algorithmic repetitions only. | Supplement; `brienz_paired_augmentation_differences.csv` |
| The q0.995 threshold was statistically fragile. | Make the complete 25-setting surface primary, label q0.995 illustrative, identify its third/fourth-largest Type-7 interpolation, report exceedance clusters and score-series ESS 14.7 under standard Geyer pairing, and state that pre-rain-fixed does not mean preregistered. | Methods; Supplement threshold section |
| Daily Brienz dependence was not numerically visible. | Add all 16 daily count rows and all 16 leave-one-day-out estimates. | Supplement; `brienz_calendar_day_clusters.csv`, `brienz_leave_one_day_out.csv` |
| The framework needed a reusable contribution. | Add a readable four-column protocol table linking intended claim, valid unit/split, evidence requirements, and report/do-not-claim boundaries. | Main Table 2 |
| Journal fit and archive readiness remained weak. | Retarget RC2 to NHESS using the official Copernicus 7.14 manuscript class and create a frozen local review archive with source, structured outputs, tests, commands, checksums, and compiled PDFs. | `submission/nhess_finite_record_audit_rc2`; release archive |

## Author-Controlled Release Actions

- Local commits/tags, GitHub pushes, archival deposits, and DOI creation are not
  performed by the generation workflow and require explicit author action.
