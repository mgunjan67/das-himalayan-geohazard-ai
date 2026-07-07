# No-Compromise Research Roadmap

Status date: 2026-07-04

## North Star

Build a defensible, publication-quality DAS early-warning benchmark for geohazards.
The first manuscript is now formally scoped to the strongest real-data case we
currently have: Hollin Hill landslide DAS. The broader project vision can remain
multi-hazard, but the first high-quality paper will not claim validated earthquake,
flood, or glacier warning performance.

## Scope Decision

Decision date: 2026-07-03

The first paper will be landslide-focused only. Earthquake, flood, glacier, and
general multi-hazard DAS prediction are future workstreams after the Hollin Hill
landslide benchmark is defensible enough for submission.

No compromise means:

- real public data first, synthetic data only for software tests
- transparent baselines before complex models
- lead time reported together with time under warning and false-alert burden
- approximate labels described honestly
- reproducible scripts that regenerate every figure, table, and metric
- claims limited to the validation design actually performed

## Completed Phases

### Phase 0: Software Smoke Test

Status: done.

Synthetic mini-DAS data was used only to prove that ingestion, windowing, feature
extraction, model training, and alert replay work end to end. This is not research
evidence and should not appear as a scientific result.

### Phase 1: Real Hollin Hill Data Integration

Status: done.

The public Hollin Hill Zenodo data are downloaded locally, including six DAS
strain-rate NetCDF files, six strain NetCDF files, rainfall, SAA movement, and
coordinate metadata.

Key outputs:

- `data/processed/hollin_hill/section_summary.csv`
- `data/processed/hollin_hill/rainfall_timeseries.csv`
- `data/processed/hollin_hill/saa_movement_timeseries.csv`
- `data/processed/hollin_hill/window_features_60s.csv`
- `data/processed/hollin_hill/hollin_hill_metadata.json`

### Phase 2: Accepted Working Phase Labels

Status: done for current benchmark, still approximate.

Phase labels in `configs/hollin_hill_event_phases.yaml` were reviewed and accepted
for the current retrospective benchmark. They remain literature-derived intervals,
not dense expert relabeling.

Key outputs:

- `docs/hollin_hill_phase_label_review.md`
- `reports/figures/hollin_hill_phase_evidence/`
- `reports/metrics/hollin_hill_phase_evidence_summary.csv`

### Phase 3: Transparent Warning Baselines

Status: done.

The strongest transparent baseline is DAS strain-rate anomaly scoring plus a
6-hour rainfall gate and persistence rule. It gives useful lead time while
removing pre-rainfall false alerts.

Current accepted-label headline:

- DAS + rainfall-gated baseline: 16 alerts
- pre-rainfall false alerts: 0
- WATCH lead to head-scarp onset: 3.98 h
- WARNING lead to rupture triggering: 3.58 h

### Phase 4: Classical ML Benchmark

Status: done as first-pass benchmark.

Models are trained with section-held-out validation and test splits. DAS + rainfall
models are very strong but must be interpreted carefully because rainfall history
encodes the single-event phase progression. DAS-only models are weaker but more
diagnostic of strain-rate signal value.

Key outputs:

- `reports/metrics/hollin_hill_ml_metrics.csv`
- `reports/metrics/hollin_hill_ml_predictions.csv`
- `reports/metrics/hollin_hill_ml_warning_comparison.csv`

### Phase 5: Threshold Sensitivity and Calibration

Status: done.

Threshold sweeps prevent the paper from depending on one hand-picked operating
point. Results now report lead time, false alerts, and time under warning together.

Key outputs:

- `reports/metrics/hollin_hill_threshold_sensitivity.csv`
- `reports/metrics/hollin_hill_operating_points.csv`
- `reports/metrics/hollin_hill_ml_calibration.csv`

## Current Completed Benchmark Phase

### Phase 6: Robustness and Reproducibility Hardening

Status: done for the current benchmark pass.

This no-compromise pass added robustness analysis, full benchmark orchestration,
paper-table integration, and manuscript planning.

Codex tasks:

- add label-timing and threshold-grid uncertainty summaries: done
- add one-command benchmark orchestration: done
- regenerate result tables and brief with robustness included: done
- keep warnings about single-event validation explicit: done

User tasks:

- review generated uncertainty note and confirm the wording is acceptable
- confirm the landslide-only manuscript scope in future drafts: done
- identify any supervisor or collaborator requirements for target journal style

Acceptance criteria:

- `python scripts/run_hollin_hill_full_benchmark.py` regenerates the core benchmark: done
- uncertainty outputs exist under `reports/metrics/` and `reports/figures/`: done
- `reports/hollin_hill_results_brief.md` includes robustness results: done
- claims remain retrospective and single-event honest: done

## Next Research Phases

### Phase 7: Landslide Scope Lock and Label-Refinement Audit

Owner: Codex, with user review.

Status: done for the current benchmark pass.

The manuscript scope is locked to Hollin Hill landslide DAS only. A label-refinement
audit now compares accepted literature-derived anchors against data-driven rainfall,
DAS-risk, DAS-feature, and SAA candidate times.

Key outputs:

- `scripts/refine_hollin_hill_phase_labels.py`
- `reports/metrics/hollin_hill_phase_label_refinement_candidates.csv`
- `reports/metrics/hollin_hill_phase_label_refinement_timeline.csv`
- `reports/figures/hollin_hill_phase_label_refinement_audit.png`
- `reports/tables/table_8_label_refinement_candidates.csv`
- `docs/hollin_hill_phase_label_refinement_audit.md`

Interpretation:

- rainfall onset is essentially aligned with the accepted noon anchor
- peak DAS-risk is within minutes of the accepted peak rupture-zone strain-rate time
- early warning-state candidates appear before accepted rupture triggering and should
  be treated as early-warning evidence, not automatic physical relabeling

The current accepted phase labels remain unchanged until the original `hhdas`
notebook sequence figures are reproduced and reviewed side by side with this audit.

### Phase 8: Deep Learning and Representation Learning

Owner: Codex, with user approval for compute time.

Status: CNN, residual CNN, and temporal sequence real-data benchmarks complete.

The first real-data DL benchmark now operates directly on Hollin Hill strain-rate
waterfall tensors. It compares a DAS-only compact CNN against a hybrid CNN that
fuses DAS tensors with rainfall context.

Current outputs:

- `scripts/make_hollin_hill_dl_windows.py`
- `scripts/train_hollin_hill_dl.py`
- `scripts/replay_hollin_hill_dl_warning.py`
- `scripts/make_hollin_hill_sequence_dataset.py`
- `scripts/train_hollin_hill_sequence_model.py`
- `scripts/replay_hollin_hill_sequence_warning.py`
- `scripts/build_hollin_hill_ensemble.py`
- `scripts/train_hollin_hill_sequence_frozen_encoder_transfer.py`
- `scripts/summarize_sequence_frozen_transfer_seeds.py`
- `scripts/make_hollin_hill_publication_figures.py`
- `data/processed/hollin_hill/dl_windows_300s_5min.npz`
- `data/processed/hollin_hill/sequence_windows_30min.npz`
- `reports/metrics/hollin_hill_dl_metrics.csv`
- `reports/metrics/hollin_hill_dl_warning_comparison.csv`
- `reports/metrics/hollin_hill_sequence_metrics.csv`
- `reports/metrics/hollin_hill_sequence_warning_comparison.csv`
- `reports/metrics/hollin_hill_ensemble_metrics.csv`
- `reports/metrics/hollin_hill_ensemble_warning_comparison.csv`
- `reports/metrics/hollin_hill_sequence_frozen_encoder_transfer_metrics.csv`
- `reports/metrics/hollin_hill_sequence_frozen_encoder_transfer_seed_summary.csv`
- `reports/figures/hollin_hill_dl_warning_comparison.png`
- `reports/figures/hollin_hill_sequence_warning_comparison.png`
- `reports/figures/hollin_hill_sequence_frozen_encoder_transfer_seed_summary.png`
- `reports/figures/publication/`
- `reports/tables/table_9_dl_classification_metrics.csv`
- `reports/tables/table_10_dl_warning_replay.csv`
- `reports/tables/table_12_sequence_classification_metrics.csv`
- `reports/tables/table_13_sequence_warning_replay.csv`
- `reports/tables/table_15_ensemble_classification_metrics.csv`
- `reports/tables/table_16_ensemble_warning_replay.csv`
- `docs/manuscript_draft_hollin_hill_landslide_das.md`

Initial result:

- hybrid CNN + rainfall: test balanced accuracy `0.911`, ROC-AUC `0.987`,
  average precision `0.952`, zero pre-rainfall false alerts, and `9.35 h`
  WARNING lead to the rupture anchor with `16.17 h` under WARNING
- DAS-only compact CNN: test balanced accuracy `0.630`, average precision
  `0.609`, zero pre-rainfall false alerts, but no WARNING before the rupture
  target

Next-phase additions:

- residual CNN and hybrid residual CNN models
- DL threshold sensitivity
- DL operating-point selection
- occlusion explainability for hybrid CNN + rain and DAS-only residual CNN

Current selected DL operating points:

- DAS-only compact CNN: `7.35 h` WARNING lead, `6.08 h` under WARNING
- DAS-only residual CNN: `9.51 h` WARNING lead, `9.58 h` under WARNING
- hybrid CNN + rain: `9.35 h` WARNING lead, `13.17 h` under WARNING
- hybrid residual CNN + rain: `9.26 h` WARNING lead, `12.67 h` under WARNING

Temporal sequence addition:

- sequence dataset: `5,064` real-DAS sequences, each containing six consecutive
  5-minute tensor windows (`30 min` total context)
- hybrid CNN-GRU + rainfall: test balanced accuracy `0.934`, ROC-AUC `0.994`,
  average precision `0.982`, zero pre-rainfall false alerts, and `9.35 h`
  WARNING lead with `15.75 h` under WARNING
- DAS-only CNN-GRU: test balanced accuracy `0.634`, average precision `0.514`;
  threshold-selected operating point gives `6.01 h` WARNING lead with `5.17 h`
  under WARNING and zero pre-rainfall false alerts

Ensemble and manuscript additions:

- stacked rainfall ensemble: test balanced accuracy `1.000`, ROC-AUC `1.000`,
  average precision `1.000`
- rain equal-average ensemble: test balanced accuracy `0.986`, average precision
  `0.994`, zero pre-rainfall false alerts, and `9.35 h` WARNING lead
- publication summary figures now exist under `reports/figures/publication/`
- a manuscript draft now exists at `docs/manuscript_draft_hollin_hill_landslide_das.md`

External temporal transfer addition:

- Brienz frozen residual encoder + Hollin temporal GRU, DAS-only:
  - seed-42 test average precision improves from `0.619` for a random frozen
    residual encoder to `0.821`
  - seed-42 balanced accuracy improves from `0.612` to `0.852`
  - fixed-threshold replay gives `7.76 h` WARNING lead with zero pre-rainfall
    false alerts
  - threshold-selected replay gives `9.18 h` WARNING lead with zero pre-rainfall
    false alerts and `12.17 h` under WARNING
  - across three seeds, Brienz frozen residual AP is `0.812 +/- 0.024` versus
    `0.680 +/- 0.067` for random frozen residual embeddings
  - mean AP gain is `+0.132 +/- 0.063`
- full end-to-end Brienz temporal transfer, rainfall-fused residual CNN-GRU:
  - across three seeds, Brienz initialization AP is `0.820 +/- 0.108` versus
    `0.502 +/- 0.040` for scratch
  - mean AP gain is `+0.317 +/- 0.115`
  - mean balanced-accuracy gain is `+0.140 +/- 0.058`
  - seed-42 fixed-threshold WARNING lead is `9.35 h` with zero pre-rainfall
    false alerts and `8.42 h` under WARNING
  - seed-42 selected operating point gives `9.35 h` WARNING lead with `6.67 h`
    under WARNING
  - the seed-42 DAS-only end-to-end residual CNN-GRU transfer is negative, so
    transfer claims must remain model-specific

Interpretability finding:

- hybrid CNN + rain is strongly influenced by recent rainfall context in the
  selected early-warning sample, especially 30-minute and 1-hour rainfall
- DAS-only residual CNN has no rainfall pathway; its occlusion map is therefore
  the more important target for domain review

Interpretation:

The project now has genuine real-data advanced-AI results. The strongest classifier
is still the hybrid CNN + rainfall model, while the most scientifically interesting
warning operating point is the DAS-only residual CNN. This distinction should shape
the paper: the hybrid model demonstrates practical warning performance, while the
DAS-only model motivates the novel DAS representation-learning claim.

Next model families:

- external validation or transfer testing if another public landslide DAS dataset
  becomes available
- transformer or conformer only if self-supervised pretraining gives enough
  representation value to justify the added complexity

Acceptance criteria:

- no leakage across time/section splits
- model compared against transparent DAS + rainfall baseline
- calibration reported
- warning replay reported, not just classification metrics
- ablation separates DAS-only and DAS + rainfall inputs
- warning threshold sensitivity added for DL operating points

### Phase 9: External Dataset Expansion

Owner: user for data access choices, Codex for integration scripts.

The first paper can be strong as a landslide retrospective benchmark, but a top
multi-hazard claim needs additional public datasets.

Status update: a user-provided EnviDat S3 path list has been downloaded and
cataloged. The downloaded files are Brienz-named (`envidat.541`,
`Brienz_20Hz_4m_*.h5`), not Albula/Rhonegletscher-named. They are stored under
the historical `data/raw/albula_rhonegletscher/` folder but should be treated as
Brienz until metadata says otherwise.

Current Brienz outputs:

- `scripts/download_envidat_paths.py`
- `scripts/catalog_brienz_envidat.py`
- `scripts/catalog_brienz_outputs.py`
- `scripts/train_brienz_feature_baseline.py`
- `scripts/audit_brienz_published_outputs.py`
- `scripts/make_brienz_raw_tensors.py`
- `scripts/train_hollin_hill_brienz_transfer.py`
- `scripts/train_hollin_hill_sequence_frozen_encoder_transfer.py`
- `scripts/summarize_sequence_frozen_transfer_seeds.py`
- `scripts/prepare_brienz_transfer_warning_predictions.py`
- `docs/brienz_envidat_data_card.md`
- `docs/brienz_feature_baseline_results.md`
- `docs/brienz_published_output_audit.md`
- `docs/brienz_to_hollin_transfer_results.md`
- `data/raw/albula_rhonegletscher/envidatS3paths.txt`
- `data/raw/albula_rhonegletscher/envidatS3paths_input_output.txt`
- `data/raw/albula_rhonegletscher/envidat_download_catalog.csv`
- `data/raw/albula_rhonegletscher/envidat_selected_catalog.csv`
- `data/processed/brienz_envidat/file_catalog.csv`
- `data/processed/brienz_envidat/brienz_envidat_summary.json`
- `data/processed/brienz_envidat/output_artifact_catalog.csv`
- `data/processed/brienz_envidat/brienz_output_summary.json`
- `reports/metrics/brienz_feature_baseline_metrics.csv`
- `reports/metrics/brienz_feature_baseline_summary.json`
- `reports/metrics/brienz_published_output_audit_summary.json`
- `reports/metrics/brienz_published_output_audit_thresholds.csv`
- `reports/metrics/brienz_published_detection_size_noise_grid.csv`
- `reports/metrics/hollin_hill_brienz_transfer_summary.json`
- `reports/metrics/hollin_hill_brienz_transfer_seed_summary.json`
- `reports/metrics/hollin_hill_brienz_transfer_seed_deltas.csv`
- `reports/metrics/hollin_hill_brienz_transfer_warning_comparison.csv`
- `reports/metrics/hollin_hill_brienz_transfer_operating_points.csv`
- `reports/metrics/hollin_hill_sequence_frozen_encoder_transfer_metrics.csv`
- `reports/metrics/hollin_hill_sequence_frozen_encoder_transfer_seed_summary.csv`
- `reports/metrics/hollin_hill_sequence_frozen_encoder_transfer_warning_comparison.csv`
- `reports/metrics/hollin_hill_sequence_frozen_encoder_transfer_operating_points.csv`
- `reports/figures/brienz_feature_baseline_confusion_matrix.png`
- `reports/figures/brienz_published_output_audit_timeline.png`
- `reports/figures/hollin_hill_brienz_transfer_summary.png`
- `reports/figures/hollin_hill_sequence_frozen_encoder_transfer_seed_summary.png`

Brienz summary:

- 135 HDF5 files
- 1.546 GB
- 20 Hz sampling
- 512 channels
- 4 m spacing
- 11.25 h local time span
- `/Traces` arrays of shape `6000 x 512`
- compact output download: 41 selected files, 1.239 GB
- manual label rows: 1,491 across C0-C3
- labeled feature package: 22,365 examples x 14,336 features
- published predictions: 188,400 class predictions and 188,400 x 4 probabilities
- STA/LTA detection table: 350 events with duration, size, and energy metrics
- grouped-feature benchmark matrix: 1,491 manual label groups x 14,336 features
- initial Brienz feature benchmark:
  - SGD log-loss 5-fold balanced accuracy: `0.941 +/- 0.007`
  - SGD log-loss temporal holdout balanced accuracy: `0.915`
  - ExtraTrees 5-fold balanced accuracy: `0.934 +/- 0.027`
  - ExtraTrees temporal holdout balanced accuracy: `0.837`
- published-output audit:
  - published-label accuracy: `0.960`
  - published-label balanced accuracy: `0.890`
  - manual C2 and C3 labels recovered perfectly by the published classifier
  - C2 threshold `0.75` matches `346/350` STA/LTA events without June 15
    adjustment
  - C2 threshold `0.75` gives radar precision `0.911` with the notebook's
    June 15 adjustment, but radar event recall is `0.403`
  - high-size, lower-noise radar subsets can reach `1.0` detection rate
- EnviDat metadata confirmed:
  - title: `Distributed Acoustic Sensing Brienz`
  - DOI: `10.16904/envidat.541`
  - license: `CC0-1.0`
  - related GRL submission: `Automatic Monitoring of Rock-Slope Failures Using
    Distributed Acoustic Sensing and Semi-Supervised Learning`
- Brienz-to-Hollin transfer:
  - Brienz raw tensor pretraining set: `1,080` 96 x 96 DAS tensors
  - residual CNN test average precision improves from `0.308` to `0.664`
  - residual CNN test balanced accuracy improves from `0.489` to `0.690`
  - across three residual-CNN seeds, mean average precision improves from
    `0.371 +/- 0.119` to `0.662 +/- 0.041`
  - three-seed mean transfer gain: AP `+0.291 +/- 0.086`, balanced accuracy
    `+0.149 +/- 0.046`, F1 `+0.258 +/- 0.052`
  - threshold-selected residual CNN with Brienz pretraining reaches `11.26 h`
    WARNING lead with zero pre-rainfall false alerts and `13.08 h` under WARNING
- frozen temporal Brienz-to-Hollin transfer:
  - Brienz frozen residual encoder + DAS-only temporal GRU mean AP:
    `0.812 +/- 0.024`
  - random frozen residual encoder + DAS-only temporal GRU mean AP:
    `0.680 +/- 0.067`
  - three-seed mean AP gain: `+0.132 +/- 0.063`
  - three-seed mean balanced-accuracy gain: `+0.159 +/- 0.107`
  - seed-42 fixed-threshold WARNING lead: `7.76 h` with zero pre-rainfall false
    alerts
  - seed-42 threshold-selected WARNING lead: `9.18 h` with zero pre-rainfall
    false alerts and `12.17 h` under WARNING
- end-to-end temporal Brienz-to-Hollin transfer:
  - rainfall-fused residual temporal CNN-GRU mean AP: `0.820 +/- 0.108`
  - scratch rainfall-fused residual temporal CNN-GRU mean AP: `0.502 +/- 0.040`
  - three-seed mean AP gain: `+0.317 +/- 0.115`
  - three-seed mean balanced-accuracy gain: `+0.140 +/- 0.058`
  - seed-42 fixed-threshold WARNING lead: `9.35 h` with zero pre-rainfall false
    alerts and `8.42 h` under WARNING
  - seed-42 selected operating point: `9.35 h` WARNING lead with `6.67 h`
    under WARNING
  - seed-42 DAS-only end-to-end transfer is negative and should be reported as
    a boundary condition

Scientific interpretation:

- this is now a promising labeled external rock-slope DAS corpus
- it can strengthen the paper through external event-classification,
  representation-learning, and domain-shift experiments
- it still does not directly validate Hollin Hill warning lead time unless we
  define comparable warning targets and event anchors
- the C0-C3 class semantics must be confirmed from the EnviDat paper/metadata
  before naming them as physical process classes

Priority additions:

- another landslide or slope-failure DAS/SAA/rainfall dataset if public
- C0-C3 class-semantics confirmation for Brienz labels
- PubDAS earthquake DAS sample for seismic detection, not landslide warning
- glacier or hydrology DAS dataset for tremor/runoff characterization
- labeled DAS event-classification dataset for general representation learning

Acceptance criteria:

- each dataset has a clear task definition and label source
- each dataset has a separate data card
- no cross-hazard claim is made without hazard-specific evaluation

### Phase 10: Paper-Grade Figures and Manuscript

Owner: Codex drafts, user reviews scientific framing.

Status: results-ledger draft, journal-facing draft, summary figures, captions,
and reviewer-risk package complete for the current evidence base.

Figure plan:

- dataset and sensor overview
- phase evidence panel
- transparent baseline replay timeline
- baseline comparison
- ML warning replay and calibration
- threshold/uncertainty robustness
- reproducibility workflow
- model classification summary
- warning lead-time tradeoff summary
- full manuscript draft
- journal-facing manuscript draft
- reviewer-risk register
- submission action plan
- reference checklist
- figure-caption inventory
- reproducibility command manifest

Current outputs:

- `docs/manuscript_draft_hollin_hill_landslide_das.md`
- `docs/manuscript_final_hollin_hill_landslide_das.md`
- `docs/manuscript_journal_draft_hollin_hill_landslide_das.md`
- `docs/reviewer_risk_register.md`
- `docs/submission_action_plan.md`
- `docs/reference_checklist.md`
- `docs/publication_figure_captions.md`
- `docs/reproducibility_command_manifest.md`
- `docs/release_readiness_checklist.md`
- `docs/final_project_completion_report.md`
- `reports/figures/publication/figure_index.md`
- `reports/figures/publication/figure_1_hollin_phase_evidence.png`
- `reports/figures/publication/figure_2_reproducible_workflow.png`
- `reports/figures/publication/figure_3_model_classification_summary.png`
- `reports/figures/publication/figure_4_warning_tradeoff_summary.png`
- `reports/figures/publication/figure_5_brienz_transfer_summary.png`

Acceptance criteria:

- every figure can be regenerated by script
- every table is produced from CSV/JSON outputs
- limitations are written before submission, not after reviewer criticism

### Phase 11: Release Package

Owner: Codex.

Prepare a reproducible artifact bundle:

- environment file and requirements verified
- full benchmark manifest
- frozen config files
- model cards
- data access instructions
- Zenodo/GitHub release checklist

Status: complete for the local research package. The command manifest,
environment lock, citation metadata, model-card update, data-access notes, and
release checklist are in place. Public archival release still needs a final
repository URL and a decision about whether checkpoints are archived or
regenerated.

## What Not To Claim Yet

- Do not claim operational early warning readiness.
- Do not claim Himalayan generalization from Hollin Hill alone.
- Do not claim earthquake, flood, or glacier-melt prediction performance from the
  current landslide benchmark.
- Do not call label-jitter intervals independent event-level confidence intervals.
- Do not present synthetic data as research evidence.

## Immediate Next Commands

Run the full benchmark:

```powershell
python scripts/run_hollin_hill_full_benchmark.py
```

For faster iteration after features and ML outputs already exist:

```powershell
python scripts/run_hollin_hill_full_benchmark.py --skip-features --skip-overview-plots
```
