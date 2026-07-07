# Submission Readiness Checklist

Status date: 2026-07-04

## Completed Locally

- Real Hollin Hill data integrated from public DAS, rainfall, and ShapeArray files.
- Accepted working phase labels documented and reviewed.
- Transparent DAS + rainfall warning baseline implemented.
- Classical ML benchmark implemented with section-held-out splits.
- Real-DAS CNN, residual CNN, and hybrid rainfall models implemented.
- Temporal CNN-GRU sequence AI implemented over consecutive real-DAS tensor windows.
- Calibrated/equal-average ensembles implemented.
- Warning replay implemented for baseline, ML, DL, sequence, and ensemble models.
- Threshold sensitivity implemented for transparent, DL, sequence, and ensemble models.
- Label-timing uncertainty and phase-label refinement audit implemented.
- Paper tables 1-27 generated from metrics.
- Publication summary figures generated.
- Results-ledger manuscript draft written:
  - `docs/manuscript_draft_hollin_hill_landslide_das.md`
- Final journal-facing manuscript written:
  - `docs/manuscript_final_hollin_hill_landslide_das.md`
- Final journal-facing DOCX manuscript written:
  - `docs/manuscript_final_hollin_hill_landslide_das.docx`
- Cleaner journal-facing traceability draft retained:
  - `docs/manuscript_journal_draft_hollin_hill_landslide_das.md`
- Brienz EnviDat URL-list dataset downloaded and cataloged:
  - `docs/brienz_envidat_data_card.md`
  - `docs/brienz_feature_baseline_results.md`
  - `data/processed/brienz_envidat/file_catalog.csv`
  - `data/processed/brienz_envidat/output_artifact_catalog.csv`
  - `data/processed/brienz_envidat/brienz_output_summary.json`
  - includes 1,491 manual label rows and 22,365 labeled feature examples across
    four dataset-native classes C0-C3
- Initial Brienz grouped-feature supervised benchmark implemented:
  - leakage-aware view aggregation before splitting
  - SGD log-loss 5-fold balanced accuracy `0.941 +/- 0.007`
  - SGD log-loss temporal holdout balanced accuracy `0.915`
  - outputs under `reports/metrics/brienz_feature_baseline_*`
- Brienz published-output audit implemented:
  - `docs/brienz_published_output_audit.md`
  - published-label accuracy `0.960`, balanced accuracy `0.890`
  - C2 threshold `0.75` matches `346/350` STA/LTA events without the notebook's
    June 15 adjustment
  - radar matching shows high DAS precision but lower all-radar recall, with
    strongest detection on high-size, lower-noise event subsets
- EnviDat metadata confirmed:
  - `Distributed Acoustic Sensing Brienz`
  - DOI `10.16904/envidat.541`
  - license `CC0-1.0`
  - 2024 EnviDat record linked to a GRL-submitted paper
- Brienz class-semantics audit completed:
  - `docs/brienz_class_semantics_audit.md`
  - C0-C3 are retained as dataset-native labels until an official mapping is
    located
  - C2 is described only as the DAS detection stream used by the downloaded
    notebook for radar comparison
- Brienz-to-Hollin transfer implemented:
  - `docs/brienz_to_hollin_transfer_results.md`
  - residual CNN average precision improves from `0.308` to `0.664`
  - residual CNN balanced accuracy improves from `0.489` to `0.690`
  - across three residual-CNN seeds, mean average precision improves from
    `0.371 +/- 0.119` to `0.662 +/- 0.041`
  - three-seed mean transfer gain: AP `+0.291 +/- 0.086`, balanced accuracy
    `+0.149 +/- 0.046`
  - threshold-selected Brienz-pretrained residual CNN reaches `11.26 h`
    WARNING lead with zero pre-rainfall false alerts
- Brienz frozen temporal transfer implemented:
  - `scripts/train_hollin_hill_sequence_frozen_encoder_transfer.py`
  - `scripts/summarize_sequence_frozen_transfer_seeds.py`
  - Brienz frozen residual encoder + DAS-only temporal GRU improves seed-42
    average precision from `0.619` to `0.821`
  - seed-42 fixed-threshold warning replay gives `7.76 h` WARNING lead with
    zero pre-rainfall false alerts
  - seed-42 threshold-selected warning replay gives `9.18 h` WARNING lead with
    zero pre-rainfall false alerts and `12.17 h` under WARNING
  - across three DAS-only seeds, mean average precision improves from
    `0.680 +/- 0.067` to `0.812 +/- 0.024`
  - three-seed mean AP gain: `+0.132 +/- 0.063`
- Brienz end-to-end temporal transfer implemented on CUDA:
  - `scripts/train_hollin_hill_sequence_brienz_transfer.py`
  - `scripts/summarize_sequence_brienz_transfer_seeds.py`
  - rainfall-fused residual temporal CNN-GRU mean average precision improves
    from `0.502 +/- 0.040` to `0.820 +/- 0.108`
  - three-seed mean AP gain: `+0.317 +/- 0.115`
  - three-seed mean balanced-accuracy gain: `+0.140 +/- 0.058`
  - seed-42 fixed-threshold warning replay gives `9.35 h` WARNING lead with
    zero pre-rainfall false alerts and `8.42 h` under WARNING
  - seed-42 selected operating point gives `9.35 h` WARNING lead with `6.67 h`
    under WARNING
  - DAS-only end-to-end seed-42 transfer is negative and must be reported
- Reproducibility runner updated:
  - `scripts/run_hollin_hill_full_benchmark.py`
- Submission-hardening documents written:
  - `docs/submission_package_index.md`
  - `docs/title_page_and_declarations.md`
  - `docs/cover_letter_top_journal_submission.md`
  - `docs/highlights_and_plain_language_summary.md`
  - `docs/reviewer_risk_register.md`
  - `docs/submission_action_plan.md`
  - `docs/reference_checklist.md`
  - `docs/publication_figure_captions.md`
  - `docs/reproducibility_command_manifest.md`
  - `docs/release_readiness_checklist.md`
  - `docs/final_project_completion_report.md`
- Publication figures 1-5 generated by script:
  - `reports/figures/publication/figure_1_hollin_phase_evidence.png`
  - `reports/figures/publication/figure_2_reproducible_workflow.png`
  - `reports/figures/publication/figure_3_model_classification_summary.png`
  - `reports/figures/publication/figure_4_warning_tradeoff_summary.png`
  - `reports/figures/publication/figure_5_brienz_transfer_summary.png`
- Release metadata added:
  - `environment.lock.txt`
  - `CITATION.cff`
- Tests pass:
  - `6 passed`

## Strongest Current Results

- Transparent DAS + rainfall baseline:
  - zero pre-rainfall false alerts
  - 3.58 h WARNING lead to rupture triggering
- Hybrid temporal CNN-GRU + rainfall:
  - balanced accuracy 0.934
  - ROC-AUC 0.994
  - average precision 0.982
  - zero pre-rainfall false alerts
  - 9.35 h WARNING lead
- Rain equal-average ensemble:
  - balanced accuracy 0.986
  - average precision 0.994
  - zero pre-rainfall false alerts
  - 9.35 h WARNING lead
- Stacked rainfall ensemble:
  - perfect held-out-section classification
  - must be described cautiously as single-event retrospective evidence

## Human-Fill Items Before Journal Upload

- Human review of the manuscript draft for scientific framing and author voice.
- Final reference formatting for the target journal.
- Decision on target journal and article type.
- Optional domain-expert review of occlusion/saliency figures.
- Optional domain-expert review of the phase-evidence figure and accepted
  literature-derived phase anchors.
- Brienz external experiment track:
  - confirm final Brienz paper citation and C0-C3 class semantics if available
  - keep Brienz event-classification claims separate from Hollin Hill warning
    lead-time claims unless comparable warning anchors are defined
- Repository cleanup and release packaging:
  - add public repository URL or archive DOI to the manuscript/code-availability
    statement once available
  - decide whether model checkpoints are archived or regenerated

## Claim Boundary

The project is locally complete as a retrospective single-event benchmark. It is
not yet an operational early-warning system and should not claim transfer to
Himalayan slopes, other landslides, earthquakes, floods, or glaciers without
additional hazard-specific validation.
