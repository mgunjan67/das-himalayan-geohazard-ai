# das-himalayan-geohazard-ai

Research-grade Python project for Distributed Acoustic Sensing (DAS) geohazard
signal processing, event classification, glacier runoff / cryoseismic analysis,
and early-warning prototyping.

The code is designed for reproducibility and honest data access. It can run
immediately with a clearly labeled synthetic mini-DAS HDF5 file for pipeline
testing, while real datasets are downloaded only when direct links are available
and within the configured size budget.

## Scientific Motivation

DAS records strain or strain-rate measurements along fiber-optic cables, producing
time x channel matrices. These waterfall arrays can capture coherent landslide
motion, river and glacier runoff tremor, icequake bursts, and propagating seismic
arrivals. The project combines signal processing, feature-based ML, deep learning,
and sequential warning logic for Himalayan geohazard research.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
.venv\Scripts\activate     # Windows

pip install -e .
```

For development:

```bash
pip install -e ".[dev]"
```

## Data Access

Priority datasets:

- Figshare labeled DAS event dataset:
  https://springernature.figshare.com/articles/dataset/Comprehensive_Dataset_for_Event_Classification_Using_Distributed_Acoustic_Sensing_DAS_Systems/27004732
- Scientific Data paper:
  https://www.nature.com/articles/s41597-025-05088-4
- PubDAS:
  https://ds.iris.edu/mda/
- Hollin Hill landslide DAS reference:
  https://www.nature.com/articles/s41467-024-50604-6
- Albula River / Rhonegletscher reference:
  https://arxiv.org/abs/2503.20681

PubDAS is large. Do not download the full repository. The project defaults to
`--max-gb 2` and writes manual instructions when direct or safe download is not
available. See `docs/data_access_notes.md`.

## Brienz EnviDat DAS URL List

A user-provided EnviDat S3 path file has been downloaded and cataloged. Although
the request referred to Albula/Rhonegletscher, the URLs and filenames identify
the downloaded data as Brienz/envidat.541:

- URL list: `data/raw/albula_rhonegletscher/envidatS3paths.txt`
- downloader: `scripts/download_envidat_paths.py`
- cataloger: `scripts/catalog_brienz_envidat.py`
- output cataloger: `scripts/catalog_brienz_outputs.py`
- feature benchmark: `scripts/train_brienz_feature_baseline.py`
- published-output audit: `scripts/audit_brienz_published_outputs.py`
- data card: `docs/brienz_envidat_data_card.md`
- feature baseline note: `docs/brienz_feature_baseline_results.md`
- published-output audit note: `docs/brienz_published_output_audit.md`
- Brienz-to-Hollin transfer note: `docs/brienz_to_hollin_transfer_results.md`
- Brienz class-semantics audit: `docs/brienz_class_semantics_audit.md`
- processed catalog: `data/processed/brienz_envidat/file_catalog.csv`
- output artifact catalog: `data/processed/brienz_envidat/output_artifact_catalog.csv`

The current Brienz download contains 135 HDF5 files, about 1.546 GB, with
`/Traces` arrays of shape `6000 x 512`. A second user-provided path file also
downloaded the compact metadata, labels, radar inputs, published model outputs,
and noise-RMS products. The labeled Brienz package includes 1,491 manually
indexed label rows and a `labelled_features_15views.npz` feature package with
22,365 labeled examples across four dataset-native classes C0-C3. The large
`data/input/input_pixelate/*.h5` inputs and 10.3 GB `feature_set_p*.npy` arrays
are cataloged but not downloaded yet.

Initial Brienz grouped-feature benchmark:

```bash
python scripts/train_brienz_feature_baseline.py
```

This avoids leakage by averaging the 15 feature views per manual label before
splitting. Current results are about `0.941 +/- 0.007` balanced accuracy in
5-fold stratified label-group CV and `0.915` balanced accuracy on chronological
holdout for the SGD log-loss classifier.

The published-output audit is:

```bash
python scripts/audit_brienz_published_outputs.py
```

It checks published predictions against manual labels, radar detections, STA/LTA
events, and RMS noise. Current audit results include `0.960` published-label
accuracy and `346/350` STA/LTA event matches for C2 at threshold `0.75`.

The Brienz-to-Hollin transfer path is:

```bash
python scripts/make_brienz_raw_tensors.py
python scripts/train_hollin_hill_brienz_transfer.py
python scripts/prepare_brienz_transfer_warning_predictions.py
python scripts/replay_hollin_hill_dl_warning.py --predictions reports/metrics/hollin_hill_brienz_transfer_warning_predictions.csv --output reports/metrics/hollin_hill_brienz_transfer_warning_comparison.csv --figure-output reports/figures/hollin_hill_brienz_transfer_warning_comparison.png
python scripts/analyze_hollin_hill_dl_thresholds.py --predictions reports/metrics/hollin_hill_brienz_transfer_warning_predictions.csv --sensitivity-output reports/metrics/hollin_hill_brienz_transfer_threshold_sensitivity.csv --operating-points-output reports/metrics/hollin_hill_brienz_transfer_operating_points.csv --figure-output reports/figures/hollin_hill_brienz_transfer_threshold_sensitivity.png
python scripts/train_hollin_hill_sequence_frozen_encoder_transfer.py
python scripts/replay_hollin_hill_sequence_warning.py --predictions reports/metrics/hollin_hill_sequence_frozen_encoder_transfer_predictions.csv --output reports/metrics/hollin_hill_sequence_frozen_encoder_transfer_warning_comparison.csv --figure-output reports/figures/hollin_hill_sequence_frozen_encoder_transfer_warning_comparison.png
python scripts/analyze_hollin_hill_sequence_thresholds.py --predictions reports/metrics/hollin_hill_sequence_frozen_encoder_transfer_predictions.csv --sensitivity-output reports/metrics/hollin_hill_sequence_frozen_encoder_transfer_threshold_sensitivity.csv --operating-points-output reports/metrics/hollin_hill_sequence_frozen_encoder_transfer_operating_points.csv --figure-output reports/figures/hollin_hill_sequence_frozen_encoder_transfer_threshold_sensitivity.png
python scripts/summarize_sequence_frozen_transfer_seeds.py
python scripts/train_hollin_hill_sequence_brienz_transfer.py --batch-size 48 --fine-tune-epochs 8
python scripts/replay_hollin_hill_sequence_warning.py --predictions reports/metrics/hollin_hill_sequence_brienz_transfer_predictions.csv --output reports/metrics/hollin_hill_sequence_brienz_transfer_warning_comparison.csv --figure-output reports/figures/hollin_hill_sequence_brienz_transfer_warning_comparison.png
python scripts/analyze_hollin_hill_sequence_thresholds.py --predictions reports/metrics/hollin_hill_sequence_brienz_transfer_predictions.csv --sensitivity-output reports/metrics/hollin_hill_sequence_brienz_transfer_threshold_sensitivity.csv --operating-points-output reports/metrics/hollin_hill_sequence_brienz_transfer_operating_points.csv --figure-output reports/figures/hollin_hill_sequence_brienz_transfer_threshold_sensitivity.png
python scripts/summarize_sequence_brienz_transfer_seeds.py
```

Current transfer result: Brienz autoencoder pretraining improves the residual
DAS-only CNN on Hollin Hill from `0.308` to `0.664` test average precision and
from `0.489` to `0.690` balanced accuracy. This is representation-transfer
evidence, not direct external warning validation. The frozen temporal transfer
ablation also improves DAS-only sequence learning: across three seeds, Brienz
frozen residual embeddings reach `0.812 +/- 0.024` average precision versus
`0.680 +/- 0.067` for random frozen residual embeddings. The full end-to-end
temporal transfer is model-dependent: Brienz initialization improves the
rainfall-fused residual CNN-GRU from `0.502 +/- 0.040` to `0.820 +/- 0.108`
average precision across three seeds, while the seed-42 DAS-only end-to-end run
is worse than scratch.

## Quickstart with Synthetic Test Data

Synthetic data is for software testing only and must never be presented as real
scientific data. The Hollin Hill benchmark and all paper-facing ML/DL results use
real public data, not this synthetic path.

```bash
python scripts/create_synthetic_dataset.py
python scripts/inspect_hdf5.py --path data/raw/synthetic/synthetic_das.h5
python scripts/make_windows.py --input data/raw/synthetic/synthetic_das.h5
python scripts/extract_features.py
python scripts/train_ml.py
python scripts/run_early_warning_demo.py
```

Expected outputs:

- `data/raw/synthetic/synthetic_das.h5`
- `data/interim/windows.npz`
- `data/interim/features.csv`
- `models/checkpoints/best_ml_model.joblib`
- `reports/metrics/ml_baseline_metrics.json`
- `reports/early_warning_alerts.jsonl`
- `reports/figures/risk_timeline.png`

## Quickstart with Figshare Dataset

```bash
python scripts/download_data.py --dataset figshare_event --max-gb 2
python scripts/check_dataset_availability.py
```

If automatic file links are unavailable or files exceed the budget, download a
small labeled subset manually and place it under `data/raw/figshare_event/`.

## Hollin Hill Real-Data Benchmark

The first manuscript scope is Hollin Hill landslide DAS only. Broader earthquake,
flood, glacier, and multi-hazard DAS warning claims are future work.

After downloading the Hollin Hill Zenodo files into `data/raw/hollin_hill/`, run
the full reproducible benchmark:

```bash
python scripts/run_hollin_hill_full_benchmark.py
```

For faster iteration when overview figures already exist:

```bash
python scripts/run_hollin_hill_full_benchmark.py --skip-overview-plots
```

Key outputs are written under `data/processed/hollin_hill/`, `reports/metrics/`,
`reports/figures/`, `reports/tables/`, and `docs/`. The uncertainty outputs are
sensitivity analyses for approximate labels and threshold choices, not
independent multi-event confidence intervals. The label-refinement audit is
written to `docs/hollin_hill_phase_label_refinement_audit.md` and
`reports/figures/hollin_hill_phase_label_refinement_audit.png`; it is evidence
for label review, not an automatic replacement of the accepted phase labels.

The benchmark includes rainfall-only and event-clock leakage controls. These are
required for the journal claim boundary because rainfall-only currently reaches
`0.998` average precision and reproduces the `9.35 h` retrospective WARNING
lead on the held-out section:

```bash
python scripts/train_hollin_hill_leakage_controls.py
python scripts/make_hollin_hill_paper_tables.py
```

Control outputs include
`reports/tables/table_28_leakage_control_classification_metrics.csv` and
`reports/tables/table_29_leakage_control_warning_replay.csv`.

The real-data deep-learning path uses Hollin Hill strain-rate waterfall tensors:

```bash
python scripts/make_hollin_hill_dl_windows.py
python scripts/train_hollin_hill_dl.py
python scripts/replay_hollin_hill_dl_warning.py
python scripts/analyze_hollin_hill_dl_thresholds.py
python scripts/explain_hollin_hill_dl_occlusion.py
```

The current DL outputs include `reports/tables/table_9_dl_classification_metrics.csv`
`reports/tables/table_10_dl_warning_replay.csv`, and
`reports/tables/table_11_dl_operating_points.csv`.

The temporal sequence AI path uses consecutive real-DAS tensor windows:

```bash
python scripts/make_hollin_hill_sequence_dataset.py
python scripts/train_hollin_hill_sequence_model.py --epochs 6 --batch-size 32
python scripts/replay_hollin_hill_sequence_warning.py
python scripts/analyze_hollin_hill_sequence_thresholds.py
python scripts/train_hollin_hill_leakage_controls.py
python scripts/make_hollin_hill_paper_tables.py
```

The current sequence outputs include
`reports/tables/table_12_sequence_classification_metrics.csv`,
`reports/tables/table_13_sequence_warning_replay.csv`, and
`reports/tables/table_14_sequence_operating_points.csv`.

The ensemble and publication artifact path is:

```bash
python scripts/build_hollin_hill_ensemble.py
python scripts/replay_hollin_hill_sequence_warning.py --predictions reports/metrics/hollin_hill_ensemble_predictions.csv --output reports/metrics/hollin_hill_ensemble_warning_comparison.csv --figure-output reports/figures/hollin_hill_ensemble_warning_comparison.png
python scripts/analyze_hollin_hill_sequence_thresholds.py --predictions reports/metrics/hollin_hill_ensemble_predictions.csv --sensitivity-output reports/metrics/hollin_hill_ensemble_threshold_sensitivity.csv --operating-points-output reports/metrics/hollin_hill_ensemble_operating_points.csv --figure-output reports/figures/hollin_hill_ensemble_threshold_sensitivity.png
python scripts/train_hollin_hill_leakage_controls.py
python scripts/make_hollin_hill_paper_tables.py
python scripts/make_hollin_hill_publication_figures.py
python scripts/build_overleaf_package.py
```

The current results-ledger manuscript draft is
`docs/manuscript_draft_hollin_hill_landslide_das.md`. The finalized
journal-facing submission manuscript is
`docs/manuscript_final_hollin_hill_landslide_das.md`; a DOCX version is
available at `docs/manuscript_final_hollin_hill_landslide_das.docx`. A
traceability draft is retained at
`docs/manuscript_journal_draft_hollin_hill_landslide_das.md`.

Submission hardening artifacts:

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

Publication summary figures are under `reports/figures/publication/`.
Environment lock and citation metadata are available at `environment.lock.txt`
and `CITATION.cff`.

The Overleaf-ready LaTeX package is written to
`overleaf_package/das_hollin_hill_overleaf.zip`. It includes `main.tex`,
`supplementary_tables.tex`, figures, CSV tables, references, and editable
front-matter LaTeX files.

## Notebook Order

1. `notebooks/00_project_overview.ipynb`
2. `notebooks/01_dataset_download_and_catalog.ipynb`
3. `notebooks/02_dataset_analysis_eda.ipynb`
4. `notebooks/03_signal_processing.ipynb`
5. `notebooks/04_machine_learning_baselines.ipynb`
6. `notebooks/05_deep_learning_models.ipynb`
7. `notebooks/06_early_warning_simulation.ipynb`

Launch with:

```bash
jupyter lab
```

## CLI Usage

```bash
python scripts/download_data.py --dataset synthetic
python scripts/download_data.py --dataset pubdas_sample --max-gb 2
python scripts/inspect_hdf5.py --path path/to/file.h5
python scripts/make_windows.py --input path/to/file.h5
python scripts/extract_features.py
python scripts/train_ml.py
python scripts/train_dl.py --epochs 3
python scripts/run_early_warning_demo.py
```

## Directory Structure

The repository follows a standard research layout: configs, raw/interim/processed
data folders, reusable Python modules in `src/das_geohazard`, notebooks, CLI
scripts, docs, model checkpoints, reports, and tests.

## Engineering Geology Revision

The chronology-confounding audit is isolated from the original benchmark outputs
and configured by `configs/engineering_geology_revision.yaml`.

```bash
python scripts/audit_hollin_hill_leakage.py --config configs/engineering_geology_revision.yaml
python scripts/run_hollin_hill_causal_replay.py --config configs/engineering_geology_revision.yaml
python scripts/evaluate_brienz_events.py --config configs/engineering_geology_revision.yaml
python scripts/generate_engineering_geology_submission.py --config configs/engineering_geology_revision.yaml
```

The physical-grid ablation is regenerated separately with
`scripts/run_hollin_physical_ablation.py`. Redesigned records and figures are
written under `reports/engineering_geology/`; the submission candidate is under
`submission/engineering_geology_chronology_audit_rc1/`. Hollin Hill outputs are
single-event retrospective diagnostics and must not be reported as operational
false-alarm rates or future-event validation.

## Reproducibility Notes

- Python 3.11+ is required.
- Configs live under `configs/`.
- Synthetic generation uses fixed seeds by default.
- The windowing and training utilities prefer temporal splits when feasible to
  reduce leakage.
- Optional tools such as W&B, MLflow, Optuna, XGBoost, LightGBM, Streamlit, and
  FastAPI are not required for core functionality.

## Limitations

- Synthetic data only verifies software flow.
- Real warning thresholds require site-specific calibration.
- Rainfall-fused Hollin Hill AI scores are storm-chronology-sensitive
  retrospective upper bounds because rainfall-only controls are highly
  competitive on the single event.
- DAS instrument response, gauge length, cable coupling, and acquisition metadata
  should be incorporated before scientific interpretation.
- Domain transfer from non-Himalayan datasets to Nepal/Himalayan settings must be
  validated with local labels and environmental context.

## Future Nepal / Himalayan Deployment Work

- Acquire small, labeled local DAS windows across monsoon, dry-season, glacier,
  road-cut, and seismic conditions.
- Add rainfall, river stage, temperature, GNSS, camera, and seismic station
  covariates.
- Calibrate persistence, hysteresis, and false-alarm thresholds with civil
  protection stakeholders.
- Build uncertainty-aware model monitoring for seasonal drift and cable changes.
