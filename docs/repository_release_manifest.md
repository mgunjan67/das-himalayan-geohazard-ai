# Repository Release Manifest

This manifest is included with the Overleaf package because the manuscript is
framed as a reproducible benchmark. Before journal submission, create a public
repository and archival DOI, then replace `TO_BE_INSERTED_BEFORE_SUBMISSION` in
the manuscript Data and Code Availability section.

## Minimum Public Release Contents

- `scripts/`: data preparation, model training, warning replay, leakage-control,
  transfer-learning, table-generation, and figure-generation scripts.
- `configs/`: dataset paths, Hollin Hill event-phase anchors, signal-processing,
  early-warning, and model configuration files.
- `reports/tables/`: generated CSV tables used by the manuscript and supplement.
- `reports/figures/publication/`: main and supplementary publication figures.
- `docs/`: finalized manuscript source, figure captions, review responses,
  release checklist, model card, and reviewer-risk register.
- `overleaf_package/das_hollin_hill_overleaf/`: LaTeX manuscript package.
- `tests/`: regression tests used to verify the benchmark utilities.

## Data Release Boundary

Do not redistribute large raw public datasets unless their licenses explicitly
allow it. Instead, document the public source records and provide scripts or
instructions to reproduce the local `data/raw` structure from:

- Hollin Hill Zenodo record 8356348.
- Brienz EnviDat record `10.16904/envidat.541`.

Processed metadata and derived tables can be released if they do not violate
the source dataset terms.

## Pre-Submission Checklist

- Run `python -m pytest -q` and record the result.
- Rebuild paper tables and publication figures from scripts.
- Rebuild the Overleaf package zip.
- Create a public repository, for example GitHub or institutional GitLab.
- Archive a release on Zenodo or an institutional repository.
- Replace `TO_BE_INSERTED_BEFORE_SUBMISSION` in `main.tex` with the final
  repository URL and DOI.
- Confirm that no abstract, conclusion, cover letter, or highlights text claims
  operational early-warning validation.

