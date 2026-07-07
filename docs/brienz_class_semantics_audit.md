# Brienz C0-C3 Class-Semantics Audit

Status date: 2026-07-04

## Question

Can the Brienz labels C0, C1, C2, and C3 be safely renamed as physical classes
such as background, traffic, rockfall, or collapse precursor in the Hollin Hill
manuscript?

## Answer

Not yet. The local EnviDat package, README, notebook, source code, and label CSV
identify the labels as four dataset-native numeric classes, but they do not
provide a human-readable C0-C3 class mapping.

The manuscript should therefore keep the labels as C0-C3 and describe their role
operationally:

- C0-C3 are Brienz dataset-native classifier classes.
- C2 is used by the downloaded notebook as the DAS detection stream for
  comparison with STA/LTA and radar detections.
- The EnviDat metadata states that the algorithm distinguishes rock-slope
  failures from background noise, including road and train traffic, but it does
  not map C0-C3 to those words.

## Local Evidence Checked

Files searched:

- `data/raw/albula_rhonegletscher/README.md`
- `data/raw/albula_rhonegletscher/main.ipynb`
- `data/raw/albula_rhonegletscher/src/*.py`
- `data/raw/albula_rhonegletscher/src/*.yaml`
- `data/raw/albula_rhonegletscher/data/output/labels/labels.csv`
- `data/processed/brienz_envidat/envidat_541_metadata.json`

Findings:

- `README.md` describes the project and the paper title, but does not define
  C0-C3 class names.
- `labels.csv` has columns `index,time,label` and numeric labels, but no class
  dictionary.
- `main.ipynb` labels the colorbar as C0, C1, C2, C3. It uses
  `class_pred == 2` and `prob[:, 2] > 0.75` to build the DAS detection series.
- `src/s4_classifier_train.py` and `src/s5_classification.py` train and apply
  the classifier, but do not define class semantics.
- `envidat_541_metadata.json` says the algorithm distinguishes rock-slope
  failures from background noise, including road and train traffic, and detects
  precursory failures before and during the 2023-06-15 major collapse. It does
  not define C0-C3.

## Safe Manuscript Language

Use:

> The Brienz package provides four dataset-native classifier labels C0-C3. The
> downloaded analysis notebook treats C2 as the DAS detection class for radar
> comparison, but the local metadata and source files do not define
> human-readable C0-C3 names. We therefore preserve the C0-C3 notation and use
> Brienz primarily for external event-classification audit and representation
> transfer.

Avoid:

> C0 is background, C1 is traffic, C2 is rockfall, and C3 is precursor.

That mapping may be true in the authors' internal documentation, but it is not
established by the local/public files currently available in this repository.

## Remaining Action

Before submission, confirm the class dictionary from one of:

- the final GRL paper or supplementary information,
- the EnviDat authors' documentation,
- direct author clarification,
- an official code or metadata update that explicitly maps C0-C3 to names.
