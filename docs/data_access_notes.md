# Data Access Notes

This project never fabricates dataset access. If automatic download is unavailable
or a dataset is too large for the configured budget, use the manual workflows below.

## Figshare Event Classification DAS Dataset

- Article: https://springernature.figshare.com/articles/dataset/Comprehensive_Dataset_for_Event_Classification_Using_Distributed_Acoustic_Sensing_DAS_Systems/27004732
- Paper: https://www.nature.com/articles/s41597-025-05088-4
- Default local folder: `data/raw/figshare_event/`

Run `python scripts/download_data.py --dataset figshare_event --max-gb 2`.
The script queries `https://api.figshare.com/v2/articles/27004732` and downloads
direct file links that fit within the size budget. If files are not discoverable
or are too large, download a small labeled subset manually and place it in the
folder above.

## PubDAS

- Paper: https://pubs.geoscienceworld.org/ssa/srl/article/94/2A/983/619682/PubDAS-A-PUBlic-Distributed-Acoustic-Sensing
- IRIS/FDSN: https://ds.iris.edu/mda/
- Globus: https://app.globus.org/file-manager?origin_id=706e304c-5def-11ec-9b5c-f9dfb1abb183&origin_path=%2F

PubDAS is large. Do not mirror the full repository. Choose a station, event time,
and short duration, and keep downloads under `--max-gb` (default 2 GB). Place
small subsets under `data/raw/pubdas/`.

## Hollin Hill Landslide DAS

- Reference: https://www.nature.com/articles/s41467-024-50604-6
- Zenodo: https://zenodo.org/records/8356348
- Local folder: `data/raw/hollin_hill/`

Place the Zenodo NetCDF/CSV files under `data/raw/hollin_hill/`, then run the
Hollin Hill benchmark scripts documented in `README.md` and
`docs/reproducibility_command_manifest.md`.

Paper-facing Hollin Hill results are generated from this real public dataset,
not from the synthetic smoke-test dataset.

## Albula River / Rhonegletscher DAS

- arXiv: https://arxiv.org/abs/2503.20681
- IOPscience: https://iopscience.iop.org/article/10.1088/3049-4753/ae375b
- Local folder: `data/raw/albula_rhonegletscher/`

Use this as the glacier runoff and cryoseismic science reference. Place requested
or manually downloaded HDF5 files under the local folder above.

## Brienz EnviDat DAS

- EnviDat DOI: https://doi.org/10.16904/envidat.541
- Local folder used in this project: `data/raw/albula_rhonegletscher/`
- Data card: `docs/brienz_envidat_data_card.md`

The user-provided EnviDat S3 path files downloaded Brienz/envidat.541 data, not
the originally requested Albula/Rhonegletscher glacier dataset. Brienz is used
for rock-slope DAS event-classification audit and representation-transfer
experiments. Its C0-C3 class labels are retained as dataset-native labels until
an official class dictionary is available.

## Synthetic Fallback

Run `python scripts/create_synthetic_dataset.py` to generate
`data/raw/synthetic/synthetic_das.h5`. This is synthetic software-test data only.
