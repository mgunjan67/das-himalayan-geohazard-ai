# Dataset Search Notes, 2026-07-06

Goal: find public data that could strengthen the project toward operational DAS-only landslide or mass-movement prediction.

## Search Outcome

I searched for public DAS landslide, rockfall, debris-flow, and avalanche datasets with event labels. I did not find a clearly downloadable third public DAS landslide occurrence-prediction dataset with independent event-level labels comparable to Hollin Hill.

Non-DAS landslide image or remote-sensing datasets were not selected because they would not test DAS-only prediction. The Fluelapass DAS avalanche paper is scientifically adjacent and useful as evidence that DAS can detect natural mass movement, but I did not find a public data download linked from the paper during this search.

## Dataset Downloaded

Selected source: Brienz EnviDat DOI `10.16904/envidat.541`, because it is public DAS mass-movement data with collapse-window context and is already scientifically aligned with the manuscript's external transfer section.

Downloaded subset:

- Local folder: `data/raw/brienz_collapse_window/data/input/input_pixelate/`
- Catalog: `data/raw/brienz_collapse_window/download_catalog.csv`
- Summary: `data/raw/brienz_collapse_window/download_summary.json`
- Files: 31 HDF5 files
- Date window: 2023-06-14 01:46:11.520000 through 2023-06-16 22:02:11.520000
- Size: 1,066,661,888 bytes, or 0.993 GiB
- Inspected HDF5 dataset: `/csd_phase_pixelated`, shape `400 x 3 x 64 x 448`, dtype `uint8`

## Interpretation

This subset can support additional Brienz collapse-window representation or event-replay experiments. It cannot by itself prove Hollin Hill operational DAS-only landslide prediction, because it is a different site/process and uses Brienz compact input-pixelate products rather than a multi-event Hollin-style DAS landslide benchmark.
