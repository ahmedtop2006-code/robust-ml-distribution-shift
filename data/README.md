# Data

Data files are **not** committed to this repository. They are downloaded from the US Census Bureau through the `folktables` package.

## Source
- Dataset: ACSIncome (Ding et al., 2021, *Retiring Adult: New Datasets for Fair Machine Learning*, NeurIPS)
- Package: https://github.com/socialfoundations/folktables
- Underlying data: American Community Survey (ACS) Public Use Microdata Sample (PUMS)

## How to download
Downloading code will be added in `src/data_loading.py` (Phase 1). Files are saved to `data/raw/`.

## Notes
- `raw/` — original downloaded files, never edited.
- `processed/` — derived data produced by code in this repository.
- Survey weights are not used in modelling; results describe the sample, not the US population.
