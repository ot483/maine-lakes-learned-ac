# Learned atmospheric correction and water-quality products for Sentinel-3 OLCI over Maine lakes

Code for:

> Tal, O., Gray, P., Haëntjens, N., Boss, E. (2026). *A foundation model for atmospheric correction enables statewide water-quality retrieval over optically
> complex inland lakes in Maine*. [journal, DOI to be inserted]

The learned atmospheric correction maps Sentinel-3 OLCI top-of-atmosphere reflectance, ancillary meteorology and solar geometry to
remote-sensing reflectance (R<sub>rs</sub>, 16 bands, 400-779 nm). TabPFN models then map a lake's characteristic R<sub>rs</sub> to chlorophyll-a,
true color, dissolved organic carbon (DOC), CDOM absorption at 440 nm (aCDOM(440)) and Secchi depth. This repository holds the code:
the processing chain, a script that processes one OLCI Level-1 scene end to end, and scripts that refit and verify the models. The fitted
models, the tables they were trained on and the products for 1,538 lakes in and around Maine (2016-2026) are on Harvard Dataverse.

## Contents

| path | content |
|---|---|
| `learned_ac/` | the Python package: Level-1 reader and clean-pixel screen (`olci_l1.py`), model inputs (`features.py`), models and calibration (`models.py`) |
| `scripts/process_scene.py` | one OLCI scene: Level-1 radiance to lake-scene R<sub>rs</sub> and products |
| `scripts/fit_models.py` | refits every model from `data/training` and writes `weights/` |
| `scripts/verify_release.py` | checks that `weights/` reproduces the released R<sub>rs</sub> and products |
| `scripts/weekly_secchi.py` | rebuilds the weekly per-scene Secchi depth from the released lake-scene R<sub>rs</sub> |

On Harvard Dataverse (https://doi.org/10.7910/DVN/QNUIAK):

| path | content |
|---|---|
| `weights/` | the fitted models (joblib), their calibration maps and `manifest.json` (SHA-256 checksums, package versions) |
| `data/training/` | the training tables, in the row order the models were fitted on |
| `data/products/` | the deployed products (see below) |
| `data/examples/` | the first prediction batch of the deployment: 5,000 lake-scene input rows and the R<sub>rs</sub> they produced |

Download `weights/` (1.2 GB) and `data/` (120 MB) into the repository folder, in their original format: Dataverse also offers the CSV
tables as tab-delimited copies, and the scripts read the original CSV files.

## Installation

```
conda env create -f environment.yml
conda activate learned_ac
```

The models were fitted and run with tabpfn 2.0.9, torch 2.5.1 (CUDA 12.1), scikit-learn 1.6.1, numpy 2.4.6 and pandas 2.3.3 on an
NVIDIA RTX 3080. A CUDA GPU is strongly recommended: TabPFN also runs on the CPU, but far more slowly (minutes per few hundred spectra for the 16 correction models).

## Quick start

```
python scripts/verify_release.py --data data --weights weights
python scripts/process_scene.py --l1 <S3A_OL_1_EFR____...SEN3> --lakes data/products/lake_polygons.geojson --weights weights --out scene.csv
```

Level-1 scenes (product type OL_1_EFR) can be downloaded free of charge from the Copernicus Data Space Ecosystem
(https://dataspace.copernicus.eu); unzip the product and pass the `.SEN3` directory. Prefer the reprocessed (`_NT_`) version of a granule
to the near-real-time (`_NR_`) one: they carry different ancillary meteorology, and for one test granule the corrected R<sub>rs</sub> of the two
versions differs by a median 9% (95th percentile 35%). The example takes the acquisition time of each lake from the Level-1 row times;
using the granule start time instead changes R<sub>rs</sub> by about 0.2%.

## The processing chain

1. **Clean pixels** (`olci_l1.py`). Top-of-atmosphere reflectance ρ<sub>t</sub> = π L / (F<sub>0</sub> cos θ<sub>s</sub>) is computed for the 21 bands with
   the per-detector solar irradiance F<sub>0</sub>; solar zenith and meteorology are taken from the nearest tie point. A pixel inside the lake
   outline is kept if ρ<sub>t</sub>(865 nm) ≤ 0.10 and none of the Level-1 flags invalid, cosmetic, duplicated, sun-glint risk, bright or saturated is raised.
2. **Lake-scene input.** The median ρ<sub>t</sub> of the clean pixels (all 21 bands finite and positive), the median ancillary data, the mean
   ephemeris solar zenith over those pixels, airmass and the NIR-difference and NIR-ratio inputs: 49 inputs (`constants.FEATS_AC`).
3. **Learned correction** (`Chain.correct`). Sixteen TabPFN regressors predict log<sub>10</sub> R<sub>rs</sub>(560) and log<sub>10</sub>(R<sub>rs</sub>(λ)/R<sub>rs</sub>(560)) for the other
   15 bands, trained on 2,121 GLORIA matchups.
4. **Characteristic spectrum.** The pixel-weighted 10-90% trimmed mean of a lake's May-October lake-scene spectra (`features.wtrim`).
5. **Products** (`Chain.lake_products`), each with a raw and a calibrated value:

| product | training data | inputs | calibration |
|---|---|---|---|
| chlorophyll-a (µg/L) | 1,530 lakes (WQP, EPA NLA, LAGOS-NE; 52 in Maine) | 22 | quantile map fitted on Maine lakes |
| P(chlorophyll-a > 2.9 µg/L) | same lakes (classifier) | 22 | none |
| full-range chlorophyll-a (µg/L) | 616 well-resolved lakes of all regions | 22 | variance matching |
| true color (Pt-Co) | 1,846 lakes (415 in Maine) | 22 | quantile map fitted on Maine lakes |
| DOC (mg/L) | 1,896 lakes (470 in Maine) | 22 | quantile map |
| aCDOM(440) (m<sup>-1</sup>) | 884 GLORIA matchups | 22 | variance matching |
| Secchi depth (m), characteristic | 347 Maine lakes (lake median of DEP readings) | 28 | quantile map |
| Secchi depth (m), per scene | 11,598 dated DEP readings on 308 lakes | 49 | none |

The per-scene Secchi depth multiplies the lake's characteristic value by exp(0.5 Δ), where Δ is the predicted log departure of the
±7-day composite of lake-scene spectra from the lake's characteristic spectrum (`Chain.scene_secchi`).

A refit with `scripts/fit_models.py` on the same GPU type reproduces the released weights exactly (TabPFN is deterministic with its
default random_state of 0); on other hardware small floating-point differences can occur. Two properties of TabPFN 2.0.9 matter for exact
reproduction: its output changes measurably with input changes as small as 1e-14, so tables must be read with exact float parsing
(`learned_ac.models.read_csv`), and a prediction depends slightly (up to about 0.4%) on which rows are predicted together. The deployment
predicted lake-scenes in batches of 5,000, the lake products of all lakes at once and the Secchi depth in batches of 1,000;
`verify_release.py` repeats these batches and reports the agreement. Both effects are far below the validation errors of the paper.

## Data files

**`data/products/lakes.csv`**: one row per lake with a characteristic spectrum (1,538 lakes; osm_id is the OpenStreetMap way or relation id).
Columns: name, centroid, number of May-October scenes, pooled clean pixels, resolution tier (well-resolved ≥ 1,500 pooled clean pixels,
intermediate 300-1,500, marginal < 300), optical water type (Wei et al. 2016, 2022), the characteristic R<sub>rs</sub> (sr<sup>-1</sup>) and each product
raw and calibrated (`_cal`).

**`data/products/lake_scene_rrs.parquet`**: the corrected R<sub>rs</sub> of every lake-scene (655,116 rows on 1,583 lakes, 2016-2026), with
the number of clean pixels and the product name of the scene. Each lake and granule appears once: where both the near-real-time and the
reprocessed version of a granule had been processed, only the reprocessed one is kept (the products were computed after this step).

**`data/products/secchi_weekly.parquet`**: weekly per-scene Secchi depth (±7-day composites centred on Thursdays, May-October; 185,513
lake-weeks on 1,498 lakes).

**`data/products/lake_polygons.geojson`**: the lake outlines used for extraction (© OpenStreetMap contributors, ODbL).

**`data/training/`**: `ac_matchups.csv` (GLORIA sites, inputs and in-situ R<sub>rs</sub>, the Maine-latitude test set and cross-validation folds of
the paper); `chl_matrix.csv`, `true_color_matrix.csv`, `doc_matrix.csv`, `acdom_matrix.csv`, `chl_fullrange_matrix.csv` (22 inputs, label,
lake group); `secchi_matrix.csv` (28 inputs; labelled and prediction-only lakes); `secchi_scene_matrix.csv` (53 inputs of the dated readings).

## Licences and sources

Code: MIT licence (`LICENSE`). Data products and training tables (Dataverse deposit): Creative Commons Attribution 4.0 International
(CC BY 4.0, `LICENSE-DATA` in the deposit); the lake outlines remain under the ODbL of OpenStreetMap.
The fitted models contain the weights of the TabPFN v2 foundation model (Hollmann et al., 2025, Nature 637, 319-326), redistributed here
under the Prior Labs licence (https://github.com/PriorLabs/TabPFN), which is Apache 2.0 with an attribution requirement: this work is
Built with TabPFN, and use of the weights is subject to that licence.
The training labels derive from GLORIA (Lehmann et al., 2023), the EPA National Lakes Assessment, the Water Quality Portal, LAGOS-NE
(Soranno et al., 2017) and the Maine DEP and Lake Stewards of Maine lake data; please cite these sources when using the training tables.
