# PrecipitationRefinement

Deep-learning refinement of GenCast precipitation forecasts over India during the
June–September (JJAS) monsoon season. The models take two consecutive 12-hourly GenCast
(1°) precipitation forecasts and learn to correct them towards GPM IMERG
observations, over a domain of 5–40°N, 60–100°E (36 × 41 grid).

This repository is the code accompanying the paper:

> **Deep learning based refinement of GenCast day-1 rainfall forecasts for the Indian Summer Monsoon using IMERG**
>
> Pratham Bhanushali, Sreyasi Biswas and Vishal Dixit

It contains the data-preparation
tools, datasets, model architectures, training loop and the analysis notebook used
to produce the figures. Input data, trained checkpoints and inference outputs are
**not** included (see [Data](#data)).

## Repository layout

```
run.py                      Entry point: trains one model (example configuration)
model_training.sh           SLURM job script used to launch run.py on the cluster
Versions/jjas.py            jjas_main(): data split, data loaders and training run
                            (also jjas_kfold() for k-fold cross-validation)
train_refinement_model.py   Training loop (Adam, MSE loss, early stopping, MLflow logging)
DatasetVariations/
  jjas_dataset.py           JJASDataset: one sample per ensemble member and forecast
  jjas_dataset_mean.py      JJASDatasetMean: same, using the ensemble mean (used in the paper)
Models/
  model.py                  RefinementModel (ConvLSTM)
  Model_components/         ConvLSTM cell, TrajGRU, U-Net, CNN-LSTM
cust_types.py               Scaling options: NoScaling, GlobalMax, BoxCox, GridwiseAnomaly
logger_config.py            Console and file logging
models.csv                  Hyperparameters and checkpoint paths of the trained models
model_dict.py               Loads models.csv as a DataFrame
data_download/              ERA5 download and regridding tools, IMERG/IMDAA preparation
notebooks/
  final_10year_notebook.ipynb   Inference on the trained models, evaluation and paper figures
```

## Pipeline

1. **Inputs for GenCast.** `data_download/download_preprocess_era.py` downloads ERA5
   from the Copernicus CDS and (optionally) formats it as GenCast input.
   `data_download/era_res_changer.py` regrids 0.25° files to 1° with CDO, using
   `grid.txt` (1°) or `0p25grid.txt` (0.25°) as the target grid:
   ```bash
   python data_download/download_preprocess_era.py --start-date 2018-05-31 --end-date 2018-10-06 --download-dir era5_2018 --process-for-gencast
   python data_download/era_res_changer.py -i <file_0p25.nc> -g data_download/grid.txt --no-fzf
   ```
   The `--reference-file` for `era_res_changer.py` (land–sea mask and surface geopotential)
   is GenCast's 1° example dataset `source-era5_date-2019-03-29_res-1.0_levels-13_steps-01.nc`,
   available from the DeepMind GraphCast/GenCast data bucket.
2. **Forecasts.** GenCast ensemble forecasts are produced for each JJAS season (not part of this repo).
3. **Targets.** IMERG precipitation is resampled to 12-hourly totals and regridded to 1°
   (`data_download/imerg_data_preparation.ipynb`).
4. **Training.** `python run.py` (or `sbatch model_training.sh`). Hyperparameters used for each
   trained model are listed in `models.csv`. Data is split 80/20 into train/validation with a fixed
   seed (42), and runs are tracked with MLflow (`mlruns/`).
5. **Evaluation and figures.** `notebooks/final_10year_notebook.ipynb` runs inference with the
   trained ConvLSTM, TrajGRU and U-Net models (with and without GlobalMax scaling) and produces
   the figures and tables.

## Setup

Python 3 with:

```
torch torchinfo numpy pandas xarray netCDF4 dask scipy scikit-learn mlflow tqdm psutil typer cdsapi
# notebook only:
matplotlib seaborn cartopy geopandas regionmask jupyter
```

`era_res_changer.py` also needs [CDO](https://code.mpimet.mpg.de/projects/cdo) on the `PATH`.
ERA5 downloads need a CDS API key (`~/.cdsapirc`).

## Data

File paths in `Versions/jjas.py`, `DatasetVariations/`, `logger_config.py`, `model_dict.py` and the
notebook point to the original HPC cluster (`/scratch/...`). Update them to your local copies
before running anything.

Data sources:
- **GenCast**: forecasts generated with DeepMind's GenCast at 1° resolution.
- **ERA5**: Copernicus Climate Data Store.
- **IMERG**: NASA GPM IMERG precipitation.

## License and citation

Please cite the accompanying paper when using this code.
