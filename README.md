# Transformer-based measure–correlate–predict for wind resource assessment

This joint ASU MAE 551 and MAE 579 final project uses a PyTorch attention model to reconstruct long-term hourly wind from a short measurement campaign. It compares the reconstruction with a two-reference linear MCP baseline and estimates turbine energy using four Vestas power curves.

## Set up a fresh computer

1. Download or clone the full project and open a terminal in the directory containing the three notebooks. Keep the included CSVs and source manifest in `downloaded_datasets/turbine_curves/`. On Windows, use a short project path such as `C:\work\wind-mcp`.
2. Install 64-bit Python 3.13 and create a virtual environment. Run the commands for your platform from the project directory.

   **Windows, PowerShell**

   ```powershell
   py -3.13 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install --upgrade pip
   .\.venv\Scripts\python.exe -m pip install -r requirements-wind.txt
   .\.venv\Scripts\python.exe -m jupyterlab
   ```

   **macOS or Linux**

   ```bash
   python3.13 -m venv .venv
   .venv/bin/python -m pip install --upgrade pip
   .venv/bin/python -m pip install -r requirements-wind.txt
   .venv/bin/python -m jupyterlab
   ```

   For NVIDIA GPU training, install the CUDA build of PyTorch into the same environment before installing the requirements. CPU execution works for all three notebooks. Full training is much faster with CUDA. [PyTorch installation selector](https://pytorch.org/get-started/locally/)

3. If the complete ERA5 cache is already included in `downloaded_datasets/wind_only/era5/`, continue to the notebooks. Otherwise, sign in to Copernicus Climate Data Store, accept the terms for the ERA5 hourly time-series dataset, and copy the API URL and your personal access token into `.cdsapirc` in your home directory. Keep this file outside the project. AZMet originals are downloaded separately by notebook 1. [CDS API setup](https://cds.climate.copernicus.eu/en/how-to-api) · [ERA5 dataset terms](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels-timeseries?tab=download)

## Run the notebooks in order

In JupyterLab, open each notebook from the project root, select the **Python 3 (ipykernel)** kernel from the environment above, and choose **Run → Run All Cells**. Wait for each notebook to finish before opening the next one. In VS Code, open the project folder and select the `.venv` Python interpreter as the notebook kernel.

| Notebook | What to check |
| --- | --- |
| [1. Import and clean data](1_import-and-clean-data.ipynb) | Downloads or verifies the AZMet and ERA5 originals and writes cleaned Parquet files, metadata, and quality tables under `analyses_output_files/wind_pipeline/`. Confirm the ERA5 coverage message is `True` before training. |
| [2. Train the model](2_model-training.ipynb) | Uses a 12-month campaign by default. The best checkpoint and validation CSVs are written to `analyses_output_files/model/campaign_12mo/`. The last cell prints the timestamped checkpoint it writes to `previous models/`. |
| [3. Reconstruct and evaluate wind](3_wind-resource-analyses.ipynb) | Loads the newest archived checkpoint by default. For a particular run, paste its filename from notebook 2 into `MODEL_SELECTION`. Tables and figures go to a checkpoint-specific subfolder of `analyses_output_files/evaluation/`. |

For a quick installation check, set `MAX_TRAINING_STEPS = 2`, `VALIDATION_INTERVAL = 1`, and `N_VALIDATION_EPISODES = 4` in notebook 2 before running it. Restore those settings for a full training run.

## Reproduce the report evaluation

After notebook 1, notebook 3 can use the archived `L27-1_FULL_2026-12-01_20-56-44_165700.pt` checkpoint, if included. Set `MODEL_SELECTION` to that exact filename. Use the default az15 target, az06 and az26 references, January 1, 2013 campaign start, trained context count, and enabled speed calibration. Leave `CAMPAIGN_MONTHS = None` to load the checkpoint's three-month campaign length.

To train a new L27-1 checkpoint, use `CAMPAIGN_MONTHS = (3,)`, `N_CONTEXT = 256`, `N_QUERY = 512`, `ENERGY_LOSS_WEIGHT = 0.5`, and `SEASONAL_OBJECTIVE_WEIGHT = 0.25` in notebook 2. Give the checkpoint and validation CSVs a separate output folder by updating their three path settings. For the report's two-model comparison, set `COMMON_HOLDOUT_MONTHS = 12` for both L27-1 and L27-23. For the L27-1 versus MCP figures and discussion, use `COMMON_HOLDOUT_MONTHS = None` to exclude the three-month campaign.

## Optional Taguchi sweep

Run notebook 1 first. With the project environment active, use `python run_taguchi.py` to run or resume the 27-row screening sweep. On Windows, `Run Taguchi.cmd` also starts the sweep with an installed Python. Use `--list` to view the run order, `--start L27-12` to start at a specific row, or `--only L27-4 L27-18 --steps 10000` to select runs and change the training budget. Resume with the same budget to skip completed rows. Press **Ctrl+C** to stop.

The default 2,000-update sweep writes its summary to `analyses_output_files/taguchi/steps-2000/summary.csv` and archives checkpoints in `previous models/`. The Taguchi evaluation and full-model comparison scripts write to `analyses_output_files/taguchi_evaluation/` and `analyses_output_files/full_model_comparison/`, respectively.

The report and presentation are in `Reports and Figures/`, with supporting files in its `figures/` and `references/` subfolders. Older standalone model and evaluation outputs are in `analyses_output_files/archive/`. Run the existing Python tests with `python -m unittest discover -s tests -v` from the project root.
