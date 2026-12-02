"""Compare full L27-1 with the latest full L27-23 notebook-3 evaluation."""
import asyncio
import json
from pathlib import Path
import sys

import nbformat
import pandas as pd

from evaluate_taguchi import LoggedNotebook

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'analyses_output_files' / 'full_model_comparison'
REFERENCE = ROOT / 'analyses_output_files/evaluation/2026-12-02_10-14-36_327738_campaign_calibrated'


def main():
    if sys.platform == 'win32':
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    OUT.mkdir(parents=True, exist_ok=True)
    reference_meta = json.loads((REFERENCE / 'run_parameters_and_metadata.json').read_text())
    parameters = reference_meta['parameters']
    checkpoint = next((ROOT / 'previous models').glob('L27-1_FULL_*.pt'))
    notebook = nbformat.read(ROOT / '3_wind-resource-analyses.ipynb', as_version=4)
    config = next(cell for cell in notebook.cells if cell.cell_type == 'code')
    overrides = {key: value for key, value in parameters.items()
                 if key not in {'CHECKPOINT_PATH', 'OUT', 'OUTPUT_FOLDER', 'MODEL_SELECTION'}}
    overrides.update(MODEL_SELECTION=checkpoint.name, MODEL_ARCHIVE_FOLDER=str(ROOT / 'previous models'),
                     OUTPUT_FOLDER=str(OUT), CAMPAIGN_MONTHS=None,
                     COMMON_HOLDOUT_MONTHS=12, SAVE_REPORT_FIGURES=False)
    config.source += '\n\n' + '\n'.join(f'{k} = {v!r}' for k, v in overrides.items())
    marker = OUT / 'l27_1_evaluation_folder.txt'
    notebook.cells.append(nbformat.v4.new_code_cell(
        f'Path({str(marker)!r}).write_text(str(OUT.resolve()), encoding="utf-8")'))
    print('Evaluating full L27-1 on the same exclusion window as full L27-23.', flush=True)
    with (OUT / 'L27-1_evaluation.log').open('w', encoding='utf-8', buffering=1) as log:
        LoggedNotebook(notebook, log).execute(cwd=str(ROOT))
    first = Path(marker.read_text(encoding='utf-8'))
    rows, seasons = [], []
    for name, folder in [('L27-1 FULL', first), ('L27-23 FULL', REFERENCE)]:
        metrics = pd.read_csv(folder / 'report_metrics.csv').query("method == 'NN'").iloc[0].to_dict()
        seasonal = pd.read_csv(folder / 'seasonal_energy_accuracy.csv').query("method == 'NN'")
        metrics.update(model=name, seasonal_mean_absolute_energy_error_pct=seasonal.absolute_energy_error_pct.mean())
        rows.append(metrics)
        seasons.append(seasonal.assign(model=name))
    comparison = pd.DataFrame(rows).set_index('model')
    assert comparison.hours.nunique() == 1
    assert comparison.accuracy_exclusion_end_utc.nunique() == 1
    comparison.to_csv(OUT / 'comparison_metrics.csv')
    pd.concat(seasons, ignore_index=True).to_csv(OUT / 'seasonal_comparison.csv', index=False)
    (OUT / 'source_folders.json').write_text(json.dumps({'L27-1 FULL': str(first), 'L27-23 FULL': str(REFERENCE)}, indent=2))
    print(comparison[['hours', 'campaign_months', 'best_step', 'wasserstein_mps', 'rmse_mps', 'bias_mps',
                      'mean_absolute_energy_error_pct', 'seasonal_mean_absolute_energy_error_pct',
                      'calm_fraction_error', 'p99_error_mps']].round(5).to_string())


if __name__ == '__main__':
    main()
