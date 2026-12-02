"""Run notebook 3 on the Taguchi checkpoints and combine its report metrics.

Run with the Python environment used for the notebooks:
    python evaluate_taguchi.py
    python evaluate_taguchi.py --list
    python evaluate_taguchi.py --only L27-1

Keeps notebook 3's calibration and other defaults, except figure exports are
disabled and COMMON_HOLDOUT_MONTHS=12 gives all runs the same exclusion window.
These are evaluation metrics from notebook 3, not notebook 2's training history.
"""

import argparse
import asyncio
import copy
from pathlib import Path
import sys
import traceback

import nbformat
from nbclient import NotebookClient
import pandas as pd


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / 'analyses_output_files' / 'taguchi_evaluation'


class LoggedNotebook(NotebookClient):
    def __init__(self, notebook, log):
        super().__init__(notebook, kernel_name='python3', timeout=7200)
        self.stream_log = log

    def process_message(self, msg, cell, cell_index):
        if msg['msg_type'] == 'stream':
            self.stream_log.write(msg['content']['text'])
        return super().process_message(msg, cell, cell_index)


def main(argv=None):
    if sys.platform == 'win32':
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps', type=int, default=2000,
                        help='Select archived S<steps> checkpoints (default: 2000).')
    parser.add_argument('--only', nargs='+', help='Evaluate selected run IDs only.')
    parser.add_argument('--list', action='store_true', help='Preview without executing.')
    parser.add_argument('--figures', action='store_true', help='Also export report figures.')
    args = parser.parse_args(argv)
    design = pd.read_csv(ROOT / 'taguchi_runs.csv', encoding='utf-8-sig')
    if args.only:
        unknown = set(args.only) - set(design['Run ID'])
        if unknown:
            parser.error(f'Unknown run IDs: {sorted(unknown)}')
        design = design[design['Run ID'].isin(args.only)]

    # Require one exact checkpoint per row; never accidentally use the older L27-1.
    jobs = []
    for row in design.to_dict('records'):
        matches = sorted((ROOT / 'previous models').glob(f'{row["Run ID"]}_S{args.steps}_*.pt'))
        if len(matches) != 1:
            parser.error(f'{row["Run ID"]}: expected one S{args.steps} checkpoint, found {len(matches)}.')
        jobs.append((row, matches[0]))
    if args.list:
        for row, checkpoint in jobs:
            print(f'{row["Run ID"]}: {checkpoint.name}')
        return 0

    source = nbformat.read(ROOT / '3_wind-resource-analyses.ipynb', as_version=4)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    combined = OUTPUT / ('combined_validation_metrics.csv' if not args.only
                         else 'selected_validation_metrics.csv')
    tables, failed = [], []
    # Start a fresh summary; each success updates it so partial results survive.
    combined.unlink(missing_ok=True)
    for index, (row, checkpoint) in enumerate(jobs, 1):
        run_id = row['Run ID']
        print(f'[{index}/{len(jobs)}] {run_id}: {checkpoint.name}', flush=True)
        run_dir = OUTPUT / run_id
        run_dir.mkdir(exist_ok=True)
        notebook = copy.deepcopy(source)
        config = next(cell for cell in notebook.cells if cell.cell_type == 'code')
        if 'MODEL_SELECTION =' not in config.source:
            raise RuntimeError('Cannot identify notebook 3 parameter cell.')
        overrides = dict(MODEL_SELECTION=checkpoint.name,
                         MODEL_ARCHIVE_FOLDER=str(ROOT / 'previous models'),
                         OUTPUT_FOLDER=str(run_dir), CAMPAIGN_MONTHS=None,
                         COMMON_HOLDOUT_MONTHS=12, SAVE_REPORT_FIGURES=args.figures)
        config.source += '\n\n' + '\n'.join(f'{k} = {v!r}' for k, v in overrides.items())
        metrics_path = run_dir / 'report_metrics.csv'
        notebook.cells.append(nbformat.v4.new_code_cell(
            f'report_metrics.to_csv({str(metrics_path)!r}, index=False)'))
        with (run_dir / 'evaluation.log').open('w', encoding='utf-8', buffering=1) as log:
            try:
                LoggedNotebook(notebook, log).execute(cwd=str(ROOT))
                metrics = pd.read_csv(metrics_path)
                for key, value in reversed(list(row.items())):
                    metrics.insert(0, key, value)
                tables.append(metrics)
                stage = combined.with_suffix('.tmp')
                pd.concat(tables, ignore_index=True).to_csv(stage, index=False)
                stage.replace(combined)
            except Exception as exc:
                traceback.print_exc(file=log)
                failed.append(run_id)
                print(f'  FAILED: {type(exc).__name__}: {exc}\n'
                      f'  Full log: {run_dir / "evaluation.log"}', flush=True)
    print(f'Completed {len(tables)}/{len(jobs)} models.', flush=True)
    if tables:
        print(f'Combined metrics: {combined}', flush=True)
    if failed:
        print(f'Failed runs: {", ".join(failed)}', flush=True)
    return int(bool(failed))


if __name__ == '__main__':
    sys.exit(main())
