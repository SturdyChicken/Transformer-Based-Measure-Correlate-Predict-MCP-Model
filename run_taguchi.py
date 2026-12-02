"""Run notebook 2 for each requested Taguchi row in a separate kernel."""

import argparse
import copy
import csv
import json
import os
import re
import shutil
import sys
import tempfile
import time
import traceback
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import nbformat
from nbclient import NotebookClient


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'analyses_output_files' / 'taguchi'
ARCHIVE = ROOT / 'previous models'
DESIGN = ROOT / 'taguchi_runs.csv'
FIELDS = ('Run ID', 'Months', 'N_Context', 'N_Query', 'W_E', 'W_S')
SUMMARY_FIELDS = (*FIELDS, 'status', 'max_steps', 'best_step', 'resource_score',
                  'elapsed_seconds', 'checkpoint', 'attempt', 'error')


class LoggedNotebook(NotebookClient):
    def __init__(self, notebook, log):
        super().__init__(notebook, kernel_name='python3', timeout=7200)
        self.stream_log = log

    def process_message(self, msg, cell, cell_index):
        if msg['msg_type'] == 'stream':
            text = msg['content']['text']
            self.stream_log.write(text)
            print(text, end='', flush=True)
        return super().process_message(msg, cell, cell_index)


def read_design():
    with DESIGN.open(encoding='utf-8-sig', newline='') as source:
        reader = csv.DictReader(source)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError(f'Expected columns {", ".join(FIELDS)} in {DESIGN.name}.')
        rows = list(reader)
    ids = [row['Run ID'] for row in rows]
    if not ids or any(not re.fullmatch(r'L27-[1-9][0-9]*', item or '') for item in ids):
        raise ValueError('Use run IDs such as L27-1.')
    if len(ids) != len(set(ids)):
        raise ValueError('Run IDs must be unique.')
    for row in rows:
        training_parameters(row)
    return rows


def training_parameters(row):
    months = int(row['Months'])
    context = int(row['N_Context'])
    query = int(row['N_Query'])
    energy = float(row['W_E'])
    seasonal = float(row['W_S'])
    if months not in (3, 6, 12) or min(context, query) < 1:
        raise ValueError(f'{row["Run ID"]}: invalid campaign, context or query size.')
    if not 0 <= energy < float('inf') or not 0 <= seasonal <= 1:
        raise ValueError(f'{row["Run ID"]}: invalid energy or seasonal weight.')
    return dict(CAMPAIGN_MONTHS=(months,), N_CONTEXT=context, N_QUERY=query,
                ENERGY_LOSS_WEIGHT=energy, SEASONAL_OBJECTIVE_WEIGHT=seasonal)


@contextmanager
def sweep_lock(path):
    """Allow one GPU sweep per workspace. The OS releases the lock on exit."""
    with path.open('a+b') as handle:
        if os.name == 'nt':
            import msvcrt
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError('A Taguchi sweep is already running in this workspace.') from exc
        else:
            import fcntl
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError('A Taguchi sweep is already running in this workspace.') from exc
        yield


@contextmanager
def stay_awake():
    if os.name != 'nt':
        yield
        return
    import ctypes
    set_state = ctypes.windll.kernel32.SetThreadExecutionState
    set_state.argtypes = (ctypes.c_uint,)
    set_state.restype = ctypes.c_uint
    continuous, system_required = 0x80000000, 0x00000001
    enabled = set_state(continuous | system_required)
    if enabled:
        print('Windows idle sleep is paused while this sweep runs.', flush=True)
    else:
        print('Could not pause Windows idle sleep. Check plugged-in sleep settings.', flush=True)
    try:
        yield
    finally:
        if enabled:
            set_state(continuous)


def result_path(batch, row):
    return batch / row['Run ID'] / 'result.json'


def read_result(batch, row):
    path = result_path(batch, row)
    record = json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {}
    if record.get('status') == 'ready':
        record['status'] = ('completed' if (ARCHIVE / record['checkpoint']).is_file()
                            else 'interrupted')
    return record


def write_result(batch, row, record):
    path = result_path(batch, row)
    stage = path.with_suffix('.tmp')
    stage.write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
    stage.replace(path)


def write_summary(batch, rows, steps):
    path = batch / 'summary.csv'
    stage = path.with_suffix('.tmp')
    with stage.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS, extrasaction='ignore')
        writer.writeheader()
        for row in rows:
            record = read_result(batch, row)
            if record.get('settings') != row:
                record = {'status': 'pending'}
            writer.writerow({**row, 'max_steps': steps, **record})
    try:
        stage.replace(path)
    except PermissionError:
        print(f'Could not refresh {path.name}. Close it in Excel to allow updates.', flush=True)


def experiment_notebook(source, overrides):
    notebook = copy.deepcopy(source)
    config = next(cell for cell in notebook.cells if cell.cell_type == 'code')
    if 'MAX_TRAINING_STEPS' not in config.source:
        raise RuntimeError('Could not identify notebook 2’s parameter cell.')
    config.source += '\n\n' + '\n'.join(f'{key} = {value!r}' for key, value in overrides.items())
    archive = [cell for cell in notebook.cells if cell.get('id') == 'archive-best-checkpoint']
    if len(archive) != 1:
        raise RuntimeError('Could not identify notebook 2’s checkpoint archive cell.')
    notebook.cells.remove(archive[0])
    return notebook


def train_row(source, row, steps, batch, rows):
    run_id = row['Run ID']
    run_dir = batch / run_id
    run_dir.mkdir(exist_ok=True)
    attempt = Path(tempfile.mkdtemp(prefix='run-', dir=run_dir))
    checkpoint = attempt / 'best.pt'
    metrics = attempt / 'validation.csv'
    overrides = {
        **training_parameters(row), 'MAX_TRAINING_STEPS': steps, 'DEVICE': 'cuda',
        'CHECKPOINT_PATH': str(checkpoint), 'VALIDATION_METRICS_PATH': str(metrics),
        'VALIDATION_SEASONAL_METRICS_PATH': str(attempt / 'seasonal.csv'),
    }
    record = {'settings': row, 'status': 'running', 'attempt': str(attempt.relative_to(ROOT))}
    write_result(batch, row, record)
    write_summary(batch, rows, steps)
    started = time.perf_counter()
    with (attempt / 'training.log').open('w', encoding='utf-8', buffering=1) as log:
        log.write(json.dumps(overrides, indent=2) + '\n')
        try:
            notebook = experiment_notebook(source, overrides)
            LoggedNotebook(notebook, log).execute(cwd=str(ROOT))
            with metrics.open(encoding='utf-8', newline='') as handle:
                best = min(csv.DictReader(handle), key=lambda result: float(result['resource_score']))
            timestamp = datetime.now(ZoneInfo('America/Phoenix')).strftime('%Y-%m-%d_%H-%M-%S_%f')
            name = f'{run_id}_S{steps}_{timestamp}.pt'
            record.update(status='ready', checkpoint=name, best_step=int(best['step']),
                          resource_score=float(best['resource_score']),
                          elapsed_seconds=round(time.perf_counter() - started, 2))
            # Publish the manifest first. The atomic archive rename commits the result.
            write_result(batch, row, record)
            ARCHIVE.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix='.taguchi-', dir=ARCHIVE) as stage:
                staged = Path(stage) / 'best.pt'
                shutil.copyfile(checkpoint, staged)
                staged.replace(ARCHIVE / name)
            print(f'Saved {name}', flush=True)
            return True
        except (KeyboardInterrupt, Exception) as exc:
            traceback.print_exc(file=log)
            if read_result(batch, row).get('status') != 'completed':
                record.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed',
                              elapsed_seconds=round(time.perf_counter() - started, 2),
                              error=type(exc).__name__)
                record.pop('checkpoint', None)
                write_result(batch, row, record)
            if isinstance(exc, KeyboardInterrupt):
                raise
            print(f'{run_id} failed. See {attempt / "training.log"}', flush=True)
            return False
        finally:
            write_summary(batch, rows, steps)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--start', metavar='RUN_ID', help='Start at this row and continue in table order.')
    selection.add_argument('--only', nargs='+', metavar='RUN_ID', help='Run only these rows in table order.')
    parser.add_argument('--steps', type=int, default=2000, help='Maximum updates per row (default 2000).')
    parser.add_argument('--list', action='store_true', help='Show the experiment table without training.')
    args = parser.parse_args(argv)
    rows = read_design()
    ids = [row['Run ID'] for row in rows]
    requested = args.only or ([args.start] if args.start else [])
    unknown = set(requested) - set(ids)
    if unknown or args.steps < 1:
        parser.error(f'Unknown run IDs: {", ".join(sorted(unknown))}' if unknown else '--steps must be positive.')
    if args.list:
        for row in rows:
            print('  '.join(row[field] for field in FIELDS))
        return 0
    picked = rows[ids.index(args.start):] if args.start else rows
    if args.only:
        picked = [row for row in rows if row['Run ID'] in requested]
    source = nbformat.read(ROOT / '2_model-training.ipynb', as_version=4)
    RESULTS.mkdir(parents=True, exist_ok=True)
    batch = RESULTS / f'steps-{args.steps}'
    with sweep_lock(RESULTS / 'sweep.lock'), stay_awake():
        batch.mkdir(exist_ok=True)
        write_summary(batch, rows, args.steps)
        failures = []
        try:
            for index, row in enumerate(picked, 1):
                run_id = row['Run ID']
                record = read_result(batch, row)
                if record.get('settings') == row and record.get('status') == 'completed':
                    print(f'[{index}/{len(picked)}] {run_id} already saved, skipping.', flush=True)
                    continue
                print(f'[{index}/{len(picked)}] {run_id}  {training_parameters(row)}', flush=True)
                if not train_row(source, row, args.steps, batch, rows):
                    failures.append(run_id)
        except KeyboardInterrupt:
            print('\nStopped. Run the launcher again to retry the interrupted row and continue.', flush=True)
            return 130
        print(f'Summary: {batch / "summary.csv"}', flush=True)
        if failures:
            print('Rows to retry: ' + ', '.join(failures), flush=True)
        return int(bool(failures))


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError) as error:
        sys.exit(str(error))
