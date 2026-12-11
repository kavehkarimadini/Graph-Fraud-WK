"""Validation-only hyperparameter tuning for (model, dataset) pairs without paper settings.

Policy (see ``utils/hparams.py``): a model uses its paper's hyperparameters on the
datasets its paper evaluates; on every other benchmark dataset its
hyperparameters are chosen here and saved to ``configs/tuned/<Model>/<dataset>.json``,
which the ``*_main.py`` scripts and ``utils.notebook_runner`` then load automatically.

Selection protocol:
  * train_ratio 0.4 (the 40/20/40 protocol split),
  * every trial runs on the five benchmark seeds,
  * trials are ranked by mean validation AUPRC (average precision; ties: lower std),
  * test metrics are never read.
Trial 0 is always the current (untuned) default configuration, so the tuned
config is never worse than the default on validation.

Run limits: every (trial, seed) run is a separate worker process under the same
OOT / OOM guard as the benchmark runs (``utils.run_guard``: 6 h, 110 GiB by
default). A stopped run fails its trial with error ``OOT`` or ``OOM``; the sweep
continues with the next trial.

Usage (repo root):
  python tune_hparams.py --list                                   # policy matrix + status
  python tune_hparams.py --model BWGNN --dataset elliptic --gpu 0
  python tune_hparams.py --model GGCN --dataset yelpchi,amazon --n_trials 30
  python tune_hparams.py --all --gpu 0                            # every pair that needs tuning
  python tune_hparams.py --all --skip_dataset tsocial --resume    # continue an interrupted sweep
"""
from __future__ import print_function

import argparse
import gc
import importlib
import importlib.util
import itertools
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from datetime import datetime

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from utils import notebook_runner as nr  # noqa: E402
from utils.hparam_spaces import search_space  # noqa: E402
from utils.split import validation_only  # noqa: E402
from utils.hparams import (  # noqa: E402
    BENCHMARK_SEEDS, DATASETS, MODE_ENV, PAPER_EVALUATED, PRUNED_ERROR, REPO_ROOT,
    TUNING_N_TRIALS, TUNING_TRAIN_RATIO, canonical_dataset, needs_tuning, policy_table,
    static_meta, tuned_path, validate_trial, validate_tuned_record,
)

# Tuning builds its starting point from the runner defaults: ignore any stored tuned record.
os.environ[MODE_ENV] = 'tuning'
LOG_DIR = os.path.join(REPO_ROOT, 'tuning_logs')
SELECTION_METRIC = 'auprc'   # validation metric that ranks trials (the mains early-stop on it too)

# model -> (notebook_runner defaults function, module with ``train(args)``)
MODELS = {
    'AMNet': ('_amnet_defaults', 'algorithms.AMNet.AMNet_main'),
    'APF': ('_apf_defaults', 'algorithms.APF.APF_main'),
    'BSL': ('_bsl_defaults', 'algorithms.BSL.BSL_main'),
    'BWGNN': ('_bwgnn_defaults', 'algorithms.BWGNN.BWGNN_main'),
    'CAREGNN': ('_caregnn_defaults', 'algorithms.CAREGNN.CAREGNN_main'),
    'CGNN': ('_cgnn_defaults', 'algorithms.CGNN.CGNN_main'),
    'COFRAUD': ('_cofraud_defaults', 'algorithms.COFRAUD.COFRAUD_main'),
    'DGAGNN': ('_dgagnn_defaults', 'algorithms.DGAGNN.DGAGNN_main'),
    'FRAUDRE': ('_fraudre_defaults', 'algorithms.FRAUDRE.FRAUDRE_main'),
    'GAGA': ('_gaga_defaults', 'algorithms.GAGA.GAGA_main'),
    'GDN': ('_gdn_defaults', 'algorithms.GDN.GDN_main'),
    'GFGAD': ('_gfgad_defaults', 'algorithms.GFGAD.GFGAD_main'),
    'GGCN': ('_ggcn_defaults', 'algorithms.GGCN.GGCN_main'),
    'GHRN': ('_ghrn_defaults', 'algorithms.GHRN.GHRN_main'),
    'GLHAD': ('_glhad_defaults', 'algorithms.GLHAD.GLHAD_main'),
    'GraphConsis': ('_graphconsis_defaults', 'algorithms.GraphConsis.supervised_train'),
    'H2FDetector': ('_h2fdetector_defaults', 'algorithms.H2FDetector.H2FDetector_main'),
    'H2IDE': ('_h2ide_defaults', 'algorithms.H2IDE.H2IDE_main'),
    'IGSL': ('_igsl_defaults', 'algorithms.IGSL.IGSL_main'),
    'PCGNN': ('_pcgnn_defaults', 'algorithms.PCGNN.PCGNN_main'),
    'PMP': ('_pmp_defaults', 'algorithms.PMP.PMP_main'),
    'SEC_GFD': ('_sec_gfd_defaults', 'algorithms.SEC_GFD.SEC_GFD_main'),
    'SparseGAD': ('_sparsegad_defaults', 'algorithms.SparseGAD.SparseGAD_main'),
    'SplitGNN': ('_splitgnn_defaults', 'algorithms.SplitGNN.SplitGNN_main'),
    'TAM': ('_tam_defaults', 'algorithms.TAM.TAM_main'),
}
assert set(MODELS) == set(PAPER_EVALUATED), 'MODELS and PAPER_EVALUATED must list the same models'

DATASET_FILES = {
    'yelpchi': 'YelpChi.mat', 'amazon': 'Amazon.mat', 'tfinance': 'tfinance',
    'tsocial': 'tsocial', 'elliptic': 'elliptic_bitcoin_dataset', 'comp': 'comp.dgl',
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', type=str, default=None, help='Comma-separated model names (algorithms/<folder>).')
    p.add_argument('--dataset', type=str, default=None, help='Comma-separated datasets (default: all that need tuning).')
    p.add_argument('--all', action='store_true', help='Tune every (model, dataset) pair without paper settings.')
    p.add_argument('--list', action='store_true', help='Print the paper / tune matrix and exit.')
    p.add_argument('--skip_dataset', type=str, default='', help='Comma-separated datasets to skip.')
    p.add_argument('--n_trials', type=int, default=20, help='Trials per pair, including the default (trial 0).')
    p.add_argument('--seeds', type=str, default=','.join(str(s) for s in BENCHMARK_SEEDS))
    p.add_argument('--train_ratio', type=float, default=0.4)
    p.add_argument('--sampler_seed', type=int, default=0, help='Seed of the random search itself.')
    p.add_argument('--max_epochs', type=int, default=None,
                   help='Optional cap on epochs per trial (budget); recorded in the output.')
    p.add_argument('--prune_margin', type=float, default=None,
                   help='Skip a trial\'s remaining seeds when its first-seed valid AUPRC is this far '
                        'below the best mean so far (off by default).')
    p.add_argument('--gpu', type=str, default='0')
    p.add_argument('--data_dir', type=str, default=None, help='Dataset folder (default: <repo>/dataset).')
    p.add_argument('--resume', action='store_true', help='Continue from <dataset>.partial.json.')
    p.add_argument('--force', action='store_true', help='Re-tune pairs that already have a tuned config.')
    p.add_argument('--verbose', action='store_true', help='Show model training output instead of logging it.')
    return p.parse_args()


def print_policy():
    print('{:<12} {}'.format('model', '  '.join('{:<9}'.format(d) for d in DATASETS)))
    by_model = {}
    for model, ds, kind, status in policy_table():
        by_model.setdefault(model, []).append(
            'paper' if kind == 'paper' else {'valid': 'tuned', 'invalid': 'INVALID'}.get(status, 'TUNE'))
    for model in sorted(by_model):
        print('{:<12} {}'.format(model, '  '.join('{:<9}'.format(c) for c in by_model[model])))
    print('\npaper = paper hyperparameters, tuned = valid configs/tuned/... record, '
          'INVALID = record rejected (stale/incompatible; re-tune), TUNE = still to tune.')


def dataset_available(ds, data_dir):
    return os.path.exists(os.path.join(data_dir, DATASET_FILES[ds]))


def base_params(model, ds):
    defaults_fn = getattr(nr, MODELS[model][0])
    params = defaults_fn(ds, ROOT)
    return params


def anchor_trial(space, defaults):
    return {k: defaults.get(k) for k in space}


def sample_trials(space, n_trials, rng, anchor):
    keys = sorted(space)
    total = 1
    for k in keys:
        total *= len(space[k])
    trials = [anchor]
    seen = {json.dumps(anchor, sort_keys=True)}
    if total <= n_trials - 1:
        combos = [dict(zip(keys, vals)) for vals in itertools.product(*(space[k] for k in keys))]
        rng.shuffle(combos)
    else:
        combos = None
    attempts = 0
    while len(trials) < n_trials and attempts < 100 * n_trials:
        attempts += 1
        if combos is not None:
            if not combos:
                break
            cand = combos.pop()
        else:
            cand = {k: rng.choice(space[k]) for k in keys}
        sig = json.dumps(cand, sort_keys=True)
        if sig in seen:
            continue
        seen.add(sig)
        trials.append(cand)
    return trials


def _mean_std(values):
    vals = [v for v in values if v is not None and not math.isnan(v)]
    if not vals:
        return None, None
    m = sum(vals) / len(vals)
    s = math.sqrt(sum((v - m) ** 2 for v in vals) / len(vals))
    return m, s


class TrialStopped(RuntimeError):
    """A tuning run was stopped by the run guard (OOT / OOM) or its worker failed."""


def _worker_main(spec_path):
    """Worker process: one guarded training run; writes its validation AUPRC to a file."""
    from utils.run_guard import guarded_call
    with open(spec_path, 'r', encoding='utf-8') as f:
        spec = json.load(f)
    train_fn = importlib.import_module(spec['module']).train
    ns = argparse.Namespace(**spec['params'])

    def call():
        # validation_only(): the runner's "test" split is the validation split, so tuning
        # never reads test labels (see utils.split.validation_only).
        with validation_only():
            return train_fn(ns)

    out = guarded_call(call, spec['status_dir'], spec['run_info'], gpu=spec['params'].get('gpu', 0))
    metrics = out[0] if isinstance(out, tuple) else out
    auc = metrics.get('valid_auprc') if isinstance(metrics, dict) else None
    with open(spec['result_path'], 'w', encoding='utf-8') as f:
        json.dump(dict(valid_auprc=None if auc is None else float(auc)), f)


def run_one(model, ds, trial_idx, defaults, trial_params, seed, args, log_file):
    """Run one (trial, seed) in a guarded worker process; return its validation AUPRC."""
    from utils.run_guard import OOM_EXIT_CODE, OOT_EXIT_CODE, TIME_LIMIT_HOURS
    params = dict(defaults)
    params.update({k: v for k, v in trial_params.items()})
    params.update(seed=seed, train_ratio=args.train_ratio, gpu=args.gpu, no_save=True,
                  run_tag='tune', hparam_source='tuning')
    if args.max_epochs is not None and params.get('epochs') is not None:
        params['epochs'] = min(int(params['epochs']), args.max_epochs)
    work = tempfile.mkdtemp(prefix='tune_{}_{}_'.format(model, ds))
    try:
        spec_path = os.path.join(work, 'spec.json')
        result_path = os.path.join(work, 'result.json')
        status_dir = os.path.join(work, 'status')
        with open(spec_path, 'w', encoding='utf-8') as f:
            json.dump(dict(module=MODELS[model][1], params=params, status_dir=status_dir,
                           result_path=result_path,
                           run_info=dict(model=model, dataset=ds, trial=trial_idx, seed=seed,
                                         train_ratio=args.train_ratio, mode='tuning')), f)
        out = None if args.verbose else log_file
        if out is not None:
            out.flush()
        # Backstop in case the worker cannot stop itself (its watchdog thread is the main limit).
        backstop = TIME_LIMIT_HOURS * 3600.0 + 600.0
        try:
            proc = subprocess.run([sys.executable, os.path.abspath(__file__), '--_worker', spec_path],
                                  cwd=ROOT, stdout=out, stderr=subprocess.STDOUT if out else None,
                                  timeout=backstop)
            code = proc.returncode
        except subprocess.TimeoutExpired:
            code = OOT_EXIT_CODE
        if code == OOT_EXIT_CODE:
            raise TrialStopped('OOT: run exceeded {:g} h'.format(TIME_LIMIT_HOURS))
        if code == OOM_EXIT_CODE:
            detail = ''
            status_file = os.path.join(status_dir, 'OOM.txt')
            if os.path.isfile(status_file):
                with open(status_file, 'r', encoding='utf-8') as f:
                    detail = ' ({})'.format(f.read().splitlines()[1])
            raise TrialStopped('OOM{}'.format(detail))
        if code != 0 or not os.path.isfile(result_path):
            raise TrialStopped('worker exited with code {} (traceback in the tuning log)'.format(code))
        with open(result_path, 'r', encoding='utf-8') as f:
            auc = json.load(f).get('valid_auprc')
        return None if auc is None else float(auc)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _cleanup():
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # pragma: no cover
        pass


def dataset_fingerprint(ds, data_dir):
    """Name and total byte size of the dataset files (cheap identity check)."""
    path = os.path.join(data_dir, DATASET_FILES[ds])
    if os.path.isfile(path):
        size = os.path.getsize(path)
    else:
        size = sum(os.path.getsize(os.path.join(r, f)) for r, _d, fs in os.walk(path) for f in fs)
    return dict(name=DATASET_FILES[ds], bytes=int(size))


_NON_PORTABLE = ('gpu', 'seed', 'no_save', 'run_tag', 'train_ratio')


def portable_defaults(defaults):
    """Effective defaults minus machine-specific entries (paths, device, per-run seed)."""
    return {k: v for k, v in defaults.items()
            if k not in _NON_PORTABLE and not k.endswith(('_prefix', '_dir', '_path'))}


def tune_pair(model, ds, args, seeds):
    out_path = tuned_path(model, ds)
    partial_path = out_path.replace('.json', '.partial.json')
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    os.makedirs(os.path.join(LOG_DIR, model), exist_ok=True)

    defaults = base_params(model, ds)
    if args.data_dir:
        key = 'train_prefix' if model == 'GraphConsis' else 'data_prefix'
        defaults[key] = os.path.join(args.data_dir, '')
    space = search_space(model, ds)
    missing = [k for k in space if k not in defaults]
    if missing:
        raise KeyError('{}: search keys {} are not in the runner defaults'.format(model, missing))

    rng = random.Random('{}-{}-{}'.format(model, ds, args.sampler_seed))
    trials = sample_trials(space, args.n_trials, rng, anchor_trial(space, defaults))

    # Everything a stored result depends on. A saved record or partial run is reused only if
    # every field matches this run exactly (same code version, search, seeds, data and split).
    meta = static_meta(model, ds)
    meta.update(
        seeds=list(seeds), train_ratio=args.train_ratio, n_trials=len(trials),
        max_epochs=args.max_epochs, prune_margin=args.prune_margin,
        sampler_seed=args.sampler_seed, candidates=trials, defaults=portable_defaults(defaults),
        dataset_file=dataset_fingerprint(ds, args.data_dir or os.path.join(ROOT, 'dataset')),
    )

    if os.path.isfile(out_path) and not args.force:
        try:
            with open(out_path, 'r', encoding='utf-8') as f:
                old = json.load(f)
            problems = validate_tuned_record(old, model, ds, expected=meta)
        except (OSError, ValueError) as exc:
            problems = ['unreadable: {}'.format(exc)]
        if not problems:
            print('[skip] {} / {}: valid record for this exact search ({})'.format(
                model, ds, os.path.relpath(out_path, ROOT)))
            return
        print('[re-tune] {} / {}: existing record rejected: {}'.format(
            model, ds, '; '.join(problems[:4])))

    done = []
    if args.resume and os.path.isfile(partial_path):
        try:
            with open(partial_path, 'r', encoding='utf-8') as f:
                partial = json.load(f)
        except (OSError, ValueError):
            partial = {}
        if json.dumps(partial.get('meta'), sort_keys=True, default=str) != \
                json.dumps(meta, sort_keys=True, default=str):
            print('Not resuming {} / {}: the partial run used different settings, code '
                  'version or data; starting over'.format(model, ds))
        else:
            # Reuse a saved trial only if it is complete and consistent: right index and
            # parameters, all seeds, five finite validation AUPRCs, mean/std recomputed.
            # The first failed, incomplete or inconsistent trial and everything after it reruns.
            for i, rec in enumerate(partial.get('trials', [])):
                if (i >= len(trials) or validate_trial(rec, i, trials[i], seeds)
                        or rec.get('error') not in (None, PRUNED_ERROR)):
                    break
                done.append(rec)
            print('Resuming {} / {} from trial {} ({} saved trial(s) accepted)'.format(
                model, ds, len(done), len(done)))

    if importlib.util.find_spec(MODELS[model][1]) is None:
        raise ImportError('{}: module {} not found'.format(model, MODELS[model][1]))
    log_path = os.path.join(LOG_DIR, model, '{}.log'.format(ds))
    print('=== Tuning {} on {}: {} trials x {} seeds (log: {})'.format(
        model, ds, len(trials), len(seeds), os.path.relpath(log_path, ROOT)))

    best = None
    for rec in done:
        if rec.get('mean') is not None and (best is None or (rec['mean'], -rec['std']) > (best['mean'], -best['std'])):
            best = rec

    with open(log_path, 'a', encoding='utf-8') as log_file:
        for i, trial in enumerate(trials):
            if i < len(done):
                continue
            t0 = time.perf_counter()
            aucs, error = [], None
            for j, seed in enumerate(seeds):
                print('\n##### trial {} seed {} params {}'.format(i, seed, trial), file=log_file, flush=True)
                try:
                    aucs.append(run_one(model, ds, i, defaults, trial, seed, args, log_file))
                except TrialStopped as exc:  # OOT / OOM / worker crash
                    error = str(exc)
                    print('!!! trial {} seed {}: {}'.format(i, seed, error), file=log_file)
                    break
                except Exception as exc:  # pylint: disable=broad-except
                    error = '{}: {}'.format(type(exc).__name__, exc)
                    traceback.print_exc(file=log_file)
                    break
                finally:
                    log_file.flush()
                    _cleanup()
                if (j == 0 and args.prune_margin is not None and best is not None
                        and aucs[0] is not None and aucs[0] < best['mean'] - args.prune_margin):
                    error = PRUNED_ERROR
                    break
            if error is None and (len(aucs) != len(seeds)
                                  or any(a is None or not math.isfinite(a) for a in aucs)):
                # A trial ranks only with a finite validation AUPRC for every scheduled seed.
                error = 'missing or non-finite validation AUPRC for some seed'
            mean, std = _mean_std(aucs) if error is None else (None, None)
            rec = dict(trial=i, params=trial, seeds=seeds[:len(aucs)], valid_auprc=aucs,
                       mean=mean, std=std, time_sec=round(time.perf_counter() - t0, 1), error=error)
            done.append(rec)
            if mean is not None and (best is None or (mean, -std) > (best['mean'], -best['std'])):
                best = rec
            print('  trial {:>2}/{} valid AUPRC {} | best {:.4f} (trial {}) | {:.0f}s{}'.format(
                i, len(trials) - 1, 'n/a' if mean is None else '{:.4f} +/- {:.4f}'.format(mean, std),
                best['mean'] if best else float('nan'), best['trial'] if best else -1,
                rec['time_sec'], '' if error is None else ' [{}]'.format(error)))
            with open(partial_path, 'w', encoding='utf-8') as f:
                json.dump(dict(model=model, dataset=ds, meta=meta, trials=done), f, indent=2)

    if best is None:
        print('!!! {} / {}: every trial failed; nothing saved (see {})'.format(model, ds, log_path))
        return
    record = dict(meta)
    record.update(
        policy='Not evaluated in the original paper (paper/papers-to-read); hyperparameters '
               'selected by validation-only random search.',
        selection='mean validation AUPRC over seeds, then lower std; test split not used',
        params=best['params'],
        mean_valid_auprc=best['mean'], std_valid_auprc=best['std'],
        best_trial=best['trial'],
        default_trial_mean_valid_auprc=done[0]['mean'] if done else None,
        created=datetime.now().isoformat(timespec='seconds'),
        trials=done,
    )
    problems = validate_tuned_record(record, model, ds, expected=meta)
    if problems:
        print('!!! {} / {}: result is not a valid tuned record ({}); not saved as final. '
              'Partial run kept at {}'.format(model, ds, '; '.join(problems[:4]),
                                              os.path.relpath(partial_path, ROOT)))
        return
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(record, f, indent=2)
    if os.path.isfile(partial_path):
        os.remove(partial_path)
    print('>>> {} / {}: best trial {} valid AUPRC {:.4f} +/- {:.4f} (default {}) -> {}'.format(
        model, ds, best['trial'], best['mean'], best['std'],
        'n/a' if record['default_trial_mean_valid_auprc'] is None
        else '{:.4f}'.format(record['default_trial_mean_valid_auprc']),
        os.path.relpath(out_path, ROOT)))


def main():
    if len(sys.argv) == 3 and sys.argv[1] == '--_worker':
        _worker_main(sys.argv[2])
        return
    args = parse_args()
    if args.list:
        print_policy()
        return
    seeds = [int(s) for s in args.seeds.split(',') if s.strip()]
    if (seeds != BENCHMARK_SEEDS or args.n_trials != TUNING_N_TRIALS
            or args.train_ratio != TUNING_TRAIN_RATIO or args.max_epochs is not None):
        print('WARNING: non-canonical tuning settings (seeds {}, {} trials, train_ratio {}, '
              'max_epochs {}). Records from this run are diagnostic: final runs reject them.'.format(
                  seeds, args.n_trials, args.train_ratio, args.max_epochs))
    data_dir = args.data_dir or os.path.join(ROOT, 'dataset')

    if args.model:
        models = [m.strip() for m in args.model.split(',') if m.strip()]
    elif args.all:
        models = sorted(MODELS)
    else:
        raise SystemExit('Pass --model, --all or --list.')
    unknown = [m for m in models if m not in MODELS]
    if unknown:
        raise SystemExit('Unknown model(s) {}. Choose from: {}'.format(unknown, ', '.join(sorted(MODELS))))
    datasets = ([canonical_dataset(d) for d in args.dataset.split(',') if d.strip()]
                if args.dataset else list(DATASETS))
    skip = {canonical_dataset(d) for d in args.skip_dataset.split(',') if d.strip()}

    for model in models:
        for ds in datasets:
            if ds in skip:
                continue
            if not needs_tuning(model, ds):
                if args.dataset:
                    print('[paper] {} / {}: evaluated in the paper; using paper hyperparameters, '
                          'not tuning.'.format(model, ds))
                continue
            if not dataset_available(ds, data_dir):
                print('[missing data] {} / {}: {} not found in {}'.format(
                    model, ds, DATASET_FILES[ds], data_dir))
                continue
            tune_pair(model, ds, args, seeds)


if __name__ == '__main__':
    main()
