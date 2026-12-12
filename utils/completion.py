"""Atomic run completion: a run counts as finished only when ``COMPLETE.json`` exists.

``save_run_outputs`` writes every artifact atomically (temp file, then rename) and writes
the marker *last*. The marker lists each artifact's size and SHA-256 plus the run's
identity (model, dataset, seed, train ratio, split hash, configuration hash), so a
half-written, edited or foreign run folder is never mistaken for a finished one.

Outcome markers (``OOT.txt`` / ``OOM.txt``) are honoured only if they were written for
the same run identity under the limits currently in force.

CLI (used by the launch loop in docs/RUNPOD.md)::

    python -m utils.completion check <run_dir> --model M --dataset D --seed S --train_ratio R

prints the state and exits 0 if the run must NOT be started again (complete, or a current
OOT/OOM), 1 if it must run.
"""
from __future__ import print_function

import argparse
import hashlib
import json
import os
import sys

MARKER = 'COMPLETE.json'
ARTIFACTS = ('config.json', 'metrics.json', 'split.npz', 'predictions.npz', 'checkpoint.pt')
REQUIRED = ('config.json', 'metrics.json', 'split.npz', 'predictions.npz', 'checkpoint.pt')
SCHEMA = 1


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 22), b''):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path, payload, **kw):
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2, **kw)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _dataset_of(config):
    from utils.hparams import canonical_dataset
    for key in ('dataset', 'dataset_str', 'file_name'):
        value = config.get(key)
        if value:
            return canonical_dataset(os.path.splitext(os.path.basename(str(value)))[0])
    return None


def identity_of(config, split_info=None):
    split_info = split_info or {}
    return dict(
        model=config.get('model'), dataset=_dataset_of(config), seed=config.get('seed'),
        train_ratio=config.get('train_ratio'), split_hash=split_info.get('split_hash'),
        hparam_source=config.get('hparam_source'), hparam_file=config.get('hparam_file'),
        best_epoch=config.get('best_epoch'), best_valid_auprc=config.get('best_valid_auprc'),
    )


def write_completion(run_dir, config, split_info=None):
    """Hash the finished artifacts and write the completion marker (call after all of them)."""
    files = {}
    for name in ARTIFACTS:
        path = os.path.join(run_dir, name)
        if os.path.isfile(path):
            files[name] = dict(bytes=os.path.getsize(path), sha256=sha256_file(path))
    missing = [n for n in REQUIRED if n not in files]
    if missing:
        raise RuntimeError('cannot mark {} complete: missing {}'.format(run_dir, missing))
    marker = dict(schema=SCHEMA, identity=identity_of(config, split_info), files=files)
    atomic_json(os.path.join(run_dir, MARKER), marker)
    return marker


def _status_fields(path):
    out = {}
    with open(path, 'r', encoding='utf-8') as f:
        for line in f.read().splitlines()[1:]:
            if ': ' in line:
                key, value = line.split(': ', 1)
                out.setdefault(key.strip(), value.strip())
    return out


def _same(a, b):
    if a is None or b is None:
        return False
    try:
        return abs(float(a) - float(b)) < 1e-9
    except (TypeError, ValueError):
        return str(a).lower() == str(b).lower()


def run_state(run_dir, expected=None, verify_hashes=True):
    """One of ``complete``, ``OOT``, ``OOM``, ``stale_OOT``, ``stale_OOM``, ``incomplete``,
    ``mismatch`` (finished, but for a different run identity) or ``missing`` -- plus detail."""
    expected = expected or {}
    marker_path = os.path.join(run_dir, MARKER)
    if os.path.isfile(marker_path):
        try:
            with open(marker_path, 'r', encoding='utf-8') as f:
                marker = json.load(f)
            files = marker['files']
            for name in REQUIRED:
                info = files[name]
                path = os.path.join(run_dir, name)
                if not os.path.isfile(path) or os.path.getsize(path) != info['bytes']:
                    return 'incomplete', '{} missing or resized'.format(name)
                if verify_hashes and sha256_file(path) != info['sha256']:
                    return 'incomplete', '{} does not match its recorded hash'.format(name)
            ident = marker['identity']
        except (OSError, ValueError, KeyError) as exc:
            return 'incomplete', 'unreadable completion marker: {}'.format(exc)
        for key, want in expected.items():
            if key == 'dataset':
                from utils.hparams import canonical_dataset
                want = canonical_dataset(want)
            if not _same(ident.get(key), want):
                return 'mismatch', '{} is {!r}, expected {!r}'.format(key, ident.get(key), want)
        return 'complete', ''
    from utils.run_guard import OOM_FILE, OOT_FILE, TIME_LIMIT_HOURS, VRAM_LIMIT_GB
    for status, name in (('OOT', OOT_FILE), ('OOM', OOM_FILE)):
        path = os.path.join(run_dir, name)
        if not os.path.isfile(path):
            continue
        fields = _status_fields(path)
        checks = dict(model=expected.get('model'), seed=expected.get('seed'),
                      train_ratio=expected.get('train_ratio'),
                      time_limit_hours=TIME_LIMIT_HOURS, vram_limit_gb=VRAM_LIMIT_GB)
        if expected.get('dataset'):
            from utils.hparams import canonical_dataset
            checks['dataset'] = canonical_dataset(expected['dataset'])
        bad = [k for k, v in checks.items() if v is not None and not _same(fields.get(k), v)]
        if bad:
            return 'stale_' + status, 'marker differs on {}'.format(bad)
        return status, ''
    if os.path.isdir(run_dir) and os.listdir(run_dir):
        return 'incomplete', 'artifacts present without a completion marker'
    return 'missing', ''


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=['check'])
    p.add_argument('run_dir')
    p.add_argument('--model')
    p.add_argument('--dataset')
    p.add_argument('--seed', type=int)
    p.add_argument('--train_ratio', type=float)
    a = p.parse_args(argv)
    expected = {k: v for k, v in dict(model=a.model, dataset=a.dataset, seed=a.seed,
                                      train_ratio=a.train_ratio).items() if v is not None}
    state, detail = run_state(a.run_dir, expected)
    print('{}{}'.format(state, ': ' + detail if detail else ''))
    return 0 if state in ('complete', 'OOT', 'OOM') else 1


if __name__ == '__main__':
    sys.exit(main())
