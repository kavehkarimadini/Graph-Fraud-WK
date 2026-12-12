"""Atomic completion, interruption handling, metric recomputation and the collector."""
import importlib.util
import json
import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)
from utils import completion  # noqa: E402
from utils.evaluation import compute_classification_metrics, run_output_dir, save_run_outputs  # noqa: E402


def save(tmp_path, seed=123, ratio=0.4, model='Toy', dataset='yelpchi'):
    run = run_output_dir(str(tmp_path), model, dataset, seed, train_ratio=ratio)
    rng = np.random.RandomState(seed)
    y = np.r_[np.zeros(80, int), np.ones(20, int)]
    prob = np.clip(rng.rand(100, 2), 0.01, 0.99)
    prob = prob / prob.sum(1, keepdims=True)
    pred = np.eye(2)[prob.argmax(1)]
    test_metrics = compute_classification_metrics(y, pred, prob)
    cfg = dict(model=model, dataset=dataset, seed=seed, train_ratio=ratio, epochs=5,
               hparam_source='paper', best_epoch=3, best_valid_auprc=0.6)
    split = dict(train_ratio=ratio, split_hash='%064x' % 7)
    save_run_outputs(run, model, cfg, split, test_metrics, model=torch.nn.Linear(2, 2),
                     predictions=pred, probabilities=prob, train_indices=np.arange(10),
                     test_indices=np.arange(100), valid_indices=np.arange(10, 20),
                     y_train=y[:10], y_test=y)
    return run, y, prob, pred


def expect(seed=123, ratio=0.4):
    return dict(model='Toy', dataset='yelpchi', seed=seed, train_ratio=ratio)


def test_finished_run_is_complete_and_identity_checked(tmp_path):
    run, *_ = save(tmp_path)
    assert completion.run_state(run, expect()) == ('complete', '')
    assert completion.run_state(run, expect(seed=1))[0] == 'mismatch'
    assert completion.run_state(run, expect(ratio=0.2))[0] == 'mismatch'
    marker = json.load(open(os.path.join(run, 'COMPLETE.json')))
    assert marker['identity']['split_hash'] == '%064x' % 7
    cfg = json.load(open(os.path.join(run, 'config.json')))
    assert cfg['split_hash'] == '%064x' % 7 and cfg['best_epoch'] == 3


@pytest.mark.parametrize('victim', ['checkpoint.pt', 'predictions.npz', 'split.npz', 'COMPLETE.json'])
def test_interrupted_run_is_not_complete(tmp_path, victim):
    run, *_ = save(tmp_path)
    os.remove(os.path.join(run, victim))             # simulate death before this artifact/marker
    state, _ = completion.run_state(run, expect())
    assert state == 'incomplete'
    assert completion.main(['check', run, '--model', 'Toy', '--dataset', 'yelpchi',
                            '--seed', '123', '--train_ratio', '0.4']) == 1     # launcher reruns


def test_metrics_file_alone_does_not_count(tmp_path):
    run = os.path.join(str(tmp_path), 'Toy', 'yelpchi', 'seed123_train40')
    os.makedirs(run)
    json.dump({}, open(os.path.join(run, 'metrics.json'), 'w'))
    assert completion.run_state(run, expect())[0] == 'incomplete'


def test_tampered_artifact_is_detected(tmp_path):
    run, *_ = save(tmp_path)
    with open(os.path.join(run, 'metrics.json'), 'a') as f:
        f.write(' ')
    assert completion.run_state(run, expect())[0] == 'incomplete'


def test_saved_metrics_recompute_from_saved_predictions(tmp_path):
    run, y, prob, pred = save(tmp_path)
    p = np.load(os.path.join(run, 'predictions.npz'))
    s = np.load(os.path.join(run, 'split.npz'))
    again = compute_classification_metrics(s['y_test'], p['predictions'], p['probabilities'])
    saved = json.load(open(os.path.join(run, 'metrics.json')))['test']
    for k, v in again.items():
        assert saved[k] == pytest.approx(v)
    assert 'f1_fraud' in saved
    assert (p['test_idx'] == s['test_idx']).all()           # prediction/label order recorded


def write_status(run, status, **fields):
    os.makedirs(run, exist_ok=True)
    base = dict(model='Toy', dataset='yelpchi', seed=123, train_ratio=0.4,
                time_limit_hours=6, vram_limit_gb=110)
    base.update(fields)
    with open(os.path.join(run, status + '.txt'), 'w') as f:
        f.write('{}\nheadline\n\n'.format(status) + '\n'.join('{}: {}'.format(k, v) for k, v in base.items()))


def test_outcome_markers_must_match_identity_and_limits(tmp_path):
    run = os.path.join(str(tmp_path), 'Toy', 'yelpchi', 'seed123_train40')
    write_status(run, 'OOT')
    assert completion.run_state(run, expect()) == ('OOT', '')
    assert completion.run_state(run, expect(seed=5))[0] == 'stale_OOT'     # other run's marker
    write_status(run, 'OOT', time_limit_hours=1)                           # older, shorter limit
    assert completion.run_state(run, expect())[0] == 'stale_OOT'
    os.remove(os.path.join(run, 'OOT.txt'))
    write_status(run, 'OOM', vram_limit_gb=24)
    assert completion.run_state(run, expect())[0] == 'stale_OOM'


def load_collector():
    spec = importlib.util.spec_from_file_location('agg', os.path.join(ROOT, 'docs', 'aggregate_results.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_collector_pilot(tmp_path, monkeypatch):
    agg = load_collector()
    results = tmp_path / 'results'
    for seed in (1, 2, 3):
        save(results, seed=seed)
    save(results, seed=9)
    os.remove(os.path.join(run_output_dir(str(results), 'Toy', 'yelpchi', 9, train_ratio=0.4), 'checkpoint.pt'))
    oot = os.path.join(str(results), 'Toy', 'yelpchi', 'seed7_train40')
    write_status(oot, 'OOT', seed=7)
    monkeypatch.setattr(agg, 'RESULTS', results)
    monkeypatch.setattr(agg, 'ROOT', tmp_path)
    monkeypatch.setattr(agg, 'FAILURES', [])
    rows = agg.collect_runs()
    assert sorted(r['seed'] for r in rows) == [1, 2, 3]            # unique complete seeds only
    states = {(f['seed'], f['state']) for f in agg.FAILURES}
    assert (9, 'incomplete') in states and (7, 'OOT') in states      # reported separately
    df = agg.pd.DataFrame(rows)
    metrics_agg, _ = agg.aggregate(df)
    assert metrics_agg.iloc[0]['n_seeds'] == 3 and 'f1_fraud_mean' in metrics_agg.columns


def test_collector_rejects_incompatible_duplicates():
    agg = load_collector()
    base = dict(model='M', dataset='YelpChi', train_ratio=0.4, seed=1, source='a', split_hash='x',
                config_id=('paper', None, 5, 0.01))
    same, conflicts = agg.dedupe([base, dict(base, source='b')])
    assert len(same) == 1 and not conflicts
    same, conflicts = agg.dedupe([base, dict(base, source='b', split_hash='y')])
    assert not same and len(conflicts) == 1
