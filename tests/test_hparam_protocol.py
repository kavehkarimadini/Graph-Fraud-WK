"""Tuning-record, override and checkpoint-selection protocol checks (no GPU, no model code)."""
import argparse
import copy
import json
import os
import sys
import warnings

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from utils import hparams as H  # noqa: E402
from utils.selection import NoValidCheckpoint, require_checkpoint, verify_replay  # noqa: E402
from utils.split import (assert_test_allowed, protocol_split, validation_only)  # noqa: E402

MODEL, DS = 'GGCN', 'yelpchi'


@pytest.fixture()
def env(tmp_path, monkeypatch):
    """Fake dataset dir + isolated tuned dir + hash cache; returns a valid record builder."""
    data = tmp_path / 'data'
    data.mkdir()
    (data / H.DATASET_FILES[DS]).write_bytes(b'abcdefgh')
    monkeypatch.setenv('DATASET_DIR', str(data))
    monkeypatch.delenv('HPARAM_MODE', raising=False)
    monkeypatch.setattr(H, 'TUNED_DIR', str(tmp_path / 'tuned'))
    monkeypatch.setattr(H, '_HASH_CACHE', str(tmp_path / 'cache.json'))
    return data


def make_record(space=None, defaults=None):
    space = space or H.static_meta(MODEL, DS)['search_space']
    defaults = defaults or {k: v[0] for k, v in space.items()}
    defaults = dict(defaults, epochs=100, feat_norm='standard')
    rng = np.random.RandomState(0)
    cands = [H.anchor_candidate(space, defaults)]
    keys = sorted(space)
    while len(cands) < 20:
        c = {k: space[k][rng.randint(len(space[k]))] for k in keys}
        if c not in cands:
            cands.append(c)
    seeds = list(H.BENCHMARK_SEEDS)
    hashes = ['%064x' % (i + 1) for i in range(5)]
    trials = []
    for i, c in enumerate(cands):
        sc = [float(x) for x in rng.uniform(0.3, 0.7, 5)]
        m, sd = H.mean_std(sc)
        trials.append(dict(trial=i, params=c, seeds=seeds, valid_auprc=sc, split_hashes=hashes,
                           mean=m, std=sd, error=None))
    best = H.best_trial_index(trials)
    rec = dict(H.static_meta(MODEL, DS), n_trials=20, sampler_seed=0, prune_margin=None,
               candidates=cands, defaults=H.portable_defaults(defaults),
               dataset_file=H.dataset_fingerprint(DS),
               split_hashes=dict(zip(map(str, seeds), hashes)), trials=trials,
               params=cands[best], best_trial=best, mean_valid_auprc=trials[best]['mean'],
               std_valid_auprc=trials[best]['std'])
    return rec


def problems(rec, **kw):
    return H.validate_tuned_record(rec, MODEL, DS, **kw)


def test_valid_record_passes_and_loads_at_every_ratio(env):
    rec = make_record()
    assert problems(rec) == []
    os.makedirs(os.path.dirname(H.tuned_path(MODEL, DS)), exist_ok=True)
    json.dump(rec, open(H.tuned_path(MODEL, DS), 'w'))
    for ratio in (0.1, 0.2, 0.3, 0.4):    # one tuned record serves all four ratios
        loaded = H.tuned_params(MODEL, DS)
        assert loaded['hparam_source'] == 'tuned' and loaded['hidden'] == rec['params']['hidden']
    assert H.tuning_status(MODEL, DS) == 'valid'


@pytest.mark.parametrize('mutate,why', [
    (lambda r: r.update(seeds=[1, 2, 3, 4, 5]), 'changed seeds'),
    (lambda r: r.update(selection_metric='auroc'), 'stale AUROC'),
    (lambda r: r['trials'][3].update(valid_auprc=r['trials'][3]['valid_auprc'][:4]), 'incomplete'),
    (lambda r: r['trials'][3]['valid_auprc'].__setitem__(0, float('nan')), 'non-finite'),
    (lambda r: r.update(search_space={'hidden': [1]}), 'search space'),
    (lambda r: r.update(impl_version=0), 'impl version'),
    (lambda r: r.update(max_epochs=5), 'epoch cap'),
    (lambda r: r.pop('dataset_file'), 'missing dataset hash'),
    (lambda r: r.pop('defaults'), 'missing defaults'),
    (lambda r: r.pop('sampler_seed'), 'missing sampler seed'),
    (lambda r: r.pop('split_hashes'), 'missing split hashes'),
    (lambda r: r['candidates'].__setitem__(5, r['candidates'][4]), 'duplicate candidates'),
    (lambda r: r['candidates'].__setitem__(0, dict(r['candidates'][0], hidden=-1)), 'anchor lost'),
    (lambda r: r['trials'][2].update(split_hashes=['%064x' % 99] * 5), 'split drift'),
    (lambda r: r.update(params={'hidden': 999}), 'params differ'),
])
def test_incompatible_records_are_rejected(env, mutate, why):
    rec = make_record()
    mutate(rec)
    assert problems(rec), why


def test_changed_dataset_content_of_equal_size_is_rejected(env):
    rec = make_record()
    (env / H.DATASET_FILES[DS]).write_bytes(b'abcdefgX')     # same size, different bytes
    assert any('dataset content changed' in p for p in problems(rec))


def test_missing_record_fails_closed_but_diagnostic_may_default(env):
    with pytest.raises(H.TunedConfigError):
        H.tuned_params(MODEL, DS)
    with warnings.catch_warnings(record=True):
        warnings.simplefilter('always')
        assert H.tuned_params(MODEL, DS, allow_untuned=True)['hparam_source'] == 'untuned_default'


def test_parameter_changing_overrides_are_rejected(env):
    rec = make_record()
    os.makedirs(os.path.dirname(H.tuned_path(MODEL, DS)), exist_ok=True)
    json.dump(rec, open(H.tuned_path(MODEL, DS), 'w'))
    params = {'dataset': DS}
    with pytest.raises(H.TunedConfigError):                 # a tuned key
        H.merge_tuned_and_overrides(dict(params), MODEL, DS, {'hidden': 12345})
    with pytest.raises(H.TunedConfigError):                 # a recorded default (not searched)
        H.merge_tuned_and_overrides(dict(params), MODEL, DS, {'epochs': 3})
    ok = H.merge_tuned_and_overrides(dict(params), MODEL, DS, {'gpu': '1', 'seed': 7})
    assert ok['hparam_source'] == 'tuned'
    p = argparse.ArgumentParser()
    p.add_argument('--hidden', type=int, default=64)
    p.add_argument('--dataset', default=DS)
    with pytest.raises(H.TunedConfigError):
        H.apply_tuned_hparams(p.parse_args(['--hidden', '12345']), MODEL, p,
                              argv=['--hidden', '12345'])
    a = p.parse_args(['--hidden', '12345'])
    a.run_tag = 'diagnostic'
    with warnings.catch_warnings(record=True):
        warnings.simplefilter('always')
        H.apply_tuned_hparams(a, MODEL, p, argv=['--hidden', '12345'])
    assert a.hparam_source == 'tuned_overridden'


def test_small_search_space_has_fewer_distinct_candidates():
    space = {'a': [1, 2], 'b': [0, 1]}
    assert H.expected_trial_count(space, {'a': 1, 'b': 0}) == 4
    assert H.expected_trial_count(space, {'a': 9, 'b': 0}) == 5     # default outside the grid


# ---- checkpoint selection and validation-only protocol -------------------------------------
def test_checkpoint_selection_fails_closed():
    for bad in [(None, 0.5, 3), ({}, float('nan'), 3), ({}, -1.0, 3), ({}, 0.5, 0)]:
        with pytest.raises(NoValidCheckpoint):
            require_checkpoint(*bad)
    require_checkpoint({}, 0.5, 3)
    verify_replay(0.5 + 1e-6, 0.5)
    for bad in (0.6, float('nan'), None):
        with pytest.raises(NoValidCheckpoint):
            verify_replay(bad, 0.5)


def test_validation_only_keeps_canonical_test_and_blocks_test_scoring():
    y = np.r_[np.zeros(900, int), np.ones(100, int)]
    _, _, test, _, info = protocol_split(y, seed=1)
    with validation_only():
        _, valid_, test2, _, info2 = protocol_split(y, seed=1, substitute_test=False)
        _, _, test3, _, _ = protocol_split(y, seed=1)           # legacy runners
        with pytest.raises(RuntimeError):
            assert_test_allowed()
    assert (test2 == test).all() and not info2['test_substituted_by_valid']
    assert len(test3) != len(test)
    assert info['split_hash'] == info2['split_hash']               # identity unaffected by tuning
    assert_test_allowed()


def test_nested_train_subsets_and_fixed_holdouts():
    y = np.r_[np.zeros(900, int), np.ones(100, int)]
    prev, hold = None, None
    for ratio in (0.1, 0.2, 0.3, 0.4):
        tr, va, te, _, _ = protocol_split(y, train_ratio=ratio, seed=123)
        assert not (set(tr) & set(va)) and not (set(tr) & set(te)) and not (set(va) & set(te))
        if prev is not None:
            assert set(prev) <= set(tr)
        if hold is not None:
            assert (hold[0] == va).all() and (hold[1] == te).all()
        prev, hold = tr, (va, te)
