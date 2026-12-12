"""Guarded launch route: OOT, OOM and implementation errors are told apart."""
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import fake_train_module as fake  # noqa: E402
from utils import run_guard  # noqa: E402


@pytest.fixture(autouse=True)
def child_env(monkeypatch):
    monkeypatch.setenv('PYTHONPATH', HERE)


def params(tmp_path):
    return dict(save_dir=str(tmp_path), dataset='toy', seed=1, train_ratio=0.4, gpu='0')


def test_success_returns_metrics(tmp_path):
    metrics, out_dir = run_guard.launch_guarded(fake.train_ok, params(tmp_path), 'Fake')
    assert metrics['valid_auprc'] == 0.5


def test_short_timeout_is_oot_and_writes_marker(tmp_path, monkeypatch):
    monkeypatch.setenv('GFW_TIME_LIMIT_HOURS', '0.0005')       # 1.8 s
    with pytest.raises(run_guard.RunStopped) as exc:
        run_guard.launch_guarded(fake.train_slow, params(tmp_path), 'Fake')
    assert exc.value.status == 'OOT'
    markers = [f for _r, _d, fs in os.walk(tmp_path) for f in fs if f == 'OOT.txt']
    assert markers


def test_cuda_oom_is_classified_as_oom(tmp_path):
    with pytest.raises(run_guard.RunStopped) as exc:
        run_guard.launch_guarded(fake.train_oom, params(tmp_path), 'Fake')
    assert exc.value.status == 'OOM'


def test_implementation_error_is_not_oot_or_oom(tmp_path):
    with pytest.raises(run_guard.RunFailed):
        run_guard.launch_guarded(fake.train_bug, params(tmp_path), 'Fake')
