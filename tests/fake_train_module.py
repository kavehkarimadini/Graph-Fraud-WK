"""Stand-in model runners for run-guard tests (imported by the guarded child process)."""
import time


def train_ok(args):
    return {'valid_auprc': 0.5}, args.save_dir


def train_slow(args):
    time.sleep(30)
    return {}, args.save_dir


def train_oom(args):
    raise RuntimeError('CUDA out of memory. Tried to allocate 1 GiB')


def train_bug(args):
    raise ValueError('implementation bug')
