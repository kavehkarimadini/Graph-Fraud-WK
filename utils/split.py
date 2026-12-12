"""Stratified train/test splitting for imbalanced fraud labels."""
import contextlib
import hashlib

import numpy as np
from sklearn.model_selection import train_test_split


def labels_to_stratify(labels):
    """Convert one-hot or multi-column labels to a 1D stratification vector."""
    y = np.asarray(labels)
    if y.ndim == 1:
        return y.reshape(-1)
    if y.shape[1] == 1:
        return y.reshape(-1)
    # one-hot / multi-label → primary class index
    return y.argmax(axis=1)


def class_distribution(labels):
    strat = labels_to_stratify(labels)
    unique, counts = np.unique(strat, return_counts=True)
    return {int(k): int(v) for k, v in zip(unique, counts)}


_STRAT_FALLBACK = [False]   # set when a split inside protocol_split fell back to random


def stratified_train_test_split(labels, test_size=0.2, seed=48, indices=None):
    """
    Stratified split preserving class balance (important for fraud detection).

    Returns train_idx, test_idx as numpy int arrays.
    """
    if indices is None:
        indices = np.arange(len(labels))
    else:
        indices = np.asarray(indices)

    strat = labels_to_stratify(labels)
    # When ``indices`` is a subset of a full label vector, stratify on that subset.
    stratify = strat if strat.shape[0] == indices.shape[0] else strat[indices]
    try:
        train_idx, test_idx = train_test_split(
            indices,
            test_size=test_size,
            random_state=seed,
            shuffle=True,
            stratify=stratify,
        )
    except ValueError as exc:
        # Tiny graphs may not support stratification for every class.
        print('Warning: stratified split failed ({}). Falling back to random split.'.format(exc))
        _STRAT_FALLBACK[0] = True
        train_idx, test_idx = train_test_split(
            indices,
            test_size=test_size,
            random_state=seed,
            shuffle=True,
        )
    return np.asarray(train_idx, dtype=np.int64), np.asarray(test_idx, dtype=np.int64)


def split_report(labels, train_idx, test_idx, valid_idx=None, discarded_idx=None):
    """Human-readable class counts for train / valid / test."""
    strat = labels_to_stratify(labels)
    out = {
        'train_size': int(len(train_idx)),
        'test_size': int(len(test_idx)),
        'train_class_counts': class_distribution(strat[train_idx]),
        'test_class_counts': class_distribution(strat[test_idx]),
    }
    if valid_idx is not None:
        out['valid_size'] = int(len(valid_idx))
        out['valid_class_counts'] = class_distribution(strat[valid_idx])
    if discarded_idx is not None:
        out['discarded_size'] = int(len(discarded_idx))
        if len(discarded_idx):
            out['discarded_class_counts'] = class_distribution(strat[discarded_idx])
    return out


_VALIDATION_ONLY = [False]
_LAST_SPLIT_HASH = [None]


def split_hash(train_idx, valid_idx, test_idx):
    """SHA-256 of the canonical train / valid / test node sets (order-independent)."""
    h = hashlib.sha256()
    for name, idx in (('train', train_idx), ('valid', valid_idx), ('test', test_idx)):
        arr = np.sort(np.asarray(idx, dtype=np.int64))
        h.update('{}:{};'.format(name, arr.size).encode())
        h.update(arr.tobytes())
    return h.hexdigest()


def last_split_hash():
    """Hash of the split produced by the most recent ``protocol_split`` call in this process."""
    return _LAST_SPLIT_HASH[0]


def in_validation_only():
    """True inside ``validation_only()`` (a tuning run: the test split must not be scored)."""
    return bool(_VALIDATION_ONLY[-1])


def assert_test_allowed():
    """Raise if test scoring is attempted inside ``validation_only()``.

    Runners that handle validation-only mode natively call this immediately before
    touching test labels, so a tuning run that reaches test scoring fails loudly."""
    if in_validation_only():
        raise RuntimeError('test evaluation requested inside validation_only(): tuning runs '
                           'must not read the test split')


@contextlib.contextmanager
def validation_only():
    """Mark a tuning run. Runners that support it (GraphConsis, GLHAD, IGSL, COFRAUD, GGCN:
    ``protocol_split(..., substitute_test=False)``) keep the canonical test indices, return
    the validation AUPRC and never score the test split. For every other runner
    ``protocol_split`` still substitutes the validation nodes for the test nodes, so their
    "test" evaluation reads validation labels only. Used by ``tune_hparams.py``."""
    _VALIDATION_ONLY.append(True)
    try:
        yield
    finally:
        _VALIDATION_ONLY.pop()


def _nested_train_subset(strat, train_pool, keep_frac, seed):
    """Stratified training subset taken as a prefix of one per-class ordering of the pool, so
    for a fixed seed the subsets for smaller ratios are contained in those for larger ones."""
    rng = np.random.RandomState(seed)
    order = rng.permutation(train_pool)
    keep = []
    for c in np.unique(strat[train_pool]):
        members = order[strat[order] == c]
        k = int(round(keep_frac * members.size))
        if members.size and k == 0:
            k = 1                       # keep every class represented
        keep.append(members[:k])
    train_idx = np.sort(np.concatenate(keep)).astype(np.int64)
    discarded_idx = np.setdiff1d(train_pool, train_idx).astype(np.int64)
    return train_idx, discarded_idx


# GraphConsis / BWGNN / SplitGNN: fixed hold-outs; only train_ratio is tunable.
VALID_RATIO = 0.2
TEST_RATIO = 0.4
TRAIN_POOL_RATIO = 1.0 - VALID_RATIO - TEST_RATIO  # 0.4


def protocol_split(labels, train_ratio=0.4, valid_ratio=VALID_RATIO, test_ratio=TEST_RATIO,
                   seed=48, indices=None, substitute_test=True):
    """Stratified  train-pool / valid / test  split with a tunable train slice.

    ``valid_ratio`` and ``test_ratio`` are fractions of the index set (default
    20% / 40%) and stay fixed. The remaining 40% is the train pool. If
    ``train_ratio`` is smaller than that pool, a stratified subset is kept and
    the rest of the pool is discarded (not added to valid or test).
    ``train_ratio`` larger than the pool is clamped.

    For a fixed seed, valid / test are the same for every ``train_ratio`` and the training
    sets are nested (the 10% set is inside the 20% set, and so on).
    """
    _STRAT_FALLBACK[0] = False
    strat = labels_to_stratify(labels)
    if indices is None:
        indices = np.arange(strat.size)
    indices = np.asarray(indices, dtype=np.int64)
    n = float(indices.size)
    if n < 3:
        raise ValueError('Need at least 3 nodes to form train/valid/test')

    rest_idx, test_idx = stratified_train_test_split(
        strat, test_size=test_ratio, seed=seed, indices=indices)
    valid_of_rest = valid_ratio / max(1.0 - test_ratio, 1e-8)
    train_pool, valid_idx = stratified_train_test_split(
        strat, test_size=valid_of_rest, seed=seed, indices=rest_idx)

    max_train = 1.0 - valid_ratio - test_ratio
    used_ratio = float(train_ratio)
    if used_ratio > max_train + 1e-9:
        print('Warning: train_ratio={:.3f} exceeds the {:.0f}% train pool; clamping.'.format(
            used_ratio, 100 * max_train))
        used_ratio = max_train
    if used_ratio <= 0:
        raise ValueError('train_ratio must be positive')

    discarded_idx = np.asarray([], dtype=np.int64)
    if used_ratio >= max_train - 1e-9:
        train_idx = train_pool
    else:
        train_idx, discarded_idx = _nested_train_subset(
            strat, train_pool, used_ratio / max_train, seed)

    # Hash the canonical sets before any validation-only substitution, so tuning and final
    # runs of the same (dataset, seed, ratio) report the same identity.
    canonical_hash = split_hash(train_idx, valid_idx, test_idx)
    _LAST_SPLIT_HASH[0] = canonical_hash
    validation_only_mode = in_validation_only()
    if validation_only_mode and substitute_test:
        test_idx = valid_idx.copy()

    info = split_report(strat, train_idx, test_idx, valid_idx=valid_idx, discarded_idx=discarded_idx)
    info.update({
        'train_ratio': float(used_ratio),
        'valid_ratio': float(valid_ratio),
        'test_ratio': float(test_ratio),
        'train_pool_ratio': float(max_train),
        'seed': int(seed),
        'stratified': not _STRAT_FALLBACK[0],
        'nested_train_subsets': True,
        'split_hash': canonical_hash,
        'validation_only': bool(validation_only_mode),
        'test_substituted_by_valid': bool(validation_only_mode and substitute_test),
        'protocol': 'fixed_valid_test',
    })
    print('Split protocol: train={}/{} ({:.1%}) valid={}/{} ({:.1%}) test={}/{} ({:.1%}) discarded={}'.format(
        len(train_idx), int(n), len(train_idx) / n,
        len(valid_idx), int(n), len(valid_idx) / n,
        len(test_idx), int(n), len(test_idx) / n,
        len(discarded_idx)))
    return train_idx, valid_idx, test_idx, discarded_idx, info


def barely_split(labels, label_ratio=0.01, unlabeled_ratio=0.10, seed=48, indices=None):
    """Paper BSL split: small labeled set, unlabeled aux set, remainder test.

    No validation split (the paper selects by training loss). Ratios are
    fractions of ``indices`` (or all nodes).
    """
    strat = labels_to_stratify(labels)
    if indices is None:
        indices = np.arange(strat.size)
    indices = np.asarray(indices, dtype=np.int64)
    n = float(indices.size)
    if n < 3:
        raise ValueError('Need at least 3 nodes for a barely-supervised split')
    lab = float(label_ratio)
    unlab = float(unlabeled_ratio)
    if lab <= 0 or unlab <= 0 or lab + unlab >= 1.0:
        raise ValueError('Need 0 < label_ratio, unlabeled_ratio and label+unlabeled < 1')

    labeled_idx, rest_idx = stratified_train_test_split(
        strat, test_size=1.0 - lab, seed=seed, indices=indices)
    unlab_of_rest = unlab / max(1.0 - lab, 1e-8)
    unlabeled_idx, test_idx = stratified_train_test_split(
        strat, test_size=1.0 - unlab_of_rest, seed=seed, indices=rest_idx)
    valid_idx = np.asarray([], dtype=np.int64)
    discarded_idx = unlabeled_idx
    info = split_report(strat, labeled_idx, test_idx, valid_idx=valid_idx,
                        discarded_idx=discarded_idx)
    info.update({
        'train_ratio': float(lab),
        'valid_ratio': 0.0,
        'test_ratio': float(len(test_idx) / n),
        'unlabeled_ratio': float(len(unlabeled_idx) / n),
        'seed': int(seed),
        'stratified': True,
        'protocol': 'barely_supervised',
    })
    print('BSL paper split: labeled={}/{} ({:.2%}) unlabeled={}/{} ({:.2%}) test={}/{} ({:.2%})'.format(
        len(labeled_idx), int(n), len(labeled_idx) / n,
        len(unlabeled_idx), int(n), len(unlabeled_idx) / n,
        len(test_idx), int(n), len(test_idx) / n))
    return labeled_idx, valid_idx, test_idx, unlabeled_idx, info
