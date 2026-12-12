"""Unified metrics computation and run artifact persistence."""
import json
import os

import numpy as np
import torch
from sklearn import metrics


def _to_class_indices(y):
    y = np.asarray(y)
    if y.ndim == 2 and y.shape[1] > 1:
        return y.argmax(axis=1)
    return y.reshape(-1)


def _to_hard_predictions(y_pred, sigmoid=False):
    y_pred = np.asarray(y_pred)
    if sigmoid or (y_pred.ndim == 2 and not np.all(np.isin(y_pred, [0, 1]))):
        if y_pred.ndim == 1:
            return (y_pred > 0.5).astype(int)
        if y_pred.shape[1] == 1:
            return (y_pred.reshape(-1) > 0.5).astype(int)
        # Two or more score columns (softmax or independent sigmoids): the class with the highest
        # score. Thresholding each column first and then taking argmax would send rows where
        # both columns are above (or both below) 0.5 to class 0.
        return y_pred.argmax(axis=1)
    if y_pred.ndim == 2 and y_pred.shape[1] > 1:
        return y_pred.argmax(axis=1)
    return y_pred.reshape(-1).astype(int)


def _g_mean(y_true_idx, y_pred_idx):
    """Geometric mean of per-class recalls (sqrt(TPR * TNR) in the binary case)."""
    recalls = metrics.recall_score(y_true_idx, y_pred_idx, average=None, zero_division=0)
    recalls = np.asarray(recalls, dtype=float)
    if recalls.size == 0 or np.any(recalls <= 0):
        return 0.0
    return float(np.prod(recalls) ** (1.0 / recalls.size))


def _binary_positive_scores(y_prob):
    y_prob = np.asarray(y_prob)
    if y_prob.ndim == 2 and y_prob.shape[1] > 1:
        return y_prob[:, 1]
    return y_prob.reshape(-1)


def compute_classification_metrics(y_true, y_pred, y_prob=None, sigmoid=False):
    """Metrics suited to imbalanced fraud detection."""
    y_true_idx = _to_class_indices(y_true)
    y_pred_idx = _to_hard_predictions(y_pred, sigmoid=sigmoid)
    n_classes = len(np.unique(y_true_idx))

    out = {
        'accuracy': float(metrics.accuracy_score(y_true_idx, y_pred_idx)),
        'f1_micro': float(metrics.f1_score(y_true_idx, y_pred_idx, average='micro', zero_division=0)),
        'f1_macro': float(metrics.f1_score(y_true_idx, y_pred_idx, average='macro', zero_division=0)),
        'f1_weighted': float(metrics.f1_score(y_true_idx, y_pred_idx, average='weighted', zero_division=0)),
        'precision_macro': float(metrics.precision_score(y_true_idx, y_pred_idx, average='macro', zero_division=0)),
        'recall_macro': float(metrics.recall_score(y_true_idx, y_pred_idx, average='macro', zero_division=0)),
        'g_mean': _g_mean(y_true_idx, y_pred_idx),
    }
    if n_classes <= 2:
        # Fraud-F1: F1 of the fraud class (label 1) alone, under the run's decision rule.
        out['f1_fraud'] = float(metrics.f1_score(
            y_true_idx, y_pred_idx, pos_label=1, average='binary', zero_division=0))

    scores = y_pred if y_prob is None else y_prob
    scores = np.asarray(scores)
    try:
        if n_classes == 2:
            pos = _binary_positive_scores(scores)
            auroc = float(metrics.roc_auc_score(y_true_idx, pos))
            auprc = float(metrics.average_precision_score(y_true_idx, pos))
            out['auroc'] = auroc
            out['auprc'] = auprc
            out['auc_roc'] = auroc
        elif scores.ndim == 2 and scores.shape[1] == n_classes:
            auroc = float(metrics.roc_auc_score(
                y_true_idx, scores, multi_class='ovr', average='macro'))
            y_true_oh = np.eye(n_classes)[y_true_idx]
            auprc = float(metrics.average_precision_score(y_true_oh, scores, average='macro'))
            out['auroc'] = auroc
            out['auprc'] = auprc
            out['auc_roc_macro'] = auroc
    except ValueError:
        pass

    return out


def count_model_parameters(model):
    """Return ``(total, trainable)`` parameter counts."""
    total = 0
    trainable = 0
    for param in model.parameters():
        n = int(param.numel())
        total += n
        if param.requires_grad:
            trainable += n
    return total, trainable


def run_output_dir(save_dir, model_name, dataset_name=None, seed=None, run_tag=None, train_ratio=None):
    """``<save_dir>/<model>/<dataset>/seed<seed>_train<pct>[_<run_tag>]``.

    The dataset name is canonicalised (``YelpChi.mat`` / ``yelp`` -> ``yelpchi``,
    ``fdcompcn`` -> ``comp``) so every model writes to the same dataset folder names.
    With ``train_ratio`` the folder always carries the training percentage, so runs that
    differ in model, dataset, seed or training ratio can never share a folder. A
    ``run_tag`` equal to ``train<pct>`` is not repeated.
    """
    from utils.hparams import canonical_dataset
    parts = [save_dir, model_name]
    if dataset_name:
        parts.append(canonical_dataset(dataset_name))
    tags = []
    if train_ratio is not None:
        tags.append('train{}'.format(int(round(float(train_ratio) * 100))))
    if run_tag and str(run_tag) not in tags:
        tags.append(str(run_tag))
    if seed is not None:
        parts.append('_'.join(['seed{}'.format(seed)] + tags))
    elif tags:
        parts.append('_'.join(tags))
    return os.path.join(*parts)


def run_dir_from_args(args, model_name, run_tag=None):
    """Run folder of a benchmark ``*_main.py`` from its parsed arguments.

    Used both when the run starts (OOT / OOM status files) and when it saves its
    results, so the two always agree.
    """
    dataset = (getattr(args, 'dataset', None) or getattr(args, 'file_name', None)
               or getattr(args, 'dataset_str', None) or 'unknown')
    if run_tag is None:
        run_tag = getattr(args, 'run_tag', None)
    train_ratio = getattr(args, 'train_ratio', None)
    return run_output_dir(getattr(args, 'save_dir', 'results'), model_name, dataset,
                          getattr(args, 'seed', None), run_tag=run_tag,
                          train_ratio=0.4 if train_ratio is None else train_ratio)


def _atomic_npz(path, **arrays):
    tmp = path[:-4] + '.tmp.npz'
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def save_run_outputs(
    save_dir,
    model_name,
    config,
    split_info,
    test_metrics,
    model=None,
    train_metrics=None,
    predictions=None,
    probabilities=None,
    test_indices=None,
    train_indices=None,
    valid_indices=None,
    discarded_indices=None,
    y_test=None,
    y_train=None,
    train_time=None,
):
    """
    Unified artifact layout under save_dir:

    - config.json
    - metrics.json
    - split.npz
    - predictions.npz
    - checkpoint.pt
    """
    os.makedirs(save_dir, exist_ok=True)

    complexity = {}
    if train_time is not None:
        complexity['train_time_sec'] = float(train_time)
    if model is not None and hasattr(model, 'parameters'):
        n_all, n_train = count_model_parameters(model)
        complexity['num_parameters'] = n_all
        complexity['num_trainable_parameters'] = n_train
    if complexity:
        config = dict(config)
        config.update(complexity)
        print('complexity:', complexity)

    from utils.completion import atomic_json, write_completion
    from utils.run_guard import current_resources
    config = dict(config)
    resources = current_resources()
    if resources is not None:
        config['resources'] = resources            # hardware, enforced limits, peak memory
    if split_info and split_info.get('split_hash'):
        config['split_hash'] = split_info['split_hash']
    if config.get('hparam_file'):
        record = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', config['hparam_file'])
        if os.path.isfile(record):
            from utils.completion import sha256_file
            config['hparam_record_sha256'] = sha256_file(record)
    # Artifacts are written atomically; COMPLETE.json goes last (see utils/completion.py), so a
    # run killed part-way is never mistaken for a finished one.
    for stale in ('COMPLETE.json',):
        if os.path.isfile(os.path.join(save_dir, stale)):
            os.remove(os.path.join(save_dir, stale))
    atomic_json(os.path.join(save_dir, 'config.json'), config, default=str)

    metrics_payload = {
        'model': model_name,
        'split': split_info,
        'test': test_metrics,
    }
    if train_metrics is not None:
        metrics_payload['train'] = train_metrics
    if complexity:
        metrics_payload['complexity'] = complexity

    atomic_json(os.path.join(save_dir, 'metrics.json'), metrics_payload)

    split_arrays = {}
    if train_indices is not None:
        split_arrays['train_idx'] = np.asarray(train_indices)
    if valid_indices is not None:
        split_arrays['valid_idx'] = np.asarray(valid_indices)
    if test_indices is not None:
        split_arrays['test_idx'] = np.asarray(test_indices)
    if discarded_indices is not None:
        split_arrays['discarded_idx'] = np.asarray(discarded_indices)
    if y_train is not None:
        split_arrays['y_train'] = np.asarray(y_train)
    if y_test is not None:
        split_arrays['y_test'] = np.asarray(y_test)
    if split_arrays:
        _atomic_npz(os.path.join(save_dir, 'split.npz'), **split_arrays)

    if predictions is not None or probabilities is not None:
        _atomic_npz(
            os.path.join(save_dir, 'predictions.npz'),
            predictions=np.asarray(predictions) if predictions is not None else np.array([]),
            probabilities=np.asarray(probabilities) if probabilities is not None else np.array([]),
            test_idx=np.asarray(test_indices) if test_indices is not None else np.array([]),
        )

    checkpoint_path = os.path.join(save_dir, 'checkpoint.pt')
    if model is not None:
        payload = {
            'model_name': model_name,
            'config': config,
            'state_dict': model.state_dict(),
        }
        tmp_ckpt = checkpoint_path + '.tmp'
        torch.save(payload, tmp_ckpt)
        os.replace(tmp_ckpt, checkpoint_path)

    write_completion(save_dir, config, split_info)
    print('Run saved to: {}'.format(os.path.abspath(save_dir)))
    for name in ['config.json', 'metrics.json', 'split.npz', 'predictions.npz', 'checkpoint.pt']:
        path = os.path.join(save_dir, name)
        if os.path.exists(path):
            print('  - {}'.format(name))
    return save_dir


def load_checkpoint(checkpoint_path, map_location='cpu'):
    return torch.load(checkpoint_path, map_location=map_location)


def load_run_metrics(save_dir):
    with open(os.path.join(save_dir, 'metrics.json'), 'r', encoding='utf-8') as f:
        return json.load(f)


def load_run_config(save_dir):
    with open(os.path.join(save_dir, 'config.json'), 'r', encoding='utf-8') as f:
        return json.load(f)
