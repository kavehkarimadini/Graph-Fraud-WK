'''
Train GAGA (Wang et al., WWW 2023) with unified evaluation artifacts.

1. Group aggregation (Sec. 4.2): every node's per-relation, per-hop neighbourhood is split
   into benign / fraud / unknown groups by the training labels only and mean-aggregated into
   a feature sequence (precomputed once per split; see GAGA.group_sequences).
2. A Transformer encoder with hop / relation / group encodings classifies the sequences
   (Sec. 4.3-4.4), trained with cross-entropy and Adam on mini-batches of training nodes.
The epoch with the best validation AUPRC is kept (early stopping on validation AUPRC).

Usage (from algorithms/GAGA):
  python GAGA_main.py --dataset yelpchi --gpu 0
  python GAGA_main.py --dataset amazon --gpu 0
  python GAGA_main.py --dataset elliptic --gpu 0
  python GAGA_main.py --dataset tfinance --gpu 0
  python GAGA_main.py --dataset tsocial --gpu 0
  python GAGA_main.py --dataset comp --gpu 0
'''
from __future__ import print_function

import argparse
import copy
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
sys.path.insert(0, ROOT)
from algorithms.GAGA.GAGA import GAGA, group_sequences
from utils.data_loader import load_dga_arrays
from utils.evaluation import compute_classification_metrics, run_dir_from_args, save_run_outputs
from utils.hparams import apply_tuned_hparams, canonical_dataset
from utils.run_guard import run_guarded
from utils.split import protocol_split
from utils.torch_helpers import get_device, set_seed
from utils.training import add_protocol_split_args, add_save_args

# Paper Sec. 5.4 / App. A.4 Table 8 and the release's configs/{yelpchi,amazon}_paper.json:
# Adam lr 1e-3, weight decay 1e-4, K = 2 hops (full neighbourhoods, --fanouts -1 -1),
# 4 heads, at most 500 epochs, early-stopping patience 100 (README command), row-normalised
# features (--norm_feat). YelpChi: embedding 32, feed-forward 128, 3 layers, dropout 0.1,
# batch 512. Amazon: embedding 16, feed-forward 64, 2 layers, dropout 0, batch 256.
# The paper evaluates YelpChi and Amazon (and the private BF10M); the other rows are the
# fallback when configs/tuned/GAGA/<dataset>.json is absent. Exact two-hop aggregation takes
# about 14 min on T-Finance and 17 min on T-Social (once per split, then cached); T-Social
# trains on larger batches with fewer epochs (5.8M nodes).
_YELP = dict(emb_dim=32, ff_dim=128, n_layers=3, n_heads=4, n_hops=2, dropout=0.1,
             batch_size=512, learning_rate=1e-3, weight_decay=1e-4, epochs=500, early_stop=100)
_AMAZON = dict(_YELP, emb_dim=16, ff_dim=64, n_layers=2, dropout=0.0, batch_size=256)
DATASET_DEFAULTS = {
    'yelpchi': dict(_YELP, feat_norm='row'),
    'amazon': dict(_AMAZON, feat_norm='row'),
    'elliptic': dict(_YELP, feat_norm='standard'),
    'comp': dict(_YELP, feat_norm='standard'),
    'tfinance': dict(_YELP, feat_norm='standard'),
    'tsocial': dict(_YELP, batch_size=4096, epochs=100, early_stop=10,
                    feat_norm='standard'),
}
SEQ_CACHE = os.path.join(ROOT, 'cache', 'GAGA')


def parse_args():
    parser = argparse.ArgumentParser(description='GAGA')
    parser.add_argument('--dataset', type=str, default='yelpchi',
                        help='yelpchi / amazon / elliptic / tfinance / tsocial / comp')
    parser.add_argument('--emb_dim', type=int, default=None,
                        help='Embedding / hidden size of the encodings and Transformer.')
    parser.add_argument('--ff_dim', type=int, default=None, help='Transformer feed-forward size.')
    parser.add_argument('--n_layers', type=int, default=None, help='Transformer encoder layers.')
    parser.add_argument('--n_heads', type=int, default=None, help='Attention heads.')
    parser.add_argument('--n_hops', type=int, default=None, help='K: hops of group aggregation.')
    parser.add_argument('--fanouts', type=str, default='',
                        help="Comma-separated neighbours sampled per hop, -1 = all (release "
                             "--fanouts). Empty = full neighbourhoods (paper).")
    parser.add_argument('--dropout', type=float, default=None)
    parser.add_argument('--batch_size', type=int, default=None)
    parser.add_argument('--feat_norm', type=str, default=None, choices=['row', 'standard', 'none'],
                        help="'row' = release --norm_feat (row sum + 0.01).")
    parser.add_argument('--seq_cache', type=str, default=SEQ_CACHE,
                        help='Folder for cached group-aggregated sequences (empty = no cache).')
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--learning_rate', type=float, default=None)
    parser.add_argument('--weight_decay', type=float, default=None)
    parser.add_argument('--gpu', type=str, default='0')
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--data_prefix', type=str, default='../../dataset/')
    parser.add_argument('--run_tag', type=str, default=None)
    add_save_args(parser)
    add_protocol_split_args(parser, early_stop=None)
    return apply_tuned_hparams(parser.parse_args(), 'GAGA', parser)


def apply_dataset_defaults(args):
    ds = canonical_dataset(args.dataset)
    defaults = DATASET_DEFAULTS.get(ds, DATASET_DEFAULTS['yelpchi'])
    for key, value in defaults.items():
        if getattr(args, key, None) is None:
            setattr(args, key, value)
    args.dataset_str = ds
    return args


def normalize_features(features, mode):
    if mode == 'row':
        rowsum = features.sum(axis=1, keepdims=True)
        if rowsum.min() <= 0:
            print('Some feature rows do not sum to a positive value; using standard scaling '
                  'instead of row normalisation.')
            mode = 'standard'
        else:
            return (features / (rowsum + 0.01)).astype(np.float32), mode
    if mode == 'standard':
        return StandardScaler().fit_transform(features).astype(np.float32), mode
    return features.astype(np.float32), mode


def _parse_fanouts(text, n_hops):
    if not text:
        return None
    vals = [int(v) for v in str(text).split(',') if v.strip()]
    if len(vals) != n_hops:
        raise ValueError('--fanouts needs {} values (one per hop), got {}'.format(n_hops, text))
    return None if all(v < 0 for v in vals) else vals


def _auprc(y, prob):
    if len(np.unique(y)) < 2:
        return None
    return float(average_precision_score(y, prob))


def build_sequences(args, features, labels_np, relations, train_np):
    """Group-aggregated sequences, cached on disk (they depend only on the data, the training
    set, K, the fanouts and the feature normalisation, not on the model hyperparameters)."""
    fanouts = _parse_fanouts(args.fanouts, args.n_hops)
    key = hashlib.sha1()
    key.update(np.ascontiguousarray(np.sort(train_np)).tobytes())
    key.update('{}|{}|{}|{}|{}'.format(args.dataset_str, args.n_hops, fanouts, args.feat_norm,
                                       args.seed if fanouts else '').encode())
    path = None
    if args.seq_cache:
        os.makedirs(args.seq_cache, exist_ok=True)
        path = os.path.join(args.seq_cache, '{}_{}.npy'.format(args.dataset_str, key.hexdigest()[:16]))
        meta = path[:-4] + '.json'
        if os.path.isfile(path) and os.path.isfile(meta):
            with open(meta, 'r', encoding='utf-8') as f:
                seconds = float(json.load(f)['seconds'])
            print('GAGA sequences: cached {} (built in {:.1f}s)'.format(path, seconds))
            return np.load(path), True, seconds
    t0 = time.perf_counter()
    seq = group_sequences(features, labels_np, train_np, relations, n_hops=args.n_hops,
                          fanouts=fanouts, seed=args.seed)
    seconds = time.perf_counter() - t0
    print('GAGA sequences: {} in {:.1f}s'.format(seq.shape, seconds))
    if path:
        tmp = path[:-4] + '.tmp.npy'
        np.save(tmp, seq)
        os.replace(tmp, path)
        with open(meta, 'w', encoding='utf-8') as f:
            json.dump(dict(seconds=seconds, shape=list(seq.shape)), f)
    return seq, False, seconds


def predict(model, seq, idx, batch_size, device):
    model.eval()
    probs = []
    with torch.no_grad():
        for start in range(0, idx.size, batch_size * 4):
            b = torch.as_tensor(idx[start:start + batch_size * 4])
            x = seq[b].to(device, non_blocking=True)
            probs.append(torch.softmax(model(x), dim=-1)[:, 1].float().cpu())
    return torch.cat(probs).numpy() if probs else np.zeros(0, dtype=np.float32)


def train(args=None):
    """Train GAGA. ``args`` is an argparse Namespace (see ``parse_args``)."""
    if args is None:
        args = parse_args()
    args = apply_dataset_defaults(args)
    if getattr(args, 'train_ratio', None) is None:
        args.train_ratio = 0.4
    if not hasattr(args, 'fanouts'):
        args.fanouts = ''
    if not hasattr(args, 'seq_cache'):
        args.seq_cache = SEQ_CACHE
    if args.emb_dim % args.n_heads:
        raise ValueError('emb_dim ({}) must be divisible by n_heads ({})'.format(
            args.emb_dim, args.n_heads))
    set_seed(args.seed)
    device = get_device(args.gpu)

    features, labels_np, relations, labeled_from = load_dga_arrays(args.dataset, prefix=args.data_prefix)
    n = int(features.shape[0])
    index = np.arange(labeled_from, n, dtype=np.int64) if labeled_from is not None else None
    train_np, valid_np, test_np, discarded_np, split_info = protocol_split(
        labels_np, train_ratio=args.train_ratio, seed=args.seed, indices=index)
    features, args.feat_norm = normalize_features(features, args.feat_norm)

    seq_np, cached, preprocess_time = build_sequences(args, features, labels_np, relations, train_np)
    t_start = time.perf_counter()
    n_rel = len(relations)
    rel_names = [name for name, _s, _d in relations]
    del features, relations
    seq = torch.from_numpy(seq_np)
    if device.type == 'cuda' and seq.numel() * 4 < 8 * 1024 ** 3:
        seq = seq.to(device)              # small enough to keep on the GPU
    elif device.type == 'cuda':
        seq = seq.pin_memory()

    model = GAGA(seq.size(2), args.emb_dim, args.n_hops, n_rel, args.n_heads, args.ff_dim,
                 args.n_layers, args.dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate,
                                 weight_decay=args.weight_decay)
    labels = torch.as_tensor(labels_np, dtype=torch.long)
    n_params = sum(p.numel() for p in model.parameters())
    print('GAGA dataset={} nodes={} rels={} seq_len={} feat={} ({}) train={} (fraud {}) valid={} '
          'test={} K={} fanouts={} emb={} ff={} layers={} heads={} dropout={} batch={} lr={} '
          'wd={} params={}'.format(
              args.dataset_str, n, rel_names, seq.size(1), seq.size(2), args.feat_norm,
              train_np.size, int(labels_np[train_np].sum()), valid_np.size, test_np.size,
              args.n_hops, args.fanouts or 'full', args.emb_dim, args.ff_dim, args.n_layers,
              args.n_heads, args.dropout, args.batch_size, args.learning_rate,
              args.weight_decay, n_params))

    early_stop = int(getattr(args, 'early_stop', 0) or 0)
    y_valid = labels_np[valid_np]
    gen = torch.Generator().manual_seed(args.seed)
    train_t = torch.as_tensor(train_np)
    best_auc, best_epoch, best_state = -1.0, 0, None
    stop_steps = 0
    epoch = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = train_t[torch.randperm(train_t.numel(), generator=gen)]
        total, steps = 0.0, 0
        for start in range(0, perm.numel(), args.batch_size):
            b = perm[start:start + args.batch_size]
            x = seq[b.to(seq.device)].to(device, non_blocking=True)
            loss = F.cross_entropy(model(x), labels[b].to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += float(loss.detach())
            steps += 1
        prob_valid = predict(model, seq, valid_np, args.batch_size, device)
        auc = _auprc(y_valid, prob_valid)
        auc = -1.0 if auc is None else auc
        if auc > best_auc:
            best_auc, best_epoch = auc, epoch
            best_state = copy.deepcopy(model.state_dict())
            stop_steps = 0
        else:
            stop_steps += 1
        print('Epoch {:d} loss {:.4f} valid AUPRC {:.4f} (best {:.4f} @ {:d})'.format(
            epoch, total / max(steps, 1), auc, best_auc, best_epoch))
        if early_stop and stop_steps >= early_stop:
            print('Early stop at epoch {:d}'.format(epoch))
            break
    # train_time includes the group aggregation, also when the sequences came from the cache
    train_time = preprocess_time + time.perf_counter() - t_start
    epochs_executed = epoch
    print('train time=', '{:.5f}'.format(train_time))

    if best_state is not None:
        model.load_state_dict(best_state)
    eval_idx = np.concatenate([train_np, valid_np, test_np])
    p_eval = predict(model, seq, eval_idx, args.batch_size, device)
    p1 = np.zeros(n, dtype=np.float64)
    p1[eval_idx] = p_eval
    prob_all = np.stack([1.0 - p1, p1], axis=1)
    pred_all = np.eye(2, dtype=np.float32)[(p1 >= 0.5).astype(np.int64)]

    y_train = labels_np[train_np]
    y_test = labels_np[test_np]
    train_metrics = compute_classification_metrics(
        y_train, pred_all[train_np], prob_all[train_np], sigmoid=False)
    valid_metrics = compute_classification_metrics(
        y_valid, pred_all[valid_np], prob_all[valid_np], sigmoid=False)
    test_metrics = compute_classification_metrics(
        y_test, pred_all[test_np], prob_all[test_np], sigmoid=False)
    test_metrics = dict(test_metrics)
    test_metrics['valid_auc'] = valid_metrics.get('auroc')
    test_metrics['valid_auprc'] = valid_metrics.get('auprc')
    test_metrics['best_epoch'] = best_epoch
    test_metrics['epochs_executed'] = epochs_executed
    print('Train metrics:', train_metrics)
    print('Valid metrics:', valid_metrics)
    print('Test metrics:', test_metrics)

    out_dir = None
    if not args.no_save:
        config = {k: v for k, v in vars(args).items()}
        config['model'] = 'GAGA'
        config['relations'] = rel_names
        config['seq_len'] = int(seq.size(1))
        config['sequences_cached'] = cached
        config['preprocess_time'] = preprocess_time
        config['n_params'] = n_params
        config['best_valid_auprc'] = best_auc if best_auc >= 0 else None
        config['best_epoch'] = best_epoch
        config['epochs_executed'] = epochs_executed
        out_dir = run_dir_from_args(args, 'GAGA')
        save_run_outputs(
            out_dir, 'GAGA', config, split_info,
            test_metrics, model=model, train_metrics=train_metrics,
            predictions=pred_all[test_np], probabilities=prob_all[test_np],
            train_indices=train_np, test_indices=test_np,
            valid_indices=valid_np,
            discarded_indices=discarded_np,
            y_train=y_train, y_test=y_test,
            train_time=train_time,
        )
    return test_metrics, out_dir


def main():
    run_guarded(train, parse_args(), 'GAGA')


if __name__ == '__main__':
    main()
