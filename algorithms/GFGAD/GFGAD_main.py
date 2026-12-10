'''
Train GFGAD (Li et al., IEEE TPAMI 2026) with unified evaluation artifacts.

Each epoch follows Algorithm 1 of the paper:
  1. G generates synthetic anomalies (links to the training anomalies + features), Eq. 3-4;
  2. the Graph Neighbor Filter rectifies the balanced graph (Eq. 5) and is trained with
     L_g (Eq. 6);
  3. D is updated ``d_steps`` times with L_D (Eq. 7);
  4. G is updated with L_G (Eq. 8);
  5. T and G are updated with L_T (Eq. 9).
T's scores for the original nodes on the rectified graph are the predictions; the epoch with
the best validation AUPRC is kept.

Usage (from algorithms/GFGAD):
  python GFGAD_main.py --dataset amazon --gpu 0
  python GFGAD_main.py --dataset yelpchi --gpu 0
  python GFGAD_main.py --dataset elliptic --gpu 0
  python GFGAD_main.py --dataset tfinance --gpu 0
  python GFGAD_main.py --dataset tsocial --gpu 0
  python GFGAD_main.py --dataset comp --gpu 0
'''
from __future__ import print_function

import argparse
import copy
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from algorithms.GFGAD.GFGAD import (
    GCN, GFGAD, BalancedGraph, Generator, NeighborFilter, simple_undirected_edges,
)
from utils.data_loader import load_homo_arrays
from utils.evaluation import compute_classification_metrics, run_dir_from_args, save_run_outputs
from utils.hparams import apply_tuned_hparams, canonical_dataset
from utils.run_guard import run_guarded
from utils.split import protocol_split
from utils.torch_helpers import get_device, set_seed
from utils.training import add_protocol_split_args, add_save_args

# Paper Sec. VI-D: 2-layer GCNs with 128 hidden units and ReLU (filter encoder, D and T, no
# shared weights), generation ratio alpha = 1, distance threshold lambda = 0.5, topology
# threshold eta = 1 / n_ab (Sec. IV-A), Adam lr 1e-3, N = 50 epochs and l = 50 D-steps.
# Algorithm 1 does not say how many updates T gets per epoch; one Adam step per epoch (50 in
# all at lr 1e-3) leaves T under-fit (Amazon valid AUPRC 0.48 and still rising at epoch 50), so
# T gets l steps per epoch, like D (t_steps = d_steps = 50).
# Amazon (homo graph, 40% training data) is the only benchmark dataset in the paper; the other
# values are the fallback when configs/tuned/GFGAD/<dataset>.json is absent. T-Social caps the
# synthetic nodes / anchors (the dense n_syn x n_ab link matrix would not fit otherwise) and
# uses a narrower model and fewer D-steps.
_PAPER = dict(hidden=128, gnf_layers=2, alpha=1.0, lam=0.5, eta_scale=1.0, learning_rate=1e-3,
              weight_decay=0.0, epochs=50, d_steps=50, t_steps=50, max_syn=0, max_anchors=0, early_stop=0)
DATASET_DEFAULTS = {
    'amazon': dict(_PAPER),
    'yelpchi': dict(_PAPER),
    'tfinance': dict(_PAPER),
    'elliptic': dict(_PAPER),
    'comp': dict(_PAPER),
    'tsocial': dict(_PAPER, hidden=64, d_steps=10, t_steps=10, max_syn=50000, max_anchors=2048),
}


def parse_args():
    parser = argparse.ArgumentParser(description='GFGAD')
    parser.add_argument('--dataset', type=str, default='amazon',
                        help='yelpchi / amazon / elliptic / tfinance / tsocial / comp')
    parser.add_argument('--hidden', type=int, default=None,
                        help='Hidden units of the filter encoder, D and T (paper: 128).')
    parser.add_argument('--gnf_layers', type=int, default=None,
                        help='GCN layers / filtering steps of the Graph Neighbor Filter (paper: 2).')
    parser.add_argument('--alpha', type=float, default=None,
                        help='Generation ratio: n_syn = alpha * (n_nor - n_ab) (paper: 1).')
    parser.add_argument('--lam', type=float, default=None,
                        help='Distance threshold lambda of the filter (paper: 0.5).')
    parser.add_argument('--eta_scale', type=float, default=None,
                        help='Topology threshold eta = eta_scale / n_ab (paper: 1).')
    parser.add_argument('--noise_dim', type=int, default=100, help='Noise dimension f.')
    parser.add_argument('--gen_hidden', type=int, default=128, help='Generator hidden units.')
    parser.add_argument('--d_steps', type=int, default=None, help='D updates per epoch (paper: 50).')
    parser.add_argument('--t_steps', type=int, default=None,
                        help='T (+G) updates per epoch (unstated in the paper; default l).')
    parser.add_argument('--max_syn', type=int, default=None,
                        help='Cap on synthetic nodes (0 = no cap).')
    parser.add_argument('--max_anchors', type=int, default=None,
                        help='Cap on anchor anomalies G links to (0 = all training anomalies).')
    parser.add_argument('--dropout', type=float, default=0.0)
    parser.add_argument('--no_gnf', action='store_true',
                        help='Ablation GFGAD_GNF: no Graph Neighbor Filter.')
    parser.add_argument('--no_disc', action='store_true',
                        help='Ablation GFGAD_D: no discriminator (G trained by T only).')
    parser.add_argument('--feat_norm', type=str, default='standard',
                        choices=['standard', 'row', 'none'],
                        help='Input features of the GCNs and G. The first filtering step always '
                             "measures distances on 'row' features (column min-max scaling, then "
                             'each row divided by its sum).')
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--learning_rate', type=float, default=None)
    parser.add_argument('--weight_decay', type=float, default=None)
    parser.add_argument('--gpu', type=str, default='0')
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--data_prefix', type=str, default='../../dataset/')
    parser.add_argument('--run_tag', type=str, default=None)
    add_save_args(parser)
    add_protocol_split_args(parser, early_stop=None)
    return apply_tuned_hparams(parser.parse_args(), 'GFGAD', parser)


def apply_dataset_defaults(args):
    ds = canonical_dataset(args.dataset)
    defaults = DATASET_DEFAULTS.get(ds, DATASET_DEFAULTS['amazon'])
    for key, value in defaults.items():
        if getattr(args, key, None) is None:
            setattr(args, key, value)
    args.dataset_str = ds
    return args


def normalize_features(features, mode):
    if mode == 'standard':
        return StandardScaler().fit_transform(features).astype(np.float32)
    if mode == 'row':
        span = features.max(0) - features.min(0)
        scaled = (features - features.min(0)) / np.where(span > 0, span, 1.0)
        rowsum = scaled.sum(axis=1, keepdims=True)
        return (scaled / np.where(rowsum > 0, rowsum, 1.0)).astype(np.float32)
    return features.astype(np.float32)


def _auprc(y, prob):
    if len(np.unique(y)) < 2:
        return None
    return float(average_precision_score(y, prob))


def _bce(logits, target):
    return F.binary_cross_entropy_with_logits(logits, torch.full_like(logits, float(target)))


def train(args=None):
    """Train GFGAD. ``args`` is an argparse Namespace (see ``parse_args``)."""
    if args is None:
        args = parse_args()
    args = apply_dataset_defaults(args)
    if getattr(args, 'train_ratio', None) is None:
        args.train_ratio = 0.4
    set_seed(args.seed)
    device = get_device(args.gpu)

    features, labels_np, src, dst, labeled_from = load_homo_arrays(args.dataset, prefix=args.data_prefix)
    n = int(features.shape[0])
    index = np.arange(labeled_from, n, dtype=np.int64) if labeled_from is not None else None
    train_np, valid_np, test_np, discarded_np, split_info = protocol_split(
        labels_np, train_ratio=args.train_ratio, seed=args.seed, indices=index)

    t_start = time.perf_counter()
    src, dst = simple_undirected_edges(src, dst, n)
    n_edges = int(src.size) // 2
    x = torch.as_tensor(normalize_features(features, args.feat_norm), device=device)
    x_dist = x if args.feat_norm == 'row' else torch.as_tensor(
        normalize_features(features, 'row'), device=device)
    del features
    src_t = torch.as_tensor(src, device=device)
    dst_t = torch.as_tensor(dst, device=device)

    ab_np = train_np[labels_np[train_np] == 1]
    nor_np = train_np[labels_np[train_np] == 0]
    rng = np.random.RandomState(args.seed)
    anchors_np = np.sort(ab_np)
    if args.max_anchors and anchors_np.size > args.max_anchors:
        anchors_np = np.sort(rng.choice(anchors_np, args.max_anchors, replace=False))
    n_syn = int(round(args.alpha * max(nor_np.size - ab_np.size, 0)))
    if args.max_syn:
        n_syn = min(n_syn, int(args.max_syn))
    eta = args.eta_scale / anchors_np.size

    train_idx = torch.as_tensor(train_np, device=device)
    ab_idx = torch.as_tensor(ab_np, device=device)
    nor_idx = torch.as_tensor(nor_np, device=device)
    anchors = torch.as_tensor(anchors_np, device=device)
    y_train_t = torch.as_tensor(labels_np[train_np], dtype=torch.float32, device=device)
    x_anchor, xd_anchor = x[anchors], x_dist[anchors]

    d_in = x.size(1)
    generator = Generator(args.noise_dim, args.gen_hidden, anchors_np.size).to(device)
    gnf = NeighborFilter(d_in, args.hidden, args.gnf_layers, args.dropout).to(device)
    disc = GCN(d_in, args.hidden, 2, args.dropout).to(device)
    det = GCN(d_in, args.hidden, 2, args.dropout).to(device)
    opt = lambda m: torch.optim.Adam(m.parameters(), lr=args.learning_rate,
                                     weight_decay=args.weight_decay)
    opt_g, opt_f, opt_d, opt_t = opt(generator), opt(gnf), opt(disc), opt(det)
    print('GFGAD dataset={} nodes={} edges={} feat={} ({}) train={} (ab={} nor={}) valid={} '
          'test={} n_syn={} anchors={} eta={:.2e} hidden={} gnf_layers={} lam={} d_steps={} '
          'lr={} wd={} gnf={} disc={}'.format(
              args.dataset_str, n, n_edges, d_in, args.feat_norm, len(train_np), ab_np.size,
              nor_np.size, len(valid_np), len(test_np), n_syn, anchors_np.size, eta, args.hidden,
              args.gnf_layers, args.lam, args.d_steps, args.learning_rate, args.weight_decay,
              not args.no_gnf, not args.no_disc))

    early_stop = int(getattr(args, 'early_stop', 0) or 0)
    y_valid = labels_np[valid_np]
    best = dict(auc=-1.0, epoch=0, prob=None, state=None, stats=None)
    all_real = torch.ones(src_t.numel(), dtype=torch.bool, device=device)
    epoch = 0
    for epoch in range(1, args.epochs + 1):
        z = torch.randn(n_syn, args.noise_dim, device=device)
        with torch.no_grad():
            block0, s0 = generator(z, eta)
        x_bal0 = torch.cat([x, s0 @ x_anchor], 0)

        # Graph Neighbor Filter: rectify the balanced graph (Eq. 5), train with L_g (Eq. 6).
        loss_f = torch.zeros((), device=device)
        if args.no_gnf:
            real_keep, syn_mask = all_real, torch.ones_like(block0)
        else:
            gnf.train()
            flog = [] if epoch == 1 else None
            real_keep, syn_keep, logits_f = gnf.filter_and_score(
                x_bal0, torch.cat([x_dist, s0 @ xd_anchor], 0), src_t, dst_t, anchors, block0,
                n, args.lam, log=flog)
            if flog:
                print('Filter steps (kept real edges, syn links): {} of ({}, {})'.format(
                    flog, src_t.numel(), int(block0.sum())))
            syn_mask = syn_keep.float()
            loss_f = F.binary_cross_entropy_with_logits(logits_f[train_idx], y_train_t)
            opt_f.zero_grad()
            loss_f.backward()
            opt_f.step()

        # Discriminator: real training nodes vs synthetic nodes (Eq. 7).
        loss_d = torch.zeros((), device=device)
        if not args.no_disc:
            graph0 = BalancedGraph(n, src_t, dst_t, real_keep, anchors, block0 * syn_mask)
            disc.train()
            for _ in range(args.d_steps):
                d_out = disc(x_bal0, graph0)
                loss_d = _bce(d_out[train_idx], 1) + (_bce(d_out[n:], 0) if n_syn else 0)
                opt_d.zero_grad()
                loss_d.backward()
                opt_d.step()

            # Generator against D (Eq. 8): minimise E[log(1 - D(G(z)))].
            block, s_gen = generator(z, eta)
            x_syn = s_gen @ x_anchor
            graph = BalancedGraph(n, src_t, dst_t, real_keep, anchors, block * syn_mask)
            d_syn = disc(torch.cat([x, x_syn], 0), graph)[n:]
            loss_gen = -F.softplus(d_syn).mean()          # log(1 - sigmoid(d))
            opt_g.zero_grad()
            loss_gen.backward()
            opt_g.step()

        # Detector (Eq. 9): real + synthetic anomalies vs normal nodes; also refines G.
        det.train()
        for _ in range(args.t_steps):
            block, s_gen = generator(z, eta)
            x_syn = s_gen @ x_anchor
            graph = BalancedGraph(n, src_t, dst_t, real_keep, anchors, block * syn_mask)
            t_out = det(torch.cat([x, x_syn], 0), graph)
            loss_t = _bce(t_out[ab_idx], 1) + _bce(t_out[nor_idx], 0)
            if n_syn:
                loss_t = loss_t + _bce(t_out[n:], 1)
            opt_t.zero_grad()
            opt_g.zero_grad()
            loss_t.backward()
            opt_t.step()
            opt_g.step()

        # Inference on the rectified graph.
        det.eval()
        with torch.no_grad():
            block, s_gen = generator(z, eta)
            x_syn = s_gen @ x_anchor
            graph = BalancedGraph(n, src_t, dst_t, real_keep, anchors, block * syn_mask)
            prob = torch.sigmoid(det(torch.cat([x, x_syn], 0), graph)[:n]).cpu().numpy()
        auc = _auprc(y_valid, prob[valid_np])
        auc = -1.0 if auc is None else auc
        if auc > best['auc']:
            best.update(auc=auc, epoch=epoch, prob=prob,
                        state=copy.deepcopy(GFGAD(generator, gnf, disc, det).state_dict()),
                        stats=dict(real_edges_kept=graph.n_real_edges,
                                   real_keep=real_keep.cpu().numpy(),
                                   syn_links=graph.n_syn_links))
        print('Epoch {:d} L_g {:.4f} L_D {:.4f} L_T {:.4f} kept edges {:.1%} syn links {:d} '
              'valid AUPRC {:.4f} (best {:.4f} @ {:d})'.format(
                  epoch, float(loss_f.detach()), float(loss_d.detach()) if torch.is_tensor(loss_d) else loss_d, float(loss_t.detach()),
                  graph.n_real_edges / max(src_t.numel(), 1), graph.n_syn_links,
                  auc, best['auc'], best['epoch']))
        if early_stop and epoch - best['epoch'] >= early_stop:
            print('Early stop at epoch {:d}'.format(epoch))
            break
    train_time = time.perf_counter() - t_start
    epochs_executed = epoch
    print('train time=', '{:.5f}'.format(train_time))

    model = GFGAD(generator, gnf, disc, det)
    if best['state'] is not None:
        model.load_state_dict(best['state'])
    p1 = best['prob'] if best['prob'] is not None else prob
    prob_all = np.stack([1.0 - p1, p1], axis=1)
    pred_all = np.eye(2, dtype=np.float32)[(p1 >= 0.5).astype(np.int64)]

    # Diagnostic (Table IV analogue, labels of all labeled nodes): share of intra- / inter-class
    # original edges the filter removed at the selected epoch. Not used in training.
    filt = {}
    if best['stats'] is not None and not args.no_gnf:
        keep = best['stats']['real_keep']
        lab = np.zeros(n, dtype=bool)
        lab[index if index is not None else np.arange(n)] = True
        both = lab[src] & lab[dst]
        inter = both & (labels_np[src] != labels_np[dst])
        intra = both & ~inter
        filt = dict(
            removed_edge_share=float(1 - keep.mean()) if keep.size else None,
            removed_inter_class_share=float(1 - keep[inter].mean()) if inter.any() else None,
            removed_intra_class_share=float(1 - keep[intra].mean()) if intra.any() else None)
        print('Filter at best epoch: removed {}'.format(filt))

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
    test_metrics['best_epoch'] = best['epoch']
    test_metrics['epochs_executed'] = epochs_executed
    print('Train metrics:', train_metrics)
    print('Valid metrics:', valid_metrics)
    print('Test metrics:', test_metrics)

    out_dir = None
    if not args.no_save:
        config = {k: v for k, v in vars(args).items()}
        config['model'] = 'GFGAD'
        config['n_edges'] = n_edges
        config['n_syn'] = n_syn
        config['n_anchors'] = int(anchors_np.size)
        config['eta'] = eta
        config['best_valid_auprc'] = best['auc'] if best['auc'] >= 0 else None
        config['best_epoch'] = best['epoch']
        config['epochs_executed'] = epochs_executed
        config['feat_dim'] = d_in
        if best['stats'] is not None:
            config['syn_links_at_best'] = best['stats']['syn_links']
        config.update(filt)
        out_dir = run_dir_from_args(args, 'GFGAD')
        save_run_outputs(
            out_dir, 'GFGAD', config, split_info,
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
    run_guarded(train, parse_args(), 'GFGAD')


if __name__ == '__main__':
    main()
