'''
Train APF (Liu et al., ICLR 2026) with unified evaluation artifacts.

Two stages, as in the official ``train.py``:
  1. anomaly-aware pre-training (label-free, all nodes; DGI loss on the low-pass branch and
     the Rayleigh-Quotient-subgraph loss on the high-pass branch, early-stopped on the loss);
  2. granularity-adaptive fine-tuning of a gated-fusion MLP on the frozen embeddings,
     using only the training labels; the best validation-AUPRC checkpoint is kept.

Usage (from algorithms/APF):
  python APF_main.py --dataset yelpchi --gpu 0
  python APF_main.py --dataset amazon --gpu 0
  python APF_main.py --dataset elliptic --gpu 0
  python APF_main.py --dataset tfinance --gpu 0
  python APF_main.py --dataset tsocial --gpu 0
  python APF_main.py --dataset comp --gpu 0
'''
from __future__ import print_function

import argparse
import copy
import os
import sys
import time

import numpy as np
import scipy.io as sio
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from algorithms.APF.APF import (
    APF, ChebNetII, DualDGI, build_finetuner, chebyshev_basis, cheb_operator,
    mrq_star_mean_matrix, node_norm_signal, simple_undirected_edges,
)
from utils.data_loader import (
    _resolve_mat_path, is_comp_name, load_comp_arrays, load_elliptic_arrays, load_tgraph_arrays,
)
from utils.evaluation import compute_classification_metrics, run_dir_from_args, save_run_outputs
from utils.hparams import apply_tuned_hparams, canonical_dataset
from utils.run_guard import run_guarded
from utils.split import protocol_split
from utils.torch_helpers import get_device, set_seed
from utils.training import add_protocol_split_args, add_save_args

# Paper Sec. 4.1 / App. H.4 and the official train.conf.yaml. YelpChi, Amazon, T-Finance,
# T-Social and Elliptic are paper datasets (GADBench). Values are those the official code
# actually runs: the YAML's 'hid_dims' entries (YelpChi / Elliptic 64) are a typo the code
# never reads, so the representation size stays at the default 32 there.
# Fine-tuning: Adam lr 0.01, 500 epochs, 2-layer MLP; pre-training patience 20.
# FDCompCN is not in the paper: its values below are the YAML 'default' block, used only
# when configs/tuned/APF/comp.json is absent.
_COMMON = dict(learning_rate=0.01, epochs=500, pt_patience=20, dropout=0.0, early_stop=0)
DATASET_DEFAULTS = {
    'yelpchi': dict(_COMMON, hid_dim=32, K=3, activation='Tanh', conv_norm='none',
                    feat_trans='no', pt_lr=1e-3, pt_wd=1e-4, pt_epochs=50,
                    weight_decay=1e-2, p_a=0.1, p_n=0.9),
    'amazon': dict(_COMMON, hid_dim=32, K=2, activation='Identity', conv_norm='none',
                   feat_trans='no', pt_lr=1e-3, pt_wd=1e-4, pt_epochs=20,
                   weight_decay=1e-2, p_a=0.1, p_n=0.9),
    'tfinance': dict(_COMMON, hid_dim=32, K=2, activation='Tanh', conv_norm='none',
                     feat_trans='l1', pt_lr=1e-3, pt_wd=1e-4, pt_epochs=100,
                     weight_decay=1e-4, p_a=0.3, p_n=1.0),
    'tsocial': dict(_COMMON, hid_dim=32, K=3, activation='ELU', conv_norm='batch',
                    feat_trans='l1', pt_lr=1e-3, pt_wd=0.0, pt_epochs=50,
                    weight_decay=1e-4, p_a=0.0, p_n=1.0),
    'elliptic': dict(_COMMON, hid_dim=32, K=2, activation='Tanh', conv_norm='none',
                     feat_trans='no', pt_lr=1e-3, pt_wd=1e-4, pt_epochs=100,
                     weight_decay=1e-4, p_a=0.4, p_n=0.7),
    'comp': dict(_COMMON, hid_dim=32, K=3, activation='PReLU', conv_norm='none',
                 feat_trans='no', pt_lr=1e-3, pt_wd=0.0, pt_epochs=200,
                 weight_decay=1e-4, p_a=0.5, p_n=0.5),
}


def parse_args():
    parser = argparse.ArgumentParser(description='APF')
    parser.add_argument('--dataset', type=str, default='yelpchi',
                        help='yelpchi / amazon / elliptic / tfinance / tsocial / comp')
    # Pre-training (encoder)
    parser.add_argument('--hid_dim', type=int, default=None, help='Representation size e.')
    parser.add_argument('--K', type=int, default=None, help='Chebyshev filter order.')
    parser.add_argument('--activation', type=str, default=None,
                        help='Encoder activation (torch.nn name: ReLU, ELU, PReLU, Tanh, Identity).')
    parser.add_argument('--conv_norm', type=str, default=None, choices=['none', 'batch', 'layer'],
                        help='Standardise after every propagation (official conv_norm).')
    parser.add_argument('--feat_trans', type=str, default=None,
                        choices=['no', 'l1', 'l2', 'bt', 'row'],
                        help='Feature transform of the official load_data.')
    parser.add_argument('--pt_lr', type=float, default=None, help='Pre-training Adam lr.')
    parser.add_argument('--pt_wd', type=float, default=None, help='Pre-training weight decay.')
    parser.add_argument('--pt_epochs', type=int, default=None, help='Max pre-training epochs.')
    parser.add_argument('--pt_patience', type=int, default=None,
                        help='Pre-training patience on the loss (official: 20).')
    parser.add_argument('--dual_disc', type=int, default=0,
                        help='1 = separate discriminators for the low / high branch.')
    parser.add_argument('--last_activate', type=int, default=1)
    # Fine-tuning (classifier)
    parser.add_argument('--finetune', type=str, default='NDAdaptive',
                        choices=['NDAdaptive', 'WoReg', 'Low', 'High', 'Mean', 'Concat',
                                 'Scalar', 'Vector', 'Attention'],
                        help='Fusion head (NDAdaptive = APF; the rest are the paper ablations).')
    parser.add_argument('--p_a', type=float, default=None, help='Gate target for anomalies.')
    parser.add_argument('--p_n', type=float, default=None, help='Gate target for normal nodes.')
    parser.add_argument('--bias', type=str, default='rand', choices=['rand', 'zero'],
                        help='Gate bias b_c (official: rand).')
    parser.add_argument('--dropout', type=float, default=None, help='Classifier dropout.')
    parser.add_argument('--epochs', type=int, default=None, help='Max fine-tuning epochs.')
    parser.add_argument('--learning_rate', type=float, default=None, help='Fine-tuning Adam lr.')
    parser.add_argument('--weight_decay', type=float, default=None, help='Fine-tuning weight decay.')
    parser.add_argument('--eval_interval', type=int, default=5,
                        help='Validate every N fine-tuning epochs (official: 5).')
    parser.add_argument('--gpu', type=str, default='0')
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--data_prefix', type=str, default='../../dataset/')
    parser.add_argument('--run_tag', type=str, default=None)
    add_save_args(parser)
    add_protocol_split_args(parser, early_stop=None)
    return apply_tuned_hparams(parser.parse_args(), 'APF', parser)


def apply_dataset_defaults(args):
    ds = canonical_dataset(args.dataset)
    defaults = DATASET_DEFAULTS.get(ds, DATASET_DEFAULTS['comp'])
    for key, value in defaults.items():
        if getattr(args, key, None) is None:
            setattr(args, key, value)
    args.dataset_str = ds
    return args


def load_apf_arrays(dataset, prefix):
    """Features, labels, edges (homogeneous graph) and the first labeled index.

    GADBench (the paper's data) uses the homogeneous graphs: the 'homo' union for YelpChi /
    Amazon, the single graph of T-Finance / T-Social / Elliptic. FDCompCN uses its 'homo'
    relation. Elliptic keeps the labeled transactions, as every other model in the toolbox.
    """
    ds = canonical_dataset(dataset)
    labeled_from = None
    if ds in ('yelpchi', 'amazon'):
        data = sio.loadmat(_resolve_mat_path('YelpChi.mat' if ds == 'yelpchi' else 'Amazon.mat',
                                             prefix=prefix))
        features = data['features']
        features = np.asarray(features.todense()) if sp.issparse(features) else np.asarray(features)
        labels = np.asarray(data['label']).reshape(-1)
        coo = sp.coo_matrix(data['homo'])
        src, dst = coo.row, coo.col
        if ds == 'amazon':
            labeled_from = 3305
    elif ds in ('tfinance', 'tsocial'):
        features, labels, src, dst = load_tgraph_arrays(ds, prefix=prefix)
    elif ds == 'elliptic':
        features, labels, src, dst = load_elliptic_arrays(prefix=prefix)
    elif ds == 'comp' or is_comp_name(dataset):
        data = load_comp_arrays('comp', prefix=prefix)
        features, labels = data['features'], data['labels']
        rels = {name: (s, d) for name, s, d in data['relations']}
        src, dst = rels['homo'] if 'homo' in rels else data['relations'][0][1:]
    else:
        raise ValueError("Unknown dataset '{}'. Use yelpchi, amazon, elliptic, tfinance, "
                         "tsocial, or comp.".format(dataset))
    return (np.ascontiguousarray(features, dtype=np.float32),
            np.ascontiguousarray(labels, dtype=np.int64), src, dst, labeled_from)


def transform_features(x, mode):
    """Official ``load_data`` feature transforms."""
    if mode == 'l1':
        return F.normalize(x, dim=1, p=1)
    if mode == 'l2':
        return F.normalize(x, dim=1, p=2)
    if mode == 'bt':
        return (x - x.mean(0, keepdim=True)) / x.std(0, unbiased=False, keepdim=True)
    if mode == 'row':
        return x / x.sum(dim=-1, keepdim=True).clamp(min=1.0)
    return x


def _auprc(y, prob):
    y = y.cpu().numpy()
    if len(np.unique(y)) < 2:
        return None
    return float(average_precision_score(y, prob.cpu().numpy()))


def pretrain(model, op, basis, x, mrq_mean, args):
    """Official pre-training loop: one Adam step on the low-pass loss, then one on the
    high-pass loss per epoch; keep the epoch with the lowest summed loss (patience 20)."""
    optimizer = torch.optim.Adam(model.parameters(), lr=args.pt_lr, weight_decay=args.pt_wd)
    best_loss, best_epoch, best_state = float('inf'), 0, None
    epoch = 0
    for epoch in range(1, args.pt_epochs + 1):
        model.train()
        total = 0.0
        for lowpass in (True, False):
            # DGI corruption: shuffle node features, then filter (the positive basis is fixed).
            perm = torch.randperm(x.size(0)).to(x.device)
            neg_basis = chebyshev_basis(op, x[perm], args.K, args.conv_norm)
            loss = model(basis, neg_basis, mrq_mean, lowpass=lowpass)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()
            del neg_basis, loss
        if total < best_loss:
            best_loss, best_epoch = total, epoch
            best_state = copy.deepcopy(model.state_dict())
        elif epoch - best_epoch > args.pt_patience:
            print('Pre-training early stop at epoch {:d}'.format(epoch))
            break
        print('Pre-train epoch {:d} loss: {:.4f} (best {:.4f} @ {:d})'.format(
            epoch, total, best_loss, best_epoch))
    if best_state is not None:
        model.load_state_dict(best_state)
    return best_epoch, best_loss, epoch


def finetune(classifier, z_l, z_h, x, labels, train_idx, valid_idx, args):
    """Official ``Evaluator4GAD`` loop on the frozen embeddings; selection by valid AUPRC."""
    optimizer = torch.optim.Adam(classifier.parameters(), lr=args.learning_rate,
                                 weight_decay=args.weight_decay)
    zl_tr, zh_tr, x_tr, y_tr = z_l[train_idx], z_h[train_idx], x[train_idx], labels[train_idx]
    zl_va, zh_va, x_va = z_l[valid_idx], z_h[valid_idx], x[valid_idx]
    use_reg = args.finetune == 'NDAdaptive'
    if use_reg:
        n_pos = int(y_tr.sum().item())
        reg_w = torch.ones_like(y_tr, dtype=torch.float32)
        reg_w[y_tr == 1] = (y_tr.numel() - n_pos) / max(n_pos, 1)
        target = torch.where(y_tr == 1, torch.full_like(reg_w, args.p_a),
                             torch.full_like(reg_w, args.p_n))

    early_stop = int(getattr(args, 'early_stop', 0) or 0)
    best_auc, best_epoch, best_state = -1.0, 0, None
    epoch = 0
    for epoch in range(1, args.epochs + 1):
        classifier.train()
        optimizer.zero_grad()
        if use_reg:
            logits, coefs = classifier(zl_tr, zh_tr, x_tr, return_coefs=True)
            loss = F.cross_entropy(logits, y_tr) + F.binary_cross_entropy(
                coefs.mean(1), target, weight=reg_w)
        else:
            loss = F.cross_entropy(classifier(zl_tr, zh_tr, x_tr), y_tr)
        loss.backward()
        optimizer.step()

        if epoch % args.eval_interval != 0:
            continue
        classifier.eval()
        with torch.no_grad():
            val_prob = torch.softmax(classifier(zl_va, zh_va, x_va), dim=1)[:, 1]
        auc = _auprc(labels[valid_idx], val_prob)
        auc = -1.0 if auc is None else auc
        if auc > best_auc:
            best_auc, best_epoch = float(auc), epoch
            best_state = copy.deepcopy(classifier.state_dict())
        print('Fine-tune epoch {:d} loss: {:.4f} valid AUPRC: {:.4f} (best {:.4f} @ {:d})'.format(
            epoch, loss.item(), auc, best_auc, best_epoch))
        if early_stop and epoch - best_epoch >= early_stop:
            print('Fine-tune early stop at epoch {:d}'.format(epoch))
            break
    if best_state is not None:
        classifier.load_state_dict(best_state)
    return best_auc, best_epoch, epoch


def train(args=None):
    """Train APF. ``args`` is an argparse Namespace (see ``parse_args``)."""
    if args is None:
        args = parse_args()
    args = apply_dataset_defaults(args)
    if getattr(args, 'train_ratio', None) is None:
        args.train_ratio = 0.4
    set_seed(args.seed)
    device = get_device(args.gpu)

    features, labels_np, src, dst, labeled_from = load_apf_arrays(args.dataset, args.data_prefix)
    n = int(features.shape[0])
    index = np.arange(labeled_from, n, dtype=np.int64) if labeled_from is not None else None
    train_np, valid_np, test_np, discarded_np, split_info = protocol_split(
        labels_np, train_ratio=args.train_ratio, seed=args.seed, indices=index)

    t_start = time.perf_counter()
    src, dst = simple_undirected_edges(src, dst, n)
    n_edges = int(src.size) // 2
    x = transform_features(torch.as_tensor(features, device=device), args.feat_trans)
    del features
    op = cheb_operator(src, dst, n, device)

    t_mrq = time.perf_counter()
    mrq_mean, n_selected = mrq_star_mean_matrix(src, dst, n, node_norm_signal(x), device)
    mrq_time = time.perf_counter() - t_mrq
    del src, dst
    print('MRQSampler: {:d} of {:d} directed neighbour slots selected ({:.1%}), {:.1f}s'.format(
        n_selected, 2 * n_edges, n_selected / max(2 * n_edges, 1), mrq_time))

    labels = torch.as_tensor(labels_np, dtype=torch.long, device=device)
    train_idx = torch.as_tensor(train_np, dtype=torch.long, device=device)
    valid_idx = torch.as_tensor(valid_np, dtype=torch.long, device=device)
    test_idx = torch.as_tensor(test_np, dtype=torch.long, device=device)
    n_class = int(labels.max().item()) + 1

    encoder = ChebNetII(x.size(1), args.hid_dim, args.K, args.activation,
                        last_activate=bool(args.last_activate))
    pretrainer = DualDGI(args.hid_dim, encoder, dual_disc=bool(args.dual_disc)).to(device)
    print('APF dataset={} nodes={} edges={} feat={} ({}) train={} valid={} test={} hid={} K={} '
          'act={} conv_norm={} pt_lr={} pt_wd={} finetune={} p_a={} p_n={} lr={} wd={}'.format(
              args.dataset_str, n, n_edges, x.size(1), args.feat_trans, len(train_np),
              len(valid_np), len(test_np), args.hid_dim, args.K, args.activation, args.conv_norm,
              args.pt_lr, args.pt_wd, args.finetune, args.p_a, args.p_n,
              args.learning_rate, args.weight_decay))

    # ---- Stage 1: anomaly-aware pre-training (label-free) ----
    t_pt = time.perf_counter()
    with torch.no_grad():
        basis = chebyshev_basis(op, x, args.K, args.conv_norm)
    pt_best_epoch, pt_best_loss, pt_epochs_run = pretrain(pretrainer, op, basis, x, mrq_mean, args)
    pretrainer.eval()
    with torch.no_grad():
        z_l = pretrainer.encoder(basis, lowpass=True)
        z_h = pretrainer.encoder(basis, lowpass=False)
    pt_time = time.perf_counter() - t_pt
    del basis, op, mrq_mean
    print('Pre-training: best epoch {:d} loss {:.4f}, {:.1f}s'.format(
        pt_best_epoch, pt_best_loss, pt_time))

    # ---- Stage 2: granularity-adaptive fine-tuning ----
    set_seed(args.seed)
    classifier = build_finetuner(args.finetune, x.size(1), args.hid_dim, n_class,
                                 args.dropout, bias=args.bias).to(device)
    best_auc, best_epoch, ft_epochs_run = finetune(
        classifier, z_l, z_h, x, labels, train_idx, valid_idx, args)
    train_time = time.perf_counter() - t_start
    print('train time=', '{:.5f}'.format(train_time))

    classifier.eval()
    with torch.no_grad():
        prob = torch.softmax(classifier(z_l, z_h, x), dim=-1)
        pred = F.one_hot(prob.argmax(dim=-1), num_classes=n_class).float()

    y_train = labels[train_idx].cpu().numpy()
    y_valid = labels[valid_idx].cpu().numpy()
    y_test = labels[test_idx].cpu().numpy()
    train_metrics = compute_classification_metrics(
        y_train, pred[train_idx].cpu().numpy(), prob[train_idx].cpu().numpy(), sigmoid=False)
    valid_metrics = compute_classification_metrics(
        y_valid, pred[valid_idx].cpu().numpy(), prob[valid_idx].cpu().numpy(), sigmoid=False)
    test_metrics = compute_classification_metrics(
        y_test, pred[test_idx].cpu().numpy(), prob[test_idx].cpu().numpy(), sigmoid=False)
    test_metrics = dict(test_metrics)
    test_metrics['valid_auc'] = valid_metrics.get('auroc')
    test_metrics['valid_auprc'] = valid_metrics.get('auprc')
    test_metrics['best_epoch'] = best_epoch
    test_metrics['epochs_executed'] = ft_epochs_run
    print('Train metrics:', train_metrics)
    print('Valid metrics:', valid_metrics)
    print('Test metrics:', test_metrics)

    out_dir = None
    if not args.no_save:
        config = {k: v for k, v in vars(args).items()}
        config['model'] = 'APF'
        config['n_edges'] = n_edges
        config['mrq_selected_neighbours'] = n_selected
        config['mrq_time_sec'] = mrq_time
        config['pretrain_time_sec'] = pt_time
        config['pretrain_best_epoch'] = pt_best_epoch
        config['pretrain_best_loss'] = pt_best_loss
        config['pretrain_epochs_executed'] = pt_epochs_run
        config['best_valid_auprc'] = best_auc if best_auc >= 0 else None
        config['best_epoch'] = best_epoch
        config['epochs_executed'] = ft_epochs_run
        config['feat_dim'] = int(x.size(1))
        out_dir = run_dir_from_args(args, 'APF')
        save_run_outputs(
            out_dir, 'APF', config, split_info,
            test_metrics, model=APF(pretrainer, classifier), train_metrics=train_metrics,
            predictions=pred[test_idx].cpu().numpy(),
            probabilities=prob[test_idx].cpu().numpy(),
            train_indices=train_np, test_indices=test_np,
            valid_indices=valid_np,
            discarded_indices=discarded_np,
            y_train=y_train, y_test=y_test,
            train_time=train_time,
        )
    return test_metrics, out_dir


def main():
    run_guarded(train, parse_args(), 'APF')


if __name__ == '__main__':
    main()
