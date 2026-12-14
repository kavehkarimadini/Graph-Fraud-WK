'''
GraphConsis training with PyTorch Geometric.
Usage:
  python supervised_train.py --train_prefix ../../dataset/ --file_name YelpChi.mat --epochs 3
'''
from __future__ import division
from __future__ import print_function

import argparse
import copy
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from algorithms.GraphConsis.supervised_models import RelationGraph, SupervisedGraphconsis
from algorithms.GraphConsis.utils import load_data
from utils.hparams import apply_tuned_hparams, canonical_dataset
from utils.evaluation import compute_classification_metrics, run_dir_from_args, save_run_outputs
from utils.run_guard import run_guarded
from utils.selection import NoValidCheckpoint, require_checkpoint, verify_replay
from utils.split import assert_test_allowed, in_validation_only
from utils.torch_helpers import get_device, set_seed
from utils.training import add_protocol_split_args, add_save_args

# Paper Sec. 4.1.3 (YelpChi only): Adam, cross-entropy, 2 layers, 10 / 5 sampled
# neighbours, hidden 200 / 100. Not stated in the paper: the context-embedding size (128,
# as in the authors' README example) and the consistency threshold (0.1 on the score of
# L2-normalised embeddings, see supervised_models.py). Other datasets are not in the paper:
# their values are only the fallback when configs/tuned/GraphConsis/<dataset>.json is absent.
_PAPER = dict(dim_1=200, dim_2=100, samples_1=10, samples_2=5, context_dim=128,
              consis_threshold=0.1)
DATASET_DEFAULTS = {
    'yelpchi': dict(_PAPER),
    # 5.8M nodes: a 128-d context table plus its Adam state would take ~12 GB.
    'tsocial': dict(_PAPER, dim_1=64, dim_2=32, context_dim=16),
}
FALLBACK_DEFAULTS = dict(_PAPER)
# Training budget: the single source for the CLI, the notebook and the tuner (all read
# DATASET_DEFAULTS). The paper does not state epochs, patience or batch size. The T-Social
# values (20 epochs, batch 256) are resource-driven reductions that still need the
# supervisor's approval or a reference setting: see UNAPPROVED_REDUCTIONS.
_BUDGET = dict(epochs=50, early_stop=25, batch_size=512)
DATASET_DEFAULTS['yelpchi'].update(_BUDGET)
DATASET_DEFAULTS['tsocial'].update(_BUDGET, epochs=20, batch_size=256)
FALLBACK_DEFAULTS.update(_BUDGET)
UNAPPROVED_REDUCTIONS = {'tsocial': ['epochs 50 -> 20', 'batch_size 512 -> 256', 'dim_1/dim_2 200/100 -> 64/32', 'context_dim 128 -> 16']}


def apply_dataset_defaults(args):
    ds = canonical_dataset(getattr(args, 'dataset_str', None) or args.file_name)
    for key, value in DATASET_DEFAULTS.get(ds, FALLBACK_DEFAULTS).items():
        if getattr(args, key, None) is None:
            setattr(args, key, value)
    return args


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='graphsage_mean')
    parser.add_argument('--learning_rate', type=float, default=0.01)
    parser.add_argument('--train_prefix', type=str, default='../../dataset/')
    parser.add_argument('--file_name', type=str, default='YelpChi.mat')
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--dropout', type=float, default=0.0)
    parser.add_argument('--weight_decay', type=float, default=0.0)
    parser.add_argument('--dim_1', type=int, default=None, help='Layer-1 width (paper: 200).')
    parser.add_argument('--dim_2', type=int, default=None, help='Layer-2 width (paper: 100).')
    parser.add_argument('--consis_threshold', type=float, default=None,
                        help='Drop neighbours whose consistency score (Eq. 3) is below this.')
    parser.add_argument('--batch_size', type=int, default=None)
    parser.add_argument('--sigmoid', action='store_true',
                        help='Independent sigmoid/BCE outputs instead of the paper\'s softmax / '
                             'cross-entropy (not used in the benchmark).')
    parser.add_argument('--context_dim', type=int, default=None,
                        help='Context-embedding size (Eq. 2); 0 disables it.')
    parser.add_argument('--final_activation', type=str, default='identity', choices=['identity', 'relu'],
                        help='Last-layer activation. identity follows the released code; relu is '
                             'the earlier port, for diagnostics only.')
    parser.add_argument('--gpu', type=str, default='0')
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--samples_1', type=int, default=None)
    parser.add_argument('--samples_2', type=int, default=None)
    parser.add_argument('--run_tag', type=str, default=None,
                        help='Optional suffix on the output folder (e.g. a timestamp).')
    add_save_args(parser)
    add_protocol_split_args(parser, early_stop=None)
    return apply_tuned_hparams(parser.parse_args(), 'GraphConsis', parser)


def predict_split(model, x, graph, y, idx, sigmoid):
    with torch.no_grad():
        logits = model.forward_full(x, graph)
        preds = model.predict(logits)
        y_true = y[idx].cpu().numpy()
        y_pred = preds[idx].cpu().numpy()
    metrics = compute_classification_metrics(y_true, y_pred, y_pred, sigmoid=sigmoid)
    return metrics, y_true, y_pred


def train(args=None):
    """Train GraphConsis. ``args`` is an argparse Namespace (see ``parse_args``)."""
    if args is None:
        args = parse_args()
    args = apply_dataset_defaults(args)
    set_seed(args.seed)
    device = get_device(args.gpu)
    dataset_name = os.path.splitext(os.path.basename(args.file_name))[0]
    if getattr(args, 'dataset_str', None) is None:
        args.dataset_str = dataset_name
    train_ratio = getattr(args, 'train_ratio', 0.4)
    x, edge_indices, y, train_idx, valid_idx, test_idx, split_info = load_data(
        args.train_prefix, args.file_name, train_ratio=train_ratio, seed=args.seed)
    x = x.to(device)
    y = y.to(device)
    graph = RelationGraph(edge_indices, x.size(0), device)
    num_relations = len(edge_indices)
    del edge_indices
    train_idx = train_idx.to(device)
    valid_idx = valid_idx.to(device)
    test_idx = test_idx.to(device)
    discarded = split_info.pop('discarded_idx', None)
    num_classes = int(y.max().item()) + 1

    model = SupervisedGraphconsis(
        in_channels=x.size(1),
        dims=[args.dim_1, args.dim_2],
        num_classes=num_classes,
        num_relations=num_relations,
        num_nodes=x.size(0),
        context_dim=args.context_dim,
        samples=[args.samples_1, args.samples_2],
        threshold=args.consis_threshold,
        dropout=args.dropout,
        sigmoid_loss=args.sigmoid,
        eval_seed=args.seed,
        final_activation=getattr(args, 'final_activation', 'identity'),
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    early_stop = int(getattr(args, 'early_stop', 0) or 0)
    if int(args.epochs) < 1:
        raise NoValidCheckpoint('epochs must be at least 1 (got {})'.format(args.epochs))

    best_state = None
    best_auc = -1.0
    best_epoch = 0
    stop_steps = 0
    t_start = time.perf_counter()
    for epoch in range(args.epochs):
        model.train()
        model.refresh_scores(x, graph)      # layer-2 sampling scores for this epoch
        permutation = train_idx[torch.randperm(train_idx.size(0), device=device)]
        total_loss = steps = 0
        for start in range(0, permutation.size(0), args.batch_size):
            batch = permutation[start:start + args.batch_size]
            optimizer.zero_grad()
            loss = model.loss(model.forward_batch(x, graph, batch), y[batch])
            loss.backward()
            torch.nn.utils.clip_grad_value_(model.parameters(), 5.0)
            optimizer.step()
            total_loss += loss.item()
            steps += 1

        model.eval()
        valid_metrics, _, _ = predict_split(model, x, graph, y, valid_idx, args.sigmoid)
        auc = valid_metrics.get('auprc')
        if auc is None:
            auc = -1.0
        if auc > best_auc:
            best_auc = float(auc)
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stop_steps = 0
        else:
            stop_steps += 1
        print('Epoch {:d} loss: {:.4f} valid AUPRC: {:.4f} (best {:.4f} @ {:d})'.format(
            epoch, total_loss / max(steps, 1), float(auc), best_auc, best_epoch))
        if early_stop and stop_steps >= early_stop:
            print('Early stop at epoch {:d}'.format(epoch))
            break

    train_time = time.perf_counter() - t_start
    print('train time=', '{:.5f}'.format(train_time))
    epochs_executed = epoch + 1
    require_checkpoint(best_state, best_auc, epochs_executed)
    model.load_state_dict(best_state)
    model.eval()
    replay_auc = predict_split(model, x, graph, y, valid_idx, args.sigmoid)[0].get('auprc')
    verify_replay(replay_auc, best_auc)
    if in_validation_only():
        # Tuning run: report the selected checkpoint's validation AUPRC and stop. No train or
        # test scoring happens here, and nothing is saved.
        return {'valid_auprc': float(best_auc), 'best_epoch': best_epoch,
                'epochs_executed': epochs_executed}, None
    assert_test_allowed()
    train_metrics, _, _ = predict_split(model, x, graph, y, train_idx, args.sigmoid)
    valid_metrics, _, _ = predict_split(model, x, graph, y, valid_idx, args.sigmoid)
    test_metrics, y_true, y_pred = predict_split(model, x, graph, y, test_idx, args.sigmoid)
    test_metrics = dict(test_metrics)
    test_metrics['valid_auc'] = valid_metrics.get('auroc')
    test_metrics['valid_auprc'] = valid_metrics.get('auprc')
    print('Train metrics:', train_metrics)
    print('Valid metrics:', valid_metrics)
    print('Test metrics:', test_metrics)

    out_dir = None
    if not args.no_save:
        config = {k: v for k, v in vars(args).items()}
        config['model'] = 'GraphConsis'
        config['best_valid_auprc'] = best_auc if best_auc >= 0 else None
        config['best_epoch'] = best_epoch
        out_dir = run_dir_from_args(args, 'GraphConsis')
        save_run_outputs(
            out_dir, 'GraphConsis', config, split_info,
            test_metrics, model=model, train_metrics=train_metrics,
            predictions=np.eye(y_pred.shape[1], dtype=np.float32)[y_pred.argmax(1)],
            probabilities=y_pred,
            train_indices=train_idx.cpu().numpy(), test_indices=test_idx.cpu().numpy(),
            valid_indices=valid_idx.cpu().numpy(),
            discarded_indices=discarded,
            y_train=y[train_idx].cpu().numpy(), y_test=y_true,
            train_time=train_time,
        )
    return test_metrics, out_dir


def main():
    run_guarded(train, parse_args(), 'GraphConsis')


if __name__ == '__main__':
    main()
