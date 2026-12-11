"""GAGA: Group AGgregation enhanced TrAnsformer (Wang et al., WWW 2023).

Port of the authors' PyTorch release (reference/GAGA-master.zip, ``pytorch_gaga``):

* **Group aggregation** (Sec. 4.2, Algorithm 1; release ``preprocessing/data_utils.py``).
  For every target node v, relation r and hop k = 1..K, the k-hop neighbourhood (with
  self-loops, so it contains every node within k hops, v included) is split into three
  groups by the *training* labels: benign (h-), fraud (h+) and unknown (h*). Nodes whose
  label is not observed (validation, test, discarded and unlabelled nodes) and the target
  node itself (target-node masking) are unknown. Each group is the mean of its members' raw
  features (zeros when empty). The sequence of one node is, per relation,
  ``[x_v, h-^1, h+^1, h*^1, ..., h-^K, h+^K, h*^K]``, so its length is ``R * (3K + 1)``.
  This is a fixed preprocessing step (``group_sequences``), computed once per split.
* **Learnable encodings** (Sec. 4.3; release ``modules/embedding.py``): every token is
  linearly projected (Linear + ReLU), and hop, relation and group embeddings are added
  (Eq. 7). The target token gets hop 0 and the unknown group (Eq. 4 and 6).
* **Transformer encoder + inter-aggregation** (Sec. 4.3.5, 4.4; release
  ``modules/models.py``): ``nn.TransformerEncoder``; the output at each relation's target
  token is taken and concatenated, and a linear layer gives the two class logits.
"""
from __future__ import print_function

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn

N_GROUPS = 3  # benign, fraud, unknown (Sec. 4.2.1: binary labels -> C + 1 groups)


def relation_adjacency(src, dst, n):
    """Symmetric binary adjacency with exactly one self-loop per node (release:
    ``remove_self_loop`` then ``add_self_loop``)."""
    src = np.asarray(src, dtype=np.int64)
    dst = np.asarray(dst, dtype=np.int64)
    keep = src != dst
    src, dst = src[keep], dst[keep]
    loops = np.arange(n, dtype=np.int64)
    rows = np.concatenate([src, dst, loops])
    cols = np.concatenate([dst, src, loops])
    adj = sp.csr_matrix((np.ones(rows.size, dtype=np.float32), (rows, cols)), shape=(n, n))
    adj.sum_duplicates()
    adj.data[:] = 1.0
    return adj


def _sample_hop(frontier, adj, fanout, rng):
    """One sampled hop (release ``_sample_multi_hop_neighbors`` with a fanout): for every
    row, draw ``fanout`` edges with replacement from the multiset of edges leaving its
    frontier, i.e. a frontier node with probability proportional to its degree and then
    one of its neighbours uniformly, and keep the distinct endpoints."""
    deg = np.diff(adj.indptr).astype(np.float64)
    frontier = frontier.tocsr()
    rows_out, cols_out = [], []
    for i in range(frontier.shape[0]):
        f = frontier.indices[frontier.indptr[i]:frontier.indptr[i + 1]]
        w = deg[f]
        total = int(w.sum())
        if total == 0:
            continue
        if total <= fanout:
            nbr = np.concatenate([adj.indices[adj.indptr[u]:adj.indptr[u + 1]] for u in f])
        else:
            pick = rng.choice(f.size, size=fanout, replace=True, p=w / w.sum())
            u = f[pick]
            off = (rng.random(fanout) * deg[u]).astype(np.int64)
            nbr = adj.indices[adj.indptr[u] + off]
        nbr = np.unique(nbr)
        rows_out.append(np.full(nbr.size, i, dtype=np.int64))
        cols_out.append(nbr)
    if not rows_out:
        return sp.csr_matrix(frontier.shape, dtype=np.float32)
    r = np.concatenate(rows_out)
    c = np.concatenate(cols_out)
    return sp.csr_matrix((np.ones(r.size, dtype=np.float32), (r, c)), shape=frontier.shape)


def _chunks(adj, n_hops, budget):
    """Row chunks whose (upper bound on) multi-hop expansion stays near ``budget`` entries."""
    n = adj.shape[0]
    deg = np.diff(adj.indptr).astype(np.float64)
    cost = deg.copy()
    if n_hops >= 2:
        cost = adj @ deg  # entries of the 2-hop product before deduplication
    cost = np.maximum(cost, 1.0) * max(1, n_hops - 1)
    bounds, start, acc = [], 0, 0.0
    for i in range(n):
        acc += cost[i]
        if acc >= budget:
            bounds.append((start, i + 1))
            start, acc = i + 1, 0.0
    if start < n:
        bounds.append((start, n))
    return bounds


def group_sequences(features, labels, train_idx, relations, n_hops=2, fanouts=None,
                    seed=0, budget=2e7, log=print):
    """Group-aggregated feature sequences for every node (Algorithm 1).

    Args:
        features: (n, d) float array, already normalised.
        labels: (n,) int array; only ``labels[train_idx]`` is read.
        train_idx: indices whose labels are observed (the training set).
        relations: list of (name, src, dst).
        n_hops: K.
        fanouts: None for full neighbourhoods (the paper's setting, release ``--fanouts -1
            -1``), else one int per hop (-1 = full) for sampled neighbourhoods.
    Returns:
        (n, R * (3K + 1), d) float32 array.
    """
    features = np.asarray(features, dtype=np.float32)
    n, d = features.shape
    observed = np.zeros(n, dtype=bool)
    observed[train_idx] = True
    pos = (observed & (labels == 1)).astype(np.float32)
    neg = (observed & (labels == 0)).astype(np.float32)
    x_pos = features * pos[:, None]
    x_neg = features * neg[:, None]
    # one product gives the sums of every group and the counts: [X, X+, X-, 1, +, -]
    rhs = np.hstack([features, x_pos, x_neg, np.ones((n, 1), np.float32),
                     pos[:, None], neg[:, None]]).astype(np.float32)
    rng = np.random.default_rng(seed)
    fanouts = list(fanouts) if fanouts else [-1] * n_hops
    if len(fanouts) != n_hops:
        raise ValueError('fanouts needs one value per hop ({} hops, got {})'.format(n_hops, fanouts))

    seq_len = len(relations) * (N_GROUPS * n_hops + 1)
    out = np.zeros((n, seq_len, d), dtype=np.float32)
    block = N_GROUPS * n_hops + 1
    for r_i, (name, src, dst) in enumerate(relations):
        adj = relation_adjacency(src, dst, n)
        base = r_i * block
        out[:, base] = features
        reach_total = 0
        full_hops = n_hops if all(f < 0 for f in fanouts) else 1
        for lo, hi in _chunks(adj, full_hops, budget):
            rows = np.arange(lo, hi)
            reach = adj[lo:hi]
            for k in range(n_hops):
                if k > 0:
                    if fanouts[k] < 0:
                        reach = reach @ adj
                        reach.data[:] = 1.0
                    else:
                        reach = _sample_hop(reach, adj, fanouts[k], rng)
                elif fanouts[0] >= 0:
                    reach = _sample_hop(sp.csr_matrix(
                        (np.ones(hi - lo, np.float32), (np.arange(hi - lo), rows)), shape=(hi - lo, n)),
                        adj, fanouts[0], rng)
                reach_total += reach.nnz
                agg = np.asarray(reach @ rhs)
                s_all, s_pos, s_neg = agg[:, :d], agg[:, d:2 * d], agg[:, 2 * d:3 * d]
                c_all, c_pos, c_neg = agg[:, 3 * d], agg[:, 3 * d + 1], agg[:, 3 * d + 2]
                # target-node masking: v is in its own neighbourhood (self-loop); its label
                # must not be used, so a training target moves from its class group to h*.
                own = np.asarray(reach[np.arange(hi - lo), rows]).ravel() > 0
                tp = own & (pos[rows] > 0)
                tn = own & (neg[rows] > 0)
                s_pos[tp] -= features[rows[tp]]
                c_pos[tp] -= 1
                s_neg[tn] -= features[rows[tn]]
                c_neg[tn] -= 1
                s_unk = s_all - s_pos - s_neg
                c_unk = c_all - c_pos - c_neg
                off = base + 1 + N_GROUPS * k
                for g, (s, c) in enumerate(((s_neg, c_neg), (s_pos, c_pos), (s_unk, c_unk))):
                    mean = s / np.maximum(c, 1.0)[:, None]
                    mean[c <= 0] = 0.0
                    out[lo:hi, off + g] = mean
        log('  GAGA group aggregation: relation {} ({} edges), {} hop(s), '
            'mean neighbourhood size {:.1f}'.format(
                name, (adj.nnz - n) // 2, n_hops, reach_total / max(n * n_hops, 1)))
    return out


class GAGAEncoder(nn.Module):
    """Linear projection + hop / relation / group encodings (Sec. 4.3, Eq. 4-7)."""

    def __init__(self, feat_dim, emb_dim, n_hops, n_relations, dropout):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(feat_dim, emb_dim), nn.ReLU())
        self.hop_embedding = nn.Embedding(n_hops + 1, emb_dim)
        self.relation_embedding = nn.Embedding(n_relations, emb_dim)
        self.group_embedding = nn.Embedding(N_GROUPS, emb_dim)
        self.dropout = nn.Dropout(dropout)
        block = N_GROUPS * n_hops + 1
        hop = [0] + [k for k in range(1, n_hops + 1) for _ in range(N_GROUPS)]
        grp = [N_GROUPS - 1] + list(range(N_GROUPS)) * n_hops  # target -> unknown group
        self.register_buffer('hop_idx', torch.tensor(hop * n_relations), persistent=False)
        self.register_buffer('rel_idx', torch.arange(n_relations).repeat_interleave(block),
                             persistent=False)
        self.register_buffer('grp_idx', torch.tensor(grp * n_relations), persistent=False)

    def forward(self, x):                    # x: (B, S, d)
        enc = (self.hop_embedding(self.hop_idx) + self.relation_embedding(self.rel_idx)
               + self.group_embedding(self.grp_idx))
        return self.dropout(self.proj(x) + enc.unsqueeze(0))


class GAGA(nn.Module):
    def __init__(self, feat_dim, emb_dim, n_hops, n_relations, n_heads, ff_dim, n_layers,
                 dropout=0.1, n_classes=2):
        super().__init__()
        self.encoder = GAGAEncoder(feat_dim, emb_dim, n_hops, n_relations, dropout)
        # release: nn.TransformerEncoderLayer(emb_dim, n_heads, ff_dim, dropout) with the
        # PyTorch defaults (post-norm, ReLU); batch_first only changes the tensor layout.
        layer = nn.TransformerEncoderLayer(emb_dim, n_heads, ff_dim, dropout, batch_first=True)
        self.transformer = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.head = nn.Linear(emb_dim * n_relations, n_classes)
        self.block = N_GROUPS * n_hops + 1
        self.n_relations = n_relations
        for p in self.parameters():          # release init_weights
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, x):                    # x: (B, S, d)
        h = self.transformer(self.encoder(x))
        target = h[:, ::self.block]          # each relation's target token (Sec. 4.4)
        return self.head(target.reshape(target.size(0), -1))
