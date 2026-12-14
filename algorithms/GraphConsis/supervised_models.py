'''GraphConsis (Liu et al., SIGIR 2020), Sec. 3, in plain PyTorch.

Each layer l (Eq. 1): ``h_v^(l) = act_l(W_l [h_v^(l-1) || AGG^(l)(v)])`` with ``act_1 = ReLU``
and, as in the authors' released code (DGFraud ``GraphConsis/models.py``), an identity
``act_2``, so the L2-normalised embedding given to the classifier can have either sign.
``final_activation='relu'`` reproduces the earlier port for comparison only.

- Context embedding (Eq. 2): the first-layer input of node v is ``x_v || c_v`` with a trainable
  ``c_v``.
- Neighbour sampling (Eqs. 3-4): for every (neighbour, relation) pair of v, the consistency
  score is ``s = exp(-||h_u - h_v||^2)`` on the layer input. Pairs with ``s < threshold`` are
  dropped; the survivors are sampled with probability ``s / sum(s)`` (``samples_l`` per node,
  without replacement; all survivors if fewer). Scores are taken on L2-normalised rows, so
  ``s`` lies in ``[e^-4, 1]`` whatever the feature scale (the paper does not fix the scale).
- Relation attention (Eqs. 5-6): each relation has a trainable vector ``t_r`` per layer. A
  sampled neighbour q of v gets ``alpha_q = softmax_q(LeakyReLU([h_q || t_{r_q}] a))``, and
  ``AGG(v) = sum_q alpha_q h_q``. A node with no surviving neighbour aggregates a zero vector.

Sampling uses detached scores; gradients flow through the attention weights and the sampled
embeddings.

Training is mini-batched like GraphSAGE: for a batch of centres only their sampled 2-hop
neighbourhood is computed. The layer-1 sampling scores are exact (they use the layer input
``x || c``); the layer-2 scores use layer-1 embeddings refreshed once per epoch with a full
no-grad pass (``refresh_scores``), since the scores only choose which neighbours to sample.
Evaluation runs full-graph, layer by layer, with a fixed-seed sampler, so it is reproducible.
'''
import torch
import torch.nn as nn
import torch.nn.functional as F


def _segment_softmax(scores, seg, n):
    """Softmax of ``scores`` within groups ``seg`` (values in ``[0, n)``)."""
    smax = torch.full((n,), float('-inf'), device=scores.device, dtype=scores.dtype)
    smax = smax.scatter_reduce(0, seg, scores, reduce='amax', include_self=True)
    ex = torch.exp(scores - smax[seg])
    den = torch.zeros(n, device=scores.device, dtype=scores.dtype).index_add_(0, seg, ex)
    return ex / den[seg].clamp(min=1e-16)


class RelationGraph(object):
    """All relations as one in-edge CSR: for centre v, ``src[indptr[v]:indptr[v+1]]`` are its
    neighbours and ``rel`` their relation index. Self-loops are dropped."""

    def __init__(self, edge_indices, n, device):
        srcs, dsts, rels = [], [], []
        for r, ei in enumerate(edge_indices):
            ei = ei.to(device)
            keep = ei[0] != ei[1]
            srcs.append(ei[0][keep])
            dsts.append(ei[1][keep])
            rels.append(torch.full((int(keep.sum()),), r, dtype=torch.long, device=device))
        src, dst, rel = torch.cat(srcs), torch.cat(dsts), torch.cat(rels)
        order = torch.argsort(dst, stable=True)
        self.src, self.rel = src[order], rel[order]
        self.indptr = torch.zeros(n + 1, dtype=torch.long, device=device)
        self.indptr[1:] = torch.cumsum(torch.bincount(dst, minlength=n), 0)
        self.n = n
        self.num_relations = len(edge_indices)

    def in_edges(self, nodes):
        """Positions (into ``src`` / ``rel``) of the in-edges of ``nodes`` and, per edge, the
        index into ``nodes`` of its centre."""
        start, end = self.indptr[nodes], self.indptr[nodes + 1]
        deg = end - start
        seg = torch.repeat_interleave(torch.arange(nodes.numel(), device=nodes.device), deg)
        offs = torch.arange(seg.numel(), device=nodes.device) - torch.repeat_interleave(
            torch.cumsum(deg, 0) - deg, deg)
        return start[seg] + offs, seg


@torch.no_grad()
def sample_neighbors(graph, nodes, score_of, n_samples, threshold, generator=None,
                     chunk=1 << 22):
    """Eqs. 3-4 for the centres ``nodes``. ``score_of(ids)`` returns the L2-normalised layer
    input of the global ids. Returns ``(src_global, centre_pos, rel)`` of the sampled pairs,
    where ``centre_pos`` indexes ``nodes``."""
    device = nodes.device
    out_s, out_c, out_r = [], [], []
    # Chunk over centres so the per-edge buffers stay bounded on large graphs.
    csum = torch.cumsum(graph.indptr[nodes + 1] - graph.indptr[nodes], 0)
    total, lo = nodes.numel(), 0
    while lo < total:
        base = int(csum[lo - 1]) if lo > 0 else 0
        hi = int(torch.searchsorted(csum, torch.tensor(base + chunk, device=device), right=True))
        hi = min(max(hi, lo + 1), total)
        part = nodes[lo:hi]
        pos, seg = graph.in_edges(part)
        if pos.numel():
            src = graph.src[pos]
            logit = -(score_of(src) - score_of(part)[seg]).pow(2).sum(1)     # log s
            keep = logit >= torch.log(torch.tensor(threshold, device=device)) \
                if threshold > 0 else torch.ones_like(logit, dtype=torch.bool)
            idx = torch.nonzero(keep, as_tuple=False).view(-1)
            if idx.numel():
                # Gumbel-top-k: sampling without replacement with probability prop. to s.
                u = torch.rand(idx.numel(), device=device, generator=generator)
                key = logit[idx] - torch.log(-torch.log(u.clamp_(1e-12, 1 - 1e-12)))
                order = torch.argsort(key, descending=True)
                order = order[torch.argsort(seg[idx][order], stable=True)]
                sseg = seg[idx][order]
                first = torch.ones_like(sseg, dtype=torch.bool)
                first[1:] = sseg[1:] != sseg[:-1]
                ar = torch.arange(sseg.numel(), device=device)
                start = torch.cummax(torch.where(first, ar, torch.zeros_like(ar)), 0).values
                take = idx[order[(ar - start) < n_samples]]
                out_s.append(src[take])
                out_c.append(seg[take] + lo)
                out_r.append(graph.rel[pos[take]])
        lo = hi
    if not out_s:
        e = torch.zeros(0, dtype=torch.long, device=device)
        return e, e, e
    return torch.cat(out_s), torch.cat(out_c), torch.cat(out_r)


class GraphConsisLayer(nn.Module):
    def __init__(self, in_dim, out_dim, num_relations, negative_slope=0.2, activation='relu'):
        super().__init__()
        if activation not in ('relu', 'identity'):
            raise ValueError('activation must be relu or identity, got {!r}'.format(activation))
        self.activation = activation
        self.rel_vec = nn.Parameter(torch.empty(num_relations, in_dim))   # t_r
        self.att = nn.Linear(2 * in_dim, 1, bias=False)                     # a
        self.lin = nn.Linear(2 * in_dim, out_dim)                          # W_l
        self.leaky = nn.LeakyReLU(negative_slope)
        nn.init.xavier_uniform_(self.rel_vec)

    def forward(self, h_centre, h_nb, centre_pos, rel):
        """``h_centre``: (m, d) centres; ``h_nb``: (E, d) sampled neighbours of centre
        ``centre_pos`` (E,) through relation ``rel`` (E,)."""
        m = h_centre.size(0)
        agg = h_centre.new_zeros(h_centre.shape)
        if h_nb.size(0):
            score = self.leaky(self.att(torch.cat([h_nb, self.rel_vec[rel]], 1)).squeeze(-1))
            alpha = _segment_softmax(score, centre_pos, m)
            agg = agg.index_add(0, centre_pos, alpha.unsqueeze(1) * h_nb)
        out = self.lin(torch.cat([h_centre, agg], 1))
        return F.relu(out) if self.activation == 'relu' else out


class SupervisedGraphconsis(nn.Module):
    def __init__(self, in_channels, dims, num_classes, num_relations, num_nodes,
                 context_dim=0, samples=(10, 5), threshold=0.1, dropout=0.0,
                 sigmoid_loss=False, eval_seed=0, final_activation='identity'):
        super().__init__()
        assert len(dims) == len(samples) == 2, 'GraphConsis uses two layers (paper Sec. 4.1.3)'
        self.dropout = dropout
        self.sigmoid_loss = sigmoid_loss
        self.samples = list(samples)
        self.threshold = float(threshold)
        self.eval_seed = int(eval_seed)
        self.context_emb = None
        if context_dim > 0:
            self.context_emb = nn.Parameter(torch.empty(num_nodes, context_dim))
            nn.init.xavier_uniform_(self.context_emb)
        in_dims = [in_channels + context_dim, dims[0]]
        self.layers = nn.ModuleList(
            GraphConsisLayer(i, o, num_relations, activation=act)
            for i, o, act in zip(in_dims, dims, ('relu', final_activation)))
        self.classifier = nn.Linear(dims[-1], num_classes)
        self._h1_scores = None

    def _input(self, x, ids):
        h = x[ids]
        if self.context_emb is not None:
            h = torch.cat([h, self.context_emb[ids]], 1)
        return h

    def _input_scores(self, x):
        def score_of(ids):
            return F.normalize(self._input(x, ids).detach(), dim=1)
        return score_of

    def _drop(self, h):
        return F.dropout(h, self.dropout, self.training)

    @torch.no_grad()
    def _full_layer1(self, x, graph, generator=None, chunk=1 << 18):
        all_ids = torch.arange(graph.n, device=x.device)
        s, c, r = sample_neighbors(graph, all_ids, self._input_scores(x), self.samples[0],
                                   self.threshold, generator)
        h1 = []
        for lo in range(0, graph.n, chunk):
            hi = min(lo + chunk, graph.n)
            m = (c >= lo) & (c < hi)
            h1.append(self.layers[0](self._input(x, all_ids[lo:hi]), self._input(x, s[m]),
                                     c[m] - lo, r[m]))
        return torch.cat(h1, 0)

    @torch.no_grad()
    def refresh_scores(self, x, graph):
        """Layer-1 embeddings (no grad) used to score layer-2 neighbours in training."""
        was = self.training
        self.eval()
        self._h1_scores = F.normalize(self._full_layer1(x, graph), dim=1)
        self.train(was)

    def forward_batch(self, x, graph, batch):
        """Logits of the centres ``batch`` from their sampled 2-hop neighbourhood."""
        if self._h1_scores is None:
            self.refresh_scores(x, graph)
        h1s = self._h1_scores
        s2, c2, r2 = sample_neighbors(graph, batch, lambda ids: h1s[ids], self.samples[1],
                                      self.threshold)
        need1 = torch.unique(torch.cat([batch, s2]))                  # nodes needing h^(1)
        s1, c1, r1 = sample_neighbors(graph, need1, self._input_scores(x), self.samples[0],
                                      self.threshold)
        h1 = self.layers[0](self._drop(self._input(x, need1)), self._drop(self._input(x, s1)),
                            c1, r1)
        pos = lambda ids: torch.searchsorted(need1, ids)
        h2 = self.layers[1](self._drop(h1[pos(batch)]), self._drop(h1[pos(s2)]), c2, r2)
        return self.classifier(F.normalize(h2, p=2, dim=-1))

    @torch.no_grad()
    def forward_full(self, x, graph, chunk=1 << 18):
        """Logits of every node (eval mode, fixed-seed sampler)."""
        gen = torch.Generator(device=x.device)
        gen.manual_seed(self.eval_seed)
        h1 = self._full_layer1(x, graph, gen)
        all_ids = torch.arange(graph.n, device=x.device)
        h1n = F.normalize(h1, dim=1)
        s, c, r = sample_neighbors(graph, all_ids, lambda ids: h1n[ids], self.samples[1],
                                   self.threshold, gen)
        out = []
        for lo in range(0, graph.n, chunk):
            hi = min(lo + chunk, graph.n)
            m = (c >= lo) & (c < hi)
            h2 = self.layers[1](h1[lo:hi], h1[s[m]], c[m] - lo, r[m])
            out.append(self.classifier(F.normalize(h2, p=2, dim=-1)))
        return torch.cat(out, 0)

    def loss(self, logits, labels):
        if self.sigmoid_loss:
            if labels.dim() == 1:
                labels = F.one_hot(labels.long(), num_classes=logits.size(-1)).float()
            return F.binary_cross_entropy_with_logits(logits, labels.float())
        if labels.dim() > 1:
            labels = labels.argmax(dim=-1)
        return F.cross_entropy(logits, labels.long())

    def predict(self, logits):
        if self.sigmoid_loss:
            return torch.sigmoid(logits)
        return torch.softmax(logits, dim=-1)
