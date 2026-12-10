'''
GFGAD ('Generate and Filter: A GNN-Based Approach for Graph Anomaly Detection',
Li et al., IEEE TPAMI 2026).

Implemented from the paper (no official code):

- **Generator G** (Sec. IV-A, Eq. 3-4): a 3-layer MLP maps Gaussian noise to a connection
  distribution ``S~ = softmax(MLP(z))`` over the training anomalies (the anchors).
  Thresholding at ``eta`` with a straight-through estimator gives each synthetic anomaly's
  links. Its features are ``X_syn = S~ X_ab``.
- **Graph Neighbor Filter** (Sec. IV-B, Eq. 5-6): a K-layer GCN on the balanced graph
  (original plus synthetic nodes). Before the first layer (on the attributes) and after
  every layer (on the embeddings), edges whose endpoints are farther apart than ``lambda``
  are removed. The encoder is trained with BCE on the training nodes.
- **Discriminator D / Detector T** (Sec. IV-C, Eq. 7-9): 2-layer GCNs on the rectified
  balanced graph. D separates real training nodes from synthetic ones. T separates normal
  nodes from real and synthetic anomalies, and its loss also trains G.

The balanced graph is kept as two parts: the original (filtered) edges as a symmetric torch
CSR matrix, and the synthetic-to-anchor links as a dense ``n_syn x n_anchor`` block. The
generator produces that block densely, so gradients reach it through ordinary matrix
products.
'''
import warnings

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Graph helpers
# ---------------------------------------------------------------------------

def simple_undirected_edges(src, dst, n):
    """Binary, symmetric, de-duplicated edges without self-loops, sorted by (dst, src)."""
    src = np.asarray(src, dtype=np.int64)
    dst = np.asarray(dst, dtype=np.int64)
    adj = sp.csr_matrix((np.ones(2 * src.size, dtype=np.float32),
                         (np.concatenate([dst, src]), np.concatenate([src, dst]))), shape=(n, n))
    adj.setdiag(0)
    adj.eliminate_zeros()
    adj.sum_duplicates()
    adj.sort_indices()
    rows = np.repeat(np.arange(n, dtype=np.int64), np.diff(adj.indptr))
    return adj.indices.astype(np.int64), rows    # src, dst (CSR order: dst-major)


class _SymSpMM(torch.autograd.Function):
    """``A @ x`` for a symmetric CSR ``A`` (the backward pass reuses ``A``)."""

    @staticmethod
    def forward(ctx, mat, x):
        ctx.mat = mat
        return mat @ x

    @staticmethod
    def backward(ctx, grad):
        return None, ctx.mat @ grad


class BalancedGraph(object):
    """Rectified balanced graph: ``n`` original nodes followed by ``n_syn`` synthetic ones.

    ``real_keep`` masks the (symmetric, CSR-ordered) original edges. ``block`` is the
    ``n_syn x n_anchor`` synthetic-to-anchor link matrix. It may carry gradients (the
    straight-through output of G); its forward values are 0 / 1. GCN normalisation follows
    Eq. 2, ``(D + I)^-1/2 (A + I) (D + I)^-1/2``, with degrees counted on the kept edges.
    """

    def __init__(self, n, src, dst, real_keep, anchors, block):
        self.n = n
        self.anchors = anchors
        self.block = block
        self.n_syn = block.size(0)
        device = src.device
        rows, cols = dst[real_keep], src[real_keep]
        links = (block.detach() > 0.5).float()
        deg_r = torch.bincount(rows, minlength=n).float()
        deg_r = deg_r.index_add(0, anchors, links.sum(0))
        deg_s = links.sum(1)
        dhat_r, dhat_s = deg_r + 1.0, deg_s + 1.0
        self.dinv_r, self.dinv_s = dhat_r.rsqrt(), dhat_s.rsqrt()
        self.self_r, self.self_s = 1.0 / dhat_r, 1.0 / dhat_s
        indptr = torch.zeros(n + 1, dtype=torch.long, device=device)
        indptr[1:] = torch.cumsum(torch.bincount(rows, minlength=n), 0)
        vals = self.dinv_r[rows] * self.dinv_r[cols]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            self.adj = torch.sparse_csr_tensor(indptr, cols, vals, size=(n, n))
        self.n_real_edges = int(rows.numel())
        self.n_syn_links = int(links.sum().item())

    def propagate(self, h):
        """``A_hat @ h`` for ``h`` of shape ``(n + n_syn, f)``."""
        h_r, h_s = h[:self.n], h[self.n:]
        out_r = _SymSpMM.apply(self.adj, h_r) + self.self_r.unsqueeze(1) * h_r
        if self.n_syn == 0:
            return out_r
        bn = self.block * self.dinv_s.unsqueeze(1) * self.dinv_r[self.anchors].unsqueeze(0)
        out_s = bn @ h_r[self.anchors] + self.self_s.unsqueeze(1) * h_s
        out_r = out_r.index_add(0, self.anchors, bn.t() @ h_s)
        return torch.cat([out_r, out_s], 0)


@torch.no_grad()
def filter_edges(h, src, dst, real_keep, anchors, syn_keep, n, lam, chunk=1 << 21):
    """Graph Neighbor Filter step (Eq. 5): drop kept edges whose endpoints are more than
    ``lam`` apart in L2 distance. Returns the new ``real_keep`` and ``syn_keep`` masks.

    Distances are taken on the rows of ``h`` as given; the caller sets their scale."""
    hn = h
    real_keep = real_keep.clone()
    idx = torch.nonzero(real_keep, as_tuple=False).view(-1)
    for start in range(0, idx.numel(), chunk):
        e = idx[start:start + chunk]
        dist = (hn[src[e]] - hn[dst[e]]).norm(dim=1)
        real_keep[e[dist > lam]] = False
    if syn_keep.numel():
        a, s = hn[anchors], hn[n:]
        d2 = (s * s).sum(1, keepdim=True) + (a * a).sum(1).unsqueeze(0) - 2 * s @ a.t()
        syn_keep = syn_keep & (d2.clamp(min=0).sqrt() <= lam)
    return real_keep, syn_keep


# ---------------------------------------------------------------------------
# Modules
# ---------------------------------------------------------------------------

class Generator(nn.Module):
    """3-layer MLP from noise to connection logits over the anchors (Eq. 3)."""

    def __init__(self, noise_dim, hidden, n_anchor):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(noise_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_anchor))

    def forward(self, z, eta):
        """Returns the straight-through link block (forward 0 / 1, gradient of ``S~``) and the
        connection distribution ``S~``; the synthetic features are ``S~ X_ab`` (Eq. 4)."""
        s_soft = torch.softmax(self.net(z), dim=1)
        hard = (s_soft >= eta).float()
        block = s_soft + (hard - s_soft).detach()
        return block, s_soft


class GCN(nn.Module):
    """``n_layers`` GCN layers (Eq. 2) with ReLU, followed by a linear head with one logit."""

    def __init__(self, in_dim, hidden, n_layers=2, dropout=0.0):
        super().__init__()
        dims = [in_dim] + [hidden] * n_layers
        self.layers = nn.ModuleList(nn.Linear(dims[i], dims[i + 1]) for i in range(n_layers))
        self.head = nn.Linear(hidden, 1)
        self.dropout = dropout

    def forward(self, x, graph):
        h = x
        for layer in self.layers:
            h = F.dropout(h, self.dropout, self.training)
            h = F.relu(graph.propagate(layer(h)))
        return self.head(h).squeeze(-1)


class NeighborFilter(GCN):
    """Graph Neighbor Filter encoder: one GCN layer per filtering step (Eq. 5-6)."""

    def filter_and_score(self, x, x_dist, src, dst, anchors, syn_links, n, lam, log=None):
        """Run Eq. 5 on the balanced graph. ``x`` is the encoder input and ``x_dist`` the
        attributes the first filtering step measures (row-normalised: their L2 scale matches
        ``lam`` = 0.5); later steps measure the L2-normalised layer embeddings. Returns the
        final masks and the logits of the original nodes (for L_g, Eq. 6). ``log`` (a list)
        receives the kept real edges / synthetic links after each step."""
        real_keep = torch.ones(src.numel(), dtype=torch.bool, device=src.device)
        syn_keep = syn_links.bool()
        real_keep, syn_keep = filter_edges(x_dist, src, dst, real_keep, anchors, syn_keep, n, lam)
        if log is not None:
            log.append((int(real_keep.sum()), int(syn_keep.sum())))
        h = x
        for layer in self.layers:
            graph = BalancedGraph(n, src, dst, real_keep, anchors, syn_keep.float())
            h = F.dropout(h, self.dropout, self.training)
            h = F.relu(graph.propagate(layer(h)))
            real_keep, syn_keep = filter_edges(F.normalize(h.detach(), dim=1), src, dst,
                                               real_keep, anchors, syn_keep, n, lam)
            if log is not None:
                log.append((int(real_keep.sum()), int(syn_keep.sum())))
        return real_keep, syn_keep, self.head(h[:n]).squeeze(-1)


class GFGAD(nn.Module):
    """Container of G, the neighbor filter, D and T (for saving and parameter counts)."""

    def __init__(self, generator, gnf, discriminator, detector):
        super().__init__()
        self.generator = generator
        self.gnf = gnf
        self.discriminator = discriminator
        self.detector = detector
