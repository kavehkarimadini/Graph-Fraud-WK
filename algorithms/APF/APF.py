'''
APF ('Towards Anomaly-Aware Pre-Training and Fine-Tuning for Graph Anomaly Detection',
Liu et al., ICLR 2026).

Port of the official DGL code (github.com/Cloudy1225/APF: ``model.py``, ``finetune.py``,
``mrqsampler.py``) to plain ``torch.sparse``:

- **MRQSampler** (``mrq_star_mean_matrix``): for every node, the 1-hop neighbours that
  greedily maximise the Rayleigh Quotient of the node-norm signal (reference
  ``get_star_topk_nbs`` + ``select_topk_star_normft``), vectorised over all nodes.
- **Dual-filter encoder** (``ChebIIProp`` + ``ChebNetII``): learnable K-order
  Chebyshev-interpolation filters (ChebNetII / PolyGCL), constrained to a low-pass and a
  high-pass response, followed by one shared linear layer and an activation.
- **Anomaly-aware pre-training** (``DualDGI``): DGI with the global summary for the
  low-pass branch and the mean over each node's Rayleigh-Quotient subgraph for the
  high-pass branch (paper Eq. 8).
- **Granularity-adaptive fine-tuning** (``NDAdaptiveFineTune``): node- and
  dimension-wise gate ``C = sigmoid(X W + b)`` mixes the frozen ``Z_L`` / ``Z_H``
  (Eq. 9-10) before a 2-layer MLP; the gate is regularised towards class targets
  ``p_a`` / ``p_n`` (Eq. 11). The ablation fusions of ``finetune.py`` are included.
'''
import math
import warnings

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

EPS = 1e-12  # reference mrqsampler.py
# A neighbour is added only if its ratio beats the running quotient by this relative margin.
# Adding a neighbour whose ratio equals the quotient cannot raise it; the margin keeps such
# ties (e.g. every neighbour of a node with signal 0 has ratio 1 - O(EPS)) from being decided
# by rounding noise. The float32 reference stops at these ties as well.
RQ_TOL = 1e-9


# ---------------------------------------------------------------------------
# Graph helpers
# ---------------------------------------------------------------------------

def simple_undirected_edges(src, dst, n):
    """Binary, symmetric, de-duplicated edges without self-loops (``dgl.to_bidirected`` +
    ``remove_self_loop``; the reference's ``KHopGraph(1)`` + ``to_simple`` gives the same set)."""
    src = np.asarray(src, dtype=np.int64)
    dst = np.asarray(dst, dtype=np.int64)
    adj = sp.csr_matrix((np.ones(2 * src.size, dtype=np.float32),
                         (np.concatenate([src, dst]), np.concatenate([dst, src]))), shape=(n, n))
    adj.setdiag(0)
    adj.eliminate_zeros()
    adj = adj.tocoo()
    return adj.row.astype(np.int64), adj.col.astype(np.int64)


def _torch_csr(mat, device):
    mat = mat.tocsr()
    mat.sum_duplicates()
    mat.sort_indices()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        t = torch.sparse_csr_tensor(
            torch.as_tensor(mat.indptr.astype(np.int64)),
            torch.as_tensor(mat.indices.astype(np.int64)),
            torch.as_tensor(mat.data.astype(np.float32)),
            size=mat.shape)
    return t.to(device)


class SparseOp(object):
    """A fixed sparse matrix and its transpose as torch CSR tensors.

    ``op @ x`` (``SparseOp.__matmul__``) uses the stored transpose in the backward pass
    (as GHRN does), so it does not rely on torch's CSR autograd support. Note that CUDA
    sparse products (cuSPARSE) are not bitwise deterministic, so GPU runs with the same seed
    can differ slightly; CPU runs are reproducible.
    """

    def __init__(self, mat, device):
        self.mat = _torch_csr(mat, device)
        self.mat_t = _torch_csr(mat.T, device)

    def __matmul__(self, x):
        return _SpMM.apply(self, x)


class _SpMM(torch.autograd.Function):
    @staticmethod
    def forward(ctx, op, x):
        ctx.op = op
        return op.mat @ x

    @staticmethod
    def backward(ctx, grad):
        return None, ctx.op.mat_t @ grad


def cheb_operator(src, dst, n, device):
    """``L_hat = L_tilde - I = -D^-1/2 (A + I) D^-1/2`` as a torch CSR tensor.

    ``src`` / ``dst`` are the simple undirected edges; one self-loop per node is added as
    in the reference ``load_data`` (``remove_self_loop`` then ``add_self_loop``). The
    reference ``ChebnetIIPropDGL`` uses edge weight ``-norm[u] * norm[v]`` with the
    in-degree (self-loop included), i.e. it assumes ``lambda_max = 2``.
    """
    loop = np.arange(n, dtype=np.int64)
    row = np.concatenate([dst, loop])
    col = np.concatenate([src, loop])
    deg = np.maximum(np.bincount(row, minlength=n), 1).astype(np.float64)
    inv = deg ** -0.5
    val = (-(inv[row] * inv[col])).astype(np.float32)
    return _torch_csr(sp.csr_matrix((val, (row, col)), shape=(n, n)), device)


def node_norm_signal(features):
    """Reference ``mrqsample``: column min-max scaling, then the L2 norm of each row."""
    x = features - features.min(0, keepdim=True)[0]
    x = x / (x.max(0, keepdim=True)[0] + EPS)
    return torch.norm(x, dim=1)


@torch.no_grad()
def mrq_star_mean_matrix(src, dst, n, signal, device, chunk_edges=1 << 22):
    """Rayleigh-Quotient-guided 1-hop subgraphs as a row-stochastic CSR matrix ``S``.

    Row ``i`` of ``S`` averages node ``i`` and its selected neighbours, so
    ``S @ Z`` is the reference ``dgl.ops.copy_u_mean(g_mrq, Z)``.

    Selection (reference ``select_topk_star_normft``): with ``s`` the node-norm signal,
    ``a_j = (s_i - s_j)^2`` and ``b_j = s_j^2 + EPS``, neighbours are sorted by
    ``a_j / b_j`` (descending) and added while ``a_j / b_j`` exceeds the running quotient
    ``sum(a) / (s_i^2 + EPS + sum(b))`` (by ``RQ_TOL``, relative). The greedy loop stops at the first failure, so the
    selected set is the longest prefix of the sorted list on which the test holds.

    The reference runs this as a Python loop per node. Here all nodes are processed at once
    (chunks of whole nodes, float64 prefix sums). The sort key uses ``b_j`` (with ``EPS``)
    where the reference divided by ``s_j^2`` alone; that only changes the order of
    neighbours with ``s_j = 0`` (an infinite / NaN key in the reference).
    """
    src = torch.as_tensor(np.asarray(src), dtype=torch.long)
    dst = torch.as_tensor(np.asarray(dst), dtype=torch.long)
    order = torch.argsort(dst, stable=True)
    nbr_all, ctr_all = src[order], dst[order]
    deg = torch.bincount(ctr_all, minlength=n)
    indptr = torch.zeros(n + 1, dtype=torch.long)
    indptr[1:] = torch.cumsum(deg, 0)
    indptr_dev = indptr.to(device)
    s = signal.to(device=device, dtype=torch.float64)

    keep_src, keep_dst = [], []
    start = 0
    while start < n:
        # Whole nodes per chunk, about ``chunk_edges`` edges each (at least one node).
        stop = int(torch.searchsorted(indptr, indptr[start] + chunk_edges, right=True).item()) - 1
        stop = min(max(stop, start + 1), n)
        lo, hi = int(indptr[start]), int(indptr[stop])
        if hi > lo:
            nbr = nbr_all[lo:hi].to(device)
            ctr = ctr_all[lo:hi].to(device)
            s0, sj = s[ctr], s[nbr]
            a = (s0 - sj) ** 2
            b = sj ** 2 + EPS
            ratio = a / b
            # Sort by centre, then by ratio descending (two stable sorts).
            o = torch.argsort(-ratio, stable=True)
            o = o[torch.argsort(ctr[o], stable=True)]
            ctr, nbr, a, b, ratio = ctr[o], nbr[o], a[o], b[o], ratio[o]
            # Exclusive per-centre prefix sums of a and b.
            seg_start = indptr_dev[ctr] - lo
            ca = torch.cumsum(a, 0)
            cb = torch.cumsum(b, 0)
            base_a = torch.where(seg_start > 0, ca[(seg_start - 1).clamp(min=0)],
                                 torch.zeros_like(ca))
            base_b = torch.where(seg_start > 0, cb[(seg_start - 1).clamp(min=0)],
                                 torch.zeros_like(cb))
            up = ca - a - base_a
            down = s0[o] ** 2 + EPS + (cb - b - base_b)
            ok = ratio > (up / down) * (1 + RQ_TOL)
            # Keep the prefix before the first failure of each centre.
            fails = torch.cumsum((~ok).long(), 0)
            base_f = torch.where(seg_start > 0, fails[(seg_start - 1).clamp(min=0)],
                                 torch.zeros_like(fails))
            sel = (fails - base_f) == 0
            keep_src.append(nbr[sel].cpu())
            keep_dst.append(ctr[sel].cpu())
        start = stop

    loop = torch.arange(n, dtype=torch.long)
    rows = torch.cat(keep_dst + [loop]).numpy()
    cols = torch.cat(keep_src + [loop]).numpy()
    cnt = np.bincount(rows, minlength=n).astype(np.float64)
    val = (1.0 / cnt[rows]).astype(np.float32)
    n_selected = int(rows.size - n)
    return SparseOp(sp.csr_matrix((val, (rows, cols)), shape=(n, n)), device), n_selected


# ---------------------------------------------------------------------------
# Dual-filter encoder (reference model.py)
# ---------------------------------------------------------------------------

def cheby(i, x):
    """Chebyshev polynomial ``T_i(x)``."""
    if i == 0:
        return 1.0
    if i == 1:
        return x
    t0, t1 = 1.0, x
    for _ in range(2, i + 1):
        t0, t1 = t1, 2 * x * t1 - t0
    return t1


def chebyshev_basis(op, x, K, conv_norm='none'):
    """``[T_0 x, ..., T_K x]`` stacked as ``(K + 1, n, d)`` (reference
    ``ChebnetIIPropDGL.forward``: every propagation is followed by ``conv_normalize``)."""
    def prop(h):
        h = op @ h
        if conv_norm != 'none':
            dim = 0 if conv_norm == 'batch' else 1
            h = (h - h.mean(dim, keepdim=True)) / h.std(dim, unbiased=False, keepdim=True)
        return h

    tx0 = x
    tx1 = prop(x)
    basis = [tx0, tx1]
    for _ in range(2, K + 1):
        tx2 = 2 * prop(tx1) - tx0
        basis.append(tx2)
        tx0, tx1 = tx1, tx2
    return torch.stack(basis[:K + 1], 0)


class ChebIIProp(nn.Module):
    """Learnable low- / high-pass Chebyshev-interpolation filter (ChebNetII as in PolyGCL).

    Filter values on the Chebyshev nodes are ``2 - cumsum(relu(gamma_L))`` (non-increasing,
    low-pass) and ``cumsum(relu(gamma_H))`` (non-decreasing, high-pass); the polynomial
    coefficients are their Chebyshev interpolation (paper Eq. 5-6). As in the official
    code, the two branches have separate ``gamma`` vectors.
    """

    def __init__(self, K):
        super().__init__()
        self.K = K
        self.temp_low = nn.Parameter(torch.empty(K))
        self.temp_high = nn.Parameter(torch.empty(K))
        # T[i, j] = T_i(x_j), x_j = cos((K - j + 0.5) pi / (K + 1)), j = 0..K
        xs = [math.cos((K - j + 0.5) * math.pi / (K + 1)) for j in range(K + 1)]
        tmat = torch.tensor([[cheby(i, xj) for xj in xs] for i in range(K + 1)],
                            dtype=torch.float32)
        self.register_buffer('tmat', tmat)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.constant_(self.temp_low, 2.0 / self.K)
        nn.init.constant_(self.temp_high, 2.0 / self.K)

    def coefficients(self, lowpass):
        """Weights of ``[T_0 x, ..., T_K x]`` (``coe[0] / 2`` on ``T_0`` as in the reference)."""
        if lowpass:
            gamma = torch.cat([self.temp_low.new_tensor([2.0]), -F.relu(self.temp_low)])
        else:
            gamma = torch.cat([self.temp_high.new_tensor([0.0]), F.relu(self.temp_high)])
        values = torch.cumsum(gamma, 0)                      # filter values on the nodes
        coe = 2.0 * (self.tmat @ values) / (self.K + 1)
        return torch.cat([coe[:1] / 2, coe[1:]])

    def forward(self, basis, lowpass=True):
        return torch.einsum('k,knd->nd', self.coefficients(lowpass), basis)


class ChebNetII(nn.Module):
    """Encoder: filter, then one linear layer shared by both branches, then activation."""

    def __init__(self, in_dim, hid_dim=32, K=2, activation='PReLU', last_activate=True):
        super().__init__()
        self.prop = ChebIIProp(K)
        self.lin1 = nn.Linear(in_dim, hid_dim)
        self.activation = getattr(nn, activation)()
        self.last_activate = last_activate

    def forward(self, basis, lowpass=True):
        h = self.lin1(self.prop(basis, lowpass=lowpass))
        return self.activation(h) if self.last_activate else h


class Discriminator(nn.Module):
    """Bilinear DGI discriminator ``sigmoid(z^T W s)``."""

    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(dim, dim))
        bound = 1.0 / math.sqrt(dim)
        nn.init.uniform_(self.weight, -bound, bound)

    def forward(self, z, summary):
        if summary.dim() == 1:          # one global summary
            return z @ (self.weight @ summary)
        return (z * (summary @ self.weight)).sum(1)  # one summary per node


class DualDGI(nn.Module):
    """Anomaly-aware pre-training objective (paper Eq. 8)."""

    def __init__(self, dim, encoder, dual_disc=False):
        super().__init__()
        self.encoder = encoder
        self.discriminator_low = Discriminator(dim)
        self.discriminator_high = Discriminator(dim) if dual_disc else self.discriminator_low

    def forward(self, basis, neg_basis, mrq_mean, lowpass=True):
        disc = self.discriminator_low if lowpass else self.discriminator_high
        pos_z = self.encoder(basis, lowpass=lowpass)
        if lowpass:
            summary = pos_z.mean(0).sigmoid()       # global semantic summary s^L
        else:
            summary = mrq_mean @ pos_z              # RQ-subgraph summary s^H_i
        neg_z = self.encoder(neg_basis, lowpass=lowpass)
        eps = 1e-15
        pos_loss = -torch.log(torch.sigmoid(disc(pos_z, summary)) + eps).mean()
        neg_loss = -torch.log(1 - torch.sigmoid(disc(neg_z, summary)) + eps).mean()
        return pos_loss + neg_loss


# ---------------------------------------------------------------------------
# Fine-tuning heads (reference finetune.py)
# ---------------------------------------------------------------------------

class MLP(nn.Module):
    def __init__(self, in_dim, hid_dims, dropout, activation='ReLU'):
        super().__init__()
        dims = [in_dim] + list(hid_dims)
        self.layers = nn.ModuleList(nn.Linear(dims[i], dims[i + 1]) for i in range(len(dims) - 1))
        self.dropout = nn.Dropout(dropout)
        self.activation = getattr(nn, activation)()

    def forward(self, h):
        for i, layer in enumerate(self.layers):
            h = layer(self.dropout(h))
            if i != len(self.layers) - 1:
                h = self.activation(h)
        return h


class LowFineTune(nn.Module):
    """Z = Z_L"""

    def __init__(self, raw_dim, emb_dim, hid_dims, dropout):
        super().__init__()
        self.mlp = MLP(emb_dim, hid_dims, dropout)

    def forward(self, z_l, z_h, x):
        return self.mlp(z_l)


class HighFineTune(LowFineTune):
    """Z = Z_H"""

    def forward(self, z_l, z_h, x):
        return self.mlp(z_h)


class MeanFineTune(LowFineTune):
    """Z = (Z_L + Z_H) / 2"""

    def forward(self, z_l, z_h, x):
        return self.mlp(0.5 * (z_l + z_h))


class ConcatFineTune(nn.Module):
    """Z = [Z_L, Z_H]"""

    def __init__(self, raw_dim, emb_dim, hid_dims, dropout):
        super().__init__()
        self.mlp = MLP(2 * emb_dim, hid_dims, dropout)

    def forward(self, z_l, z_h, x):
        return self.mlp(torch.cat((z_l, z_h), dim=1))


class ScalarVectorFineTune(nn.Module):
    """Z = c Z_L + (1 - c) Z_H with one learnable scalar or one per dimension."""

    def __init__(self, raw_dim, emb_dim, hid_dims, dropout, scalar=True):
        super().__init__()
        self.c = nn.Parameter(torch.tensor(0.) if scalar else torch.zeros(1, emb_dim))
        self.mlp = MLP(emb_dim, hid_dims, dropout)

    def forward(self, z_l, z_h, x):
        c = torch.sigmoid(self.c)
        return self.mlp(c * z_l + (1 - c) * z_h)


class AttentionFineTune(nn.Module):
    """Node-wise attention over {Z_L, Z_H} keyed by the raw features (AMNet-style)."""

    def __init__(self, raw_dim, emb_dim, hid_dims, dropout):
        super().__init__()
        self.W_f = nn.Sequential(nn.Linear(emb_dim, emb_dim), nn.Tanh())
        self.W_x = nn.Sequential(nn.Linear(raw_dim, emb_dim), nn.Tanh())
        self.mlp = MLP(emb_dim, hid_dims, dropout)

    def forward(self, z_l, z_h, x):
        z_proj = self.W_f(torch.stack((z_l, z_h), dim=1))
        x_proj = self.W_x(x).unsqueeze(-1)
        c = torch.softmax(torch.bmm(z_proj, x_proj), dim=1)
        return self.mlp(z_l * c[:, 0] + z_h * c[:, 1])


class NDAdaptiveFineTune(nn.Module):
    """APF fusion: ``C = sigmoid(X W + b)``, ``Z = C * Z_L + (1 - C) * Z_H`` (Eq. 9-10)."""

    def __init__(self, raw_dim, emb_dim, hid_dims, dropout, bias='rand'):
        super().__init__()
        self.W = nn.Linear(raw_dim, emb_dim, bias=False)
        if bias == 'rand':
            self.b = nn.Parameter(torch.empty(emb_dim))
            bound = 1 / math.sqrt(raw_dim) if raw_dim > 0 else 0
            nn.init.uniform_(self.b, -bound, bound)
        else:
            self.register_buffer('b', torch.zeros(emb_dim))
        self.mlp = MLP(emb_dim, hid_dims, dropout)

    def coefficients(self, x):
        return torch.sigmoid(self.W(x) + self.b)

    def forward(self, z_l, z_h, x, return_coefs=False):
        c = self.coefficients(x)
        out = self.mlp(z_l * c + z_h * (1 - c))
        return (out, c) if return_coefs else out


FINETUNERS = {
    'NDAdaptive': NDAdaptiveFineTune,   # APF (with the anomaly-aware regulariser)
    'WoReg': NDAdaptiveFineTune,        # APF without L_reg
    'Low': LowFineTune,
    'High': HighFineTune,
    'Mean': MeanFineTune,
    'Concat': ConcatFineTune,
    'Scalar': ScalarVectorFineTune,
    'Vector': ScalarVectorFineTune,
    'Attention': AttentionFineTune,
}


def build_finetuner(name, raw_dim, emb_dim, n_class, dropout, bias='rand'):
    hid_dims = [emb_dim, n_class]           # reference: 2-layer MLP, hidden = emb_dim
    if name in ('NDAdaptive', 'WoReg'):
        return NDAdaptiveFineTune(raw_dim, emb_dim, hid_dims, dropout, bias=bias)
    if name in ('Scalar', 'Vector'):
        return ScalarVectorFineTune(raw_dim, emb_dim, hid_dims, dropout, scalar=(name == 'Scalar'))
    if name not in FINETUNERS:
        raise ValueError('Unknown fine-tuner {!r}; choose from {}'.format(name, sorted(FINETUNERS)))
    return FINETUNERS[name](raw_dim, emb_dim, hid_dims, dropout)


class APF(nn.Module):
    """Container of the pre-trained ``DualDGI`` and the fine-tuning head (for saving and
    parameter counts)."""

    def __init__(self, pretrainer, classifier):
        super().__init__()
        self.pretrainer = pretrainer
        self.classifier = classifier
