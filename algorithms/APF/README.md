# APF

## Paper
The APF model is proposed by the [paper](https://openreview.net/forum?id=mAVEAimDwV) below:
```bibtex
@inproceedings{liu2026apf,
  title={Towards Anomaly-Aware Pre-Training and Fine-Tuning for Graph Anomaly Detection},
  author={Liu, Yunhui and Cheng, Jiashun and Lin, Yiqing and Xie, Qizhuo and Li, Jia and Tsung, Fugee and Yin, Hongzhi and Zheng, Tao and Zhao, Jianhua and He, Tieke},
  booktitle={The Fourteenth International Conference on Learning Representations (ICLR)},
  year={2026},
  url={https://openreview.net/forum?id=mAVEAimDwV}
}
```

## Brief Introduction

APF (Anomaly-aware Pre-training and Fine-tuning) targets two problems of graph anomaly detection: **label scarcity** and **homophily disparity** (different nodes, and the two classes, have very different local homophily).

- **Rayleigh-Quotient subgraphs (MRQSampler, from UniGAD).** Before training, every node gets a subgraph of neighbours chosen greedily to maximise the Rayleigh Quotient of a node signal (the L2 norm of min-max-scaled features). This quotient is a label-free measure of how strongly a node differs from its surroundings, so it serves as an anomaly indicator.
- **Dual-filter encoder.** Learnable K-order Chebyshev-interpolation filters (ChebNetII, as parameterised in PolyGCL) are constrained to a low-pass response `g_L` and a high-pass response `g_H`. The filtered features go through a linear layer and an activation, giving `Z_L` (generic semantics) and `Z_H` (anomaly cues).
- **Anomaly-aware pre-training (Eq. 8, label-free).** The objective is DGI. The low-pass branch is scored against the global summary `sigmoid(mean(Z_L))`. The high-pass branch is scored against the mean of `Z_H` over each node's Rayleigh-Quotient subgraph. Negatives are the same encoder applied to row-shuffled features.
- **Granularity-adaptive fine-tuning (Eq. 9–13).** The embeddings are frozen. A gated fusion network computes `C = sigmoid(X W + b)`, `C ∈ [0,1]^{n×e}`, and mixes the two views per node and per dimension as `Z = C ⊙ Z_L + (1−C) ⊙ Z_H`. A 2-layer MLP then classifies `Z`. The loss is cross-entropy plus an anomaly-aware regulariser: a class-weighted BCE that pulls each node's mean gate `mean_j C_ij` towards `p_a` for anomalies and `p_n` for normal nodes (`p_a ≤ p_n`, so anomalies lean on the high-pass view).

This port follows the official DGL code (`paper/papers-to-read/potential papers/APF-main.zip`: `train.py`, `model.py`, `finetune.py`, `mrqsampler.py`, `train.conf.yaml`), rewritten in plain `torch.sparse`:

- The filter operator `L̂ = −D^{-1/2}(A+I)D^{-1/2}` is a CSR tensor. The filter is applied to the raw features before any learnable layer, so the Chebyshev basis `[T_0 X, …, T_K X]` of the positive pass is computed once. Each epoch only re-weights it with the current coefficients, which is the same computation the reference repeats every step. The corrupted (negative) basis is recomputed every step, as in the reference.
- The coefficients and the filter output (including `conv_norm` none / batch / layer) match a transcription of `ChebnetIIPropDGL` to float precision on random graphs.
- The MRQSampler is vectorised over all nodes: it uses a segment sort by ratio, float64 prefix sums, and "longest prefix that passes the greedy test". The reference loops over nodes in Python, which is not practical on T-Social. On random graphs it selects exactly the same neighbours as the reference loop. The exception is nodes whose signal is exactly 0: every neighbour then ties at ratio 1, and the reference picks one neighbour in DGL's internal order (see Note).
- `S @ Z` with the row-stochastic subgraph matrix `S` reproduces `dgl.ops.copy_u_mean(g_mrq, Z)`.

## Run

From `algorithms/APF/`:

```powershell
python APF_main.py --dataset yelpchi --gpu 0
python APF_main.py --dataset amazon --gpu 0
python APF_main.py --dataset elliptic --gpu 0
python APF_main.py --dataset tfinance --gpu 0
python APF_main.py --dataset tsocial --gpu 0
python APF_main.py --dataset comp --gpu 0
python APF_main.py --dataset amazon --finetune WoReg --gpu 0   # ablation: no L_reg
```

`--train_ratio` (default 0.4) shrinks only the train pool; valid/test stay 20/40. `--finetune` also accepts the paper's fusion ablations `Low`, `High`, `Mean`, `Concat`, `Scalar`, `Vector`, `Attention`.

## Hyperparameters

YelpChi, Amazon, T-Finance, T-Social and Elliptic are paper datasets: APF evaluates them via GADBench. Their values come from the official `train.conf.yaml`, and the shared settings from App. H.4. FDCompCN is tuned (`tune_hparams.py`, search space from App. H.4).

| Dataset  | hidden | K | activation | conv norm | feat. transform | pre-train lr / wd / max epochs | fine-tune wd | `p_a` / `p_n` |
| -------- | ------ | - | ---------- | --------- | --------------- | ------------------------------ | ------------ | ------------- |
| YelpChi  | 32     | 3 | Tanh       | none      | none            | 1e-3 / 1e-4 / 50               | 1e-2         | 0.1 / 0.9     |
| Amazon   | 32     | 2 | Identity   | none      | none            | 1e-3 / 1e-4 / 20               | 1e-2         | 0.1 / 0.9     |
| T-Finance| 32     | 2 | Tanh       | none      | L1 row          | 1e-3 / 1e-4 / 100              | 1e-4         | 0.3 / 1.0     |
| T-Social | 32     | 3 | ELU        | batch     | L1 row          | 1e-3 / 0 / 50                  | 1e-4         | 0.0 / 1.0     |
| Elliptic | 32     | 2 | Tanh       | none      | none            | 1e-3 / 1e-4 / 100              | 1e-4         | 0.4 / 0.7     |
| FDCompCN | tuned (fallback: the YAML `default` block: 32, K 3, PReLU, none, none, 1e-3 / 0 / 200, 1e-4, 0.5 / 0.5) |

Shared settings on every dataset:

- Pre-training uses Adam with early stopping on the summed loss (patience 20). Each epoch takes one step on the low-pass loss, then one on the high-pass loss. The 1-hop MRQ subgraphs are used, and the two branches share one discriminator.
- Fine-tuning uses Adam with lr `0.01` for 500 epochs, validating every 5 epochs, with no dropout. The gate bias is initialised at random.

## Note

- **Representation size.** The YAML sets `hid_dims: 64` for YelpChi and Elliptic, but `train.py` reads `hid_dim`, so the official runs used 32. This port uses 32, the value the code actually ran.
- **Subgraph hop count.** The paper says it uses 1-hop subgraphs on Amazon / T-Finance / T-Social and 2-hop elsewhere. However, the released config sets `one_hop: True` for every dataset, and only the 1-hop sampler is ported. The 2-hop tree sampler is a pure-Python loop in the reference.
- **Ties in the MRQSampler.** A neighbour is added only when its ratio beats the running quotient by a relative `1e-9`. A neighbour that ties the quotient cannot raise it, so this changes nothing mathematically; it only stops rounding noise from deciding ties. This matters only for nodes whose signal is exactly 0, i.e. nodes that sit at the column minimum on every feature. For those nodes all neighbours tie, and both versions add one: the one with the largest signal here, the first in DGL's internal order in the reference.
- **Embedding standardisation.** The paper says `Z_L` and `Z_H` are standardised before fusion. The released code does not do this (only the optional `conv_norm` after each propagation), and neither does this port.
- **Selection metric.** The reference selected the fine-tuning checkpoint by validation AUROC. As in the rest of the toolbox, the checkpoint here is chosen by validation AUPRC, checked every 5 epochs, and the best one is restored before testing. Fine-tuning has no early stopping by default (`--early_stop 0`, all 500 epochs, as in the reference). Pre-training keeps its own loss-based patience (`--pt_patience`).
- **Split protocol.** The paper uses GADBench's semi-supervised split (100 training labels) over 10 splits. Here the toolbox's stratified 40/20/40 protocol is used. Amazon splits only labeled nodes (`index >= 3305`); unlabeled users stay in the graph. Elliptic keeps the labeled transactions (as for every model in the toolbox), whereas GADBench keeps all 203k nodes.
- **Graphs.** The homogeneous graphs are used, as in GADBench: the `homo` union for YelpChi / Amazon / FDCompCN and the single graph for T-Finance / T-Social / Elliptic. Edges are made binary, symmetric and free of self-loops. The filter adds one self-loop per node; the sampler does not use self-loops.
- **Classification loss.** Cross-entropy is not class-weighted, as in the reference. With few anomalies, the argmax predictions (and so F1 / G-mean) can collapse to the normal class, while the ranking metrics (AUROC / AUPRC) are unaffected.
- **Timing and outputs.** `train_time_sec` covers both stages plus the MRQ sampling. `config.json` also records `mrq_time_sec`, `pretrain_time_sec`, the best pre-training epoch and loss, and the number of selected subgraph neighbours. `num_parameters` counts the encoder, the discriminator and the fine-tuning head.
- **Reproducibility.** CUDA sparse products (cuSPARSE) are not bitwise deterministic, so two GPU runs with the same seed can differ slightly. This holds for every `torch.sparse` model in the toolbox. It is most visible on Amazon, where the official config (Identity activation, unscaled features) drives the pre-training loss to the `-log(1e-15)` clamp, so the kept pre-training epoch can shift. Seed 123 at train ratio 0.1 gave test AUPRC 0.78–0.83 over four GPU runs. CPU runs (`--gpu -1`) are bit-identical.
- No DGL import.
