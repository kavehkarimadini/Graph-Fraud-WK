# GFGAD

## Paper
GFGAD was proposed in the paper below (DOI [10.1109/TPAMI.2026.3724665](https://doi.org/10.1109/TPAMI.2026.3724665)):
```bibtex
@article{li2026gfgad,
  title={Generate and Filter: A GNN-Based Approach for Graph Anomaly Detection},
  author={Li, Mengyu and Liu, Yonghao and Li, Ximing and Huang, Lan and Giunchiglia, Fausto and Liang, Yanchun and Feng, Xiaoyue and Guan, Renchu},
  journal={IEEE Transactions on Pattern Analysis and Machine Intelligence},
  volume={48},
  number={11},
  pages={15540--15553},
  year={2026},
  doi={10.1109/TPAMI.2026.3724665}
}
```

## Brief Introduction

GFGAD (Generate and Filter) targets three problems of GNN-based anomaly detection:
- **Class imbalance:** too few anomalies to learn a good representation of them.
- **Structural sparsity:** anomalies have few links to other anomalies.
- **Camouflage:** redundant edges between anomalies and normal nodes.

The model has four parts, trained together:

- **Generator G (Sec. IV-A, Eq. 3–4).** A 3-layer MLP maps Gaussian noise to a connection distribution `S~ = softmax(MLP(z))` over the training anomalies (the *anchors*).
  - Entries `>= eta` (default `eta = 1 / n_ab`) become links from the synthetic anomaly to those anchors.
  - The synthetic features are `S~ X_ab`.
  - `n_syn = alpha * (n_nor - n_ab)` synthetic anomalies balance the training set. The original graph plus these synthetic nodes is the *balanced graph*.
- **Graph Neighbor Filter (GNF) (Sec. IV-B, Eq. 5–6).** A K-layer GCN runs on the balanced graph.
  - Before the first layer (on the attributes) and after every layer (on the embeddings), it removes edges whose endpoints are more than `lambda` apart in L2 distance.
  - The encoder is trained with BCE on the training nodes.
  - The result is the *rectified graph*: the filtered topology with the original attributes.
- **Discriminator D (Eq. 7–8).** A 2-layer GCN on the rectified graph that tells real training nodes from synthetic ones. G is trained against it with `E[log(1 - D(G(z)))]`.
- **Detector T (Eq. 9).** A 2-layer GCN that separates normal training nodes from real and synthetic anomalies. Its loss also updates G, so G produces anomalies that sharpen the decision boundary. T's scores on the original nodes are the predictions.

There is no official code; this implementation follows the equations and Algorithm 1, in plain `torch` / `torch.sparse`:

- **Balanced graph as two parts.** The kept original edges are a symmetric CSR matrix. The synthetic-to-anchor links are a dense `n_syn x n_anchor` block.
- **GCN normalisation.** It follows Eq. 2, `(D+I)^-1/2 (A+I) (D+I)^-1/2`, with degrees counted on the kept edges and links. Propagation matches the dense normalised adjacency to about 1e-7, including the gradient into G.
- **Gradients into G.** The link block is thresholded with a straight-through estimator: forward 0 / 1, gradient of `S~`. Losses on D and T therefore reach G through both the links and the synthetic features.
- **Filtering never builds the dense matrix.** Original edges are filtered in chunks. Synthetic links use the Gram form of the L2 distance.

**Training order (Algorithm 1), once per epoch:**
1. G generates the synthetic anomalies.
2. The GNF rectifies the graph and takes one `L_g` step.
3. D takes `l` steps on the detached graph.
4. G takes one step against D.
5. T (and G) take `t_steps` steps.
6. T is evaluated on the rectified graph. The epoch with the best validation AUPRC is kept.

## Run

From `algorithms/GFGAD/`:

```powershell
python GFGAD_main.py --dataset yelpchi --gpu 0
python GFGAD_main.py --dataset amazon --gpu 0
python GFGAD_main.py --dataset elliptic --gpu 0
python GFGAD_main.py --dataset tfinance --gpu 0
python GFGAD_main.py --dataset tsocial --gpu 0
python GFGAD_main.py --dataset comp --gpu 0
python GFGAD_main.py --dataset amazon --no_gnf --gpu 0    # ablation GFGAD_GNF: no filter
python GFGAD_main.py --dataset amazon --no_disc --gpu 0   # ablation GFGAD_D: no discriminator
```

`--train_ratio` (default 0.4) shrinks only the train pool; valid/test stay 20/40.

## Hyperparameters

Amazon is the only toolbox dataset in the paper; it is evaluated on the `homo` graph with 40% training data. Amazon therefore uses the paper's settings (Sec. VI-D). Every other dataset is tuned with `tune_hparams.py`. The search space follows the paper's sensitivity ranges (Sec. VII-D): `alpha`, `lambda`, `eta`, the number of filter layers, hidden size, D/T steps, lr and weight decay.

| Setting | Value |
| ------- | ----- |
| GNF / D / T | 2-layer GCNs, 128 hidden, ReLU, separate weights |
| generation ratio `alpha` | 1 |
| distance threshold `lambda` | 0.5 |
| topology threshold `eta` | `1 / n_ab` (`--eta_scale 1`) |
| optimiser | Adam, lr 1e-3, no weight decay, for all four modules |
| epochs `N` / D-steps `l` | 50 / 50 |
| T-steps per epoch | 50 (not stated in the paper; see Note) |
| noise dim / G hidden | 100 / 128 (not stated in the paper) |

T-Social (fallback when no tuned config exists): hidden 64, 10 D- and T-steps, at most 50,000 synthetic nodes and 2,048 anchors. Without these caps, the dense link block would not fit in memory.

## Note

- **Detector steps per epoch.** Algorithm 1 says "Update the detector T" once per epoch. Read literally, T gets only 50 Adam steps at lr 1e-3 in total. On Amazon it is then clearly under-fit: valid AUPRC is 0.48 and still rising at epoch 50 (test AUROC 0.88 / AUPRC 0.51). T therefore gets `l` steps per epoch, like D (`--t_steps 50`, valid AUPRC 0.71). `--t_steps 1` gives the literal schedule.
- **Distance scale of the filter.** The paper fixes `lambda = 0.5` but not the scale of the vectors it is compared with:
  - **Attribute step (k = 0).** The filter measures L2 distances on row-normalised attributes: column min-max scaling, then each row divided by its sum. At this scale `lambda = 0.5` prunes a plausible share of Amazon's edges, in line with Table IV.
  - **Embedding steps.** These measure L2 distances on the L2-normalised layer embeddings (range 0–2). The scale therefore does not depend on training.
  - **Inputs.** The GCNs and G take standardised features (`--feat_norm standard`). Feeding them the row-normalised features (`--feat_norm row`) learned much more slowly: Amazon AUPRC was 0.39.
  - **Amazon at the selected epoch.** The filter removes about 48% of the inter-class edges and 6% of the intra-class ones (12% of all edges). The run's `config.json` records these shares (`removed_*_share`, computed with labels for the diagnostic only).
- **Synthetic links.** The generator starts close to uniform, so about half the anchors exceed `eta = 1 / n_ab` and each synthetic node links to many anchors. As D and T train, `S~` becomes peaked and the filter prunes synthetic-to-anchor links. On some datasets few or no synthetic links survive, which leaves the synthetic nodes as feature-only samples. The count is printed every epoch and stored as `syn_links_at_best`.
- **Loss weights.** Eq. 6–9 are unweighted sums of the BCE terms, as written. The detector's loss is the mean BCE of the real anomalies, plus that of the normal nodes, plus that of the synthetic anomalies. Each group's mean counts equally.
- **Amazon result.** Seed 123, train ratio 0.4, GPU: test AUROC 0.900 / AUPRC 0.652 (best epoch 33). The paper reports 95.65 / 86.35, using its own split.
- **Split protocol.** Here the toolbox's stratified 40/20/40 split is used, and the checkpoint is chosen by validation AUPRC (`--early_stop 0` by default: all `N` epochs run). Amazon splits only labeled nodes (`index >= 3305`); unlabeled users stay in the graph.
- **Graphs.** The homogeneous graphs are used: the `homo` union for YelpChi / Amazon / FDCompCN, and the single graph for T-Finance / T-Social / Elliptic. Edges are made binary, symmetric and free of self-loops.
- **Ablations.**
  - `--no_gnf`: GFGAD_GNF; every original edge and synthetic link is kept.
  - `--no_disc`: GFGAD_D; G is trained by T only.
- **Reproducibility.** CUDA sparse products (cuSPARSE) are not bitwise deterministic, so two GPU runs with the same seed can differ slightly. CPU runs (`--gpu -1`) are bit-identical.
- **Outputs.** `config.json` also records `n_syn`, `n_anchors`, `eta`, the best epoch, and the filter diagnostics. `num_parameters` counts G, the filter, D and T.
- No DGL import.
