# GAGA

## Paper
GAGA was proposed in the paper below (DOI [10.1145/3543507.3583373](https://doi.org/10.1145/3543507.3583373)); official code: [Orion-wyc/GAGA](https://github.com/Orion-wyc/GAGA) (`reference/GAGA-master.zip`).
```bibtex
@inproceedings{wang2023label,
  title={Label Information Enhanced Fraud Detection against Low Homophily in Graphs},
  author={Wang, Yuchen and Zhang, Jinghui and Huang, Zhengjie and Li, Weibin and Feng, Shikun and Ma, Ziheng and Sun, Yu and Yu, Dianhai and Dong, Fang and Jin, Jiahui and Wang, Beilun and Luo, Junzhou},
  booktitle={Proceedings of the ACM Web Conference 2023},
  pages={406--416},
  year={2023}
}
```

## Brief Introduction

GAGA (Group AGgregation enhanced TrAnsformer) targets fraud graphs with low homophily, where averaging all neighbours mixes fraud and benign information. It uses the observed labels as input, not only as supervision:

- **Group aggregation (Sec. 4.2, Algorithm 1).** For every target node, relation and hop `k = 1..K`, the `k`-hop neighbourhood is split by the *training* labels into a benign group `h-`, a fraud group `h+` and an unknown group `h*`, and each group is mean-aggregated. Nodes whose labels are not observed go to `h*`, and so does the target node itself (*target-node masking*), so its own label never leaks into its input. One node becomes a sequence of `R * (3K + 1)` vectors: per relation, its own features followed by the three group vectors of every hop.
- **Learnable encodings (Sec. 4.3).** Each vector is linearly projected, and hop, relation and group embeddings are added (Eq. 4–7). The target vector gets hop 0 and the unknown group.
- **Transformer encoder and inter-aggregation (Sec. 4.3.5, 4.4).** Multi-head self-attention re-weights the group vectors. The outputs at each relation's target vector are concatenated, and a linear layer gives the class logits.

## Implementation

This port follows the authors' PyTorch release (`pytorch_gaga`): `preprocessing/data_utils.py` for the groups, `modules/embedding.py` and `modules/models.py` for the model, `main_transformer.py` for training.

- **Group aggregation is precomputed once per split**, as in the release (`graph2seq_mp.py`). The release loops over nodes in Python. Here every hop is a sparse product: the binary `k`-hop reach matrix of a chunk of target nodes times `[X, X·fraud, X·benign, 1, fraud, benign]` gives every group's sum and size in one step, and a training target node is then moved from its class group to `h*`. On FDCompCN the result matches a node-by-node port of the release loop to `7e-7` on 300 random nodes.
- **Neighbourhoods are exact**, as in the paper (release `--fanouts -1 -1 --add_self_loop`). Self-loops are added after removing existing ones, so the `k`-hop set holds every node within `k` hops. `--fanouts` gives the release's sampled neighbourhoods instead.
- **Sequence cache.** The sequences depend only on the data, the training set, `K`, the fanouts and the feature normalisation. They are cached in `cache/GAGA/` (git-ignored) and reused, for example by tuning trials that share a seed. `train_time` always includes the time the aggregation took, also when it came from the cache (`preprocess_time` in `config.json`).
- **Model.** `nn.TransformerEncoder` with the PyTorch defaults the release uses (post-norm, ReLU), Xavier initialisation of every weight matrix, and a single linear head on the concatenated target outputs.

## Run

```bash
cd algorithms/GAGA
python GAGA_main.py --dataset yelpchi --gpu 0
python GAGA_main.py --dataset amazon --gpu 0
python GAGA_main.py --dataset elliptic --gpu 0
python GAGA_main.py --dataset tfinance --gpu 0
python GAGA_main.py --dataset tsocial --gpu 0
python GAGA_main.py --dataset comp --gpu 0
```

## Hyperparameters

The paper evaluates YelpChi and Amazon (plus the private BF10M). Their values come from Table 8 and the release's `configs/yelpchi_paper.json` / `amazon_paper.json`, with patience 100 from the release README's command:

| | YelpChi | Amazon |
|---|---|---|
| Embedding / feed-forward | 32 / 128 | 16 / 64 |
| Layers / heads | 3 / 4 | 2 / 4 |
| Hops `K` | 2 | 2 |
| Dropout | 0.1 | 0 |
| Batch size | 512 | 256 |
| Adam lr / weight decay | 1e-3 / 1e-4 | 1e-3 / 1e-4 |
| Epochs / patience | 500 / 100 | 500 / 100 |
| Features | row-normalised (`--norm_feat`) | row-normalised |

The other datasets use `configs/tuned/GAGA/<dataset>.json` (search space in `utils/hparam_spaces.py`). Without a tuned config they fall back to the YelpChi values with standard-scaled features, and:

- **Aggregation cost on the large graphs.** Exact aggregation takes 11 s (one hop) / 14 min (two hops) on T-Finance and 23 s / 17 min on T-Social, measured on CPU. It runs once per split and is cached, so `K = 2` stays the default and the search covers `K` in {1, 2}. On T-Finance (average degree about 1,080) a two-hop neighbourhood holds 12,780 nodes on average, a third of the graph, so its group vectors are close to global class means.
- **T-Social** (5.8M nodes) trains on batches of 4,096 for at most 100 epochs with patience 10.

## Note

- **Loss and scores.** Eq. 9 writes a sigmoid output with binary cross-entropy. The release trains two logits with cross-entropy, and this port follows the release. Scores are the softmax probability of the fraud class. (The release ranks by the sigmoid of the fraud logit alone.)
- **Decision rule.** The release picks the test threshold that maximises F1 on the validation PR curve. Here, as for the other models, the prediction is the class with the higher probability, so Macro-F1, G-Mean and Fraud-F1 are comparable across models.
- **Split protocol.** The release splits 40 / 10 / 50 with one fixed seed and selects by validation AUROC. Here the toolbox's stratified 40 / 20 / 40 split is used, with early stopping and checkpoint selection on validation AUPRC. Only training labels enter the groups. Validation, test, discarded (`--train_ratio` below 0.4) and unlabelled nodes are all in `h*`. Amazon splits only labelled nodes (`index >= 3305`); its unlabelled users stay in the graph as unknown neighbours, as in the release.
- **Graphs.** YelpChi and Amazon use their three relations. The edge counts match Table 1 of the paper (for example, Amazon U-S-U 3,566,479 and YelpChi R-S-R 3,402,743). FDCompCN uses its three relations, and Elliptic, T-Finance and T-Social their single graph. Edges are made symmetric. The release's graphs are already symmetric, so this changes only the directed Elliptic graph.
- **YelpChi result.** Seed 123, train ratio 0.4, paper settings, GPU: test AUROC 0.947 / AUPRC 0.811 / Macro-F1 0.837 (best epoch 318, early stop at 418, 9 minutes in total). The paper reports 0.9439 / 0.8014 / 0.8323 (Table 2), on its own 40 / 10 / 50 split. Training is slow to start: validation AUPRC is about 0.58 at epoch 60 and passes 0.8 only after epoch 250, so short epoch caps undertrain GAGA.
