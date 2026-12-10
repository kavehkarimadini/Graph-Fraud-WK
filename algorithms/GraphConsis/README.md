
# GraphConsis

## Paper
The GraphConsis model is proposed by the [paper](https://arxiv.org/abs/2005.00625) below:
```bibtex
@inproceedings{liu2020alleviating,
  title={Alleviating the Inconsistency Problem of Applying Graph Neural Network to Fraud Detection},
  author={Liu, Zhiwei and Dou, Yingtong and Yu, Philip S. and Deng, Yutong and Peng, Hao},
  booktitle={Proceedings of the 43nd International ACM SIGIR Conference on Research and Development in Information Retrieval},
  year={2020}
}
```


## Brief Introduction

GraphConsis addresses three inconsistencies of fraud graphs (context, feature and relation inconsistency). This implementation follows Sec. 3 of the paper in plain PyTorch:

- **Context embedding (Eq. 2).** Every node has a trainable context vector `c_v`; the first-layer input is `x_v || c_v`.
- **Consistency-based sampling (Eqs. 3-4).** For each (neighbour, relation) pair the consistency score is `exp(-||h_u - h_v||^2)` on the layer input. Pairs below the threshold are dropped, and the survivors are sampled without replacement with probability proportional to the score (10 at layer 1, 5 at layer 2).
- **Relation attention (Eqs. 5-6).** Each relation has a vector `t_r`; the sampled neighbours are weighted by `softmax(LeakyReLU([h_q || t_r] a))` and summed. The layer output is `ReLU(W [h_v || AGG(v)])` (Eq. 1).
- **Training (Sec. 4.1.3).** Adam with cross-entropy, two layers of width 200 / 100. The classifier reads the L2-normalised layer-2 output.

## Run the code
From `algorithms/GraphConsis/`:

`python supervised_train.py --train_prefix ../../dataset/ --file_name YelpChi.mat --gpu 0`

Other datasets: `--file_name Amazon.mat`, `tfinance`, `tsocial`, `elliptic`, `comp`. `--train_ratio` (default 0.4) shrinks only the train pool; valid/test stay 20/40.

## Hyperparameters

YelpChi is the paper's dataset (Sec. 4.1.3): 2 layers, widths 200 / 100 (`--dim_1`, `--dim_2`), 10 / 5 samples (`--samples_1`, `--samples_2`), cross-entropy. Every other dataset is tuned with `tune_hparams.py` (validation AUPRC). T-Social's fallback is narrower (64 / 32, context 16): a 128-d context table for 5.8M nodes, plus its Adam state, would take about 12 GB.

## Note

- **Not stated in the paper.** The context size (128, as in the authors' README example) and the consistency threshold (`--consis_threshold 0.1`). The paper also does not fix the scale of the embeddings in Eq. 3; scores are taken on L2-normalised rows, so they lie in `[e^-4, 1]` for any feature scale. Learning rate 0.01 and the other optimiser settings are not from the paper.
- **Zero survivors.** A node with no neighbour above the threshold aggregates a zero vector.
- **Mini-batch training.** Each batch computes only its sampled 2-hop neighbourhood. Layer-1 sampling scores are exact; layer-2 scores use layer-1 embeddings refreshed once per epoch (the scores only choose which neighbours are sampled; gradients flow through the sampled embeddings and the attention). Evaluation is full-graph with a fixed-seed sampler, so it is reproducible.
- **Scores and decisions.** Softmax over two classes; the fraud score is the class-1 probability and the decision is argmax. `--sigmoid` switches to independent sigmoid outputs (not used in the benchmark). The saved predictions are hard labels; the probabilities are saved separately.
- **Amazon.** Users 0-3304 have no ground-truth label. They stay in the graph as neighbours but are never in train / valid / test, as for every other model.
- **Relations.** All relations of a dataset are used together; each sampled pair keeps its relation for the attention. Self-loops are dropped.
