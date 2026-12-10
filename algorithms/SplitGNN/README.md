
# SplitGNN

## Paper
The SplitGNN model is proposed by the [paper](https://dl.acm.org/doi/10.1145/3583780.3615067) below:
```bibtex
@inproceedings{10.1145/3583780.3615067,
  author = {Wu, Bin and Yao, Xinyu and Zhang, Boyan and Chao, Kuo-Ming and Li, Yinsheng},
  title = {SplitGNN: Spectral Graph Neural Network for Fraud Detection against Heterophily},
  year = {2023},
  url = {https://doi.org/10.1145/3583780.3615067},
  booktitle = {Proceedings of the 32nd ACM International Conference on Information and Knowledge Management},
  series = {CIKM '23}
}
```

## Brief Introduction

SplitGNN splits signed multi-relation edges and applies beta-wavelet filters on the full / positive / negative graphs. This port follows the official CIKM 2023 implementation; message passing uses `torch.sparse` instead of DGL.

## Run

From `algorithms/SplitGNN/` after placing `dataset/comp.dgl` (and optionally unzipping YelpChi / Amazon) and installing sympy:

```powershell
python SplitGNN_main.py --dataset comp --gpu 0
python SplitGNN_main.py --dataset yelpchi --gpu 0
python SplitGNN_main.py --dataset amazon --gpu 0
python SplitGNN_main.py --dataset elliptic --gpu 0
```

Defaults match the paper table for architecture (`gamma=0.8`, `C=3`, `K=2`, `intra_dim=8`, early stop 100 on FDCompCN). Learning rates follow paper Sec. 4.1.3: Adam `0.01` (YelpChi), `0.1` (Amazon), `0.001` (FDCompCN). Elliptic / T-Finance / T-Social are not in the paper and use `configs/tuned/SplitGNN/<dataset>.json` (fallback lr `0.01`). `comp.dgl` train/valid/test masks are used unless you pass `--ignore_file_masks`.

## Note

- **Filter bank fixed against the release.** In the released `model.py`, the three filter loops do not reset their input between filters, so filter k is applied to features already propagated by filters 0..k-1. Here every Beta wavelet filters the layer input, as in Eq. 11 (and in BWGNN, which builds one filter per `PolyConv`). With `C=1` the release's second filter computes `L^2 x` instead of `L x`. Results therefore differ from the released implementation.
- Requires `sympy`. FDCompCN is read from `dataset/comp.dgl` without importing DGL.
- Amazon drops feature column 19 and trains only on labeled nodes (index >= 3305), matching the official script.
