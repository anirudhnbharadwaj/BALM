<h1 align="center">BALM</h1>

<p align="center"><b>Boundary Aware Local Merging for vision transformers</b><br>
Brain tumor segmentation with a frozen DINOv3 encoder, 1.45× faster at the same validation accuracy</p>

<p align="center">
  <a href="docs/BALM.md"><img src="https://img.shields.io/badge/Method%20and%20results-1F3A5F?style=flat-square" alt="Method and results" /></a>
  <a href="https://anirudhnbharadwaj.vercel.app/projects/balm"><img src="https://img.shields.io/badge/Project%20page-0B1220?style=flat-square" alt="Project page" /></a>
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/Backbone-DINOv3%20ViT--B%2F16-0369A1?style=flat-square" alt="DINOv3 ViT-B/16" />
  <img src="https://img.shields.io/badge/Data-BraTS%202023%20GLI-334155?style=flat-square" alt="BraTS 2023 GLI" />
</p>

<p align="center">
  <img src="docs/figures/balm/pareto_dice_vs_latency.png" alt="Macro Dice against measured latency for BALM and four alternatives" width="720" />
</p>

A vision transformer spends the same compute on every patch of a brain slice, although most patches are
background or healthy tissue. BALM reads the first transformer block with a **769 parameter** linear probe,
finds the tokens that touch tumor, and merges everything else into compact local groups. The backbone stays
frozen and the decoder still receives the full grid.

## Results

187 validation patients, BraTS 2023 GLI, all slices. Latency is measured on an RTX 4080 with 32 slices per
batch at half precision.

| Method | Tokens | Latency | Speed-up | Macro Dice |
|---|---:|---:|---:|---:|
| Full model | 225 | 43.8 ms | 1.00× | 0.8346 |
| **BALM** | **100** | **30.3 ms** | **1.45×** | **0.8347** |
| **BALM** | 64 | 26.9 ms | 1.63× | 0.8289 |
| **BALM** | 49 | 25.6 ms | 1.71× | 0.8161 |
| Lower resolution, 176 px | 121 | 29.9 ms | 1.46× | 0.7285 |
| Lower resolution, 160 px | 100 | 27.8 ms | 1.58× | 0.7106 |

- **At matched latency from 24 ms upward, BALM leads lower resolution by 0.075 to 0.13 Dice** (Holm adjusted
  Wilcoxon p < 1e-4).
- **Boundaries stay sharp.** The error rate inside tumor boundary tokens is 10.8% for BALM and for the full
  model, and 18 to 21% at lower resolution.
- **The conclusion holds on the final checkpoint.** Repeating the core comparison there gives a lead of 0.075
  to 0.118 Dice.

The full protocol, ablations, controls and scope are in **[docs/BALM.md](docs/BALM.md)**.

## How it works

1. **Learned tumor prior.** A linear probe on the tokens after block 0 predicts which of them touch tumor
   (held out AUC 0.988). Likely tumor tokens merge last.
2. **Hierarchical local matching.** Three rounds of bipartite matching on nested lattices let a token merge only
   with a neighbour at that scale, so groups stay compact.
3. **Fixed budget.** Every slice keeps exactly `K` tokens, so batches run efficiently.
4. **Full grid for the decoder.** Merged tokens are copied back to the 15 × 15 grid at each decoder tap.

With `K = 225`, BALM reproduces the baseline bit for bit, and a unit test checks it.

| | |
|---|---|
| Implementation | [`src/cap6411_atm/merging/boundary_aware.py`](src/cap6411_atm/merging/boundary_aware.py) |
| Tests | [`tests/test_boundary_aware_merging.py`](tests/test_boundary_aware_merging.py) |
| Training the prior, evaluation, latency | [`scripts/`](scripts), with commands in [docs/BALM.md](docs/BALM.md#reproduce) |
| Aggregate results | [`docs/results/balm/`](docs/results/balm) |

## Quick start

```bash
pip install -e . -r requirements.txt pytest
pytest tests/test_boundary_aware_merging.py
```

BraTS data and trained checkpoints are not part of the repository. Setup is described in
[docs/COURSE_PROJECT.md](docs/COURSE_PROJECT.md) and [docs/WORKSTREAM4_RUNBOOK.md](docs/WORKSTREAM4_RUNBOOK.md).

## Credits

This repository is a fork of the
[team project](https://github.com/FaramarzAboutalebi/CAP6411-Adaptive-Token-Merging) for CAP 6411 Computer
Vision Systems at the University of Central Florida, Fall 2026, by Jordan Becci, Anirudh Narasimha Bharadwaj,
Faramarz Aboutalebi and Geno.

- **Anirudh Narasimha Bharadwaj** designed and implemented BALM and built the segmentation evaluation pipeline.
- The team built the DINOv3 segmentation baseline and its training, the uniform and global merging baselines, and
  the latency benchmark that BALM is measured with.

The original project overview is kept in [docs/COURSE_PROJECT.md](docs/COURSE_PROJECT.md).

BALM builds on [ToMe](https://github.com/facebookresearch/ToMe) and
[DINOv3](https://github.com/facebookresearch/dinov3).
