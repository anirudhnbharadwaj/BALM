<h1 align="center">BALM</h1>

<p align="center"><b>Boundary-Aware Local Token Merging for Efficient Brain Tumor Segmentation<br>with a Frozen DINOv3 Encoder</b><br>
1.45× faster at the full model's validation accuracy</p>

<p align="center">
  <a href="report.pdf"><img src="https://img.shields.io/badge/Report-PDF-B31B1B?style=flat-square&logo=adobeacrobatreader&logoColor=white" alt="Report" /></a>
  <a href="docs/BALM.md"><img src="https://img.shields.io/badge/Method%20and%20results-1F3A5F?style=flat-square" alt="Method and results" /></a>
  <a href="https://anirudhnbharadwaj.vercel.app/projects/balm"><img src="https://img.shields.io/badge/Project%20page-0B1220?style=flat-square" alt="Project page" /></a>
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/Backbone-DINOv3%20ViT--B%2F16-0369A1?style=flat-square" alt="DINOv3 ViT-B/16" />
  <img src="https://img.shields.io/badge/Data-BraTS%202023%20GLI-334155?style=flat-square" alt="BraTS 2023 GLI" />
</p>

<p align="center">
  <img src="docs/figures/balm/report_latency.webp" alt="Macro Dice against measured latency for BALM, lower resolution and the full model" width="640" />
</p>

A vision transformer spends the same compute on every patch of a brain slice, although most patches are
background or healthy tissue. BALM reads the first transformer block with a **769-parameter** linear probe,
finds the tokens that touch tumor, and merges everything else into compact local groups. The backbone stays
frozen and the decoder still receives the full grid.

## Results

187 validation patients, BraTS 2023 GLI, all slices. Latency is measured on an RTX 4080 with 32 slices per
batch at half precision.

| Method | Tokens | Latency | Speedup | Macro Dice |
|---|---:|---:|---:|---:|
| Full model | 225 | 43.8 ms | 1.00× | 0.8346 |
| **BALM** | **100** | **30.3 ms** | **1.45×** | **0.8347** |
| **BALM** | 64 | 26.9 ms | 1.63× | 0.8289 |
| **BALM** | 49 | 25.6 ms | 1.71× | 0.8161 |
| Lower resolution, 176 px | 121 | 29.9 ms | 1.46× | 0.7285 |
| Lower resolution, 160 px | 100 | 27.8 ms | 1.58× | 0.7106 |

- **At matched latency from 24 ms upward, BALM leads lower resolution by 0.075 to 0.13 Dice** (Holm-adjusted
  Wilcoxon p < 1e-4).
- **Boundaries stay sharp.** The error rate inside tumor-boundary tokens is 10.8% for BALM and for the full
  model, and 18 to 21% at lower resolution.
- **Mid-sized lesions are kept.** BALM detects 89% of enhancing lesions between 100 and 1,000 voxels, the same as the
  full model, against 36 to 56% at lower resolution.
- **Fine-tuning takes it further.** Four minutes of decoder fine-tuning lifts BALM at 100 tokens to 0.8448.
- **The conclusion holds on the final checkpoint.** Repeating the core comparison there gives a lead of 0.075
  to 0.118 Dice.

<p align="center">
  <img src="docs/figures/balm/report_qualitative.webp" alt="Three validation patients: FLAIR, learned tumor prior, BALM token groups, and the errors of the full model, BALM and lower resolution" width="860" />
</p>

*Three validation patients. The learned prior finds the tumor, and BALM keeps fine tokens there while the
background merges. Pink marks false positives and cyan marks false negatives.*

<p align="center">
  <img src="docs/figures/balm/report_errors.webp" alt="Boundary-token error, distance of errors to the tumor surface, and lesion detection by size" width="860" />
</p>

The full write-up is in **[report.pdf](report.pdf)**, and the protocol, ablations, controls and scope are in
**[docs/BALM.md](docs/BALM.md)**.

## How it works

<p align="center">
  <img src="docs/figures/balm/report_pipeline.webp" alt="BALM inside a frozen DINOv3 ViT-B/16 encoder" width="860" />
</p>

1. **Learned tumor prior.** A linear probe on the tokens after block 0 predicts which of them touch tumor
   (held-out AUC 0.988). Likely tumor tokens merge last.
2. **Hierarchical local matching.** Three rounds of bipartite matching on nested lattices let a token merge only
   with a neighbor at that scale, so groups stay compact.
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
Vision Systems at the University of Central Florida, Fall 2026.

| | |
|---|---|
| **Anirudh Narasimha Bharadwaj** | The BALM method with its ablations and extensions, the 3D evaluation pipeline with boundary, token-patch and lesion metrics and paired statistics, the matched-latency experiments, the checkpoint-sensitivity study, and drafting the report |
| **Faramarz Aboutalebi** | Data preparation, the DINOv3 baseline, training and integration |
| **Michael Nepywoda** | The general merge and unmerge module, with the uniform and global-clustering baselines |
| **Jordan Becci** | The reduced-resolution baseline and the GPU benchmarking protocol |

The original project overview is kept in [docs/COURSE_PROJECT.md](docs/COURSE_PROJECT.md).

BALM builds on [ToMe](https://github.com/facebookresearch/ToMe) and
[DINOv3](https://github.com/facebookresearch/dinov3).

## Citation

```bibtex
@techreport{balm2026,
  title       = {Boundary-Aware Local Token Merging for Efficient Brain Tumor Segmentation with a Frozen DINOv3 Encoder},
  author      = {Aboutalebi, Faramarz and Becci, Jordan and Bharadwaj, Anirudh Narasimha and Nepywoda, Michael},
  institution = {University of Central Florida},
  note        = {CAP 6411: Computer Vision Systems},
  year        = {2026}
}
```
