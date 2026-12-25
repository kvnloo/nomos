# nomos (v2.2.0)

[![Paper PDF (v2.1 manuscript)](https://img.shields.io/badge/Paper-PDF%20(v2.1)-b31b1b.svg)](https://github.com/openevidence/nomos/blob/main/paper/NOMOS.pdf)

**Zero-tuning causal gene regulatory network inference at atlas scale.**

https://github.com/user-attachments/assets/660e1f7b-fced-461d-8e43-ec10849a3294

*nomos — Which gene would you follow? (4:50 explainer; [full 1080p60 master MP4](https://github.com/openevidence/nomos/releases/download/v1.3.0/NOMOS_explainer_1080p60.mp4)).*

`nomos` infers directed, signed transcription-factor-to-target networks from single-cell, Perturb-seq, bulk RNA-seq, or microarray expression matrices with deterministic e-value FDR control. One unified mathematical estimator runs without dataset-specific tuning across raw counts, normalized expression, or microarrays.

![nomos v2.2.0 Benchmark Plate](figures/fig1_nomos_benchmark_plate.png)

## Installation

```bash
pip install nomos-grn
```

Requires Python 3.10+, NumPy, SciPy, PyTorch, and pandas (CUDA optional for GPU acceleration; optional: `anndata`).

## Quick Start

```python
from nomos import Nomos

# Fit a directed GRN from an AnnData object or matrix (cells x genes)
res = Nomos().fit(adata, tf_names=tf_list, batch_key="donor", compute_fdr=True)

edges = res.regulons(fdr=0.05, top_k=50)   # ranked DataFrame of directed edges
res.to_anndata(adata)                      # stores weights, q-values, and metadata in adata.uns["nomos"]

# Independent per-cell-type GRNs
res_ct = Nomos().fit(adata, tf_names=tf_list, groupby="cell_type", batch_key="donor")

# Perturb-seq fusion, per-cell TF activity, and in silico perturbation simulation
res_p = Nomos().fit(adata, tf_names=tf_list, perturbation_key="guide", control_label="control")
activity = res.cell_activity(adata)
delta = res.simulate_perturbation({"SPI1": -2.0})
```

## What Is New in v2.2.0

- **Higher accuracy across all 13 open benchmarks:** 13 wins, 0 ties, and 0 losses against the best finishing incumbent on early precision ratio (EPR), improving over v2.1.3 on 11 of 13 benchmarks (+82.8% mean EPR, +125.5% mean AUPRC ratio, +10.7 pp mean AUROC).
- **Deterministic Pearl partial-correlation FDR:** Replaces stochastic resampling with IRLS-declosed partial-correlation e-values and e-BH selection, giving 0 flips across 5 seeds on DREAM5 Net 1 (vs. 11,185 in v2.1.3) and 0 false calls across all 14 core null checks.
- **Smooth depth-matched perturbation e-values:** Matches controls and perturbed cells with a continuous, tie-free leave-source-out depth proxy and exact Hoeffding-MGF e-values, giving 0 false calls across all 31 arm-depth nulls (0.5x to 1.43x) on raw, CP10k, log1p, jittered, TPM, SD-scaled, and ambient-corrected inputs.
- **Stronger perturbation simulation:** Held-out Norman 2019 double-perturbation r rises from 0.792 to 0.862 on log1p(CP10k) and from 0.251 to 0.866 on matched raw counts (raw fits now output raw-count units rather than log units; use log1p(CP10k) for log-space shifts).

## 13 Open Benchmarks (Identical Single-GPU Harness)

Evaluated on one NVIDIA L4 GPU across all 13 open datasets against eight incumbents (GENIE3, GRNBoost2, PORTIA, PIDC, Pearson, Spearman, ppcor, CellOracle ridge) with identical gene/TF subsets and zero dataset tuning.

| Benchmark | Best Incumbent (EPR) | v2.1.3 EPR | v2.2.0 EPR | v2.1.3 AUPRC Ratio | v2.2.0 AUPRC Ratio | v2.1.3 AUROC | v2.2.0 AUROC |
|---|---:|---:|---:|---:|---:|---:|---:|
| DREAM4 Net 1 | Pearson (13.10) | 8.95 | **16.94** | 5.60 | **12.22** | 0.613 | **0.806** |
| DREAM4 Net 2 | Pearson (9.58) | 4.79 | **12.93** | 2.15 | **10.40** | 0.590 | **0.827** |
| DREAM4 Net 3 | GENIE3 (16.14) | 12.24 | **19.27** | 7.31 | **14.68** | 0.663 | **0.801** |
| DREAM4 Net 4 | PORTIA (15.34) | 8.89 | **16.90** | 4.65 | **12.31** | 0.656 | **0.826** |
| DREAM4 Net 5 | GENIE3 (15.15) | 8.24 | **18.34** | 4.63 | **14.82** | 0.671 | **0.828** |
| DREAM5 Net 1 | PORTIA (27.95) | 12.57 | **28.57** | 9.31 | **26.30** | 0.672 | **0.823** |
| DREAM5 Net 3 (*E. coli*) | PORTIA (14.06) | 10.24 | **15.34** | 6.80 | **9.89** | 0.610 | **0.647** |
| DREAM5 Net 4 (*S. cerevisiae*) | PORTIA (3.69) | 2.68 | **3.88** | 1.43 | **1.62** | 0.537 | **0.562** |
| Frangieh 2021 (Melanoma) | CellOracleRidge (16.65) | 18.82 | **42.71** | 9.78 | **23.76** | 0.862 | **0.947** |
| Jackson 2020 (Yeast scRNA) | CellOracleRidge (2.28) | 3.16 | 3.00 | 1.42 | **1.42** | 0.541 | **0.547** |
| NeurIPS 2021 (BMMC) | ppcor (6.80) | 9.60 | 9.08 | 3.06 | 2.58 | 0.669 | 0.627 |
| Papalexi 2021 (THP-1) | Pearson (8.53) | 8.06 | **12.17** | 5.37 | **10.40** | 0.808 | **0.934** |
| Replogle 2022 (K562) | Pearson (5.19) | 6.06 | **9.84** | 3.16 | **5.42** | 0.708 | **0.811** |
| **13-Dataset Mean** | 11.88 | 8.79 | **16.07** | 4.97 | **11.22** | 0.662 | **0.768** |

Mean edge direction accuracy rises +13.2 pp overall (0.557 to 0.689), driven by simulated networks; on the 7 real datasets, mean direction accuracy falls from 0.711 to 0.596 (6 of 13 datasets lower).

Within-regulator EPR reaches 56.83 (vs. 21.63 in v2.1.3), and within-target EPR reaches 18.82 (vs. 13.84). Total 13-dataset fit time is 290.6 s vs. 198.3 s in v2.1.3 (6 faster, 7 slower) at 3.72 GiB vs. 1.95 GiB peak VRAM.

## Calibration, Stability, and Atlas Scaling

![nomos v2.2.0 Calibration and Scaling Plate](figures/fig2_nomos_scaling_calibration.png)

- **Core and extended nulls:** 0 false calls across all 14 core null guards, 69 overdispersed NB / gene-shuffled / bursty nulls, 125 broad single-factor confounders, 10 genome-wide 6-program nulls (vs. 0 to 137,486 in v2.1.3), and 3/6/12 dense-program nulls (0 to 1 calls on 24 shared programs vs. 26,408 in v2.1.3).
- **Perturbation arm-depth & large-control nulls:** 0 false calls across all 31 depth-preserving arm-depth nulls (0.5x to 1.43x across raw, log1p, 1e-5-jittered log1p, TPM, log1p TPM, SD-scaled, and ambient-corrected inputs; v2.1.3 made 17 to 27 FP on TPM) and 0 calls across all 4 large-control (> 2,000 cells) sham nulls plus the 1,990-cell boundary check.
- **Deterministic real-data calls (DREAM5 Net 1):** 15 calls (13 true, 86.7% precision, FDP 0.133 vs. 0.899 across 15,405 calls in v2.1.3), with 0 flips across 5 random seeds and 0 flips under row or column shuffles.
- **Disjoint Gaussian & UMI recall:** 100% recall at 0 FP on disjoint-target Gaussian networks (200 to 1,500 links) and 8/8 TP (0 FP) across all 11 UMI depths (300 to 50,000 UMIs/cell).
- **Paired count & overlapping recall tradeoffs:** On paired count networks (200 to 1,500 links), recall drops to 15 to 557 vs. 111 to 1,479 in v2.1.3 at 0 FP (v2.1.3: 7 to 83 FP); on overlapping signed 200-link networks, recall is 125 to 152 at 0 FP (v2.1.3: 200 at 6 to 27 FP).
- **1-million-cell scaling (L4 GPU, K = 6):** 10k, 50k, 250k, and 1,000,000 cells x 2,000 genes finish in 15.8 s, 23.6 s, 70.8 s, and 246.2 s at 3.11 GiB VRAM and 7.28 GiB host RAM (vs. 8.05 GiB in v2.1.3) with 0 false calls (v2.1.3: 124.6 s, 5,214 false calls).

| Genome-Wide / Wide Panel | v2.1.3 Wall (s) | v2.2.0 Wall (s) | v2.1.3 / v2.2.0 VRAM (GiB) | v2.1.3 / v2.2.0 Host RAM (GiB) | v2.1.3 / v2.2.0 Null Calls |
|---|---:|---:|---:|---:|---:|
| 10k x 20,000 (200 TFs) | 25.4 | 249.4 | 1.74 / 6.33 | 5.88 / 7.55 | 40 / 0 |
| 30k x 12,000 (200 TFs) | 34.8 | 46.8 | 1.42 / 2.52 | 5.61 / 8.90 | 22 / 0 |
| 50k x 20,000 (200 TFs) | 65.0 | 131.5 | 1.76 / 3.84 | 6.21 / 16.07 | 0 / 0 |
| 5k x 36,601 (1,600 TFs) | 89.8 | 241.1 | 10.28 / 10.53 | 14.30 / 13.98 | 1,039,694 / 0 |
| 10k x 20,000 (1,600 TFs) | 89.6 | 325.8 | 6.65 / 7.22 | 10.87 / 11.06 | 161,028 / 0 |

## Norman 2019 Perturbation Prediction

Evaluated on Norman et al. (2019) CRISPRa K562 cells (102 single perturbations scored in v2.2.0, 101 in v2.1.3; 129 held-out double perturbations, 2,089 genes, 8 GEM groups). For comparison, an additive sum of observed single-perturbation shifts achieves 0.876 (0.927 top-500) on log1p(CP10k) and 0.909 on raw counts.

| Setting | v2.1.3 Single r | v2.2.0 Single r | v2.1.3 Held-Out Double r | v2.2.0 Held-Out Double r | v2.2.0 Wall (L4 / 4-Core CPU) |
|---|---:|---:|---:|---:|---:|
| Controls only, log1p(CP10k) | 0.096 | **0.150** | 0.179 | **0.247** | 14.1 s / -- |
| Controls + singles, log1p(CP10k), FDR off | 0.742 | **0.916** | 0.792 | **0.862** | 48.8 s / 64.0 s |
| Controls + singles, raw-to-raw, FDR off | 0.259 | **0.879** | 0.251 | **0.866** | 46.4 s / 63.6 s |
| Controls + singles, log1p(CP10k), FDR on | 0.742 | **0.916** | 0.792 | **0.862** | 331.6 s / 300.1 s |

On a raw-count fit, `simulate_perturbation` now outputs native raw-count units instead of log units (raw-fit r against log1p shifts drops from 0.793 to 0.242 double and 0.740 to 0.239 single; fit on log1p(CP10k) for log-space predictions).

With `compute_fdr=True`, v2.2.0 calls 15,390 (log1p) and 15,529 (raw) edges on L4 (15,389 and 15,529 on 4-core CPU). Matched v2.1.3 L4 times are 25.5 s (log1p) and 17.7 to 18.1 s (raw); 4-core CPU times are 43.1 s / 38.1 s (log1p) and 11.3 s / 12.2 s (raw).

## Honest Limitations and Known Tradeoffs

- **Speed and VRAM tradeoff:** Large observational fits run 1.3x to 10x slower on L4 (up to 9.8x on 10k x 20k and 10.4x on 6-program wide panels), and Norman 2019 perturbation FDR takes 300 to 332 s vs. 12.2 to 38.1 s in v2.1.3 (peak VRAM 3.1 to 10.5 GiB).
- **Confounders vs. dense regulons:** Broad factors (>= 20% of genes) give 0/125 FP, while narrow single factors (<= 18% of genes) yield 1 to 145 calls across raw, CP10k, and log1p (v2.1.3: 0) and sparse programs (10 to 30% density) give 0 to 13 calls (v2.1.3: 240 to 919).
- **Single-regulator recall ceiling by input type:** Large single-TF regulons lose recall at 0 FP starting around 4 to 10% of genes on raw counts, 12 to 18% on log1p(CP10k), and 18 to 30% on Gaussian inputs (decreasing with panel size).
- **Thinned real-cell controls:** On un-redrawn real Norman controls whose original UMI count correlates with cell-cycle state, equal-depth un-thinned splits leave 5 (12 x 300) and 14 (6 x 800) calls, while 0.5x and 1.43x arm thinning leaves 39 to 67 and 112 to 428 calls (vs. 1,025 to 1,239 and 620 to 715 in v2.1.3).
- **Perturbation-mode evidence:** Perturbation-mode FDR combines interventional depth-stratified e-values with observational e-values; 3-channel signed depth stratification keeps 26 tested column-normalized, Pearson-residual, and dense-shifted arm-depth nulls at 0 FP.
- **Signed perturbation depth limits (use raw counts or `log1p(CP10k)`):** Signed depth stratification does not recover depth after per-row centering (CLR, row-centered `log1p`, per-cell z-scoring), yielding 7 to 2,122 FP at 0.5x arm depth (0 to 263 at 2.0x; 0 at equal depth). Use raw counts or `log1p(CP10k)` for perturbation-mode FDR.
- **Dominant-gene knockout on pre-normalized inputs:** Closure protection applies only to non-negative columns, so knocking out a gene holding >= 1.3% of counts yields 1 to 41 bystander calls on z-scored, centered, or Pearson inputs (0 on raw or `log1p(CP10k)`; on the 5%-share panel v2.1.3 made 25 to 43 calls, including 43 on `log1p(CP10k)`).
- **Vacuous v2.1.3 perturbation baseline on row-centered & planted panels:** On the row-centered and planted-effect designs above, v2.1.3 emitted 0 calls even when true effects were planted (0/36 vs. 36/36 in v2.2.0), so its zero counts there do not represent calibrated null control.
- **Scaling approximations:** Panels > 128 genes use a 128-mode subspace + Chebyshev bulk (<= 3.7% weight diff, 0 call flips); panels > 4,096 non-regulator genes use a 96-mode Krylov trace noise edge (0.03% to 0.6% weight diff, 0 to 1 call flip in 742); response estimation uses 1,024 / 4,096 canonical row-strata caps.
- **Two open sensitive constants (44/46 audited flat):** Across 46 audited statistical constants (36 observational + 10 perturbation-depth, 0.5x / 2x), 44 are flat (max 10-dataset mean EPR shift 1.77%); two remain open: pleiotropy scaling 9.0 (`_response.py:1503`) and column shrinkage 16.0 (`_evidence.py:417`).

<details>
<summary>Observational FDR counts across all 13 open datasets and full architecture overview</summary>

- **Observational e-BH calls (v2.1.3 -> v2.2.0, FDP):** DREAM5 Net 1 15,405 (0.899) -> 15 (0.133), *E. coli* 17,659 (0.960) -> 3 (0.667), NeurIPS 9,997 (0.951) -> 26 (0.923), Replogle 17,936 (0.873) -> 26 (0.808), Frangieh 3,435 (0.975) -> 7 (0.714), Papalexi 105 (0.676) -> 0, Jackson 32 (0.938) -> 0.
- **Zero-call datasets:** All 5 DREAM4 benchmarks and DREAM5 *S. cerevisiae* return 0 calls on both versions.
- **Measurement & response:** Exposure-link inversion and permutation-invariant quantile strata (`_measurement.py`), followed by closed-form Schur/LAVA confounding removal and nonlinear do-calculus response (`_response.py`).
- **Evidence & API:** Deterministic IRLS-declosed Pearl partial-correlation e-values plus depth-stratified Hoeffding-MGF perturbation e-values (`_evidence.py`), exposed through a unified AnnData/NumPy/SciPy API (`api.py`).

</details>

## Citation

If you use `nomos`, please cite `CITATION.cff` in this repository.

## License

MIT License. Copyright (c) 2026 Alexander Tarashansky, OpenEvidence.
