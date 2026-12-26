# nomos (v2.6.0)

[![Paper PDF (v2.1 manuscript)](https://img.shields.io/badge/Paper-PDF%20(v2.1)-b31b1b.svg)](https://github.com/openevidence/nomos/blob/main/paper/NOMOS.pdf)

**Zero-tuning gene regulatory network inference at atlas scale.**

https://github.com/user-attachments/assets/660e1f7b-fced-461d-8e43-ec10849a3294

*nomos — Which gene would you follow? (4:50 explainer; [full 1080p60 master MP4](https://github.com/openevidence/nomos/releases/download/v1.3.0/NOMOS_explainer_1080p60.mp4)).*

`nomos` infers directed, signed transcription-factor-to-target networks from single-cell, Perturb-seq, bulk RNA-seq, or microarray expression matrices with deterministic e-value FDR control. Observational e-BH q-values test conditional association under standard identifiability assumptions (absent rotational-twin unmeasured confounders), while supplying `perturbation_key` adds interventional depth-stratified evidence.

![nomos v2.6.0 Benchmark Plate](https://raw.githubusercontent.com/openevidence/nomos/main/figures/fig1_nomos_benchmark_plate.png)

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

## What Is New in v2.6.0

- **2.27x faster across all 13 open benchmarks (6.22x faster than v2.2.0):** GPU `scatter_reduce_` active-column scanning, single-sort sparse-CSR nonzero Pass 1, deterministic float64 GPU CSR SpMV Fano-IRLS, segmented-cumsum quantile strata, single-pass Gram streaming up to 8,192 genes, GPU FP32 eigendecomposition/Cholesky with float64 iterative polish, and GPU `log_ndtr` cut 13-dataset fit wall time from 106.1 s in v2.5.0 (147.8 s in v2.4.0, 290.6 s in v2.2.0) to 46.7 s on a single NVIDIA L4 GPU (all 13 datasets faster, 1.33x to 2.95x each) at 1.32 GiB peak GPU VRAM.
- **2.68x faster at 1,000,000 cells (3.86x faster than v2.2.0) + VRAM-aware multi-GPU CSR caching:** Paired same-matrix 1,000,000-cell scaling drops from 165.7 s in v2.5.0 (238.5 s in v2.2.0) to 61.8 s at the same memory footprint (1.77 GiB GPU VRAM and 7.28 GiB host RAM for both v2.5.0 and v2.6.0; 0 false calls), while whole-transcriptome 10k x 20,000 runs 2.17x faster (197.4 s to 91.2 s) with 1.49 GiB lower GPU VRAM (7.75 to 6.25 GiB) and 5k x 36,601 runs 1.41x faster (109.7 s to 77.9 s). A dynamic device-VRAM CSR budget holds <= 35M nonzeros on 24 GiB L4 GPUs while scaling up to 400M nonzeros in VRAM on >= 48 GiB H100/H200 GPUs.
- **Zero-anchored median-centered Box-Cox with machine-precision per-column scale invariance:** Replacing the legacy Box-Cox shift with a smooth zero-anchored median-centered transform and per-column relative floors (`pmed = q_sc`) lifts 13-dataset mean EPR from 16.43 to 16.45 (+0.03, 95% CI -0.03 to +0.09; +4.57 over the best incumbent per dataset, 0 losses; DREAM4 Net 3 +0.26, Net 5 +0.27, BMMC +0.03), lifts mean direction accuracy from 0.746 to 0.747 (real-7 mean 0.699 across 30,424 links with 0 datasets below 0.50; simulated DREAM-6 mean 0.802 across 1,192 links), and reduces simultaneous 1e12/1e-9 per-column drift in the Box-Cox transform step to 2.93e-14 (with exact 0.0 global negation drift).
- **R-squared continuous row-minimum companion in Channel D (zero new tuning constants):** Blending continuous `-r_min` with `cloglog(f_rmin)` by its exact derived R-squared variance weight cuts unseen-seed `per_cell_zscore` 0.5x false calls across 10 unseen seeds (818–827) from 15 to 4 (9/10 seeds at 0 FP, including seed 818: 2 to 0 and seed 826: 9 to 0), lifts main-seed 0.5x planted CLR recall from 29 to 30 of 36 at 0 FP (36/36 at 2.0x) and 5-seed unseen planted CLR recall from 167/180 (1 FP) to 171/180 (95.0% recall) at 0 FP, and reduces paired ultra-low 400-UMI false calls on CLR (123 to 112 at 0.5x; 544 to 471 at 2.0x) and per-cell z-score (2 to 0 at 2.0x).
- **Full mean+variance multi-batch strata harmonization & exact single-TF sign-flip symmetry:** Upgrading batch-mean projection to full per-batch mean+variance harmonization keeps 10-batch heteroskedastic technical nulls at `w_multi = 0.0` (0 false calls at both N = 2,200 and N = 6,000; exact no-op at single batch), while exact bipolar single-TF sign-flip drift stays at 1.24e-14 off-row / 2.66e-15 flipped row.

## 13 Open Benchmarks (Identical Single-GPU Harness)

Evaluated on one NVIDIA L4 GPU across all 13 open datasets against eight incumbents (GENIE3, GRNBoost2, PORTIA, PIDC, Pearson, Spearman, ppcor, CellOracle ridge) with identical gene/TF subsets and zero dataset tuning. The `Dir n` column reports the exact number of evaluated directed TF-TF links per dataset (30,424 across the 7 real datasets, 1,192 across the 6 simulated datasets, 31,616 total) so small-sample real direction accuracies (Jackson n = 6, Papalexi n = 9) can be interpreted alongside large-sample benchmarks (Replogle n = 27,607, BMMC n = 2,553).

| Benchmark | Best Incumbent (EPR) | v2.5.0 EPR | v2.6.0 EPR | v2.5.0 APR | v2.6.0 APR | v2.5.0 AUROC | v2.6.0 AUROC | v2.5.0 DirAcc | v2.6.0 DirAcc | Dir n | v2.5.0 Wall | v2.6.0 Wall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DREAM4 Net 1 | Pearson (13.10) | 17.26 | **17.26** | 13.35 | **13.32** | 0.794 | **0.793** | 0.821 | **0.827** | 162 | 1.7 s | **1.3 s** |
| DREAM4 Net 2 | Pearson (9.58) | 13.57 | **13.57** | 10.70 | **10.72** | 0.822 | **0.821** | 0.860 | **0.864** | 235 | 0.4 s | **0.3 s** |
| DREAM4 Net 3 | GENIE3 (16.14) | 19.01 | **19.27** | 15.32 | **15.38** | 0.789 | **0.790** | 0.751 | **0.741** | 189 | 0.4 s | **0.3 s** |
| DREAM4 Net 4 | PORTIA (15.34) | 16.68 | **16.68** | 13.03 | **12.97** | 0.821 | **0.821** | 0.828 | **0.828** | 203 | 0.4 s | **0.3 s** |
| DREAM4 Net 5 | GENIE3 (15.15) | 19.40 | **19.67** | 15.61 | **15.60** | 0.830 | **0.829** | 0.862 | **0.868** | 189 | 0.4 s | **0.3 s** |
| DREAM5 Net 1 (in silico) | PORTIA (27.95) | 28.45 | **28.28** | 25.94 | **25.71** | 0.817 | **0.812** | 0.687 | **0.687** | 214 | 3.2 s | **1.9 s** |
| DREAM5 Net 3 (E. coli) | PORTIA (14.06) | 14.52 | **14.52** | 9.32 | **9.36** | 0.642 | **0.642** | 0.580 | **0.580** | 88 | 3.9 s | **2.4 s** |
| DREAM5 Net 4 (S. cerevisiae) | PORTIA (3.69) | 3.70 | **3.70** | 1.62 | **1.62** | 0.563 | **0.563** | 0.537 | **0.537** | 123 | 3.4 s | **2.3 s** |
| Frangieh 2021 (melanoma CITE) | CellOracleRidge (16.65) | 44.16 | **44.16** | 25.29 | **25.29** | 0.954 | **0.954** | 0.816 | **0.816** | 38 | 9.7 s | **3.3 s** |
| Jackson 2020 (yeast scRNA) | CellOracleRidge (2.28) | 3.11 | **3.11** | 1.42 | **1.42** | 0.553 | **0.553** | 0.833 | **0.833** | 6 | 17.0 s | **9.2 s** |
| NeurIPS 2021 (BMMC) | ppcor (6.80) | 9.16 | **9.18** | 3.29 | **3.29** | 0.695 | **0.695** | 0.538 | **0.538** | 2,553 | 32.3 s | **12.5 s** |
| Papalexi 2021 (THP-1 ECCITE) | Pearson (8.53) | 13.72 | **13.72** | 11.58 | **11.57** | 0.942 | **0.941** | 0.778 | **0.778** | 9 | 5.7 s | **2.2 s** |
| Replogle 2022 (K562 Perturb-seq) | Pearson (5.19) | 10.79 | **10.79** | 6.27 | **6.27** | 0.825 | **0.825** | 0.809 | **0.809** | 27,607 | 27.6 s | **10.6 s** |
| **13-Dataset Mean / Total** | 11.88 | 16.43 | **16.45** | 11.75 | **11.73** | 0.773 | **0.772** | 0.746 | **0.747** | 31,616 | 106.1 s | **46.7 s** |

Across all 13 datasets, v2.6.0 exceeds the best finishing incumbent on EPR on every dataset (11 wins, 2 within-2% ties, and 0 losses; +4.57 mean delta) and holds 9 wins, 2 within-2% ties, and 2 losses on AUPRC ratio while running 2.27x faster than v2.5.0 (6.22x faster than v2.2.0). The 95% confidence intervals of all four headline accuracy deltas versus v2.5.0 include zero (EPR +0.03, CI -0.03 to +0.09; AUPRC -0.02, CI -0.06 to +0.01; AUROC -0.0005, CI -0.0012 to +0.0001; direction +0.0004, CI -0.0020 to +0.0023); among all eight evaluated means, only within-regulator AUROC shifts outside its CI (-0.0006, 95% CI -0.0012 to -0.0001). Mean within-target EPR is 19.15 (v2.5.0: 19.19), mean within-regulator AUROC is 0.782 (v2.5.0: 0.782), and mean within-regulator EPR is 54.96 (v2.5.0: 55.05).

## Calibration, Stability, and Atlas Scaling

![nomos v2.6.0 Calibration and Scaling Plate](https://raw.githubusercontent.com/openevidence/nomos/main/figures/fig2_nomos_scaling_calibration.png)

- **Zero false calls across all 17 core null guards:** 0 FP across 10x depth ramps and 50/50 3x arm thinning (raw counts, `normalize_total+log1p`, binary 0/1), equal-depth simplex-closure nulls, frozen Norman 11,855 DP-Poisson controls (3 seeds), role-swap nulls in both orders, 4k/10k/20k negative-binomial ladders, and wide 36,601-gene counts.
- **Exact determinism, symmetry & permutation stability:** 0 flips across 5 random seeds and 0 flips under row or column shuffles on both Papalexi (`max |dW| = 1.00e-12` row shuffle, `1.94e-8` column shuffle) and DREAM5 Net 1 (15 calls, 13 true, FDP 0.133). Global negation error is 2.58e-14 on DREAM4 Net 1 and 1.02e-14 on centered Gaussian matrices; bipolar single-TF sign-flip drift is 1.24e-14 off-row / 2.66e-15 flipped row; simultaneous 1e12/1e-9 per-column drift in the Box-Cox transform step is 2.93e-14.
- **Paired confounder & shared-program parity:** On the verbatim hidden-factor and shared-program stress suites, v2.6.0 achieves 0/69 FP across overdispersed NB, gene-shuffled, and bursty nulls, 0/125 FP across broad single-factor confounders, 0/12 FP across dense K = 3, 6, 12, 24 shared programs (down from 2/12 in v2.5.0 at K = 24), and 8/8 TP (0 FP) under 20% UMI closure. All 98 unit and regression tests pass.
- **Paired same-matrix 1-million-cell & whole-transcriptome scaling (NVIDIA L4 GPU, fresh subprocesses, identical matrices):**

| Scale Point (Paired Same Matrix) | v2.5.0 Wall (s) | v2.6.0 Wall (s) | v2.5.0 / v2.6.0 VRAM (GiB) | v2.5.0 / v2.6.0 Host RAM (GiB) | v2.6.0 Null Calls |
|---|---:|---:|---:|---:|---:|
| N = 10k x 2,000 (150 TFs, K=6, 12.3% dens) | 10.3 | **5.6** | 0.61 / 0.64 | 4.76 / **4.69** | 0 |
| N = 50k x 2,000 (150 TFs, K=6, 12.3% dens) | 16.4 | **7.6** | 0.75 / 0.78 | 4.98 / **4.98** | 0 |
| N = 250k x 2,000 (150 TFs, K=6, 12.3% dens) | 48.7 | **20.0** | 0.73 / 0.73 | 5.48 / **5.42** | 0 |
| N = 1,000k x 2,000 (150 TFs, K=6, 12.3% dens) | 165.7 | **61.8** | 1.77 / 1.77 | 7.28 / **7.28** | 0 |
| N = 5k x 36,601 (1,600 TFs, log1p) | 109.7 | **77.9** | 7.89 / 7.89 | 12.34 / 12.36 | 0 |
| N = 10k x 20,000 (1,600 TFs, raw) | 197.4 | **91.2** | 7.75 / **6.25** | 8.92 / **8.85** | 0 |

## Norman 2019 Perturbation Prediction (Paired Same-Matrix Comparison)

Evaluated apples-to-apples on the identical Norman et al. (2019) CRISPRa K562 matrix (11,855 control cells, 102 single perturbations, 129 held-out double perturbations, top 2,085 variable genes + perturbed TFs) in the same NVIDIA L4 container. On these exact same 129 held-out doubles and 2,085 genes, the empirical additive single-effect baseline (`delta_A + delta_B`) achieves mean double Pearson r = 0.886, which provides an upper-reference anchor because it sums observed single-guide effects directly without imposing a graph model.

| Setting | v2.5.0 Single r | v2.6.0 Single r | v2.5.0 Held-Out Double r | v2.6.0 Held-Out Double r | v2.5.0 Wall (s) | v2.6.0 Wall (s) |
|---|---:|---:|---:|---:|---:|---:|
| Controls only, log1p(CP10k) | 0.196 | **0.196** | 0.239 | **0.239** | 5.9 | **3.0** |
| Controls + singles, log1p(CP10k), FDR off | 0.921 | **0.921** | 0.803 | **0.803** | 9.1 | **7.2** |
| Controls + singles, raw counts (log-scale target eval), FDR off | 0.432 | **0.432** | 0.410 | **0.410** | 10.8 | **8.7** |
| Controls + singles, log1p(CP10k), FDR on | 0.921 | **0.921** | 0.803 | **0.803** | 163.2 | **162.7** |
| Matched additive baseline (`delta_A + delta_B`) | — | — | 0.886 | 0.886 | — | — |

With `compute_fdr=True`, both v2.5.0 and v2.6.0 call the exact same 12,106 edges on this 2,085-gene matrix, while v2.6.0 runs faster across all four settings (1.95x faster on controls-only, 1.25x faster on controls+singles).

## Honest Limitations and Known Tradeoffs

- **Observational vs. interventional identifiability:** Observational e-BH q-values test conditional association under stated identifiability assumptions (no rotational-twin unmeasured confounders that are observationally indistinguishable from a causal graph). Supply `perturbation_key` whenever interventional data are available.
- **Perturb-seq per-target regulator ranking (`wT_AUROC`) & small per-dataset shifts:** While v2.6.0 holds all-time high global EPR (16.45), global direction accuracy (0.747), and 2.27x faster Open-13 speed, per-target regulator AUROC on Perturb-seq remains near chance (Frangieh 0.494 vs. best incumbent PIDC 0.529; Replogle 0.491 vs. PIDC 0.514; Papalexi 0.561 vs. GRNBoost2 0.586; BMMC 0.569 vs. PIDC 0.607; 13-dataset mean 0.685). Minor shifts versus v2.5.0 appear on DREAM5 Net 1 (EPR 28.45 to 28.28, AUPRC 25.94 to 25.71, AUROC 0.817 to 0.812), DREAM4 Net 3 direction (0.751 to 0.741), Papalexi EPR (unchanged vs. v2.5.0 at 13.72; -0.15 vs. v2.4.0 while Papalexi AUPRC is +0.19 higher at 11.57 vs. 11.39), and BMMC within-regulator EPR (9.18 to 8.63 from GPU FP32 eigendecomposition on 3,522-gene Grams, still +65% above v2.4.0's 5.24 and +17% above v2.2.0's 7.37).
- **Zero-crossing full-fit continuity:** While the Box-Cox transform step is smooth across zero and invariant to 1e12/1e-9 per-column scaling (2.93e-14), flipping every entry of row 0 in a nonnegative matrix from +1e-6 to -1e-6 shifts full-fit weights by 2.3% (relative L2 diff 0.0233) due to the smooth exposure-link transition between nonnegative counts and signed matrices.
- **Signed perturbation depth limits (unseen seeds & ultra-low 400 UMI):** R-squared continuous `-r_min` in Channel D achieves 0/24 FP across standard 2,000-UMI signed arm-depth nulls, 0/40 FP across 10 unseen seeds on CLR and row-centered log1p, 9/10 unseen seeds at 0 FP on per-cell z-score 0.5x (cutting total FPs from 15 to 4; only seed 825 remains with 4 calls at both 0.5x and 2.0x where a knocked-out TF carries 1.81% of total cell UMI, causing per-cell z-score denominator closure rather than depth bias), 30/36 TP at 0 FP on main-seed 0.5x planted CLR (36/36 at 2.0x), and 171/180 (95.0%) recall at 0 FP across 5 unseen planted CLR seeds. Under extreme 400-UMI depth depletion on this paired seed (a separate RNG draw from the v2.5.0 release notes' earlier 234/32/68/512 draw), v2.5.0 gave 123/0/0 at 0.5x and 544/0/2 at 2.0x for CLR / row-centered / per-cell z-score, while v2.6.0 improves to 112/0/0 and 471/0/0 (row-centered was already 0 on this seed, per-cell z-score drops 2 to 0, and Pearson residuals stay 0/0). Raw counts or `log1p(CP10k)` remain recommended for perturbation-mode FDR at very low UMI depth.
- **Narrow confounders, sparse programs, & single-TF regulon ceiling:** On the verbatim 1-TF + k-target narrow-factor test, broad factors (>= 20% of genes) give 0 FP while narrow factors (<= 18% of genes) give 5 to 145 calls on CP10k/log1p (0 on raw counts for k >= 30). Small Gaussian modules give k = 3, 5, 8, 15 -> 2, 4, 5, 6 calls (0 for k >= 30), sparse programs give 13, 0, 0, 7 calls (identical to v2.4.0 and v2.5.0), and dense single-TF Gaussian regulons recover 8/8, 20/20, and 1/40 TP at 0 FP before dropping to 0/60 and 0/120.
- **One remaining open sensitive constant:** Retiring both pleiotropy scaling 9.0 (v2.4.0) and the legacy 36.0 squared atlas threshold (v2.5.0) leaves 1 open constant (`ev_col_shrink_16` in `_evidence.py`, kept to preserve 0 FP on `T = 2, 3` confounders). The single new v2.6.0 smooth Box-Cox literal (`delta_u = 1e-3`) was swept at 0.5x and 2.0x across all 13 open datasets and is completely flat (-0.008% to +0.016% mean EPR shift; <= 0.12% max single-dataset shift; 0.000 pp real-7 direction shift).

<details>
<summary>Observational FDR counts across all 13 open datasets and architecture overview</summary>

- **Observational e-BH calls (v2.5.0 -> v2.6.0, FDP):** DREAM5 Net 1 15 (0.133) -> 15 (0.133), *E. coli* 3 (0.667) -> 3 (0.667), NeurIPS BMMC 26 (0.923) -> 26 (0.923), Replogle 26 (0.808) -> 26 (0.808), Frangieh 7 (0.714) -> 7 (0.714), Papalexi 0 -> 0, Jackson 0 -> 0, DREAM4 Nets 1–5 0 -> 0, DREAM5 *S. cerevisiae* 0 -> 0.
- **Architecture (4 modules):** Exposure-link inversion, GPU `scatter_reduce_` active-column scan, single-sort sparse-CSR Pass 1, deterministic GPU CSR SpMV Fano-IRLS with VRAM-aware caching, segmented-cumsum quantile strata, and mean+variance batch harmonization (`_measurement.py`); non-underflowing regulator-neutral angular posterior, Wiener column specificity, Wick's theorem kurtosis, zero-anchored median-centered Box-Cox/knockout with per-column scale invariance, GPU FP32 eigendecomposition/Cholesky with float64 polish, and unified causal directionality (`_response.py`); deterministic Pearl partial-correlation e-BH with GPU `log_ndtr` and 4-channel depth-stratified perturbation e-values with R-squared continuous row-minimum companion (`_evidence.py`); unified AnnData/NumPy/SciPy API (`api.py`).

</details>

## Citation

If you use `nomos`, please cite `CITATION.cff` in this repository.

## License

MIT License. Copyright (c) 2026 Alexander Tarashansky, OpenEvidence.
