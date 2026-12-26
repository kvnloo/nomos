# nomos (v2.5.0)

[![Paper PDF (v2.1 manuscript)](https://img.shields.io/badge/Paper-PDF%20(v2.1)-b31b1b.svg)](https://github.com/openevidence/nomos/blob/main/paper/NOMOS.pdf)

**Zero-tuning gene regulatory network inference at atlas scale.**

https://github.com/user-attachments/assets/660e1f7b-fced-461d-8e43-ec10849a3294

*nomos — Which gene would you follow? (4:50 explainer; [full 1080p60 master MP4](https://github.com/openevidence/nomos/releases/download/v1.3.0/NOMOS_explainer_1080p60.mp4)).*

`nomos` infers directed, signed transcription-factor-to-target networks from single-cell, Perturb-seq, bulk RNA-seq, or microarray expression matrices with deterministic e-value FDR control. Observational e-BH q-values test conditional association under standard identifiability assumptions (absent rotational-twin unmeasured confounders), while supplying `perturbation_key` adds interventional depth-stratified evidence.

![nomos v2.5.0 Benchmark Plate](https://raw.githubusercontent.com/openevidence/nomos/main/figures/fig1_nomos_benchmark_plate.png)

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

## What Is New in v2.5.0

- **Higher mean scores across all four headline metrics (with 39 fewer lines of source code):** Replaces the legacy angular posterior and row-crushing precision normalization with a non-underflowing log-space regulator-neutral angular posterior, Wiener column-specificity weighting, Wick's theorem anisotropic Gaussian kurtosis (retiring the legacy 36.0 squared atlas threshold), and harmonic Padé target reliability scaling. Mean 13-dataset AUPRC ratio rises from 11.08 in v2.4.0 to 11.75 (+0.67, 95% CI +0.06 to +1.55), while mean EPR rises from 16.19 (16.07 in v2.2.0) to 16.43 (+0.24, 95% CI -0.13 to +0.75; +4.54 over the best incumbent per dataset), mean AUROC rises from 0.770 to 0.773, mean direction accuracy rises from 0.741 to 0.746 (real-7 mean 0.699 with 0 datasets below 0.50; DREAM-6 mean 0.801), and mean within-target EPR rises from 18.94 to 19.19 (only the AUPRC CI clears zero across the 13 datasets).
- **Major single-cell and Perturb-seq gains:** Frangieh jumps from 41.26 to 44.16 EPR and 19.98 to 25.29 AUPRC ratio (+26.6%), Replogle jumps from 10.06 to 10.79 EPR, 5.61 to 6.27 AUPRC ratio, and 0.797 to 0.825 AUROC (+2.8 pp), Jackson rises from 3.00 to 3.11 EPR, and NeurIPS BMMC rises on 6 of 7 ranking measures (EPR 9.00 to 9.16, AUPRC ratio 3.18 to 3.29, AUROC 0.684 to 0.695, within-target EPR 2.89 to 3.11, within-regulator EPR 5.24 to 9.18, and within-regulator AUROC 0.652 to 0.674), while direction (0.541 to 0.538) and within-target AUROC (0.572 to 0.569) dip slightly.
- **1.39x faster Open-13 (2.74x faster than v2.2.0) & 2.87x lower peak GPU VRAM:** Exact eigensolves on medium Grams (up to 1,024 rows/genes), GPU FP32 Tensor-Core Gram orthonormalization with CPU float64 polish, and bounded streaming cut 13-dataset fit wall time from 147.8 s in v2.4.0 (290.6 s in v2.2.0) to 106.1 s (11 of 13 faster) and full-suite peak VRAM from 1.66 GiB in v2.4.0 (3.72 GiB in v2.2.0) to 1.30 GiB.
- **47% lower 1-million-cell host RAM & 46% lower 1M GPU VRAM:** Zero-copy chunked CSR Pass-0 scanning and CPU-spilled in-place Hermite-2 projection cut 1,000,000-cell peak host RAM from 15.62 GiB in v2.4.0 to 8.28 GiB (below v2.2.0's 8.61 GiB) and 1M peak GPU VRAM from 3.25 GiB to 1.77 GiB, while cutting wide 5k x 36,601 runtime from 147.1 s to 131.2 s and 10k x 20,000 runtime from 300.7 s to 263.2 s with 0 false calls.
- **Machine-precision sign-negation invariance:** Sign-covariant Box-Cox, knockout depletion, and Fano-IRLS collapse global negation error on DREAM4 Net 1 from 9.91 to 2.58e-14 and on centered Gaussian matrices from 2.10 to 8.88e-15 (with smooth continuous per-column unipolarity across zero and per-batch projection of multi-lineage stratification), while cutting DREAM5 single-target column-flip off-column drift 5,830x (2.708 to 4.65e-4).
- **Exact Poisson-binomial Channel D calibration:** Symmetric row-floor weighting and exact per-gene Poisson-binomial null variance eliminate v2.4.0's 8 false calls on equal-depth per-cell z-scored controls (0/26 FP across all standard 2,000-UMI signed arm-depth nulls) and achieve 36/36 TP (100%) at 0 FP on planted CLR networks.

## 13 Open Benchmarks (Identical Single-GPU Harness)

Evaluated on one NVIDIA L4 GPU across all 13 open datasets against eight incumbents (GENIE3, GRNBoost2, PORTIA, PIDC, Pearson, Spearman, ppcor, CellOracle ridge) with identical gene/TF subsets and zero dataset tuning. The `Dir n` column reports the exact number of evaluated directed TF-TF pairs per dataset so small-sample real direction accuracies (Jackson n = 6, Papalexi n = 9) can be interpreted alongside large-sample benchmarks (Replogle n = 27,607, BMMC n = 2,553).

| Benchmark | Best Incumbent (EPR) | v2.4.0 EPR | v2.5.0 EPR | v2.4.0 APR | v2.5.0 APR | v2.4.0 AUROC | v2.5.0 AUROC | v2.4.0 DirAcc | v2.5.0 DirAcc | Dir n | v2.4.0 Wall | v2.5.0 Wall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DREAM4 Net 1 | Pearson (13.10) | 17.26 | **17.26** | 12.03 | **13.35** | 0.787 | **0.794** | 0.741 | **0.821** | 162 | 1.9 s | **1.7 s** |
| DREAM4 Net 2 | Pearson (9.58) | 13.09 | **13.57** | 10.38 | **10.70** | 0.817 | **0.822** | 0.847 | **0.860** | 235 | 0.4 s | **0.4 s** |
| DREAM4 Net 3 | GENIE3 (16.14) | 19.27 | **19.01** | 14.78 | **15.32** | 0.799 | **0.789** | 0.751 | **0.751** | 189 | 0.4 s | **0.4 s** |
| DREAM4 Net 4 | PORTIA (15.34) | 16.68 | **16.68** | 12.35 | **13.03** | 0.826 | **0.821** | 0.798 | **0.828** | 203 | 0.4 s | **0.4 s** |
| DREAM4 Net 5 | GENIE3 (15.15) | 19.14 | **19.40** | 14.86 | **15.61** | 0.830 | **0.830** | 0.857 | **0.862** | 189 | 0.4 s | **0.4 s** |
| DREAM5 Net 1 (in silico) | PORTIA (27.95) | 28.66 | **28.45** | 26.51 | **25.94** | 0.825 | **0.817** | 0.724 | **0.687** | 214 | 3.3 s | **3.2 s** |
| DREAM5 Net 3 (E. coli) | PORTIA (14.06) | 15.27 | **14.52** | 9.98 | **9.32** | 0.652 | **0.642** | 0.591 | **0.580** | 88 | 4.6 s | **3.9 s** |
| DREAM5 Net 4 (S. cerevisiae) | PORTIA (3.69) | 3.88 | **3.70** | 1.64 | **1.62** | 0.565 | **0.563** | 0.545 | **0.537** | 123 | 4.2 s | **3.4 s** |
| Frangieh 2021 (melanoma CITE) | CellOracleRidge (16.65) | 41.26 | **44.16** | 19.98 | **25.29** | 0.941 | **0.954** | 0.816 | **0.816** | 38 | 9.1 s | **9.7 s** |
| Jackson 2020 (yeast scRNA) | CellOracleRidge (2.28) | 3.00 | **3.11** | 1.41 | **1.42** | 0.546 | **0.553** | 0.833 | **0.833** | 6 | 28.8 s | **17.0 s** |
| NeurIPS 2021 (BMMC) | ppcor (6.80) | 9.00 | **9.16** | 3.18 | **3.29** | 0.684 | **0.695** | 0.541 | **0.538** | 2,553 | 39.8 s | **32.3 s** |
| Papalexi 2021 (THP-1 ECCITE) | Pearson (8.53) | 13.87 | **13.72** | 11.39 | **11.58** | 0.940 | **0.942** | 0.778 | **0.778** | 9 | 4.9 s | **5.7 s** |
| Replogle 2022 (K562 Perturb-seq) | Pearson (5.19) | 10.06 | **10.79** | 5.61 | **6.27** | 0.797 | **0.825** | 0.809 | **0.809** | 27,607 | 49.5 s | **27.6 s** |
| **13-Dataset Mean / Total** | 11.88 | 16.19 | **16.43** | 11.08 | **11.75** | 0.770 | **0.773** | 0.741 | **0.746** | 31,616 | 147.8 s | **106.1 s** |

Across all 13 datasets, v2.5.0 exceeds the best finishing incumbent on EPR on every dataset (changing from 13/0/0 in v2.4.0 to 11 wins, 2 within-2% ties, and 0 losses; +4.54 mean delta) and changes from 11/0/2 to 9 wins, 2 within-2% ties, and 2 losses on AUPRC ratio while lifting mean AUPRC ratio by +0.67. Mean within-target EPR rises from 18.94 to 19.19, mean within-regulator AUROC rises from 0.778 to 0.782, and mean within-regulator EPR rises from 53.46 to 55.05.

## Calibration, Stability, and Atlas Scaling

![nomos v2.5.0 Calibration and Scaling Plate](https://raw.githubusercontent.com/openevidence/nomos/main/figures/fig2_nomos_scaling_calibration.png)

- **Zero false calls across all 17 core null guards:** 0 FP across 10x depth ramps and 50/50 3x arm thinning (raw counts, `normalize_total+log1p`, binary 0/1), equal-depth simplex-closure nulls, frozen Norman 11,855 DP-Poisson controls (3 seeds), role-swap nulls in both orders, 4k/10k/20k negative-binomial ladders, and wide 36,601-gene counts.
- **Exact determinism & permutation stability:** 0 flips across 5 random seeds and 0 flips under row or column shuffles on both Papalexi (`max |dW| = 2.37e-13` row shuffle, `1.94e-8` column shuffle) and DREAM5 Net 1 (15 calls, 13 true, FDP 0.133).
- **Paired confounder & shared-program parity:** On the exact verbatim v2.2.0 confounder scripts, v2.5.0 achieves 0/69 FP across overdispersed NB, gene-shuffled, and bursty nulls, 0/125 FP across broad single-factor confounders, 0/9 FP across dense K = 3, 6, 12 shared programs (`[1, 1, 0]` at K = 24, identical to v2.2.0 and v2.4.0), and 8/8 TP (0 FP) under 20% UMI closure. All 94 unit and regression tests pass.
- **Paired same-matrix 1-million-cell & whole-transcriptome scaling (NVIDIA L4 GPU, fresh subprocesses, identical matrices):**

| Scale Point (Paired Same Matrix) | v2.4.0 Wall (s) | v2.5.0 Wall (s) | v2.4.0 / v2.5.0 VRAM (GiB) | v2.4.0 / v2.5.0 Host RAM (GiB) | v2.5.0 Null Calls |
|---|---:|---:|---:|---:|---:|
| N = 10k x 2,000 (150 TFs, K=6, 12.3% dens) | 8.4 | 9.5 | 0.65 / **0.61** | 4.78 / 4.79 | 0 |
| N = 50k x 2,000 (150 TFs, K=6, 12.3% dens) | 14.5 | 15.7 | 0.78 / **0.75** | 5.37 / 5.38 | 0 |
| N = 250k x 2,000 (150 TFs, K=6, 12.3% dens) | 45.2 | 48.2 | 1.00 / **0.73** | 7.19 / **5.83** | 0 |
| N = 1,000k x 2,000 (150 TFs, K=6, 12.3% dens) | 159.3 | 164.1 | 3.25 / **1.77** | 15.62 / **8.28** | 0 |
| N = 5k x 36,601 (1,600 TFs, 35.3% dens, log1p) | 147.1 | **131.2** | 8.92 / 8.92 | 12.56 / **12.12** | 0 |
| N = 10k x 20,000 (1,600 TFs, 35.2% dens, raw) | 300.7 | **263.2** | 8.28 / 8.28 | 9.60 / **9.36** | 0 |

## Norman 2019 Perturbation Prediction (Paired Same-Matrix Comparison)

Evaluated apples-to-apples on the identical Norman et al. (2019) CRISPRa K562 matrix (11,855 control cells, 102 single perturbations, 129 held-out double perturbations, top 2,085 variable genes + perturbed TFs) in the same NVIDIA L4 container. On these exact same 129 held-out doubles and 2,085 genes, the empirical additive single-effect baseline (`delta_A + delta_B`) achieves mean double Pearson r = 0.886, which provides an upper-reference anchor because it sums observed single-guide effects directly without imposing a graph model.

| Setting | v2.4.0 Single r | v2.5.0 Single r | v2.4.0 Held-Out Double r | v2.5.0 Held-Out Double r | v2.4.0 Wall (s) | v2.5.0 Wall (s) |
|---|---:|---:|---:|---:|---:|---:|
| Controls only, log1p(CP10k) | 0.196 | **0.196** | 0.239 | **0.239** | 4.7 | **4.5** |
| Controls + singles, log1p(CP10k), FDR off | 0.921 | **0.921** | 0.803 | **0.803** | 7.2 | 8.7 |
| Controls + singles, raw counts (log-scale target eval), FDR off | 0.432 | **0.432** | 0.410 | **0.410** | 8.4 | 10.5 |
| Controls + singles, log1p(CP10k), FDR on | 0.921 | **0.921** | 0.803 | **0.803** | 168.4 | **153.3** |
| Matched additive baseline (`delta_A + delta_B`) | — | — | 0.886 | 0.886 | — | — |

With `compute_fdr=True`, both v2.4.0 and v2.5.0 call the exact same 12,106 edges on this 2,085-gene matrix, with v2.5.0 finishing 15.1 s faster (168.4 s to 153.3 s).

## Honest Limitations and Known Tradeoffs

- **Observational vs. interventional identifiability:** Observational e-BH q-values test conditional association under stated identifiability assumptions (no rotational-twin unmeasured confounders that are observationally indistinguishable from a causal graph). Supply `perturbation_key` whenever interventional data are available.
- **Perturb-seq per-target regulator ranking (`wT_AUROC`):** While v2.5.0 achieves all-time high global EPR (16.43), global AUPRC ratio (11.75), within-target EPR (19.19), and within-regulator AUROC (0.782), per-target regulator AUROC on Perturb-seq remains near chance (Frangieh 0.494 vs. best incumbent PIDC 0.529; Replogle 0.491 vs. PIDC 0.514; Papalexi 0.561 vs. GRNBoost2 0.586; BMMC 0.569 vs. PIDC 0.607; 13-dataset mean 0.685). Small per-dataset tradeoffs vs. v2.4.0 also appear on DREAM5 Net 1/3/4 EPR (-0.18 to -0.75), DREAM4 Net 3 EPR (-0.26), Papalexi EPR (13.87 to 13.72, while Papalexi AUPRC rises 11.39 to 11.58), and mean real-7 direction accuracy (0.702 to 0.699).
- **Ultra-low-UMI signed perturbation depth limits:** Poisson-binomial Channel D closes all 26/26 standard 2,000-UMI signed arm-depth nulls (0 FP, fixing v2.4.0's 8 calls on equal-depth per-cell z-score) and lifts planted CLR recall to 36/36 TP at 0 FP, but under extreme 400-UMI depth depletion (`r = 0.5` or `2.0`), errors-in-variables attenuation on the noisy row-minimum fraction increases false calls on 400-UMI CLR (48 to 234 at `r = 0.5`, 424 to 512 at `r = 2.0`), row-centered log1p (`r = 0.5`: 0 to 32; `r = 2.0`: 0 to 0), and per-cell z-score (`r = 0.5`: 0 to 68; `r = 2.0`: 1 to 0; Pearson residuals remain 0/2). Raw counts or `log1p(CP10k)` remain recommended for perturbation-mode FDR at low UMI depth.
- **Narrow confounders, sparse programs, & single-TF regulon ceiling:** On the verbatim 1-TF + k-target narrow-factor test, broad factors (>= 20% of genes) give 0 FP while narrow factors (<= 18% of genes) match v2.4.0 with 5 to 145 calls on CP10k/log1p (0 on raw counts for k >= 30). Small Gaussian modules give k = 3, 5, 8, 15 -> 2, 4, 5, 6 calls (v2.4.0: 1, 4, 5, 3; 0 for k >= 30), sparse programs give 13, 0, 0, 7 calls (identical to v2.4.0), and dense single-TF Gaussian regulons recover 8/8, 20/20, and 1/40 TP at 0 FP before dropping to 0/60 and 0/120.
- **1-million-cell wall-time vs. memory trade:** Zero-copy chunked CSR streaming and CPU-spilled Hermite-2 projection cut 1M host RAM by 7.34 GiB (15.62 to 8.28 GiB) and 1M GPU VRAM by 1.48 GiB (3.25 to 1.77 GiB) at the cost of 7% to 14% longer wall time at 10k to 250k cells and +4.8 s at 1M cells vs. v2.4.0 (159.3 to 164.1 s, still faster than v2.2.0 at every scale from 10k to 1M).
- **One remaining open sensitive constant:** Retiring both pleiotropy scaling 9.0 (v2.4.0) and the legacy 36.0 squared atlas threshold (v2.5.0, via Wick's theorem anisotropic Gaussian kurtosis) leaves 1 open constant (`ev_col_shrink_16` in `_evidence.py`, kept to preserve 0 FP on `T = 2, 3` confounders). All 6 new v2.5.0 constants were swept at 0.5x and 2.0x across all 13 open datasets and are flat (-1.35% to +0.37% mean EPR shift; 0.57% to 7.14% max single-dataset shift; <= 0.043 pp real-7 direction shift).

<details>
<summary>Observational FDR counts across all 13 open datasets and architecture overview</summary>

- **Observational e-BH calls (v2.4.0 -> v2.5.0, FDP):** DREAM5 Net 1 15 (0.133) -> 15 (0.133), *E. coli* 3 (0.667) -> 3 (0.667), NeurIPS BMMC 23 (0.913) -> 26 (0.923), Replogle 26 (0.731) -> 26 (0.808), Frangieh 7 (0.714) -> 7 (0.714), Papalexi 0 -> 0, Jackson 0 -> 0, DREAM4 Nets 1–5 0 -> 0, DREAM5 *S. cerevisiae* 0 -> 0.
- **Architecture (4 modules):** Exposure-link inversion, sign-covariant Fano-IRLS, zero-copy chunked CSR streaming, and CPU-spilled Hermite-2 projection (`_measurement.py`); non-underflowing regulator-neutral angular posterior, Wiener column specificity, Wick's theorem kurtosis, sign-covariant Box-Cox/knockout, exact medium-Gram eigensolves, GPU-FP32 Gram orthonormalization, and unified causal directionality (`_response.py`); deterministic Pearl partial-correlation e-BH and Poisson-binomial 4-channel depth-stratified perturbation e-values (`_evidence.py`); unified AnnData/NumPy/SciPy API (`api.py`).

</details>

## Citation

If you use `nomos`, please cite `CITATION.cff` in this repository.

## License

MIT License. Copyright (c) 2026 Alexander Tarashansky, OpenEvidence.
