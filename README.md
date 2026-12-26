# nomos (v2.4.0)

[![Paper PDF (v2.1 manuscript)](https://img.shields.io/badge/Paper-PDF%20(v2.1)-b31b1b.svg)](https://github.com/openevidence/nomos/blob/main/paper/NOMOS.pdf)

**Zero-tuning gene regulatory network inference at atlas scale.**

https://github.com/user-attachments/assets/660e1f7b-fced-461d-8e43-ec10849a3294

*nomos — Which gene would you follow? (4:50 explainer; [full 1080p60 master MP4](https://github.com/openevidence/nomos/releases/download/v1.3.0/NOMOS_explainer_1080p60.mp4)).*

`nomos` infers directed, signed transcription-factor-to-target networks from single-cell, Perturb-seq, bulk RNA-seq, or microarray expression matrices with deterministic e-value FDR control. Observational e-BH q-values test conditional association under standard identifiability assumptions (absent rotational-twin unmeasured confounders), while supplying `perturbation_key` adds interventional depth-stratified evidence.

![nomos v2.4.0 Benchmark Plate](https://raw.githubusercontent.com/openevidence/nomos/main/figures/fig1_nomos_benchmark_plate.png)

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

## What Is New in v2.4.0

- **Real-dataset edge directionality (+10.6 pp over v2.2.0, zero below-chance inversions):** Replaces noisy high-order directionality weights with a unified scale-invariant asymmetry law combining knockout depletion, FWL innovation negentropy, EIV ratio, and LAVA asymmetry. Real-dataset mean direction accuracy recovers from 0.596 in v2.2.0 (where 3 real datasets fell below 0.50: *E. coli* 0.443, *S. cerevisiae* 0.415, NeurIPS BMMC 0.499) to 0.702 in v2.4.0 (0 datasets below 0.50; minimum 0.541), recovering nearly all of v2.2.0's drop from v2.1.3 (0.711), while all-13 mean direction accuracy rises from 0.689 to 0.741.
- **Stronger multi-lineage scRNA-seq ranking & EIV-neutral angular scores:** Eliminates an inverse-reliability rank-inversion bug in `_predict_angular` and replaces Schur-CATE lineage erasure during multi-lineage ranking with quadratic-peak/linear-body LAVA and log-rate fusion (while keeping Schur-CATE active for confounder-calibrated FDR). NeurIPS 2021 BMMC jumps from 2.58 to 3.18 AUPRC ratio (+23.2%), 0.627 to 0.684 AUROC (+5.7 pp), 0.551 to 0.572 within-target AUROC, 2.34 to 2.89 within-target EPR (+23.6%), and 0.606 to 0.652 within-regulator AUROC (+4.6 pp), trading for a lower BMMC within-regulator EPR (7.37 to 5.24).
- **1.97x faster Open-13 & 2.24x lower GPU VRAM:** Single-dtype GPU streaming, exact Pass-2 algebraic identities, exact float64 spectral PCG for the nonlinear Hill kernel, and compact tiling cut 13-dataset fit wall time from 290.6 s to 147.8 s (11 of 13 faster) and peak GPU VRAM from 3.72 GiB to 1.66 GiB (2.24x lower in full harness; 1.74 GiB or 2.14x lower in isolated 13-dataset peak).
- **Channel D row-minimum depth stratification:** Adds a fourth signed depth channel (row-minimum tie-fraction cloglog) cutting arm-shifted (0.5x and 2.0x) CLR, row-centered log1p, and per-cell z-scored false calls at 2,000 UMI from 3,835 total FP across 12 configs in v2.2.0 to 0/12 FP in v2.4.0, while lifting planted CLR recall to 35/36 TP at 0 FP (vs. 36 TP / 56 FP in v2.2.0).
- **Analytical retirement of pleiotropy cliff:** Retires the open pleiotropy constant 9.0 via the exact Haar fourth-moment expectation `(d + 2) / (3 * d)`, leaving 1 open sensitive constant (`ev_col_shrink_16`, retained to keep 0 FP on small-regulator confounders).

## 13 Open Benchmarks (Identical Single-GPU Harness)

Evaluated on one NVIDIA L4 GPU across all 13 open datasets against eight incumbents (GENIE3, GRNBoost2, PORTIA, PIDC, Pearson, Spearman, ppcor, CellOracle ridge) with identical gene/TF subsets and zero dataset tuning.

| Benchmark | Best Incumbent (EPR) | v2.2.0 EPR | v2.4.0 EPR | v2.2.0 APR | v2.4.0 APR | v2.2.0 AUROC | v2.4.0 AUROC | v2.2.0 DirAcc | v2.4.0 DirAcc | v2.2.0 Wall | v2.4.0 Wall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DREAM4 Net 1 | Pearson (13.10) | 16.94 | **17.26** | 12.22 | **12.03** | 0.806 | **0.787** | 0.790 | **0.741** | 5.8 s | **1.9 s** |
| DREAM4 Net 2 | Pearson (9.58) | 12.93 | **13.09** | 10.40 | **10.38** | 0.827 | **0.817** | 0.864 | **0.847** | 0.5 s | **0.4 s** |
| DREAM4 Net 3 | GENIE3 (16.14) | 19.27 | **19.27** | 14.68 | **14.78** | 0.801 | **0.799** | 0.725 | **0.751** | 0.4 s | **0.4 s** |
| DREAM4 Net 4 | PORTIA (15.34) | 16.90 | **16.68** | 12.31 | **12.35** | 0.826 | **0.826** | 0.808 | **0.798** | 0.4 s | **0.4 s** |
| DREAM4 Net 5 | GENIE3 (15.15) | 18.34 | **19.14** | 14.82 | **14.86** | 0.828 | **0.830** | 0.857 | **0.857** | 0.4 s | **0.4 s** |
| DREAM5 Net 1 (in silico) | PORTIA (27.95) | 28.57 | **28.66** | 26.30 | **26.51** | 0.823 | **0.825** | 0.748 | **0.724** | 6.2 s | **3.3 s** |
| DREAM5 Net 3 (E. coli) | PORTIA (14.06) | 15.34 | **15.27** | 9.89 | **9.98** | 0.647 | **0.652** | 0.443 | **0.591** | 12.0 s | **4.6 s** |
| DREAM5 Net 4 (S. cerevisiae) | PORTIA (3.69) | 3.88 | **3.88** | 1.62 | **1.64** | 0.562 | **0.565** | 0.415 | **0.545** | 10.4 s | **4.2 s** |
| Frangieh 2021 (melanoma CITE) | CellOracleRidge (16.65) | 42.71 | **41.26** | 23.76 | **19.98** | 0.947 | **0.941** | 0.816 | **0.816** | 13.9 s | **9.1 s** |
| Jackson 2020 (yeast scRNA) | CellOracleRidge (2.28) | 3.00 | **3.00** | 1.42 | **1.41** | 0.547 | **0.546** | 0.667 | **0.833** | 33.4 s | **28.8 s** |
| NeurIPS 2021 (BMMC) | ppcor (6.80) | 9.08 | **9.00** | 2.58 | **3.18** | 0.627 | **0.684** | 0.499 | **0.541** | 109.2 s | **39.8 s** |
| Papalexi 2021 (THP-1 ECCITE) | Pearson (8.53) | 12.17 | **13.87** | 10.40 | **11.39** | 0.934 | **0.940** | 0.556 | **0.778** | 4.7 s | **4.9 s** |
| Replogle 2022 (K562 Perturb-seq) | Pearson (5.19) | 9.84 | **10.06** | 5.42 | **5.61** | 0.811 | **0.797** | 0.776 | **0.809** | 93.3 s | **49.5 s** |
| **13-Dataset Mean / Total** | 11.88 | 16.07 | **16.19** | 11.22 | **11.08** | 0.768 | **0.770** | 0.689 | **0.741** | 290.6 s | **147.8 s** |

Against the best finishing incumbent per dataset, v2.4.0 records 13 wins, 0 ties, and 0 losses on EPR (+4.31 mean delta; mean EPR is level vs. v2.2.0 at 16.07 to 16.19, +0.11, 95% CI -0.2 to +0.5) and improves from 9/2/2 to 11 wins, 0 ties, and 2 losses on AUPRC ratio. Mean within-target EPR rises from 18.82 to 18.94 and mean within-regulator AUROC rises from 0.774 to 0.778.

## Calibration, Stability, and Atlas Scaling

![nomos v2.4.0 Calibration and Scaling Plate](https://raw.githubusercontent.com/openevidence/nomos/main/figures/fig2_nomos_scaling_calibration.png)

- **Zero false calls across all 17 core null guards:** 0 FP across 10x depth ramps and 50/50 3x arm thinning (raw counts, `normalize_total+log1p`, binary 0/1), equal-depth simplex-closure nulls, frozen Norman 11,855 DP-Poisson controls (3 seeds), role-swap nulls in both orders, 4k/10k/20k negative-binomial ladders, and wide 36,601-gene counts.
- **Exact determinism & permutation stability:** 0 flips across 5 random seeds and 0 flips under row or column shuffles on both Papalexi and DREAM5 Net 1 (15 calls, 13 true, FDP 0.133).
- **Paired confounder, recall, & signed depth parity:** On the exact verbatim v2.2.0 confounder and null scripts, v2.4.0 matches v2.2.0 with 0/69 FP across overdispersed NB / gene-shuffled / bursty nulls, 0/125 FP across broad single-factor confounders (raw, CP10k, log1p, Gaussian, binary, small-G), 0/9 FP across dense K = 3, 6, 12 shared programs (`[1, 1, 0]` at K = 24, bit-for-bit identical), and 8/8 TP (0 FP) across 20% UMI closure. On newly simulated paired same-matrix recall networks (distinct draws from the earlier v2.2.0 release notes), v2.4.0 matches v2.2.0 on all 11 UMI depths (300 to 50,000 UMI: 8/8 TP, 0 FP), overlapping 200-link networks (`194, 191, 182` & `200` TP, 0 FP), and disjoint count networks (`524 -> 525` TP, 0 FP on 100x2000 k=8). All 87 unit and regression tests pass.
- **Paired same-matrix 1-million-cell & whole-transcriptome scaling (NVIDIA L4 GPU, fresh subprocesses, identical matrices):**

| Scale Point (Paired Same Matrix) | v2.2.0 Wall (s) | v2.4.0 Wall (s) | v2.2.0 / v2.4.0 VRAM (GiB) | v2.2.0 / v2.4.0 Host RAM (GiB) | v2.4.0 Null Calls |
|---|---:|---:|---:|---:|---:|
| N = 10k x 2,000 (150 TFs, K=6, 12.3% dens) | 10.4 | **8.3** | 3.06 / **0.65** | 4.97 / **4.78** | 0 |
| N = 50k x 2,000 (150 TFs, K=6, 12.3% dens) | 21.4 | **14.8** | 3.06 / **0.78** | 5.52 / **5.36** | 0 |
| N = 250k x 2,000 (150 TFs, K=6, 12.3% dens) | 66.6 | **45.3** | 3.05 / **1.00** | 5.98 / 7.19 | 0 |
| N = 1,000k x 2,000 (150 TFs, K=6, 12.3% dens) | 238.5 | **156.9** | 3.11 / 3.25 | 8.61 / 15.62 | 0 |
| N = 5k x 36,601 (1,600 TFs, 37.4% dens, log1p) | 243.7 | **227.6** | 10.52 / **10.48** | 12.24 / 12.57 | 0 |
| N = 10k x 20,000 (1,600 TFs, 43.1% dens, raw) | 281.7 | **277.2** | 7.22 / 8.28 | 9.50 / 9.65 | 0 |

## Norman 2019 Perturbation Prediction (Paired Same-Matrix Comparison)

Evaluated apples-to-apples on the identical Norman et al. (2019) CRISPRa K562 matrix (11,855 control cells, 102 single perturbations, 129 held-out double perturbations, top 2,085 variable genes + perturbed TFs) in the same NVIDIA L4 container (1.26x to 1.79x faster across 3 of 4 settings; unchanged with `compute_fdr=True`):

| Setting | v2.2.0 Single r | v2.4.0 Single r | v2.2.0 Held-Out Double r | v2.4.0 Held-Out Double r | v2.2.0 Wall (s) | v2.4.0 Wall (s) |
|---|---:|---:|---:|---:|---:|---:|
| Controls only, log1p(CP10k) | 0.196 | **0.196** | 0.239 | **0.239** | 6.0 | **4.2** |
| Controls + singles, log1p(CP10k), FDR off | 0.921 | **0.921** | 0.803 | **0.803** | 9.3 | **7.4** |
| Controls + singles, raw-to-raw, FDR off | 0.904 | **0.904** | 0.789 | **0.789** | 16.1 | **9.0** |
| Controls + singles, log1p(CP10k), FDR on | 0.921 | **0.921** | 0.803 | **0.803** | 168.4 | 168.5 |

With `compute_fdr=True`, both v2.2.0 and v2.4.0 call the exact same 12,106 edges on this 2,085-gene matrix.

## Honest Limitations and Known Tradeoffs

- **Observational vs. interventional identifiability:** Observational e-BH q-values test conditional association under stated identifiability assumptions (no rotational-twin unmeasured confounders that are observationally indistinguishable from a causal graph). Supply `perturbation_key` whenever interventional data are available.
- **Perturb-seq AUPRC, within-target, & BMMC within-regulator tradeoffs:** Removing the inverse-reliability floor in `_predict_angular` cures a -1.000 inverse-`e_tf` ranking bug and lifts NeurIPS BMMC (+23.2% APR, +5.7 pp AUROC, +23.6% within-target EPR, +4.6 pp within-regulator AUROC) and Papalexi (+14.0% EPR), while slightly trimming Frangieh APR (23.76 to 19.98, still ahead of best incumbent PIDC 7.20), Replogle AUROC (0.811 to 0.797), BMMC within-regulator EPR (7.37 to 5.24), and open Perturb-seq within-target AUROC (Frangieh 0.553 to 0.505, Papalexi 0.598 to 0.544, Replogle 0.503 to 0.497).
- **Host RAM and wide-panel VRAM tradeoffs at extreme scale:** While Open-13 GPU VRAM drops 2.24x (3.72 to 1.66 GiB) and 10k to 250k cells use 3.1x to 4.7x less VRAM (0.65 to 1.00 GiB), pre-filtering CSR copies raises host RAM at 1,000,000 cells (245M nonzeros: 8.61 to 15.62 GiB) and GPU VRAM slightly at 1M (3.11 to 3.25 GiB) and dense 10k x 20k (7.22 to 8.28 GiB) in exchange for 1.52x faster 1M runtime (238.5 to 156.9 s).
- **Narrow confounders, sparse programs, & single-TF regulon ceiling (exact v2.2.0 parity):** On the verbatim 1-TF + k-target narrow-factor test, broad factors (>= 20% of genes) give 0 FP while narrow factors (<= 18% of genes) match v2.2.0 with 5 to 145 calls on CP10k/log1p (0 on raw counts for k >= 30; small Gaussian modules k = 3, 5, 8, 15 give 1, 4, 5, 3 calls and 0 for k >= 30). Sparse programs (10% and 30% density) give 13, 0, 0, 7 calls vs. 13, 0, 0, 5 in v2.2.0, and dense single-TF Gaussian regulons recover 8/8 and 20/20 TP at 0 FP before dropping to 0/40, 0/60, 0/120 (identical to v2.2.0).
- **Signed perturbation depth limits:** Channel D cuts all 12 arm-shifted (0.5x and 2.0x) 2,000-UMI CLR, row-centered log1p, and per-cell z-score nulls from 3,835 FP to 0 FP (and 35/36 TP at 0 FP on planted CLR), but leaves 8 calls on equal-depth (`r = 1.0`) per-cell z-scored 400g controls (v2.2.0: 0) and 48 calls on ultra-low-UMI (400 UMI) CLR at 0.5x thinning (v2.2.0: 91). Raw counts or `log1p(CP10k)` remain recommended for perturbation-mode FDR.
- **Global sign-negation asymmetry on non-negative data:** Because Box-Cox and knockout-depletion operators treat low expression (zero) as knocked-out, globally negating a non-negative microarray matrix (`-X` on DREAM4 Net 1) changes weights (`max |W(-X) - W(X)| = 9.91`; centered Gaussian `2.10`).
- **One remaining open sensitive constant:** Retiring pleiotropy scaling 9.0 analytically via the Haar fourth-moment `(d + 2) / (3 * d)` leaves 1 open constant (`ev_col_shrink_16` in `_evidence.py`, kept to preserve 0 FP on `T = 2, 3` confounders). All 5 new v2.4.0 constants were swept at 0.5x and 2.0x across all 13 open datasets and are flat (0.04% to 1.47% mean EPR shift; 0.58% to 5.26% max single-dataset shift).

<details>
<summary>Observational FDR counts across all 13 open datasets and architecture overview</summary>

- **Observational e-BH calls (v2.2.0 -> v2.4.0, FDP):** DREAM5 Net 1 15 (0.133) -> 15 (0.133), *E. coli* 3 (0.667) -> 3 (0.667), NeurIPS BMMC 26 (0.923) -> 23 (0.913), Replogle 26 (0.808) -> 26 (0.731), Frangieh 7 (0.714) -> 7 (0.714), Papalexi 0 -> 0, Jackson 0 -> 0, DREAM4 Nets 1–5 0 -> 0, DREAM5 *S. cerevisiae* 0 -> 0.
- **Architecture (4 modules):** Exposure-link inversion, permutation-invariant quantile strata, and bounded-VRAM GPU CSR streaming (`_measurement.py`); EIV-neutral angular posterior, unified causal directionality, LAVA/multi-lineage fusion, and spectral PCG Hill-epistasis solver (`_response.py`); deterministic Pearl partial-correlation e-BH and 4-channel depth-stratified perturbation e-values (`_evidence.py`); unified AnnData/NumPy/SciPy API (`api.py`).

</details>

## Citation

If you use `nomos`, please cite `CITATION.cff` in this repository.

## License

MIT License. Copyright (c) 2026 Alexander Tarashansky, OpenEvidence.
