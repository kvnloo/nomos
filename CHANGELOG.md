# Changelog

## v2.1.2 (2026-12-19)

- Replaced the 5-cell minimum perturbation cutoff in `perturbation_key` fusion with the 2-cell sample-variance minimum and Bessel-corrected perturbed variance floored by the control variance across all guide sizes.
- Reduced false interventional fusion on real Norman 2019 control-cell null guides from 50.2% / 34.9% / 14.8% (at 5 / 10 / 50 cells) to 0.10% / 0.00% / 0.00%, lifting held-out 50-cell Norman shift prediction (r = 0.249 vs 0.135 unstratified; 0.143 vs 0.076 stratified) while keeping all observational benchmarks bit-identical.
- Updated Norman 2019 `perturbation_key` + `batch_key="gemgroup"` (62 singles, held-out 74 doubles) to single +0.791, double +0.799, epistasis +0.241 (v2.1.1: +0.796 / +0.802 / +0.239).

## v2.1.1 (2026-12-17)

- Fixed `batch_key`/`donor_key` consistency in exposure shrinkage, Pass-3 cyclic flow, epistasis cloud, and single-batch Mirror e-BH (#3, @birnayt).
- Applied `prior_mask` inside `groupby` and manifold `state_weights` regressions (#4, @Ruheng-W).

## v2.1.0

All v2.1.0 numbers come from one frozen-code run of `nomos` v2.1.0 with no tuning changes across all 30 datasets (code fingerprint b882c6cef49bffa1, the first 16 hex characters of SHA-256 over the sorted `src/nomos/*.py` files).

**Accuracy**

- Norman 2019 (observational): EPR / AUPRC ratio 10.80 / 6.97, direction accuracy 0.85 (up from 0.81 in v2.0.0), sign accuracy 0.633.
- Norman 2019 observational shift correlations: single +0.139, double +0.218, non-additive epistasis +0.104 (up from +0.116 / +0.190 / +0.099).
- Norman 2019 with `perturbation_key` and `batch_key="gemgroup"`: single +0.796, double +0.802, epistasis +0.239 (v2.0.0: +0.752 / +0.772 / +0.240).
- Synthetic `stress_epistasis_and_or`: epistasis r +0.267, up 41% from +0.189 (vs CellOracleRidge +0.114 and Lasso +0.109); PartialCorr leads linear single/double on this system at +0.811 / +0.826.

**Calibration**

- Unshuffled Norman: 462 real calls with PPV 0.297 (v2.0.0: 951 calls, PPV 0.212); both Norman shuffles still give 0 / 68,758 false calls.
- Single-seed spot check (seed=100, 100% recall): `skewed_gamma_unconf_32k` FDP 0.0506; `cont_strong_hidden_30k` FDP 0.0506 (down from 0.0625); `shallow_strong_hidden_30k` FDP 0.1211 (down from 0.1412).
- `stress_confounded_master` (80% dense hidden confounding, 4k cells): FDP 0.472, recall 0.422 (v2.0.0: 0.432).

**Scale**

- 500k cells × 35,000 genes × 1,600 TFs (686M nonzeros, `compute_fdr=True`): 391.0 s, 12.35 GB peak VRAM, 17.58 GB peak RAM (v2.0.0: 439.7 s, 8.46 GB VRAM).

## v2.0.0

- Removed the O(G²) VRAM wall, the LAPACK 32-bit index wall at n ≥ 32,766, the O(T⁴) leave-self-out ridge bottleneck, the per-gene Python copula loop, and the `pseudotime` O(N²) memory wall.
- Matrix-free randomized-subspace spectral thresholding above 2,048 genes (correlation 0.99998 between unpadded and 2,049-gene padded Norman).
- Multi-seed CATE-RR FDP suite (45 runs, α = 0.05, 100% recall) and the `log1p(CP10K)` robustness check (+17.8 pp on Norman, +15.0 pp on Adamson pooled AUROC vs plain Spearman).
