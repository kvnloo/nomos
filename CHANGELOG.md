# Changelog

## [2.2.0] - 2026-12-25

### Summary
- **13 open GRN benchmarks:** 13 wins, 0 ties, 0 losses vs. the best finishing incumbent (improving over v2.1.3 on 11 of 13 benchmarks; Jackson yeast 3.16 to 3.00 and NeurIPS BMMC 9.60 to 9.08). Mean EPR rises +82.8% (8.79 to 16.07), mean AUPRC ratio rises +125.5% (4.97 to 11.22), mean AUROC rises +10.7 pp (0.662 to 0.768), and mean edge direction accuracy rises +13.2 pp overall (0.557 to 0.689; 7-real-dataset mean falls 0.711 to 0.596). Total 13-dataset fit time is 290.6 s vs. 198.3 s in v2.1.3 (6 faster, 7 slower) at 3.72 GiB vs. 1.95 GiB peak L4 VRAM.
- **Calibration, determinism, & recall tradeoffs:** Replaces stochastic resampling with deterministic IRLS-declosed Pearl partial-correlation e-BH FDR (no global tail saturation floor). Achieves 0 false calls across all 14 core null guards, 69 overdispersed NB / gene-shuffled / bursty nulls (v2.1.3: 673 FP across the 48 NB-grid runs), 125 broad single-factor confounders, 10 genome-wide 6-program nulls (vs. 0 to 137,486 in v2.1.3), and 3/6/12 dense-program nulls (0 to 1 on 24 programs vs. 26,408 in v2.1.3). On DREAM5 Net 1, empirical FDP drops from 0.899 (15,405 calls) to 0.133 (15 calls, 13 true) with 0 flips across 5 seeds (vs. 11,185 in v2.1.3; Papalexi 5-seed flips drop 142 to 0). Recall tradeoffs at 0 FP: disjoint-target Gaussian networks achieve 100% recall (200 to 1,500 links), while paired count networks drop to 15 to 557 (v2.1.3: 111 to 1,479 at 7 to 83 FP), overlapping signed 200-link networks recover 125 to 152 (v2.1.3: 200 at 6 to 27 FP), and large single-TF regulons lose recall starting around 4 to 10% of genes on raw counts, 12 to 18% on log1p(CP10k), and 18 to 30% on Gaussian inputs.
- **Depth-matched perturbation e-values & Norman 2019:** Uses a continuous tie-free leave-source-out depth proxy with finite-sample Hoeffding-MGF e-values conditional on matched depth strata (`E[E] <= 1` under within-bin exchangeability) and mean-delivery reliability (`rel_z`) for linear slope fusion. Achieves 0 false calls across all 31 arm-depth nulls (0.5x to 1.43x across raw, CP10k, log1p, 1e-5-jittered log1p, TPM, log1p TPM, SD-scaled, and ambient-corrected inputs; v2.1.3 made 17 to 27 FP on TPM) and all 4 large-control (> 2,000 cells) sham nulls plus the 1,990-cell boundary check. On Norman 2019 (102 singles in v2.2.0, 101 in v2.1.3; 129 held-out doubles), double-perturbation r rises from 0.792 to 0.862 (log1p, vs. 0.876 additive baseline) and 0.251 to 0.866 (matched raw-to-raw, vs. 0.909 additive). `simulate_perturbation` on a raw-count fit now outputs native raw-count units rather than log units, so raw-fit r against log1p shifts drops from 0.793 to 0.242 double (0.740 to 0.239 single); fit on log1p(CP10k) for log-space shifts. Norman L4 times are 48.8 s / 46.4 s (FDR off) and 331.6 s / 330.1 s (FDR on, calling 15,390 / 15,529 edges) vs. 25.5 s / 18.1 s in v2.1.3; 4-core CPU times are 64.0 s / 63.6 s (FDR off) and 300.1 s / 306.2 s (FDR on) vs. 43.1 s / 11.3 s and 38.1 s / 12.2 s in v2.1.3.
- **Scaling & edge-case hardening:** Large observational fits run 1.3x to 10x slower on L4: 1,000,000 x 2,000 runs in 246.2 s at 3.11 GiB VRAM and 7.28 GiB host RAM (vs. 124.6 s / 8.05 GiB RAM / 5,214 false calls in v2.1.3); 5,000 x 36,601 x 1,600 runs in 241.1 s at 10.53 GiB VRAM and 13.98 GiB host RAM (vs. 89.8 s / 14.30 GiB RAM / 1,039,694 false calls in v2.1.3). Handles CPU-resident Krylov Gram accumulation when `G_det - T_det <= N < G_det` and `N * G_det > 60M`, unifies the 96-mode Dual/Primal spike cap, preserves exact row-permutation invariance across `1,024 < N <= 4,096` (both `G <= 256` and `G > 256`), handles `dim <= 2` tiny fits cleanly, and adds `as_dataframe` to `Nomos.cell_activity`.
- **Removed and changed features vs. v2.1.3:**
  - `simulate_perturbation` removes the heuristic pairwise epistasis term (v2.1.3 published epistasis r = 0.241) and returns native input-scale units (raw counts when fit on raw counts, log scale when fit on log1p).
  - `pseudotime` and `split_key` in `Nomos.fit` are accepted for compatibility and ignored with a UserWarning (`pd.NA` in `pseudotime` raises a validation error).
  - `prior` and `prior_mask` moved later in the `Nomos.fit` signature; pass them by keyword rather than positionally.
- **Disclosed approximations & open constants:** Panels > 128 genes use a 128-mode subspace + Chebyshev bulk (<= 3.7% weight diff, 0 call flips), panels > 4,096 non-regulator genes use a 96-mode Krylov trace noise edge (0.03% to 0.6% weight diff, 0 to 1 call flip in 742), and response estimation uses 1,024 / 4,096 row-strata caps. Signed perturbation depth stratification does not cover per-row centered transforms (CLR, row-centered `log1p`, per-cell z-scoring: 7 to 2,122 FP at 0.5x, 0 to 263 at 2.0x, 0 at equal depth), and closure protection applies only to non-negative columns (dominant >= 1.3%-share knockouts give 1 to 41 bystander calls on z-scored/centered/Pearson vs. 0 on raw/`log1p(CP10k)`); pass raw counts or `log1p(CP10k)` for perturbation-mode FDR. Across 46 audited statistical constants (36 observational + 10 perturbation-depth), 44 are flat and 2 remain open canonicalization targets: pleiotropy scaling 9.0 (`_response.py:1503`) and column shrinkage 16.0 (`_evidence.py:417`).

## v2.1.3 (2026-12-20)

Bug-fix patch off v2.1.2 addressing four isolated input-handling and small-sample edge cases with bit-identical observational weights and FDR call sets wherever those paths do not fire (4 open kept-cliff rows remain in the constant audit list, unchanged from v2.1.2; zero new constants or cliffs added):

- **Object `batch_key` containing `None`/`NaN`:** `_sanitize_group_labels` safely normalizes missing values in `batch_key`, `split_key`, and `groupby` object arrays instead of raising `TypeError`.
- **Tiny control-batch false fusion:** Method-of-moments empirical-Bayes batch variance moderation (`_eb_batch_prior_dof`, uncentered log-variance ratio against pooled within-batch variance, zero hand-set prior-DOF constant) paired with exact Welch–Satterthwaite Student-t critical values (using the floored control degrees of freedom `c_dof_c`) cuts false fusion on tiny 3-cell control batches (`n_b = 3, n_p = 2`) from 2/20 to 0/20 (Gaussian) and from 2/20 to 1/20 (Poisson) while keeping small-guide ordinary-batch power intact (20/20 at 2 cells / 3 SD, 19/20 at 3 cells / 2 SD), limiting unequal-variance batch weight reduction to 0.619 -> 0.612, and matching Norman `perturbation_key + gemgroup` shift correlations to 4 decimals (0.791 / 0.799 / 0.241).
- **Tiny-DOF batch strata (`N - D <= 2`):** Exact fixed-effects residual degrees of freedom `n_eff = max(N - n_batches, 1)` in Lava and global ridge, exact FWL residual DOF `n_eff_pert = n_eff_global - r_w` in unmasked and `prior_mask` perturbation ridge, and the exact Golub–Heath–Wahba GCV feasibility domain (`df_eff < n_eff`) with sentinel-safe parabolic refinement eliminate blow-ups across 10 fresh seeds (`N - D = 1`: 10-seed max `|W|` 6,034.9 -> 0.048, masked 41,270.9 -> 0.049, unmasked `|W_pert|` 55.0 -> 0.257, masked 54.9 -> 2.49; `N - D = 2`: unmasked max `|W|` 46.1 -> 0.235, masked max `|W|` 1.46 -> 0.303, unmasked `|W_pert|` 56.2 -> 0.041, masked 121.3 -> 0.062). On normal multi-batch datasets (`Norman` `gemgroup`, `BMMC` 13 batches), weights shift by at most 8.6 × 10⁻⁵ / 1.4 × 10⁻⁵ with 100% identical FDR call sets (`+0/-0`).
- **Zero-column `(N, 0)` input:** Returns an empty `(0, 0)` zero-edge `GRNResult` with a `UserWarning` for both `tf_names=None` and `tf_names=[]`, and confirms clean passthrough of `AnnData` objects carrying empty `(N, 0)` `obsm` latents.
- Added 4 permanent regression tests (`51/51` passing with `-W error::RuntimeWarning`), each verified to fail on v2.1.2.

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
