# nomos (v2.1.3)

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/nomos/blob/main/paper/NOMOS.pdf)

**Zero-tuning causal gene regulatory network (GRN) inference, context-aware regulons, and nonlinear in-silico perturbation at human-atlas scale.**

https://github.com/user-attachments/assets/660e1f7b-fced-461d-8e43-ec10849a3294

*nomos — Which gene would you follow? (4:50 explainer; [full 1080p60 master MP4](https://github.com/openevidence/nomos/releases/download/v1.3.0/NOMOS_explainer_1080p60.mp4)).*

`nomos` reconstructs directed transcription factor (TF) → target networks from single-cell transcriptomes with zero dataset-specific tuning knobs. One streaming estimator runs at every scale, up to 500,000 cells × 35,000 genes × 1,600 human TFs in 12.35 GB of GPU memory.

Unlike correlational tree regressions (GRNBoost2, GENIE3) or cluster-wise linear regressions (CellOracle), `nomos` removes hidden confounders and donor effects, controls false discoveries, and simulates knockdowns and activations.


## Known issues (2.1.3)

- **Significant edge set changes with the random seed:** While point-estimate weights `W` are nearly deterministic (max `|W_s - W_42|` <= 1.41e-7 on Papalexi 400-gene counts), split-half Mirror e-BH `q <= 0.05` call sets swing sharply with the seed. On Papalexi 400-gene real counts across 5 seeds (0, 1, 2, 7, 42), the number of called edges is **0, 38, 30, 28, and 26** (lowest Jaccard overlap **0.000** vs. seed 42; 1 − Jaccard 30.3%–100.0%). On full Papalexi (1,761 genes, seeds 42/43/44), calls are 89, 139, and 176; on DREAM5 Net 1 (seeds 42/43/44), 17,475, 13,798, and 14,202 (range 3,677).
- **Significant edge set changes with cell (row) order:** Column shuffles are exact (0 of 10,450 flips, max `|dW|` = 0.0), and row shuffles keep `W` within 2.03e-7 on Papalexi counts, but row shuffles flip **17, 15, and 9 of 10,450** FDR calls across 3 seeds (Jaccard overlap **0.5278, 0.5833, and 0.7097** — a 29.0%–47.2% overlap drop).
- **Depth-preserving null leaks at full scale:** On 6,000-cell subsets, depth-preserving Poisson(`L_i * p_g`) nulls give **0, 0, 0** false edges (across Norman 50 perturbed TFs, Papalexi, Jackson yeast, and BMMC). At full scale with hyper-abundant genes included as TFs, it leaks **67, 27, and 0 of 65,940** false edges on full 11,855-cell Norman (top 60 expressed genes) and **45 of 124,950** false edges on 20,000-cell BMMC (2,500 genes, streaming + matrix-free path; 39.8% rank-1 singular-value share in `W`). A wide sparse random count matrix (1,000 × 36,601 × 100 TFs, density 0.05) yields 24 of 3,660,000 false calls.
- **Fixed in v2.1.3 (formerly known in 2.1.2):** Passing `None` in an object `batch_key` no longer raises `TypeError`; tiny-DOF strata (`N - D <= 2`) stay bounded across 10 seeds (10-seed max `|W|` = 0.048 at `N - D = 1`, 0.235 unmasked / 0.303 masked at `N - D = 2`; `W_pert` <= 0.26 unmasked, <= 2.49 masked via exact `N - n_batches` and FWL residual DOF); empirical-Bayes batch variance moderation with Welch–Satterthwaite critical values cuts tiny 3-cell control-batch false fusion (0/20 Gaussian, 1/20 Poisson; slight unequal-variance batch attenuation 0.619 -> 0.612); zero-column `(N, 0)` matrices return an empty zero-edge result with a warning.
- **FDR inflation and inverted direction on bulk microarray / DREAM:** On DREAM5 Net 1 (complete in-silico ground truth, 4,012 positives of 278,392), v2.1.2 calls 17,475 edges at `q <= 0.05`, of which 15,901 are outside the gold standard (**FDP 0.910**, PPV 0.090). On the 5 DREAM4 networks, edge direction accuracy is worse than chance (**0.285 to 0.386, mean 0.329**).

## Highlights

- **#1 on all three real CRISPR Perturb-seq screens** (Norman 2019, Adamson 2016, held-out Replogle 2022) in both EPR and AUPRC ratio: 2.8×–5.2× GRNBoost2 and 2.0×–3.3× PIDC in EPR.
- **Best in-silico perturbation prediction** on real Norman 2019 single, double and non-additive epistatic shifts.
- **0 false calls** on the 5 named internal null suites and 6,000-cell depth-preserving Poisson subsets (for full-scale leaks and seed/row variance in FDR calls, see Known issues).
- **Human-atlas scale:** a full transcriptome (500k cells × 35,000 genes × 1,600 TFs) runs in 391.0 s on one H100 and fits a 16 GB GPU.

## How it works

1. **Count-aware input.** A smooth detector blends exposure normalization for raw counts with a Gaussian copula for continuous inputs, so raw counts, `log1p`, fractional counts and backed `h5ad` all work.
2. **Confounder removal.** One Gavish–Donoho spectral threshold strips shared latent factors at any gene count. `batch_key` / `donor_key` remove measured donor effects using exact `N - n_batches` residual degrees of freedom.
3. **Leave-self-out ridge.** Closed-form TF → target regression, with an optional hard `prior_mask` enforced inside the regression.
4. **Direction.** A contractive cyclic flow, plus optional `pseudotime` velocity, orients edges (strong on single-cell Perturb-seq screens; worse than chance on DREAM4 bulk microarray networks — see Known issues).
5. **FDR control.** Split-half Mirror e-BH statistics, optionally reweighted by a soft `prior`.
6. **Perturbation.** Exact steady-state knockdowns and activations, pairwise epistasis, and optional fusion of real CRISPR data via `perturbation_key`.

## What's new in v2.1.3

- **Contained bug-fix patch:** safely handles `None` in object `batch_key`/`split_key`/`groupby`, uses empirical-Bayes batch variance moderation with exact Welch–Satterthwaite critical values inside perturbation fusion (0/20 Gaussian and 1/20 Poisson false fusions at 3 control cells, keeping small-guide ordinary-batch power intact), enforces exact `N - n_batches` and FWL residual degrees of freedom for tiny-DOF strata (10-seed max `|W|` = 0.048 at `N - D = 1`, 0.235 unmasked / 0.303 masked at `N - D = 2`), and returns a clean empty zero-edge result with a warning on `(N, 0)` matrices. Observational weights and FDR calls are bit-identical to v2.1.2 wherever those paths do not fire. Details in [CHANGELOG.md](CHANGELOG.md).

### Earlier in v2.1.2

- **Perturbation-fusion calibration:** replacing the 5-cell guide cutoff with a 2-cell minimum and control-variance-floored Bessel standard errors cuts false fusion on real Norman control-cell null guides from 50.2% / 34.9% / 14.8% (at 5 / 10 / 50 cells) to 0.10% / 0.00% / 0.00% and lifts held-out 50-cell Norman shift prediction (r = 0.249 vs 0.135). Details in [CHANGELOG.md](CHANGELOG.md).

### Earlier in v2.1.0

- Norman 2019 direction accuracy rises from 0.81 to 0.85.
- Observational Norman shift correlations rise to +0.139 single, +0.218 double and +0.104 epistasis (from +0.116 / +0.190 / +0.099).
- Synthetic epistasis correlation rises from +0.189 to +0.267.
- Full-transcriptome run: 391.0 s (from 439.7 s), using 12.35 GB VRAM (from 8.46 GB).
- Real-call precision on unshuffled Norman rises from 0.212 to 0.297. Details in [CHANGELOG.md](CHANGELOG.md).

## Installation

```bash
pip install nomos-grn
```

## Quickstart

```python
import anndata as ad
import nomos

adata = ad.read_h5ad("my_atlas.h5ad")  # raw counts, log1p, fractional counts, or backed='r'
model = nomos.Nomos(device="auto")      # auto-selects CUDA GPU or CPU

# Fit global GRN + donor/batch adjustment + cell-type regulons + chromatin prior mask + Mirror e-BH
res = model.fit(
    adata,
    tf_names=my_tf_list,                # list of TF gene names (or integer indices)
    batch_key="donor_id",               # exact within-donor rank-D Gram downdate + donor-grouped CV splits
    groupby="cell_type",                # cell-type-specific regulons (TF->TF edges preserved)
    prior=chromatin_scores_df,          # optional DataFrame/ndarray soft prior (scale-invariant)
    prior_mask=chromatin_mask_df,       # optional DataFrame/ndarray hard candidate edge mask
    pseudotime="dpt_pseudotime",        # optional streaming sparse-operator trajectory velocity
    perturbation_key="guide_target",    # optional CRISPRi/CRISPRa interventional contrast fusion
    control_label="non-targeting",
    compute_fdr=True,
    fdr_alpha=0.05,
)

# Vectorized FDR-controlled regulon table
edges = res.regulons(fdr=0.05, top_k=2000)

# Cell-type-specific Jacobian and GPU-accelerated per-cell TF activity scores
tcell_grn = res.cell_state_regulons("T_cell")
activities = model.cell_activity(adata)

# Exact clamped steady-state single or combinatorial in-silico perturbation (with Sym^2 epistasis)
shift = model.simulate_perturbation({"CEBPE": 2.0, "KLF1": 2.0})
tcell_ko = model.simulate_perturbation({"GATA3": -2.0}, state="T_cell")
```

On CPU-only servers, set `OMP_NUM_THREADS` explicitly (for example 4 to 16) to avoid thread oversubscription.

## Benchmarks

### Independent 13-Dataset Open Benchmark (v2.1.2, Audited; verified identical in v2.1.3)

On 13 untouched primary open datasets (8 DREAM4/DREAM5 continuous/microarray networks + 5 real single-cell and Perturb-seq screens; `nomos-grn==2.1.2` from PyPI, H100 CUDA, open-source incumbents only; `rel_tol = 2%`, `abs_tol = 0.01`). Across all 17 runs (incl. 3 quarantined stubs and 1 dev-sanity check), `nomos` had **0 timeouts** (max 80.7 s on Replogle K562 essential; 26.3 s on 69,249-cell NeurIPS BMMC), while CPU incumbents recorded **14 timeouts** (`GENIE3`: 7 at 600 s, `PORTIA`: 5 at 300 s, `GRNBoost2`: 2 at 1,200 s). Large-dataset rankings are therefore strictly *among incumbents that finished*:

- **Wins — Large single-cell & Perturb-seq screens (first among finishers):** #1 in EPR on Frangieh melanoma IFN-γ Perturb-CITE-seq (EPR 18.82, AUPRC ratio 9.78, AUROC 0.862, dir 0.868; `PORTIA` & `GENIE3` timed out), Replogle K562 essential (6.05 / 3.16 / 0.708 / 0.778; `PORTIA`, `GRNBoost2`, `GENIE3` timed out), NeurIPS 2021 multi-donor BMMC vs. CollecTRI (9.55 / 3.06; `PORTIA`, `GRNBoost2`, `GENIE3` timed out), and Jackson 2020 yeast scRNA-seq (EPR 3.16 vs. `CellOracleRidge` 2.28; `PORTIA` & `GENIE3` timed out); on Papalexi THP-1 ECCITE-seq, #1 on AUPRC ratio/AUROC/dir (5.37 / 0.808 / 0.889; 3rd on EPR 8.06 vs. Pearson 8.53, Spearman 8.37).
- **Overall vs. best finishing incumbent across all 13 datasets:** behind on most — **EPR 4W/0T/9L**, **AUPRC ratio 4W/0T/9L**, **AUROC 3W/1T/9L**, and **direction accuracy 5W/0T/8L** (against directed incumbents `PORTIA`, `CellOracleRidge`, `GRNBoost2`, `GENIE3`).
- **Losses — All 8 DREAM4 and DREAM5 continuous/microarray networks:** Behind `PORTIA` on **all 8 of 8** (`0W/0T/8L` across DREAM4 1–5 and DREAM5 Net 1/3/4 on EPR: 12.80 vs. 27.95, 10.20 vs. 14.06, 2.72 vs. 3.69, plus AUPRC ratio and AUROC), and `0W/0T/5L` on DREAM4 vs. `GENIE3`, `GRNBoost2`, `ppcor`, Pearson, and Spearman, with edge direction worse than chance on DREAM4 (0.285–0.386, mean 0.329).
- **Clean nulls:** 3-size constant-density structureless ladder (4k×2k, 10k×2.5k, 20k×2.5k Gaussian, NB counts, and `log1p`) all passed 0/N.

---


All v2.1.0 numbers come from one frozen-code run with no tuning changes across all 30 datasets. Rows marked v2.0.0 are carried over from the previous release run.

![nomos benchmark comparison plate](figures/fig1_nomos_benchmark_plate.png)

*The plate shows the v2.0.0 baseline comparison; tables below are v2.1.0.*

### Real CRISPR Perturb-seq screens

Networks are inferred from unperturbed control cells only, then scored against measured Perturb-seq targets. Values are EPR / AUPRC ratio.

| Screen | **nomos** | Runner-up | PIDC | GRNBoost2 |
|---|---:|---:|---:|---:|
| Norman 2019, K562 CRISPRa (11,835 controls, 62 regulators) | **10.80 / 6.97** | CellOracleRidge 9.39 / 5.87 | 3.36 / 1.95 | 2.63 / 1.32 |
| Adamson 2016, K562 CRISPRi (7,293 controls, 58 regulators) | **8.21 / 5.70** | Pearson 7.48 / 4.45 | 2.49 / 1.78 | 1.57 / 1.13 |
| Replogle 2022, RPE1 CRISPRi, held out (11,485 controls, 43 regulators) | **3.51 / 2.60** | CellOracleRidge 3.25 / 2.32 | 1.83 / 1.54 | 1.29 / 0.97 |

### In-silico perturbation (Norman 2019)

| Setting | Single r | Double r | Epistasis r |
|---|---:|---:|---:|
| **nomos**, controls only (62 singles, 74 doubles) | **+0.139** | **+0.218** | **+0.104** |
| CellOracleRidge, controls only | +0.087 | +0.155 | +0.090 |
| Lasso, controls only | +0.077 | +0.151 | +0.094 |
| **nomos** + measured singles via `perturbation_key` (held-out 74 doubles) | +0.791 | +0.799 | +0.241 |

### 21 development and 9 held-out datasets (EPR / AUPRC ratio)

| Method | Stress (4) | BEELINE Syn (5) | BEELINE Cur (6) | BEELINE Real (4) | Perturb-seq dev (2) | Traj. DirAcc (15) | Held-out dyn-BFC | Held-out Replogle |
|---|---|---|---|---|---|---|---|---|
| **nomos (obs-only)** | **4.54 / 4.83** | 3.16 / 3.18 | 1.52 / 1.70 | 1.14 / 1.04 | **9.50 / 6.33** | 0.430 | 2.40 / 2.52 | **3.51 / 2.60** |
| **nomos (+pt)** | — | **3.59 / 3.92** | 1.54 / 1.59 | 1.02 / 1.00 | — | **0.601** | **3.60 / 3.07** | — |
| CellOracleRidge | 3.81 / 4.31 | 3.45 / 3.40 | 1.48 / 1.69 | 1.05 / 1.02 | 7.72 / 4.94 | 0.508 | 2.40 / 2.26 | 3.25 / 2.32 |
| Lasso | 3.80 / 4.33 | 3.33 / 3.50 | 1.56 / 1.76 | 1.05 / 1.01 | 6.02 / 2.89 | 0.524 | 2.40 / 2.14 | 2.62 / 1.76 |
| PartialCorr | 4.19 / 4.37 | 3.15 / 3.31 | 1.42 / 1.80 | 1.04 / 1.02 | 5.27 / 2.75 | 0.515 | 2.40 / 2.27 | 1.34 / 1.16 |
| PIDC | 3.46 / 3.45 | 3.18 / 2.62 | **1.83 / 1.96** | 1.08 / 1.02 | 2.92 / 1.87 | 0.486 | 2.40 / 1.97 | 1.83 / 1.54 |
| GRNBoost2 | 2.98 / 3.09 | 2.84 / 2.75 | 1.61 / 1.77 | 0.96 / 0.98 | 2.10 / 1.23 | 0.499 | 2.00 / 1.84 | 1.29 / 0.97 |
| SINCERITIES | — | 1.65 / 2.34 | 1.04 / 1.13 | **1.27 / 1.13** | — | 0.583 | 0.40 / 0.90 | — |
| SCODE | — | 1.35 / 1.64 | 1.14 / 1.19 | 0.91 / 0.99 | — | 0.494 | 1.20 / 1.67 | — |

`+pt` adds optional pseudotime velocity.

### Atlas scale (one H100 GPU)

![nomos scaling and calibration plate](figures/fig2_nomos_scaling_calibration.png)

| Workload | Previous wall | Wall time | Peak VRAM | Peak RAM |
|---|---|---:|---:|---:|
| 500k cells × 35,000 genes × 1,600 TFs, raw counts (v2.1.0) | 439.7 s / 8.46 GB (v2.0.0) | **391.0 s** | 12.35 GB | 17.58 GB |
| 500k × 20,000 × 1,600, raw counts (v2.0.0) | ~47 GB VRAM, OOM on 16–40 GB GPUs | **399.4 s** | 4.92 GB | 11.77 GB |
| 500k × 20,000 × 1,600, `log1p` input (v2.0.0) | ~5–11 h | **663.0 s** | 2.65 GB | 11.44 GB |
| 200k × 20,000 × 500, with `pseudotime` (v2.0.0) | > 116 GB, OOM above ~100k cells | **495.6 s** | 2.00 GB | 21.99 GB |

At 2,000 genes × 150 TFs (v2.0.0), GPU wall time grows from 8.6 s at 10,000 cells to 145.6 s at 1,000,000 cells, with VRAM flat at 0.98 GB. At 50,000 cells this is 6.3× faster than 16-core GRNBoost2; GPU PIDC is faster still (3.03 s) but far less accurate.

### False-discovery calibration (α = 0.05)

| Scenario | Result |
|---|---|
| Pure and real-count nulls (Gaussian, Poisson/NB, dominant gene, two Norman shuffles) | **0** false calls on all 5 |
| Unshuffled Norman 2019 | 462 real calls, PPV 0.297 |
| Skewed, unconfounded (32k / 40k cells) | mean FDP 0.042 / 0.043 |
| Continuous hidden factors (weak / strong) | mean FDP 0.077 / 0.073 |
| Shallow counts (unconfounded / weak / strong hidden) | mean FDP 0.059 / 0.120 / 0.166 |
| Deep counts, unconfounded | mean FDP 0.232 |
| 80% dense hidden confounding (v2.1.0) | FDP 0.472 |

Multi-seed FDP rows are v2.0.0 (45 runs, 100% recall).

## Limitations

- **FDR can exceed 0.05** under dense nonlinear confounding (FDP 0.472) or deep nonlinear Poisson counts (FDP 0.232). Passing `batch_key` / `donor_key` removes measured donor and batch confounding exactly.
- **Nonlinear and observational benchmarks:** `nomos` trails on curated Boolean networks (BEELINE Cur 1.52 vs PIDC 1.83) and observational real tissue (BEELINE Real 1.14 vs SINCERITIES 1.27).
- **Pseudotime must be right.** Optional velocity assumes `pseudotime` follows true developmental order.
- **Pass `tf_names` above 4,096 genes.** All-vs-all regression scales as O(G³) per solve.
- **Uninformative priors cost power.** A heavy-tailed or uninformative `prior` keeps FDR control but can sharply reduce discoveries.

<details><summary>Fixed internal constants</summary>

`nomos` exposes zero dataset-specific tuning knobs. These fixed dimensionless constants and hardware bounds remain in code:

| Component | Fixed constant or bound | Role |
|---|---|---|
| Shot-noise detector | min(x, 1)² · cos(2πx) over x > 0 | Smooth count-ness weight κ in [0, 1] (1.0 on integers, 0.0 on signed or tiny floats) |
| Shrinkage boundaries | 3σ (9/N, 9/t², 3 SE, z² = 9); 10⁴ / median pool; inverse dispersion in [10⁻⁴, 20] | 3-SE null shrinkage, CP10K scaling, overdispersion guard |
| Reference and tiling | chunk 8192 (capped to 32M/G); 8192 knots; 16,384 median reference; 512 baseline cloud; matrix-free above 2,048 genes (rank 128 → 256 → 512, 3 power iterations); 64M cyclic GPU cap | Bounded RAM and VRAM |
| Ridge penalty search | 24-point log-grid [10^-2.5, 10^3] × median s² + 3-point refinement; shared 20-point grid [10^-3.5, 10^2.5] | Scale-invariant GCV ridge |
| Robust regression | 5 Huber steps (c = 1.345), up to 45 Cauchy steps (c = 2.385), tol 1e-4 | Positive robust weights, tiled to ≤ 32M floats per block |
| Cyclic flow and velocity | 10⁻⁴ float32 margin, 8 power-iteration gradient steps; learning rate 0.06 / sqrt(max(T/4, 1)); up to 100 flow + 60 noise-refit steps; max blend 0.5; velocity neighbors min(max(15, round(√N)), 128) | Contractive cyclic direction and velocity fusion |
| Interventional fusion | Prior precision I; minimum 2 cells per perturbation (Bessel-corrected variance floored by control variance) | Bayesian MAP update of the mutilated SEM |
| Cell states and epistasis | ≤ 32 manifold dims; ≤ min(16, 64M/(TG)) states, min ESS max(4T, 250), up to 50 Lloyd steps; ≤ 32 TF dims, ≤ 20 epistasis ranks, ridge 10⁻⁴ N | Bounded-memory states and null-calibrated epistasis |
| Perturbation propagator | A ← A · tanh(ρ)/ρ | Monotone spectral contraction; exact clamped steady-state solve |

</details>

## Citation

See [`CITATION.cff`](CITATION.cff), or use:

```bibtex
@software{tarashansky2026nomos,
  author  = {Tarashansky, Alexander},
  title   = {nomos: Causal Gene Regulatory Network Inference and In-Silico Perturbation for Single-Cell Transcriptomics},
  version = {2.1.3},
  year    = {2026},
  url     = {https://github.com/openevidence/nomos}
}
```

## License

MIT License. Copyright (c) 2026 Alexander Tarashansky, OpenEvidence.
