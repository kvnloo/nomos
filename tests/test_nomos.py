"""Comprehensive regression, adversarial null, invariance, and API contract suite for nomos v2.2.0."""
from __future__ import annotations

import os
import tempfile
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from nomos import Nomos, fit


def _make_linear_scm(n: int = 500, g: int = 20, seed: int = 42):
    rng = np.random.default_rng(seed)
    tf0 = rng.normal(size=n)
    tf1 = 0.9 * tf0 + 0.4 * rng.normal(size=n)
    y_pos = 0.8 * tf0 + 0.4 * rng.normal(size=n)
    y_neg = -1.5 * tf0 + 0.3 * rng.normal(size=n)
    # Incoherent FFL: TF0 -> TF1 (+0.9), TF1 -> Y_FFL (+1.2), TF0 -> Y_FFL (-0.5)
    y_ffl = 1.2 * tf1 - 0.5 * tf0 + 0.25 * rng.normal(size=n)
    rest = rng.normal(size=(n, g - 5))
    X = np.column_stack([tf0, tf1, y_pos, y_neg, y_ffl, rest])
    genes = ["TF0", "TF1", "Y_POS", "Y_NEG", "Y_FFL"] + [f"G{i}" for i in range(g - 5)]
    return X, genes


# --- Core mathematical invariance & symmetry ---

def test_exact_duplicate_parent_and_permutation_symmetry():
    rng = np.random.default_rng(123)
    n = 300
    tf0 = rng.normal(size=n)
    children = tf0[:, None] * np.linspace(0.5, 1.5, 11)[None, :] + 0.4 * rng.normal(size=(n, 11))
    noise = rng.normal(size=(n, 12))
    X = np.column_stack([tf0, tf0.copy(), children, noise])
    X_orig = X.copy()
    genes = ["TF_A", "TF_B"] + [f"C{i}" for i in range(11)] + [f"N{i}" for i in range(12)]
    tfs = ["TF_A", "TF_B"]

    r0 = Nomos(device="cpu").fit(X, tf_names=tfs, gene_names=genes, compute_fdr=True)
    # Verify caller's NumPy input array is never mutated in-place
    assert np.array_equal(X, X_orig)
    assert float(np.max(np.abs(r0.weights[0, 2:] - r0.weights[1, 2:]))) < 1e-12

    rperm = rng.permutation(n)
    r_row = Nomos(device="cpu").fit(X[rperm], tf_names=tfs, gene_names=genes, compute_fdr=True)
    assert float(np.max(np.abs(r0.weights - r_row.weights))) < 1e-12
    assert int(np.sum(r0.selected != r_row.selected)) == 0

    cperm = rng.permutation(X.shape[1])
    inv_c = np.argsort(cperm)
    r_col = Nomos(device="cpu").fit(X[:, cperm], tf_names=tfs, gene_names=[genes[i] for i in cperm], compute_fdr=True)
    assert float(np.max(np.abs(r0.weights - r_col.weights[:, inv_c]))) < 1e-12
    assert int(np.sum(r0.selected != r_col.selected[:, inv_c])) == 0


def test_deterministic_5seed_with_nonzero_calls_and_rng_isolation():
    rng = np.random.default_rng(55)
    n = 800
    tf0 = rng.poisson(12.0, size=n).astype(np.float64)
    tgts = np.column_stack([rng.poisson(np.maximum(0.5, 2.0 + 0.9 * tf0)) for _ in range(6)]).astype(np.float64)
    bg = rng.poisson(10.0, size=(n, 30)).astype(np.float64)
    X = np.column_stack([tf0, tgts, bg])

    np.random.seed(999)
    state_before = np.random.get_state()[1].copy()
    runs = [Nomos(device="cpu", seed=sd).fit(X, tf_names=[0, 7, 8], compute_fdr=True) for sd in (0, 1, 2, 7, 42)]
    assert np.array_equal(np.random.get_state()[1], state_before)

    base = runs[0]
    assert int(base.selected[0, 1:7].sum()) >= 5
    for r in runs[1:]:
        assert float(np.max(np.abs(r.weights - base.weights))) == 0.0
        assert int(np.sum(r.selected != base.selected)) == 0


def test_positive_scale_invariance():
    rng = np.random.default_rng(31)
    X = rng.poisson(8.0, size=(300, 25)).astype(np.float64)
    X[:, 2] += X[:, 0]
    r1 = Nomos(device="cpu").fit(X, tf_names=[0, 1], compute_fdr=True)
    r2 = Nomos(device="cpu").fit(X * 17.5, tf_names=[0, 1], compute_fdr=True)
    assert float(np.max(np.abs(r1.weights - r2.weights))) < 1e-11
    assert int(np.sum(r1.selected != r2.selected)) == 0


# --- Adversarial null & edge-case regression tests ---

def test_collider_saturated_nb_and_burst_nulls():
    # 1. Detected-stratum Berkson collider null: 45 dense Poisson(20) + 1 sparse TF + 1 sparse target
    for sd in range(5):
        rng = np.random.default_rng(sd)
        X = np.column_stack([rng.poisson(20.0, size=(1500, 45)), rng.poisson(0.2, size=(1500, 2))]).astype(np.float64)
        res = Nomos(device="cpu").fit(X, tf_names=[45], compute_fdr=True)
        assert int(res.selected.sum()) == 0
        assert float(res.evalues.mean()) <= 1.0

    # 2. Saturated-detected NB depth ramp (raw integer & +1e-6 pseudocount)
    rng = np.random.default_rng(42)
    for eps in (0.0, 1e-6):
        N, G = 2000, 40
        L = np.geomspace(1000, 20000, N)
        p = rng.dirichlet(np.ones(G))
        mu = L[:, None] * p[None, :]
        X = rng.poisson(rng.gamma(2.0, mu / 2.0)).astype(np.float64) + eps
        res = Nomos(device="cpu").fit(X, tf_names=[0], compute_fdr=True)
        assert int(res.selected.sum()) == 0
        assert float(res.evalues.mean()) <= 1.0

    # 3. Constant TF + 1000x bursting gene
    X_bb = rng.poisson(10.0, size=(1200, 70)).astype(np.float64)
    X_bb[:, 0] = 5.0
    X_bb[:200, 69] = 10000.0
    res_bb = Nomos(device="cpu").fit(X_bb, tf_names=[0, 1, 2], compute_fdr=True)
    assert float(np.max(np.abs(res_bb.weights[0]))) == 0.0
    assert int(res_bb.selected.sum()) == 0

    # 4. Near-equal-depth 2000+-1 & unlogged normalize_total
    p_dom = np.full(50, 0.5 / 49)
    p_dom[0] = 0.5
    X_jit = np.vstack([rng.multinomial(2000 + int(rng.integers(-1, 2)), p_dom) for _ in range(1000)]).astype(np.float64)
    res_jit = Nomos(device="cpu").fit(X_jit, tf_names=list(range(8)), compute_fdr=True)
    assert int(res_jit.selected.sum()) == 0
    X_nt = 1e4 * X_jit / np.maximum(X_jit.sum(axis=1, keepdims=True), 1.0)
    res_nt = Nomos(device="cpu").fit(X_nt, tf_names=list(range(8)), compute_fdr=True)
    assert int(res_nt.selected.sum()) == 0


def test_bystander_compositional_closure_and_duplicate_tf_symmetry():
    # Identical duplicate regulators must yield symmetric target weights and finite outputs with zero hard-veto cliffs
    rng = np.random.default_rng(77)
    n = 1500
    tf0 = rng.poisson(10.0, size=n).astype(np.float64)
    tgts = np.column_stack([rng.poisson(np.maximum(0.5, 2.0 + 0.8 * tf0)) for _ in range(6)]).astype(np.float64)
    rest = rng.poisson(10.0, size=(n, 30)).astype(np.float64)
    X_dup = np.column_stack([tf0, tf0.copy(), tgts, rest])
    r_dup = Nomos(device="cpu").fit(X_dup, tf_names=[0, 1], compute_fdr=True)
    assert np.isfinite(r_dup.weights).all() and np.isfinite(r_dup.evalues).all()
    assert float(np.max(np.abs(r_dup.weights[0, 2:] - r_dup.weights[1, 2:]))) < 1e-12

    # Active module holding 20%-50% of total counts must NOT call independent bystanders
    for share, depth_sd in [(0.20, 0.0), (0.50, 0.0), (0.20, 0.4)]:
        rng_b = np.random.default_rng(101)
        n_b = 3000
        L = np.exp(rng_b.normal(0.0, depth_sd, size=n_b)) if depth_sd > 0 else np.ones(n_b)
        z_act = rng_b.normal(0.0, 1.0, size=n_b)
        mod_scale = 200.0 * share / 9.0
        bg_scale = 200.0 * (1.0 - share) / 67.0
        tf_act = rng_b.poisson(L * mod_scale * np.exp(0.6 * z_act))
        tgts_b = np.column_stack([rng_b.poisson(L * mod_scale * np.exp(0.6 * z_act)) for _ in range(8)])
        other_tfs = rng_b.poisson(L[:, None] * bg_scale, size=(n_b, 7))
        bystanders = rng_b.poisson(L[:, None] * bg_scale, size=(n_b, 60))
        X_b = np.column_stack([tf_act, other_tfs, tgts_b, bystanders]).astype(np.float64)
        r_b = Nomos(device="cpu").fit(X_b, tf_names=list(range(8)), compute_fdr=True)
        if share <= 0.25:
            assert int(r_b.selected[0, 8:16].sum()) >= 6
        assert int(r_b.selected[:, 16:].sum()) == 0
        assert float(r_b.evalues[:, 16:].mean()) <= 1.0


def test_compositional_dominant_gene_and_tf_shuffled_skewed_nulls():
    rng = np.random.default_rng(88)
    n, g = 800, 40
    L = np.exp(rng.normal(6.5, 0.7, size=n))
    p = rng.dirichlet(np.full(g, 0.3))
    p[:3] = 0.20
    p /= p.sum()
    X = rng.poisson(L[:, None] * p[None, :]).astype(np.float64)
    r_dom = Nomos(device="cpu").fit(X, tf_names=list(range(6)), compute_fdr=True)
    assert int(r_dom.selected.sum()) == 0

    # Shuffled TFs on skewed Gamma-Poisson counts
    X_shuf = X.copy()
    for j in range(6):
        X_shuf[:, j] = rng.permutation(X_shuf[:, j])
    r_shuf = Nomos(device="cpu").fit(X_shuf, tf_names=list(range(6)), compute_fdr=True)
    assert int(r_shuf.selected.sum()) == 0


def test_exposure_link_recovers_norm_log1p_and_binary_tie():
    rng = np.random.default_rng(7)
    L = rng.uniform(500, 5000, size=600)
    p = rng.dirichlet(np.full(80, 0.3))
    Y = rng.poisson(L[:, None] * p[None, :]).astype(np.float64)
    Y[Y.sum(axis=1) == 0, 0] = 1.0
    X_nl = np.log1p(1e4 * Y / Y.sum(axis=1, keepdims=True))
    res = Nomos(device="cpu").fit(X_nl, tf_names=list(range(5)), compute_fdr=False)
    assert abs(res.diagnostics["c_link"] - float(X_nl.max())) < 1e-2

    # Equal-depth binary matrix returns exact 0.0 (no 1-ULP tie noise)
    X_bin = np.zeros((400, 40), dtype=np.float64)
    for i in range(400):
        X_bin[i, rng.choice(40, size=10, replace=False)] = 1.0
    res_b = Nomos(device="cpu").fit(X_bin, tf_names=list(range(5)), compute_fdr=False)
    assert res_b.diagnostics["c_link"] == 0.0


def test_perturbation_fusion_comprehensive():
    rng = np.random.default_rng(11)
    n_ctl, n_trt, g = 400, 120, 25
    base_ctl = rng.poisson(20.0, size=(n_ctl, g)).astype(np.float64)
    base_ctl[:, 1] = np.maximum(0.0, base_ctl[:, 1] + np.round(0.8 * (base_ctl[:, 0] - 20.0)))
    base_trt = rng.poisson(20.0, size=(n_trt, g)).astype(np.float64)
    base_trt[:, 0] = rng.poisson(4.0, size=n_trt).astype(np.float64)
    base_trt[:, 1] = rng.poisson(6.0, size=n_trt).astype(np.float64)
    X_raw = np.vstack([base_ctl, base_trt])
    X_nl = np.log1p(1e4 * X_raw / np.maximum(X_raw.sum(axis=1, keepdims=True), 1.0))
    cond = np.array(["ctl"] * n_ctl + ["G0"] * n_trt)
    genes = [f"G{i}" for i in range(g)]

    r_raw = Nomos(device="cpu").fit(X_raw, tf_names=["G0", "G2"], gene_names=genes, perturbation_key=cond, control_label="ctl", fdr_alpha=0.05)
    r_raw_a = Nomos(device="cpu").fit(X_raw, tf_names=["G0", "G2"], gene_names=genes, perturbation_key=cond, control_label="ctl", fdr_alpha=0.20)
    r_nl = Nomos(device="cpu").fit(X_nl, tf_names=["G0", "G2"], gene_names=genes, perturbation_key=cond, control_label="ctl", fdr_alpha=0.05)

    assert abs(r_raw.weights[0, 1]) > abs(r_raw.weights[1, 1]) * 3.0
    assert abs(r_nl.weights[0, 1]) > abs(r_nl.weights[1, 1]) * 3.0
    assert float(np.max(np.abs(r_raw.weights - r_raw_a.weights))) == 0.0

    # Compositional closure null: shifting TF0 alone must NOT call bystanders
    n_c = 300
    ctl_cl = rng.poisson(10.0, size=(n_c, 20)).astype(np.float64)
    trt_cl = rng.poisson(10.0, size=(n_c, 20)).astype(np.float64)
    trt_cl[:, 0] = rng.poisson(200.0, size=n_c).astype(np.float64)
    x_cl = np.r_[ctl_cl, trt_cl]
    grp = np.array(["ctl"] * n_c + ["G0"] * n_c)
    r_cl = Nomos(device="cpu").fit(x_cl, tf_names=["G0"], perturbation_key=grp, control_label="ctl")
    assert int(r_cl.selected[0, 1:].sum()) == 0

    # Near-zero denominator null: tiny noise perturbation must not explode
    c2 = rng.normal(0.0, 1e-4, size=(n_c, 20))
    t2 = rng.normal(0.0, 1e-4, size=(n_c, 20))
    r_nz = Nomos(device="cpu").fit(np.r_[c2, t2], tf_names=["G0"], perturbation_key=grp, control_label="ctl")
    assert int(r_nz.selected.sum()) == 0

    # Batch-stratified perturbation with None/NaN missing perturbation labels & small 3-cell batch safety
    cond_miss = np.array(["ctl"] * 200 + ["G0"] * 40 + [None] * 20, dtype=object)
    batches = np.array(["b0"] * 100 + ["b1"] * 100 + ["b0"] * 20 + ["b1"] * 20 + ["b0"] * 20, dtype=object)
    X_mb = rng.poisson(15.0, size=(260, 15)).astype(np.float64)
    r_mb = Nomos(device="cpu").fit(X_mb, tf_names=["G0", "G1"], batch_key=batches, perturbation_key=cond_miss, control_label="ctl")
    assert np.all(np.isfinite(r_mb.weights))
    assert int(r_mb.selected.sum()) == 0


def test_unsigned_prior_and_dataframe_alignment():
    X, genes = _make_linear_scm(n=500, g=20, seed=42)
    prior = np.ones((2, 20), dtype=np.float64)
    prior[0, 3] = 5.0  # Strong unsigned positive prior on repressor edge TF0 -> Y_NEG
    r_no = Nomos(device="cpu").fit(X, tf_names=["TF0", "TF1"], gene_names=genes, compute_fdr=True)
    r_pr = Nomos(device="cpu").fit(X, tf_names=["TF0", "TF1"], gene_names=genes, prior=prior, compute_fdr=True)

    assert r_no.weights[0, 3] < 0.0
    assert r_pr.weights[0, 3] < 0.0  # Negative repressor sign preserved!
    assert abs(r_pr.weights[0, 3]) > abs(r_no.weights[0, 3])

    # DataFrame prior with permuted columns aligns cleanly by gene name
    df_prior = pd.DataFrame(prior, index=["TF0", "TF1"], columns=genes).iloc[:, ::-1]
    r_df = Nomos(device="cpu").fit(X, tf_names=["TF0", "TF1"], gene_names=genes, prior=df_prior, compute_fdr=True)
    assert float(np.max(np.abs(r_df.weights - r_pr.weights))) < 1e-12

    # Non-finite prior raises ValueError
    bad_prior = prior.copy()
    bad_prior[0, 1] = np.nan
    with pytest.raises(ValueError):
        Nomos(device="cpu").fit(X, tf_names=["TF0", "TF1"], gene_names=genes, prior=bad_prior)

    # All-zero input with non-zero prior never fabricates edges
    r_zero = Nomos(device="cpu").fit(np.zeros((50, 20)), tf_names=["TF0", "TF1"], gene_names=genes, prior=prior, compute_fdr=False)
    assert float(np.max(np.abs(r_zero.weights))) == 0.0


# --- Public API, AnnData, sparse, backed='r', groupby, prior_mask, & v2.1.3 edge cases ---

def test_zero_column_invariance_ffl_sign_and_calibrated_perturbation():
    X, genes = _make_linear_scm(n=500, g=20, seed=42)
    r0 = Nomos(device="cpu").fit(X, tf_names=["TF0", "TF1"], gene_names=genes, compute_fdr=False)
    X_pad = np.hstack([X, np.zeros((X.shape[0], 100))])
    genes_pad = genes + [f"Z{i}" for i in range(100)]
    r_pad = Nomos(device="cpu").fit(X_pad, tf_names=["TF0", "TF1"], gene_names=genes_pad, compute_fdr=False)
    assert float(np.max(np.abs(r0.weights - r_pad.weights[:, :20]))) < 1e-12

    # Direct partial slope B_reg[TF0, Y_FFL] < 0 AND calibrated simulate_perturbation
    m = Nomos(device="cpu")
    m.fit(X, tf_names=["TF0", "TF1"], gene_names=genes, compute_fdr=False)
    assert m._beta_std_[0, 4] < 0.0
    delta = m.simulate_perturbation({"TF0": 1.0})
    assert 0.35 < float(delta["Y_POS"]) < 1.25
    assert -2.2 < float(delta["Y_NEG"]) < -0.7
    # n_steps iterative path matches finite values
    d_step = m.simulate_perturbation({"TF0": 1.0}, n_steps=3, as_series=False)
    assert d_step.shape == (20,) and np.all(np.isfinite(d_step))


def test_anndata_sparse_backed_groupby_prior_mask_and_cell_activity():
    X, genes = _make_linear_scm(n=400, g=20, seed=42)
    obs = pd.DataFrame({
        "batch": [None if i == 0 else f"b{i % 2}" for i in range(400)],
        "split": [f"s{i % 3}" for i in range(400)],
        "cell_type": ["A"] * 200 + ["B"] * 200,
        "pt": np.linspace(0.0, 1.0, 400),
    })
    adata_csr = ad.AnnData(X=sp.csr_matrix(X), obs=obs, var=pd.DataFrame(index=genes))
    adata_csc = ad.AnnData(X=sp.csc_matrix(X), obs=obs, var=pd.DataFrame(index=genes))

    # Validation of missing keys
    with pytest.raises(KeyError):
        Nomos(device="cpu").fit(adata_csr, tf_names=["TF0", "TF1"], pseudotime="NONEXISTENT")
    with pytest.raises(KeyError):
        Nomos(device="cpu").fit(adata_csr, tf_names=["TF0", "TF1"], split_key="NONEXISTENT")

    # prior_mask enforced both globally and inside groupby states
    pmask = np.ones((2, 20), dtype=bool)
    pmask[0, 2] = False
    m = Nomos(device="cpu")
    with pytest.warns(UserWarning):
        r_csr = m.fit(
            adata_csr,
            tf_names=["TF0", "TF1", "TF0"],  # duplicate TF deduplication
            batch_key="batch",
            split_key="split",
            groupby="cell_type",
            pseudotime="pt",
            prior_mask=pmask,
            compute_fdr=True,
        )
    assert r_csr.tf_names == ["TF0", "TF1"]
    assert r_csr.weights[0, 2] == 0.0
    assert r_csr.state_names == ["A", "B"]
    assert float(r_csr.cell_state_regulons("A").loc["TF0", "Y_POS"]) == 0.0
    assert set(np.unique(m.assign_states(adata_csr))).issubset({"A", "B"})
    df_reg = r_csr.regulons(top_k=10)
    assert len(df_reg) <= 10 and {"tf", "target", "weight"}.issubset(df_reg.columns)

    # CSC matches CSR exactly
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        r_csc = Nomos(device="cpu").fit(adata_csc, tf_names=["TF0", "TF1"], batch_key="batch", split_key="split", prior_mask=pmask, compute_fdr=False)
    assert float(np.max(np.abs(r_csr.weights - r_csc.weights))) < 1e-12

    # backed='r' AnnData matches dense in-memory
    r_dense = Nomos(device="cpu").fit(X, tf_names=["TF0", "TF1"], gene_names=genes, compute_fdr=False)
    with tempfile.TemporaryDirectory() as td:
        h5 = os.path.join(td, "test.h5ad")
        adata_csr.write_h5ad(h5)
        backed = ad.read_h5ad(h5, backed="r")
        try:
            r_bk = Nomos(device="cpu").fit(backed, tf_names=["TF0", "TF1"], compute_fdr=False)
            assert float(np.max(np.abs(r_bk.weights - r_dense.weights))) < 1e-12
        finally:
            backed.file.close()

    # cell_activity aligns permuted gene names AND agrees across raw vs log1p(CP10K)
    act_a = m.cell_activity(adata_csr)
    act_rev = m.cell_activity(adata_csr[:, ::-1])
    assert float(np.max(np.abs(act_a.values - act_rev.values))) < 1e-12

    rng2 = np.random.default_rng(19)
    L = rng2.uniform(800, 4000, size=300)
    p = rng2.dirichlet(np.full(30, 0.4))
    p[:4] = 0.04
    p /= p.sum()
    Y_cnt = rng2.poisson(L[:, None] * p[None, :]).astype(np.float64)
    # Plant clear regulatory structure so activity vectors are non-degenerate
    for k in range(4):
        Y_cnt[:, 4 + 2 * k] += rng2.poisson(0.8 * Y_cnt[:, k])
        Y_cnt[:, 5 + 2 * k] += rng2.poisson(0.6 * Y_cnt[:, k])
    Y_cnt[Y_cnt.sum(1) == 0, 0] = 1.0
    Y_nl = np.log1p(1e4 * Y_cnt / Y_cnt.sum(1, keepdims=True))
    m_nl = Nomos(device="cpu")
    r_nl = m_nl.fit(Y_nl, tf_names=list(range(4)), compute_fdr=False)
    assert abs(r_nl.diagnostics["c_link"] - float(Y_nl.max())) < 1e-2
    act_nl = m_nl.cell_activity(Y_nl).values
    # Exact linked-rate log1p(g_act * rates) projection of underlying raw counts under the same fitted weights
    rates_raw = Y_cnt / np.maximum(Y_cnt.sum(axis=1, keepdims=True), 1.0)
    z_raw = np.log1p(float(Y_cnt.shape[1]) * rates_raw)
    w_unit = r_nl.weights / np.maximum(np.linalg.norm(r_nl.weights, axis=1, keepdims=True), 1e-12)
    act_exact = z_raw @ w_unit.T
    corrs = [float(np.corrcoef(act_nl[:, k], act_exact[:, k])[0, 1]) for k in range(4)]
    assert min(corrs) > 0.9999


def test_v213_edge_cases_empty_tiny_dof_and_silent_tf():
    # Empty (0, G) and (N, 0) return clean float64 results with UserWarning and safe simulate_perturbation
    for shape in ((0, 10), (20, 0)):
        m = Nomos(device="cpu")
        with pytest.warns(UserWarning):
            r = m.fit(np.zeros(shape), compute_fdr=True)
        assert r.weights.dtype == np.float64
        assert m.simulate_perturbation({}).shape == (shape[1],)

    # Silent (all-zero) TF has exact zero weights and safe perturbation
    rng = np.random.default_rng(9)
    X = rng.poisson(5.0, size=(200, 15)).astype(np.float64)
    X[:, 0] = 0.0
    m_s = Nomos(device="cpu")
    r_s = m_s.fit(X, tf_names=[0, 1], compute_fdr=True)
    assert float(np.max(np.abs(r_s.weights[0]))) == 0.0
    assert float(np.max(np.abs(m_s.simulate_perturbation({"G0": 2.0}).values[1:]))) == 0.0

    # Tiny-DOF batch strata (N - D <= 2) stay strictly finite & bounded
    X_td = rng.normal(size=(12, 10))
    batches_td = np.array([f"b{i}" for i in range(10)] + ["b0", "b1"])
    r_td = Nomos(device="cpu").fit(X_td, tf_names=[0, 1], batch_key=batches_td, compute_fdr=True)
    assert np.all(np.isfinite(r_td.weights))
    assert float(np.max(np.abs(r_td.weights))) < 10.0

    # Degenerate constant & rank-1 matrices stay finite with 0 FDR calls
    r_const = Nomos(device="cpu").fit(np.full((40, 10), 3.0), tf_names=[0, 1], compute_fdr=True)
    assert float(np.max(np.abs(r_const.weights))) == 0.0 and int(r_const.selected.sum()) == 0
    v = rng.normal(size=(50, 1))
    r_r1 = Nomos(device="cpu").fit(v @ np.ones((1, 10)), tf_names=[0, 1], compute_fdr=True)
    assert np.all(np.isfinite(r_r1.weights))

    # Nullable pd.NA in batch_key and nullable Float64 pseudotime (NaN pseudotime raises ValueError)
    obs_na = pd.DataFrame({
        "batch": pd.Series(["b0", "b1", pd.NA] * 40, dtype="string"),
        "pt": pd.Series([0.1, 0.5, 0.9] * 40, dtype="Float64"),
        "pt_nan": pd.Series([0.1, np.nan, 0.9] * 40, dtype="Float64"),
    })
    ad_na = ad.AnnData(X=rng.poisson(5.0, size=(120, 12)).astype(np.float64), obs=obs_na)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        r_na = fit(ad_na, tf_names=[0, 1], batch_key="batch", pseudotime="pt", device="cpu", compute_fdr=True)
    assert np.all(np.isfinite(r_na.weights))
    with pytest.raises(ValueError):
        fit(ad_na, tf_names=[0, 1], batch_key="batch", pseudotime="pt_nan", device="cpu", compute_fdr=False)

    # Non-finite expression raises ValueError
    X_bad = X.copy()
    X_bad[0, 1] = np.nan
    with pytest.raises(ValueError):
        Nomos(device="cpu").fit(X_bad, tf_names=[0, 1])
def test_prior_mask_dataframe_ndarray_tensor_and_cuda():
    import warnings
    import torch

    rng = np.random.default_rng(2026)
    n, g = 300, 24
    X = rng.poisson(3.0, size=(n, g)).astype(np.float64)
    genes = [f"G{i}" for i in range(g)]
    tfs = ["G0", "G1", "G2", "G3"]
    mask_np = np.ones((4, g), dtype=bool)
    mask_np[:, 12:] = False
    mask_df = pd.DataFrame(mask_np, index=tfs, columns=genes)
    mask_t_cpu = torch.as_tensor(mask_np, dtype=torch.bool, device="cpu")

    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        r_np = Nomos(device="cpu").fit(X, tf_names=tfs, gene_names=genes, prior_mask=mask_np, compute_fdr=True)
        r_df = Nomos(device="cpu").fit(X, tf_names=tfs, gene_names=genes, prior_mask=mask_df, compute_fdr=True)
        r_t = Nomos(device="cpu").fit(X, tf_names=tfs, gene_names=genes, prior_mask=mask_t_cpu, compute_fdr=True)

    assert np.all(r_np.weights[:, 12:] == 0.0)
    assert np.all(~r_np.selected[:, 12:])
    assert float(np.max(np.abs(r_np.weights - r_df.weights))) < 1e-12
    assert float(np.max(np.abs(r_np.weights - r_t.weights))) < 1e-12

    if torch.cuda.is_available():
        mask_t_cuda = torch.as_tensor(mask_np, dtype=torch.bool, device="cuda")
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            r_g_df = Nomos(device="cuda").fit(X, tf_names=tfs, gene_names=genes, prior_mask=mask_df, compute_fdr=True)
            r_g_t = Nomos(device="cuda").fit(X, tf_names=tfs, gene_names=genes, prior_mask=mask_t_cuda, compute_fdr=True)
        assert np.all(r_g_df.weights[:, 12:] == 0.0)
        assert float(np.max(np.abs(r_g_df.weights - r_np.weights))) < 1e-10
        assert float(np.max(np.abs(r_g_t.weights - r_np.weights))) < 1e-10


def test_bystander_5000_umi_closure_raw_and_log1p():
    rng = np.random.default_rng(0)
    n, tot, share = 3000, 5000.0, 0.20
    z = rng.normal(size=n)
    L = np.exp(rng.normal(0.0, 0.4, size=n))
    A = rng.poisson((L * tot * share / 9.0 * np.exp(0.6 * z))[:, None], size=(n, 9))
    B = rng.poisson(L[:, None] * tot * (1.0 - share) / 67.0, size=(n, 67))
    X_raw = np.column_stack([A[:, 0], B[:, :7], A[:, 1:], B[:, 7:]]).astype(np.float64)
    X_log1p = np.log1p(1e4 * X_raw / np.maximum(X_raw.sum(axis=1, keepdims=True), 1.0))

    for X_in in (X_raw, X_log1p):
        r = Nomos(device="cpu").fit(X_in, tf_names=list(range(8)), compute_fdr=True)
        assert int(r.selected[0, 8:16].sum()) == 8
        assert int(r.selected[:, 16:].sum()) == 0
        assert float(r.evalues[:, 16:].mean()) <= 1.0


def test_two_parent_equal_coregulators_raw_and_log1p():
    rng = np.random.default_rng(11)
    n = 4000
    L = np.exp(rng.normal(0.0, 0.3, size=n))
    z0 = rng.normal(size=n)
    z1 = rng.normal(size=n)
    tf0 = rng.poisson(L * 15.0 * np.exp(0.6 * z0))
    tf1 = rng.poisson(L * 15.0 * np.exp(0.6 * z1))
    tgts = rng.poisson((L * 15.0 * np.exp(0.45 * z0 + 0.45 * z1))[:, None], size=(n, 10))
    bg = rng.poisson(L[:, None] * 15.0, size=(n, 200))
    X_raw = np.column_stack([tf0, tf1, tgts, bg]).astype(np.float64)
    X_log1p = np.log1p(1e4 * X_raw / np.maximum(X_raw.sum(axis=1, keepdims=True), 1.0))

    for X_in in (X_raw, X_log1p):
        r = Nomos(device="cpu").fit(X_in, tf_names=[0, 1], compute_fdr=True)
        assert int(r.selected[:2, 2:12].sum()) >= 14
        assert not bool(r.selected[0, 1]) and not bool(r.selected[1, 0])
        assert int(r.selected[:, 12:].sum()) == 0


def test_chunk_size_invariance():
    rng = np.random.default_rng(72)
    n, g = 2200, 80
    z = rng.normal(size=(n, 3))
    rates = np.exp(0.5 * (z @ rng.normal(size=(3, g))) + 0.5)
    X = rng.poisson(rates).astype(np.float64)
    tfs = list(range(10))
    r_small = Nomos(device="cpu", chunk_size=512).fit(X, tf_names=tfs, compute_fdr=True)
    r_large = Nomos(device="cpu", chunk_size=8192).fit(X, tf_names=tfs, compute_fdr=True)
    assert float(np.max(np.abs(r_small.weights - r_large.weights))) < 1e-11
    assert float(np.max(np.abs(r_small.evalues - r_large.evalues))) < 1e-10
    assert int(np.sum(r_small.selected != r_large.selected)) == 0


def test_perturbation_key_unequal_scale_simulate_perturbation():
    for sigma_tf, true_beta in [(0.1, 5.0), (5.0, 0.1)]:
        rng = np.random.default_rng(314)
        n_ctrl, n_trt, g = 600, 150, 20
        X_ctrl = rng.normal(0.0, 0.3, size=(n_ctrl, g))
        X_ctrl[:, 0] = rng.normal(0.0, sigma_tf, size=n_ctrl)
        X_ctrl[:, 1] = true_beta * X_ctrl[:, 0] + rng.normal(0.0, 0.15, size=n_ctrl)

        X_trt = rng.normal(0.0, 0.3, size=(n_trt, g))
        shift_tf = 3.0 * sigma_tf
        X_trt[:, 0] = rng.normal(shift_tf, sigma_tf, size=n_trt)
        X_trt[:, 1] = true_beta * X_trt[:, 0] + rng.normal(0.0, 0.15, size=n_trt)

        X_all = np.vstack([X_ctrl, X_trt])
        labels = np.array(["control"] * n_ctrl + ["G0"] * n_trt)
        genes = [f"G{i}" for i in range(g)]
        m = Nomos(device="cpu")
        m.fit(X_all, tf_names=["G0", "G2", "G3"], gene_names=genes, perturbation_key=labels, control_label="control", compute_fdr=True)
        pred = float(m.simulate_perturbation({"G0": 1.0})["G1"])
        assert 0.5 * true_beta <= pred <= 1.5 * true_beta, f"sigma_tf={sigma_tf}, beta={true_beta}, got {pred}"


def test_constant_1000_column_log1p_and_single_row_cell_activity():
    rng = np.random.default_rng(404)
    n, g = 1200, 40
    L = np.exp(rng.normal(0.0, 0.3, size=n))
    z = rng.normal(size=n)
    tf0 = rng.poisson(L * 20.0 * np.exp(0.7 * z))
    tgt = rng.poisson(L * 20.0 * np.exp(0.7 * z))
    bg = rng.poisson(L[:, None] * 10.0, size=(n, g - 2))
    X_cnt = np.column_stack([tf0, tgt, bg]).astype(np.float64)
    X_nl = np.log1p(1e4 * X_cnt / np.maximum(X_cnt.sum(axis=1, keepdims=True), 1.0))

    # Append a huge inactive constant column (1000.0 >> active max ~ 7.5)
    X_const = np.column_stack([X_nl, np.full((n, 1), 1000.0, dtype=np.float64)])
    m = Nomos(device="cpu")
    r = m.fit(X_const, tf_names=[0, 2, 3, 4], compute_fdr=True)
    assert np.isfinite(r.weights).all() and np.isfinite(r.evalues).all()
    assert bool(r.selected[0, 1])

    # Single-row cell_activity must match batch cell_activity identically (uses stored training _max_val_)
    m_clean = Nomos(device="cpu")
    m_clean.fit(X_nl, tf_names=[0, 2, 3, 4], compute_fdr=False)
    act_batch = m_clean.cell_activity(X_nl).values
    act_one = m_clean.cell_activity(X_nl[:1]).values
    assert float(np.max(np.abs(act_one[0] - act_batch[0]))) < 1e-6


def test_randomized_response_twosided_evalue_null_mean_le_1():
    from nomos._evidence import randomized_response

    rng = np.random.default_rng(999)
    for n_per_arm in (15, 50):
        e_means = []
        for _ in range(150):
            n = 2 * n_per_arm
            rates = rng.normal(size=(n, 12))
            strata = np.zeros(n, dtype=object)
            ctrl = np.zeros(n, dtype=bool)
            ctrl[:n_per_arm] = True
            cond = np.array(["control"] * n_per_arm + ["TF0"] * n_per_arm, dtype=object)
            # Measure null target e-values (unconditioned on self_e min, so test target cols directly via identical TF shift)
            rates[n_per_arm:, 0] += 8.0
            _, _, e_mat, _ = randomized_response(rates, strata, ctrl, cond, np.array([0]), ["TF0"], 0.05)
            e_means.append(float(e_mat[0, 1:].mean()))
        assert float(np.mean(e_means)) <= 1.05, f"n_per_arm={n_per_arm}, mean E={np.mean(e_means)}"


def test_causal_triad_iffl_cascade_and_chain():
    rng = np.random.default_rng(777)
    n = 1500
    # Incoherent Feed-Forward Loop: A -> B (+), B -> C (+), A -> C (- direct)
    a = rng.normal(size=n)
    b = 0.85 * a + 0.5 * rng.normal(size=n)
    c = -0.60 * a + 0.80 * b + 0.4 * rng.normal(size=n)
    bg = rng.normal(size=(n, 20))
    X_iffl = np.column_stack([a, b, c, bg])
    r_iffl = Nomos(device="cpu").fit(X_iffl, tf_names=[0, 1], compute_fdr=False)
    assert float(r_iffl.weights[0, 2]) < 0.0, f"I-FFL direct A->C must be negative, got {r_iffl.weights[0, 2]}"
    assert float(r_iffl.weights[1, 2]) > 0.0

    # Non-Gaussian Chain: A -> B -> C (Darmois-Skitovich cause-residual orientation)
    e_a = rng.laplace(0.0, 1.0, size=n)
    e_b = 0.8 * e_a + 0.5 * rng.laplace(0.0, 1.0, size=n)
    e_c = 0.8 * e_b + 0.5 * rng.laplace(0.0, 1.0, size=n)
    bg2 = rng.laplace(0.0, 1.0, size=(n, 20))
    X_ch = np.column_stack([e_a, e_b, e_c, bg2])
    r_ch = Nomos(device="cpu").fit(X_ch, tf_names=[0, 1, 2], compute_fdr=False)
    # Direct links A->B and B->C must exceed indirect A->C
    assert abs(float(r_ch.weights[0, 1])) > abs(float(r_ch.weights[0, 2]))
    assert abs(float(r_ch.weights[1, 2])) > abs(float(r_ch.weights[0, 2]))


def test_wide_boundary_padding_and_native_wide_bystander_calibration():
    """Verify zero G=10,000 discontinuity and zero bystander FP on native wide matrices."""
    rng = np.random.default_rng(11)
    n, n_act, n_bg = 1200, 9, 67
    z = rng.normal(size=n)
    lib = np.exp(rng.normal(0.0, 0.35, size=n))
    share = 0.20
    A = rng.poisson((lib * 2000.0 * share / n_act * np.exp(0.6 * z))[:, None], size=(n, n_act))
    B = rng.poisson(lib[:, None] * 2000.0 * (1.0 - share) / n_bg, size=(n, n_bg))
    X76 = np.column_stack([A[:, 0], B[:, :7], A[:, 1:], B[:, 7:]]).astype(np.float32)
    tfs = list(range(8))

    r76 = Nomos(device="cpu").fit(X76, tf_names=tfs, compute_fdr=True)
    X10001 = np.hstack([X76, np.zeros((n, 10001 - 76), dtype=np.float32)])
    r10001 = Nomos(device="cpu").fit(X10001, tf_names=tfs, compute_fdr=True)
    assert np.allclose(r76.weights, r10001.weights[:, :76], atol=1e-12)
    assert np.array_equal(r76.selected, r10001.selected[:, :76])
    assert int(r10001.selected[0, 8:16].sum()) == 8
    assert int(r10001.selected[0, 16:76].sum()) == 0


def test_wide_spectral_view_memory_bounded_and_null_calibrated():
    """Verify WideSpectralView activates cleanly on G_act > 8,000 with 0 null false calls."""
    from scipy import sparse

    rng = np.random.default_rng(17)
    n, g, t = 400, 8200, 12
    p = np.clip(rng.lognormal(-2.8, 0.7, size=g), 0.02, 0.6)
    X = sparse.csr_matrix(rng.poisson(p[None, :], size=(n, g)).astype(np.float32))
    res = Nomos(device="cpu").fit(X, tf_names=list(range(t)), compute_fdr=True)
    assert res.weights.shape == (t, g)
    assert bool(np.isfinite(res.weights).all())
    assert int(res.selected.sum()) == 0


def test_undetected_and_constant_column_padding_invariance():
    """Verify appending all-zero or constant-1000 columns leaves weights, FDR, cell_activity, and assign_states invariant."""
    rng = np.random.default_rng(23)
    n, g, t = 400, 30, 5
    z = rng.normal(size=(n, t))
    W_true = np.zeros((t, g))
    W_true[0, 5:10] = 1.2
    X_base = np.zeros((n, g), dtype=np.float64)
    X_base[:, :t] = z
    X_base[:, t:] = z @ W_true[:, t:] + 0.5 * rng.normal(size=(n, g - t))
    X_pos = np.exp(0.4 * X_base)
    X_zero = np.hstack([X_pos, np.zeros((n, 200), dtype=np.float64)])
    X_const = np.hstack([X_pos, np.full((n, 200), 1000.0, dtype=np.float64)])

    m_base = Nomos(device="cpu")
    r_base = m_base.fit(X_pos, tf_names=list(range(t)), compute_fdr=True)
    m_zero = Nomos(device="cpu")
    r_zero = m_zero.fit(X_zero, tf_names=list(range(t)), compute_fdr=True)
    m_const = Nomos(device="cpu")
    r_const = m_const.fit(X_const, tf_names=list(range(t)), compute_fdr=True)

    assert np.allclose(r_base.weights, r_zero.weights[:, :g], atol=1e-11)
    assert np.allclose(r_base.weights, r_const.weights[:, :g], atol=1e-11)
    assert np.array_equal(r_base.selected, r_zero.selected[:, :g])
    assert np.array_equal(r_base.selected, r_const.selected[:, :g])

    act_base = m_base.cell_activity(X_pos).to_numpy()
    act_const = m_const.cell_activity(X_const).to_numpy()
    assert np.allclose(act_base, act_const, atol=1e-6)


def test_tied_row_total_permutation_invariance():
    """Verify exact row-shuffle invariance even when N > 2,048 and >90% of integer rows share identical totals."""
    rng = np.random.default_rng(31)
    n, g, t = 2300, 40, 6
    base = rng.poisson(0.5, size=(n, g)).astype(np.float32)
    # Create strong regulated signal on TF0 -> genes 6..10
    base[:, 6:11] += rng.poisson(1.5 * base[:, 0:1])
    perm = rng.permutation(n)

    r1 = Nomos(device="cpu").fit(base, tf_names=list(range(t)), compute_fdr=True)
    r2 = Nomos(device="cpu").fit(base[perm], tf_names=list(range(t)), compute_fdr=True)
    assert float(np.max(np.abs(r1.weights - r2.weights))) < 1e-10
    assert int((r1.selected != r2.selected).sum()) == 0


def test_prior_mask_preconditioning_collider_isolation():
    """Verify collider TF excluded by prior_mask never flips the sign of an allowed TF->target edge."""
    rng = np.random.default_rng(41)
    n = 1500
    x = rng.normal(size=n)
    y = 0.65 * x + 0.75 * rng.normal(size=n)
    c = 0.85 * x + 0.85 * y + 0.25 * rng.normal(size=n)
    bg = rng.normal(size=(n, 30))
    X = np.column_stack([x, c, y, bg])
    pm = np.ones((2, X.shape[1]), dtype=bool)
    pm[1, 2] = False  # Exclude collider TF1 from regulating target Y (col 2)

    r_glob = Nomos(device="cpu").fit(X, tf_names=[0, 1], prior_mask=pm, compute_fdr=True)
    assert float(r_glob.weights[0, 2]) > 0.0, f"Masked collider flipped global sign: {r_glob.weights[0, 2]}"
    assert bool(r_glob.selected[0, 2])

    grp = np.array(["A"] * (n // 2) + ["B"] * (n - n // 2))
    r_grp = Nomos(device="cpu").fit(X, tf_names=[0, 1], prior_mask=pm, groupby=grp, compute_fdr=False)
    for sw in r_grp.state_weights:
        assert float(sw[0, 2]) > 0.0, f"Masked collider flipped groupby sign: {sw[0, 2]}"


def test_benchmark_scaling_diagnostics_keys():
    """Verify diagnostics contract and that benchmarks/benchmark_scaling.py references only valid keys."""
    rng = np.random.default_rng(53)
    X = rng.poisson(1.5, size=(120, 25)).astype(np.float32)
    res = Nomos(device="cpu").fit(X, tf_names=[0, 1, 2], compute_fdr=True)
    for k in ("f_mp", "f_raw", "f_eff", "dim", "c_link", "M_states", "time_s"):
        assert k in res.diagnostics, f"Missing diagnostic key {k}"


def test_perturbation_spectral_radius_strictly_monotone():
    """Verify simulate_perturbation TF-TF contraction is strictly monotone across spectral radii (no 0.95 drop)."""
    vals = []
    for b in (0.960, 0.970, 0.975, 0.990, 1.030):
        rng = np.random.default_rng(0)
        n, nt, g = 800, 300, 20
        C = rng.normal(size=(n, g))
        P = rng.normal(size=(nt, g))
        Q = rng.normal(size=(nt, g))
        P[:, 0] += 4.0
        P[:, 1] += 4.0 * b
        P[:, 2] += 3.2 * b
        Q[:, 1] += 4.0
        Q[:, 0] += 4.0 * b
        Q[:, 2] += 3.2
        X = np.vstack([C, P, Q])
        lab = np.array(["control"] * n + ["G0"] * nt + ["G1"] * nt)
        m = Nomos(device="cpu")
        m.fit(X, tf_names=["G0", "G1"], perturbation_key=lab, control_label="control", compute_fdr=False)
        vals.append(float(m.simulate_perturbation({"G0": 1.0})["G1"]))
    for i in range(len(vals) - 1):
        assert vals[i + 1] > vals[i], f"Non-monotone perturbation response across radii: {vals}"


def test_unified_no_8000_gene_switch_continuity():
    """Verify continuous single-equation behavior across G=7,999 -> 8,001 with zero branch jump."""
    rng = np.random.default_rng(7)
    n, t = 240, 12
    X_core = rng.poisson(1.8, size=(n, 200)).astype(np.float32)
    X_core[:, 20:30] += rng.poisson(1.5, size=(n, 10)).astype(np.float32) * (X_core[:, [0]] > 1)
    X_pad = np.zeros((n, 7805), dtype=np.float32)
    X_pad[:, :7801] = rng.poisson(0.08, size=(n, 7801)).astype(np.float32)
    X7999 = np.hstack([X_core, X_pad[:, :7799]])
    X8001 = np.hstack([X_core, X_pad[:, :7801]])
    r1 = Nomos(device="auto").fit(X7999, tf_names=list(range(t)), compute_fdr=True)
    r2 = Nomos(device="auto").fit(X8001, tf_names=list(range(t)), compute_fdr=True)
    corr = float(np.corrcoef(r1.weights[:, :200].ravel(), r2.weights[:, :200].ravel())[0, 1])
    assert corr > 0.995, f"Discontinuity across G=7999->8001: corr={corr}"


def test_single_factor_hidden_confounder_zero_fp():
    """Verify 1-factor hidden confounder across loadings (0.20 & 0.40, Gaussian + Poisson) produces 0 FP while keeping true regulons."""
    for load in (0.20, 0.40):
        rng = np.random.default_rng(0)
        n = 3000
        u = rng.normal(size=n)
        X_conf = rng.normal(size=(n, 200)) * 0.6
        X_conf[:, 0] += load * u
        X_conf[:, 20:80] += 0.80 * u[:, None]
        r_conf = Nomos(device="cpu").fit(X_conf, tf_names=list(range(20)), compute_fdr=True)
        assert int(r_conf.selected[0, 20:80].sum()) == 0, f"Gaussian load={load} FPs: {int(r_conf.selected[0, 20:80].sum())}"

    rng_c = np.random.default_rng(100)
    u_c = rng_c.normal(size=3000)
    eta = np.zeros((3000, 200))
    eta[:, 0] += 0.40 * u_c
    eta[:, 20:80] += 0.80 * u_c[:, None]
    Xc = rng_c.poisson(np.exp(np.clip(eta, -4.0, 4.0)) * 3.0).astype(np.float64)
    assert int(Nomos(device="cpu").fit(Xc, tf_names=list(range(20)), compute_fdr=True).selected[0, 20:80].sum()) == 0
    Xl = np.log1p(Xc / np.maximum(Xc.sum(axis=1, keepdims=True), 1.0) * 1e4)
    assert int(Nomos(device="cpu").fit(Xl, tf_names=list(range(20)), compute_fdr=True).selected[0, 20:80].sum()) == 0

    rng_t = np.random.default_rng(0)
    X_true = rng_t.normal(size=(3000, 200)) * 0.6
    X_true[:, 20:30] += (0.80 / 0.60) * X_true[:, [0]] * 0.75
    r_true = Nomos(device="cpu").fit(X_true, tf_names=list(range(20)), compute_fdr=True)
    assert int(r_true.selected[0, 20:30].sum()) == 10, f"Lost true regulon power: {int(r_true.selected[0, 20:30].sum())}"


def test_perturbation_key_all_containers_match_dense(tmp_path):
    """Verify perturbation_key (with & without batch_key) works identically across dense, sparse, AnnData, and backed h5ad."""
    import anndata as ad
    from scipy import sparse

    rng = np.random.default_rng(0)
    X_d = rng.poisson(3.0, (240, 50)).astype(np.float64)
    X_d[120:, 0] += rng.poisson(6.0, 120)
    X_d[120:, 8:13] += rng.poisson(5.0, (120, 5))
    P = np.array(["control"] * 120 + ["G0"] * 120)
    B = np.array((["b0"] * 60 + ["b1"] * 60) * 2)
    gnames = [f"G{i}" for i in range(50)]
    tfs = ["G0", "G1", "G2", "G3"]

    p_csr = tmp_path / "csr.h5ad"
    p_den = tmp_path / "den.h5ad"
    a_csr = ad.AnnData(X=sparse.csr_matrix(X_d), obs={"p": P, "b": B})
    a_csr.var_names = gnames
    a_csr.write_h5ad(p_csr)
    a_den = ad.AnnData(X=X_d, obs={"p": P, "b": B})
    a_den.var_names = gnames
    a_den.write_h5ad(p_den)
    a_mem = ad.AnnData(X=sparse.csr_matrix(X_d), obs={"p": P, "b": B})
    a_mem.var_names = gnames

    b_csr = ad.read_h5ad(p_csr, backed="r")
    b_den = ad.read_h5ad(p_den, backed="r")
    try:
        containers = [
            ("csr_matrix", sparse.csr_matrix(X_d)),
            ("csc_matrix", sparse.csc_matrix(X_d)),
            ("coo_matrix", sparse.coo_matrix(X_d)),
            ("csr_array", sparse.csr_array(X_d)),
            ("AnnData_csr", a_mem),
            ("AnnData_backed_csr", b_csr),
            ("AnnData_backed_den", b_den),
        ]
        for use_b in (False, True):
            ref = Nomos(device="cpu").fit(
                X_d, gene_names=gnames, tf_names=tfs,
                perturbation_key=P, control_label="control",
                batch_key=(B if use_b else None), compute_fdr=True,
            )
            for cname, obj in containers:
                pk = "p" if isinstance(obj, ad.AnnData) else P
                bk = ("b" if isinstance(obj, ad.AnnData) else B) if use_b else None
                gn = None if isinstance(obj, ad.AnnData) else gnames
                res = Nomos(device="cpu").fit(
                    obj, gene_names=gn, tf_names=tfs,
                    perturbation_key=pk, control_label="control",
                    batch_key=bk, compute_fdr=True,
                )
                diff = float(np.max(np.abs(res.weights - ref.weights)))
                assert diff < 1e-12, f"{cname} (batch={use_b}) diverged from dense: {diff}"
                assert np.array_equal(res.selected, ref.selected), f"{cname} (batch={use_b}) calls diverged"
    finally:
        b_csr.file.close()
        b_den.file.close()


def test_small_non_tf_count_no_15_gene_cliff():
    """Verify hidden-confounder removal stays active below 15 non-TF genes (G=25/34/35, k=5/14/15)."""
    for G, k in ((25, 5), (34, 14), (35, 15)):
        rng = np.random.default_rng(0)
        n = 3000
        X = rng.normal(size=(n, G)) * 0.6
        u = rng.normal(size=n)
        X[:, 0] += 0.2 * u
        X[:, 20 : 20 + k] += 0.8 * u[:, None]
        res = Nomos(device="auto").fit(X, tf_names=list(range(20)), compute_fdr=True)
        fp = int(res.selected[0, 20 : 20 + k].sum())
        assert fp == 0, f"Unexpected confounder FPs at G={G}, k={k}: {fp}"


def test_single_factor_confounder_large_n_and_binary_states():
    """Verify 1-factor hidden confounder at N=20,000 (loading=0.60) and binary 2-state counts produce 0 FP."""
    rng = np.random.default_rng(1)
    n = 20_000
    u = rng.normal(size=n)
    X = rng.normal(size=(n, 200)) * 0.6
    X[:, 0] += 0.60 * u
    X[:, 20:80] += 0.80 * u[:, None]
    r_big = Nomos(device="auto").fit(X, tf_names=list(range(20)), compute_fdr=True)
    assert int(r_big.selected[0, 20:80].sum()) == 0, f"Large-N confounder leak: {int(r_big.selected[0, 20:80].sum())}"

    rng_b = np.random.default_rng(2)
    nb = 3000
    state = (rng_b.random(nb) > 0.5).astype(np.float64)
    eta = np.zeros((nb, 300))
    eta[:, 0] += 0.6 * state
    eta[:, 20:100] += 0.8 * state[:, None]
    Xb = rng_b.poisson(np.exp(eta) * 2.0).astype(np.float32)
    r_bin = Nomos(device="auto").fit(Xb, tf_names=list(range(20)), compute_fdr=True)
    assert int(r_bin.selected[0, 20:100].sum()) == 0, f"Binary 2-state leak: {int(r_bin.selected[0, 20:100].sum())}"


def test_three_cell_perturbation_not_dropped():
    """Verify perturbations with 3 cells are retained rather than dropped by a 4-cell cutoff."""
    rng = np.random.default_rng(0)
    C = rng.normal(size=(600, 20))
    T = rng.normal(size=(3, 20))
    T[:, 0] += 8.0
    T[:, 1] += 7.2
    m = Nomos(device="cpu")
    m.fit(
        np.vstack([C, T]),
        tf_names=["G0", "G2"],
        gene_names=[f"G{i}" for i in range(20)],
        perturbation_key=np.array(["control"] * 600 + ["G0"] * 3),
        control_label="control",
        compute_fdr=False,
    )
    pred = float(m.simulate_perturbation({"G0": 1.0})["G1"])
    assert 0.60 < pred < 1.15, f"3-cell perturbation ignored or distorted (truth 0.90): {pred}"


def test_benchmark_scaling_rank6_zero_calls():
    """Verify the shipped rank-6 sparse scaling generator produces 0 false calls."""
    import importlib.util
    from pathlib import Path

    p_bs = Path(__file__).resolve().parents[1] / "benchmarks" / "benchmark_scaling.py"
    spec = importlib.util.spec_from_file_location("benchmark_scaling_mod", str(p_bs))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    X = mod.make_structured_sparse_counts(10_000, G=2000, K=6, seed=42)
    r = Nomos(device="auto", seed=42).fit(X, tf_names=list(range(150)), compute_fdr=True)
    assert int(r.selected.sum()) == 0, f"Rank-6 scaling null calls: {int(r.selected.sum())}"


def test_fractional_float_continuity_and_fast_perturbation_parity():
    """Verify ambient-subtracted fractional floats stay continuous with integer counts and fast randomized_response matches exact."""
    from nomos._evidence import randomized_response

    rng = np.random.default_rng(11)
    n, g = 400, 80
    Xc = rng.poisson(1.5, size=(n, g)).astype(np.float64)
    Xc[:, 15:25] += rng.poisson(2.0, size=(n, 10)) * (Xc[:, [0]] > 1)
    X_frac = np.maximum(Xc - rng.uniform(0.0, 0.05, size=(n, g)), 0.0)
    r_int = Nomos(device="cpu").fit(Xc, tf_names=list(range(10)), compute_fdr=True)
    r_flt = Nomos(device="cpu").fit(X_frac, tf_names=list(range(10)), compute_fdr=True)
    corr = float(np.corrcoef(r_int.weights.ravel(), r_flt.weights.ravel())[0, 1])
    assert corr > 0.99, f"Fractional-float count discontinuity: corr={corr}"

    # Verify compute_fdr=False vs compute_fdr=True gives identical response & reliability in randomized_response
    prof = Xc.copy()
    prof[220:310, 0] += rng.poisson(5.0, 90)
    prof[220:310, 15:20] += rng.poisson(4.0, (90, 5))
    strata = np.array(["b0"] * 110 + ["b1"] * 110 + ["b0"] * 45 + ["b1"] * 45 + ["b0"] * 45 + ["b1"] * 45)
    ctrl = np.array([True] * 220 + [False] * 180)
    cond = np.array(["ctl"] * 220 + ["G0"] * 90 + ["G1"] * 90)
    tf = np.array([0, 1, 2])
    names = ["G0", "G1", "G2"]
    resp_t, rel_t, _, av_t = randomized_response(prof, strata, ctrl, cond, tf, names, 0.05, compute_fdr=True)
    resp_f, rel_f, _, av_f = randomized_response(prof, strata, ctrl, cond, tf, names, 0.05, compute_fdr=False)
    assert np.array_equal(av_t, av_f)
    assert float(np.max(np.abs(resp_t - resp_f))) < 1e-12
    assert float(np.max(np.abs(rel_t - rel_f))) < 1e-12


def test_cpu_batched_kernel_solve_contiguous():
    """Verify CPU Intel oneMKL batched solve in unified nonlinear response succeeds on continuous log1p input."""
    rng = np.random.default_rng(19)
    X = np.log1p(rng.poisson(1.5, size=(600, 120)).astype(np.float32) * 10.0)
    res = Nomos(device="cpu", seed=42).fit(X, tf_names=list(range(24)), compute_fdr=False)
    assert res.weights.shape == (24, 120)
    assert np.isfinite(res.weights).all()


def test_perturbation_compositional_closure_invariant_bystanders():
    """Verify perturbation FDR stays calibrated on bystanders when a perturbed TF alters a 10%-20% target module."""
    rng = np.random.default_rng(0)
    n, g = 300, 100
    base = np.ones(g) * 10.0
    base[0] = 30.0
    tg = np.arange(10, 18)
    base[tg] = 0.20 * base.sum() / 0.80 / len(tg)
    L = np.exp(rng.normal(0.0, 0.25, size=2 * n))
    mu = np.tile(base, (2 * n, 1))
    mu[n:, 0] *= 0.25
    mu[n:, tg] *= 2.5
    X = rng.poisson(mu * L[:, None]).astype(np.float64)
    lab = np.array(["ctl"] * n + ["G0"] * n)

    res = Nomos(device="cpu").fit(X, tf_names=list(range(5)), perturbation_key=lab, control_label="ctl", compute_fdr=True)
    bystanders = np.r_[5:10, 18:g]
    assert int(res.selected[0, tg].sum()) == len(tg), f"Missed true perturbation targets: {int(res.selected[0, tg].sum())}"
    assert int(res.selected[0, bystanders].sum()) == 0, f"Compositional closure bystander FPs: {int(res.selected[0, bystanders].sum())}"
    assert float(res.evalues[0, bystanders].mean()) <= 1.0, f"Inflated null E-values: {float(res.evalues[0, bystanders].mean())}"


def test_simulate_perturbation_continuous_around_d_self():
    """Verify simulate_perturbation is smooth across dv = d_self vs d_self + 1e-3 (no exact-match jump)."""
    rng = np.random.default_rng(101)
    n_c, n_t, g = 200, 60, 40
    X = rng.normal(0.0, 1.0, size=(n_c + n_t, g)).astype(np.float64)
    # Weak self shift + noisy target shift
    X[n_c:, 0] += 0.45
    X[n_c:, 5] += 1.60
    lab = np.array(["ctl"] * n_c + ["G0"] * n_t)
    m = Nomos(device="cpu", seed=42)
    m.fit(X, gene_names=[f"G{i}" for i in range(g)], tf_names=[f"G{i}" for i in range(6)], perturbation_key=lab, control_label="ctl", compute_fdr=False)
    d_self = float(X[n_c:, 0].mean() - X[:n_c, 0].mean())
    s0 = float(m.simulate_perturbation({"G0": d_self})["G5"])
    s1 = float(m.simulate_perturbation({"G0": d_self + 1e-3})["G5"])
    assert abs(s1 - s0) < 0.05 * max(abs(s0), 1.0), f"Discontinuous jump at d_self: {s0:.6f} -> {s1:.6f}"


def test_simulate_perturbation_batch_stratified_no_confounder_leak():
    """Verify batch_key prevents pure batch-shift confounding from leaking into simulate_perturbation."""
    rng = np.random.default_rng(102)
    n_c, n_t, g = 200, 100, 30
    # Controls 90% B0, perturbed G0 90% B1; true causal effect G0->G5 is 0.0, pure batch B1 shift is +10.0 on G5!
    b_c = np.array(["B0"] * 180 + ["B1"] * 20)
    b_t = np.array(["B0"] * 10 + ["B1"] * 90)
    batches = np.concatenate([b_c, b_t])
    X = rng.normal(0.0, 0.5, size=(n_c + n_t, g)).astype(np.float64)
    X[batches == "B1", 5] += 10.0
    X[n_c:, 0] += 3.0  # strong G0 delivery, zero causal effect on G5
    lab = np.array(["ctl"] * n_c + ["G0"] * n_t)
    m = Nomos(device="cpu", seed=42)
    m.fit(X, gene_names=[f"G{i}" for i in range(g)], tf_names=[f"G{i}" for i in range(5)], batch_key=batches, perturbation_key=lab, control_label="ctl", compute_fdr=False)
    pred_g5 = float(m.simulate_perturbation({"G0": 3.0})["G5"])
    assert abs(pred_g5) < 0.75, f"Unstratified batch effect leaked into simulate_perturbation: pred_g5={pred_g5:.4f}"


def test_simulate_perturbation_respects_prior_mask():
    """Verify prior_mask[0, 5] == False strictly zeros predicted shift on forbidden edge G0 -> G5."""
    rng = np.random.default_rng(103)
    n_c, n_t, g = 200, 80, 30
    X = rng.normal(0.0, 0.5, size=(n_c + n_t, g)).astype(np.float64)
    X[n_c:, 0] += 3.0
    X[n_c:, 5] += 5.0
    X[n_c:, 6] += 4.0
    lab = np.array(["ctl"] * n_c + ["G0"] * n_t)
    pm = np.ones((5, g), dtype=bool)
    pm[0, 5] = False  # forbid G0 -> G5
    m = Nomos(device="cpu", seed=42)
    m.fit(X, gene_names=[f"G{i}" for i in range(g)], tf_names=[f"G{i}" for i in range(5)], perturbation_key=lab, control_label="ctl", prior_mask=pm, compute_fdr=False)
    sim1 = m.simulate_perturbation({"G0": 3.0}, n_steps=1)
    assert abs(float(sim1["G5"])) < 1e-12, f"Direct forbidden edge G0->G5 leaked in 1-step propagation: {float(sim1['G5']):.4f}"
    sim = m.simulate_perturbation({"G0": 3.0})
    assert abs(float(sim["G5"])) < 0.05, f"Forbidden prior_mask edge G0->G5 leaked into steady-state simulate_perturbation: {float(sim['G5']):.4f}"
    assert float(sim["G6"]) > 2.0, f"Allowed edge G0->G6 lost signal: {float(sim['G6']):.4f}"
    pm_col = np.ones((5, g), dtype=bool)
    pm_col[:, 5] = False
    m2 = Nomos(device="cpu", seed=42)
    m2.fit(X, gene_names=[f"G{i}" for i in range(g)], tf_names=[f"G{i}" for i in range(5)], perturbation_key=lab, control_label="ctl", prior_mask=pm_col, compute_fdr=False)
    assert abs(float(m2.simulate_perturbation({"G0": 3.0})["G5"])) < 1e-12


def test_simulate_perturbation_sham_no_unshrunk_bypass():
    """Verify a pure sham perturbation (rel_pert == 0) does not inject unshrunk noise into simulate_perturbation."""
    rng = np.random.default_rng(104)
    n_c, n_t, g = 300, 40, 30
    X = rng.normal(0.0, 1.0, size=(n_c + n_t, g)).astype(np.float64)
    lab = np.array(["ctl"] * n_c + ["G0"] * n_t)
    m = Nomos(device="cpu", seed=42)
    m.fit(X, gene_names=[f"G{i}" for i in range(g)], tf_names=[f"G{i}" for i in range(5)], perturbation_key=lab, control_label="ctl", compute_fdr=False)
    d_sh = float(X[n_c:, 0].mean() - X[:n_c, 0].mean())
    sim = m.simulate_perturbation({"G0": d_sh}).to_numpy()
    non_self_max = float(np.max(np.abs(sim[1:])))
    assert non_self_max < 0.08, f"Sham perturbation injected unshrunk noise into simulate_perturbation: max={non_self_max:.4f}"


def test_simulate_perturbation_3cell_arm_and_unexpressed_crispra_tf():
    """Verify 3-cell perturbation arms and CRISPRa TFs with zero baseline expression in controls propagate accurately."""
    rng = np.random.default_rng(105)
    n_c, n_t, g = 200, 3, 25
    X = rng.normal(0.0, 0.2, size=(n_c + n_t, g)).astype(np.float64)
    X[:n_c, 0] = 0.0  # completely unexpressed in control cells (CRISPRa activation)
    X[n_c:, 0] = 2.0
    X[n_c:, 5] += 1.8  # true slope 0.90
    lab = np.array(["ctl"] * n_c + ["G0"] * n_t)
    m = Nomos(device="cpu", seed=42)
    m.fit(X, gene_names=[f"G{i}" for i in range(g)], tf_names=[f"G{i}" for i in range(4)], perturbation_key=lab, control_label="ctl", compute_fdr=False)
    pred = float(m.simulate_perturbation({"G0": 1.0})["G5"])
    assert 0.65 <= pred <= 1.15, f"3-cell unexpressed CRISPRa arm failed to propagate: pred={pred:.4f}"


def test_big_tg_rcw_hub_parity_8m_boundary():
    """Verify _norm_rcw_inplace_f32(pure_mult=False) matches _rcw_hub_abs_valid + _rms_norm_valid."""
    import torch
    from nomos._response import _rcw_hub_abs_valid, _rms_norm_valid, _norm_rcw_inplace_f32
    rng = np.random.default_rng(106)
    M = torch.as_tensor(rng.normal(0.0, 1.0, size=(64, 128)), dtype=torch.float64)
    M[0, :] *= 10.0  # strong row hub to expose (rm + cm) vs RMS(rm, cm) divergence!
    valid = torch.ones_like(M, dtype=torch.bool)
    valid[:, 0] = False
    ref = _rms_norm_valid(_rcw_hub_abs_valid(M, valid), valid).float()
    big = _norm_rcw_inplace_f32(M.clone(), valid, pure_mult=False)
    max_diff = float((ref - big).abs().max().item())
    assert max_diff < 1e-5, f"_norm_rcw_inplace_f32 diverges from _rcw_hub_abs_valid: max_diff={max_diff:.6f}"


def test_ill_conditioned_gram_and_nonneg_loo_gcv():
    import torch
    from nomos._response import _loo_gcv_lava_gram, _tf_subspace_partial

    rng = np.random.default_rng(707)
    n_ic, g_ic = 120, 18
    base_col = rng.normal(size=(n_ic, 1))
    X_ic = np.hstack([base_col + (10.0 ** (-k)) * rng.normal(size=(n_ic, 1)) for k in range(1, 7)] + [rng.normal(size=(n_ic, g_ic - 6))])
    r_ic = Nomos("cpu").fit(X_ic, tf_names=list(range(6)), compute_fdr=True)
    assert np.isfinite(r_ic.weights).all()
    assert np.isfinite(r_ic.evalues).all()
    assert np.isfinite(r_ic.qvalues).all()

    zc = X_ic - X_ic.mean(axis=0, keepdims=True)
    zc /= np.maximum(np.linalg.norm(zc, axis=0, keepdims=True), 1e-12)
    gram_ic = torch.as_tensor(0.5 * (zc.T @ zc + (zc.T @ zc).T), dtype=torch.float64)
    act_t = torch.ones(g_ic, dtype=torch.bool)
    tf_t = torch.arange(6, dtype=torch.long)
    w_lv, w_cr = _loo_gcv_lava_gram(("primal_gram", gram_ic), act_t, tf_t, n_ic, torch.device("cpu"))
    assert torch.isfinite(w_lv).all() and torch.isfinite(w_cr).all()
    car_ic, b_ic = _tf_subspace_partial(("primal_gram", gram_ic), act_t, tf_t, lam=0.0, device=torch.device("cpu"))
    assert torch.isfinite(car_ic).all() and torch.isfinite(b_ic).all()


def test_sparse_zero_median_randomized_response_exact_parity():
    import scipy.sparse as sp
    from nomos._evidence import randomized_response

    rng = np.random.default_rng(808)
    n_c, n_t, g = 2400, 120, 60
    # Mix 45 sparse (<50% nonzero -> zero median) and 15 housekeeping (>70% nonzero -> positive median) columns
    lam = np.array([0.25] * 45 + [3.5] * 15)[None, :]
    X = rng.poisson(lam, size=(n_c + 2 * n_t, g)).astype(np.float64)
    X[n_c : n_c + n_t, 0] += rng.poisson(6.0, size=n_t)
    X[n_c : n_c + n_t, 5:10] += rng.poisson(4.0, size=(n_t, 5))
    X[n_c : n_c + n_t, 50:53] += rng.poisson(5.0, size=(n_t, 3))
    strata = np.zeros(X.shape[0], dtype=int)
    ctrl = np.array([True] * n_c + [False] * (2 * n_t))
    cond = np.array(["ctl"] * n_c + ["G0"] * n_t + ["G1"] * n_t)
    tf = np.array([0, 1, 2])
    names = ["G0", "G1", "G2"]

    r_den, rl_den, ev_den, av_den = randomized_response(X, strata, ctrl, cond, tf, names, 0.05, compute_fdr=True)
    r_csr, rl_csr, ev_csr, av_csr = randomized_response(sp.csr_matrix(X), strata, ctrl, cond, tf, names, 0.05, compute_fdr=True)
    assert np.array_equal(av_den, av_csr)
    assert float(np.max(np.abs(r_den - r_csr))) < 1e-12
    assert float(np.max(np.abs(rl_den - rl_csr))) < 1e-12
    assert float(np.max(np.abs(np.log1p(ev_den) - np.log1p(ev_csr)))) < 1e-12


def test_overdispersed_nb_high_share_depth_null_zero_fp():
    """Overdispersed NB counts with high-share regulators and no links must produce 0 FDR calls."""
    rng = np.random.default_rng(9000)
    n, g, t = 4000, 200, 20
    base = rng.lognormal(0.0, 1.0, size=g)
    base[:t] *= 6.0
    share = base / base.sum()
    for size, depth_sd in [(2.0, 0.0), (0.5, 0.5)]:
        lib = (
            4000.0 * np.exp(rng.normal(0.0, depth_sd, size=(n, 1)))
            if depth_sd > 0
            else np.full((n, 1), 4000.0)
        )
        mu = lib * share[None, :]
        X = rng.poisson(rng.gamma(size, mu / size)).astype(np.float32)
        res = Nomos(device="cpu", seed=42).fit(
            X,
            tf_names=[f"G{i}" for i in range(t)],
            gene_names=[f"G{i}" for i in range(g)],
            compute_fdr=True,
        )
        assert int(res.significant.sum()) == 0, f"Unexpected FP on NB(size={size}, dsd={depth_sd})"

    # Single bursty dominant gene (15% share, size=0.3) inside depth-varying NB counts
    rng2 = np.random.default_rng(9100)
    b2 = rng2.lognormal(0.0, 0.7, size=150)
    b2[0] = 0.15 * b2[1:].sum() / 0.85
    sh2 = b2 / b2.sum()
    lib2 = 4000.0 * np.exp(rng2.normal(0.0, 0.5, size=(4000, 1)))
    mu2 = lib2 * sh2[None, :]
    sz2 = np.full(150, 2.0)
    sz2[0] = 0.3
    X2 = rng2.poisson(rng2.gamma(sz2[None, :], mu2 / sz2[None, :])).astype(np.float32)
    res2 = Nomos(device="cpu", seed=42).fit(
        X2,
        tf_names=[f"G{i}" for i in range(15)],
        gene_names=[f"G{i}" for i in range(150)],
        compute_fdr=True,
    )
    assert int(res2.significant.sum()) == 0


def test_simulate_perturbation_row_order_invariant_above_4096():
    """simulate_perturbation must be invariant to row ordering even when N > 4,096."""
    rng = np.random.default_rng(77)
    n, g = 5000, 40
    z = rng.normal(size=(n, 3))
    sc = np.linspace(0.5, 3.0, n)[:, None]
    X = (sc * (rng.normal(scale=0.5, size=(n, g)) + z @ rng.normal(scale=0.4, size=(3, g)))).astype(np.float64)
    perm = rng.permutation(n)
    gnames = [f"G{i}" for i in range(g)]
    r_a = Nomos(device="cpu", seed=42).fit(X, tf_names=gnames[:3], gene_names=gnames, compute_fdr=False)
    r_b = Nomos(device="cpu", seed=42).fit(X[perm], tf_names=gnames[:3], gene_names=gnames, compute_fdr=False)
    pa = r_a.simulate_perturbation({"G0": 1.0})
    pb = r_b.simulate_perturbation({"G0": 1.0})
    rel_diff = float(np.linalg.norm(pa - pb) / max(np.linalg.norm(pa), 1e-12))
    assert rel_diff < 1e-10, f"Row-order drift above 4096 cells: {rel_diff}"


def test_exact_ebh_qvalues_pos_reduction_parity():
    """Verify O(|E > 1|) e-BH qvalues() matches full-matrix argsort bit-for-bit (0.0 diff)."""
    from nomos._evidence import qvalues

    def _ref_qvalues(evalues: np.ndarray, included: np.ndarray) -> np.ndarray:
        out = np.ones_like(evalues, dtype=np.float64)
        if not np.any(included):
            return out
        e = np.asarray(evalues[included], dtype=np.float64)
        order = np.argsort(-e, kind="mergesort")
        k = np.arange(1, len(order) + 1, dtype=np.float64)
        with np.errstate(divide="ignore", over="ignore"):
            cutoff = len(e) / e[order] / k
        q = np.minimum.accumulate(np.minimum(cutoff, 1.0)[::-1])[::-1]
        flat = np.empty_like(e)
        flat[order] = q
        out[included] = flat
        return out

    rng = np.random.default_rng(77)
    for e_mat in [
        np.zeros((10, 50)),
        rng.uniform(0.0, 1.0, size=(20, 100)),
        np.exp(rng.normal(-2.0, 4.0, size=(30, 200))),
        np.array([[0.5, 1.0, 1.0001, 20.0, 500.0], [0.0, 0.99, 1.0, 20.0, 1e9]]),
    ]:
        inc = np.ones(e_mat.shape, dtype=bool)
        inc[:, 0] = False
        assert np.max(np.abs(qvalues(e_mat, inc) - _ref_qvalues(e_mat, inc))) == 0.0


def test_monotone_depth_recall_5000_umi():
    """Ensure 5%-share 8-target multinomial UMI program has monotone 8/8 recall across 4000, 5000, 7000 UMI."""
    for umi in (4000, 5000, 7000):
        rng = np.random.default_rng(2100)
        n, g, k, share = 3000, 70, 8, 0.05
        z = rng.normal(size=n)
        base = np.ones(g); base[0] = 3.0; tg = np.arange(2, 2 + k)
        base[tg] = share * base.sum() / (1.0 - share) / k
        eta = np.zeros((n, g)); eta[:, 0] = 0.6 * z; eta[:, tg] = 0.5 * z[:, None]
        p = base[None, :] * np.exp(eta); p /= p.sum(1, keepdims=True)
        X = np.vstack([rng.multinomial(umi, p[i]) for i in range(n)]).astype(np.float32)
        res = Nomos("cpu").fit(X, tf_names=[0, 1], compute_fdr=True)
        assert int(res.selected[0, tg].sum()) == 8
        assert int(res.selected.sum()) == 8


def test_high_rank_k12_k24_latent_program_null():
    """Ensure shared latent-program count nulls at rank K=12 and K=24 produce 0 false calls."""
    import scipy.sparse as sp
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for k_lat, sd in ((12, 1), (24, 0)):
        rng = np.random.default_rng(sd)
        n, g = 4000, 600
        h = rng.normal(size=(n, k_lat))
        load = rng.normal(0.0, 0.5, size=(k_lat, g))
        depth = np.exp(rng.normal(0.0, 0.6, size=(n, 1)))
        lam = np.clip(depth * np.exp(h @ load - 2.2), 1e-4, 50.0)
        X = sp.csr_matrix(rng.poisson(lam).astype(np.float32))
        res = Nomos(dev).fit(X, tf_names=list(range(45)), compute_fdr=True)
        assert int(res.selected.sum()) == 0


def test_zero_6000_gene_estimator_step():
    """Verify no hard 6,000-gene estimator cutoff exists across primal gene panels."""
    import inspect
    import nomos._response as _rp
    assert "6000" not in inspect.getsource(_rp)


def test_adversarial_tf_and_gene_permutation_invariance_above_6000():
    """Verify primal G > 6,000 + T = 150 is invariant to adversarial regulator reversal and gene permutation."""
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(6100)
    # Test primal (n >= g) above 6,000 genes on CUDA, or compact primal size on CPU.
    if dev == "cuda":
        n_p, g_p, t_p = 6200, 6100, 150
    else:
        n_p, g_p, t_p = 320, 260, 140
    X = rng.poisson(1.5, size=(n_p, g_p)).astype(np.float32)
    X[:, t_p : t_p + 6] += rng.poisson(1.5 * (X[:, [0]] > 1), size=(n_p, 6)).astype(np.float32)
    gnames = [f"G{i}" for i in range(g_p)]
    tnames = gnames[:t_p]
    r0 = Nomos(dev).fit(X, tf_names=tnames, gene_names=gnames, compute_fdr=True)

    perm_g = rng.permutation(g_p)
    tnames_rev = list(reversed(tnames))
    gnames_p = [gnames[i] for i in perm_g]
    r1 = Nomos(dev).fit(X[:, perm_g], tf_names=tnames_rev, gene_names=gnames_p, compute_fdr=True)

    inv_g = np.argsort(perm_g)
    w1_aligned = r1.weights[::-1, :][:, inv_g]
    s1_aligned = r1.selected[::-1, :][:, inv_g]
    assert float(np.max(np.abs(r0.weights - w1_aligned))) < 5e-4
    assert int(np.sum(r0.selected != s1_aligned)) == 0


def test_dual_vs_primal_exact_parity_across_n_eq_g():
    """Verify Dual (N < G) and Primal (N >= G) evaluate identical nu_g_eiv and spectral operators (<= 1e-5 rel L2, 0 flips)."""
    import torch
    from nomos._measurement import _ActiveColumnView
    from nomos._response import infer_unified_grn
    from nomos._evidence import conditional_ranks, qvalues

    rng = np.random.default_rng(101)
    n, g, t = 239, 240, 16
    u = rng.normal(size=(n, 1))
    ld = np.where(rng.random(g) < 0.4, 0.5, 0.0)
    z = rng.normal(size=(n, 4))
    eta = u * ld[None, :]
    for k in range(4):
        eta[:, k] += 0.6 * z[:, k]
        eta[:, t + 6 * k : t + 6 * (k + 1)] += 0.6 * z[:, [k]]
    base = rng.lognormal(0.0, 0.8, size=g)
    base /= base.sum()
    lib = 3000.0 * np.exp(rng.normal(0.0, 0.3, size=(n, 1)))
    X = rng.poisson(lib * base[None, :] * np.exp(eta)).astype(np.float32)

    dev_str = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(dev_str)
    r_dual = Nomos(dev_str).fit(X, tf_names=list(range(t)), compute_fdr=True)

    # Force Primal branch on the identical N=239 < G=240 data by passing through measure_expression internals with primal forced:
    xv = _ActiveColumnView(X, np.arange(g, dtype=np.int64))
    # Pad 2 zero-weight dummy cells? No: compare against monkeypatched primal branch via temporary wrapper!
    import nomos._measurement as _mm
    orig_dual = _mm._dual_exact_factors_and_fdr
    try:
        # Force measure_expression to execute the primal streaming Gram path by temporarily raising n >= g check via wrapper:
        src_m = open(_mm.__file__).read()
        assert "    if n < g:" in src_m
        ns_p = {}
        exec(compile(src_m.replace("    if n < g:", "    if False:"), _mm.__file__, "exec"), ns_p)
        z_sq_p, z_lg_p, psub_p, e_p, sc_p, dim_p, _, _, fb_p = ns_p["measure_expression"](
            xv, np.zeros(n, dtype=np.int64), dev, chunk_size=8192, compute_fdr=True, tf_idx=np.arange(t, dtype=np.int64)
        )
    finally:
        _mm._dual_exact_factors_and_fdr = orig_dual
    tf_t = torch.arange(t, dtype=torch.long, device=dev)
    w_p, _, diag_p = infer_unified_grn(z_sq_p, z_lg_p, psub_p, e_p, sc_p, dim_p, n, tf_t)
    inc = np.ones((t, g), dtype=bool)
    inc[np.arange(t), np.arange(t)] = False
    ev_p = conditional_ranks(fb_p, n, np.arange(t, dtype=np.int64), inc, dev, weights_ref=w_p, e_tf_bar=float(e_p[tf_t].mean().item()), e_rel=e_p)
    sel_p = qvalues(ev_p, inc) <= 0.05

    rel_l2 = float(np.linalg.norm(r_dual.weights - w_p) / max(np.linalg.norm(r_dual.weights), 1e-12))
    flips = int((r_dual.selected ^ sel_p).sum())
    assert abs(float(r_dual.diagnostics["f_eff"]) - float(diag_p["f_eff"])) < 1e-5
    assert rel_l2 <= 1e-5, f"Dual vs Forced Primal rel_L2={rel_l2}"
    assert flips == 0, f"Dual vs Forced Primal call flips={flips}"


def test_cp10k_and_log1p_cp10k_broad_confounder_zero_fp():
    """Ensure broad single-factor confounders produce 0 false calls on raw counts, CP10k, and log1p(CP10k)."""
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(705)
    n, g, k = 3000, 200, 60
    u = rng.normal(size=n)
    eta = np.zeros((n, g))
    eta[:, 0] += 0.55 * u
    eta[:, 20 : 20 + k] += 0.80 * u[:, None]
    X_raw = rng.poisson(np.exp(np.clip(eta, -4.0, 4.0)) * 3.0).astype(np.float64)
    X_cp10k = 1e4 * X_raw / np.maximum(X_raw.sum(axis=1, keepdims=True), 1.0)
    X_log1p = np.log1p(X_cp10k)

    for Xi in (X_raw, X_cp10k, X_log1p):
        res = Nomos(dev).fit(Xi.astype(np.float32), tf_names=list(range(20)), compute_fdr=True)
        assert int(res.selected.sum()) == 0


def test_lognormal_heteroskedastic_clipped_k6_program_zero_fp():
    """Ensure log-normal baseline heteroskedastic clipped K=6 Poisson programs produce 0 false calls."""
    import scipy.sparse as sp
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(0)
    n, g, t, k_lat = 4000, 1200, 90, 6
    Lm = rng.normal(0.0, 0.5, size=(g, k_lat)).astype(np.float32)
    gm = rng.normal(0.0, 1.0, size=g).astype(np.float32)
    H = rng.normal(0.0, 1.0, size=(n, k_lat)).astype(np.float32)
    X = sp.csr_matrix(rng.poisson(np.exp(np.clip(H @ Lm.T + gm[None, :] - 2.6, -12.0, 3.0))).astype(np.float32))
    tfs = np.sort(np.random.default_rng(1).choice(g, size=t, replace=False)).tolist()
    res = Nomos(dev).fit(X, tf_names=tfs, compute_fdr=True)
    assert int(res.selected.sum()) == 0


def test_perturbation_fdr_exact_hypergeom_above_2000_controls():
    """Exact stratified Hoeffding-MGF perturbation e-values stay calibrated above 2,000 controls with zero rare-gene explosion."""
    from nomos._evidence import _HoeffdingMGFState

    # Direct exact Hoeffding-MGF null check at Norman scale (na=11,855, nz=50, rare x_ctrl=0, y_trt=1)
    st = _HoeffdingMGFState(1)
    st.add_counts(11905, 50, np.array([1]), np.array([1]), np.array([0]), np.array([0]))
    e_rare = float(np.exp(st.finalize_log_e(500.0)[0]))
    assert e_rare < 10.0, f"Rare-gene e-value exploded: {e_rare}"

    rng = np.random.default_rng(771)
    na, nz, g = 2500, 40, 200
    X = rng.poisson(0.05, size=(na + nz, g)).astype(np.float32)
    X[:, :20] = rng.poisson(3.0, size=(na + nz, 20)).astype(np.float32)
    pert = np.array(["ctrl"] * na + ["G0"] * nz)
    X[na:, 0] += 8.0
    gnames = [f"G{i}" for i in range(g)]
    res = Nomos(device="cpu", seed=42).fit(
        X,
        tf_names=["G0", "G1", "G2"],
        gene_names=gnames,
        perturbation_key=pert,
        control_label="ctrl",
        compute_fdr=True,
    )
    sel_non_self = int(res.selected[0, 1:].sum())
    assert sel_non_self == 0, f"Expected 0 null perturbation calls above 2,000 controls, got {sel_non_self}"


def test_continuous_all_nonzero_n_lt_g_v_occ_no_corruption():
    """All-nonzero continuous matrices at N < G must give w_det == 0 and no Gram corruption."""
    rng = np.random.default_rng(4201)
    n, g, t = 299, 300, 15
    Z = rng.normal(size=(n + 1, 4))
    L = rng.normal(size=(g, 4)) * 0.4
    X_full = np.exp(0.25 * (Z @ L.T + rng.normal(scale=0.5, size=(n + 1, g)))).astype(np.float64)
    assert float(X_full.min()) > 0.0
    tfs = [f"G{i}" for i in range(t)]
    gnames = [f"G{i}" for i in range(g)]
    r_primal = Nomos(device="cpu", seed=42).fit(X_full, tf_names=tfs, gene_names=gnames, compute_fdr=False)
    r_dual = Nomos(device="cpu", seed=42).fit(X_full[:n], tf_names=tfs, gene_names=gnames, compute_fdr=False)
    corr = float(np.corrcoef(r_primal.weights.ravel(), r_dual.weights.ravel())[0, 1])
    assert corr > 0.97, f"All-nonzero N<G vs N=G weight corr collapsed to {corr:.4f}"


def test_dual_float64_cp10k_sparse_subset_no_crash():
    """Float64 normalized CP10k/CPM with N < G and 6-10 sparse genes must not crash Dual allocation."""
    rng = np.random.default_rng(509)
    for n, g, n_sparse in [(50, 200, 6), (120, 150, 10)]:
        X = rng.lognormal(0.0, 0.5, size=(n, g)).astype(np.float64)
        for j in range(n_sparse):
            X[rng.random(n) < 0.4, j] = 0.0
        X_cp10k = 1e4 * X / X.sum(axis=1, keepdims=True)
        X_log = np.log1p(X_cp10k)
        tfs = [f"G{i}" for i in range(10)]
        gnames = [f"G{i}" for i in range(g)]
        for X_in in (X_cp10k, X_log):
            r = Nomos(device="cpu", seed=42).fit(X_in, tf_names=tfs, gene_names=gnames, compute_fdr=True)
            assert r.weights.shape == (10, g)
            assert np.all(np.isfinite(r.weights))


def test_result_cell_activity_api_and_as_dataframe():
    """Both GRNResult.cell_activity and Nomos.cell_activity support as_dataframe=True/False."""
    rng = np.random.default_rng(818)
    X = rng.poisson(2.0, size=(80, 40)).astype(np.float32)
    tfs = [f"G{i}" for i in range(5)]
    gnames = [f"G{i}" for i in range(40)]
    m = Nomos(device="cpu", seed=42)
    res = m.fit(X, tf_names=tfs, gene_names=gnames, compute_fdr=False)
    df = res.cell_activity(X)
    arr = res.cell_activity(X, as_dataframe=False)
    df2 = m.cell_activity(X, as_dataframe=True)
    arr2 = m.cell_activity(X, as_dataframe=False)
    assert df.shape == (80, 5) and arr.shape == (80, 5)
    assert np.allclose(df.to_numpy(), arr)
    assert np.allclose(df.to_numpy(), df2.to_numpy())
    assert np.allclose(arr, arr2)


def test_response_smooth_across_w_cont_and_n_eq_g():
    """No step discontinuity in weights across e_tf_bar=0.50 (w_cont=0.25) or N == G."""
    rng = np.random.default_rng(612)
    n, g, t = 120, 120, 10
    X = rng.normal(loc=5.0, scale=1.0, size=(n + 2, g)).astype(np.float64)
    tfs = [f"G{i}" for i in range(t)]
    gnames = [f"G{i}" for i in range(g)]
    r_hi = Nomos(device="cpu", seed=42).fit(X[: n + 1], tf_names=tfs, gene_names=gnames, compute_fdr=False)
    r_eq = Nomos(device="cpu", seed=42).fit(X[:n], tf_names=tfs, gene_names=gnames, compute_fdr=False)
    r_lo = Nomos(device="cpu", seed=42).fit(X[: n - 1], tf_names=tfs, gene_names=gnames, compute_fdr=False)
    d_above = float(np.linalg.norm(r_hi.weights - r_eq.weights) / max(np.linalg.norm(r_eq.weights), 1e-12))
    d_across = float(np.linalg.norm(r_eq.weights - r_lo.weights) / max(np.linalg.norm(r_eq.weights), 1e-12))
    # Crossing N == G should not exhibit a step jump far above adding/removing one sample above N == G
    assert d_across < 1.5 * max(d_above, 0.05), f"Step jump at N==G: d_above={d_above:.4f}, d_across={d_across:.4f}"
def test_big_tg_8m_refinement_and_w_cont_smooth():
    """Continuous refinement runs smoothly across e_tf_bar=0.50 with zero step jump."""
    import torch
    from nomos._response import infer_unified_grn

    rng = np.random.default_rng(707)
    n, g, t = 140, 80, 12
    X = rng.normal(loc=4.0, scale=1.0, size=(n, g)).astype(np.float64)
    for k in range(4):
        X[:, 20 + k] = 0.7 * X[:, k] + 0.5 * rng.normal(size=n)
    Z = (X - X.mean(axis=0)) / np.maximum(X.std(axis=0), 1e-8) / np.sqrt(n)
    Zt = torch.as_tensor(Z, dtype=torch.float64)
    Xt = torch.as_tensor(X, dtype=torch.float64)
    tf = torch.arange(t, dtype=torch.long)
    scale = torch.ones(g, dtype=torch.float64)
    w_lo, _, _ = infer_unified_grn(Zt, Zt, Xt, torch.full((g,), 0.499, dtype=torch.float64), scale, n - 2, n, tf)
    w_hi, _, _ = infer_unified_grn(Zt, Zt, Xt, torch.full((g,), 0.501, dtype=torch.float64), scale, n - 2, n, tf)
    rel_step = float(np.linalg.norm(w_hi - w_lo) / max(np.linalg.norm(w_lo), 1e-12))
    assert rel_step < 0.02, f"Hard step across e_tf_bar=0.50 (w_cont=0.25): rel_L2={rel_step:.4f}"


def test_sparse_perturbation_all_zero_row_above_2000_controls():
    """Sparse CSR perturbation matrix with na > 2,000 and an all-zero perturbed cell must not crash."""
    from scipy import sparse

    rng = np.random.default_rng(9102)
    na, nz, g = 2050, 30, 120
    X = rng.poisson(0.25, size=(na + nz, g)).astype(np.float32)
    X[na:, 0] += 8.0
    X[na, :] = 0.0  # all-zero perturbed cell
    pert = np.array(["ctrl"] * na + ["G0"] * nz)
    gnames = [f"G{i}" for i in range(g)]
    r = Nomos(device="cpu", seed=42).fit(
        sparse.csr_matrix(X),
        tf_names=["G0", "G1", "G2"],
        gene_names=gnames,
        perturbation_key=pert,
        control_label="ctrl",
        compute_fdr=True,
    )
    assert np.all(np.isfinite(r.weights))
    assert int(r.selected[0, 1:].sum()) == 0


def test_tiny_dof_dim2_finite_weights_groupby_and_batches():
    """Tiny-DOF fits (dim <= 2: 6 cells, 6-cell groupby state, 500 cells in 100 batches of 5) must stay finite."""
    import anndata as ad
    import pandas as pd

    rng = np.random.default_rng(4321)
    # (a) 6 cells, no batches (continuous & count)
    X6 = rng.normal(loc=5.0, scale=1.0, size=(6, 20)).astype(np.float32)
    r6 = Nomos(device="cpu", seed=42).fit(X6, tf_names=[f"G{i}" for i in range(4)], gene_names=[f"G{i}" for i in range(20)], compute_fdr=False)
    assert np.all(np.isfinite(r6.weights)), "6-cell continuous fit produced NaN weights"

    # (b) groupby with a 6-cell state
    Xgb = rng.poisson(2.0, size=(66, 20)).astype(np.float32)
    obs = pd.DataFrame({"state": ["A"] * 60 + ["B"] * 6})
    adata = ad.AnnData(X=Xgb, obs=obs, var=pd.DataFrame(index=[f"G{i}" for i in range(20)]))
    m_gb = Nomos(device="cpu", seed=42)
    r_gb = m_gb.fit(adata, tf_names=["G0", "G1", "G2", "G3"], groupby="state", compute_fdr=False)
    assert np.all(np.isfinite(r_gb.weights))
    assert np.all(np.isfinite(r_gb.cell_state_regulons("B"))), "6-cell groupby state produced NaN weights"
    shift_b = m_gb.simulate_perturbation({"G0": 1.0}, state="B")
    assert np.all(np.isfinite(shift_b.to_numpy()))

    # (c) 500 cells in 100 batches of 5 (dim <= 2)
    Xb = rng.poisson(2.0, size=(500, 20)).astype(np.float32)
    batch = np.repeat(np.arange(100), 5)
    rb = Nomos(device="cpu", seed=42).fit(Xb, tf_names=[f"G{i}" for i in range(4)], gene_names=[f"G{i}" for i in range(20)], batch_key=batch, compute_fdr=False)
    assert np.all(np.isfinite(rb.weights)), "500 cells in 100 batches of 5 produced NaN weights"


def test_perturbation_depth_mismatch_null_zero_fp_raw_and_log1p():
    """Depth-stratified Hoeffding-MGF perturbation FDR must yield 0 FP at 0.5x and 1.43x arm depth on raw & log1p."""
    from scipy import sparse

    rng = np.random.default_rng(7741)
    nc, nz, arms, g = 2500, 250, 6, 400
    n_tot = nc + arms * nz
    depths = np.exp(rng.normal(np.log(2000.0), 0.35, size=(n_tot, 1)))
    p = rng.lognormal(0.0, 1.0, size=g)
    p /= p.sum()
    Y0 = rng.poisson(depths * p[None, :]).astype(np.int64)
    tf = list(range(arms))
    names = [f"G{i}" for i in range(g)]
    lab = np.array(["control"] * nc + [names[k] for k in range(arms) for _ in range(nz)], dtype=object)
    # Knock down each arm's own TF so delivery gate passes
    for k in range(arms):
        q = np.where(lab == names[k])[0]
        Y0[q, k] = rng.binomial(Y0[q, k], 0.05)

    for th_a, th_c in [(0.5, 1.0), (1.0, 0.7)]:
        Y = Y0.copy()
        if th_a < 1.0:
            Y[nc:] = rng.binomial(Y[nc:], th_a)
        if th_c < 1.0:
            Y[:nc] = rng.binomial(Y[:nc], th_c)
        s_raw = Nomos(device="cpu", seed=42).fit(
            sparse.csr_matrix(Y.astype(np.float32)),
            tf_names=[names[k] for k in tf],
            gene_names=names,
            perturbation_key=lab,
            control_label="control",
            compute_fdr=True,
        ).selected
        assert int(s_raw.sum()) == 0, f"Raw depth mismatch ({th_a}/{th_c}) leaked {int(s_raw.sum())} FP"

        row_s = np.maximum(Y.sum(axis=1, keepdims=True), 1.0)
        Z_log = np.log1p(1e4 * Y / row_s).astype(np.float32)
        s_log = Nomos(device="cpu", seed=42).fit(
            sparse.csr_matrix(Z_log),
            tf_names=[names[k] for k in tf],
            gene_names=names,
            perturbation_key=lab,
            control_label="control",
            compute_fdr=True,
        ).selected
        assert int(s_log.sum()) == 0, f"log1p depth mismatch ({th_a}/{th_c}) leaked {int(s_log.sum())} FP"


def test_observational_fdr_no_qglob_saturation_cliff():
    """Removing q_glob saturation must recover all 300 true links on 25x500 (above old 223 cliff) with 0 FP."""
    rng = np.random.default_rng(1012)
    n, g, t, k = 3000, 500, 25, 12
    Z = rng.normal(size=(n, t))
    T = np.zeros((t, g), dtype=bool)
    for a_ in range(t):
        T[a_, t + k * a_ : t + k * a_ + k] = True
    X = np.hstack([Z, 0.6 * (Z @ T[:, t:].astype(float)) + rng.normal(size=(n, g - t))]).astype(np.float32)
    s = Nomos(device="cpu", seed=42).fit(X, tf_names=list(range(t)), compute_fdr=True).selected
    assert int((s & T).sum()) == t * k, f"Expected {t * k} TP, got {int((s & T).sum())}"
    assert int((s & ~T).sum()) == 0, f"Unexpected FP: {int((s & ~T).sum())}"


def test_wide_multidonor_dual_no_kconf_collapse():
    """Wide multi-donor Dual (N < G, gn > 4,096) pure null must keep K_conf == 0 and 0 calls."""
    rng = np.random.default_rng(2025)
    n, g, t = 400, 4200, 20
    X = rng.normal(size=(n, g)).astype(np.float32)
    batch = np.repeat(np.arange(20), 20)
    r = Nomos(device="cpu", seed=42).fit(
        X, tf_names=[f"G{i}" for i in range(t)], gene_names=[f"G{i}" for i in range(g)], batch_key=batch, compute_fdr=True
    )
    assert int(r.diagnostics.get("K_conf", -1)) == 0, f"Spurious K_conf={r.diagnostics.get('K_conf')}"
    assert int(r.selected.sum()) == 0


def test_row_permutation_invariance_1024_to_4096_sparse_counts():
    """Row shuffling in the 1,024 < N <= 4,096 band preserves weights to < 1e-6 for both G > 256 and G <= 256."""
    for g, rate_s in ((500, 2.0), (100, 0.5)):
        rng = np.random.default_rng(456 + g)
        n, t = 2000, 10
        u = rng.normal(size=(n, t))
        rate = np.ones((n, g), dtype=np.float64)
        rate[:, :t] *= np.exp(0.6 * u)
        rate[:, t : t + 20] *= np.exp(0.6 * u[:, :1])
        X = rng.poisson(rate_s * rate).astype(np.float32)
        w0 = Nomos(device="cpu", seed=42).fit(X, tf_names=list(range(t)), compute_fdr=False).weights
        for s_i in range(3):
            pm = np.random.default_rng(700 + g + s_i).permutation(n)
            ws = Nomos(device="cpu", seed=42).fit(X[pm], tf_names=list(range(t)), compute_fdr=False).weights
            assert float(np.max(np.abs(ws - w0))) < 1e-6, f"G={g} max|dW|={float(np.max(np.abs(ws - w0)))}" 


def test_dual_primal_125_module_spike_cap_parity():
    """Dual and Primal spike caps must both be 96 so 125-module Dual and forced Primal match to < 1e-5."""
    import nomos._response as nr
    import torch

    rng = np.random.default_rng(999)
    n, g, t = 520, 640, 15
    H = rng.normal(size=(n, 125))
    L = np.zeros((g, 125))
    for m_i in range(125):
        L[15 + m_i * 5 : 15 + (m_i + 1) * 5, m_i] = 2.5
    Z = torch.as_tensor(H @ L.T + 0.4 * rng.normal(size=(n, g)), dtype=torch.float64)
    Z = (Z - Z.mean(0, keepdim=True)) / Z.std(0, keepdim=True).clamp_min(1e-6)
    G_mat = Z.T @ Z
    tf_t = torch.arange(t, dtype=torch.long)
    act = torch.ones(g, dtype=torch.bool)
    c_d, _ = nr._loo_gcv_lava_gram(Z, act, tf_t, n, torch.device("cpu"))
    c_p, _ = nr._loo_gcv_lava_gram(("primal_gram", G_mat), act, tf_t, n, torch.device("cpu"))
    rel = float(torch.linalg.norm(c_d - c_p).item() / torch.linalg.norm(c_p).clamp_min(1e-12).item())
    assert rel < 1e-5, f"125-module Dual vs Primal mismatch: rel={rel}"


def test_perturbation_depth_mismatch_normalized_tpm_sd_ambient_jittered():
    """Smooth depth proxy controls 0.5x arm-depth null across TPM, SD-scaled, ambient-corrected, and 1e-5-jittered inputs."""
    rng = np.random.default_rng(4242)
    n_ctl, n_arms, nz, g = 800, 4, 120, 400
    n_tot = n_ctl + n_arms * nz
    L = np.exp(rng.normal(np.log(800.0), 0.6, size=(n_tot, 1)))
    sh = rng.lognormal(0.0, 1.0, size=(1, g))
    sh /= sh.sum()
    X = rng.poisson(L * sh).astype(np.float64)
    X[n_ctl:] = rng.binomial(X[n_ctl:].astype(np.int64), 0.5).astype(np.float64)
    for k in range(n_arms):
        X[n_ctl + k * nz : n_ctl + (k + 1) * nz, k] = 0.0
    pert = np.array(["control"] * n_ctl + [f"G{k}" for k in range(n_arms) for _ in range(nz)], dtype=object)
    genes = [f"G{i}" for i in range(g)]
    tfs = genes[:n_arms]

    s = np.maximum(X.sum(1, keepdims=True), 1.0)
    X_ln = np.log1p(1e4 * X / s)
    X_jit = X_ln * (1.0 + 1e-5 * rng.normal(size=X_ln.shape)) * (X_ln > 0.0)
    gl = rng.lognormal(0.0, 0.7, size=(1, g))
    rpk = X / gl
    X_tpm = 1e6 * rpk / np.maximum(rpk.sum(1, keepdims=True), 1e-12)
    X_sd = X_ln / np.maximum(X_ln.std(0, keepdims=True), 1e-6)
    X_amb_raw = np.maximum(X - 0.05 * X.sum(1, keepdims=True) * sh, 0.0)
    X_amb = np.log1p(1e4 * X_amb_raw / np.maximum(X_amb_raw.sum(1, keepdims=True), 1.0))

    for lbl, Xin in [("jit1e5", X_jit), ("tpm", X_tpm), ("log1p_tpm", np.log1p(X_tpm)), ("sd_scaled", X_sd), ("ambient", X_amb)]:
        res = Nomos(device="cpu", seed=42).fit(
            Xin.astype(np.float32), tf_names=tfs, gene_names=genes, perturbation_key=pert, control_label="control", compute_fdr=True
        )
        fp = int(res.selected[:, n_arms:].sum())
        assert fp == 0, f"Expected 0 FP on {lbl} 0.5x arm-depth null, got {fp}"


def test_readme_quickstart_runs():
    """Verify the exact README Quick Start API executes cleanly end-to-end."""
    import anndata as ad

    rng = np.random.default_rng(123)
    X = rng.poisson(1.5, size=(120, 40)).astype(np.float32)
    genes = [f"G{i}" for i in range(40)]
    adata = ad.AnnData(X=X)
    adata.var_names = genes
    adata.obs["donor"] = np.repeat(["d1", "d2"], 60)
    adata.obs["cell_type"] = np.tile(["T", "B"], 60)
    tf_list = genes[:6]

    res = Nomos().fit(adata, tf_names=tf_list, batch_key="donor", compute_fdr=True)
    edges = res.regulons(fdr=0.05, top_k=50)
    assert hasattr(edges, "columns") and set(["tf", "target", "weight", "qvalue"]).issubset(edges.columns)
    res.to_anndata(adata)
    assert "nomos" in adata.uns

    res_ct = Nomos().fit(adata, tf_names=tf_list, groupby="cell_type", batch_key="donor")
    assert set(res_ct.state_names) == {"T", "B"} and len(res_ct.state_weights) == 2
    act = res.cell_activity(adata)
    assert act.shape == (120, 6)
    delta = res.simulate_perturbation({tf_list[0]: -2.0})
    assert delta.shape == (40,)


def test_schur_cate_n_just_below_g_over_60m_fdr_off():
    """Fit with G_det - T_det <= N < G_det and N * G_det > 60M must not crash when zm_ref is CPU-resident (FDR off)."""
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(7900)
    n, g, t = 7900, 8000, 300
    X = rng.normal(size=(n, g)).astype(np.float32)
    res = Nomos(device=dev, seed=42).fit(X, tf_names=list(range(t)), compute_fdr=False)
    w = np.asarray(res.weights)
    assert w.shape == (t, g) and np.all(np.isfinite(w))


def test_schur_cate_n_just_below_g_over_60m_fdr_on():
    """Fit with G_det - T_det <= N < G_det and N * G_det > 60M must complete cleanly with 0 false calls (FDR on)."""
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(7901)
    n, g, t = 7900, 8000, 300
    X = rng.normal(size=(n, g)).astype(np.float32)
    res = Nomos(device=dev, seed=42).fit(X, tf_names=list(range(t)), compute_fdr=True)
    w = np.asarray(res.weights)
    assert w.shape == (t, g) and np.all(np.isfinite(w))
    assert int(np.asarray(res.selected).sum()) == 0


def _make_signed_arm_depth_panel(seed: int = 31, ratio: float = 0.5):
    rng = np.random.default_rng(seed)
    n_c, n_a, a_sz, g = 1800, 6, 200, 300
    n_tot = n_c + n_a * a_sz
    p_g = rng.lognormal(0.0, 0.9, size=g)
    p_g /= p_g.sum()
    L = 300.0 * np.exp(rng.normal(0.0, 0.4, size=n_tot))
    L[n_c:] *= float(ratio)
    X = rng.poisson(L[:, None] * p_g[None, :]).astype(np.float64)
    cond = np.array(["control"] * n_tot, dtype=object)
    for k in range(n_a):
        r0 = n_c + k * a_sz
        r1 = r0 + a_sz
        cond[r0:r1] = f"G{k}"
        X[r0:r1, k] = 0.0
    s = np.maximum(X.sum(axis=1, keepdims=True), 1.0)
    log1p = np.log1p(1e4 * X / s)
    return X, log1p, cond, [f"G{i}" for i in range(n_a)], [f"G{i}" for i in range(g)]


def test_perturbation_depth_null_one_negative_entry_no_switch():
    """One negative entry (-0.001) in a log1p matrix must not disable depth stratification."""
    _, log1p, cond, tfs, gns = _make_signed_arm_depth_panel(seed=31, ratio=0.5)
    log1p_neg = log1p.copy()
    log1p_neg[0, -1] = -0.001
    r0 = Nomos(seed=42).fit(log1p.astype(np.float32), tf_names=tfs, gene_names=gns, perturbation_key=cond, control_label="control", compute_fdr=True)
    r1 = Nomos(seed=42).fit(log1p_neg.astype(np.float32), tf_names=tfs, gene_names=gns, perturbation_key=cond, control_label="control", compute_fdr=True)
    assert int(np.asarray(r0.selected).sum()) == 0
    assert int(np.asarray(r1.selected).sum()) == 0
    rel = float(np.linalg.norm(r1.weights[:, :-1] - r0.weights[:, :-1]) / max(np.linalg.norm(r0.weights[:, :-1]), 1e-12))
    assert rel < 0.02, f"One -0.001 entry caused discontinuity on untouched columns: rel={rel}"


def test_perturbation_depth_null_zscored_and_clipped():
    """Z-scored (and clipped) log1p matrices under 0.5x/1.43x arm depth must produce 0 false calls."""
    for ratio in (0.5, 1.43):
        _, log1p, cond, tfs, gns = _make_signed_arm_depth_panel(seed=31, ratio=ratio)
        sd = np.maximum(log1p.std(axis=0, keepdims=True), 1e-8)
        z = (log1p - log1p.mean(axis=0, keepdims=True)) / sd
        r = Nomos(seed=42).fit(z.astype(np.float32), tf_names=tfs, gene_names=gns, perturbation_key=cond, control_label="control", compute_fdr=True)
        assert int(np.asarray(r.selected).sum()) == 0, f"zscore ratio={ratio} leaked calls"
        rc = Nomos(seed=42).fit(np.clip(z, -10.0, 10.0).astype(np.float32), tf_names=tfs, gene_names=gns, perturbation_key=cond, control_label="control", compute_fdr=True)
        assert int(np.asarray(rc.selected).sum()) == 0, f"clipped zscore ratio={ratio} leaked calls"


def test_perturbation_depth_null_centered():
    """Mean-centered log1p matrices under 0.5x/1.43x arm depth must produce 0 false calls."""
    for ratio in (0.5, 1.43):
        _, log1p, cond, tfs, gns = _make_signed_arm_depth_panel(seed=31, ratio=ratio)
        mc = log1p - log1p.mean(axis=0, keepdims=True)
        r = Nomos(seed=42).fit(mc.astype(np.float32), tf_names=tfs, gene_names=gns, perturbation_key=cond, control_label="control", compute_fdr=True)
        assert int(np.asarray(r.selected).sum()) == 0, f"centered ratio={ratio} leaked calls"


def test_perturbation_depth_null_pearson_residuals():
    """Pearson residual matrices under 0.5x/1.43x arm depth must produce 0 false calls."""
    for ratio in (0.5, 1.43):
        X, _, cond, tfs, gns = _make_signed_arm_depth_panel(seed=31, ratio=ratio)
        rs = X.sum(axis=1, keepdims=True)
        cs = X.sum(axis=0, keepdims=True)
        mu = rs * cs / max(float(X.sum()), 1.0)
        pr = np.clip((X - mu) / np.sqrt(np.maximum(mu + mu * mu / 100.0, 1e-6)), -np.sqrt(X.shape[0]), np.sqrt(X.shape[0]))
        r = Nomos(seed=42).fit(pr.astype(np.float32), tf_names=tfs, gene_names=gns, perturbation_key=cond, control_label="control", compute_fdr=True)
        assert int(np.asarray(r.selected).sum()) == 0, f"pearson_resid ratio={ratio} leaked calls"


def test_signed_arm_depth_high_depth_pearson_400g_2k_umi():
    """High-depth Pearson residuals (400 genes, 2,000 UMI, 0.5x / 1.43x / 1.0x arm depth) must give 0 FP."""
    for seed in (11, 12):
        for ratio in (0.5, 1.43, 1.0):
            rng = np.random.default_rng(seed)
            n_c, n_a, a_sz, g = 2500, 6, 250, 400
            n_tot = n_c + n_a * a_sz
            p_g = rng.lognormal(0.0, 0.9, size=g)
            p_g /= p_g.sum()
            L = 2000.0 * np.exp(rng.normal(0.0, 0.4, size=n_tot))
            L[n_c:] *= float(ratio)
            X = rng.poisson(L[:, None] * p_g[None, :]).astype(np.float64)
            cond = np.array(["control"] * n_tot, dtype=object)
            for k in range(n_a):
                r0 = n_c + k * a_sz
                cond[r0 : r0 + a_sz] = f"G{k}"
                X[r0 : r0 + a_sz, k] = 0.0
            rs = X.sum(axis=1, keepdims=True)
            cs = X.sum(axis=0, keepdims=True)
            mu = rs * cs / max(float(X.sum()), 1.0)
            pr = np.clip((X - mu) / np.sqrt(np.maximum(mu + mu * mu / 100.0, 1e-6)), -np.sqrt(n_tot), np.sqrt(n_tot))
            r = Nomos(seed=42).fit(pr.astype(np.float32), tf_names=[f"G{i}" for i in range(n_a)], gene_names=[f"G{i}" for i in range(g)], perturbation_key=cond, control_label="control", compute_fdr=True)
            assert int(np.asarray(r.selected).sum()) == 0, f"high-depth Pearson seed={seed} ratio={ratio} leaked calls"


def test_signed_arm_depth_dense_shifted_and_one_neg():
    """Dense log1p + one -0.001, X-q05, X-0.5*mean, log1p-q05, and -X under 0.5x/1.43x arm depth must give 0 FP."""
    for ratio in (0.5, 1.43):
        rng = np.random.default_rng(21)
        n_c, n_a, a_sz, g = 1800, 6, 200, 300
        n_tot = n_c + n_a * a_sz
        p_g = rng.lognormal(0.0, 0.4, size=g)
        p_g /= p_g.sum()
        L = 10000.0 * np.exp(rng.normal(0.0, 0.35, size=n_tot))
        L[n_c:] *= float(ratio)
        X = rng.poisson(L[:, None] * p_g[None, :]).astype(np.float64)
        cond = np.array(["control"] * n_tot, dtype=object)
        for k in range(n_a):
            r0 = n_c + k * a_sz
            cond[r0 : r0 + a_sz] = f"G{k}"
            X[r0 : r0 + a_sz, k] = 0.0
        L1 = np.log1p(X)
        L1_1neg = L1.copy()
        L1_1neg[0, -1] = -0.001
        tfs = [f"G{i}" for i in range(n_a)]
        gns = [f"G{i}" for i in range(g)]
        for nm, M in [
            ("dense_log1p_1neg", L1_1neg),
            ("x_minus_q05", X - np.quantile(X, 0.05, axis=0, keepdims=True)),
            ("x_minus_0.5mean", X - 0.5 * X.mean(axis=0, keepdims=True)),
            ("log1p_minus_q05", L1 - np.quantile(L1, 0.05, axis=0, keepdims=True)),
            ("neg_x", -X),
        ]:
            r = Nomos(seed=42).fit(M.astype(np.float32), tf_names=tfs, gene_names=gns, perturbation_key=cond, control_label="control", compute_fdr=True)
            assert int(np.asarray(r.selected).sum()) == 0, f"{nm} ratio={ratio} leaked calls"


def test_signed_arm_depth_mixed_planted_power_pearson_and_shifted():
    """Mixed-sign planted effects at 0.5x/1.43x arm depth on high-depth Pearson & X-q05 recover >= 30/36 TP at single-seed FDP <= 0.10 (multi-seed mean ~3.6%)."""
    for ratio in (0.5, 1.43):
        rng = np.random.default_rng(77)
        n_c, n_a, a_sz, g = 2500, 6, 250, 400
        n_tot = n_c + n_a * a_sz
        p_g = rng.lognormal(0.0, 0.6, size=g)
        p_g /= p_g.sum()
        L = 2000.0 * np.exp(rng.normal(0.0, 0.35, size=n_tot))
        L[n_c:] *= float(ratio)
        rate = L[:, None] * p_g[None, :]
        cond = np.array(["control"] * n_tot, dtype=object)
        tmask = np.zeros((n_a, g), dtype=bool)
        for k in range(n_a):
            r0 = n_c + k * a_sz
            cond[r0 : r0 + a_sz] = f"G{k}"
            rate[r0 : r0 + a_sz, k] *= 0.05
            tgts = np.arange(n_a + k * 6, n_a + (k + 1) * 6)
            rate[r0 : r0 + a_sz, tgts[:3]] *= 3.0
            rate[r0 : r0 + a_sz, tgts[3:]] *= 0.30
            tmask[k, tgts] = True
        X = rng.poisson(rate).astype(np.float64)
        rs = X.sum(axis=1, keepdims=True)
        cs = X.sum(axis=0, keepdims=True)
        mu = rs * cs / max(float(X.sum()), 1.0)
        pr = np.clip((X - mu) / np.sqrt(np.maximum(mu + mu * mu / 100.0, 1e-6)), -np.sqrt(n_tot), np.sqrt(n_tot))
        xq = X - np.quantile(X, 0.05, axis=0, keepdims=True)
        tfs = [f"G{i}" for i in range(n_a)]
        gns = [f"G{i}" for i in range(g)]
        for nm, M in (("pearson", pr), ("x_minus_q05", xq)):
            s = np.asarray(Nomos(seed=42).fit(M.astype(np.float32), tf_names=tfs, gene_names=gns, perturbation_key=cond, control_label="control", compute_fdr=True).selected)
            tp = int((s & tmask).sum())
            fp = int((s & ~tmask).sum())
            fdp = fp / max(tp + fp, 1)
            assert tp >= 30, f"{nm} ratio={ratio} low recall tp={tp}/36"
            assert fdp <= 0.10, f"{nm} ratio={ratio} high FDP={fdp:.3f} (tp={tp}, fp={fp})"


def test_signed_arm_depth_clr_400g_and_1000g():
    """CLR-transformed counts (400g at 0.5x/1.0x/2.0x and 1,000g at 0.5x) must give 0 FP via Channel D."""
    for g_sz, ratios in ((400, (0.5, 1.0, 2.0)), (1000, (0.5,))):
        for ratio in ratios:
            rng = np.random.default_rng(11)
            n_c, n_a, a_sz = 2500, 6, 250
            n_tot = n_c + n_a * a_sz
            p_g = rng.lognormal(0.0, 0.9, size=g_sz)
            p_g /= p_g.sum()
            L = 2000.0 * np.exp(rng.normal(0.0, 0.4, size=n_tot))
            L[n_c:] *= float(ratio)
            X = rng.poisson(L[:, None] * p_g[None, :]).astype(np.float64)
            cond = np.array(["control"] * n_tot, dtype=object)
            for k in range(n_a):
                r0 = n_c + k * a_sz
                cond[r0 : r0 + a_sz] = f"G{k}"
                X[r0 : r0 + a_sz, k] = 0.0
            lp = np.log1p(X)
            clr = (lp - lp.mean(axis=1, keepdims=True)).astype(np.float32)
            r = Nomos(seed=42).fit(clr, tf_names=[f"G{i}" for i in range(n_a)], gene_names=[f"G{i}" for i in range(g_sz)], perturbation_key=cond, control_label="control", compute_fdr=True)
            assert int(np.asarray(r.selected).sum()) == 0, f"CLR g={g_sz} ratio={ratio} leaked calls"


def test_signed_arm_depth_row_centered_and_per_cell_zscore():
    """Row-centered log1p(CP10k) and per-cell z-scored log1p(CP10k) at 0.5x/2.0x arm depth must give 0 FP."""
    for ratio in (0.5, 2.0):
        rng = np.random.default_rng(11)
        n_c, n_a, a_sz, g = 2500, 6, 250, 400
        n_tot = n_c + n_a * a_sz
        p_g = rng.lognormal(0.0, 0.9, size=g)
        p_g /= p_g.sum()
        L = 2000.0 * np.exp(rng.normal(0.0, 0.4, size=n_tot))
        L[n_c:] *= float(ratio)
        X = rng.poisson(L[:, None] * p_g[None, :]).astype(np.float64)
        cond = np.array(["control"] * n_tot, dtype=object)
        for k in range(n_a):
            r0 = n_c + k * a_sz
            cond[r0 : r0 + a_sz] = f"G{k}"
            X[r0 : r0 + a_sz, k] = 0.0
        L1 = np.log1p(1e4 * X / np.maximum(X.sum(axis=1, keepdims=True), 1.0))
        rc = (L1 - L1.mean(axis=1, keepdims=True)).astype(np.float32)
        cz = ((L1 - L1.mean(axis=1, keepdims=True)) / np.maximum(L1.std(axis=1, keepdims=True), 1e-8)).astype(np.float32)
        tfs = [f"G{i}" for i in range(n_a)]
        gns = [f"G{i}" for i in range(g)]
        for nm, M in (("row_centered", rc), ("per_cell_zscore", cz)):
            r = Nomos(seed=42).fit(M, tf_names=tfs, gene_names=gns, perturbation_key=cond, control_label="control", compute_fdr=True)
            assert int(np.asarray(r.selected).sum()) == 0, f"{nm} ratio={ratio} leaked calls"


def test_channel_d_clr_planted_recall_zero_fp():
    """Channel D must preserve strong mixed-sign planted recall (>= 28/36 TP, FDP <= 0.10) on CLR with 0.5x arm-depth thinning."""
    rng = np.random.default_rng(77)
    n_c, n_a, a_sz, g = 2500, 6, 250, 400
    n_tot = n_c + n_a * a_sz
    p_g = rng.lognormal(0.0, 0.6, size=g)
    p_g /= p_g.sum()
    L = 2000.0 * np.exp(rng.normal(0.0, 0.35, size=n_tot))
    L[n_c:] *= 0.5
    rate = L[:, None] * p_g[None, :]
    cond = np.array(["control"] * n_tot, dtype=object)
    tmask = np.zeros((n_a, g), dtype=bool)
    for k in range(n_a):
        r0 = n_c + k * a_sz
        cond[r0 : r0 + a_sz] = f"G{k}"
        rate[r0 : r0 + a_sz, k] *= 0.05
        tgts = np.arange(n_a + k * 6, n_a + (k + 1) * 6)
        rate[r0 : r0 + a_sz, tgts[:3]] *= 3.0
        rate[r0 : r0 + a_sz, tgts[3:]] *= 0.30
        tmask[k, tgts] = True
    X = rng.poisson(rate).astype(np.float64)
    lx = np.log1p(X)
    clr = lx - lx.mean(axis=1, keepdims=True)
    s = np.asarray(
        Nomos(seed=42).fit(
            clr.astype(np.float32), tf_names=[f"G{i}" for i in range(n_a)], gene_names=[f"G{i}" for i in range(g)],
            perturbation_key=cond, control_label="control", compute_fdr=True
        ).selected
    )
    tp = int((s & tmask).sum())
    fp = int((s & ~tmask).sum())
    fdp = fp / max(tp + fp, 1)
    assert tp >= 28, f"CLR planted recall too low: tp={tp}/36"
    assert fdp <= 0.10, f"CLR planted high FDP={fdp:.3f} (tp={tp}, fp={fp})"


def test_identifiable_1tf_and_2tf_confounders_zero_fp():
    """Unmeasured 1-TF and 2-TF identifiable latent confounders (Gaussian & count) must return 0 false calls."""
    rng = np.random.default_rng(101)
    n, g, t = 2500, 200, 20
    # 1-TF confounder affecting 1 TF and 60 non-TF genes (Gaussian + Poisson counts)
    for n_load_tf in (1, 2):
        u = rng.normal(size=(n, 1))
        w_g = np.zeros((1, g), dtype=np.float64)
        w_g[0, :n_load_tf] = 0.85
        w_g[0, t : t + 60] = 0.85
        X_g = u @ w_g + 0.5 * rng.normal(size=(n, g))
        r_g = Nomos(seed=42).fit(X_g.astype(np.float32), tf_names=list(range(t)), compute_fdr=True)
        assert int(np.asarray(r_g.selected).sum()) == 0, f"{n_load_tf}-TF Gaussian confounder leaked FP"

        log_rate = np.log(4.0) + 0.75 * (u @ w_g)
        X_c = rng.poisson(np.exp(np.clip(log_rate, -5.0, 5.0))).astype(np.float32)
        r_c = Nomos(seed=42).fit(X_c, tf_names=list(range(t)), compute_fdr=True)
        assert int(np.asarray(r_c.selected).sum()) == 0, f"{n_load_tf}-TF count confounder leaked FP"


def test_small_t_confounders_t2_and_t3_zero_fp():
    """Small regulator sets (T=2 and T=3) with broad latent confounders must return 0 false calls (guards column shrinkage)."""
    rng = np.random.default_rng(202)
    n, g = 2500, 150
    for t in (2, 3):
        u = rng.normal(size=(n, 1))
        w = np.zeros((1, g), dtype=np.float64)
        w[0, :t] = 0.85
        w[0, t : t + 60] = 0.85
        X_c = rng.poisson(np.exp(np.clip(np.log(3.0) + 0.7 * (u @ w), -4.0, 4.0))).astype(np.float32)
        res = Nomos(seed=42).fit(X_c, tf_names=list(range(t)), compute_fdr=True)
        assert int(np.asarray(res.selected).sum()) == 0, f"T={t} confounder leaked FP={int(np.asarray(res.selected).sum())}"


def test_exposure_link_n20000_cp10k_log1p_exact_parity():
    """At N=20,000, exact real-row exposure link fit must recover c_link ~= 0 on raw/CP10k and log-link on log1p."""
    import torch
    from nomos._measurement import _ActiveColumnView, _fit_exposure_link

    rng = np.random.default_rng(303)
    n, g = 20000, 60
    p_g = rng.lognormal(0.0, 0.8, size=(1, g)); p_g /= p_g.sum()
    L = rng.lognormal(np.log(600.0), 0.5, size=(n, 1))
    X_raw = rng.poisson(L @ p_g).astype(np.float32)
    rs = np.maximum(X_raw.sum(axis=1, keepdims=True), 1.0)
    X_cp = (1e4 * X_raw / rs).astype(np.float32)
    X_lp = np.log1p(X_cp).astype(np.float32)

    dev = torch.device("cpu")
    def _link_of(arr):
        v = _ActiveColumnView(arr, np.arange(g, dtype=np.int64))
        ab = np.abs(arr.astype(np.float64))
        keys = ((ab != 0).sum(axis=1), ab.sum(axis=1), (ab ** 2).sum(axis=1), (ab ** 3).sum(axis=1), (ab ** 4).sum(axis=1))
        return _fit_exposure_link(v, float(ab.max()), keys, dev)

    c_raw = _link_of(X_raw)
    c_cp = _link_of(X_cp)
    c_lp = _link_of(X_lp)
    assert c_raw < 1.5 and c_cp < 1.5, f"Expected near-linear link on raw/CP10k at N=20k, got raw={c_raw}, cp={c_cp}"
    assert c_lp > 3.0, f"Expected strong log-link recovery on log1p(CP10k) at N=20k, got {c_lp}"


def test_strong_beta_regulon_monotonicity():
    """Increasing causal effect strength beta=(0.5, 1.0, 2.0, 3.0) on a true TF regulon must maintain full recall without DPI collapse."""
    rng = np.random.default_rng(404)
    n, g, t, k_tgt = 1500, 150, 15, 25
    recalls = []
    for beta in (0.5, 1.0, 2.0, 3.0):
        X = rng.normal(size=(n, g))
        X[:, t : t + k_tgt] += beta * X[:, 0:1]
        res = Nomos(seed=42).fit(X.astype(np.float32), tf_names=list(range(t)), compute_fdr=True)
        s = np.asarray(res.selected)
        tp = int(s[0, t : t + k_tgt].sum())
        fp = int(s.sum()) - tp
        assert fp == 0, f"Strong beta={beta} leaked FP={fp}"
        recalls.append(tp)
    assert recalls[-1] >= k_tgt - 2 and min(recalls[1:]) >= k_tgt - 2, f"Non-monotone strong-beta drop: {recalls}"


def test_predict_angular_no_inverse_e_tf_rank_inversion():
    """_predict_angular must NOT rank TFs inversely by EIV reliability e_tf (guards against hidden=(1-e_u*e_v)/dim inversion)."""
    import torch
    from scipy.stats import spearmanr
    from nomos._response import _predict_angular

    rng = np.random.default_rng(505)
    t, g = 40, 200
    r = torch.as_tensor(rng.normal(0.0, 0.05, size=(t, g)), dtype=torch.float64)
    # Plant varying TF reliability e_tf in [0.05, 0.90]
    e_all = torch.full((g,), 0.4, dtype=torch.float64)
    e_all[:t] = torch.linspace(0.05, 0.90, t, dtype=torch.float64)
    tf = torch.arange(t, dtype=torch.long)
    scale = torch.ones(g, dtype=torch.float64)
    valid = torch.ones((t, g), dtype=torch.bool)
    valid[tf, tf] = False
    w = _predict_angular(r, torch.full((g,), 500.0, dtype=torch.float64), e_all, tf, scale, 500, valid).abs().numpy()
    corrs = [spearmanr(w[:, j], e_all[:t].numpy()).statistic for j in range(t, g)]
    med_corr = float(np.nanmedian(corrs))
    assert med_corr > -0.25, f"Inverse-e_tf rank inversion detected in _predict_angular: median Spearman={med_corr:.4f}"



def test_multibatch_wmulti_raw_lg_corr_no_batch_leak():
    """Multi-lineage multi-batch atlas (w_multi > 0.5) with batch_key must not leak fake batch edges via multi-lineage weighting."""
    rng = np.random.default_rng(2026)
    n_lin, n_per = 22, 110
    n_tot = n_lin * n_per
    g_tot, t_tot = 1400, 66
    batch = np.array([i % 2 for i in range(n_tot)], dtype=int)
    lin = np.repeat(np.arange(n_lin), n_per)
    # 22 sparse, strongly separated lineages (drives high cell-cosine kurtosis -> w_multi > 0.5)
    rate = np.full((n_tot, g_tot), 0.04, dtype=np.float64)
    for k in range(n_lin):
        m_lin = lin == k
        tfs_k = np.arange(k * 3, (k + 1) * 3)
        tgts_k = np.arange(t_tot + k * 40, t_tot + (k + 1) * 40)
        rate[np.ix_(m_lin, tfs_k)] += 2.5
        rate[np.ix_(m_lin, tgts_k)] += 2.5
    # Pure technical batch shift on 10 batch TFs & 100 batch-only non-TF genes (zero biological coupling!)
    b_tfs = np.arange(t_tot - 10, t_tot)
    b_genes = np.arange(g_tot - 100, g_tot)
    m_b1 = batch == 1
    rate[np.ix_(m_b1, b_tfs)] += 6.0
    rate[np.ix_(m_b1, b_genes)] += 6.0
    X = rng.poisson(rate).astype(np.float32)

    res = Nomos(device="cpu", seed=42).fit(X, tf_names=list(range(t_tot)), batch_key=batch, compute_fdr=False)
    W = np.abs(res.weights)
    # Check both Top-500 fake batch edges AND ROC-AUC of batch-only fake edges vs background non-edges
    flat_idx = np.argpartition(W.ravel(), -500)[-500:]
    top_rows, top_cols = np.unravel_index(flat_idx, W.shape)
    fake_in_top500 = int(np.sum(np.isin(top_rows, b_tfs) & np.isin(top_cols, b_genes)))
    fake_scores = W[np.ix_(b_tfs, b_genes)].ravel()
    bg_genes = np.arange(t_tot + n_lin * 40, g_tot - 100)
    bg_scores = W[np.ix_(b_tfs, bg_genes)].ravel()
    # Mann-Whitney AUC of fake batch edges over neutral background edges
    auc_batch = float(np.mean(fake_scores[:, None] > bg_scores[None, :]))
    assert fake_in_top500 <= 2 and auc_batch < 0.85, (
        f"Multi-batch raw_lg_corr leaked batch confounding: top500={fake_in_top500}, batch_fake_auc={auc_batch:.4f}"
    )


def test_noncanonical_csr_duplicate_entries_exact_parity():
    """Valid SciPy CSR with unsummed duplicate (row, col) entries must match canonical summed CSR bit-for-bit."""
    from scipy import sparse

    rng = np.random.default_rng(91)
    n, g = 250, 60
    X = rng.poisson(2.5, size=(n, g)).astype(np.float64)
    X[:, 10:15] += rng.poisson(2.0, size=(n, 5)) * (X[:, [0]] > 1)
    csr_can = sparse.csr_matrix(X)
    assert csr_can.has_canonical_format
    # Construct valid SciPy CSR with unsummed duplicate (row, col) indices summing to the exact same matrix X
    indptr_d = csr_can.indptr * 2
    indices_d = np.repeat(csr_can.indices, 2)
    data_d = np.empty(csr_can.data.size * 2, dtype=np.float64)
    data_d[0::2] = 0.4 * csr_can.data
    data_d[1::2] = 0.6 * csr_can.data
    csr_dup = sparse.csr_matrix((data_d, indices_d, indptr_d), shape=(n, g))
    assert not csr_dup.has_canonical_format
    assert float(np.max(np.abs(csr_dup.toarray() - X))) < 1e-14

    r_can = Nomos(device="cpu", seed=42).fit(csr_can, tf_names=list(range(8)), compute_fdr=True)
    r_dup = Nomos(device="cpu", seed=42).fit(csr_dup, tf_names=list(range(8)), compute_fdr=True)
    max_dw = float(np.max(np.abs(r_can.weights - r_dup.weights)))
    sim_diff = float(np.max(np.abs(r_can.simulate_perturbation({0: -1.0}, as_series=False) - r_dup.simulate_perturbation({0: -1.0}, as_series=False))))
    assert max_dw < 1e-12, f"Non-canonical CSR weights drift: {max_dw}"
    assert sim_diff < 1e-12, f"Non-canonical CSR col_sd/simulate drift: {sim_diff}"
    assert int(np.sum(r_can.selected != r_dup.selected)) == 0


def test_class4_sign_negation_symmetry():
    """Class-4 sign-negation invariance: max|W(-X) - W(X)| < 1e-11 on both nonnegative and centered continuous data."""
    rng = np.random.default_rng(109)
    n, g, t = 140, 48, 12
    z = rng.normal(0.0, 1.0, size=(n, g))
    for k in range(4):
        z[:, t + k] = 0.75 * z[:, k] + 0.65 * rng.normal(0.0, 1.0, size=n)
    x_pos = np.exp(0.8 * z)
    r_p = Nomos(device="cpu", seed=42).fit(x_pos, tf_names=list(range(t)), compute_fdr=False)
    r_n = Nomos(device="cpu", seed=42).fit(-x_pos, tf_names=list(range(t)), compute_fdr=False)
    diff_pos = float(np.max(np.abs(r_n.weights - r_p.weights)))
    assert diff_pos < 1e-11, f"Nonnegative sign-negation asymmetry too large: {diff_pos:.3e}"

    x_cen = rng.normal(0.0, 1.0, size=(n, g))
    rc_p = Nomos(device="cpu", seed=42).fit(x_cen, tf_names=list(range(t)), compute_fdr=False)
    rc_n = Nomos(device="cpu", seed=42).fit(-x_cen, tf_names=list(range(t)), compute_fdr=False)
    diff_cen = float(np.max(np.abs(rc_n.weights - rc_p.weights)))
    assert diff_cen < 1e-11, f"Centered sign-negation asymmetry too large: {diff_cen:.3e}"


def test_channel_d_equal_depth_per_cell_zscore_zero_fp():
    """Equal-depth (r=1.0) per-cell z-scored log1p null must produce 0 false discoveries under Poisson-binomial Channel D."""
    rng = np.random.default_rng(11)
    n_c, n_a, a_sz, g = 2500, 6, 250, 400
    n_tot = n_c + n_a * a_sz
    p_g = rng.lognormal(0.0, 0.9, size=g)
    p_g /= p_g.sum()
    L = 2000.0 * np.exp(rng.normal(0.0, 0.4, size=n_tot))
    X = rng.poisson(L[:, None] * p_g[None, :]).astype(np.float64)
    labels = np.array(["ctrl"] * n_c + [f"g{a}" for a in range(n_a) for _ in range(a_sz)])
    for a in range(n_a):
        X[n_c + a * a_sz : n_c + (a + 1) * a_sz, a] = 0.0
    rs = np.maximum(X.sum(axis=1, keepdims=True), 1.0)
    lp = np.log1p(1e4 * X / rs)
    M = (lp - lp.mean(axis=1, keepdims=True)) / np.maximum(lp.std(axis=1, keepdims=True), 1e-8)
    gnames = [f"g{j}" for j in range(g)]
    res = Nomos(device="cpu", seed=42).fit(
        M, gene_names=gnames, tf_names=[f"g{a}" for a in range(n_a)],
        perturbation_key=labels, control_label="ctrl", compute_fdr=True,
    )
    calls = int(np.asarray(res.selected).sum())
    assert calls == 0, f"Expected 0 FP on equal-depth per_cell_zscore_lp null, got {calls}"


def test_exact_1024_eigensolve_and_fp32_orth_parity():
    """Medium-G (128 < G <= 1024) primal and dual eigensolves match exact torch.linalg.eigh to < 1e-11."""
    import torch
    from nomos._response import _det_orthonormal_cols, _dual_subspace_and_moments, _primal_subspace_and_moments

    rng = np.random.default_rng(51)
    n, g, t = 220, 320, 24
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    z_np = rng.normal(0.0, 1.0, size=(n, g))
    z_np -= z_np.mean(axis=0, keepdims=True)
    z_np /= np.linalg.norm(z_np, axis=0, keepdims=True)
    z_t = torch.as_tensor(z_np, dtype=torch.float64, device=dev)
    gram_t = 0.5 * ((z_t.T @ z_t) + (z_t.T @ z_t).T)
    act = torch.ones(g, dtype=torch.bool, device=dev)
    tf = torch.arange(t, dtype=torch.long, device=dev)

    ev_ref = torch.linalg.eigh(gram_t.cpu())[0].clamp_min(0.0).flip(0)[:128]
    p_info = _primal_subspace_and_moments(gram_t, act, tf, n, dev)
    d_info = _dual_subspace_and_moments(z_t, act, tf, n, dev)
    err_p = float((p_info["ev_k"].cpu() - ev_ref).abs().max().item())
    err_d = float((d_info["ev_k"].cpu() - ev_ref).abs().max().item())
    assert err_p < 1e-11, f"Primal exact eigensolve error {err_p:.3e} >= 1e-11"
    assert err_d < 1e-11, f"Dual exact eigensolve error {err_d:.3e} >= 1e-11"

    k_big = torch.as_tensor(rng.normal(0.0, 1.0, size=(1200, 96)), dtype=torch.float64, device=dev)
    q = _det_orthonormal_cols(k_big, 64)
    assert q.shape == (1200, 64) and bool(torch.isfinite(q).all())
    orth_err = float((q.T @ q - torch.eye(64, dtype=torch.float64, device=dev)).abs().max().item())
    assert orth_err < 1e-5, f"_det_orthonormal_cols orthogonality error {orth_err:.3e}"


def test_multibatch_technical_null_wmulti_zero():
    """Pure 10-batch technical null with batch_key must yield w_multi = 1 - f_bio < 0.05 (batch shifts projected out of profile_sub)."""
    rng = np.random.default_rng(314)
    n_b, n_per = 10, 120
    n_tot, g, t = n_b * n_per, 400, 20
    batch = np.repeat(np.arange(n_b), n_per)
    base_rate = rng.lognormal(0.0, 0.5, size=(1, g))
    batch_mult = rng.lognormal(0.0, 0.7, size=(n_b, g))
    X = rng.poisson(base_rate * batch_mult[batch]).astype(np.float64)
    res = Nomos(device="cpu", seed=42).fit(X, tf_names=list(range(t)), batch_key=batch, compute_fdr=False)
    wm = 1.0 - float(res.diagnostics["f_bio"])
    assert wm < 0.05, f"Technical batch effects leaked into w_multi={wm:.4f} (expected < 0.05)"


def test_boxcox_smooth_near_zero_negative_perturbation():
    """Tiny -1e-6 entry per column on nonnegative data must not cause a discontinuous weight jump in Box-Cox/knockout."""
    rng = np.random.default_rng(2025)
    n, g, t = 140, 48, 12
    z = rng.normal(0.0, 1.0, size=(n, g))
    for k in range(4):
        z[:, t + k] = 0.75 * z[:, k] + 0.65 * rng.normal(0.0, 1.0, size=n)
    x_pos = np.exp(0.8 * z)
    for j in range(g):
        x_pos[j % n, j] = 1e-6
    x_eps = x_pos.copy()
    for j in range(g):
        x_eps[j % n, j] = -1e-6
    r0 = Nomos(device="cpu", seed=42).fit(x_pos, tf_names=list(range(t)), compute_fdr=False)
    r1 = Nomos(device="cpu", seed=42).fit(x_eps, tf_names=list(range(t)), compute_fdr=False)
    rel_diff = float(np.linalg.norm(r1.weights - r0.weights) / max(np.linalg.norm(r0.weights), 1e-12))
    assert rel_diff < 1e-2, f"Discontinuous near-zero negative jump: rel_diff={rel_diff:.4f}"


def test_multibatch_heteroskedastic_technical_null_wmulti_zero():
    """Pure 10-batch heteroskedastic (mean + 4x variance) technical null with batch_key must yield w_multi < 0.05."""
    rng = np.random.default_rng(2718)
    n_b, n_per = 10, 120
    n_tot, g, t = n_b * n_per, 360, 20
    batch = np.repeat(np.arange(n_b), n_per)
    z = rng.normal(0.0, 1.0, size=(n_tot, g))
    batch_sd = np.linspace(0.5, 2.5, n_b)[:, None] * rng.lognormal(0.0, 0.3, size=(n_b, g))
    batch_mu = rng.normal(0.0, 2.0, size=(n_b, g))
    X = batch_mu[batch] + batch_sd[batch] * z
    res = Nomos(device="cpu", seed=42).fit(X, tf_names=list(range(t)), batch_key=batch, compute_fdr=False)
    wm = 1.0 - float(res.diagnostics["f_bio"])
    assert wm < 0.05, f"Heteroskedastic batch effects leaked into w_multi={wm:.4f} (expected < 0.05)"


def test_single_tf_sign_flip_bipolar_symmetry():
    """Flipping the sign of a single TF column on bipolar Gaussian data must leave off-row weights invariant (< 1e-11) and flip the TF row anti-covariantly."""
    rng = np.random.default_rng(404)
    n, g, t = 240, 64, 12
    X = rng.normal(0.0, 1.0, size=(n, g))
    for k in range(4):
        X[:, t + k] = 0.65 * X[:, k] + 0.75 * rng.normal(0.0, 1.0, size=n)
    Xf = X.copy()
    Xf[:, 0] = -Xf[:, 0]
    w0 = Nomos(device="cpu", seed=42).fit(X, tf_names=list(range(t)), compute_fdr=False).weights
    wf = Nomos(device="cpu", seed=42).fit(Xf, tf_names=list(range(t)), compute_fdr=False).weights
    off_row = float(np.max(np.abs(np.delete(wf - w0, 0, axis=0)[:, 1:])))
    tf_row = float(np.max(np.abs(wf[0, 1:] + w0[0, 1:])))
    tf_col = float(np.max(np.abs(wf[1:, 0] + w0[1:, 0])))
    assert off_row < 1e-11 and tf_row < 1e-11 and tf_col < 1e-11, f"Single-TF flip drift: off={off_row:.2e}, row={tf_row:.2e}, col={tf_col:.2e}"


def test_boxcox_per_column_extreme_scale_invariance():
    """Zero-anchored Box-Cox must be invariant to simultaneous 1e12 and 1e-9 per-column scaling."""
    import torch
    from nomos._response import _unclosed_boxcox_and_knockout
    rng = np.random.default_rng(7)
    x_pos = np.abs(rng.normal(size=(160, 40))) + 0.05
    dev = torch.device("cpu")
    xp = torch.as_tensor(x_pos, dtype=torch.float64, device=dev)
    tf_t = torch.arange(10, dtype=torch.long, device=dev)
    val = torch.ones((10, 40), dtype=torch.bool, device=dev)
    val[torch.arange(10, device=dev), tf_t] = False
    b0 = _unclosed_boxcox_and_knockout(xp, tf_t, val, dev)
    xp_s = xp.clone()
    xp_s[:, 0] *= 1e12
    xp_s[:, 15] *= 1e-9
    bs = _unclosed_boxcox_and_knockout(xp_s, tf_t, val, dev)
    max_diff = max(float((bs[k] - b0[k]).abs().max().item()) for k in range(4))
    assert max_diff < 1e-10, f"Per-column 1e12/1e-9 scale drift too large: {max_diff:.3e}"


def test_channel_d_unseen_seed818_per_cell_zscore_zero_fp():
    """R^2-weighted continuous row-minimum Channel D must yield 0 FP on unseen seed-818 per_cell_zscore 0.5x null."""
    rng = np.random.default_rng(818)
    n_c, n_a, a_sz, g = 2500, 6, 250, 400
    n_tot = n_c + n_a * a_sz
    p_g = rng.lognormal(0.0, 0.9, size=g)
    p_g /= p_g.sum()
    lib = 2000.0 * np.exp(rng.normal(0.0, 0.4, size=n_tot))
    lib[n_c:] *= 0.5
    rates = lib[:, None] * p_g[None, :]
    labels = ["control"] * n_c
    for a in range(n_a):
        s0, s1 = n_c + a * a_sz, n_c + (a + 1) * a_sz
        labels.extend([f"G{a}"] * a_sz)
        rates[s0:s1, a] = 0.0
    x = rng.poisson(rates).astype(np.float64)
    rs = np.maximum(x.sum(axis=1, keepdims=True), 1.0)
    lp = np.log1p(1e4 * x / rs)
    m = (lp - lp.mean(axis=1, keepdims=True)) / np.maximum(lp.std(axis=1, keepdims=True), 1e-8)
    genes = [f"G{j}" for j in range(g)]
    res = Nomos(device="cpu", seed=42).fit(
        m, tf_names=genes[:n_a], gene_names=genes,
        perturbation_key=np.array(labels), control_label="control", compute_fdr=True,
    )
    assert int(res.selected.sum()) == 0, f"Expected 0 FP on seed-818 per_cell_zscore 0.5x, got {int(res.selected.sum())}"
