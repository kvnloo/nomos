"""Public scikit-learn / AnnData API for nomos v1.4.0."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd

from ._canonical import ensure_sliceable
from ._solver import fit_nomos_core


def _extract_matrix_and_names(
    data,
    gene_names: Optional[Sequence[str]] = None,
    layer: Optional[str] = None,
):
    """Accept dense numpy, scipy sparse (CSR/CSC/COO), pandas DataFrame, or AnnData."""
    if hasattr(data, "X") and hasattr(data, "var_names"):
        if layer is not None:
            if not hasattr(data, "layers") or layer not in data.layers:
                avail = list(data.layers.keys()) if hasattr(data, "layers") else []
                raise KeyError(f"Layer {layer!r} not found in AnnData.layers (available: {avail}).")
            X = data.layers[layer]
        else:
            X = data.X
        gnames = list(data.var_names) if gene_names is None else list(gene_names)
        return ensure_sliceable(X), gnames
    if isinstance(data, pd.DataFrame):
        gnames = list(data.columns) if gene_names is None else list(gene_names)
        return data.to_numpy(dtype=np.float32), gnames
    X = ensure_sliceable(data)
    G = X.shape[1]
    gnames = [f"G{i}" for i in range(G)] if gene_names is None else list(gene_names)
    return X, gnames


@dataclass
class GRNResult:
    """Container for directed GRN weights, calibrated Mirror e-BH statistics, and state regulons."""

    weights: np.ndarray
    tf_names: List[str]
    gene_names: List[str]
    qvalues: Optional[np.ndarray] = None
    evalues: Optional[np.ndarray] = None
    selected: Optional[np.ndarray] = None
    state_weights: Optional[List[np.ndarray]] = None
    diagnostics: Optional[Dict[str, object]] = None

    def regulons(self, fdr: Optional[float] = 0.05, top_k: Optional[int] = None) -> pd.DataFrame:
        """Return a tidy directed TF -> Target table sorted by absolute regulatory strength."""
        T, G = self.weights.shape
        tf_set_idx = {self.gene_names.index(t) if t in self.gene_names else -1 for t in self.tf_names}
        _ = tf_set_idx
        rows = []
        if fdr is not None and self.qvalues is None:
            raise ValueError(
                "FDR filtering requested (fdr is not None), but this result was fit with compute_fdr=False "
                "(or too few cells per split). Pass fdr=None or re-fit with compute_fdr=True."
            )
        for ti, tname in enumerate(self.tf_names):
            for gi, gname in enumerate(self.gene_names):
                if tname == gname:
                    continue
                w = float(self.weights[ti, gi])
                if w == 0.0:
                    continue
                q = float(self.qvalues[ti, gi]) if self.qvalues is not None else np.nan
                ev = float(self.evalues[ti, gi]) if self.evalues is not None else np.nan
                sel = bool(self.selected[ti, gi]) if self.selected is not None else False
                if fdr is not None and self.qvalues is not None and q > fdr:
                    continue
                rows.append((tname, gname, w, abs(w), q, ev, sel))
        df = pd.DataFrame(rows, columns=["tf", "target", "weight", "abs_weight", "qvalue", "evalue", "selected"])
        if len(df) > 0:
            df = df.sort_values("abs_weight", ascending=False).reset_index(drop=True)
            if top_k is not None:
                df = df.head(int(top_k)).reset_index(drop=True)
        return df

    def cell_state_regulons(self, state: int = 0) -> pd.DataFrame:
        """Return the cell-state-specific regulatory Jacobian matrix for manifold landmark `state`."""
        if not self.state_weights:
            raise ValueError("No cell-state regulatory matrices stored.")
        W_s = self.state_weights[int(state)]
        return pd.DataFrame(W_s, index=self.tf_names, columns=self.gene_names)

    def to_anndata(self, adata, key: str = "nomos") -> None:
        """Attach inferred global weights, qvalues, evalues, and diagnostics to `adata.uns[key]`."""
        adata.uns[key] = {
            "weights": self.weights,
            "tf_names": list(self.tf_names),
            "gene_names": list(self.gene_names),
            "qvalues": self.qvalues,
            "evalues": self.evalues,
            "selected": self.selected,
            "diagnostics": dict(self.diagnostics or {}),
        }


class Nomos:
    """
    Zero-tuning causal Gene Regulatory Network inference and nonlinear in-silico
    perturbation engine for single-cell transcriptomics.
    """

    def __init__(self, device: str = "auto", seed: int = 42, chunk_size: int = 8192):
        self.device = device
        self.seed = int(seed)
        self.chunk_size = int(chunk_size)
        self.result_: Optional[GRNResult] = None
        self._internal_: Optional[dict] = None
        self._tf_indices_: Optional[np.ndarray] = None
        self._gene_to_idx_: Optional[Dict[str, int]] = None
        self._A_prop_: Optional[np.ndarray] = None

    def fit(
        self,
        data,
        tf_names: Optional[Sequence[Union[str, int]]] = None,
        gene_names: Optional[Sequence[str]] = None,
        layer: Optional[str] = None,
        pseudotime: Optional[Union[str, np.ndarray]] = None,
        prior: Optional[np.ndarray] = None,
        split_key: Optional[Union[str, np.ndarray]] = None,
        compute_fdr: bool = True,
        fdr_alpha: float = 0.05,
    ) -> GRNResult:
        """Fit nomos on a cell-by-gene matrix (AnnData, numpy ndarray, scipy sparse, or DataFrame)."""
        X, gnames = _extract_matrix_and_names(data, gene_names=gene_names, layer=layer)
        G = len(gnames)
        gene_to_idx = {g: i for i, g in enumerate(gnames)}

        if tf_names is None:
            tf_idx = np.arange(G, dtype=int)
            t_names = list(gnames)
        else:
            tf_idx_list, t_names = [], []
            seen_tf: set[int] = set()
            for t in tf_names:
                if isinstance(t, (int, np.integer)):
                    ti = int(t)
                    if 0 <= ti < G and ti not in seen_tf:
                        seen_tf.add(ti)
                        tf_idx_list.append(ti)
                        t_names.append(gnames[ti])
                elif t in gene_to_idx:
                    ti = gene_to_idx[t]
                    if ti not in seen_tf:
                        seen_tf.add(ti)
                        tf_idx_list.append(ti)
                        t_names.append(str(t))
            if not tf_idx_list:
                raise ValueError("None of the supplied tf_names matched the expression matrix genes.")
            tf_idx = np.asarray(tf_idx_list, dtype=int)

        if prior is not None:
            prior_arr = np.asarray(prior)
            if prior_arr.shape != (len(tf_idx), G):
                raise ValueError(
                    f"prior shape {prior_arr.shape} does not match expected (n_tfs={len(tf_idx)}, n_genes={G})."
                )

        pt_arr = None
        if pseudotime is not None:
            if isinstance(pseudotime, str):
                if not hasattr(data, "obs") or pseudotime not in data.obs:
                    raise KeyError(f"Pseudotime column {pseudotime!r} not found in adata.obs.")
                pt_arr = np.asarray(data.obs[pseudotime], dtype=np.float64)
            else:
                pt_arr = np.asarray(pseudotime, dtype=np.float64)

        split_arr = None
        if split_key is not None:
            if isinstance(split_key, str):
                if not hasattr(data, "obs") or split_key not in data.obs:
                    raise KeyError(f"split_key {split_key!r} not found in adata.obs.")
                split_arr = np.asarray(data.obs[split_key])
            else:
                split_arr = np.asarray(split_key)

        out = fit_nomos_core(
            X,
            tf_indices=tf_idx,
            pseudotime=pt_arr,
            prior_weights=prior,
            split_labels=split_arr,
            compute_fdr=compute_fdr,
            fdr_alpha=fdr_alpha,
            device=self.device,
            seed=self.seed,
            chunk_size=self.chunk_size,
        )

        fdr = out["fdr"]
        res = GRNResult(
            weights=out["W"],
            tf_names=t_names,
            gene_names=gnames,
            qvalues=fdr["qvalues"] if fdr is not None else None,
            evalues=fdr["evalues"] if fdr is not None else None,
            selected=fdr["selected"] if fdr is not None else None,
            state_weights=out["W_local"],
            diagnostics={
                "kappa_shot": round(float(out["kappa_shot"]), 4),
                "rho_lib": float(out["rho_lib"]),
                "K_conf": int(out["K_conf"]),
                "M_states": int(out["M_states"]),
                "R_epi": int(out["epi_info"]["R_epi"]),
                "gamma_epi": float(out["epi_info"]["gamma_epi"]),
                "epi_r2_val": float(out["epi_info"]["r2_val"]),
                "lam_cyc": float(out["lam_cyc"]),
                "time_s": round(float(out["time_s"]), 4),
            },
        )
        self.result_ = res
        self._internal_ = out
        self._tf_indices_ = tf_idx
        self._gene_to_idx_ = gene_to_idx
        self._A_prop_ = None
        return res

    def _prep_propagator(self) -> np.ndarray:
        """
        Build perturbation propagator with strictly monotone C^infinity spectral contraction
        on the recurrent TF-TF block ONLY:
          rho_eff(rho) = tanh(rho) < 1  =>  A_tt *= tanh(rho) / rho
        Zero non-monotone jump; non-TF target weights are never globally attenuated.
        """
        if self._A_prop_ is not None:
            return self._A_prop_
        W_p = self._internal_["W_pert"]
        sd = self._internal_["sd_log"]
        active = self._internal_["active_mask"]
        tf_idx = self._tf_indices_
        G = len(sd)
        A = np.zeros((G, G), dtype=np.float64)
        for pos, src in enumerate(tf_idx):
            if not active[src] or sd[src] <= 1e-6:
                continue
            A[:, src] = W_p[pos, :] * (sd / sd[src])
            A[src, src] = 0.0
        if len(tf_idx) > 0:
            A_tt = A[np.ix_(tf_idx, tf_idx)]
            eig_max = float(np.max(np.abs(np.linalg.eigvals(A_tt))))
            if eig_max > 1e-12:
                scale_tt = math.tanh(eig_max) / eig_max
                A[np.ix_(tf_idx, tf_idx)] = A_tt * scale_tt
        self._A_prop_ = A
        return A

    def simulate_perturbation(
        self,
        deltas: Dict[Union[str, int], float],
        n_steps: Optional[int] = None,
        as_series: bool = True,
    ) -> Union[pd.Series, np.ndarray]:
        """
        Predict steady-state transcriptional shift (in log-expression units) under single or
        combinatorial TF perturbations `deltas = {tf_name_or_idx: delta_log}`.
        Integrates until steady-state convergence (`max |delta| < 1e-5`, up to 50 steps)
        when `n_steps is None`, or for exact `n_steps` iterations if specified.
        """
        if self._internal_ is None:
            raise RuntimeError("Call fit() before simulate_perturbation().")
        A = self._prep_propagator()
        sd = self._internal_["sd_log"]
        active = self._internal_["active_mask"]
        G = len(sd)

        idx_deltas = {}
        for k, v in deltas.items():
            gi = int(k) if isinstance(k, (int, np.integer)) else self._gene_to_idx_[str(k)]
            idx_deltas[gi] = float(v)

        state = np.zeros(G, dtype=np.float64)
        for gi, dv in idx_deltas.items():
            state[gi] = dv

        max_iter = 50 if n_steps is None else int(n_steps)
        for _ in range(max_iter):
            nxt = A @ state
            for gi, dv in idx_deltas.items():
                nxt[gi] = dv
            diff = float(np.max(np.abs(nxt - state)))
            state = nxt
            if n_steps is None and diff < 1e-5:
                break

        epi = self._internal_["epi_info"]
        if epi["R_epi"] > 0 and len(idx_deltas) >= 1:
            Z0_tf = self._internal_["Z_log_cloud"][:, self._tf_indices_].astype(np.float64)
            tf_map = {int(g): pos for pos, g in enumerate(self._tf_indices_)}
            Z1_tf = Z0_tf.copy()
            for gi, dv in idx_deltas.items():
                if gi in tf_map and active[gi] and sd[gi] > 1e-6:
                    Z1_tf[:, tf_map[gi]] += dv / float(sd[gi])
            V_tf = epi["V_tf"].astype(np.float64)
            mu_z = epi["mu_z"].astype(np.float64)
            mu_th = epi["mu_th"].astype(np.float64)
            mu_a = epi["mu_a"].astype(np.float64)
            mu_p = epi["mu_p"].astype(np.float64)
            B_pq = epi["B_pq"].astype(np.float64)
            iu, ju = epi["iu"], epi["ju"]
            proj, C = epi["proj"].astype(np.float64), epi["C"].astype(np.float64)
            def _anova_feat(Zt_arr):
                zt = (Zt_arr - mu_z[None, :]) @ V_tf
                th_c = np.tanh(Zt_arr) - mu_th[None, :]
                ut = th_c @ V_tf
                ab = np.hstack([zt, ut]) - mu_a[None, :]
                return (ut[:, iu] * ut[:, ju] - mu_p[None, :]) - ab @ B_pq
            d_epi_z = ((_anova_feat(Z1_tf) - _anova_feat(Z0_tf)) @ proj) @ C
            state = state + d_epi_z.mean(axis=0) * sd.astype(np.float64)
            for gi, dv in idx_deltas.items():
                state[gi] = dv

        if as_series:
            return pd.Series(state.astype(np.float32), index=self.result_.gene_names, name="predicted_shift")
        return state.astype(np.float32)

    def cell_activity(self, data, layer: Optional[str] = None) -> pd.DataFrame:
        """Compute per-cell TF regulatory activity scores (cells x TFs) from inferred regulons."""
        if self._internal_ is None:
            raise RuntimeError("Call fit() before cell_activity().")
        ref = list(self.result_.gene_names)
        if hasattr(data, "X") and hasattr(data, "var_names"):
            names = list(data.var_names)
            if names != ref:
                idx_map = {g: i for i, g in enumerate(names)}
                missing = [g for g in ref if g not in idx_map]
                if missing:
                    raise KeyError(f"{len(missing)} fitted genes absent from data, e.g. {missing[:5]}")
                data = data[:, [idx_map[g] for g in ref]]
        elif isinstance(data, pd.DataFrame):
            names = list(data.columns)
            if names != ref:
                idx_map = {g: i for i, g in enumerate(names)}
                missing = [g for g in ref if g not in idx_map]
                if missing:
                    raise KeyError(f"{len(missing)} fitted genes absent from data, e.g. {missing[:5]}")
                data = data.iloc[:, [idx_map[g] for g in ref]]
        X, _ = _extract_matrix_and_names(data, gene_names=ref, layer=layer)
        transform = self._internal_["transform"]
        W = self.result_.weights
        W_norm = W / np.maximum(np.linalg.norm(W, axis=1, keepdims=True), 1e-8)
        N = X.shape[0]
        act = np.empty((N, W.shape[0]), dtype=np.float32)
        for s0 in range(0, N, self.chunk_size):
            s1 = min(s0 + self.chunk_size, N)
            Zb, _ = transform.transform_chunk(X, s0, s1, apply_copula=True, return_pert=False)
            act[s0:s1] = Zb @ W_norm.T
        obs_names = list(data.obs_names) if hasattr(data, "obs_names") else None
        return pd.DataFrame(act, index=obs_names, columns=self.result_.tf_names)


def fit(
    data,
    tf_names: Optional[Sequence[Union[str, int]]] = None,
    gene_names: Optional[Sequence[str]] = None,
    layer: Optional[str] = None,
    pseudotime: Optional[Union[str, np.ndarray]] = None,
    prior: Optional[np.ndarray] = None,
    split_key: Optional[Union[str, np.ndarray]] = None,
    compute_fdr: bool = True,
    fdr_alpha: float = 0.05,
    device: str = "auto",
    seed: int = 42,
) -> GRNResult:
    """Convenience one-line entry point wrapping `Nomos(...).fit(...)`."""
    return Nomos(device=device, seed=seed).fit(
        data,
        tf_names=tf_names,
        gene_names=gene_names,
        layer=layer,
        pseudotime=pseudotime,
        prior=prior,
        split_key=split_key,
        compute_fdr=compute_fdr,
        fdr_alpha=fdr_alpha,
    )
