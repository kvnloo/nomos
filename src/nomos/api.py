"""Public scikit-learn / AnnData API for nomos v2.1.0."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Union

import warnings

import numpy as np
import pandas as pd
import torch

from ._canonical import _adaptive_chunk_size, ensure_sliceable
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


def _align_labeled_tf_gene_matrix(
    mat,
    t_names: List[str],
    gnames: List[str],
    arg_name: str,
    dtype,
) -> np.ndarray:
    """Align a DataFrame (or raw ndarray) of shape (n_tfs, n_genes) by TF row and gene column name."""
    if isinstance(mat, pd.DataFrame) or (
        hasattr(mat, "index") and hasattr(mat, "columns") and hasattr(mat, "iloc")
    ):
        row_labels = list(mat.index)
        col_labels = list(mat.columns)
        row_map: Dict[object, int] = {}
        dup_rows = []
        for i, r in enumerate(row_labels):
            if r in row_map:
                dup_rows.append(r)
            else:
                row_map[r] = i
        if dup_rows:
            raise ValueError(f"{arg_name} DataFrame contains duplicate row labels, e.g. {dup_rows[:5]}")
        col_map: Dict[object, int] = {}
        dup_cols = []
        for i, c in enumerate(col_labels):
            if c in col_map:
                dup_cols.append(c)
            else:
                col_map[c] = i
        if dup_cols:
            raise ValueError(f"{arg_name} DataFrame contains duplicate column labels, e.g. {dup_cols[:5]}")
        missing_rows = [t for t in t_names if t not in row_map]
        if missing_rows:
            raise ValueError(
                f"{len(missing_rows)} fitted TF names absent from {arg_name} index, e.g. {missing_rows[:5]}"
            )
        missing_cols = [g for g in gnames if g not in col_map]
        if missing_cols:
            raise ValueError(
                f"{len(missing_cols)} fitted gene names absent from {arg_name} columns, e.g. {missing_cols[:5]}"
            )
        row_idx = [row_map[t] for t in t_names]
        col_idx = [col_map[g] for g in gnames]
        return np.asarray(mat.iloc[row_idx, col_idx], dtype=dtype)
    arr = np.asarray(mat, dtype=dtype)
    if arr.shape != (len(t_names), len(gnames)):
        raise ValueError(
            f"{arg_name} shape {arr.shape} does not match expected (n_tfs={len(t_names)}, n_genes={len(gnames)})."
        )
    return arr


def _extract_obs_column(data, key_or_arr, arg_name: str, dtype=None) -> Optional[np.ndarray]:
    if key_or_arr is None:
        return None
    if isinstance(key_or_arr, str):
        if not hasattr(data, "obs") or key_or_arr not in data.obs:
            raise KeyError(f"{arg_name} column {key_or_arr!r} not found in adata.obs.")
        arr = data.obs[key_or_arr]
    else:
        arr = key_or_arr
    if dtype is None:
        return np.asarray(arr)
    is_float = np.issubdtype(np.dtype(dtype), np.floating)
    if isinstance(arr, (pd.Series, pd.Index, pd.api.extensions.ExtensionArray)):
        return arr.to_numpy(dtype=dtype, na_value=np.nan) if is_float else arr.to_numpy(dtype=dtype)
    raw = np.asarray(arr)
    if is_float and raw.dtype == object:
        return np.array([np.nan if (v is None or v is pd.NA) else v for v in raw.ravel()], dtype=dtype).reshape(raw.shape)
    return np.asarray(raw, dtype=dtype)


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
    state_names: Optional[List[str]] = None
    diagnostics: Optional[Dict[str, object]] = None

    def regulons(self, fdr: Optional[float] = 0.05, top_k: Optional[int] = None) -> pd.DataFrame:
        """Return a tidy directed TF -> Target table sorted by absolute regulatory strength (vectorized)."""
        if fdr is not None and self.qvalues is None:
            raise ValueError(
                "FDR filtering requested (fdr is not None), but this result was fit with compute_fdr=False "
                "(or too few cells per split). Pass fdr=None or re-fit with compute_fdr=True."
            )
        W = np.asarray(self.weights)
        T, G = W.shape
        mask = W != 0.0
        # Mask out self-edges cleanly in O(T + G)
        g_map = {g: i for i, g in enumerate(self.gene_names)}
        for ti, tname in enumerate(self.tf_names):
            gi = g_map.get(tname)
            if gi is not None:
                mask[ti, gi] = False
        if fdr is not None and self.qvalues is not None:
            mask &= np.asarray(self.qvalues) <= float(fdr)

        rs, cs = np.nonzero(mask)
        if rs.size == 0:
            return pd.DataFrame(columns=["tf", "target", "weight", "abs_weight", "qvalue", "evalue", "selected"])

        w_vals = W[rs, cs].astype(np.float64, copy=False)
        abs_w = np.abs(w_vals)
        if top_k is not None and int(top_k) < abs_w.size:
            k = max(int(top_k), 0)
            if k == 0:
                return pd.DataFrame(columns=["tf", "target", "weight", "abs_weight", "qvalue", "evalue", "selected"])
            part = np.argpartition(-abs_w, k - 1)[:k]
            order = part[np.argsort(-abs_w[part], kind="mergesort")]
        else:
            order = np.argsort(-abs_w, kind="mergesort")

        rs = rs[order]
        cs = cs[order]
        w_vals = w_vals[order]
        abs_w = abs_w[order]
        tf_arr = np.asarray(self.tf_names, dtype=object)[rs]
        gn_arr = np.asarray(self.gene_names, dtype=object)[cs]
        q_vals = np.asarray(self.qvalues)[rs, cs].astype(np.float64, copy=False) if self.qvalues is not None else np.full(rs.size, np.nan)
        e_vals = np.asarray(self.evalues)[rs, cs].astype(np.float64, copy=False) if self.evalues is not None else np.full(rs.size, np.nan)
        s_vals = np.asarray(self.selected, dtype=bool)[rs, cs] if self.selected is not None else np.zeros(rs.size, dtype=bool)

        return pd.DataFrame({
            "tf": tf_arr,
            "target": gn_arr,
            "weight": w_vals,
            "abs_weight": abs_w,
            "qvalue": q_vals,
            "evalue": e_vals,
            "selected": s_vals,
        })

    def cell_state_regulons(self, state: Union[int, str] = 0) -> pd.DataFrame:
        """Return the cell-state-specific regulatory Jacobian matrix for state index or `groupby` label."""
        if not self.state_weights:
            raise ValueError("No cell-state regulatory matrices stored.")
        if isinstance(state, str):
            if not self.state_names or state not in self.state_names:
                raise KeyError(f"State label {state!r} not found (available: {self.state_names}).")
            idx = self.state_names.index(state)
        else:
            idx = int(state)
        W_s = self.state_weights[idx]
        return pd.DataFrame(W_s, index=self.tf_names, columns=self.gene_names)

    def to_anndata(self, adata, key: str = "nomos") -> None:
        """Attach inferred global weights, qvalues, evalues, state names, and diagnostics to `adata.uns[key]`."""
        adata.uns[key] = {
            "weights": self.weights,
            "tf_names": list(self.tf_names),
            "gene_names": list(self.gene_names),
            "qvalues": self.qvalues,
            "evalues": self.evalues,
            "selected": self.selected,
            "state_names": list(self.state_names) if self.state_names is not None else None,
            "diagnostics": dict(self.diagnostics or {}),
        }


class Nomos:
    """
    Zero-tuning causal Gene Regulatory Network inference and nonlinear in-silico
    perturbation engine for single-cell transcriptomics at atlas scale.
    """

    def __init__(self, device: str = "auto", seed: int = 42, chunk_size: int = 8192):
        self.device = device
        self.seed = int(seed)
        self.chunk_size = int(chunk_size)
        self.result_: Optional[GRNResult] = None
        self._internal_: Optional[dict] = None
        self._tf_indices_: Optional[np.ndarray] = None
        self._gene_to_idx_: Optional[Dict[str, int]] = None
        self._A_cols_: Optional[np.ndarray] = None
        self._A_tt_: Optional[np.ndarray] = None

    def fit(
        self,
        data,
        tf_names: Optional[Sequence[Union[str, int]]] = None,
        gene_names: Optional[Sequence[str]] = None,
        layer: Optional[str] = None,
        pseudotime: Optional[Union[str, np.ndarray]] = None,
        prior: Optional[Union[np.ndarray, pd.DataFrame]] = None,
        prior_mask: Optional[Union[np.ndarray, pd.DataFrame]] = None,
        split_key: Optional[Union[str, np.ndarray]] = None,
        batch_key: Optional[Union[str, np.ndarray]] = None,
        donor_key: Optional[Union[str, np.ndarray]] = None,
        groupby: Optional[Union[str, np.ndarray]] = None,
        perturbation_key: Optional[Union[str, np.ndarray]] = None,
        control_label: Optional[object] = None,
        compute_fdr: bool = True,
        fdr_alpha: float = 0.05,
    ) -> GRNResult:
        """Fit nomos on a cell-by-gene matrix (AnnData, numpy ndarray, scipy sparse, or DataFrame)."""
        has_explicit_gene_names = (
            gene_names is not None
            or (hasattr(data, "X") and hasattr(data, "var_names"))
            or isinstance(data, pd.DataFrame)
        )
        X, gnames = _extract_matrix_and_names(data, gene_names=gene_names, layer=layer)
        G = len(gnames)
        if G == 0:
            warnings.warn(
                "Input matrix has 0 columns (N, 0); returning empty zero-edge GRNResult.",
                UserWarning,
                stacklevel=2,
            )
            Z0 = np.zeros((0, 0), dtype=np.float32)
            return GRNResult(
                weights=Z0,
                tf_names=[],
                gene_names=[],
                qvalues=np.ones((0, 0), dtype=np.float64) if compute_fdr else None,
                evalues=np.zeros((0, 0), dtype=np.float64) if compute_fdr else None,
                selected=np.zeros((0, 0), dtype=bool) if compute_fdr else None,
                state_weights={},
                diagnostics={"empty_input": True, "K_conf": 0, "M_states": 0},
            )
        gene_to_idx = {g: i for i, g in enumerate(gnames)}

        if tf_names is None:
            if G > 4096:
                raise ValueError(
                    f"tf_names=None treats all G={G} genes as candidate regulators (O(G^3) TF solves). "
                    "Pass an explicit list of transcription factors via `tf_names=...` for panels with G > 4,096."
                )
            tf_idx = np.arange(G, dtype=int)
            t_names = list(gnames)
        else:
            tf_idx_list, t_names = [], []
            seen_tf: set[int] = set()
            for t in tf_names:
                if isinstance(t, (bool, np.bool_)):
                    raise TypeError("tf_names entries must be gene names (str) or integer column indices, not bool.")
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

        prior_arr = _align_labeled_tf_gene_matrix(prior, t_names, gnames, "prior", np.float64) if prior is not None else None
        mask_arr = _align_labeled_tf_gene_matrix(prior_mask, t_names, gnames, "prior_mask", bool) if prior_mask is not None else None

        pt_arr = _extract_obs_column(data, pseudotime, "Pseudotime", dtype=np.float64)
        split_arr = _extract_obs_column(data, split_key, "split_key")
        if batch_key is not None and donor_key is not None:
            raise ValueError("Pass either `batch_key` or `donor_key`, not both.")
        batch_arr = _extract_obs_column(data, batch_key if batch_key is not None else donor_key, "batch_key/donor_key")
        group_arr = _extract_obs_column(data, groupby, "groupby")
        pert_arr = _extract_obs_column(data, perturbation_key, "perturbation_key")

        out = fit_nomos_core(
            X,
            tf_indices=tf_idx,
            pseudotime=pt_arr,
            prior_weights=prior_arr,
            prior_mask=mask_arr,
            split_labels=split_arr,
            batch_labels=batch_arr,
            group_labels=group_arr,
            perturbation_labels=pert_arr,
            control_label=control_label,
            gene_names=gnames,
            canonical_gene_names=has_explicit_gene_names,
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
            state_names=out["state_names"],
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
        self._A_cols_ = None
        self._A_tt_ = None
        return res

    def _prep_propagator(self, W_override: Optional[np.ndarray] = None) -> tuple[np.ndarray, np.ndarray]:
        """
        Build low-rank (G x T) perturbation propagator with strictly monotone C^infinity
        spectral contraction on the recurrent TF-TF block ONLY:
          rho_eff(rho) = tanh(rho) < 1  =>  A_tt *= tanh(rho) / rho
        Stores only the T nonzero columns (G x T instead of G x G -> 12x-22x less RAM!).
        """
        if W_override is None and self._A_cols_ is not None:
            return self._A_cols_, self._A_tt_
        W_p = self._internal_["W_pert"] if W_override is None else W_override
        sd = self._internal_["sd_log"].astype(np.float64)
        active = self._internal_["active_mask"]
        tf_idx = self._tf_indices_
        G = len(sd)
        T = len(tf_idx)
        A_cols = np.zeros((G, T), dtype=np.float64)
        for pos, src in enumerate(tf_idx):
            if not active[src] or sd[src] <= 1e-6:
                continue
            A_cols[:, pos] = W_p[pos, :].astype(np.float64) * (sd / sd[src])
            A_cols[src, pos] = 0.0
        A_tt = A_cols[tf_idx, :].copy() if T > 0 else np.zeros((0, 0), dtype=np.float64)
        if T > 0:
            eig_max = float(np.max(np.abs(np.linalg.eigvals(A_tt))))
            if eig_max > 1e-12:
                scale_tt = math.tanh(eig_max) / eig_max
                A_tt *= scale_tt
                A_cols[tf_idx, :] = A_tt
        if W_override is None:
            self._A_cols_ = A_cols
            self._A_tt_ = A_tt
        return A_cols, A_tt

    def _solve_clamped_steady_state(
        self,
        A_cols: np.ndarray,
        A_tt: np.ndarray,
        idx_deltas: Dict[int, float],
        n_steps: Optional[int],
    ) -> np.ndarray:
        G, T = A_cols.shape
        tf_idx = self._tf_indices_
        tf_map = {int(g): pos for pos, g in enumerate(tf_idx)}

        if n_steps is None:
            # Exact clamped steady-state linear solve in O(T^3) (zero 50-step / 1e-5 heuristic!)
            clamped_t = {tf_map[gi]: dv for gi, dv in idx_deltas.items() if gi in tf_map}
            x_t = np.zeros(T, dtype=np.float64)
            if T > 0:
                if clamped_t:
                    c_pos = np.array(sorted(clamped_t.keys()), dtype=int)
                    u_pos = np.array([i for i in range(T) if i not in clamped_t], dtype=int)
                    x_c = np.array([clamped_t[i] for i in c_pos], dtype=np.float64)
                    x_t[c_pos] = x_c
                    if u_pos.size > 0:
                        M_uu = np.eye(u_pos.size, dtype=np.float64) - A_tt[np.ix_(u_pos, u_pos)]
                        rhs = A_tt[np.ix_(u_pos, c_pos)] @ x_c
                        x_t[u_pos] = np.linalg.solve(M_uu, rhs)
            state = A_cols @ x_t
            for gi, dv in idx_deltas.items():
                state[gi] = dv
            return state

        state = np.zeros(G, dtype=np.float64)
        for gi, dv in idx_deltas.items():
            state[gi] = dv
        for _ in range(int(n_steps)):
            nxt = A_cols @ state[tf_idx]
            for gi, dv in idx_deltas.items():
                nxt[gi] = dv
            state = nxt
        return state

    def simulate_perturbation(
        self,
        deltas: Dict[Union[str, int], float],
        n_steps: Optional[int] = None,
        as_series: bool = True,
        state: Optional[Union[int, str]] = None,
    ) -> Union[pd.Series, np.ndarray]:
        """
        Predict steady-state transcriptional shift (in log-expression units) under single or
        combinatorial TF perturbations `deltas = {tf_name_or_idx: delta_log}`.
        Uses exact clamped (T x T) steady-state linear solve when `n_steps is None` (zero step/tol caps),
        or exact `n_steps` discrete propagation when specified. Optionally targets a specific
        cell-state/cell-type regulon via `state`.
        """
        if self._internal_ is None:
            raise RuntimeError("Call fit() before simulate_perturbation().")
        W_override = None
        if state is not None:
            W_override = self.result_.cell_state_regulons(state).to_numpy(dtype=np.float32)
        A_cols, A_tt = self._prep_propagator(W_override=W_override)
        sd = self._internal_["sd_log"]
        active = self._internal_["active_mask"]

        idx_deltas = {}
        for k, v in deltas.items():
            gi = int(k) if isinstance(k, (int, np.integer)) else self._gene_to_idx_[str(k)]
            idx_deltas[gi] = float(v)

        shift = self._solve_clamped_steady_state(A_cols, A_tt, idx_deltas, n_steps)

        epi = self._internal_["epi_info"]
        if state is None and epi["R_epi"] > 0 and len(idx_deltas) >= 1:
            Z0_tf = self._internal_["Z_log_cloud"][:, self._tf_indices_].astype(np.float64)
            Z1_tf = Z0_tf.copy()
            for pos, gi in enumerate(self._tf_indices_):
                gi_i = int(gi)
                if active[gi_i] and sd[gi_i] > 1e-6:
                    Z1_tf[:, pos] += float(shift[gi_i]) / float(sd[gi_i])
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
            shift = shift + d_epi_z.mean(axis=0) * sd.astype(np.float64)
            for gi, dv in idx_deltas.items():
                shift[gi] = dv

        if as_series:
            return pd.Series(shift.astype(np.float32), index=self.result_.gene_names, name="predicted_shift")
        return shift.astype(np.float32)

    def _align_query_data(self, data, layer: Optional[str] = None):
        ref = list(self.result_.gene_names)
        if hasattr(data, "X") and hasattr(data, "var_names"):
            names = list(data.var_names)
            if names != ref:
                idx_map: Dict[object, int] = {}
                dup_set = set()
                for i, g in enumerate(names):
                    if g in idx_map:
                        dup_set.add(g)
                    else:
                        idx_map[g] = i
                dup_req = [g for g in ref if g in dup_set]
                if dup_req:
                    raise ValueError(f"Query data contains duplicate fitted gene names, e.g. {dup_req[:5]}")
                missing = [g for g in ref if g not in idx_map]
                if missing:
                    raise KeyError(f"{len(missing)} fitted genes absent from data, e.g. {missing[:5]}")
                data = data[:, [idx_map[g] for g in ref]]
        elif isinstance(data, pd.DataFrame):
            names = list(data.columns)
            if names != ref:
                idx_map = {}
                dup_set = set()
                for i, g in enumerate(names):
                    if g in idx_map:
                        dup_set.add(g)
                    else:
                        idx_map[g] = i
                dup_req = [g for g in ref if g in dup_set]
                if dup_req:
                    raise ValueError(f"Query DataFrame contains duplicate fitted gene names, e.g. {dup_req[:5]}")
                missing = [g for g in ref if g not in idx_map]
                if missing:
                    raise KeyError(f"{len(missing)} fitted genes absent from data, e.g. {missing[:5]}")
                data = data.iloc[:, [idx_map[g] for g in ref]]
        X, _ = _extract_matrix_and_names(data, gene_names=ref, layer=layer)
        obs_names = list(data.obs_names) if hasattr(data, "obs_names") else (list(data.index) if isinstance(data, pd.DataFrame) else None)
        return X, obs_names

    def assign_states(self, data, layer: Optional[str] = None) -> pd.Series:
        """Assign each cell in `data` to its nearest fitted manifold landmark state."""
        if self._internal_ is None:
            raise RuntimeError("Call fit() before assign_states().")
        V_man = self._internal_["manifold_basis"]
        centers = self._internal_["manifold_centers"]
        if V_man is None or centers is None:
            raise RuntimeError("Model was fit with explicit groupby labels or has no manifold landmarks.")
        X, obs_names = self._align_query_data(data, layer=layer)
        transform = self._internal_["transform"]
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu") if self.device == "auto" else torch.device(self.device)
        N, G = X.shape
        cs = _adaptive_chunk_size(self.chunk_size, G)
        V_t = torch.from_numpy(V_man).to(dev)
        C_t = torch.from_numpy(centers).to(dev)
        out = np.empty(N, dtype=np.int64)
        for s0 in range(0, N, cs):
            s1 = min(s0 + cs, N)
            Zb = transform.transform_chunk_torch(X, s0, s1, dev, apply_copula=True, return_pert=False)
            cb = Zb @ V_t
            out[s0:s1] = torch.argmin(torch.cdist(cb, C_t), dim=1).detach().cpu().numpy()
            del Zb, cb
        names = self.result_.state_names or [f"state_{i}" for i in range(len(centers))]
        return pd.Series([names[i] for i in out], index=obs_names, name="nomos_state")

    def cell_activity(self, data, layer: Optional[str] = None) -> pd.DataFrame:
        """Compute per-cell TF regulatory activity scores (cells x TFs) from inferred regulons (GPU-accelerated)."""
        if self._internal_ is None:
            raise RuntimeError("Call fit() before cell_activity().")
        X, obs_names = self._align_query_data(data, layer=layer)
        transform = self._internal_["transform"]
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu") if self.device == "auto" else torch.device(self.device)
        W = self.result_.weights
        W_norm = (W / np.maximum(np.linalg.norm(W, axis=1, keepdims=True), 1e-8)).astype(np.float32)
        W_t = torch.from_numpy(W_norm.T).to(dev)
        N, G = X.shape
        cs = _adaptive_chunk_size(self.chunk_size, G)
        act = np.empty((N, W.shape[0]), dtype=np.float32)
        for s0 in range(0, N, cs):
            s1 = min(s0 + cs, N)
            Zb = transform.transform_chunk_torch(X, s0, s1, dev, apply_copula=True, return_pert=False)
            act[s0:s1] = (Zb @ W_t).detach().cpu().numpy()
            del Zb
        return pd.DataFrame(act, index=obs_names, columns=self.result_.tf_names)


def fit(
    data,
    tf_names: Optional[Sequence[Union[str, int]]] = None,
    gene_names: Optional[Sequence[str]] = None,
    layer: Optional[str] = None,
    pseudotime: Optional[Union[str, np.ndarray]] = None,
    prior: Optional[Union[np.ndarray, pd.DataFrame]] = None,
    prior_mask: Optional[Union[np.ndarray, pd.DataFrame]] = None,
    split_key: Optional[Union[str, np.ndarray]] = None,
    batch_key: Optional[Union[str, np.ndarray]] = None,
    donor_key: Optional[Union[str, np.ndarray]] = None,
    groupby: Optional[Union[str, np.ndarray]] = None,
    perturbation_key: Optional[Union[str, np.ndarray]] = None,
    control_label: Optional[object] = None,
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
        prior_mask=prior_mask,
        split_key=split_key,
        batch_key=batch_key,
        donor_key=donor_key,
        groupby=groupby,
        perturbation_key=perturbation_key,
        control_label=control_label,
        compute_fdr=compute_fdr,
        fdr_alpha=fdr_alpha,
    )
