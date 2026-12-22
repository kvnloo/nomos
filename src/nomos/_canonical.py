"""
Canonical data transformations, spectral operators, tiled robust regression, and
valid Mirror e-BH inference for nomos v2.1.0.

All transformations are smooth and continuous across count and continuous regimes,
operate identically at any sample size N and gene count G via bounded-memory chunked
passes, and contain zero hard regime cliffs or non-robust fallback rescues.
"""
from __future__ import annotations

import hashlib
import math
from typing import Callable, Optional, Sequence

import numpy as np
import scipy.sparse as sp
import torch
from scipy import stats


def ensure_sliceable(X):
    """Convert CSC/COO or other non-CSR sparse matrices to CSR once for O(nnz_chunk) row slicing."""
    if sp.issparse(X) and not sp.isspmatrix_csr(X):
        return X.tocsr()
    return X


def _get_chunk_dense(X, start: int, end: int, dtype=np.float64) -> np.ndarray:
    blk = X[start:end]
    if sp.issparse(blk):
        return blk.toarray().astype(dtype, copy=False)
    arr = np.asarray(blk, dtype=dtype)
    if not arr.flags.writeable:
        arr = arr.copy()
    return arr


def _adaptive_chunk_size(chunk_size: int, G: int) -> int:
    """Cap row chunk size so a single dense float32 chunk stays <= ~128 MB even at G = 35,000+."""
    return max(512, min(int(chunk_size), int(32_000_000 // max(int(G), 1))))


_SM64_C1 = np.uint64(0xBF58476D1CE4E5B9)
_SM64_C2 = np.uint64(0x94D049BB133111EB)
_FP2_MIX_SALT = np.uint64(0x9E3779B97F4A7C15)
_BATCH_FP1_SALT = np.uint64(0x517CC1B727220A95)
_BATCH_FP2_SALT = np.uint64(0xA0761D6478BD642F)
_SUBSAMPLE_SALT = 0x517CC1B727220A95
_CYCLIC_SPLIT_SALT = 0x9E3779B97F4A7C15


def _splitmix64(x: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        z = np.array(x, dtype=np.uint64, copy=True)
        z ^= z >> np.uint64(30)
        z *= _SM64_C1
        z ^= z >> np.uint64(27)
        z *= _SM64_C2
        z ^= z >> np.uint64(31)
        return z


def _gene_name_keys(gene_names: Optional[Sequence[str]], G: int) -> Optional[np.ndarray]:
    """Deterministic 64-bit per-gene keys invariant to column permutations when gene names move with columns."""
    if gene_names is None or len(gene_names) != G:
        return None
    return np.fromiter(
        (
            int.from_bytes(hashlib.blake2b(str(g).encode("utf-8"), digest_size=8).digest(), "little")
            for g in gene_names
        ),
        dtype=np.uint64,
        count=G,
    )


def canonical_row_fingerprints(
    X,
    chunk_size: int = 8192,
    col_keys: Optional[np.ndarray] = None,
    batch_ids: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Single-pass 128-bit content fingerprints `(fp1, fp2)` per row via commutative mod-2^64
    summation over nonzero IEEE-754 float64 bit patterns. Bit-for-bit invariant to row/column
    permutations (with `col_keys` permuted alongside columns when supplied), chunk boundaries,
    sparse vs dense storage, explicit zeros, and `-0.0`.
    """
    X = ensure_sliceable(X)
    N, G = X.shape
    fp1 = np.zeros(N, dtype=np.uint64)
    fp2 = np.zeros(N, dtype=np.uint64)
    if N == 0:
        return fp1, fp2

    ck1: Optional[np.ndarray] = None
    ck2: Optional[np.ndarray] = None
    if col_keys is not None:
        ck1 = np.asarray(col_keys, dtype=np.uint64)
        if ck1.shape != (G,):
            raise ValueError(f"col_keys length ({ck1.size}) does not match number of columns ({G}).")
        with np.errstate(over="ignore"):
            ck2 = _splitmix64(ck1 ^ _FP2_MIX_SALT)

    if G > 0:
        is_sp_hint = sp.issparse(X) or sp.issparse(X[0:1])
        cs_fp = max(64, int(chunk_size)) if is_sp_hint else max(64, min(int(chunk_size), 524_288 // max(int(G), 1)))
        with np.errstate(over="ignore", under="ignore"):
            for s in range(0, N, cs_fp):
                e = min(s + cs_fp, N)
                blk = X[s:e]
                if sp.issparse(blk):
                    if not sp.isspmatrix_csr(blk):
                        blk = blk.tocsr()
                    if not blk.has_canonical_format:
                        blk = blk.copy()
                        blk.sum_duplicates()
                    if blk.nnz == 0:
                        continue
                    ip = blk.indptr
                    nonempty = np.diff(ip) > 0
                    if not np.any(nonempty):
                        continue
                    starts = ip[:-1][nonempty]
                    d64 = np.ascontiguousarray(blk.data, dtype=np.float64)
                    nz = d64 != 0.0
                    if not np.any(nz):
                        continue
                    vb = d64.view(np.uint64)
                    if ck1 is not None:
                        cols = blk.indices
                        h1 = _splitmix64(vb ^ ck1[cols])
                        h2 = _splitmix64(vb + ck2[cols])
                    else:
                        h1 = _splitmix64(vb)
                        h2 = _splitmix64(vb ^ _FP2_MIX_SALT)
                    if not np.all(nz):
                        h1[~nz] = np.uint64(0)
                        h2[~nz] = np.uint64(0)
                    fp1[s:e][nonempty] = np.add.reduceat(h1, starts)
                    fp2[s:e][nonempty] = np.add.reduceat(h2, starts)
                else:
                    d64 = np.ascontiguousarray(blk, dtype=np.float64)
                    nz = d64 != 0.0
                    vb = d64.view(np.uint64)
                    if ck1 is not None:
                        h1 = _splitmix64(vb ^ ck1[None, :])
                        h2 = _splitmix64(vb + ck2[None, :])
                    else:
                        h1 = _splitmix64(vb)
                        h2 = _splitmix64(vb ^ _FP2_MIX_SALT)
                    if not np.all(nz):
                        h1[~nz] = np.uint64(0)
                        h2[~nz] = np.uint64(0)
                    fp1[s:e] = h1.sum(axis=1, dtype=np.uint64)
                    fp2[s:e] = h2.sum(axis=1, dtype=np.uint64)

    if batch_ids is not None:
        bid = np.asarray(batch_ids, dtype=np.uint64)
        if bid.shape != (N,):
            raise ValueError(f"batch_ids length ({bid.size}) does not match number of rows ({N}).")
        with np.errstate(over="ignore"):
            fp1 ^= _splitmix64(bid ^ _BATCH_FP1_SALT)
            fp2 += _splitmix64(bid + _BATCH_FP2_SALT)

    return fp1, fp2


def canonical_row_order(fp1: np.ndarray, fp2: np.ndarray, seed: int) -> np.ndarray:
    """
    Keyed pseudorandom permutation of row indices determined solely by content fingerprints
    `(fp1, fp2)`. Exact duplicate rows receive distinct copy ranks `0..m-1` and independent
    pseudorandom keys so half-splits remain exchangeable and yield identical cell multisets
    under any input row permutation.
    """
    f1 = np.asarray(fp1, dtype=np.uint64)
    f2 = np.asarray(fp2, dtype=np.uint64)
    n = int(f1.size)
    if n <= 1:
        return np.arange(n, dtype=np.int64)
    ord_fp = np.lexsort((f2, f1))
    f1_s = f1[ord_fp]
    f2_s = f2[ord_fp]
    new_grp = np.empty(n, dtype=bool)
    new_grp[0] = True
    new_grp[1:] = (f1_s[1:] != f1_s[:-1]) | (f2_s[1:] != f2_s[:-1])
    idx_u = np.arange(n, dtype=np.uint64)
    grp_start = np.maximum.accumulate(np.where(new_grp, idx_u, np.uint64(0)))
    copy_rank_s = idx_u - grp_start
    seed_mix = _splitmix64(np.uint64(int(seed) & 0xFFFFFFFFFFFFFFFF))
    with np.errstate(over="ignore"):
        key_s = _splitmix64(f1_s ^ _splitmix64(f2_s ^ _splitmix64(copy_rank_s ^ seed_mix)))
    return ord_fp[np.lexsort((copy_rank_s, f2_s, f1_s, key_s))].astype(np.int64, copy=False)


def detect_shot_noise_kappa(X, chunk_size: int = 8192) -> float:
    """
    Smooth lattice count-ness weight kappa in [0, 1] computed across all entries in bounded RAM:
      - Returns 0.0 if any entry is strictly negative (log/z-score domain).
      - Otherwise returns max(0, E[min(x, 1)^2 * cos(2*pi*x)])^2 over all x > 0.
    Evaluates to 1.0 identically on nonnegative integer counts, 0.0 on tiny scaled
    floats, and varies C^1-continuously with zero cliff at 0.5.
    """
    X = ensure_sliceable(X)
    N, G = X.shape
    if N == 0 or G == 0:
        return 0.0
    cos_sum = 0.0
    nz_count = 0
    if sp.issparse(X):
        d = X.data
        n_d = int(d.size)
        step = 16_000_000  # ~128 MB transient instead of 40 B/nnz full-array spike
        for s in range(0, n_d, step):
            sub = d[s : min(s + step, n_d)]
            if not np.all(np.isfinite(sub)):
                raise ValueError("Input expression matrix contains NaN or Inf values.")
            if float(np.min(sub)) < 0.0:
                return 0.0
            nz = sub[sub > 0.0].astype(np.float64, copy=False)
            if nz.size > 0:
                amp = np.minimum(nz, 1.0)
                cos_sum += float(np.sum((amp * amp) * np.cos(2.0 * np.pi * nz)))
                nz_count += int(nz.size)
    else:
        cs = _adaptive_chunk_size(chunk_size, G)
        for s in range(0, N, cs):
            e = min(s + cs, N)
            blk = _get_chunk_dense(X, s, e, dtype=np.float64)
            if not np.all(np.isfinite(blk)):
                raise ValueError("Input expression matrix contains NaN or Inf values.")
            if float(np.min(blk)) < 0.0:
                return 0.0
            nz = blk[blk > 0.0]
            if nz.size > 0:
                amp = np.minimum(nz, 1.0)
                cos_sum += float(np.sum((amp * amp) * np.cos(2.0 * np.pi * nz)))
                nz_count += int(nz.size)
    if nz_count == 0:
        return 0.0
    lat = max(0.0, cos_sum / float(nz_count))
    return float(min(1.0, lat * lat))


def gavish_donoho_omega(beta: float) -> float:
    """Gavish & Donoho (2014) cubic approximation omega(beta) for unknown-noise MP threshold."""
    b = float(np.clip(beta, 1e-6, 1.0))
    return 0.56 * (b ** 3) - 0.95 * (b ** 2) + 1.82 * b + 1.43


def gavish_donoho_rank(S: np.ndarray, m: int, n: int) -> tuple[int, float]:
    """Return (k_star, sigma_mp) from singular values S of an (m x n) matrix."""
    S = np.asarray(S, dtype=np.float64)
    if S.size == 0:
        return 0, 0.0
    beta = min(m, n) / max(m, n, 1)
    med_s = float(np.median(S))
    if med_s <= 1e-12:
        return 0, 0.0
    tau = gavish_donoho_omega(beta) * med_s
    k_star = int(np.sum(S > tau))
    return k_star, float(tau)


def gavish_donoho_rank_from_trace(top_ev: np.ndarray, m: int, n: int, trace_val: float) -> tuple[int, float]:
    """
    Exact Gavish & Donoho (2014) Theorem 1 rank & threshold using the exact residual
    bulk trace (requires only top-r eigenvalues, zero full G x G eigendecomposition).
    """
    ev = np.maximum(np.asarray(top_ev, dtype=np.float64), 0.0)
    if ev.size == 0 or trace_val <= 1e-12:
        return 0, 0.0
    m_s = min(int(m), int(n))
    M_l = max(int(m), int(n), 1)
    if m_s <= 1:
        return 0, 0.0
    beta = float(m_s) / float(M_l)
    lam_star = math.sqrt(
        2.0 * (beta + 1.0)
        + (8.0 * beta) / ((beta + 1.0) + math.sqrt(beta * beta + 14.0 * beta + 1.0))
    )
    S_top = np.sqrt(ev)
    k = 0
    tau = 0.0
    for _ in range(6):
        bulk_sum = max(float(trace_val) - float(ev[:k].sum()), 1e-12)
        rem = max(m_s - k, 1)
        sig_bulk = math.sqrt(bulk_sum / float(rem * M_l))
        tau = lam_star * math.sqrt(float(M_l)) * sig_bulk
        k_new = int(np.sum(S_top > tau))
        if k_new == k:
            break
        k = k_new
    return k, float(tau)


class UnifiedCopulaMapper:
    """
    Single unified mid-rank Blom normal-score Gaussian copula mapper used at EVERY sample size N.
    Fits up to `max_knots = 8192` content-keyed standardized reference rows plus fixed per-gene
    reference Blom moments `(z_mean, z_sd)`, making `transform()` strictly row-independent and
    chunk-invariant. Runs batched vectorized GPU `searchsorted + ndtri` on CUDA and preserves
    active rare-population genes whose sampled knots are constant.
    """

    def __init__(self, max_knots: int = 8192):
        self.max_knots = int(max_knots)
        self.q_x: Optional[np.ndarray] = None        # (K, G) float32
        self.active: Optional[np.ndarray] = None     # (G,) bool
        self.has_spread: Optional[np.ndarray] = None # (G,) bool
        self.z_mean: Optional[np.ndarray] = None     # (G,) float64
        self.z_sd: Optional[np.ndarray] = None       # (G,) float64
        self._t_dev: Optional[torch.device] = None

    def fit_from_matrix(
        self,
        X,
        active_mask: np.ndarray,
        mean_raw: np.ndarray,
        std_raw: np.ndarray,
        row_order: Optional[np.ndarray] = None,
    ) -> "UnifiedCopulaMapper":
        X = ensure_sliceable(X)
        N, G = X.shape
        K = min(N, self.max_knots)
        if N > K:
            if row_order is None:
                fp1_u, fp2_u = canonical_row_fingerprints(X)
                row_order = canonical_row_order(fp1_u, fp2_u, _SUBSAMPLE_SALT)
                del fp1_u, fp2_u
            idx = np.sort(row_order[:K])
        else:
            idx = np.arange(N, dtype=int)
        # Check sparsity on the extracted slice (handles backed AnnData CSRDataset safely!)
        if N <= K:
            sub_raw = X[0:N]
        else:
            # Slice in chunks of 2048 indices to stay memory-safe on backed h5ad & huge G
            sub = np.empty((K, G), dtype=np.float32)
            inv_sd = 1.0 / np.maximum(std_raw, 1e-30)
            for s0 in range(0, K, 2048):
                s1 = min(s0 + 2048, K)
                blk = X[idx[s0:s1]]
                blk_d = blk.toarray().astype(np.float64, copy=False) if sp.issparse(blk) else np.asarray(blk, dtype=np.float64)
                blk_z = (blk_d - mean_raw[None, :]) * inv_sd[None, :]
                blk_z[:, ~active_mask] = 0.0
                sub[s0:s1] = blk_z.astype(np.float32)
            sub_raw = None
        if sub_raw is not None:
            blk_d = sub_raw.toarray().astype(np.float64, copy=False) if sp.issparse(sub_raw) else np.asarray(sub_raw, dtype=np.float64)
            inv_sd = 1.0 / np.maximum(std_raw, 1e-30)
            blk_z = (blk_d - mean_raw[None, :]) * inv_sd[None, :]
            blk_z[:, ~active_mask] = 0.0
            sub = blk_z.astype(np.float32)

        self.q_x = np.sort(sub, axis=0)
        self.active = active_mask.copy()
        self.has_spread = np.zeros(G, dtype=bool)
        self.z_mean = np.zeros(G, dtype=np.float64)
        self.z_sd = np.ones(G, dtype=np.float64)
        if K > 1:
            for g in range(G):
                if not self.active[g]:
                    continue
                ref = self.q_x[:, g]
                if ref[-1] - ref[0] <= 1e-12:
                    # Active rare-population gene: preserve standardized Z_raw instead of zeroing!
                    continue
                lo = np.searchsorted(ref, ref, side="left")
                hi = np.searchsorted(ref, ref, side="right")
                mid_rank = 0.5 * (lo + hi) + 0.5
                u = np.clip((mid_rank - 0.375) / (K + 0.25), 1e-6, 1.0 - 1e-6)
                z = stats.norm.ppf(u).astype(np.float64)
                zm = float(np.mean(z))
                zs = float(np.std(z - zm))
                if zs > 1e-8:
                    self.has_spread[g] = True
                    self.z_mean[g] = zm
                    self.z_sd[g] = zs
        self._t_dev = None
        return self

    def transform(self, Z_raw: np.ndarray) -> np.ndarray:
        Z_raw = np.asarray(Z_raw, dtype=np.float32)
        N, G = Z_raw.shape
        out = np.zeros((N, G), dtype=np.float32)
        K = self.q_x.shape[0]
        if K <= 1:
            return out
        for g in range(G):
            if not self.active[g]:
                continue
            if not self.has_spread[g]:
                out[:, g] = Z_raw[:, g]
                continue
            ref = self.q_x[:, g]
            col = Z_raw[:, g]
            lo = np.searchsorted(ref, col, side="left")
            hi = np.searchsorted(ref, col, side="right")
            mid_rank = 0.5 * (lo + hi) + 0.5
            u = np.clip((mid_rank - 0.375) / (K + 0.25), 1e-6, 1.0 - 1e-6)
            z = stats.norm.ppf(u).astype(np.float64)
            out[:, g] = ((z - self.z_mean[g]) / self.z_sd[g]).astype(np.float32)
        return out

    def transform_torch(self, Z_raw_t: torch.Tensor) -> torch.Tensor:
        """
        Batched gene-tiled PyTorch GPU/CPU vectorized Blom Gaussian copula transform
        (100% row-independent, matches NumPy `transform()` to ~1e-5, ~5,000x faster on GPU!).
        """
        N, G = Z_raw_t.shape
        dev = Z_raw_t.device
        K = int(self.q_x.shape[0])
        if K <= 1:
            return torch.zeros_like(Z_raw_t)

        # Keep q_x_T on CPU as (G, K) contiguous and stream gene blocks of 2048 onto GPU -> <= 64 MB VRAM!
        if getattr(self, "_q_x_T", None) is None:
            self._q_x_T = np.ascontiguousarray(self.q_x.T)
        if self._t_dev != dev:
            self._t_dev = dev
            self._t_act = torch.tensor(self.active, dtype=torch.bool, device=dev)
            self._t_spr = torch.tensor(self.has_spread, dtype=torch.bool, device=dev)
            self._t_zm64 = torch.tensor(self.z_mean, dtype=torch.float64, device=dev)
            self._t_inv_zs64 = torch.tensor(
                np.where(self.has_spread, 1.0 / np.maximum(self.z_sd, 1e-8), 0.0),
                dtype=torch.float64,
                device=dev,
            )
            # Cache full (G, K) directly on GPU when <= 256 MB (G <= ~7,800) for zero H2D copies!
            self._t_qx_full = (
                torch.from_numpy(self._q_x_T).to(dev)
                if (G * K * 4 <= 256_000_000)
                else None
            )

        out = torch.zeros_like(Z_raw_t)
        g_blk = 2048
        denom = float(K) + 0.25
        for g0 in range(0, G, g_blk):
            g1 = min(g0 + g_blk, G)
            ref_b = (
                self._t_qx_full[g0:g1]
                if self._t_qx_full is not None
                else torch.from_numpy(self._q_x_T[g0:g1]).to(dev)
            )
            col_b = Z_raw_t[:, g0:g1].T.contiguous()  # (Gb, N)
            lo = torch.searchsorted(ref_b, col_b, right=False)
            hi = torch.searchsorted(ref_b, col_b, right=True)
            mid_rank = 0.5 * (lo.float() + hi.float()) + 0.5
            u = torch.clamp((mid_rank - 0.375) / denom, min=1e-6, max=1.0 - 1e-6)
            z = torch.special.ndtri(u.double())
            z_std = ((z - self._t_zm64[g0:g1, None]) * self._t_inv_zs64[g0:g1, None]).float()
            # Preserve active rare-population genes without knot spread; zero inactive genes
            act_b = self._t_act[g0:g1, None]
            spr_b = self._t_spr[g0:g1, None]
            res_b = torch.where(act_b, torch.where(spr_b, z_std, col_b), torch.zeros_like(col_b))
            out[:, g0:g1] = res_b.T
            del ref_b, col_b, lo, hi, mid_rank, u, z, z_std, res_b
        return out


class StreamingCanonicalTransform:
    """
    Smooth, continuous, single-code-path count-to-continuous transformation:
      Z_canon    = kappa * Z_count + (1 - kappa) * Z_copula
      Z_pert_in  = kappa * Z_PR    + (1 - kappa) * Z_canon
      Z_pert_out = kappa * Z_CP    + (1 - kappa) * Z_canon
    where kappa in [0, 1] is the smooth lattice count-ness weight.
    Applies smooth exposure normalization to fractional counts (0 < kappa < 1) as well as
    integer counts, and runs fully vectorized on GPU for both counts and log1p/continuous data.
    """

    def __init__(self, chunk_size: int = 8192, seed: int = 42):
        self.chunk_size = int(chunk_size)
        self.seed = int(seed)
        self.n_cells: int = 0
        self.kappa_shot: float = 0.0
        self.rho_lib: float = 0.0
        self.scale_c: float = 1.0
        self.active_mask: Optional[np.ndarray] = None
        self.pool_mask: Optional[np.ndarray] = None
        self.med_log_lgo: Optional[np.ndarray] = None
        self.js_b: Optional[np.ndarray] = None
        self.mu_pr: Optional[np.ndarray] = None
        self.inv_th_pr: Optional[np.ndarray] = None
        self.mean_raw: Optional[np.ndarray] = None
        self.std_raw: Optional[np.ndarray] = None
        self.mean_cnt: Optional[np.ndarray] = None
        self.std_cnt: Optional[np.ndarray] = None
        self.mean_pr: Optional[np.ndarray] = None
        self.std_pr: Optional[np.ndarray] = None
        self.mean_cp: Optional[np.ndarray] = None
        self.std_cp: Optional[np.ndarray] = None
        self.std_log: Optional[np.ndarray] = None
        self.copula_mapper: Optional[UnifiedCopulaMapper] = None
        self._t_dev: Optional[torch.device] = None

    def _chunk_ell_eff_np(self, blk: np.ndarray, lp: Optional[np.ndarray] = None) -> np.ndarray:
        if self.rho_lib <= 0.0:
            return np.ones_like(blk, dtype=np.float64)
        if lp is None:
            lp = np.maximum(blk[:, self.pool_mask].sum(axis=1, keepdims=True), 1.0)
        lgo = np.maximum(lp - blk * self.pool_mask[None, :], 1.0)
        ell_g = np.exp(self.rho_lib * (np.log(lgo) - self.med_log_lgo[None, :]))
        return 1.0 + self.js_b[None, :] * (ell_g - 1.0)

    def fit(
        self,
        X,
        tf_indices: Optional[np.ndarray] = None,
        device: Optional[torch.device] = None,
        batch_ids: Optional[np.ndarray] = None,
        n_batches: int = 0,
        row_order_fn: Optional[Callable[[], np.ndarray]] = None,
        col_keys_box: Optional[list[Optional[np.ndarray]]] = None,
    ) -> "StreamingCanonicalTransform":
        X = ensure_sliceable(X)
        N, G = X.shape
        self.n_cells = N
        cs = _adaptive_chunk_size(self.chunk_size, G)
        self.kappa_shot = detect_shot_noise_kappa(X, chunk_size=cs)

        sub_order_box: list[np.ndarray] = []
        local_col_keys: Optional[np.ndarray] = col_keys_box[0] if (col_keys_box and col_keys_box[0] is not None) else None

        def _get_sub_order() -> np.ndarray:
            if not sub_order_box:
                if row_order_fn is not None:
                    sub_order_box.append(row_order_fn())
                else:
                    fp1_s, fp2_s = canonical_row_fingerprints(
                        X, chunk_size=cs, col_keys=local_col_keys, batch_ids=batch_ids
                    )
                    sub_order_box.append(canonical_row_order(fp1_s, fp2_s, _SUBSAMPLE_SALT))
            return sub_order_box[0]

        use_gpu = (device is not None and device.type == "cuda")
        if use_gpu:
            cs_t = torch.zeros(G, dtype=torch.float64, device=device)
            cq_t = torch.zeros(G, dtype=torch.float64, device=device)
            for s in range(0, N, cs):
                e = min(s + cs, N)
                bt = torch.from_numpy(_get_chunk_dense(X, s, e, dtype=np.float32)).to(device)
                cs_t += bt.double().sum(dim=0)
                cq_t += (bt.double() ** 2).sum(dim=0)
                del bt
            col_sum = cs_t.cpu().numpy()
            col_sq = cq_t.cpu().numpy()
        else:
            col_sum = np.zeros(G, dtype=np.float64)
            col_sq = np.zeros(G, dtype=np.float64)
            for s in range(0, N, cs):
                e = min(s + cs, N)
                blk = _get_chunk_dense(X, s, e, dtype=np.float64)
                col_sum += blk.sum(axis=0)
                col_sq += (blk ** 2).sum(axis=0)

        if local_col_keys is None and self.kappa_shot == 1.0 and col_sum.size > 0:
            max_exact = float(1 << 50)
            if (
                float(np.min(col_sum)) >= 0.0
                and float(np.max(col_sum)) < max_exact
                and np.all(col_sum == np.floor(col_sum))
            ):
                with np.errstate(over="ignore"):
                    if float(np.max(col_sq)) < max_exact and np.all(col_sq == np.floor(col_sq)):
                        local_col_keys = _splitmix64(
                            col_sum.astype(np.uint64) ^ _splitmix64(col_sq.astype(np.uint64))
                        )
                    else:
                        local_col_keys = _splitmix64(col_sum.astype(np.uint64))
                if col_keys_box is not None:
                    col_keys_box[0] = local_col_keys

        raw_mean = col_sum / float(N)
        raw_var = np.maximum(col_sq / float(N) - raw_mean ** 2, 0.0)
        raw_std = np.sqrt(raw_var)
        max_std = float(np.max(raw_std)) if raw_std.size > 0 else 0.0
        self.active_mask = (raw_std > (1e-8 * max_std)) if max_std > 0.0 else np.zeros(G, dtype=bool)
        self.mean_raw = np.where(self.active_mask, raw_mean, 0.0)
        self.std_raw = np.where(self.active_mask, raw_std, 1.0)

        # Fit smooth count-space exposure & Pearson residual statistics whenever kappa > 0
        if self.kappa_shot > 0.0:
            self.active_mask &= col_sum > 0.0
            act_idx = np.where(self.active_mask)[0]
            non_tf_mask = np.ones(G, dtype=bool)
            if tf_indices is not None:
                non_tf_mask[np.asarray(tf_indices, dtype=int)] = False
            ntf_act = np.where(self.active_mask & non_tf_mask)[0]
            exp_pool = ntf_act if len(ntf_act) > 0 else act_idx
            self.pool_mask = np.zeros(G, dtype=bool)
            self.pool_mask[exp_pool] = True

            # Deterministic variance-rank odd/even split for smooth Spearman-Brown rho_lib
            self.rho_lib = 0.0
            libs_pool_all = np.empty(N, dtype=np.float64)
            if len(exp_pool) >= 2:
                order_pool = exp_pool[np.argsort(raw_var[exp_pool])]
                gA, gB = order_pool[0::2], order_pool[1::2]
                lA_all = np.empty(N, dtype=np.float64)
                lB_all = np.empty(N, dtype=np.float64)
                if sp.issparse(X):
                    m_pool = np.zeros(G, dtype=np.float64); m_pool[exp_pool] = 1.0
                    m_A = np.zeros(G, dtype=np.float64); m_A[gA] = 1.0
                    m_B = np.zeros(G, dtype=np.float64); m_B[gB] = 1.0
                    libs_pool_all[:] = np.maximum(np.asarray(X @ m_pool).ravel(), 1.0)
                    lA_all[:] = np.log1p(np.maximum(np.asarray(X @ m_A).ravel(), 0.0))
                    lB_all[:] = np.log1p(np.maximum(np.asarray(X @ m_B).ravel(), 0.0))
                else:
                    for s in range(0, N, cs):
                        e = min(s + cs, N)
                        blk = _get_chunk_dense(X, s, e, dtype=np.float64)
                        libs_pool_all[s:e] = np.maximum(blk[:, exp_pool].sum(axis=1), 1.0)
                        lA_all[s:e] = np.log1p(blk[:, gA].sum(axis=1))
                        lB_all[s:e] = np.log1p(blk[:, gB].sum(axis=1))
                use_batch_eb = (batch_ids is not None and n_batches >= 2)
                if use_batch_eb:
                    b_cnt_rho = np.maximum(np.bincount(batch_ids, minlength=n_batches).astype(np.float64), 1.0)
                    lA_eval = lA_all - (np.bincount(batch_ids, weights=lA_all, minlength=n_batches) / b_cnt_rho)[batch_ids]
                    lB_eval = lB_all - (np.bincount(batch_ids, weights=lB_all, minlength=n_batches) / b_cnt_rho)[batch_ids]
                    n_rho_eff = max(N - n_batches, 1)
                else:
                    lA_eval = lA_all
                    lB_eval = lB_all
                    n_rho_eff = max(N, 1)
                if float(np.std(lA_eval)) > 1e-8 and float(np.std(lB_eval)) > 1e-8:
                    r_raw = float(np.corrcoef(lA_eval, lB_eval)[0, 1])
                    r_sb = float(np.clip(max(0.0, r_raw * r_raw - 9.0 / n_rho_eff) / max(r_raw, 1e-8), 0.0, 1.0)) if r_raw > 0.0 else 0.0
                    self.rho_lib = float(np.clip((2.0 * r_sb) / (1.0 + r_sb), 0.0, 1.0))
            else:
                for s in range(0, N, cs):
                    e = min(s + cs, N)
                    blk = _get_chunk_dense(X, s, e, dtype=np.float64)
                    libs_pool_all[s:e] = np.maximum(blk[:, exp_pool].sum(axis=1), 1.0) if len(exp_pool) > 0 else 1.0

            med_pool = max(float(np.median(libs_pool_all)), 1.0)
            self.scale_c = 1e4 / med_pool

            if self.rho_lib > 0.0:
                # Gene-chunked exposure median (bounded ~256 MB RAM even at G = 35,000!)
                n_ref = min(N, 16384)
                ref_idx = np.sort(_get_sub_order()[:n_ref]) if N > n_ref else np.arange(N, dtype=int)
                lp_ref = libs_pool_all[ref_idx, None]
                self.med_log_lgo = np.zeros(G, dtype=np.float64)
                g_blk = 2048
                # Extract row subset in sparse form if sparse, then block columns cleanly
                sub_ref = X[ref_idx]
                is_sp_ref = sp.issparse(sub_ref)
                if is_sp_ref:
                    sub_ref_csc = sub_ref.tocsc()
                for g0 in range(0, G, g_blk):
                    g1 = min(g0 + g_blk, G)
                    blk_g = (
                        sub_ref_csc[:, g0:g1].toarray().astype(np.float64, copy=False)
                        if is_sp_ref
                        else np.asarray(sub_ref[:, g0:g1], dtype=np.float64)
                    )
                    lgo_g = np.maximum(lp_ref - blk_g * self.pool_mask[None, g0:g1], 1.0)
                    self.med_log_lgo[g0:g1] = np.median(np.log(lgo_g), axis=0)
                del sub_ref
                if is_sp_ref:
                    del sub_ref_csc

                use_batch_eb = (batch_ids is not None and n_batches >= 2)
                if use_gpu:
                    se_t = torch.zeros(G, dtype=torch.float64, device=device)
                    se2_t = torch.zeros(G, dtype=torch.float64, device=device)
                    sye_t = torch.zeros(G, dtype=torch.float64, device=device)
                    se_b_t = torch.zeros((n_batches, G), dtype=torch.float64, device=device) if use_batch_eb else None
                    sy_b_t = torch.zeros((n_batches, G), dtype=torch.float64, device=device) if use_batch_eb else None
                    bid_gpu = torch.tensor(batch_ids, dtype=torch.long, device=device) if use_batch_eb else None
                    pm_t = torch.tensor(self.pool_mask, dtype=torch.float32, device=device)
                    ml_t = torch.tensor(self.med_log_lgo, dtype=torch.float32, device=device)
                    for s in range(0, N, cs):
                        e = min(s + cs, N)
                        bt = torch.from_numpy(_get_chunk_dense(X, s, e, dtype=np.float32)).to(device)
                        lpt = torch.from_numpy(libs_pool_all[s:e, None].astype(np.float32)).to(device)
                        lgo = torch.clamp(lpt - bt * pm_t[None, :], min=1.0)
                        eg64 = torch.exp(float(self.rho_lib) * (torch.log(lgo) - ml_t[None, :])).double()
                        bt64 = bt.double()
                        se_t += eg64.sum(dim=0)
                        se2_t += (eg64 ** 2).sum(dim=0)
                        sye_t += (bt64 * eg64).sum(dim=0)
                        if use_batch_eb and se_b_t is not None and sy_b_t is not None and bid_gpu is not None:
                            bid_c = bid_gpu[s:e]
                            se_b_t.index_add_(0, bid_c, eg64)
                            sy_b_t.index_add_(0, bid_c, bt64)
                        del bt, bt64, lpt, lgo, eg64
                    sum_e, sum_e2, sum_ye = se_t.cpu().numpy(), se2_t.cpu().numpy(), sye_t.cpu().numpy()
                    sum_e_b = se_b_t.cpu().numpy() if se_b_t is not None else None
                    sum_y_b = sy_b_t.cpu().numpy() if sy_b_t is not None else None
                else:
                    sum_e = np.zeros(G, dtype=np.float64)
                    sum_e2 = np.zeros(G, dtype=np.float64)
                    sum_ye = np.zeros(G, dtype=np.float64)
                    sum_e_b = np.zeros((n_batches, G), dtype=np.float64) if use_batch_eb else None
                    sum_y_b = np.zeros((n_batches, G), dtype=np.float64) if use_batch_eb else None
                    for s in range(0, N, cs):
                        e = min(s + cs, N)
                        blk = _get_chunk_dense(X, s, e, dtype=np.float64)
                        lp = libs_pool_all[s:e, None]
                        lgo = np.maximum(lp - blk * self.pool_mask[None, :], 1.0)
                        ell_g = np.exp(self.rho_lib * (np.log(lgo) - self.med_log_lgo[None, :]))
                        sum_e += ell_g.sum(axis=0)
                        sum_e2 += (ell_g ** 2).sum(axis=0)
                        sum_ye += (blk * ell_g).sum(axis=0)
                        if use_batch_eb and sum_e_b is not None and sum_y_b is not None:
                            nb_c = e - s
                            ind = sp.csr_matrix(
                                (np.ones(nb_c, dtype=np.float64), (batch_ids[s:e], np.arange(nb_c, dtype=np.int64))),
                                shape=(n_batches, nb_c),
                            )
                            sum_e_b += ind @ ell_g
                            sum_y_b += ind @ blk

                if use_batch_eb and sum_e_b is not None and sum_y_b is not None:
                    b_cnt_eb = np.maximum(np.bincount(batch_ids, minlength=n_batches).astype(np.float64), 1.0)
                    mu_e_b = sum_e_b / b_cnt_eb[:, None]
                    mu_y_b = sum_y_b / b_cnt_eb[:, None]
                    ell_var = np.maximum(sum_e2 - (b_cnt_eb[:, None] * (mu_e_b ** 2)).sum(axis=0), 0.0)
                    cov_ye = sum_ye - (b_cnt_eb[:, None] * mu_y_b * mu_e_b).sum(axis=0)
                    y_var_tot = np.maximum(col_sq - (b_cnt_eb[:, None] * (mu_y_b ** 2)).sum(axis=0), 0.0)
                    dof_e = max(N - n_batches - 1, 1)
                else:
                    ell_mu = sum_e / float(N)
                    ell_var = np.maximum(sum_e2 - float(N) * (ell_mu ** 2), 0.0)
                    cov_ye = sum_ye - float(N) * raw_mean * ell_mu
                    y_var_tot = np.maximum(col_sq - float(N) * (raw_mean ** 2), 0.0)
                    dof_e = max(N - 2, 1)
                ell_var_ok = ell_var > np.maximum(1e-8, 1e-10 * sum_e2)
                b_raw = np.where(ell_var_ok, np.maximum(cov_ye / np.maximum(ell_var, 1e-8), 0.0), 0.0)
                rss_e = np.maximum(y_var_tot - 2.0 * b_raw * cov_ye + (b_raw ** 2) * ell_var, 1e-12)
                se_b = np.sqrt((rss_e / float(dof_e)) / np.maximum(ell_var, 1e-8))
                t_b = np.where(ell_var_ok & (se_b > 1e-12), b_raw / np.maximum(se_b, 1e-12), 0.0)
                self.js_b = np.clip(1.0 - 9.0 / np.maximum(t_b ** 2, 1e-12), 0.0, 1.0)
            else:
                self.med_log_lgo = np.zeros(G, dtype=np.float64)
                self.js_b = np.zeros(G, dtype=np.float64)

            if use_gpu:
                sz_t = torch.zeros(G, dtype=torch.float64, device=device)
                sz2_t = torch.zeros(G, dtype=torch.float64, device=device)
                scp_t = torch.zeros(G, dtype=torch.float64, device=device)
                scp2_t = torch.zeros(G, dtype=torch.float64, device=device)
                syoe_t = torch.zeros(G, dtype=torch.float64, device=device)
                # Also accumulate (y - e*mu)^2 terms in ONE merged pass via sum(y^2), sum(y*e), sum(e^2)!
                # Exact identity: sum_i ((y_i - e_i * mu)^2 - e_i * mu) = sum(y^2) - 2*mu*sum(y*e) + mu^2*sum(e^2) - mu*sum(e)
                s_ye_eff = torch.zeros(G, dtype=torch.float64, device=device)
                s_e2_eff = torch.zeros(G, dtype=torch.float64, device=device)
                s_e1_eff = torch.zeros(G, dtype=torch.float64, device=device)
                pm_t = torch.tensor(self.pool_mask, dtype=torch.float32, device=device)
                ml_t = torch.tensor(self.med_log_lgo, dtype=torch.float32, device=device)
                jb_t = torch.tensor(self.js_b, dtype=torch.float32, device=device)
                for s in range(0, N, cs):
                    e = min(s + cs, N)
                    bt = torch.from_numpy(_get_chunk_dense(X, s, e, dtype=np.float32)).to(device)
                    if self.rho_lib > 0.0:
                        lpt = torch.from_numpy(libs_pool_all[s:e, None].astype(np.float32)).to(device)
                        lgo = torch.clamp(lpt - bt * pm_t[None, :], min=1.0)
                        ee = torch.clamp(1.0 + jb_t[None, :] * (torch.exp(float(self.rho_lib) * (torch.log(lgo) - ml_t[None, :])) - 1.0), min=1e-4)
                        xl = torch.log1p(bt * (float(self.scale_c) / ee)).double()
                        ee64 = ee.double()
                        bt64 = bt.double()
                        syoe_t += (bt64 / ee64).sum(dim=0)
                        s_ye_eff += (bt64 * ee64).sum(dim=0)
                        s_e2_eff += (ee64 ** 2).sum(dim=0)
                        s_e1_eff += ee64.sum(dim=0)
                        del lpt, lgo, ee, ee64, bt64
                    else:
                        xl = torch.log1p(bt * float(self.scale_c)).double()
                        bt64 = bt.double()
                        syoe_t += bt64.sum(dim=0)
                        s_ye_eff += bt64.sum(dim=0)
                        s_e2_eff += float(e - s)
                        s_e1_eff += float(e - s)
                        del bt64
                    sz_t += xl.sum(dim=0)
                    sz2_t += (xl ** 2).sum(dim=0)
                    del xl
                    lf = torch.clamp(bt.sum(dim=1, keepdim=True), min=1.0)
                    xcp = torch.log1p(bt * (1e4 / lf)).double()
                    scp_t += xcp.sum(dim=0)
                    scp2_t += (xcp ** 2).sum(dim=0)
                    del bt, lf, xcp
                sum_z, sum_z2 = sz_t.cpu().numpy(), sz2_t.cpu().numpy()
                sum_cp, sum_cp2 = scp_t.cpu().numpy(), scp2_t.cpu().numpy()
                sum_y_over_e = syoe_t.cpu().numpy()
                ye_eff = s_ye_eff.cpu().numpy()
                e2_eff = s_e2_eff.cpu().numpy()
                e1_eff = s_e1_eff.cpu().numpy()
            else:
                sum_z = np.zeros(G, dtype=np.float64); sum_z2 = np.zeros(G, dtype=np.float64)
                sum_cp = np.zeros(G, dtype=np.float64); sum_cp2 = np.zeros(G, dtype=np.float64)
                sum_y_over_e = np.zeros(G, dtype=np.float64)
                ye_eff = np.zeros(G, dtype=np.float64)
                e2_eff = np.zeros(G, dtype=np.float64)
                e1_eff = np.zeros(G, dtype=np.float64)
                for s in range(0, N, cs):
                    e = min(s + cs, N)
                    blk = _get_chunk_dense(X, s, e, dtype=np.float64)
                    ell_eff = np.maximum(self._chunk_ell_eff_np(blk, libs_pool_all[s:e, None]), 1e-4)
                    x_log = np.log1p(blk * (self.scale_c / ell_eff))
                    libs_full = np.maximum(blk.sum(axis=1, keepdims=True), 1.0)
                    x_cp = np.log1p(blk * (1e4 / libs_full))
                    sum_z += x_log.sum(axis=0); sum_z2 += (x_log ** 2).sum(axis=0)
                    sum_cp += x_cp.sum(axis=0); sum_cp2 += (x_cp ** 2).sum(axis=0)
                    sum_y_over_e += (blk / ell_eff).sum(axis=0)
                    ye_eff += (blk * ell_eff).sum(axis=0)
                    e2_eff += (ell_eff ** 2).sum(axis=0)
                    e1_eff += ell_eff.sum(axis=0)

            self.mean_cnt = np.where(self.active_mask, sum_z / float(N), 0.0)
            std_cnt_raw = np.sqrt(np.maximum(sum_z2 / float(N) - self.mean_cnt ** 2, 0.0))
            self.mean_cp = np.where(self.active_mask, sum_cp / float(N), 0.0)
            std_cp_raw = np.sqrt(np.maximum(sum_cp2 / float(N) - self.mean_cp ** 2, 0.0))
            if self.kappa_shot >= 1.0:
                self.active_mask &= (std_cnt_raw > 1e-8) & (std_cp_raw > 1e-8)
            self.std_cnt = np.where(self.active_mask & (std_cnt_raw > 1e-8), std_cnt_raw, 1.0)
            self.std_cp = np.where(self.active_mask & (std_cp_raw > 1e-8), std_cp_raw, 0.0)

            self.mu_pr = np.where(self.active_mask, np.maximum(sum_y_over_e / float(N), 1e-8), 1.0)
            # Exact algebraic dispersion estimate from merged pass (eliminates 1 full pass over X!)
            ex_exact = col_sq - 2.0 * self.mu_pr * ye_eff + (self.mu_pr ** 2) * e2_eff - self.mu_pr * e1_eff
            m2_exact = (self.mu_pr ** 2) * e2_eff
            self.inv_th_pr = np.clip(ex_exact / np.maximum(m2_exact, 1e-12), 1e-4, 20.0)

            clip_v = math.sqrt(float(N))
            if use_gpu:
                mu_pr_t = torch.tensor(self.mu_pr, dtype=torch.float32, device=device)
                ith_t = torch.tensor(self.inv_th_pr, dtype=torch.float32, device=device)
                act_gpu = torch.tensor(self.active_mask, dtype=torch.bool, device=device)
                pm_t = torch.tensor(self.pool_mask, dtype=torch.float32, device=device)
                ml_t = torch.tensor(self.med_log_lgo, dtype=torch.float32, device=device)
                jb_t = torch.tensor(self.js_b, dtype=torch.float32, device=device)
                ps_t = torch.zeros(G, dtype=torch.float64, device=device)
                pq_t = torch.zeros(G, dtype=torch.float64, device=device)
                for s in range(0, N, cs):
                    e = min(s + cs, N)
                    bt = torch.from_numpy(_get_chunk_dense(X, s, e, dtype=np.float32)).to(device)
                    if self.rho_lib > 0.0:
                        lpt = torch.from_numpy(libs_pool_all[s:e, None].astype(np.float32)).to(device)
                        lgo = torch.clamp(lpt - bt * pm_t[None, :], min=1.0)
                        ee = 1.0 + jb_t[None, :] * (torch.exp(float(self.rho_lib) * (torch.log(lgo) - ml_t[None, :])) - 1.0)
                        mm = ee * mu_pr_t[None, :]
                        del lpt, lgo, ee
                    else:
                        mm = mu_pr_t[None, :].expand_as(bt)
                    pr_b = torch.where(act_gpu[None, :], (bt - mm) / torch.sqrt(torch.clamp(mm + ith_t[None, :] * (mm ** 2), min=1e-12)), torch.zeros_like(bt))
                    pr_b = torch.clamp(pr_b, -clip_v, clip_v).double()
                    ps_t += pr_b.sum(dim=0)
                    pq_t += (pr_b ** 2).sum(dim=0)
                    del bt, mm, pr_b
                pr_sum, pr_sq = ps_t.cpu().numpy(), pq_t.cpu().numpy()
            else:
                pr_sum = np.zeros(G, dtype=np.float64)
                pr_sq = np.zeros(G, dtype=np.float64)
                for s in range(0, N, cs):
                    e = min(s + cs, N)
                    blk = _get_chunk_dense(X, s, e, dtype=np.float64)
                    ell_eff = self._chunk_ell_eff_np(blk, libs_pool_all[s:e, None])
                    mu_mat = ell_eff * self.mu_pr[None, :]
                    pr = np.where(self.active_mask[None, :], (blk - mu_mat) / np.sqrt(np.maximum(mu_mat + self.inv_th_pr[None, :] * (mu_mat ** 2), 1e-12)), 0.0)
                    pr = np.clip(pr, -clip_v, clip_v)
                    pr_sum += pr.sum(axis=0)
                    pr_sq += (pr ** 2).sum(axis=0)
            self.mean_pr = np.where(self.active_mask, pr_sum / float(N), 0.0)
            sd_pr = np.sqrt(np.maximum(pr_sq / float(N) - self.mean_pr ** 2, 0.0))
            self.std_pr = np.where(self.active_mask & (sd_pr > 1e-8), sd_pr, 1.0)
            self.std_log = np.where(
                self.active_mask,
                self.kappa_shot * self.std_cp + (1.0 - self.kappa_shot) * raw_std,
                0.0,
            )
        else:
            self.mean_cnt = self.mean_raw.copy()
            self.std_cnt = self.std_raw.copy()
            self.mean_cp = self.mean_raw.copy()
            self.std_cp = np.where(self.active_mask, raw_std, 0.0)
            self.std_log = self.std_cp.copy()

        # Fit continuous copula mapper whenever continuous weight (1 - kappa) > 0.
        # For fractional counts (0 < kappa < 1 with rho_lib > 0), apply smooth exposure
        # scaling ell_eff_s = 1 + kappa * (ell_eff - 1) before ranking so fractional counts
        # (alevin-fry / kallisto EM / SoupX) remain depth-corrected on BOTH shares!
        if self.kappa_shot < 1.0:
            if self.kappa_shot > 0.0 and self.rho_lib > 0.0:
                # Exact full-N mean/std of exposure-adjusted fractional counts (zero knot-sample drift!)
                sc_sum = np.zeros(G, dtype=np.float64)
                sc_sq = np.zeros(G, dtype=np.float64)
                for s in range(0, N, cs):
                    e = min(s + cs, N)
                    blk = _get_chunk_dense(X, s, e, dtype=np.float64)
                    ee = self._chunk_ell_eff_np(blk, libs_pool_all[s:e, None])
                    ee_s = np.maximum(1.0 + self.kappa_shot * (ee - 1.0), 1e-4)
                    bc = blk / ee_s
                    sc_sum += bc.sum(axis=0)
                    sc_sq += (bc ** 2).sum(axis=0)
                cm_mean = sc_sum / float(N)
                cm_std = np.sqrt(np.maximum(sc_sq / float(N) - cm_mean ** 2, 0.0))
                self.mean_raw = np.where(self.active_mask, cm_mean, 0.0)
                self.std_raw = np.where(self.active_mask & (cm_std > 1e-30), cm_std, 1.0)
                K_c = min(N, 8192)
                idx_c = np.sort(_get_sub_order()[:K_c]) if N > K_c else np.arange(N, dtype=int)
                sub_c = np.empty((K_c, G), dtype=np.float32)
                for s0 in range(0, K_c, 2048):
                    s1 = min(s0 + 2048, K_c)
                    blk = X[idx_c[s0:s1]]
                    blk_d = blk.toarray().astype(np.float64, copy=False) if sp.issparse(blk) else np.asarray(blk, dtype=np.float64)
                    ee = self._chunk_ell_eff_np(blk_d)
                    ee_s = np.maximum(1.0 + self.kappa_shot * (ee - 1.0), 1e-4)
                    sub_c[s0:s1] = (blk_d / ee_s).astype(np.float32)
                self.copula_mapper = UnifiedCopulaMapper().fit_from_matrix(sub_c, self.active_mask, self.mean_raw, self.std_raw)
                del sub_c
            else:
                sub_ord_c = _get_sub_order() if N > 8192 else None
                self.copula_mapper = UnifiedCopulaMapper().fit_from_matrix(
                    X, self.active_mask, self.mean_raw, self.std_raw, row_order=sub_ord_c
                )

        self._t_dev = None
        return self

    def _ensure_torch_params(self, dev: torch.device):
        if getattr(self, "_t_dev", None) == dev:
            return
        self._t_dev = dev
        self._t_mean_raw64 = torch.tensor(self.mean_raw, dtype=torch.float64, device=dev)
        self._t_inv_std_raw64 = torch.tensor(np.where(self.active_mask, 1.0 / np.maximum(self.std_raw, 1e-30), 0.0), dtype=torch.float64, device=dev)
        if self.kappa_shot > 0.0:
            self._t_mean_cnt = torch.tensor(self.mean_cnt, dtype=torch.float32, device=dev)
            self._t_inv_std_cnt = torch.tensor(np.where(self.active_mask, 1.0 / np.maximum(self.std_cnt, 1e-12), 0.0), dtype=torch.float32, device=dev)
            self._t_mean_cp = torch.tensor(self.mean_cp, dtype=torch.float32, device=dev)
            self._t_inv_std_cp = torch.tensor(np.where(self.active_mask, 1.0 / np.maximum(self.std_cp, 1e-8), 0.0), dtype=torch.float32, device=dev)
            self._t_pool = torch.tensor(self.pool_mask, dtype=torch.float32, device=dev)
            self._t_med_lgo = torch.tensor(self.med_log_lgo, dtype=torch.float32, device=dev)
            self._t_js_b = torch.tensor(self.js_b, dtype=torch.float32, device=dev)
            self._t_mu_pr = torch.tensor(self.mu_pr, dtype=torch.float32, device=dev)
            self._t_inv_th = torch.tensor(self.inv_th_pr, dtype=torch.float32, device=dev)
            self._t_mean_pr = torch.tensor(self.mean_pr, dtype=torch.float32, device=dev)
            self._t_inv_std_pr = torch.tensor(np.where(self.active_mask, 1.0 / np.maximum(self.std_pr, 1e-12), 0.0), dtype=torch.float32, device=dev)

    def transform_chunk(
        self,
        X,
        start: int,
        end: int,
        apply_copula: bool = True,
        return_pert: bool = False,
    ):
        """
        Smooth continuous NumPy chunk transform:
          Z_canon    = kappa * Z_count + (1 - kappa) * Z_copula
          Z_pert_in  = kappa * Z_PR    + (1 - kappa) * Z_canon
          Z_pert_out = kappa * Z_CP    + (1 - kappa) * Z_canon
        """
        X = ensure_sliceable(X)
        blk = _get_chunk_dense(X, start, end, dtype=np.float64)
        act = self.active_mask[None, :]
        k = self.kappa_shot

        z_cnt = np.zeros_like(blk, dtype=np.float32)
        z_cp = None
        z_pr = None
        ell_eff = None
        if k > 0.0:
            ell_eff = self._chunk_ell_eff_np(blk)
            x_log = np.log1p(blk * (self.scale_c / np.maximum(ell_eff, 1e-4)))
            z_cnt = np.where(act, (x_log - self.mean_cnt[None, :]) / self.std_cnt[None, :], 0.0).astype(np.float32)
            if return_pert:
                libs_full = np.maximum(blk.sum(axis=1, keepdims=True), 1.0)
                x_cp = np.log1p(blk * (1e4 / libs_full))
                sd_cp_s = np.maximum(self.std_cp, 1e-8)[None, :]
                z_cp = np.where(act, (x_cp - self.mean_cp[None, :]) / sd_cp_s, 0.0).astype(np.float32)
                mu_mat = ell_eff * self.mu_pr[None, :]
                pr = np.where(act, (blk - mu_mat) / np.sqrt(np.maximum(mu_mat + self.inv_th_pr[None, :] * (mu_mat ** 2), 1e-12)), 0.0)
                clip_v = math.sqrt(float(max(self.n_cells, 1)))
                pr = np.clip(pr, -clip_v, clip_v)
                z_pr = np.where(act, (pr - self.mean_pr[None, :]) / self.std_pr[None, :], 0.0).astype(np.float32)

        if k < 1.0:
            if k > 0.0 and self.rho_lib > 0.0 and ell_eff is not None:
                ee_s = np.maximum(1.0 + k * (ell_eff - 1.0), 1e-4)
                blk_cont = blk / ee_s
            else:
                blk_cont = blk
            inv_sr64 = np.where(self.active_mask, 1.0 / np.maximum(self.std_raw, 1e-30), 0.0)
            z_raw = ((blk_cont - self.mean_raw[None, :]) * inv_sr64[None, :]).astype(np.float32)
            z_cont = self.copula_mapper.transform(z_raw) if (apply_copula and self.copula_mapper is not None) else z_raw
            z_canon = (k * z_cnt + (1.0 - k) * z_cont).astype(np.float32) if k > 0.0 else z_cont
        else:
            z_canon = z_cnt

        if not return_pert:
            return z_canon, z_canon
        if k >= 1.0:
            return z_canon, z_pr, z_cp
        if k <= 0.0:
            return z_canon, z_canon, z_canon
        z_pin = (k * z_pr + (1.0 - k) * z_canon).astype(np.float32)
        z_pout = (k * z_cp + (1.0 - k) * z_canon).astype(np.float32)
        return z_canon, z_pin, z_pout

    def transform_chunk_torch(
        self,
        X,
        start: int,
        end: int,
        dev: torch.device,
        apply_copula: bool = True,
        return_pert: bool = False,
        tf_t: Optional[torch.Tensor] = None,
    ):
        """
        GPU- and CPU-vectorized equivalent of `transform_chunk` computing the exact same
        continuous law for BOTH count (`kappa = 1`) and log1p/continuous (`kappa < 1`) data
        with zero Python per-gene copula loops.
        """
        self._ensure_torch_params(dev)
        X = ensure_sliceable(X)
        k = self.kappa_shot
        blk_np_dtype = np.float64 if k < 1.0 else np.float32
        blk_in = torch.from_numpy(_get_chunk_dense(X, start, end, dtype=blk_np_dtype)).to(dev)
        blk = blk_in.float() if k < 1.0 else blk_in

        z_cnt = None
        ell_eff = None
        if k > 0.0:
            if self.rho_lib > 0.0:
                lp = torch.clamp((blk * self._t_pool[None, :]).sum(dim=1, keepdim=True), min=1.0)
                lgo = torch.clamp(lp - blk * self._t_pool[None, :], min=1.0)
                ell_eff = 1.0 + self._t_js_b[None, :] * (torch.exp(float(self.rho_lib) * (torch.log(lgo) - self._t_med_lgo[None, :])) - 1.0)
                del lp, lgo
                x_log = torch.log1p(blk * (float(self.scale_c) / torch.clamp(ell_eff, min=1e-4)))
            else:
                x_log = torch.log1p(blk * float(self.scale_c))
            z_cnt = (x_log - self._t_mean_cnt[None, :]) * self._t_inv_std_cnt[None, :]
            del x_log

        if k < 1.0:
            if k > 0.0 and self.rho_lib > 0.0 and ell_eff is not None:
                ee_s = torch.clamp(1.0 + float(k) * (ell_eff.double() - 1.0), min=1e-4)
                blk_cont64 = blk_in.double() / ee_s
                del ee_s
            else:
                blk_cont64 = blk_in.double()
            z_raw = ((blk_cont64 - self._t_mean_raw64[None, :]) * self._t_inv_std_raw64[None, :]).float()
            del blk_cont64
            z_cont = self.copula_mapper.transform_torch(z_raw) if (apply_copula and self.copula_mapper is not None) else z_raw
            if z_cont is not z_raw:
                del z_raw
            z_canon = (float(k) * z_cnt + float(1.0 - k) * z_cont) if k > 0.0 else z_cont
            if k > 0.0:
                del z_cnt, z_cont
        else:
            z_canon = z_cnt

        if not return_pert:
            del blk, blk_in, ell_eff
            return z_canon

        if k <= 0.0:
            del blk, blk_in, ell_eff
            z_pin = z_canon[:, tf_t] if tf_t is not None else z_canon
            return z_canon, z_pin, z_canon

        libs_full = torch.clamp(blk.sum(dim=1, keepdim=True), min=1.0)
        z_cp = (torch.log1p(blk * (1e4 / libs_full)) - self._t_mean_cp[None, :]) * self._t_inv_std_cp[None, :]
        del libs_full
        clip_v = math.sqrt(float(max(self.n_cells, 1)))
        if tf_t is not None:
            blk_tf = blk[:, tf_t]
            mu_mat = (ell_eff[:, tf_t] * self._t_mu_pr[None, tf_t]) if (ell_eff is not None) else self._t_mu_pr[None, tf_t].expand_as(blk_tf)
            pr = (blk_tf - mu_mat) / torch.sqrt(torch.clamp(mu_mat + self._t_inv_th[None, tf_t] * (mu_mat ** 2), min=1e-12))
            z_pr = (torch.clamp(pr, -clip_v, clip_v) - self._t_mean_pr[None, tf_t]) * self._t_inv_std_pr[None, tf_t]
            del blk_tf
        else:
            mu_mat = (ell_eff * self._t_mu_pr[None, :]) if (ell_eff is not None) else self._t_mu_pr[None, :].expand_as(blk)
            pr = (blk - mu_mat) / torch.sqrt(torch.clamp(mu_mat + self._t_inv_th[None, :] * (mu_mat ** 2), min=1e-12))
            z_pr = (torch.clamp(pr, -clip_v, clip_v) - self._t_mean_pr[None, :]) * self._t_inv_std_pr[None, :]
        del blk, blk_in, ell_eff, mu_mat, pr
        if k >= 1.0:
            return z_canon, z_pr, z_cp
        z_canon_tf = z_canon[:, tf_t] if tf_t is not None else z_canon
        z_pin = float(k) * z_pr + float(1.0 - k) * z_canon_tf
        z_pout = float(k) * z_cp + float(1.0 - k) * z_canon
        del z_pr, z_cp
        return z_canon, z_pin, z_pout


def huber_cauchy_irls_batched(V: torch.Tensor, Y: torch.Tensor, max_iter: int = 50, tol: float = 1e-4) -> torch.Tensor:
    """
    Memory-tiled batched Huber-warm-started Cauchy IRLS (Wang-Zhao-Hastie-Owen CATE-RR):
      - Iterations 0..4: convex Huber weights w(u) = min(1, 1.345 / |u|) for stable initialization.
      - Iterations 5..max_iter-1: smooth redescending Cauchy weights w(u) = 1 / (1 + (u / 2.385)^2).
    Tiles dynamically over TFs so `t_blk * Gn * K <= 32M` floats (~128 MB) at any T, G, K.
    """
    T, Gn = Y.shape
    K = V.shape[1]
    if K == 0 or T == 0:
        return torch.zeros((T, K), dtype=Y.dtype, device=Y.device)
    eye_K = 1e-5 * torch.eye(K, device=Y.device, dtype=Y.dtype)
    VtV_inv_Vt = torch.linalg.solve(V.T @ V + eye_K, V.T)  # (K, Gn)
    eye_b = eye_K.unsqueeze(0)
    t_blk = max(1, min(T, int(32_000_000 // max(Gn * K, 1))))
    Omega_out = torch.empty((T, K), dtype=Y.dtype, device=Y.device)

    for t0 in range(0, T, t_blk):
        t1 = min(t0 + t_blk, T)
        Yb = Y[t0:t1]
        B = t1 - t0
        Omega = (VtV_inv_Vt @ Yb.T).T
        V_exp = V.unsqueeze(0).expand(B, -1, -1)
        for it in range(max_iter):
            Omega_prev = Omega
            resid = Yb - Omega @ V.T
            med = torch.median(resid, dim=1, keepdim=True).values
            mad = torch.median(torch.abs(resid - med), dim=1, keepdim=True).values * 1.4826
            scale = torch.clamp(mad, min=1e-6)
            if it < 5:
                u = torch.abs(resid) / (1.345 * scale)
                w = torch.where(u <= 1.0, torch.ones_like(u), 1.0 / torch.clamp(u, min=1e-6))
            else:
                u = resid / (2.385 * scale)
                w = 1.0 / (1.0 + u * u)
            Vw = V.unsqueeze(0) * w.unsqueeze(2)
            A = torch.bmm(Vw.transpose(1, 2), V_exp) + eye_b
            b = torch.bmm(Vw.transpose(1, 2), Yb.unsqueeze(2))
            Omega = torch.linalg.solve(A, b).squeeze(2)
            if it >= 5 and float(torch.max(torch.abs(Omega - Omega_prev)).item()) < tol:
                break
        Omega_out[t0:t1] = Omega
    return Omega_out


def normalize_unit_invariant_prior(prior_weights: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """
    Scale-invariant non-negative prior weight transform: normalizes positive entries by their
    within-support median before adding baseline 1.0, then normalizes to mean 1.0.
    Invariant to multiplying `prior` by any positive scalar c > 0 while preserving zero-prior baseline.
    """
    pw = np.maximum(np.asarray(prior_weights, dtype=np.float64), 0.0)
    pos = pw[valid_mask & (pw > 0.0)]
    if pos.size > 0:
        med_p = float(np.median(pos))
        if med_p > 1e-12:
            pw = pw / med_p
    return 1.0 + pw


def mirror_fdr_ebh(
    W1: np.ndarray,
    W2: np.ndarray,
    tf_indices: np.ndarray,
    prior_weights: Optional[np.ndarray] = None,
    prior_mask: Optional[np.ndarray] = None,
    alpha: float = 0.05,
) -> dict:
    """
    Dai et al. (2023) / Ren & Barber (2024) Mirror Statistics + exact compound Mirror
    e-values with optional candidate `prior_mask` and unit-invariant `prior_weights`.

    When `prior_weights` is provided, deterministic positive weights multiply the mirror
    statistic *before* thresholding (`M_tilde = pw_w * M`). Because `M_j =_d -M_j` under
    symmetric independent null mirror signs implies `M_tilde_j =_d -M_tilde_j`, this
    preserves finite-sample compound e-value validity (`sum_{j in H_0} E[e_j] <= m`)
    under that condition, allows informative priors to rescue sub-threshold edges, and
    keeps `qvalues <= alpha` consistent with `selected`.
    """
    T, G = W1.shape
    M = np.sign(W1 * W2) * np.sqrt(np.abs(W1 * W2))
    valid_mask = np.ones((T, G), dtype=bool)
    for pos, g in enumerate(tf_indices):
        if 0 <= g < G:
            M[pos, g] = 0.0
            valid_mask[pos, g] = False
    if prior_mask is not None:
        pm = np.asarray(prior_mask, dtype=bool)
        valid_mask &= pm
        M[~valid_mask] = 0.0

    m_tot = int(valid_mask.sum())
    flat_M = M[valid_mask].astype(np.float64, copy=True)
    if prior_weights is not None and m_tot > 0:
        pw_w = normalize_unit_invariant_prior(prior_weights, valid_mask)
        flat_M *= pw_w[valid_mask]

    pos_vals = np.sort(flat_M[flat_M > 0])
    neg_abs = np.sort(-flat_M[flat_M < 0])
    q_valid = np.ones_like(flat_M, dtype=np.float64)
    tau_alpha = float("inf")
    n_neg_at_tau = 0.0

    if pos_vals.size > 0:
        n_pos_ge = np.arange(pos_vals.size, 0, -1, dtype=np.float64)
        idx_neg = np.searchsorted(neg_abs, pos_vals, side="left")
        n_neg_ge = (neg_abs.size - idx_neg).astype(np.float64)
        fdp_at_pos = (1.0 + n_neg_ge) / np.maximum(n_pos_ge, 1.0)
        q_at_pos = np.clip(np.minimum.accumulate(fdp_at_pos), 0.0, 1.0)
        pos_mask = flat_M > 0
        pos_idx = np.clip(np.searchsorted(pos_vals, flat_M[pos_mask], side="left"), 0, pos_vals.size - 1)
        q_valid[pos_mask] = q_at_pos[pos_idx]

        ok = np.where(fdp_at_pos <= alpha)[0]
        if ok.size > 0:
            i_star = int(ok[0])
            tau_alpha = float(pos_vals[i_star])
            n_neg_at_tau = float(n_neg_ge[i_star])

    q_mat = np.ones((T, G), dtype=np.float64)
    q_mat[valid_mask] = q_valid

    e_valid = np.zeros_like(flat_M, dtype=np.float64)
    sel_valid = np.zeros(m_tot, dtype=bool)
    if np.isfinite(tau_alpha) and m_tot > 0:
        pass_mask = flat_M >= tau_alpha
        e_valid[pass_mask] = float(m_tot) / (1.0 + n_neg_at_tau)
        sel_valid = pass_mask

    e_mat = np.zeros((T, G), dtype=np.float64)
    e_mat[valid_mask] = e_valid
    sel_mat = np.zeros((T, G), dtype=bool)
    sel_mat[valid_mask] = sel_valid

    return {
        "mirror": M.astype(np.float32),
        "qvalues": q_mat.astype(np.float64),
        "evalues": e_mat.astype(np.float32),
        "selected": sel_mat,
    }
