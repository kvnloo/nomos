"""Reproducible consistent structured rank-6 sparse CSR scaling benchmark (10k -> 1,000,000 cells)."""
import gc
import time
import numpy as np
import scipy.sparse as sp
import torch
import nomos


def make_structured_sparse_counts(N: int, G: int = 2000, K: int = 6, seed: int = 42):
    """Consistent low-rank latent-program sparse Poisson CSR matrix at all cell counts."""
    rng = np.random.default_rng(seed)
    L = rng.normal(0, 0.5, size=(G, K)).astype(np.float32)
    chunk = 25_000
    blocks = []
    for s in range(0, N, chunk):
        b = min(chunk, N - s)
        H = rng.normal(0, 1, size=(b, K)).astype(np.float32)
        rate = np.exp(np.clip(H @ L.T - 2.6, -5.0, 2.5))
        blocks.append(sp.csr_matrix(rng.poisson(rate).astype(np.float32)))
    return sp.vstack(blocks, format="csr")


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    G, T = 2000, 150
    tfs = list(range(T))
    # Warmup
    _ = nomos.Nomos(device=device, seed=42).fit(make_structured_sparse_counts(2000, 200, seed=0), tf_names=list(range(20)))
    for N in [10_000, 50_000, 250_000, 1_000_000]:
        X = make_structured_sparse_counts(N, G=G, K=6, seed=42)
        if device == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        res = nomos.Nomos(device=device, seed=42).fit(X, tf_names=tfs, compute_fdr=True)
        if device == "cuda":
            torch.cuda.synchronize()
            vram_mib = torch.cuda.max_memory_allocated() / (1024.0 ** 2)
        else:
            vram_mib = 0.0
        dt = time.perf_counter() - t0
        print(
            f"N={N:>9,d} x G={G} (T={T}) | {device}: {dt:6.2f}s | peak_VRAM={vram_mib:6.1f} MiB "
            f"| dim={res.diagnostics.get('dim', 0)} | calls={int(res.selected.sum()) if res.selected is not None else 0} | finite={bool(np.isfinite(res.weights).all())}"
        )
        del X
        gc.collect()
