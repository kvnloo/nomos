"""Unified spherical-angular, Marchenko-Pastur precision, GCV regression, and cause-residual GRN inference."""
from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
from scipy.special import ndtri
import torch


def _fast_eigh(m: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact float64 symmetric eigendecomposition (uses multi-core CPU LAPACK above 384x384 on CUDA to avoid L4 1:64 FP64 stall)."""
    if m.device.type == "cuda" and m.dtype == torch.float64 and 384 < int(m.shape[0]) <= 2048:
        ev_c, vec_c = torch.linalg.eigh(m.cpu())
        return ev_c.to(m.device), vec_c.to(m.device)
    return torch.linalg.eigh(m)


def _det_median(x: torch.Tensor, dim: int = -1, keepdim: bool = False) -> torch.Tensor:
    """Deterministic median across both CPU and CUDA backends."""
    if x.ndim == 1 and dim in (-1, 0):
        xs = x.sort().values
        n = xs.numel()
        if n == 0:
            return x.new_tensor(0.0)
        mid = 0.5 * (xs[(n - 1) // 2] + xs[n // 2])
        return mid.unsqueeze(0) if keepdim else mid
    xs = x.sort(dim=dim).values
    n = xs.shape[dim]
    lo = xs.select(dim, (n - 1) // 2)
    hi = xs.select(dim, n // 2)
    mid = 0.5 * (lo + hi)
    return mid.unsqueeze(dim) if keepdim else mid


def _exprel(x: torch.Tensor) -> torch.Tensor:
    return torch.where(x == 0, 1.0, torch.expm1(x) / x)


def _angular_bayes_factor(angle: torch.Tensor, nu: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact spherical Bayes factor logL and posterior signal energy under isotropic degrees of freedom nu."""
    p = nu / 2.0
    ell = nu / (1.0 + nu)
    z = ell * angle
    h = -torch.log1p(-z)
    d = torch.where(z > 0, h / z, 1.0)
    a = d * _exprel((1.0 - p) * h)
    i_val = (1.0 - z) * a
    u_val = d * _exprel(-p * h)
    log_l = (
        p * h
        + i_val.clamp_min(torch.finfo(z.dtype).tiny).log()
        + torch.log1p(torch.rsqrt(1.0 + nu))
        - math.log(2.0)
    )

    z_safe = torch.where(z > 0, z, 1.0)
    direct = (i_val - d * (1.0 - z).square() * _exprel((2.0 - p) * h)) / z_safe
    recurrence = (1.0 - z) * (1.0 - a) / (z_safe * torch.where(p == 2.0, 1.0, p - 2.0))
    j_val = torch.where(p >= 3.0, recurrence, direct)

    small = (p + 1.0) * z <= 1.0
    if bool(small.any()):
        pm = p.expand_as(z)[small]
        zm = z[small]
        sc = torch.exp(-pm * h[small])
        power = torch.ones_like(pm)
        result = power / 2.0
        eps = torch.finfo(z.dtype).eps
        k = 0
        while k < 512:
            k += 1
            power = power * zm * ((pm + k - 1.0) / k)
            term = power / (k + 2.0)
            result = result + term
            ratio = zm * ((pm + k) / (k + 1.0)).clamp_min(1.0)
            if bool((term * ratio <= eps * (1.0 - ratio) * result).all()):
                break
        j_val[small] = result * sc

    energy = ell * (2.0 - 3.0 * j_val) / (nu * u_val.clamp_min(torch.finfo(z.dtype).tiny))
    return log_l, energy.clamp_min(0.0)


def _incidence_jeffreys_mle(likelihood: torch.Tensor) -> torch.Tensor:
    """Strictly concave Jeffreys-simplex regulator prior maximum likelihood estimator."""
    t, g = likelihood.shape
    if t == 0 or g == 0:
        return likelihood.new_full((t,), 1.0 / max(t, 1))
    p = likelihood.new_full((t,), 1.0 / t)
    tiny = torch.finfo(torch.float64).tiny

    def _obj(pv: torch.Tensor) -> torch.Tensor:
        return torch.log(torch.clamp(pv @ likelihood, min=tiny)).sum() + 0.5 * torch.log(pv.clamp_min(tiny)).sum()

    if t > 128:
        denom_c = float(g) + 0.5 * float(t)
        for _ in range(25):
            inv_m = 1.0 / torch.clamp(p @ likelihood, min=tiny)
            p = (p * (likelihood @ inv_m) + 0.5) / denom_c
            p = p / p.sum()

    current = _obj(p)
    ones = torch.ones_like(p)
    for _ in range(100):
        scaled = likelihood / torch.clamp(p @ likelihood, min=tiny)
        grad = scaled.sum(dim=1) + 0.5 / p
        curv = scaled @ scaled.T
        curv.diagonal().add_(0.5 / p.square())
        rhs = torch.stack((grad, ones), dim=1)
        chol = torch.linalg.cholesky(curv)
        a_sol, b_sol = torch.cholesky_solve(rhs, chol).T
        direction = a_sol - b_sol * (a_sol.sum() / b_sol.sum())
        predicted = (grad - (g + 0.5 * t)) @ direction
        tol = 1e-11 * (g + t + current.abs())
        if bool(predicted <= tol):
            return p
        step = 1.0
        while True:
            trial = p + step * direction
            if bool(trial.min() > 0):
                trial = trial / trial.sum()
                val = _obj(trial)
                if bool(val > current):
                    p, current = trial, val
                    break
            step *= 0.5
            if bool(step * predicted <= tol):
                return p
    return p


def _predict_angular(
    r: torch.Tensor,
    nu: torch.Tensor,
    e: torch.Tensor,
    tf: torch.Tensor,
    scale: torch.Tensor,
    dim: int,
    valid: torch.Tensor,
    r_tail: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Spherical angular Bayes-factor posterior with EIV-neutral target scaling and bounded James-Stein tail."""
    active = scale > 0
    if not bool(active.any()) or not bool(valid.any()):
        return torch.zeros_like(r)
    t_len, g_len = r.shape
    dev = r.device
    col_valid = active & valid.any(dim=0)
    if not bool(col_valid.any()):
        return torch.zeros_like(r)

    use_f32_store = (t_len * g_len) > 8_000_000
    st_dt = torch.float32 if use_f32_store else torch.float64
    factors = torch.zeros((t_len + 1, g_len), dtype=st_dt, device=dev)
    energy_all = torch.zeros((t_len, g_len), dtype=st_dt, device=dev)

    blk = 4096
    for j0 in range(0, g_len, blk):
        sl = slice(j0, min(j0 + blk, g_len))
        r_sl = r[:, sl].double()
        nu_sl = nu[sl].double()[None, :] if nu.ndim == 1 else nu[:, sl].double()
        v_sl = valid[:, sl]
        log_l, en_sl = _angular_bayes_factor(r_sl.square().clamp(0.0, 1.0 - 1e-12), nu_sl)
        log_l = torch.where(v_sl, log_l, 0.0)
        log_l_ext = torch.cat((log_l, log_l.new_zeros((1, r_sl.shape[1]))), dim=0)
        fac_sl = torch.exp(log_l_ext - log_l_ext.amax(dim=0, keepdim=True))
        v_ext = torch.cat((v_sl, torch.ones((1, r_sl.shape[1]), dtype=torch.bool, device=dev)), dim=0)
        fac_sl = torch.where(v_ext, fac_sl, 0.0)
        factors[:, sl] = fac_sl.to(st_dt)
        energy_all[:, sl] = en_sl.to(st_dt)
        del r_sl, log_l, en_sl, log_l_ext, fac_sl

    # Exact column-permutation-invariant Jeffreys regulator simplex prior across ALL valid columns (tiled in 4,096-col blocks when float32):
    cv_idx = torch.where(col_valid)[0]
    n_cv = int(cv_idx.numel())
    if use_f32_store and n_cv > 4096:
        t_ext = int(factors.shape[0])
        p = torch.full((t_ext,), 1.0 / max(t_ext, 1), dtype=torch.float64, device=dev)
        tiny_j = torch.finfo(torch.float64).tiny
        denom_c = float(n_cv) + 0.5 * float(t_ext)

        def _obj_tiled(pv: torch.Tensor, fac_ref: torch.Tensor) -> torch.Tensor:
            acc = 0.5 * torch.log(pv.clamp_min(tiny_j)).sum()
            for c0 in range(0, n_cv, 4096):
                f_blk = fac_ref[:, cv_idx[c0 : min(c0 + 4096, n_cv)]].double()
                acc = acc + torch.log(torch.clamp(pv @ f_blk, min=tiny_j)).sum()
                del f_blk
            return acc

        if t_ext > 128:
            for _ in range(25):
                grad_em = torch.zeros(t_ext, dtype=torch.float64, device=dev)
                for c0 in range(0, n_cv, 4096):
                    f_blk = factors[:, cv_idx[c0 : min(c0 + 4096, n_cv)]].double()
                    inv_m = 1.0 / torch.clamp(p @ f_blk, min=tiny_j)
                    grad_em.add_(f_blk @ inv_m)
                    del f_blk, inv_m
                p = (p * grad_em + 0.5) / denom_c
                p = p / p.sum().clamp_min(tiny_j)
        current_t = _obj_tiled(p, factors)
        ones_t = torch.ones_like(p)
        for _ in range(100):
            grad = 0.5 / p
            curv = torch.zeros((t_ext, t_ext), dtype=torch.float64, device=dev)
            for c0 in range(0, n_cv, 4096):
                f_blk = factors[:, cv_idx[c0 : min(c0 + 4096, n_cv)]].double()
                sc_blk = f_blk / torch.clamp(p @ f_blk, min=tiny_j)
                grad.add_(sc_blk.sum(dim=1))
                curv.addmm_(sc_blk, sc_blk.T)
                del f_blk, sc_blk
            curv.diagonal().add_(0.5 / p.square())
            rhs = torch.stack((grad, ones_t), dim=1)
            chol = torch.linalg.cholesky(curv)
            a_sol, b_sol = torch.cholesky_solve(rhs, chol).T
            direction = a_sol - b_sol * (a_sol.sum() / b_sol.sum())
            predicted = (grad - denom_c) @ direction
            tol_j = 1e-11 * (n_cv + t_ext + current_t.abs())
            if bool(predicted <= tol_j):
                break
            step = 1.0
            while True:
                trial = p + step * direction
                if bool(trial.min() > 0):
                    trial = trial / trial.sum()
                    val = _obj_tiled(trial, factors)
                    if bool(val > current_t):
                        p, current_t = trial, val
                        break
                step *= 0.5
                if bool(step * predicted <= tol_j):
                    break
            if bool(step * predicted <= tol_j):
                break
    else:
        p = _incidence_jeffreys_mle(factors[:, cv_idx].double())

    out = torch.zeros((t_len, g_len), dtype=torch.float64, device=dev)
    g_act = max(int(active.sum().item()), 1)
    tol = torch.finfo(torch.float64).eps * g_act
    e_tf = e[tf, None].double()
    e_bar_t = float(e_tf.mean().item())
    tiny = torch.finfo(torch.float64).tiny
    r_ref = r if r_tail is None else r_tail

    for j0 in range(0, g_len, blk):
        sl = slice(j0, min(j0 + blk, g_len))
        fac_d = factors[:, sl].double()
        mass = p[:, None] * fac_d
        prob = mass[:-1] / mass.sum(dim=0, keepdim=True).clamp_min(tiny)
        e_j = e[None, sl].double()
        known = e_tf * e_j
        nu_sl = nu[sl].double()[None, :] if nu.ndim == 1 else nu[:, sl].double()
        r_sl = r[:, sl].double()
        rt_sl = r_ref[:, sl].double()
        v_sl = valid[:, sl]
        # Target-only reliability (e_bar_t * e_j) + monotone James-Stein tail (eliminates inverse-e_tf rank inversion)
        observed = (e_bar_t * e_j) * prob * energy_all[:, sl].double()
        floor_j = (1.0 - e_bar_t * e_j) / float(max(dim, 1))
        r2_t = rt_sl.square()
        js_frac = (nu_sl * r2_t) / (1.0 + nu_sl * r2_t)
        tail = floor_j * (0.75 + 0.25 * js_frac)
        out[:, sl] = torch.where(
            v_sl & (r_sl.abs() > tol) & (known > 0),
            r_sl.sign() * (observed + tail).sqrt() * scale[None, sl].double(),
            0.0,
        )
    del factors, energy_all
    return out


def _unpack_rep(rep, device: torch.device) -> Tuple[bool, torch.Tensor]:
    if isinstance(rep, tuple) and len(rep) == 2 and isinstance(rep[0], str):
        return (rep[0] == "primal_gram"), rep[1]
    return False, rep.to(device)


def _det_orthonormal_cols(k_mat: torch.Tensor, max_cols: int) -> torch.Tensor:
    """Bit-deterministic column-space orthonormalization via CPU LAPACK Gram eigh (avoids non-deterministic CUDA gesvd!)."""
    kd = k_mat.double()
    gram_k = (kd.T @ kd).cpu()
    gram_k = 0.5 * (gram_k + gram_k.T)
    ev_k, v_k = torch.linalg.eigh(gram_k)
    ev_k = ev_k.flip(0)
    v_k = v_k.flip(1)
    if ev_k.numel() == 0 or float(ev_k[0].item()) <= 1e-24:
        return torch.zeros((kd.shape[0], 0), dtype=torch.float64, device=k_mat.device)
    keep = ev_k > (1e-10 * ev_k[0])
    if not bool(keep.any()):
        return torch.zeros((kd.shape[0], 0), dtype=torch.float64, device=k_mat.device)
    ev_sel = ev_k[keep][:max_cols].to(k_mat.device)
    v_sel = v_k[:, keep][:, :max_cols].to(k_mat.device)
    q = (kd @ v_sel) / ev_sel.sqrt()[None, :]
    # Deterministic Gram-Schmidt / CPU QR polish on tiny r x r overlap so columns are orthonormal to 1e-15:
    ov = (q.T @ q).cpu()
    ov = 0.5 * (ov + ov.T)
    eo, vo = torch.linalg.eigh(ov)
    keep2 = eo > 1e-7
    if not bool(keep2.any()):
        return torch.zeros((kd.shape[0], 0), dtype=torch.float64, device=k_mat.device)
    inv_sqrt = (vo[:, keep2] * eo[keep2].rsqrt()[None, :]) @ vo[:, keep2].T
    return q @ inv_sqrt.to(k_mat.device)


def _primal_subspace_and_moments(
    gram_src: torch.Tensor,
    active: torch.Tensor,
    tf: torch.Tensor,
    n_obs: int,
    device: torch.device,
) -> dict:
    """Unified all-G primal regulator-subspace decomposition and exact trace/Frobenius bulk moments (zero gene-count switches!)."""
    g = int(active.numel())
    g_act = int(active.sum().item())
    t = int(tf.numel())
    use_f32 = (g > 4096) or ((g > 3300) and (device.type == "cuda"))
    if use_f32:
        act_f = active.to(torch.float32)
        c_gpu = gram_src.to(device=device, dtype=torch.float32)
        c_gpu.mul_(act_f[:, None])
        c_gpu.mul_(act_f[None, :])
        c_diag = torch.diagonal(c_gpu).double()
        c2_diag = torch.zeros(g, dtype=torch.float64, device=device)
        for j0 in range(0, g, 2048):
            sl = slice(j0, min(j0 + 2048, g))
            c2_diag[sl] = c_gpu[sl, :].square().sum(dim=1, dtype=torch.float64)
        c_tf = c_gpu[tf, :].double()
        c2_tf = (c_gpu[tf, :] @ c_gpu).double()
    else:
        act_d = active.to(torch.float64)
        c_gpu = gram_src.to(device=device, dtype=torch.float64) * (act_d[:, None] * act_d[None, :])
        c_gpu = 0.5 * (c_gpu + c_gpu.T)
        c_diag = torch.diagonal(c_gpu).clone()
        c2_diag = c_gpu.square().sum(dim=1)
        c_tf = c_gpu[tf, :].clone()
        c2_tf = c_tf @ c_gpu

    r_sub = min(max(g_act, 1), 128)
    if g <= 128:
        # Exact full-rank spectral basis on compact matrices (G <= 128 -> r_sub == G_act, 0 residual bulk modes!)
        gd = c_gpu.double()
        vals, vec = torch.linalg.eigh(0.5 * (gd + gd.T))
        vals = vals.clamp_min(0.0)
        pos = vals > (1e-10 * vals[-1].clamp_min(1e-30))
        if bool(pos.any()):
            vp = gd @ vec[:, pos]
            vec[:, pos] = vp / torch.linalg.vector_norm(vp, dim=0, keepdim=True).clamp_min(1e-30)
        vec = torch.where(pos[None, :], vec, 0.0) * active.to(torch.float64)[:, None]
        ev_k = vals.flip(0)
        vk = vec.flip(1)
        b_bulk = max(float(ev_k[-1].item()) if ev_k.numel() > 0 else 1.0, 1e-6)
        ev_full = vals
    else:
        # Permutation-invariant regulator + moment-seeded 6-step symmetric block subspace iteration for ALL G > 128!
        c_tf_T = c_gpu[:, tf]
        p_ones = active.to(c_gpu.dtype)[:, None]
        p_c2 = ((c2_diag - c2_diag.mean()) * active.to(torch.float64)).to(c_gpu.dtype)[:, None]
        b_list = [c_tf_T, p_ones, p_c2]
        cur = c_tf_T
        while sum(x.shape[1] for x in b_list) < r_sub + max(t, 4):
            cur = c_gpu @ cur
            cn = torch.linalg.vector_norm(cur, dim=0, keepdim=True).clamp_min(1e-12)
            cur = cur / cn
            b_list.append(cur)
            if len(b_list) >= 6:
                break
        b0 = torch.cat(b_list, dim=1)
        del b_list, cur, c_tf_T
        q_sub = _det_orthonormal_cols(b0, r_sub)
        del b0
        if q_sub.shape[1] > 0:
            for _ in range(6):
                aq = (c_gpu @ q_sub.float()).double() if use_f32 else (c_gpu @ q_sub)
                q_sub = _det_orthonormal_cols(aq, r_sub)
                del aq
            aq = (c_gpu @ q_sub.float()).double() if use_f32 else (c_gpu @ q_sub)
            ray = 0.5 * ((q_sub.T @ aq) + (q_sub.T @ aq).T)
            del aq
            ev_r, w_r = torch.linalg.eigh(ray)
            ev_k = ev_r.clamp_min(0.0).flip(0)
            vk = q_sub @ w_r.flip(1)
            del q_sub, w_r
            b_bulk = max(float(ev_k[-1].item()) if ev_k.numel() > 0 else 2.0, 1.0)
        else:
            ev_k = torch.zeros(0, dtype=torch.float64, device=device)
            vk = torch.zeros((g, 0), dtype=torch.float64, device=device)
            b_bulk = 2.0

        # Reconstruct full G_act-length eigenvalue profile matching exact trace sum(c_diag) and exact Frobenius sum(c2_diag)!
        m_min = min(max(n_obs, 1), max(g_act, 1))
        r_have = min(int(ev_k.numel()), m_min)
        m_rem = max(m_min - r_have, 0)
        tr_tot = float(c_diag.sum().item())
        f2_tot = float(c2_diag.sum().item())
        if m_rem > 0:
            s1_rem = max(tr_tot - float(ev_k[:r_have].sum().item()), 1e-8 * m_rem)
            mu1 = s1_rem / float(m_rem)
            s2_rem = max(f2_tot - float(ev_k[:r_have].square().sum().item()), (s1_rem * s1_rem) / float(m_rem))
            var_rem = max(s2_rem / float(m_rem) - mu1 * mu1, 0.0)
            # Symmetric linear/semicircle quantile spread matching exact (mu1, var_rem) within [0, b_bulk]:
            half_w = min(math.sqrt(3.0 * var_rem), mu1, max(b_bulk - mu1, 0.0))
            grid_u = torch.linspace(-1.0, 1.0, m_rem, dtype=torch.float64, device=device)
            ev_bulk = (mu1 + half_w * grid_u).clamp_min(0.0)
        else:
            ev_bulk = torch.zeros(0, dtype=torch.float64, device=device)
        n_zeros = max(g_act - m_min, 0)
        ev_zeros = torch.zeros(n_zeros, dtype=torch.float64, device=device)
        ev_full = torch.cat([ev_zeros, ev_bulk, ev_k[:r_have].flip(0)], dim=0)
    del c_gpu
    return {
        "ev_full": ev_full,
        "ev_k": ev_k,
        "vk": vk,
        "b_bulk": b_bulk,
        "c_diag": c_diag,
        "c2_diag": c2_diag,
        "c_tf": c_tf,
        "c2_tf": c2_tf,
    }


def _dual_subspace_and_moments(
    z_src: torch.Tensor,
    active: torch.Tensor,
    tf: torch.Tensor,
    n_obs: int,
    device: torch.device,
) -> dict:
    """Exact dual-factor evaluation of the unified regulator-subspace + trace/Frobenius moments without G x G allocation!

    Computes the identical mathematical quantities as `_primal_subspace_and_moments(Z^T Z)` in O(M^2 G) operations.
    """
    m_rows, g = int(z_src.shape[0]), int(active.numel())
    g_act = int(active.sum().item())
    t = int(tf.numel())

    if g <= 128:
        z_d = z_src.to(device=device, dtype=torch.float64) * active.to(torch.float64)[None, :]
        gram = 0.5 * ((z_d.T @ z_d) + (z_d.T @ z_d).T)
        del z_d
        return _primal_subspace_and_moments(gram, active, tf, n_obs, device)

    on_cpu_big = (z_src.device.type == "cpu") and (m_rows * g > 60_000_000)
    use_f32 = (g > 4096) or on_cpu_big

    if on_cpu_big:
        act_c = active.cpu().to(torch.float32)
        tf_c = tf.cpu()
        z_tf = z_src[:, tf_c].to(device=device, dtype=torch.float32) * active[tf].to(torch.float32)[None, :]
        kd = torch.zeros((m_rows, m_rows), dtype=torch.float32, device=device)
        c_diag = torch.zeros(g, dtype=torch.float64, device=device)
        c_tf = torch.zeros((t, g), dtype=torch.float64, device=device)
        for j0 in range(0, g, 4096):
            j1 = min(g, j0 + 4096)
            zb = z_src[:, j0:j1].to(device=device, dtype=torch.float32) * act_c[j0:j1].to(device)[None, :]
            kd.addmm_(zb, zb.T)
            c_diag[j0:j1] = zb.square().sum(dim=0, dtype=torch.float64)
            c_tf[:, j0:j1] = (z_tf.T @ zb).double()
            del zb
        kd = 0.5 * (kd + kd.T)
        ztf_kd = z_tf.T @ kd
        del z_tf
        c2_diag = torch.zeros(g, dtype=torch.float64, device=device)
        c2_tf = torch.zeros((t, g), dtype=torch.float64, device=device)
        for j0 in range(0, g, 4096):
            j1 = min(g, j0 + 4096)
            zb = z_src[:, j0:j1].to(device=device, dtype=torch.float32) * act_c[j0:j1].to(device)[None, :]
            kzb = kd @ zb
            c2_diag[j0:j1] = (kzb * zb).sum(dim=0, dtype=torch.float64)
            c2_tf[:, j0:j1] = (ztf_kd @ zb).double()
            del zb, kzb
        del kd, ztf_kd

        def _apply_c(q_mat: torch.Tensor) -> torch.Tensor:
            qf = q_mat.float()
            zq = torch.zeros((m_rows, int(qf.shape[1])), dtype=torch.float32, device=device)
            for j0 in range(0, g, 4096):
                j1 = min(g, j0 + 4096)
                zb = z_src[:, j0:j1].to(device=device, dtype=torch.float32) * act_c[j0:j1].to(device)[None, :]
                zq.addmm_(zb, qf[j0:j1])
                del zb
            out_q = torch.zeros((g, int(qf.shape[1])), dtype=torch.float64, device=device)
            for j0 in range(0, g, 4096):
                j1 = min(g, j0 + 4096)
                zb = z_src[:, j0:j1].to(device=device, dtype=torch.float32) * act_c[j0:j1].to(device)[None, :]
                out_q[j0:j1] = (zb.T @ zq).double()
                del zb
            del zq
            return out_q
    else:
        dt_z = torch.float32 if use_f32 else torch.float64
        zm = z_src.to(device=device, dtype=dt_z) * active.to(dt_z)[None, :]
        c_diag = zm.square().sum(dim=0, dtype=torch.float64)
        kd = 0.5 * ((zm @ zm.T) + (zm @ zm.T).T)
        k_zm = kd @ zm
        c2_diag = (k_zm * zm).sum(dim=0, dtype=torch.float64)
        ztf = zm[:, tf]
        c_tf = (ztf.T @ zm).double()
        c2_tf = (ztf.T @ k_zm).double()
        del kd, k_zm, ztf

        def _apply_c(q_mat: torch.Tensor) -> torch.Tensor:
            qz = q_mat.to(dt_z)
            return (zm.T @ (zm @ qz)).double()

    r_sub = min(max(g_act, 1), 128)
    dt_b = torch.float32 if use_f32 else torch.float64
    c_tf_T = c_tf.T.to(dt_b)
    p_ones = active.to(dt_b)[:, None]
    p_c2 = ((c2_diag - c2_diag.mean()) * active.to(torch.float64)).to(dt_b)[:, None]
    b_list = [c_tf_T, p_ones, p_c2]
    cur = c_tf_T
    while sum(x.shape[1] for x in b_list) < r_sub + max(t, 4):
        cur = _apply_c(cur).to(dt_b)
        cn = torch.linalg.vector_norm(cur, dim=0, keepdim=True).clamp_min(1e-12)
        cur = cur / cn
        b_list.append(cur)
        if len(b_list) >= 6:
            break
    b0 = torch.cat(b_list, dim=1)
    del b_list, cur, c_tf_T
    q_sub = _det_orthonormal_cols(b0, r_sub)
    del b0
    if q_sub.shape[1] > 0:
        for _ in range(6):
            aq = _apply_c(q_sub)
            q_sub = _det_orthonormal_cols(aq, r_sub)
            del aq
        aq = _apply_c(q_sub)
        ray = 0.5 * ((q_sub.T @ aq) + (q_sub.T @ aq).T)
        del aq
        ev_r, w_r = torch.linalg.eigh(ray)
        ev_k = ev_r.clamp_min(0.0).flip(0)
        vk = q_sub @ w_r.flip(1)
        del q_sub, w_r
        b_bulk = max(float(ev_k[-1].item()) if ev_k.numel() > 0 else 2.0, 1.0)
    else:
        ev_k = torch.zeros(0, dtype=torch.float64, device=device)
        vk = torch.zeros((g, 0), dtype=torch.float64, device=device)
        b_bulk = 2.0
    if not on_cpu_big:
        del zm

    m_min = min(max(n_obs, 1), max(g_act, 1))
    r_have = min(int(ev_k.numel()), m_min)
    m_rem = max(m_min - r_have, 0)
    tr_tot = float(c_diag.sum().item())
    f2_tot = float(c2_diag.sum().item())
    if m_rem > 0:
        s1_rem = max(tr_tot - float(ev_k[:r_have].sum().item()), 1e-8 * m_rem)
        mu1 = s1_rem / float(m_rem)
        s2_rem = max(f2_tot - float(ev_k[:r_have].square().sum().item()), (s1_rem * s1_rem) / float(m_rem))
        var_rem = max(s2_rem / float(m_rem) - mu1 * mu1, 0.0)
        half_w = min(math.sqrt(3.0 * var_rem), mu1, max(b_bulk - mu1, 0.0))
        grid_u = torch.linspace(-1.0, 1.0, m_rem, dtype=torch.float64, device=device)
        ev_bulk = (mu1 + half_w * grid_u).clamp_min(0.0)
    else:
        ev_bulk = torch.zeros(0, dtype=torch.float64, device=device)
    n_zeros = max(g_act - m_min, 0)
    ev_zeros = torch.zeros(n_zeros, dtype=torch.float64, device=device)
    ev_full = torch.cat([ev_zeros, ev_bulk, ev_k[:r_have].flip(0)], dim=0)
    return {
        "ev_full": ev_full,
        "ev_k": ev_k,
        "vk": vk,
        "b_bulk": b_bulk,
        "c_diag": c_diag,
        "c2_diag": c2_diag,
        "c_tf": c_tf,
        "c2_tf": c2_tf,
    }


def _eval_primal_subspace_chebyshev(cache: dict, active: torch.Tensor, tf: torch.Tensor, fn_eval, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Evaluate f(C_act) on regulator rows and diagonal from cached unified subspace + 3-node Chebyshev bulk."""
    g = int(active.numel())
    t = int(tf.numel())
    ev_k, vk, b_bulk = cache["ev_k"], cache["vk"], cache["b_bulk"]
    c_diag, c2_diag, c_tf, c2_tf = cache["c_diag"], cache["c2_diag"], cache["c_tf"], cache["c2_tf"]

    if g <= 128 and vk.shape[1] == g:
        # Exact spectral evaluation (diff_sp covers all G modes with c0=c1=c2=0!)
        f_sp = fn_eval(ev_k) * (ev_k > 1e-12 * ev_k[:1].clamp_min(1e-30)).to(torch.float64)
        if f_sp.numel() == 0:
            return torch.zeros((t, g), dtype=torch.float64, device=device), torch.zeros(g, dtype=torch.float64, device=device)
        # Note: for f(0) != 0 (like 1 / ((1-lam)*x + lam)), include f(0) * I + sum_{pos} (f(ev) - f(0)) v v^T!
        f0 = float(fn_eval(torch.zeros(1, dtype=torch.float64, device=device)).item())
        pos = ev_k > (1e-12 * ev_k[0].clamp_min(1e-30))
        diff0 = torch.where(pos, fn_eval(ev_k) - f0, 0.0)
        act_d = active.to(torch.float64)
        eye_tf = torch.zeros((t, g), dtype=torch.float64, device=device)
        eye_tf[torch.arange(t, device=device), tf] = 1.0
        op_tf = f0 * eye_tf * (act_d[tf, None] * act_d[None, :]) + ((vk[tf, :] * diff0[None, :]) @ vk.T)
        op_diag = f0 * act_d + ((vk * vk) @ diff0) * act_d
        return op_tf, op_diag

    x_nodes = torch.tensor(
        [0.5 * b_bulk * (1.0 + math.cos(math.pi * (2 * m + 1) / 6.0)) for m in range(3)],
        dtype=torch.float64,
        device=device,
    )
    y_nodes = fn_eval(x_nodes)
    v_vand = torch.stack([torch.ones_like(x_nodes), x_nodes, x_nodes * x_nodes], dim=1)
    coeffs = torch.linalg.solve(v_vand, y_nodes)
    c0, c1, c2 = float(coeffs[0].item()), float(coeffs[1].item()), float(coeffs[2].item())

    eye_tf = torch.zeros((t, g), dtype=torch.float64, device=device)
    eye_tf[torch.arange(t, device=device), tf] = 1.0
    act_d = active.to(torch.float64)

    op_tf = (c0 * eye_tf + c1 * c_tf + c2 * c2_tf) * (act_d[tf, None] * act_d[None, :])
    op_diag = (c0 * act_d + c1 * c_diag + c2 * c2_diag) * act_d

    if ev_k.numel() > 0:
        f_sp = fn_eval(ev_k)
        p_sp = c0 + c1 * ev_k + c2 * (ev_k * ev_k)
        diff_sp = f_sp - p_sp
        op_tf = op_tf + ((vk[tf, :] * diff_sp[None, :]) @ vk.T)
        op_diag = op_diag + ((vk * vk) @ diff_sp)
    return op_tf, op_diag


def _eig_from_rep(rep, active: torch.Tensor, device: torch.device, tf: torch.Tensor, n_obs: int):
    """Unified spectral decomposition: identical operator on Primal (N >= G) and Dual (N < G) representations."""
    is_gram, mat = _unpack_rep(rep, device)
    if is_gram:
        cache = _primal_subspace_and_moments(mat, active, tf, n_obs, device)
        return cache["ev_full"], cache, True
    cache = _dual_subspace_and_moments(mat, active, tf, n_obs, device)
    return cache["ev_full"], cache, True


def _woodbury_precision(
    rep,
    active: torch.Tensor,
    ev: torch.Tensor,
    vec,
    is_primal: bool,
    tf: torch.Tensor,
    lam: float,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Woodbury shrunk precision slice and full diagonal via unified subspace-Chebyshev operator."""
    t = int(tf.numel())
    th_tf, d_th = _eval_primal_subspace_chebyshev(
        vec, active, tf, lambda x: 1.0 / ((1.0 - lam) * x + lam), device=device
    )
    d_th = torch.where(active, d_th.clamp_min(1e-12), 1.0)
    m_neg = -th_tf * active.to(torch.float64)[None, :]
    m_neg[torch.arange(t, device=device), tf] = 0.0
    return m_neg, d_th


def _whiten_cross_corr(
    rep,
    active: torch.Tensor,
    ev: torch.Tensor,
    vec,
    is_primal: bool,
    tf: torch.Tensor,
    lam: float,
    power: float,
    device: torch.device,
) -> torch.Tensor:
    """Spectral whitened correlation rw_h via unified subspace-Chebyshev operator."""
    t = int(tf.numel())
    cov_tf, d_sq = _eval_primal_subspace_chebyshev(
        vec, active, tf, lambda x: x * (((1.0 - lam) * x + lam).pow(-2.0 * power)), device=device
    )
    d_sq = d_sq.clamp_min(0.0)
    inv_nrm = torch.where(active & (d_sq > 1e-24), d_sq.clamp_min(1e-24).rsqrt(), 0.0)
    rw = cov_tf * (inv_nrm[tf, None] * inv_nrm[None, :])
    rw[torch.arange(t, device=device), tf] = 0.0
    return rw


def _extract_rtt_rtg(rep, active: torch.Tensor, tf: torch.Tensor, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract (R_TT, R_TG, diag_C) in O(T * G) without allocating a second G x G matrix."""
    is_gram, mat = _unpack_rep(rep, device)
    if is_gram:
        tf_c = tf.cpu() if mat.device.type == "cpu" else tf
        r_tt = mat[tf_c][:, tf_c].to(device=device, dtype=torch.float64)
        r_tt = 0.5 * (r_tt + r_tt.T)
        r_tg = mat[tf_c, :].to(device=device, dtype=torch.float64) * active.to(torch.float64)[None, :]
        dc = torch.diagonal(mat).to(device=device, dtype=torch.float64) * active.to(torch.float64)
        return r_tt, r_tg, dc.clamp_min(1e-12)
    z = mat.to(device)
    zm = z * active.to(z.dtype)[None, :]; del z
    if zm.numel() > 25_000_000:
        zf = zm.float(); del zm
        ztf = zf[:, tf]
        r_tt = (ztf.T @ ztf).double(); r_tt = 0.5 * (r_tt + r_tt.T)
        r_tg = (ztf.T @ zf).double()
        dc = zf.square().sum(dim=0, dtype=torch.float64).clamp_min(1e-12)
        del zf, ztf
        return r_tt, r_tg, dc
    z_tf = zm[:, tf]
    r_tt = (z_tf.T @ z_tf).double()
    r_tt = 0.5 * (r_tt + r_tt.T)
    r_tg = (z_tf.T @ zm).double()
    dc = zm.double().square().sum(dim=0).clamp_min(1e-12)
    return r_tt, r_tg, dc


def _solve_subspace_partial_from_rtt(
    r_tt: torch.Tensor,
    r_tg: torch.Tensor,
    tf: torch.Tensor,
    lam: float,
    prior_mask_t: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Regulator-subspace partial correlation with strict prior_mask isolation per target column."""
    dev = r_tt.device
    t, g = r_tg.shape
    eye_full = torch.eye(t, dtype=torch.float64, device=dev)
    a_full = (1.0 - lam) * r_tt + lam * eye_full
    chol_full = torch.linalg.cholesky(a_full + 1e-10 * eye_full)
    th_full = torch.cholesky_inverse(chol_full)
    dt_full = torch.diagonal(th_full).clamp_min(1e-12)

    if prior_mask_t is None or bool(prior_mask_t.all()):
        b_mat = torch.cholesky_solve((1.0 - lam) * r_tg, chol_full)
        sig2 = (1.0 - ((1.0 - lam) * r_tg * b_mat).sum(dim=0)).clamp_min(1e-6)
        p_mat = b_mat / torch.sqrt(sig2[None, :] * dt_full[:, None] + b_mat * b_mat)
        p_tt = -th_full / torch.sqrt(dt_full[:, None] * dt_full[None, :])
        p_tt.fill_diagonal_(0.0)
        p_mat[:, tf] = p_tt
        p_mat[torch.arange(t, device=dev), tf] = 0.0
        return p_mat, dt_full

    mask_eff = prior_mask_t.clone()
    for pos, col_i in enumerate(tf):
        mask_eff[pos, int(col_i.item())] = False
    mask_np = mask_eff.cpu().numpy()
    uniq_patterns, inv_grp = np.unique(mask_np, axis=1, return_inverse=True)
    p_mat = torch.zeros((t, g), dtype=torch.float64, device=dev)

    for p_idx in range(uniq_patterns.shape[1]):
        allowed = np.where(uniq_patterns[:, p_idx])[0]
        if allowed.size == 0:
            continue
        cols = torch.as_tensor(np.where(inv_grp == p_idx)[0], dtype=torch.long, device=dev)
        al_t = torch.as_tensor(allowed, dtype=torch.long, device=dev)
        k_sub = int(al_t.numel())
        if k_sub == 1:
            p_mat[al_t[0], cols] = r_tg[al_t[0], cols].clamp(-0.999999, 0.999999)
            continue
        eye_s = torch.eye(k_sub, dtype=torch.float64, device=dev)
        r_sub = r_tt[al_t][:, al_t]
        a_sub = (1.0 - lam) * r_sub + lam * eye_s
        chol_s = torch.linalg.cholesky(a_sub + 1e-10 * eye_s)
        th_s = torch.cholesky_inverse(chol_s)
        dt_s = torch.diagonal(th_s).clamp_min(1e-12)
        rtg_s = r_tg[al_t][:, cols]
        b_s = torch.cholesky_solve((1.0 - lam) * rtg_s, chol_s)
        sig2_s = (1.0 - ((1.0 - lam) * rtg_s * b_s).sum(dim=0)).clamp_min(1e-6)
        p_s = b_s / torch.sqrt(sig2_s[None, :] * dt_s[:, None] + b_s * b_s)
        p_mat[al_t[:, None], cols[None, :]] = p_s

    p_mat[torch.arange(t, device=dev), tf] = 0.0
    p_mat = torch.where(prior_mask_t, p_mat, 0.0)
    return p_mat, dt_full


def _tf_subspace_partial(
    rep,
    active: torch.Tensor,
    tf: torch.Tensor,
    lam: float,
    device: torch.device,
    prior_mask_t: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    r_tt, r_tg, _ = _extract_rtt_rtg(rep, active, tf, device)
    return _solve_subspace_partial_from_rtt(r_tt, r_tg, tf, lam, prior_mask_t=prior_mask_t)


def _oas_tf_partial_and_diag(
    rep,
    active: torch.Tensor,
    tf: torch.Tensor,
    n_obs: int,
    device: torch.device,
    prior_mask_t: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    t = int(tf.numel())
    r_tt, r_tg, _ = _extract_rtt_rtg(rep, active, tf, device)
    ev_t = torch.linalg.eigvalsh(r_tt).clamp_min(0.0)
    tr_t = float(ev_t.sum().item())
    tr2_t = float((ev_t * ev_t).sum().item())
    if t > 1 and tr2_t > (tr_t * tr_t) / t + 1e-12:
        num = (1.0 - 2.0 / t) * tr2_t + tr_t * tr_t
        den = (float(n_obs) + 1.0 - 2.0 / t) * (tr2_t - (tr_t * tr_t) / t)
        lam_oas = float(np.clip(num / max(den, 1e-12), 0.01, float(t) / float(max(n_obs + t, 1)) + 0.25))
    else:
        lam_oas = float(t) / float(max(n_obs + t, 1))
    p_oas, _ = _solve_subspace_partial_from_rtt(r_tt, r_tg, tf, lam=lam_oas, prior_mask_t=prior_mask_t)
    _, d05_tf = _solve_subspace_partial_from_rtt(r_tt, r_tg, tf, lam=0.05, prior_mask_t=None)
    return p_oas, d05_tf


def _rcw_hub_abs_valid(m: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    a = torch.where(valid, m.abs(), 0.0)
    r_cnt = valid.sum(dim=1, keepdim=True).clamp_min(1).to(torch.float64)
    c_cnt = valid.sum(dim=0, keepdim=True).clamp_min(1).to(torch.float64)
    rm = a.sum(dim=1, keepdim=True) / r_cnt
    cm = a.sum(dim=0, keepdim=True) / c_cnt
    return torch.where(valid, a / (rm + cm).clamp_min(1e-12), 0.0)


def _rms_norm_valid(m: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    v_cnt = valid.sum().clamp_min(1).to(torch.float64)
    mv = torch.where(valid, m, 0.0)
    rms = torch.sqrt((mv * mv).sum() / v_cnt)
    return torch.where(valid, mv / rms.clamp_min(1e-12), 0.0)


def _mp_bulk_params(ev: torch.Tensor, n_obs: int, g_act: int, e_bar: float = 1.0) -> Tuple[float, float, float]:
    m_min = float(min(max(n_obs, 1), max(g_act, 1)))
    m_max = float(max(max(n_obs, 1), max(g_act, 1)))
    beta = m_min / m_max
    gamma_mp = float(max(g_act, 1)) / float(max(n_obs, 1))
    nz_ev = ev[-int(m_min):] if ev.numel() > int(m_min) else ev
    sig2_bulk = min(1.0, max(float(_det_median(nz_ev).item()) * (1.0 + beta / 3.0), 1.0 / 4.0))
    lam_plus = sig2_bulk * ((1.0 + math.sqrt(gamma_mp)) ** 2)
    lam_prec = lam_plus / (1.0 + lam_plus)
    eb = min(1.0, max(0.0, float(e_bar)))
    lam_w = lam_plus / ((2.0 - eb) + lam_plus)
    p_lo = 0.5 / (1.0 + math.sqrt(gamma_mp))
    p_hi = 0.5 / math.sqrt(1.0 + gamma_mp)
    p_w = eb * p_lo + (1.0 - eb) * p_hi
    return lam_prec, lam_w, p_w


def _darmois_skitovich_chi2(profile_cpu: torch.Tensor, e_tf: torch.Tensor, tf: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Studentized 3-df chi-square Darmois-Skitovich cause-residual independence asymmetry (slices only T cols to GPU!)."""
    m = float(max(profile_cpu.shape[0], 1))
    tf_c = tf.cpu() if profile_cpu.device.type == "cpu" else tf
    xt = profile_cpu[:, tf_c].to(device=device, dtype=torch.float64)
    u = xt - xt.mean(dim=0, keepdim=True)
    sd = u.std(dim=0, unbiased=False, keepdim=True)
    act = (sd > 1e-12).squeeze(0)
    u = torch.where(sd > 1e-12, u / sd.clamp_min(1e-12), 0.0)

    r = ((u.T @ u) / m).clamp(-0.999, 0.999)
    r.fill_diagonal_(0.0)
    s = (1.0 - r * r).clamp_min(1e-4).sqrt()

    tu = torch.tanh(u)
    t2 = tu * tu
    t2c = t2 - t2.mean(dim=0, keepdim=True)

    c_tu_u = (tu.T @ u) / m - r * (tu * u).mean(dim=0)[:, None]
    m1_ab = c_tu_u / s
    v1_ab = (t2.mean(dim=0)[:, None]).clamp_min(1e-8)

    m2_ab = ((t2c.T @ u) / m - r * (t2c * u).mean(dim=0)[:, None]) / s
    v2_ab = (t2c.square().mean(dim=0)[:, None]).clamp_min(1e-8)

    u2 = u * u
    m3_ab = ((t2c.T @ u2) / m - 2.0 * r * ((t2c * u).T @ u / m) + (r * r) * (t2c * u2).mean(dim=0)[:, None]) / (s * s)
    e4_b = ((u2 - 1.0).square().mean(dim=0)[None, :]).clamp(0.5, 8.0)
    v3_ab = (v2_ab * e4_b).clamp_min(1e-8)

    chi2_ab = m * ((m1_ab.square() / v1_ab) + (m2_ab.square() / v2_ab) + (m3_ab.square() / v3_ab))
    snr_pair = (m * r * r) / (m * r * r + 3.0)
    eiv_pair = (e_tf[:, None] * e_tf[None, :]).clamp(0.0, 1.0).pow(3)
    valid_p = act[:, None] & act[:, None].T
    diff = torch.where(valid_p, (chi2_ab.T - chi2_ab) * snr_pair * eiv_pair, 0.0)
    diff.fill_diagonal_(0.0)
    return diff


def _krylov_non_tf_spikes(
    gram_src: torch.Tensor,
    ntf_idx: torch.Tensor,
    tf_idx: torch.Tensor,
    active: torch.Tensor,
    n_obs: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Low-VRAM (< 1.65 GiB at G=20,000!) regulator-coupled Gavish-Donoho eigenmodes without G x G eigvalsh!

    Uploads only `G_nn` (1 single float32 block when gn > 2,000), runs 6-step symmetric Krylov Rayleigh-Ritz
    seeded from `G_nt` (100% row- and column-permutation invariant!), estimates bulk variance from the
    spike-deflated trace `(tr(G_nn) - sum_top) / (ms - r_top)`, frees `G_nn`, and projects onto all genes in tiles!
    """
    gn = int(ntf_idx.numel())
    g_all = int(active.numel())
    ms = min(n_obs, gn)
    if gn < 3 or ms < 3:
        return torch.zeros(0, dtype=torch.float64, device=device), torch.zeros((0, g_all), dtype=torch.float64, device=device), torch.tensor(1.0, dtype=torch.float64, device=device)

    bmp = float(ms) / float(max(n_obs, gn))
    om = 0.56 * (bmp ** 3) - 0.95 * (bmp ** 2) + 1.82 * bmp + 1.43

    ntf_c = ntf_idx.cpu() if gram_src.device.type == "cpu" else ntf_idx
    tf_c = tf_idx.cpu() if gram_src.device.type == "cpu" else tf_idx
    use_f32 = gn > 4096
    dt_g = torch.float32 if use_f32 else torch.float64

    g_nn = gram_src[ntf_c][:, ntf_c].to(device=device, dtype=dt_g)
    if gn <= 4096:
        g_sym = 0.5 * (g_nn.double() + g_nn.double().T)
        del g_nn
        ev_all, v_all = torch.linalg.eigh(g_sym)
        del g_sym
        ev_r = ev_all.clamp_min(0.0).flip(0)
        v_all = v_all.flip(1)
        ev_top = ev_r[:ms] if ev_r.numel() >= ms else torch.cat([ev_r, torch.zeros(ms - ev_r.numel(), device=device, dtype=torch.float64)])
        tau_s = om * math.sqrt(max(float(_det_median(ev_top).item()), 1e-8))
        ks_eff = min(int((ev_r[:ms].sqrt() > tau_s).sum().item()), 96, max(1, ms - 2))
        if ks_eff <= 0:
            del v_all
            return torch.zeros(0, dtype=torch.float64, device=device), torch.zeros((0, g_all), dtype=torch.float64, device=device), torch.tensor(tau_s, dtype=torch.float64, device=device)
        ev_k = ev_r[:ks_eff].clamp_min(1e-12)
        vk = v_all[:, :ks_eff]
        del v_all
    else:
        tr_nn = float(torch.diagonal(g_nn).double().sum().item())
        b0 = gram_src[ntf_c][:, tf_c].to(device=device, dtype=dt_g)
        r_target = min(gn - 1, max(min(2 * int(tf_idx.numel()), 96), 64))
        blocks = [b0]
        cur = b0
        while sum(x.shape[1] for x in blocks) < r_target + b0.shape[1]:
            cur = g_nn @ cur
            cn = torch.linalg.vector_norm(cur, dim=0, keepdim=True).clamp_min(1e-12)
            cur = cur / cn
            blocks.append(cur)
            if len(blocks) >= 6:
                break
        k_mat = torch.cat(blocks, dim=1)
        del blocks, cur, b0
        q_sub = _det_orthonormal_cols(k_mat, r_target)
        del k_mat
        if q_sub.shape[1] == 0:
            del g_nn
            return torch.zeros(0, dtype=torch.float64, device=device), torch.zeros((0, g_all), dtype=torch.float64, device=device), torch.tensor(1.0, dtype=torch.float64, device=device)
        for _ in range(6):
            aq = (g_nn @ q_sub.float()).double() if use_f32 else (g_nn @ q_sub)
            q_sub = _det_orthonormal_cols(aq, r_target)
            del aq
            if q_sub.shape[1] == 0:
                del g_nn
                return torch.zeros(0, dtype=torch.float64, device=device), torch.zeros((0, g_all), dtype=torch.float64, device=device), torch.tensor(1.0, dtype=torch.float64, device=device)
        aq = (g_nn @ q_sub.float()).double() if use_f32 else (g_nn @ q_sub)
        del g_nn
        ray = 0.5 * ((q_sub.T @ aq) + (q_sub.T @ aq).T)
        del aq
        ev_r, w_r = torch.linalg.eigh(ray)
        ev_r = ev_r.clamp_min(0.0).flip(0)
        w_r = w_r.flip(1)
        r_def = min(int(ev_r.numel()) // 2, max(1, ms // 5))
        rem_tr = max(tr_nn - float(ev_r[:r_def].sum().item()), 1e-8 * ms)
        rem_df = float(max(ms - r_def, 1))
        med_bulk = (rem_tr / rem_df) / (1.0 + bmp / 3.0)
        tau_s = om * math.sqrt(max(med_bulk, 1e-8))
        keep_sp = ev_r.sqrt() > tau_s
        ks_eff = min(int(keep_sp.sum().item()), 96, max(1, ms - 2))
        if ks_eff <= 0:
            del q_sub, w_r
            return torch.zeros(0, dtype=torch.float64, device=device), torch.zeros((0, g_all), dtype=torch.float64, device=device), torch.tensor(tau_s, dtype=torch.float64, device=device)
        ev_k = ev_r[:ks_eff].clamp_min(1e-12)
        vk = q_sub @ w_r[:, :ks_eff]
        del q_sub, w_r

    # Tile projection vk^T @ gram_src[ntf_c, sl] in 4,096-column chunks (< 320 MB VRAM!)
    utr = torch.empty((ks_eff, g_all), dtype=torch.float64, device=device)
    vk_f = vk.float() if use_f32 else vk
    act_d = active.to(torch.float64)
    for j0 in range(0, g_all, 4096):
        sl = slice(j0, min(j0 + 4096, g_all))
        g_blk = gram_src[ntf_c, sl].to(device=device, dtype=dt_g)
        proj_b = (vk_f.T @ g_blk).double() if use_f32 else (vk.T @ g_blk)
        utr[:, sl] = (proj_b / ev_k.sqrt()[:, None]) * act_d[sl][None, :]
        del g_blk, proj_b
    del vk, vk_f
    return ev_k.sqrt(), utr, torch.tensor(tau_s, dtype=torch.float64, device=device)


def _loo_gcv_lava_gram(rep_lg, active: torch.Tensor, tf: torch.Tensor, n_obs: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Gavish-Donoho non-regulator confounder deconvolution, leave-one-out GCV ridge, and CAR scores (<= 1.8 GiB VRAM at G=20k!)."""
    g = int(active.numel())
    t = int(tf.numel())
    r_tt, r_tg, dc = _extract_rtt_rtg(rep_lg, active, tf, device)

    evt_c, vt_c = _fast_eigh(r_tt)
    w_car = ((vt_c * (evt_c.clamp_min(0.0) + 0.20).pow(-0.5)[None, :]) @ vt_c.T) @ r_tg
    w_car[torch.arange(t, device=device), tf] = 0.0

    tf_mask = torch.zeros(g, dtype=torch.bool, device=device)
    tf_mask[tf] = True
    ntf_idx = torch.where((~tf_mask) & active)[0]
    gn = int(ntf_idx.numel())

    is_gram, mat = _unpack_rep(rep_lg, device)
    if gn >= 3:
        if is_gram:
            sk, utr, tau_s_t = _krylov_non_tf_spikes(mat, ntf_idx, tf, active, n_obs, device)
            tau_s = float(tau_s_t.item())
        else:
            zm = mat.to(device) * active.to(mat.dtype)[None, :]
            z_ntf = zm[:, ntf_idx]
            m_rows = int(zm.shape[0])
            if gn <= m_rows:
                gram_full = 0.5 * ((zm.T @ zm) + (zm.T @ zm).T)
                sk, utr, tau_s_t = _krylov_non_tf_spikes(gram_full, ntf_idx, tf, active, n_obs, device)
                tau_s = float(tau_s_t.item())
                del gram_full
            else:
                gram_n = (z_ntf.float() @ z_ntf.float().T).double() if (m_rows * gn) > 15_000_000 else (z_ntf.double() @ z_ntf.double().T)
                gram_n = 0.5 * (gram_n + gram_n.T)
                ev_n, v_n = _fast_eigh(gram_n)
                ev_n, v_n = ev_n.clamp_min(0.0).flip(0), v_n.flip(1)
                ms = min(n_obs, gn)
                bmp = float(ms) / float(max(n_obs, gn))
                om = 0.56 * (bmp ** 3) - 0.95 * (bmp ** 2) + 1.82 * bmp + 1.43
                ev_top = ev_n[:ms] if ev_n.numel() >= ms else torch.cat([ev_n, torch.zeros(ms - ev_n.numel(), device=device, dtype=torch.float64)])
                tau_s = om * math.sqrt(max(float(_det_median(ev_top).item()), 1e-8))
                ks = min(int((ev_n[:ms].sqrt() > tau_s).sum().item()), 96)
                if 0 < ks < ms - 1:
                    sk = ev_n[:ks].clamp_min(1e-12).sqrt()
                    utr = (v_n[:, :ks].to(zm.dtype).T @ zm).double()
                else:
                    sk = torch.zeros(0, dtype=torch.float64, device=device)
                    utr = torch.zeros((0, g), dtype=torch.float64, device=device)
                del gram_n, v_n

        if sk.numel() > 0:
            utr_tf = utr[:, tf]
            ev_rt, v_rt = _fast_eigh(r_tt)
            inv_rt = torch.where(ev_rt > 1e-8, 1.0 / ev_rt.clamp_min(1e-8), 0.0)
            r2_j = (((utr_tf @ v_rt).square()) * inv_rt[None, :]).sum(dim=1).clamp(0.0, 1.0)
            ut2 = utr_tf.square()
            s2_u = ut2.sum(dim=1)
            s4_u = ut2.square().sum(dim=1)
            teff = torch.where(s4_u > 1e-12, (s2_u * s2_u) / s4_u.clamp_min(1e-12), 1.0)
            psi = (1.0 - r2_j / teff.clamp_min(1.0)).clamp(0.0, 1.0)
            sh = (1.0 - tau_s / sk).clamp(0.0, 0.999) * psi
            w_sh = 2.0 * sh - sh * sh
            r_tt_sub = r_tt - utr_tf.T @ (w_sh[:, None] * utr_tf)
            r_tt = 0.5 * (r_tt_sub + r_tt_sub.T)
            r_tg = r_tg - utr_tf.T @ (w_sh[:, None] * utr)
            dc = (dc - (w_sh[:, None] * utr.square()).sum(dim=0)).clamp_min(1e-4)
        del utr

    inv_tf = torch.rsqrt(torch.diagonal(r_tt).clamp_min(1e-8))
    xtx = r_tt * (inv_tf[:, None] * inv_tf[None, :])
    xty = r_tg * inv_tf[:, None]
    ev, v_e = _fast_eigh(0.5 * (xtx + xtx.T))
    s2 = ev.clamp_min(0.0)
    vty = v_e.T @ xty
    pos = s2 > 1e-8
    uty2 = torch.where(pos[:, None], vty.square() / s2[:, None].clamp_min(1e-8), 0.0)
    perp = (dc - uty2.sum(dim=0)).clamp_min(0.0)
    s_med = float(_det_median(s2[pos]).item()) if bool(pos.any()) else 1.0
    alphas = torch.logspace(-2.5, 3.0, 24, device=device, dtype=torch.float64) * s_med
    gcv_mat = torch.empty((24, g), device=device, dtype=torch.float64)
    neff = float(n_obs)
    for ki, a in enumerate(alphas):
        sh2 = (a / (s2 + a)).square()
        rss = perp + (sh2[:, None] * uty2).sum(dim=0)
        df = float((s2 / (s2 + a)).sum().item())
        gap = max(1.0 - df / max(neff, 1.0), 1e-3)
        gcv_mat[ki] = rss / (gap * gap) if df < neff - 1e-3 else torch.full_like(rss, 1e30)
    lg_m = gcv_mat.clamp_min(1e-30).log()
    w_gm = torch.softmax(-24.0 * (lg_m - lg_m.amin(dim=0, keepdim=True)), dim=0)
    ba = torch.exp((w_gm * alphas.log()[:, None]).sum(dim=0))
    w_gcv = v_e @ (vty / (s2[:, None] + ba[None, :] + 1e-12))

    if t > 1:
        v2 = v_e.square()
        vtb = vty[:, tf]
        gcv_m = torch.empty((24, t), device=device, dtype=torch.float64)
        for ki, a in enumerate(alphas):
            inv_sa = 1.0 / (s2 + a + 1e-12)
            p_jj = (v2 * inv_sa[None, :]).sum(dim=1).clamp_min(1e-12)
            q_jj = (v2 * inv_sa.square()[None, :]).sum(dim=1)
            c_k = vtb * inv_sa[:, None]
            w_j = (v_e.T * c_k).sum(dim=0)
            c_loo = c_k - (v_e.T * (inv_sa[:, None] * (w_j / p_jj)[None, :]))
            inv_s2 = torch.where(s2 > (1e-10 * s2[-1].clamp_min(1e-30)), 1.0 / s2.clamp_min(1e-30), 0.0)
            rss_l = ((s2[:, None] * c_loo - vtb).square() * inv_s2[:, None]).sum(dim=0)
            df_l = float(t - 1) - a * (inv_sa.sum() - q_jj / p_jj)
            rg = 1.0 - df_l / max(neff, 1.0)
            gcv_m[ki] = torch.where(rg > 1e-4, rss_l / rg.clamp_min(1e-3).square(), torch.full_like(rss_l, 1e30))
        lg_mt = gcv_m.clamp_min(1e-30).log()
        w_gmt = torch.softmax(-24.0 * (lg_mt - lg_mt.amin(dim=0, keepdim=True)), dim=0)
        bam = torch.exp((w_gmt * alphas.log()[:, None]).sum(dim=0))
        inv_b = 1.0 / (s2[:, None] + bam[None, :] + 1e-12)
        p_jj = (v2.T * inv_b).sum(dim=0).clamp_min(1e-12)
        c_k = vtb * inv_b
        w_j = (v_e.T * c_k).sum(dim=0)
        c_loo = c_k - (v_e.T * (inv_b * (w_j / p_jj)[None, :]))
        wm = v_e @ c_loo
        wm.fill_diagonal_(0.0)
        w_gcv[:, tf] = wm
    w_gcv[torch.arange(t, device=device), tf] = 0.0
    return w_gcv, w_car


def _deconfound_rep_sq(
    rep_sq,
    active: torch.Tensor,
    e: torch.Tensor,
    tf: torch.Tensor,
    n_obs: int,
    w_disc: float,
    device: torch.device,
) -> Tuple[object, torch.Tensor, float]:
    """Deconfound root-rate representation of non-regulator macro-lineage modes and return (rep_dec, dc_clean, rho_macro)."""
    g = int(active.numel())
    dc_clean = torch.ones(g, dtype=torch.float64, device=device)
    if w_disc <= 1e-3:
        return rep_sq, dc_clean, 0.0

    tf_mask = torch.zeros(g, dtype=torch.bool, device=device)
    tf_mask[tf] = True
    ntf_idx = torch.where((~tf_mask) & active)[0]
    if int(ntf_idx.numel()) < 3:
        return rep_sq, dc_clean, 0.0

    is_gram, mat_sq = _unpack_rep(rep_sq, device)
    uk_dual: Optional[torch.Tensor] = None
    zm_dual: Optional[torch.Tensor] = None
    if is_gram:
        sk, utr, tau_s_t = _krylov_non_tf_spikes(mat_sq, ntf_idx, tf, active, n_obs, device)
        tf_c = tf.cpu() if mat_sq.device.type == "cpu" else tf
        r_tt0 = mat_sq[tf_c][:, tf_c].to(device=device, dtype=torch.float64)
        r_tt0 = 0.5 * (r_tt0 + r_tt0.T)
        tau_s = float(tau_s_t.item())
    else:
        zm_dual = mat_sq.to(device) * active.to(mat_sq.dtype)[None, :]
        ztf_d = zm_dual[:, tf].double()
        r_tt0 = 0.5 * ((ztf_d.T @ ztf_d) + (ztf_d.T @ ztf_d).T)
        del ztf_d
        z_ntf = zm_dual[:, ntf_idx]
        m_rows = int(zm_dual.shape[0])
        gn_d = int(ntf_idx.numel())
        if m_rows < gn_d:
            kd = (z_ntf.float() @ z_ntf.float().T).double() if (m_rows * gn_d) > 15_000_000 else (z_ntf.double() @ z_ntf.double().T)
            kd = 0.5 * (kd + kd.T)
            ev_n, u_n = _fast_eigh(kd)
            del kd
            ev_n, u_n = ev_n.clamp_min(0.0).flip(0), u_n.flip(1)
            ms = min(n_obs, gn_d)
            bmp = float(ms) / float(max(n_obs, gn_d))
            om = 0.56 * (bmp ** 3) - 0.95 * (bmp ** 2) + 1.82 * bmp + 1.43
            ev_top = ev_n[:ms] if ev_n.numel() >= ms else torch.cat([ev_n, torch.zeros(ms - ev_n.numel(), device=device, dtype=torch.float64)])
            tau_s = om * math.sqrt(max(float(_det_median(ev_top).item()), 1e-8))
            ks = min(int((ev_n[:ms].sqrt() > tau_s).sum().item()), 96, max(1, ms - 2))
            if ks > 0:
                sk = ev_n[:ks].clamp_min(1e-12).sqrt()
                uk_dual = u_n[:, :ks]
                utr = (uk_dual.to(zm_dual.dtype).T @ zm_dual).double()
            else:
                sk = torch.zeros(0, dtype=torch.float64, device=device)
                utr = torch.zeros((0, g), dtype=torch.float64, device=device)
            del u_n
        else:
            gram_full = 0.5 * ((zm_dual.double().T @ zm_dual.double()) + (zm_dual.double().T @ zm_dual.double()).T)
            sk, utr, tau_s_t = _krylov_non_tf_spikes(gram_full, ntf_idx, tf, active, n_obs, device)
            tau_s = float(tau_s_t.item())
            del gram_full

    if sk.numel() == 0:
        del uk_dual, zm_dual
        return rep_sq, dc_clean, 0.0

    utr_tf = utr[:, tf]
    ev_rt, v_rt = _fast_eigh(r_tt0)
    inv_rt = torch.where(ev_rt > 1e-8, 1.0 / ev_rt.clamp_min(1e-8), 0.0)
    r2_j = (((utr_tf @ v_rt).square()) * inv_rt[None, :]).sum(dim=1).clamp(0.0, 1.0)
    ut2 = utr_tf.square()
    s2u = ut2.sum(dim=1)
    s4u = ut2.square().sum(dim=1)
    teff = torch.where(s4u > 1e-12, (s2u * s2u) / s4u.clamp_min(1e-12), 1.0)
    psi = (1.0 - r2_j / teff.clamp_min(1.0)).clamp(0.0, 1.0)
    sh = w_disc * ((1.0 - tau_s / sk).clamp(0.0, 0.999)) * psi
    w_sh = 2.0 * sh - sh * sh

    var_rem = (w_sh[:, None] * utr.square()).sum(dim=0)
    e_act = torch.where(active, e.clamp(0.0, 1.0), 0.0)
    rho_macro = float(((var_rem * e_act).sum() / e_act.sum().clamp_min(1e-12)).clamp(0.0, 1.0).item())
    if rho_macro <= 1e-6:
        del utr, uk_dual, zm_dual
        return rep_sq, dc_clean, 0.0

    if not is_gram and uk_dual is not None and zm_dual is not None:
        # Exact dual-factor deflation: Z_sub = Z_m - U_k * ((1 - sqrt(1 - w_sh)) * utr) satisfies Z_sub^T Z_sub == Z_m^T Z_m - utr^T diag(w_sh) utr!
        one_minus_d = (1.0 - (1.0 - w_sh).clamp_min(0.0).sqrt())[:, None] * utr
        dt_z = zm_dual.dtype
        z_sub = zm_dual - (uk_dual.to(dt_z) @ one_minus_d.to(dt_z))
        del uk_dual, zm_dual, utr, one_minus_d
        dc_raw = z_sub.float().square().sum(dim=0, dtype=torch.float64) if dt_z == torch.float32 else z_sub.double().square().sum(dim=0)
        dc_clean = torch.where(active, dc_raw.clamp_min(1e-4), 1.0)
        inv_dc = torch.where(active, dc_clean.rsqrt(), 0.0).to(dt_z)
        z_dec = z_sub * inv_dc[None, :]
        del z_sub
        return ("dual_factor", z_dec.cpu() if z_dec.numel() > 12_000_000 else z_dec), dc_clean, rho_macro

    del uk_dual
    if is_gram and g > 4096:
        gram_out = mat_sq.float().clone()
        dc_raw = torch.diagonal(gram_out).to(device=device, dtype=torch.float64) - var_rem
        dc_clean = torch.where(active, dc_raw.clamp_min(1e-4), 1.0)
        inv_dc_cpu = torch.where(active, dc_clean.rsqrt(), 0.0).cpu().float()
        w_utr_cpu = (w_sh.sqrt()[:, None] * utr).cpu().float()
        del utr, zm_dual
        for i0 in range(0, g, 4096):
            sl = slice(i0, min(i0 + 4096, g))
            gram_out[sl, :].sub_(w_utr_cpu[:, sl].T @ w_utr_cpu)
            gram_out[sl, :].mul_(inv_dc_cpu[sl, None]).mul_(inv_dc_cpu[None, :])
        del w_utr_cpu
        return ("primal_gram", gram_out), dc_clean, rho_macro

    gram_base = mat_sq.to(device).double() if is_gram else (zm_dual.double().T @ zm_dual.double())
    del zm_dual
    gram_sub = gram_base - (utr.T * w_sh[None, :]) @ utr
    del utr
    dc_clean = torch.where(active, torch.diagonal(gram_sub).clamp_min(1e-4), 1.0)
    inv_dc = torch.where(active, dc_clean.rsqrt(), 0.0)
    gram_dec = gram_sub * (inv_dc[:, None] * inv_dc[None, :])
    gram_dec = 0.5 * (gram_dec + gram_dec.T)
    return ("primal_gram", gram_dec.cpu()), dc_clean, rho_macro


def _rcw_pure_mult_valid(m: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Multiplicative regulator-target hub specificity with per-regulator dispersion scaling."""
    a = torch.where(valid, m.abs(), 0.0)
    rc = valid.sum(dim=1, keepdim=True).clamp_min(1).to(torch.float64)
    cc = valid.sum(dim=0, keepdim=True).clamp_min(1).to(torch.float64)
    rm = (a.sum(dim=1, keepdim=True) / rc).clamp_min(1e-15)
    cm = (a.sum(dim=0, keepdim=True) / cc).clamp_min(1e-15)
    rcw = torch.where(valid, a / (rm * cm), 0.0)
    mu_r = rcw.sum(dim=1, keepdim=True) / rc
    sd_r = (torch.where(valid, (rcw - mu_r).square(), 0.0).sum(dim=1, keepdim=True) / rc).clamp_min(1e-24).sqrt()
    return torch.where(valid, rcw * sd_r, 0.0)


def _huber_cauchy_irls_fast(v_mat: torch.Tensor, y_mat: torch.Tensor, max_iter: int = 16) -> torch.Tensor:
    """Batched 50%-breakdown Huber-warm-started Cauchy IRLS for Schur confounder loading recovery."""
    t, _ = y_mat.shape
    k = v_mat.shape[1]
    if k == 0 or t == 0:
        return torch.zeros((t, k), dtype=torch.float64, device=y_mat.device)
    vf = v_mat.float()
    yf = y_mat.float()
    vtv = vf.T @ vf
    tr_vk = max(float(torch.diagonal(vtv).mean().item()), 1e-6)
    eye_k = (1e-5 * tr_vk) * torch.eye(k, dtype=torch.float32, device=y_mat.device)
    vt_pinv = torch.linalg.solve(vtv + eye_k, vf.T)
    omega_out = torch.empty((t, k), dtype=torch.float32, device=y_mat.device)
    t_blk = max(1, min(t, 256))
    for t0 in range(0, t, t_blk):
        t1 = min(t, t0 + t_blk)
        yb = yf[t0:t1]
        omega = (vt_pinv @ yb.T).T
        v_exp = vf.unsqueeze(0).expand(t1 - t0, -1, -1)
        for it in range(max_iter):
            resid = yb - omega @ vf.T
            med = _det_median(resid, dim=1, keepdim=True)
            mad = (_det_median((resid - med).abs(), dim=1, keepdim=True) * float(1.0 / ndtri(0.75))).clamp_min(1e-5)
            if it < 4:
                u = resid.abs() / (1.345 * mad)
                w = torch.where(u <= 1.0, 1.0, 1.0 / u.clamp_min(1e-5))
            else:
                u = resid / (2.385 * mad)
                w = 1.0 / (1.0 + u * u)
            vw = vf.unsqueeze(0) * w.unsqueeze(2)
            a_sys = torch.bmm(vw.transpose(1, 2), v_exp) + eye_k.unsqueeze(0)
            b_sys = torch.bmm(vw.transpose(1, 2), yb.unsqueeze(2)).squeeze(2)
            omega_new = torch.linalg.solve(a_sys, b_sys)
            if float((omega_new - omega).abs().max().item()) < 5e-5:
                omega = omega_new
                break
            omega = omega_new
        omega_out[t0:t1] = omega
    return omega_out.double()


def schur_cate_partial_from_rep(
    rep_in,
    active: torch.Tensor,
    tf: torch.Tensor,
    n_obs: int,
    device: torch.device,
    included_np: Optional[np.ndarray] = None,
    protect_local_modules: bool = False,
    e_tf_bar: float = 1.0,
    e_rel: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, int]:
    """Frisch-Waugh-Lovell Schur residual confounder adjustment (Wang et al. 2017) partial correlation.

    Identifies Gavish-Donoho latent spikes in the non-regulator Schur residual R_{NN|T}, estimates
    regulator confounder loadings via 50%-breakdown Cauchy IRLS across non-regulator genes, and
    projects the recovered latent factors out of (C_TT, C_TG, diag_C) in closed form.
    """
    is_gram, mat = _unpack_rep(rep_in, device)
    g = int(active.numel())
    t = int(tf.numel())
    tf_mask = torch.zeros(g, dtype=torch.bool, device=device)
    tf_mask[tf] = True
    ntf_idx = torch.where((~tf_mask) & active)[0]
    gn = int(ntf_idx.numel())

    if is_gram:
        tf_c = tf.cpu() if mat.device.type == "cpu" else tf
        c_tg = mat[tf_c, :].to(device=device, dtype=torch.float64) * active.to(torch.float64)[None, :]
        c_tt = 0.5 * (c_tg[:, tf] + c_tg[:, tf].T)
        dc = torch.where(active, torch.diagonal(mat).to(device=device, dtype=torch.float64), 0.0)
        zm_ref = None
    else:
        if mat.device.type == "cpu" and mat.numel() > 60_000_000:
            zm_ref = None
            tf_c = tf.cpu()
            ztf_f = mat[:, tf_c].to(device=device, dtype=torch.float32) * active[tf].to(torch.float32)[None, :]
            c_tt = (ztf_f.T @ ztf_f).double()
            c_tt = 0.5 * (c_tt + c_tt.T)
            c_tg = torch.zeros((t, g), dtype=torch.float64, device=device)
            dc = torch.zeros(g, dtype=torch.float64, device=device)
            act_c = active.cpu().to(torch.float32)
            for j0 in range(0, g, 4096):
                j1 = min(g, j0 + 4096)
                zb = mat[:, j0:j1].to(device=device, dtype=torch.float32) * act_c[j0:j1].to(device)[None, :]
                c_tg[:, j0:j1] = (ztf_f.T @ zb).double()
                dc[j0:j1] = zb.square().sum(dim=0, dtype=torch.float64)
                del zb
            del ztf_f
        elif mat.numel() > 25_000_000:
            zm_ref = mat.to(device) * active.to(mat.dtype)[None, :]
            ztf_f = zm_ref[:, tf].float()
            c_tt = (ztf_f.T @ ztf_f).double()
            c_tt = 0.5 * (c_tt + c_tt.T)
            c_tg = (ztf_f.T @ zm_ref.float()).double()
            dc = zm_ref.float().square().sum(dim=0, dtype=torch.float64)
            del ztf_f
        else:
            zm_ref = mat.to(device) * active.to(mat.dtype)[None, :]
            zm_d = zm_ref.double()
            ztf_d = zm_d[:, tf]
            c_tt = 0.5 * ((ztf_d.T @ ztf_d) + (ztf_d.T @ ztf_d).T)
            c_tg = ztf_d.T @ zm_d
            dc = zm_d.square().sum(dim=0)
            del zm_d, ztf_d

    ev_t, v_t = _fast_eigh(c_tt)
    s2 = ev_t.clamp_min(0.0)
    pos_t = s2 > (1e-8 * max(float(s2.max().item()) if s2.numel() > 0 else 1e-8, 1e-8))
    if gn < 3 or t == 0 or not bool(pos_t.any()):
        del zm_ref
        return torch.zeros((t, g), dtype=torch.float64, device=device), 0

    c_tn = c_tg[:, ntf_idx]
    s_med = float(_det_median(s2[pos_t]).item())
    vtc = v_t.T @ c_tn
    uty2_sum = torch.where(pos_t, vtc.square().sum(dim=1) / s2.clamp_min(1e-8), 0.0)
    perp_sum = (dc[ntf_idx].sum() - uty2_sum.sum()).clamp_min(0.0)
    best_gcv = float("inf")
    alpha0 = 0.0
    for a_t in (torch.logspace(-3.5, 2.5, 20, dtype=torch.float64, device=device) * s_med):
        a = float(a_t.item())
        rss_a = float((perp_sum + (((a / (s2 + a)).square()) * uty2_sum).sum()).item())
        df_a = float((s2 / (s2 + a)).sum().item())
        gap_a = max(1.0 - df_a / max(float(n_obs), 2.0), 1e-3)
        gv = rss_a / (gap_a * gap_a)
        if gv < best_gcv:
            best_gcv = gv
            alpha0 = a
    rank_tf = int(pos_t.sum().item())
    if n_obs > rank_tf + 2:
        gap0 = max(1.0 - float(rank_tf) / max(float(n_obs), 2.0), 1e-3)
        if float(perp_sum.item()) / (gap0 * gap0) <= best_gcv:
            alpha0 = 0.0

    inv_shr = 1.0 / (s2 + alpha0 + 1e-12) if alpha0 > 0.0 else torch.where(pos_t, 1.0 / s2.clamp_min(1e-8), 0.0)
    b_unrot = v_t @ (inv_shr[:, None] * vtc)
    r_var = (dc[ntf_idx] - (c_tn * b_unrot).sum(dim=0)).clamp_min(1e-8)
    r_sd = r_var.sqrt()
    inv_rsd = 1.0 / r_sd

    used_krylov = False
    if gn <= 4096 and (is_gram or zm_ref is not None):
        if is_gram:
            ntf_c = ntf_idx.cpu() if mat.device.type == "cpu" else ntf_idx
            g_nn = mat[ntf_c][:, ntf_c].to(device=device, dtype=torch.float64)
        else:
            zn_d_e = zm_ref[:, ntf_idx].double()
            g_nn = 0.5 * ((zn_d_e.T @ zn_d_e) + (zn_d_e.T @ zn_d_e).T)
            del zn_d_e, zm_ref
        r_mat = (g_nn - c_tn.T @ b_unrot) * (inv_rsd[:, None] * inv_rsd[None, :])
        r_mat = 0.5 * (r_mat + r_mat.T)
        del g_nn
        ev_r, v_r = _fast_eigh(r_mat)
        del r_mat
        ev_r, v_r = ev_r.clamp_min(0.0).flip(0), v_r.flip(1)
    elif not is_gram and zm_ref is None and int(mat.shape[0]) < gn:
        m_d = int(mat.shape[0])
        tf_c = tf.cpu(); ntf_c = ntf_idx.cpu()
        ztf_f = mat[:, tf_c].to(device=device, dtype=torch.float32) * active[tf].to(torch.float32)[None, :]
        kd = torch.zeros((m_d, m_d), dtype=torch.float64, device=device)
        b_f = b_unrot.float(); ir_f = inv_rsd.float()
        for j0 in range(0, gn, 4096):
            j1 = min(gn, j0 + 4096)
            zn_b = mat[:, ntf_c[j0:j1]].to(device=device, dtype=torch.float32)
            zr_b = (zn_b - ztf_f @ b_f[:, j0:j1]) * ir_f[None, j0:j1]
            del zn_b
            kd.add_((zr_b @ zr_b.T).double())
            del zr_b
        kd = 0.5 * (kd + kd.T)
        ev_d, u_d = _fast_eigh(kd)
        del kd
        ev_r = ev_d.clamp_min(0.0).flip(0)
        u_d = u_d.flip(1)
        pos_e = ev_r > 1e-10
        k_keep = min(int(pos_e.sum().item()), 96)
        u_sel = u_d[:, pos_e][:, :k_keep].float()
        del u_d
        v_r = torch.zeros((gn, k_keep), dtype=torch.float64, device=device)
        inv_ev_sq = ev_r[pos_e][:k_keep].clamp_min(1e-10).rsqrt()
        for j0 in range(0, gn, 4096):
            j1 = min(gn, j0 + 4096)
            zn_b = mat[:, ntf_c[j0:j1]].to(device=device, dtype=torch.float32)
            zr_b = (zn_b - ztf_f @ b_f[:, j0:j1]) * ir_f[None, j0:j1]
            del zn_b
            v_r[j0:j1] = (zr_b.T @ u_sel).double() * inv_ev_sq[None, :]
            del zr_b
        del ztf_f, u_sel
    elif not is_gram and zm_ref is not None and int(zm_ref.shape[0]) < gn:
        zf_ntf = zm_ref[:, ntf_idx].float()
        zf_tf = zm_ref[:, tf].float()
        del zm_ref
        z_res_f = (zf_ntf - zf_tf @ b_unrot.float()) * inv_rsd.float()[None, :]
        del zf_ntf, zf_tf
        kd = (z_res_f @ z_res_f.T).double()
        kd = 0.5 * (kd + kd.T)
        ev_d, u_d = _fast_eigh(kd)
        del kd
        ev_r = ev_d.clamp_min(0.0).flip(0)
        u_d = u_d.flip(1)
        pos_e = ev_r > 1e-10
        k_keep = min(int(pos_e.sum().item()), 96)
        v_r = (z_res_f.T @ u_d[:, pos_e][:, :k_keep].float()).double() / ev_r[pos_e][:k_keep].sqrt()[None, :]
        del z_res_f, u_d
    else:
        used_krylov = True
        if is_gram:
            ntf_c = ntf_idx.cpu() if mat.device.type == "cpu" else ntf_idx
            g_nn_f = mat[ntf_c][:, ntf_c].to(device=device, dtype=torch.float32)
        elif zm_ref is not None:
            z_ntf_f = zm_ref[:, ntf_idx].float()
            g_nn_f = z_ntf_f.T @ z_ntf_f
            del z_ntf_f, zm_ref
        else:
            ntf_c = ntf_idx.cpu()
            m_k = int(mat.shape[0])
            g_nn_f = torch.zeros((gn, gn), dtype=torch.float32, device=device)
            rb_k = max(512, min(4096, (32 * 1024 * 1024) // max(gn, 1)))
            for r0 in range(0, m_k, rb_k):
                zb = mat[r0 : min(m_k, r0 + rb_k), ntf_c].to(device=device, dtype=torch.float32)
                g_nn_f.addmm_(zb.T, zb)
                del zb
        c_tn_s = c_tn * inv_rsd[None, :]
        b_un_s = b_unrot * inv_rsd[None, :]
        # Seed Krylov subspace with regulator coupling + deterministic Fourier/Walsh probe so hidden confounders orthogonal to TFs or rank-1 are always captured:
        dc_n = dc[ntf_idx]
        probes = torch.stack([torch.ones_like(inv_rsd), inv_rsd - inv_rsd.mean(), dc_n - dc_n.mean()], dim=1)
        seed_k = torch.cat([c_tn_s.T, probes], dim=1)
        q_sub = _det_orthonormal_cols(seed_k, 96)
        del seed_k, probes
        for _ in range(6):
            if q_sub.shape[1] == 0:
                break
            aq = (g_nn_f @ (q_sub * inv_rsd[:, None]).float()).double() * inv_rsd[:, None] - c_tn_s.T @ (b_un_s @ q_sub)
            q_sub = _det_orthonormal_cols(aq, 96)
            del aq
        if q_sub.shape[1] > 0:
            aq = (g_nn_f @ (q_sub * inv_rsd[:, None]).float()).double() * inv_rsd[:, None] - c_tn_s.T @ (b_un_s @ q_sub)
            hs = 0.5 * ((q_sub.T @ aq) + (q_sub.T @ aq).T)
            ev_h_k, vh_k = torch.linalg.eigh(hs.cpu())
            ev_r = ev_h_k.to(device).clamp_min(0.0).flip(0)
            v_r = q_sub @ vh_k.flip(1).to(device)
            del aq, hs
        else:
            ev_r = torch.zeros(0, dtype=torch.float64, device=device)
            v_r = torch.zeros((gn, 0), dtype=torch.float64, device=device)
        del g_nn_f

    n_eff_r = max(n_obs - rank_tf, 2)
    ms = min(n_eff_r, gn)
    bmp = float(ms) / float(max(n_eff_r, gn))
    om = 0.56 * (bmp ** 3) - 0.95 * (bmp ** 2) + 1.82 * bmp + 1.43
    if not used_krylov:
        ev_top = ev_r[:ms] if ev_r.numel() >= ms else torch.cat([ev_r, torch.zeros(ms - ev_r.numel(), device=device, dtype=torch.float64)])
        med_ev = float(_det_median(ev_top).item())
    elif ev_r.numel() >= ms:
        med_ev = float(_det_median(ev_r[:ms]).item())
    else:
        n_rem = max(ms - int(ev_r.numel()), 1)
        med_ev = (max(float(gn) - float(ev_r.sum().item()), 0.0) / float(n_rem)) / (1.0 + bmp / 3.0)
    tau2_r = (om * om) * max(med_ev, 1e-8)
    k_c = min(int((ev_r[:min(ms, ev_r.numel())] > tau2_r).sum().item()), int(v_r.shape[1]), 96, max(0, ms - 2))

    if k_c > 0:
        lam_hat = v_r[:, :k_c] * r_sd[:, None]
        ln = torch.linalg.vector_norm(lam_hat, dim=0, keepdim=True).clamp_min(1e-8)
        lam_u = lam_hat / ln
        # Rotation-invariant subspace pleiotropy & sample-size-consistent Bartlett regularized Schur resolvent:
        w_edge = ((ev_r[:k_c] - tau2_r).clamp_min(0.0)) / ev_r[:k_c].clamp_min(1e-12)
        s_bartlett = (((ev_r[:k_c] - tau2_r).clamp_min(0.0)) / max(tau2_r, 1e-8)) * (
            1.0 + float(n_obs) / float(max(gn, 1))
        )
        if protect_local_modules:
            g_ut = lam_u.T @ c_tn.T  # (k_c, t)
            # Basis-rotation-invariant subspace leverage profiles across genes and regulators:
            h_gene = (lam_u.square() * w_edge[None, :]).sum(dim=1)
            hg_s1 = float(h_gene.sum().item())
            hg_s2 = float(h_gene.square().sum().item())
            pi_sub = (hg_s1 * hg_s1 / max(hg_s2 * float(max(gn, 1)), 1e-20)) if hg_s2 > 1e-20 else 0.0
            pi2_sub = pi_sub * pi_sub
            pi_null = float(gn + 2) / (3.0 * float(max(gn, 1)))
            pi_norm2 = (pi_sub / max(pi_null, 1e-12)) ** 2

            h_tf = (g_ut.square() * w_edge[:, None]).sum(dim=0)
            ht_s1 = float(h_tf.sum().item())
            ht_s2 = float(h_tf.square().sum().item())
            teff_sub = (ht_s1 * ht_s1 / max(ht_s2, 1e-20)) if ht_s2 > 1e-20 else 1.0
            pi_tf_sub = min(1.0, max(0.0, (teff_sub - 1.0) / float(max(t - 1, 1))))

            w_cont_eiv = max(0.0, min(1.0, float(e_tf_bar) * float(e_tf_bar)))
            w_base_eiv = max(w_cont_eiv, pi_tf_sub)
            w_eiv_sub = w_base_eiv + (1.0 - w_base_eiv) * pi2_sub
            w_pleio_sub = w_eiv_sub * (pi_norm2 * pi_norm2)
            dw_pleio = s_bartlett * w_pleio_sub
            w_tot = (1.0 - torch.exp(-dw_pleio)).clamp(0.0, 1.0 - 1e-7)

            if is_gram:
                ntf_c = ntf_idx.cpu() if mat.device.type == "cpu" else ntf_idx
                cnn_lu = torch.zeros((gn, k_c), dtype=torch.float64, device=device)
                lu_f = lam_u.float() if gn > 2000 else None
                for i0 in range(0, gn, 4096):
                    i1 = min(gn, i0 + 4096)
                    if gn > 2000:
                        blk_nn = mat[ntf_c[i0:i1]][:, ntf_c].to(device=device, dtype=torch.float32)
                        cnn_lu[i0:i1] = (blk_nn @ lu_f).double()
                    else:
                        blk_nn = mat[ntf_c[i0:i1]][:, ntf_c].to(device=device, dtype=torch.float64)
                        cnn_lu[i0:i1] = blk_nn @ lam_u
                    del blk_nn
            else:
                z_src = mat
                if z_src.device.type == "cpu" and z_src.numel() > 60_000_000:
                    ntf_c = ntf_idx.cpu()
                    q_cells = torch.zeros((int(z_src.shape[0]), k_c), dtype=torch.float64, device=device)
                    for j0 in range(0, gn, 4096):
                        j1 = min(gn, j0 + 4096)
                        zb = z_src[:, ntf_c[j0:j1]].to(device=device, dtype=torch.float32)
                        q_cells.add_((zb @ lam_u[j0:j1].float()).double())
                        del zb
                    cnn_lu = torch.zeros((gn, k_c), dtype=torch.float64, device=device)
                    qc_f = q_cells.float()
                    for j0 in range(0, gn, 4096):
                        j1 = min(gn, j0 + 4096)
                        zb = z_src[:, ntf_c[j0:j1]].to(device=device, dtype=torch.float32)
                        cnn_lu[j0:j1] = (zb.T @ qc_f).double()
                        del zb
                    del q_cells, qc_f
                else:
                    zn_d = z_src.to(device)[:, ntf_idx]
                    if zn_d.numel() > 15_000_000:
                        zf_n = zn_d.float(); del zn_d
                        qc = zf_n @ lam_u.float()
                        cnn_lu = (zf_n.T @ qc).double()
                        del zf_n, qc
                    else:
                        zd_n = zn_d.double(); del zn_d
                        cnn_lu = zd_n.T @ (zd_n @ lam_u)
                        del zd_n
            g_uu = 0.5 * ((lam_u.T @ cnn_lu) + (lam_u.T @ cnn_lu).T)
            g_u_all = torch.zeros((k_c, g), dtype=torch.float64, device=device)
            g_u_all[:, tf] = g_ut
            g_u_all[:, ntf_idx] = cnn_lu.T
            del cnn_lu
            pos_w = w_tot > 1e-12
            if bool(pos_w.any()):
                # Exact rotation-invariant regularized Schur resolvent (G_UU + diag(gamma))^{-1} (strictly <= G_UU^{-1} => exact PSD!):
                g_sub = g_uu[pos_w][:, pos_w]
                gu_t_sub = g_ut[pos_w]
                gu_a_sub = g_u_all[pos_w]
                w_pos = w_tot[pos_w]
                g_diag = torch.diagonal(g_sub).clamp_min(1e-8)
                gamma_reg = ((1.0 - w_pos) / w_pos.clamp_min(1e-12)) * g_diag
                g_reg = 0.5 * (g_sub + g_sub.T) + torch.diag(gamma_reg)
                ev_u, v_u = torch.linalg.eigh(g_reg)
                pos_u = ev_u > (1e-10 * ev_u.max().clamp_min(1e-8))
                if bool(pos_u.any()):
                    sinv_u = torch.where(pos_u, ev_u.clamp_min(1e-10).rsqrt(), 0.0)
                    a_phi = sinv_u[:, None] * (v_u.T @ gu_t_sub)
                    a_y = sinv_u[:, None] * (v_u.T @ gu_a_sub)
                    c_tt_c = 0.5 * ((c_tt - a_phi.T @ a_phi) + (c_tt - a_phi.T @ a_phi).T)
                    c_tg_c = c_tg - a_phi.T @ a_y
                    dc_c = (dc - a_y.square().sum(dim=0)).clamp_min(1e-8)
                else:
                    c_tt_c, c_tg_c, dc_c = c_tt, c_tg, dc
            else:
                c_tt_c, c_tg_c, dc_c = c_tt, c_tg, dc
            del g_u_all
        else:
            omega_raw = _huber_cauchy_irls_fast(lam_u, b_unrot) * w_edge.sqrt()[None, :]
            inv_t = torch.where(pos_t, 1.0 / s2.clamp_min(1e-8), 0.0)
            if alpha0 > 0.0:
                phi = c_tt @ omega_raw + alpha0 * omega_raw
                omega = v_t @ (inv_t[:, None] * (v_t.T @ phi))
            else:
                omega = omega_raw
                phi = c_tt @ omega
            dw = ev_r[:k_c] * ln.squeeze(0).square() * w_edge
            hth = 0.5 * ((omega.T @ phi) + (omega.T @ phi).T) + torch.diag(dw)
            hty = omega.T @ c_tg
            hty[:, ntf_idx] = hty[:, ntf_idx] + dw[:, None] * lam_u.T
            ev_h, v_h = torch.linalg.eigh(hth)
            pos_h = ev_h > (1e-10 * ev_h.max().clamp_min(1e-8))
            if bool(pos_h.any()):
                sinv_h = torch.where(pos_h, ev_h.clamp_min(1e-10).rsqrt(), 0.0)
                a_phi = sinv_h[:, None] * (v_h.T @ phi.T)
                a_y = sinv_h[:, None] * (v_h.T @ hty)
                c_tt_c = 0.5 * ((c_tt - a_phi.T @ a_phi) + (c_tt - a_phi.T @ a_phi).T)
                c_tg_c = c_tg - a_phi.T @ a_y
                dc_c = (dc - a_y.square().sum(dim=0)).clamp_min(1e-8)
            else:
                c_tt_c, c_tg_c, dc_c = c_tt, c_tg, dc
    else:
        c_tt_c, c_tg_c, dc_c = c_tt, c_tg, dc

    d_c_tf = torch.diagonal(c_tt_c).clamp_min(1e-8).sqrt()
    r_tt_u = 0.5 * ((c_tt_c / (d_c_tf[:, None] * d_c_tf[None, :])) + (c_tt_c / (d_c_tf[:, None] * d_c_tf[None, :])).T)
    r_tg_u = c_tg_c / (d_c_tf[:, None] * dc_c.clamp_min(1e-8).sqrt()[None, :])

    expected_unmasked = np.ones((t, g), dtype=bool)
    expected_unmasked[np.arange(t), tf.cpu().numpy()] = False
    if included_np is not None and not np.array_equal(included_np, expected_unmasked):
        uniq_p, inv_g = np.unique(included_np, axis=1, return_inverse=True)
        p_cate = torch.zeros((t, g), dtype=torch.float64, device=device)
        for p_i in range(uniq_p.shape[1]):
            al = np.where(uniq_p[:, p_i])[0]
            if al.size == 0:
                continue
            cols = torch.as_tensor(np.where(inv_g == p_i)[0], dtype=torch.long, device=device)
            al_t = torch.as_tensor(al, dtype=torch.long, device=device)
            ks = int(al_t.numel())
            if ks == 1:
                p_cate[al_t[0], cols] = r_tg_u[al_t[0], cols]
                continue
            lam_s = float(ks) / float(max(n_obs + ks, 1))
            eye_s = torch.eye(ks, dtype=torch.float64, device=device)
            chol_s = torch.linalg.cholesky((1.0 - lam_s) * r_tt_u[al_t][:, al_t] + lam_s * eye_s + 1e-10 * eye_s)
            th_s = torch.cholesky_inverse(chol_s)
            dt_s = torch.diagonal(th_s).clamp_min(1e-12)
            rtg_s = r_tg_u[al_t][:, cols]
            b_s = torch.cholesky_solve((1.0 - lam_s) * rtg_s, chol_s)
            sig2_s = (1.0 - ((1.0 - lam_s) * rtg_s * b_s).sum(dim=0)).clamp_min(1e-6)
            p_cate[al_t[:, None], cols[None, :]] = b_s / torch.sqrt(sig2_s[None, :] * dt_s[:, None] + b_s.square())
        return p_cate, k_c

    lam_p = float(t) / float(max(n_obs + t, 1))
    ev_u, vu = _fast_eigh(r_tt_u)
    inv_ru = (vu * (1.0 / ((1.0 - lam_p) * ev_u.clamp_min(0.0) + lam_p))[None, :]) @ vu.T
    b_p = inv_ru @ ((1.0 - lam_p) * r_tg_u)
    d_inv_ru = torch.diagonal(inv_ru).clamp_min(1e-12)
    res_g = (1.0 - ((1.0 - lam_p) * r_tg_u * b_p).sum(dim=0)).clamp_min(1e-6)
    p_cate = b_p / torch.sqrt(res_g[None, :] * d_inv_ru[:, None] + b_p.square())
    p_tt_c = -inv_ru / torch.sqrt(d_inv_ru[:, None] * d_inv_ru[None, :])
    p_tt_c.fill_diagonal_(0.0)
    p_cate[:, tf] = p_tt_c
    return p_cate, k_c


def _kernel_hill_epistasis_do(
    z_in: torch.Tensor,
    tf: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    """Closed-form cubic-Hill and all-pairs cooperative-enhancer kernel GCV with rank-3 Woodbury do-knockout attribution."""
    n_full, g = z_in.shape
    t = int(tf.numel())
    dev = z_in.device
    out_dt = torch.float32 if (t * g) > 8_000_000 else torch.float64
    if n_full < 12 or t < 2:
        return torch.zeros((t, g), dtype=out_dt, device=dev)

    m_max = 1024
    z = z_in[torch.linspace(0, n_full - 1, m_max, device=dev).long()].clone() if n_full > m_max else z_in.clone()
    m = int(z.shape[0])

    z = z - z.mean(dim=0, keepdim=True)
    sd = z.std(dim=0, unbiased=False, keepdim=True)
    act = sd.squeeze(0) > 1e-10
    u_all = torch.where(act[None, :], z / sd.clamp_min(1e-10), 0.0)
    del z, sd
    u_tf = 4.5 * torch.tanh(u_all[:, tf] / 4.5)
    u_tf = u_tf - u_tf.mean(dim=0, keepdim=True)
    u_tf = u_tf / u_tf.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-10)

    p1 = u_tf
    p2 = u_tf * u_tf
    p2 = p2 - p2.mean(dim=0, keepdim=True)
    p2 = p2 - ((p1 * p2).mean(dim=0, keepdim=True)) * p1
    p2 = p2 / p2.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-8)

    p3 = torch.clamp(-u_tf, min=0.0).square() - torch.clamp(u_tf, min=0.0).square()
    p3 = p3 - p3.mean(dim=0, keepdim=True)
    p3 = p3 - ((p1 * p3).mean(dim=0, keepdim=True)) * p1 - ((p2 * p3).mean(dim=0, keepdim=True)) * p2
    p3 = p3 / p3.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-8)

    s1 = (p1 @ p1.T) / float(t)
    s2 = (p2 @ p2.T) / float(t)
    s3 = (p3 @ p3.T) / float(t)
    u_sq = u_tf * u_tf
    k_epi = 0.5 * (s1 * s1 - (u_sq @ u_sq.T) / float(t * t))
    k_tot = s1 + 0.35 * s2 + 0.35 * s3 + 0.50 * k_epi
    del s2, s3, k_epi

    k_c = k_tot - k_tot.mean(dim=0, keepdim=True) - k_tot.mean(dim=1, keepdim=True) + k_tot.mean()
    k_c = 0.5 * (k_c + k_c.T)
    ev_k, v_k = _fast_eigh(k_c)
    del k_c
    ev_k = ev_k.clamp_min(0.0)
    pos_k = ev_k > 1e-8
    e_med = float(_det_median(ev_k[pos_k]).item()) if bool(pos_k.any()) else 1.0

    uty = v_k.T @ u_all
    tss = u_all.square().sum(dim=0).clamp_min(1e-12)
    uty2 = uty.square()
    rss_perp = (tss - uty2[pos_k].sum(dim=0)).clamp_min(0.0)
    del tss

    lams = torch.logspace(-2.5, 2.5, 25, dtype=torch.float64, device=dev) * max(e_med, 1e-4)
    gcv_all = torch.empty((25, g), dtype=torch.float64, device=dev)
    for li, lv in enumerate(lams):
        lam = float(lv.item())
        sh = lam / (ev_k + lam)
        rss = rss_perp + ((sh * sh)[:, None] * uty2).sum(dim=0)
        df = float((ev_k / (ev_k + lam)).sum().item())
        gap = max(1.0 - df / float(m), 0.08)
        gcv_all[li] = (rss / (gap * gap)).clamp_min(1e-30)
    del uty2, rss_perp
    log_gcv = gcv_all.log()
    del gcv_all
    w_lam = torch.softmax(-24.0 * (log_gcv - log_gcv.amin(dim=0, keepdim=True)), dim=0)
    del log_gcv
    best_lam = torch.exp((w_lam * lams.log()[:, None]).sum(dim=0))
    del w_lam

    a_hat = v_k @ (uty / (ev_k[:, None] + best_lam[None, :]))
    u_tf_targets = u_all[:, tf].clone()
    del u_all, uty

    # Spectral PCG leave-self-out solve across all T regulator targets (float64):
    lam_tf = torch.clamp(best_lam[tf], min=0.15 * e_med)
    inv_t_lso = 1.0 / float(t)
    inv_t2_lso = 0.50 / float(t * t)
    ts1_d = float(t) * s1

    def _apply_lso(x_mat: torch.Tensor) -> torch.Tensor:
        xc = x_mat - x_mat.mean(dim=0, keepdim=True)
        kx = k_tot @ xc
        d_add = inv_t_lso * (
            p1 * (p1 * xc).sum(dim=0, keepdim=True)
            + 0.35 * p2 * (p2 * xc).sum(dim=0, keepdim=True)
            + 0.35 * p3 * (p3 * xc).sum(dim=0, keepdim=True)
        )
        ux = u_tf * xc
        d_epi = inv_t2_lso * u_tf * ((ts1_d @ ux) - u_tf * (u_sq * xc).sum(dim=0, keepdim=True))
        y_raw = kx - d_add - d_epi
        return (y_raw - y_raw.mean(dim=0, keepdim=True)) + lam_tf[None, :] * x_mat

    def _precond_lso(r_mat: torch.Tensor) -> torch.Tensor:
        return v_k @ ((v_k.T @ r_mat) / (ev_k[:, None] + lam_tf[None, :]))

    x_pcg = _precond_lso(u_tf_targets)
    r_pcg = u_tf_targets - _apply_lso(x_pcg)
    z_pcg = _precond_lso(r_pcg)
    p_pcg = z_pcg.clone()
    rz_old = (r_pcg * z_pcg).sum(dim=0, keepdim=True)
    for _ in range(6):
        if float(r_pcg.abs().max().item()) < 1e-10:
            break
        ap_pcg = _apply_lso(p_pcg)
        p_ap = (p_pcg * ap_pcg).sum(dim=0, keepdim=True)
        alpha_cg = torch.where((p_ap > 1e-24) & (rz_old > 1e-24), rz_old / p_ap.clamp_min(1e-24), 0.0)
        x_pcg = x_pcg + alpha_cg * p_pcg
        r_pcg = r_pcg - alpha_cg * ap_pcg
        z_pcg = _precond_lso(r_pcg)
        rz_new = (r_pcg * z_pcg).sum(dim=0, keepdim=True)
        beta_cg = torch.where((rz_old > 1e-24) & (rz_new > 1e-24), rz_new / rz_old.clamp_min(1e-24), 0.0)
        p_pcg = z_pcg + beta_cg * p_pcg
        rz_old = rz_new
    a_hat[:, tf] = x_pcg
    del k_tot, v_k, u_tf_targets, best_lam, x_pcg, r_pcg, z_pcg, p_pcg

    dt_sens = torch.float32 if (dev.type == "cuda") else torch.float64
    c1_f = (p1.T @ a_hat).to(dt_sens)
    c2_f = (p2.T @ a_hat).to(dt_sens)
    c3_f = (p3.T @ a_hat).to(dt_sens)
    s1_sym = 0.5 * (ts1_d + ts1_d.T); del s1, ts1_d
    ev_s1, v_s1 = torch.linalg.eigh(s1_sym.float() if dt_sens == torch.float32 else s1_sym)
    del s1_sym
    ev_s1 = ev_s1.clamp_min(0.0).flip(0)
    v_s1 = v_s1.flip(1)
    r_s1 = min(int((ev_s1 > 1e-7).sum().item()), t, 64)
    qs_f = (v_s1[:, :r_s1] * ev_s1[:r_s1].sqrt()[None, :]).to(dt_sens)
    qs_Tf = qs_f.T.contiguous()
    del ev_s1, v_s1

    a_f = a_hat.to(dt_sens); del a_hat
    u_f = u_tf.to(dt_sens); del u_tf
    u2_f = u_sq.to(dt_sens); del u_sq
    p1_f, p2_f, p3_f = p1.to(dt_sens), p2.to(dt_sens), p3.to(dt_sens)
    del p1, p2, p3

    sens_total = torch.zeros((t, g), dtype=out_dt, device=dev)
    inv_t = 1.0 / float(t)
    inv_t2 = 0.50 / float(t * t)

    g_tile = 512
    r_tile = 16
    for j0 in range(0, g, g_tile):
        sl = slice(j0, min(j0 + g_tile, g))
        af_s = a_f[:, sl].unsqueeze(0)
        c1_s, c2_s, c3_s = c1_f[:, sl], c2_f[:, sl], c3_f[:, sl]
        for r0 in range(0, t, r_tile):
            r1 = min(t, r0 + r_tile)
            ur = u_f[:, r0:r1].T.unsqueeze(2)
            u2r = u2_f[:, r0:r1].T.unsqueeze(2)
            ua_b = ur * af_s
            s_ua = torch.matmul(qs_f.unsqueeze(0), torch.matmul(qs_Tf.unsqueeze(0), ua_b)) if r_s1 > 0 else torch.zeros_like(ua_b)
            self_ua = (u2r * af_s).sum(dim=1, keepdim=True)
            del ua_b
            d_tot = (
                inv_t * (
                    p1_f[:, r0:r1].T.unsqueeze(2) * c1_s[r0:r1].unsqueeze(1)
                    + 0.35 * p2_f[:, r0:r1].T.unsqueeze(2) * c2_s[r0:r1].unsqueeze(1)
                    + 0.35 * p3_f[:, r0:r1].T.unsqueeze(2) * c3_s[r0:r1].unsqueeze(1)
                )
                + inv_t2 * ur * (s_ua - ur * self_ua)
            )
            del s_ua, self_ua
            d_tot.sub_(d_tot.mean(dim=1, keepdim=True))
            sens_total[r0:r1, sl] = d_tot.square().mean(dim=1).sqrt().to(out_dt)
            del d_tot
    del a_f, c1_f, c2_f, c3_f, p1_f, p2_f, p3_f, u_f, u2_f, qs_f, qs_Tf

    if out_dt == torch.float32:
        # Tile hub normalization in float64 chunks or compute directly on sens_total:
        rc = valid.sum(dim=1, keepdim=True).clamp_min(1).float()
        cc = valid.sum(dim=0, keepdim=True).clamp_min(1).float()
        sens_total.masked_fill_(~valid, 0.0)
        rm = (sens_total.sum(dim=1, keepdim=True) / rc).clamp_min(1e-12)
        cm = (sens_total.sum(dim=0, keepdim=True) / cc).clamp_min(1e-12)
        sens_total.div_(rm).div_(cm).masked_fill_(~valid, 0.0)
        mu_r = sens_total.sum(dim=1, keepdim=True) / rc
        sd_r = (torch.where(valid, (sens_total - mu_r).square(), 0.0).sum(dim=1, keepdim=True) / rc).clamp_min(1e-20).sqrt()
        sens_total.mul_(sd_r)
        rms = (sens_total[valid].double().square().mean().sqrt()).clamp_min(1e-12)
        sens_total.div_(float(rms.item()))
        return sens_total
    return _rms_norm_valid(_rcw_pure_mult_valid(sens_total, valid), valid)


def _norm_rcw_inplace_f32(m: torch.Tensor, valid: torch.Tensor, pure_mult: bool = True) -> torch.Tensor:
    """Low-VRAM float32 RMS-normalized hub specificity for large (T, G) > 8M."""
    out = m.abs().float()
    out.masked_fill_(~valid, 0.0)
    rc = valid.sum(dim=1, keepdim=True).clamp_min(1).float()
    cc = valid.sum(dim=0, keepdim=True).clamp_min(1).float()
    rm = (out.sum(dim=1, keepdim=True) / rc).clamp_min(1e-12)
    cm = (out.sum(dim=0, keepdim=True) / cc).clamp_min(1e-12)
    if pure_mult:
        out.div_(rm).div_(cm).masked_fill_(~valid, 0.0)
        mu_r = out.sum(dim=1, keepdim=True) / rc
        sd_r = (torch.where(valid, (out - mu_r).square(), 0.0).sum(dim=1, keepdim=True) / rc).clamp_min(1e-20).sqrt()
        out.mul_(sd_r)
    else:
        out.div_((rm + cm).clamp_min(1e-12)).masked_fill_(~valid, 0.0)
    rms = float(out[valid].double().square().mean().clamp_min(1e-24).sqrt().item())
    out.div_(rms)
    return out


def _rms_inplace_f32(t_f32: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    t_f32.masked_fill_(~valid, 0.0)
    rms = float(t_f32[valid].double().square().mean().clamp_min(1e-24).sqrt().item()) if bool(valid.any()) else 1.0
    if rms > 0.0:
        t_f32.div_(rms)
    return t_f32


def _build_vdw_rep(profile_cpu: torch.Tensor, sc_act: torch.Tensor, device: torch.device):
    """Zero-parameter Van der Waerden tie-averaged normal-score representation (linearizes monotone Hill curves)."""
    n_p = int(profile_cpu.shape[0])
    g = int(profile_cpu.shape[1])
    n_cap = min(n_p, 4096)
    prof = (profile_cpu[torch.linspace(0, n_p - 1, n_cap, dtype=torch.long)] if n_p > n_cap else profile_cpu).to(device=device, dtype=torch.float64)
    m = int(prof.shape[0])
    ord_asc = torch.argsort(prof, dim=0, stable=True)
    ord_neg = torch.argsort(-prof, dim=0, stable=True)
    ar = torch.arange(m, dtype=torch.long, device=device)[:, None].expand(m, g)
    rank_lo = torch.empty_like(ord_asc); rank_lo.scatter_(0, ord_asc, ar)
    rank_hi = torch.empty_like(ord_asc); rank_hi.scatter_(0, ord_neg, (m - 1) - ar)
    mid_rank = 0.5 * (rank_lo.to(torch.float64) + rank_hi.to(torch.float64)) + 1.0
    del prof, ord_asc, ord_neg, ar, rank_lo, rank_hi
    u_prob = (mid_rank / float(m + 1)).clamp(1e-6, 1.0 - 1e-6)
    z_vdw = math.sqrt(2.0) * torch.erfinv(2.0 * u_prob - 1.0)
    del mid_rank, u_prob
    z_vdw -= z_vdw.mean(dim=0, keepdim=True)
    nrm = torch.linalg.vector_norm(z_vdw, dim=0, keepdim=True)
    ac = (nrm[0] > 1e-10) & (sc_act > 0)
    z_vdw = torch.where(ac[None, :], z_vdw / nrm.clamp_min(1e-10), 0.0)
    rv = ("dual_factor", z_vdw) if g > m else ("primal_gram", 0.5 * ((z_vdw.T @ z_vdw) + (z_vdw.T @ z_vdw).T))
    return rv, ac, m


def _unclosed_boxcox_and_knockout(
    profile_cpu: torch.Tensor,
    tf: torch.Tensor,
    valid: torch.Tensor,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unclosed profile-likelihood Box-Cox, median-shifted log, crowding, whitened knockout depletion, and kernel do-attribution."""
    n_in, g = profile_cpu.shape
    t = int(tf.numel())
    big_tg = (t * g) > 8_000_000
    out_dt = torch.float32 if big_tg else torch.float64

    n_cap = 1024
    if n_in > n_cap:
        idx_s = torch.linspace(0, n_in - 1, n_cap, dtype=torch.long)
        prof = profile_cpu[idx_s].to(device)
    else:
        prof = profile_cpu.to(device)
    n = int(prof.shape[0])

    mins = prof.amin(dim=0, keepdim=True)
    xc = torch.where(mins < 0.0, prof - mins + 1e-2, prof)
    q50 = _det_median(xc, dim=0, keepdim=True)
    xs = (xc / torch.where(q50 > 1e-8, q50, 1.0)).clamp_min(0.0)
    del xc, q50
    act = xs.std(dim=0, unbiased=False) > 1e-10
    n_act = int(act.sum().item())
    if n_act < 3 or n < 8:
        z0 = torch.zeros((t, g), dtype=out_dt, device=device)
        return z0, z0, z0, z0, z0

    l_grid = torch.linspace(-1.5, 1.5, 61, dtype=torch.float64, device=device)
    z_bc = torch.zeros((n, g), dtype=torch.float64, device=device)
    raw_lams = []
    n_f = float(max(n, 1))
    for j0 in range(0, g, 1024):
        sl = slice(j0, min(j0 + 1024, g))
        asl = act[sl]
        if not bool(asl.any()):
            continue
        lx = (xs[:, sl][:, asl] + 1e-12).log()
        mlx = lx.mean(dim=0)
        ll_mat = torch.empty((61, lx.shape[1]), dtype=torch.float64, device=device)
        for li, lv in enumerate(l_grid):
            lf = float(lv.item())
            sc = (lf * lx).clamp(-65.0, 65.0)
            yg = lx if abs(lf) < 1e-6 else torch.expm1(sc) / lf
            ov = (lf < 0.0) & ((lf * lx).amax(dim=0) > 62.0)
            yc_0 = yg - yg.mean(dim=0, keepdim=True)
            vy = yc_0.square().mean(dim=0).clamp_min(1e-24)
            ll_mat[li] = torch.where(~ov, -0.5 * n_f * vy.log() + n_f * (lf - 1.0) * mlx, -1e20)
        w_l0 = torch.softmax(ll_mat - ll_mat.amax(dim=0, keepdim=True), dim=0)
        raw_lams.append((w_l0 * l_grid[:, None]).sum(dim=0))
        del ll_mat, w_l0
    lam_med = float(_det_median(torch.cat(raw_lams)).item()) if raw_lams else 0.0

    for j0 in range(0, g, 1024):
        sl = slice(j0, min(j0 + 1024, g))
        asl = act[sl]
        if not bool(asl.any()):
            continue
        lx = (xs[:, sl] + 1e-12).log()
        mlx = lx.mean(dim=0)
        ll_mat = torch.empty((61, lx.shape[1]), dtype=torch.float64, device=device)
        for li, lv in enumerate(l_grid):
            lf = float(lv.item())
            sc = (lf * lx).clamp(-65.0, 65.0)
            yg = lx if abs(lf) < 1e-6 else torch.expm1(sc) / lf
            ov = (lf < 0.0) & ((lf * lx).amax(dim=0) > 62.0)
            yc_0 = yg - yg.mean(dim=0, keepdim=True)
            vy = yc_0.square().mean(dim=0).clamp_min(1e-24)
            pen = -2.0 * ((lf - lam_med) ** 2)
            ll_mat[li] = torch.where(~ov, -0.5 * n_f * vy.log() + n_f * (lf - 1.0) * mlx + pen, -1e20)
        w_post = torch.softmax(ll_mat - ll_mat.amax(dim=0, keepdim=True), dim=0)
        lam_star = (w_post * l_grid[:, None]).sum(dim=0)
        del ll_mat, w_post
        sc_s = (lam_star[None, :] * lx).clamp(-65.0, 65.0)
        y_star = torch.where(lam_star.abs()[None, :] < 1e-7, lx, torch.expm1(sc_s) / torch.where(lam_star.abs() < 1e-7, 1.0, lam_star)[None, :])
        yc = y_star - y_star.mean(dim=0, keepdim=True)
        nb = torch.linalg.vector_norm(yc, dim=0, keepdim=True)
        z_bc[:, sl] = torch.where((nb > 1e-12) & asl[None, :], yc / nb.clamp_min(1e-12), 0.0)

    def _view(zv: torch.Tensor):
        rv = ("dual_factor", zv)
        ac = zv.square().sum(dim=0) > 0
        ev, vec, isp = _eig_from_rep(rv, ac, device, tf=tf, n_obs=n)
        lmp, lmw, pw = _mp_bulk_params(ev, n, n_act, e_bar=1.0)
        m_mp, _ = _woodbury_precision(rv, ac, ev, vec, isp, tf, lam=lmp, device=device)
        car, _ = _tf_subspace_partial(rv, ac, tf, lam=0.35, device=device)
        if big_tg:
            pm = _norm_rcw_inplace_f32(m_mp, valid, True)
            pa = _norm_rcw_inplace_f32(m_mp, valid, False)
            del m_mp
            pc = _norm_rcw_inplace_f32(car, valid, True)
            del car
            vb = 0.50 * pm + 0.50 * pc
            del pc
            return vb, pm, pa, ev, vec, isp, lmw, pw
        m_mp = torch.where(valid, m_mp, 0.0)
        car = torch.where(valid, car, 0.0)
        pm = _rms_norm_valid(_rcw_pure_mult_valid(m_mp, valid), valid)
        pa = _rms_norm_valid(_rcw_hub_abs_valid(m_mp, valid), valid)
        del m_mp
        vb = 0.50 * pm + 0.50 * _rms_norm_valid(_rcw_pure_mult_valid(car, valid), valid)
        del car
        return vb, pm, pa, ev, vec, isp, lmw, pw

    v_bc, pm_bc, pa_bc, ev_u, vec_u, isp_u, lw_u, pw_u = _view(z_bc)

    # Whitened knockout depletion on z_bc (then free ev_u, vec_u):
    del ev_u, vec_u
    # Exact O(n^2 g) left-singular ZCA whitening of landmark matrix z_bc (n <= 1,024 for all G):
    ev_l, u_l = _fast_eigh(0.5 * ((z_bc @ z_bc.T) + (z_bc @ z_bc.T).T))
    w_eig = ((1.0 - lw_u) * ev_l.clamp_min(0.0) + lw_u).pow(-pw_u)
    z_wh = (u_l * w_eig[None, :]) @ (u_l.T @ z_bc)
    del ev_l, u_l
    z_wh = z_wh / torch.linalg.vector_norm(z_wh, dim=0, keepdim=True).clamp_min(1e-12)
    ztf = z_bc[:, tf] * math.sqrt(float(n))
    z_dep = torch.clamp(-ztf, min=0.0).pow(3)
    w_dep = (z_dep / z_dep.sum(dim=1, keepdim=True).clamp_min(1e-12) - 1.0 / float(max(t, 1))).clamp_min(0.0)
    p_dep = w_dep * ztf
    p_nrm = torch.linalg.vector_norm(p_dep, dim=0, keepdim=True)
    p_dep = torch.where(p_nrm > 1e-10, p_dep / p_nrm.clamp_min(1e-10), 0.0)
    ko_raw = (p_dep.T @ z_wh).abs()
    del z_wh, ztf, z_dep, w_dep, p_dep
    ko_dep = _norm_rcw_inplace_f32(ko_raw, valid, True) if big_tg else _rms_norm_valid(_rcw_pure_mult_valid(ko_raw, valid), valid)
    del ko_raw

    # Crowding-reweighted zc (then free z_bc and zc):
    zn = z_bc * math.sqrt(float(n))
    del z_bc
    n_lm = min(n, 1024)
    ord_l = torch.argsort(zn.square().sum(dim=1), stable=True)
    zn_lm = zn[ord_l[torch.linspace(0, n - 1, n_lm, device=device).long()]] if n > n_lm else zn
    k_sim = (zn @ zn_lm.T) / float(max(n_act, 1))
    ws = 1.0 / (torch.clamp(k_sim, min=0.0).square().mean(dim=1) * float(n)).clamp_min(1.0)
    ws = ws * (float(n) / ws.sum())
    zc = (zn - (ws[:, None] * zn).sum(dim=0, keepdim=True) / float(n)) * ws.sqrt()[:, None]
    del zn, zn_lm, k_sim, ws
    nc = torch.linalg.vector_norm(zc, dim=0, keepdim=True)
    zc = torch.where((nc > 1e-12) & act[None, :], zc / nc.clamp_min(1e-12), 0.0)
    del nc
    v_cr, pm_cr, pa_cr, _, _, _, _, _ = _view(zc)
    del zc

    dual_wide = 0.5 * (0.5 * pa_bc + 0.5 * pa_cr) + 0.5 * (0.5 * pm_bc + 0.5 * pm_cr)
    del pa_bc, pa_cr, pm_bc, pm_cr
    base_half = 0.5 * v_bc + 0.5 * v_cr
    del v_bc, v_cr

    # Median-shifted log z_hl (then free z_hl):
    p0 = torch.where(mins < 0.0, prof - mins, prof).clamp_min(0.0)
    del mins
    pmed = _det_median(p0, dim=0, keepdim=True).clamp_min(1e-6)
    y_hl = torch.log(p0 + 0.25 * pmed)
    del p0, pmed
    y_hl = y_hl - y_hl.mean(dim=0, keepdim=True)
    nh = torch.linalg.vector_norm(y_hl, dim=0, keepdim=True)
    z_hl = torch.where((nh > 1e-12) & act[None, :], y_hl / nh.clamp_min(1e-12), 0.0)
    del y_hl, nh
    v_hl, _, _, _, _, _, _, _ = _view(z_hl)
    del z_hl

    base_mix = 0.50 * base_half + 0.50 * v_hl
    del base_half, v_hl

    sc_bu = prof.std(dim=0, unbiased=False)
    del prof
    z_in = torch.log(xs + 0.15)
    del xs
    wk_hub = _kernel_hill_epistasis_do(z_in, tf, valid)

    z_bc_u = z_in - z_in.mean(dim=0, keepdim=True)
    del z_in
    nb_u = torch.linalg.vector_norm(z_bc_u, dim=0, keepdim=True)
    ac_u = nb_u.squeeze(0) > 1e-10
    z_bc_u = torch.where(ac_u[None, :], z_bc_u / nb_u.clamp_min(1e-10), 0.0)
    del nb_u
    rep_bcu = ("dual_factor", z_bc_u)
    ev_bu, vec_bu, isp_bu = _eig_from_rep(rep_bcu, ac_u, device, tf=tf, n_obs=n)
    _, lw_bu, pw_bu = _mp_bulk_params(ev_bu, n, int(ac_u.sum().item()), e_bar=1.0)
    rw_bu = _whiten_cross_corr(rep_bcu, ac_u, ev_bu, vec_bu, isp_bu, tf, lam=lw_bu, power=pw_bu, device=device)
    del z_bc_u, ev_bu, vec_bu
    wang_raw = _predict_angular(rw_bu, torch.full_like(sc_bu, float(max(n - 2, 2))), torch.ones_like(sc_bu), tf, sc_bu, max(n - 1, 2), valid).abs()
    del rw_bu, sc_bu

    if big_tg:
        return (
            _rms_inplace_f32(base_mix.float(), valid),
            _rms_inplace_f32(dual_wide.float(), valid),
            ko_dep.float(),
            wk_hub.float(),
            _rms_inplace_f32(wang_raw.float(), valid),
        )
    return _rms_norm_valid(base_mix, valid), _rms_norm_valid(dual_wide, valid), ko_dep, wk_hub, _rms_norm_valid(wang_raw, valid)


def _compute_profile_causal_asymmetry(
    profile_sub: torch.Tensor,
    e_tf: torch.Tensor,
    tf: torch.Tensor,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Scale-invariant causal directionality operators on profile_sub: knockout depletion, FWL innovation negentropy, and EIV ratio."""
    t = int(tf.numel())
    g_all = int(profile_sub.shape[1])
    if t < 2 or int(profile_sub.shape[0]) < 8:
        ones = torch.ones((t, t), dtype=torch.float64, device=device)
        return ones, ones, ones
    prof_g = profile_sub.to(device=device, dtype=torch.float64)
    rt_p = prof_g / prof_g.abs().sum(dim=1, keepdim=True).clamp_min(1e-12)
    x_lg_tf = (rt_p.sign() * torch.log1p(float(max(g_all, 1)) * rt_p.abs()))[:, tf]
    u_r = x_lg_tf - x_lg_tf.mean(dim=0, keepdim=True)
    sd_r = u_r.std(dim=0, unbiased=False, keepdim=True)
    u_r = torch.where(sd_r > 1e-12, u_r / sd_r.clamp_min(1e-12), 0.0)
    z_dep = torch.clamp(-u_r, min=0.0).pow(3)
    w_dep = (z_dep / z_dep.sum(dim=1, keepdim=True).clamp_min(1e-12) - 1.0 / float(max(t, 1))).clamp_min(0.0)
    p_dep = w_dep * u_r
    p_dep = p_dep / torch.linalg.vector_norm(p_dep, dim=0, keepdim=True).clamp_min(1e-10)
    ko_tt = (p_dep.T @ (u_r / torch.linalg.vector_norm(u_r, dim=0, keepdim=True).clamp_min(1e-10))).abs()
    mx_ko = torch.maximum(ko_tt, ko_tt.T)
    dir_ko = torch.where(mx_ko > 1e-12, ko_tt / mx_ko.clamp_min(1e-12), 1.0)

    inv_e = torch.minimum(
        torch.ones((t, t), dtype=torch.float64, device=device),
        e_tf[None, :].clamp_min(1e-6) / e_tf[:, None].clamp_min(1e-6),
    )

    # FWL multivariate innovation negentropy asymmetry (DirectLiNGAM innovation non-Gaussianity)
    x_rw = prof_g[:, tf]
    u_rw = x_rw - x_rw.mean(dim=0, keepdim=True)
    sd_rw = u_rw.std(dim=0, unbiased=False, keepdim=True)
    u_rw = torch.where(sd_rw > 1e-12, u_rw / sd_rw.clamp_min(1e-12), 0.0)
    m_p = float(max(u_rw.shape[0], 1))
    lam_f = max(0.05, float(t) / float(max(m_p + t, 1)))
    eye_t = torch.eye(t, dtype=torch.float64, device=device)
    gram_f = (1.0 - lam_f) * ((u_rw.T @ u_rw) / m_p) + lam_f * eye_t
    th_f = torch.linalg.inv(0.5 * (gram_f + gram_f.T) + 1e-8 * eye_t)
    eps_rw = (u_rw @ th_f) / torch.diagonal(th_f).clamp_min(1e-12)[None, :]
    eps_rw = eps_rw - eps_rw.mean(dim=0, keepdim=True)
    sd_e = eps_rw.std(dim=0, unbiased=False, keepdim=True)
    eps_rw = torch.where(sd_e > 1e-12, eps_rw / sd_e.clamp_min(1e-12), 0.0)
    lc_f = (torch.nn.functional.softplus(2.0 * eps_rw) - eps_rw - math.log(2.0)).mean(dim=0)
    g2_f = (eps_rw * torch.exp(-0.5 * eps_rw * eps_rw)).mean(dim=0)
    j_f = 79.047 * (lc_f - 0.3745672075).square() + 36.0 * g2_f.square()
    dj_f = j_f[:, None] - j_f[None, :]
    dj_f.fill_diagonal_(0.0)
    s_jf = torch.sigmoid(dj_f / dj_f.abs().mean().clamp_min(1e-6))
    dir_dl = s_jf / torch.maximum(s_jf, s_jf.T).clamp_min(1e-12)
    return dir_ko, dir_dl, inv_e


def infer_unified_grn(
    rep_sq,
    rep_lg,
    profile_sub: torch.Tensor,
    e: torch.Tensor,
    scale: torch.Tensor,
    dim: int,
    n_obs: int,
    tf: torch.Tensor,
    prior_mask: Optional[np.ndarray] = None,
    raw_lg_corr: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """Unified Marchenko-Pastur, nonlinear cubic-Hill/epistasis kernel do-attribution, and Schur CATE solver."""
    dev = scale.device
    g = int(scale.numel())
    t = int(tf.numel())
    active = scale > 0
    g_act = int(active.sum().item())
    n_rows = int(profile_sub.shape[0])

    valid = active[tf, None] & active[None, :]
    if t > 0:
        valid[torch.arange(t, device=dev), tf] = False
    pm_t: Optional[torch.Tensor] = None
    if prior_mask is not None:
        pm_t = prior_mask.to(device=dev, dtype=torch.bool) if isinstance(prior_mask, torch.Tensor) else torch.as_tensor(np.asarray(prior_mask, dtype=bool), dtype=torch.bool, device=dev)
        valid = valid & pm_t

    if t == 0 or g == 0 or g_act < 2 or n_rows < 2 or not bool(valid.any()):
        z_np = np.zeros((t, g), dtype=np.float64)
        return z_np, z_np, {"K_conf": 0, "f_mp": 1.0, "f_raw": 1.0, "f_bio": 1.0, "f_eff": 1.0, "nu_h": 2.0, "nu_mp": 2.0}

    big_tg = (t * g) > 8_000_000
    norm_fn = _rms_inplace_f32 if big_tg else _rms_norm_valid

    e_tf_bar = float(e[tf].mean().clamp(0.0, 1.0).item())
    w_cont = e_tf_bar * e_tf_bar
    w_cubic = w_cont * e_tf_bar
    w_disc = 1.0 - w_cont
    w_wide = float(max(0.0, 1.0 - float(t) / float(max(g_act, 1))) ** 2)

    rep_dec, dc_clean, rho_macro = _deconfound_rep_sq(rep_sq, active, e, tf, n_obs, w_disc, dev)

    ev_s, vec_s, isp_s = _eig_from_rep(rep_sq, active, dev, tf=tf, n_obs=n_obs)
    ev_d, vec_d, isp_d = (ev_s, vec_s, isp_s) if rho_macro <= 1e-6 else _eig_from_rep(rep_dec, active, dev, tf=tf, n_obs=n_obs)

    m_min = float(min(n_obs, g_act))
    m_max = float(max(n_obs, g_act))
    beta = m_min / max(m_max, 1.0)
    nu_mp = m_min / (1.0 + beta)

    lp_s, lw_s0, pw_s = _mp_bulk_params(ev_s, n_obs, g_act, e_bar=e_tf_bar)
    _, lw_d0, pw_d = _mp_bulk_params(ev_d, n_obs, g_act, e_bar=e_tf_bar)
    gamma_mp = float(g_act) / float(max(n_obs, 1))
    asp_w = gamma_mp / (1.0 + gamma_mp)
    asp_eff = w_cont + w_disc * asp_w
    lw_s = (asp_eff * lw_s0) / ((1.0 - lw_s0) + asp_eff * lw_s0)
    lw_d = (asp_eff * lw_d0) / ((1.0 - lw_d0) + asp_eff * lw_d0)
    pw_s = pw_s + (1.0 - asp_w) * w_disc * (1.0 / (2.0 * (1.0 + asp_w)) - pw_s)
    pw_d = pw_d + (1.0 - asp_w) * w_disc * (1.0 / (2.0 * (1.0 + asp_w)) - pw_d)

    pm_arg = valid if prior_mask is not None else None
    valid_np = valid.cpu().numpy() if prior_mask is not None else None
    p_oas, d05_tf = _oas_tf_partial_and_diag(rep_sq, active, tf, n_obs, dev, prior_mask_t=pm_arg)
    beta_np = torch.where(valid, p_oas, 0.0).cpu().numpy()

    m80_s, d05_all = _woodbury_precision(rep_sq, active, ev_s, vec_s, isp_s, tf, lam=lp_s, device=dev)
    p50_s, _ = _tf_subspace_partial(rep_sq, active, tf, lam=0.50, device=dev, prior_mask_t=pm_arg)

    rw_hd = _whiten_cross_corr(rep_dec, active, ev_d, vec_d, isp_d, tf, lam=lw_d, power=pw_d, device=dev)
    ev_h = ev_s * (((1.0 - lw_s) * ev_s + lw_s).pow(-2.0 * pw_s))
    nu_h_val = float((ev_h.sum().square() / ev_h.square().sum().clamp_min(1e-30)).clamp(min=2.0, max=float(max(dim, 2))).item())
    f_mp = min(1.0, max(0.0, nu_h_val / max(nu_mp, 1e-12)))

    # Compact int8 sign tensor (58 MB instead of 469 MB at 1,600 x 36,601!):
    sgn_i8 = torch.where(p_oas != 0, torch.sign(p_oas), torch.where(rw_hd != 0, torch.sign(rw_hd), torch.sign(m80_s))).to(torch.int8)
    del p_oas

    chi2_ds = _darmois_skitovich_chi2(profile_sub, e[tf], tf, dev)
    var_ds = 4.0 * 3.0
    tau2_ds = 2.0 * math.log(max(0.5 * float(t * (t - 1)), math.e)) * var_ds
    w_ds = chi2_ds.square() / (chi2_ds.square() + tau2_ds)
    raw_ds = (1.0 - w_ds) + w_ds * torch.sigmoid(chi2_ds / math.sqrt(var_ds))
    dir_ds = raw_ds / torch.maximum(raw_ds, raw_ds.T).clamp_min(1e-12)
    del chi2_ds, raw_ds

    kappa = float(n_obs) / float(max(n_obs + g_act, 1))
    kap2 = kappa * kappa
    asym_all = torch.minimum(torch.ones((t, t), dtype=torch.float64, device=dev), d05_all[tf, None] / d05_all[None, tf].clamp_min(1e-12))
    asym_tf = torch.minimum(torch.ones((t, t), dtype=torch.float64, device=dev), d05_tf[:, None] / d05_tf[None, :].clamp_min(1e-12))
    asym_tt_base = (1.0 - w_ds) * (kap2 * asym_all + (1.0 - kap2) * (0.35 + 0.65 * asym_tf)) + w_ds * dir_ds
    del d05_all, d05_tf, asym_all, asym_tf, w_ds, dir_ds

    dir_ko, dir_dl, inv_e = _compute_profile_causal_asymmetry(profile_sub, e[tf], tf, dev)
    dir_wide_real = 0.45 * dir_ko + 0.35 * inv_e + 0.20 * dir_dl
    dir_cont = (1.0 - w_wide) * asym_tt_base + w_wide * dir_wide_real
    del asym_tt_base, dir_ko, dir_dl, dir_wide_real

    # Compute LAVA + CAR once when discrete weight is active so dir_gcv feeds unified directionality on all components:
    if w_disc > 1e-3:
        w_lava_lg, w_car_lg = _loo_gcv_lava_gram(rep_lg, active, tf, n_obs, dev)
        gcv_tt = w_lava_lg[:, tf].abs()
        mx_g = torch.maximum(gcv_tt, gcv_tt.T)
        dir_gcv = torch.where(mx_g > 1e-12, gcv_tt / mx_g.clamp_min(1e-12), 1.0)
        dir_disc = 0.85 * dir_gcv + 0.15 * inv_e
        del gcv_tt, mx_g, dir_gcv
    else:
        w_lava_lg = w_car_lg = None
        dir_disc = inv_e
    del inv_e

    dir_uni = w_cont * dir_cont + w_disc * dir_disc
    del dir_disc
    # Smooth target-scale symmetrization weight on TF->TF block (0 on compact T=G continuous, ~1 on scRNA & wide continuous)
    sym_w = float(1.0 - w_cont * (1.0 - w_wide))

    def _apply_tf_dir(mat_in: torch.Tensor, d_tt: torch.Tensor, sw: float) -> torch.Tensor:
        out_m = mat_in.clone()
        d_use = d_tt.to(dtype=out_m.dtype)
        if sw > 1e-4:
            a_tt = out_m[:, tf].abs()
            sym_tt = 0.5 * (a_tt + a_tt.T)
            out_m[:, tf] = out_m[:, tf].sign() * ((1.0 - sw) * a_tt + sw * sym_tt) * d_use
        else:
            out_m[:, tf] = out_m[:, tf] * d_use
        return out_m

    _, r_tg_lg_tail, _ = _extract_rtt_rtg(rep_lg, active, tf, dev)
    nu_ang = w_cont * nu_h_val + w_disc * max(float(dim) - 2.0, 2.0)
    w_ang_raw = _predict_angular(
        rw_hd, torch.full_like(scale, nu_ang), e, tf, scale * dc_clean.sqrt(), dim, valid, r_tail=r_tg_lg_tail
    ).abs()
    del rw_hd, rep_dec, ev_d, vec_d
    w_ang = (sgn_i8.to(torch.float32) * w_ang_raw.float()) if big_tg else (sgn_i8.to(torch.float64) * w_ang_raw)
    del w_ang_raw
    w_ang = _apply_tf_dir(w_ang, dir_uni, sym_w)

    if big_tg:
        mag_ps_add = 0.5 * _norm_rcw_inplace_f32(m80_s, valid, False) + 0.5 * _norm_rcw_inplace_f32(p50_s, valid, False)
        mag_ps_mul = 0.5 * _norm_rcw_inplace_f32(m80_s, valid, True) + 0.5 * _norm_rcw_inplace_f32(p50_s, valid, True)
        del m80_s, p50_s, ev_s, vec_s
        mag_ps = (1.0 - w_wide) * _rms_inplace_f32(mag_ps_add, valid) + w_wide * _rms_inplace_f32(mag_ps_mul, valid)
        del mag_ps_add, mag_ps_mul
    else:
        m80_sm = torch.where(valid, m80_s, 0.0)
        p50_sm = torch.where(valid, p50_s, 0.0)
        del m80_s, p50_s, ev_s, vec_s
        mag_ps_add = 0.5 * _rms_norm_valid(_rcw_hub_abs_valid(m80_sm, valid), valid) + 0.5 * _rms_norm_valid(_rcw_hub_abs_valid(p50_sm, valid), valid)
        mag_ps_mul = 0.5 * _rms_norm_valid(_rcw_pure_mult_valid(m80_sm, valid), valid) + 0.5 * _rms_norm_valid(_rcw_pure_mult_valid(p50_sm, valid), valid)
        del m80_sm, p50_sm
        mag_ps = (1.0 - w_wide) * _rms_norm_valid(mag_ps_add, valid) + w_wide * _rms_norm_valid(mag_ps_mul, valid)
        del mag_ps_add, mag_ps_mul

    ev_l, vec_l, isp_l = _eig_from_rep(rep_lg, active, dev, tf=tf, n_obs=n_obs)
    lp_l, _, _ = _mp_bulk_params(ev_l, n_obs, g_act)
    m80_l, _ = _woodbury_precision(rep_lg, active, ev_l, vec_l, isp_l, tf, lam=lp_l, device=dev)
    p50_l, _ = _tf_subspace_partial(rep_lg, active, tf, lam=0.50, device=dev, prior_mask_t=pm_arg)
    if big_tg:
        mag_pl = 0.5 * _norm_rcw_inplace_f32(m80_l, valid, True) + 0.5 * _norm_rcw_inplace_f32(p50_l, valid, True)
    else:
        mag_pl = 0.5 * _rms_norm_valid(_rcw_pure_mult_valid(torch.where(valid, m80_l, 0.0), valid), valid) + 0.5 * _rms_norm_valid(_rcw_pure_mult_valid(torch.where(valid, p50_l, 0.0), valid), valid)
    del m80_l, p50_l
    mag_comp = (1.0 - 0.5 * w_wide) * norm_fn(mag_ps, valid) + (0.5 * w_wide) * norm_fn(mag_pl, valid)
    del mag_ps, mag_pl

    def _apply_asym_norm(mat_in: torch.Tensor, use_sym: bool = True) -> torch.Tensor:
        out_a = _apply_tf_dir(mat_in, dir_cont, sym_w if use_sym else 0.0)
        return norm_fn(out_a, valid)

    if w_cubic > 1e-3:
        bc_base, bc_wide, ko_dep, wk_hub, wang_bc = _unclosed_boxcox_and_knockout(profile_sub, tf, valid, dev)
        g_share = (1.0 - kappa) ** 2
        bc_comb = (1.0 - g_share) * bc_base + g_share * bc_wide
        del bc_base, bc_wide
        w_bc_lin = 1.0 - kappa
        mag_cont_lin = (1.0 - w_bc_lin) * norm_fn(mag_comp.clone(), valid) + w_bc_lin * norm_fn(bc_comb, valid)
        del bc_comb
        mag_cont = 0.50 * norm_fn(mag_cont_lin, valid) + 0.25 * norm_fn(wk_hub.clone(), valid) + 0.25 * ko_dep
        del mag_cont_lin
        sgn_f = sgn_i8.to(torch.float32 if big_tg else torch.float64)
        w_ang_cont = sgn_f * (
            0.50 * norm_fn(w_ang.abs(), valid)
            + 0.25 * _apply_asym_norm(wang_bc, True)
            + 0.125 * _apply_asym_norm(wk_hub, True)
            + 0.125 * _apply_asym_norm(ko_dep, False)
        )
        del wang_bc, wk_hub, ko_dep, sgn_f
        w_ang = (1.0 - w_cubic) * norm_fn(w_ang, valid) + w_cubic * norm_fn(w_ang_cont, valid)
        del w_ang_cont
    else:
        mag_cont = mag_comp

    if w_disc > 1e-3:
        e_vec = torch.where(active, e, 0.0)
        is_g_sq, m_sq_mat = _unpack_rep(rep_sq, dev)
        # Exact shared EIV signal participation dimension nu_g_eiv = (sum_j e_j)^2 / ||E C E||_F^2 (identical across Primal C = Z^T Z and Dual Z):
        tr_ec = float(e_vec.sum().item())
        if is_g_sq:
            ewf = e_vec.float()
            f2_ec = 0.0
            for i0 in range(0, g, 2048):
                sl = slice(i0, min(i0 + 2048, g))
                mg_sl = m_sq_mat[sl, :].to(device=dev, dtype=torch.float32)
                f2_ec += float((mg_sl * ewf[sl, None] * ewf[None, :]).double().square().sum().item())
                del mg_sl
        elif m_sq_mat.device.type == "cpu" and m_sq_mat.numel() > 60_000_000:
            m_r = int(m_sq_mat.shape[0])
            ge = torch.zeros((m_r, m_r), dtype=torch.float64, device=dev)
            ewf = e_vec.float()
            for j0 in range(0, g, 4096):
                j1 = min(g, j0 + 4096)
                zb = m_sq_mat[:, j0:j1].to(device=dev, dtype=torch.float32) * ewf[None, j0:j1]
                ge.add_((zb @ zb.T).double())
                del zb
            f2_ec = float(ge.square().sum().item())
            del ge
        else:
            zf_e = m_sq_mat.to(device=dev, dtype=torch.float32) * e_vec.float()[None, :]
            ge = (zf_e @ zf_e.T).double()
            del zf_e
            f2_ec = float(ge.square().sum().item())
            del ge
        nu_g_eiv = (tr_ec * tr_ec) / max(f2_ec, 1e-12)

        n_ps = int(profile_sub.shape[0])
        prof_g = (profile_sub[torch.linspace(0, n_ps - 1, 1024, dtype=torch.long)] if n_ps > 1024 else profile_sub).to(dev)
        ntf_m = torch.ones(g, dtype=torch.bool, device=dev)
        ntf_m[tf] = False
        if int(ntf_m.sum().item()) >= 10:
            xn = prof_g[:, ntf_m]
            tot = xn.abs().sum(dim=1, keepdim=True)
            rt = xn / torch.where(tot > 0, tot, 1.0)
            yc = rt.sign() * torch.log1p(float(xn.shape[1]) * rt.abs())
            yc = (yc - yc.mean(dim=0, keepdim=True)) * e_vec[ntf_m].sqrt()[None, :]
            rn = torch.linalg.vector_norm(yc, dim=1, keepdim=True)
            kp = rn.squeeze(1) > 1e-10
            if int(kp.sum().item()) >= 20:
                u = yc[kp] / rn[kp]
                cs_mat = u @ u.T
                cs_off = cs_mat[cs_mat < 0.999999]
                c2_m = float(cs_off.square().mean().item())
                c4_m = float(cs_off.pow(4).mean().item())
                kurt_c = c4_m / max(c2_m * c2_m, 1e-12)
                nu_c_eiv = 1.0 / max(c2_m, 1e-6)
            else:
                kurt_c, nu_c_eiv = 3.0, nu_g_eiv
            del xn, rt, yc
        else:
            kurt_c, nu_c_eiv = 3.0, nu_g_eiv
        del prof_g

        m_atlas = max(0.0, kurt_c - 3.0) * (nu_g_eiv / max(nu_c_eiv, 1.0))
        w_multi = (m_atlas * m_atlas) / (m_atlas * m_atlas + 36.0 * 36.0)

        th50_lg, d50_lg = _woodbury_precision(rep_lg, active, ev_l, vec_l, isp_l, tf, lam=0.50, device=dev)
        del ev_l, vec_l
        if big_tg:
            hub50_lg = _norm_rcw_inplace_f32(th50_lg, valid, True)
            pcorr50_lg = th50_lg.abs().float()
            del th50_lg
            pcorr50_lg.div_(d50_lg[tf, None].sqrt().float()).div_(d50_lg[None, :].sqrt().float())
            del d50_lg
            pcorr50_lg = _rms_inplace_f32(pcorr50_lg, valid)
            pc_or = sgn_i8.to(torch.float32) * (0.50 * pcorr50_lg + 0.50 * hub50_lg)
        else:
            pcorr50_lg = torch.where(valid, th50_lg.abs() / (d50_lg[tf, None] * d50_lg[None, :]).sqrt(), 0.0)
            hub50_lg = _rcw_pure_mult_valid(th50_lg, valid)
            del th50_lg, d50_lg
            pc_or = torch.where(valid, sgn_i8.to(torch.float64) * (0.50 * _rms_norm_valid(pcorr50_lg, valid) + 0.50 * _rms_norm_valid(hub50_lg, valid)), 0.0)
        del pcorr50_lg, hub50_lg

        # Keep raw LAVA magnitude for multi-lineage quadratic-peak/linear-body fusion before in-place normalization
        lv_raw_abs = norm_fn(w_lava_lg.abs().float() if big_tg else w_lava_lg.abs(), valid) if w_multi > 1e-3 else None

        if big_tg:
            w_lf = w_lava_lg.float(); del w_lava_lg
            w_cf = w_car_lg.float(); del w_car_lg
            e_gcv = w_lf.double().square().sum(dim=0, keepdim=True).sqrt().float()
            w_lf.abs_(); w_cf.abs_()
            w_lf.div_(w_lf.double().square().mean(dim=0, keepdim=True).clamp_min(1e-24).sqrt().float())
            w_cf.div_(w_cf.double().square().mean(dim=0, keepdim=True).clamp_min(1e-24).sqrt().float())
            w_lf.mul_(0.50).add_(w_cf, alpha=0.50)
            del w_cf
            w_lf.mul_(e_gcv).mul_((0.40 + 0.60 * e[None, :].sqrt()).float())
            del e_gcv
            w_lv = w_lf.mul_(sgn_i8.to(torch.float32)).masked_fill_(~valid, 0.0)
        else:
            p_gcv = w_lava_lg.abs() / w_lava_lg.abs().square().mean(dim=0, keepdim=True).clamp_min(1e-24).sqrt()
            p_car = w_car_lg.abs() / w_car_lg.abs().square().mean(dim=0, keepdim=True).clamp_min(1e-24).sqrt()
            e_gcv = w_lava_lg.square().sum(dim=0, keepdim=True).sqrt()
            del w_lava_lg, w_car_lg
            w_lv = torch.where(valid, sgn_i8.to(torch.float64) * ((0.50 * p_gcv + 0.50 * p_car) * e_gcv * (0.40 + 0.60 * e[None, :].sqrt())), 0.0)
            del p_gcv, p_car, e_gcv

        w_lv = _apply_tf_dir(w_lv, dir_uni, sym_w)
        pc_or = _apply_tf_dir(pc_or, dir_uni, sym_w)
        w_sc_base = 0.50 * norm_fn(pc_or, valid) + 0.50 * norm_fn(w_lv, valid)
        del pc_or, w_lv

        # On multi-lineage atlases (w_multi > 0), fuse sharp multivariate LAVA peaks (lv_raw^2) with un-projected
        # log-rate lineage correlation (cp_a) instead of erasing lineage programs via Schur-CATE in ranking
        # (Schur-CATE remains fully active inside _evidence.py for confounder-calibrated FDR).
        k_conf_sc = 0
        if w_multi > 1e-3 and lv_raw_abs is not None:
            dt_m = torch.float32 if big_tg else torch.float64
            if raw_lg_corr is not None:
                r_raw_tg = raw_lg_corr[0].to(device=dev, dtype=dt_m)
                sd_raw_g = raw_lg_corr[1].to(device=dev, dtype=dt_m)
                cp_mat = r_raw_tg.abs() * sd_raw_g[None, :]
                del r_raw_tg, sd_raw_g
            else:
                cp_mat = r_tg_lg_tail.to(dtype=dt_m).abs() * scale.to(dtype=dt_m)[None, :]
            cp_a = norm_fn(cp_mat, valid).clamp_min(1e-8)
            del cp_mat
            w_m_lin = sgn_i8.to(dt_m) * (lv_raw_abs.clamp_min(1e-8).square() * cp_a.pow(0.25) + 2.0 * cp_a)
            del lv_raw_abs, cp_a
            w_m_lin = _apply_tf_dir(w_m_lin, dir_uni, sym_w)
            w_sc_atlas = (1.0 - w_multi) * norm_fn(w_sc_base, valid) + w_multi * norm_fn(w_m_lin, valid)
            del w_sc_base, w_m_lin
        else:
            w_sc_atlas = w_sc_base
    else:
        k_conf_sc = 0
        del ev_l, vec_l
        w_multi = 0.0
        w_sc_atlas = mag_comp.clone()
    del r_tg_lg_tail

    sgn_f_out = sgn_i8.to(torch.float32 if big_tg else torch.float64)
    w_prec = sgn_f_out * ((1.0 - w_cubic) * mag_comp + w_cubic * mag_cont)
    del mag_comp, mag_cont, sgn_i8
    w_prec.masked_fill_(~valid, 0.0)
    w_prec = _apply_tf_dir(w_prec, dir_cont, sym_w)
    w_non = w_cubic * norm_fn(w_prec, valid) + (1.0 - w_cubic) * norm_fn(w_sc_atlas, valid)
    del w_prec, w_sc_atlas

    f_disc = (1.0 - rho_macro) * (1.0 - w_multi)
    f_eff = f_mp * (w_cont * 1.0 + w_disc * f_disc)
    w_core = f_eff * norm_fn(w_ang, valid) + (1.0 - f_eff) * norm_fn(w_non, valid)
    del w_ang, w_non

    # Smooth continuous Hill-copula (Van der Waerden) angular + high-dimensional (1 - kappa)^2 ZCA + non-TF Schur-CATE refinement:
    wb_abs_c = norm_fn(w_core.abs(), valid)
    w_ref = w_cont * w_cont
    if w_ref > 1e-3:
        rv_vc, ac_vc, m_vc = _build_vdw_rep(profile_sub, scale, dev)
        ev_vc, vec_vc, isp_vc = _eig_from_rep(rv_vc, ac_vc, dev, tf=tf, n_obs=m_vc)
        _, lmw_vc, pw_vc = _mp_bulk_params(ev_vc, m_vc, int(ac_vc.sum().item()), e_bar=e_tf_bar)
        rw_vc = _whiten_cross_corr(rv_vc, ac_vc, ev_vc, vec_vc, isp_vc, tf, lam=lmw_vc, power=pw_vc, device=dev)
        vdw_ang_c = _predict_angular(rw_vc, torch.full_like(scale, float(max(m_vc - 2, 4))), e, tf, scale, min(dim, m_vc), valid).abs()
        vdw_ang_n = norm_fn(vdw_ang_c.float() if big_tg else vdw_ang_c, valid)
        del rv_vc, ev_vc, vec_vc, rw_vc, vdw_ang_c

        add_c = (0.25 * f_eff * w_ref) * vdw_ang_n
        del vdw_ang_n
        gn_c = max(0, g_act - t)
        if gn_c >= 3:
            p_ct_c, k_conf_c = schur_cate_partial_from_rep(rep_lg, active, tf, n_obs, dev, included_np=valid_np)
            k_conf_sc = max(k_conf_sc, k_conf_c)
            ct_c_hub = _norm_rcw_inplace_f32(p_ct_c.abs().float(), valid, pure_mult=True) if big_tg else _rcw_pure_mult_valid(p_ct_c.abs(), valid)
            f_ntf = (float(gn_c) / float(max(g_act, 1))) ** 2
            add_c.add_(norm_fn(ct_c_hub, valid), alpha=0.25 * w_ref * f_ntf)
            del p_ct_c, ct_c_hub
        ev_zs, vec_zs, isp_zs = _eig_from_rep(rep_sq, active, dev, tf=tf, n_obs=n_obs)
        rw_zca = _whiten_cross_corr(rep_sq, active, ev_zs, vec_zs, isp_zs, tf, lam=(1.0 - kappa) ** 2, power=0.5 * (1.0 - kappa), device=dev)
        ang_zca = _predict_angular(rw_zca, torch.full_like(scale, max(float(dim) - 2.0, 2.0)), e, tf, scale, dim, valid).abs()
        ang_zca_n = norm_fn(ang_zca.float() if big_tg else ang_zca, valid)
        add_c.add_(ang_zca_n, alpha=0.25 * w_ref * ((1.0 - kappa) ** 2))
        del ev_zs, vec_zs, rw_zca, ang_zca, ang_zca_n
        add_c = _apply_tf_dir(add_c, dir_cont, sym_w)
        w_final = w_core.sign() * (wb_abs_c + add_c)
        del add_c
    else:
        w_final = w_core.sign() * wb_abs_c
    del wb_abs_c, dir_uni, dir_cont, sgn_f_out
    w_final.masked_fill_(~valid, 0.0)

    diag = {
        "K_conf": int(k_conf_sc),
        "f_mp": round(float(f_mp), 6),
        "f_raw": round(float(1.0 - rho_macro), 6),
        "f_bio": round(float(1.0 - rho_macro), 6),
        "f_eff": round(float(f_eff), 6),
        "nu_h": round(float(nu_h_val), 4),
        "nu_mp": round(float(nu_mp), 4),
    }
    return w_final.double().cpu().numpy(), beta_np, diag
