#!/usr/bin/env python3
"""
Clean Python/ctypes interface to libpermscan_core.so plus exact implementations
of all 5 multiplicity-control methods and Knijnenburg (2009) GPD tail fitting.
"""

from __future__ import annotations

import ctypes
import math
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
from scipy import stats

LIB_PATH = Path(__file__).resolve().parent / "libpermscan_core.so"

GPD_P_MIN = 1e-15
GPD_XI_EPS = 1e-8
GPD_SPLICE_THETA = 0.85


def _load_lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(LIB_PATH))
    u8_ptr = np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")
    i32_ptr = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    f64_ptr = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")

    lib.estimate_moments.argtypes = [
        ctypes.c_int32, f64_ptr, u8_ptr, u8_ptr, u8_ptr, u8_ptr, u8_ptr,
        ctypes.c_int32, ctypes.c_uint64, ctypes.c_int32, f64_ptr, f64_ptr,
    ]
    lib.estimate_moments.restype = ctypes.c_int

    lib.score_observed_windows.argtypes = [
        ctypes.c_int32, i32_ptr, i32_ptr, i32_ptr,
        f64_ptr, u8_ptr, u8_ptr, u8_ptr, u8_ptr, u8_ptr,
        ctypes.c_int32, f64_ptr, f64_ptr,
        i32_ptr, u8_ptr, u8_ptr, u8_ptr, f64_ptr, f64_ptr, u8_ptr,
    ]
    lib.score_observed_windows.restype = ctypes.c_int32

    lib.run_genepool_permutations.argtypes = [
        ctypes.c_int32, f64_ptr, u8_ptr, u8_ptr, u8_ptr, u8_ptr, u8_ptr,
        ctypes.c_int32, i32_ptr, u8_ptr, f64_ptr, f64_ptr, f64_ptr, u8_ptr,
        ctypes.c_int32, ctypes.c_uint64,
        f64_ptr, i32_ptr, f64_ptr, ctypes.c_int32, ctypes.c_int32,
    ]
    lib.run_genepool_permutations.restype = ctypes.c_int

    lib.run_circular_shift_permutations.argtypes = [
        ctypes.c_int32, i32_ptr, f64_ptr, u8_ptr, u8_ptr, u8_ptr, u8_ptr, u8_ptr,
        ctypes.c_int32, i32_ptr, u8_ptr, f64_ptr, f64_ptr, f64_ptr, u8_ptr,
        ctypes.c_int32, ctypes.c_uint64,
        f64_ptr, i32_ptr,
    ]
    lib.run_circular_shift_permutations.restype = ctypes.c_int

    lib.run_block_permutations.argtypes = [
        ctypes.c_int32, i32_ptr, f64_ptr, u8_ptr, u8_ptr, u8_ptr, u8_ptr, u8_ptr,
        ctypes.c_int32, i32_ptr, u8_ptr, f64_ptr, f64_ptr, f64_ptr, u8_ptr,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_uint64,
        f64_ptr, i32_ptr,
    ]
    lib.run_block_permutations.restype = ctypes.c_int
    return lib


LIB = _load_lib()


def benjamini_hochberg(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=np.float64)
    m = int(p.size)
    if m == 0:
        return p.copy()
    order = np.argsort(p, kind="mergesort")
    ranked = p[order]
    ranks = np.arange(1, m + 1, dtype=np.float64)
    q_sorted = np.minimum.accumulate((ranked * m / ranks)[::-1])[::-1]
    q_sorted = np.clip(q_sorted, 0.0, 1.0)
    q = np.empty(m, dtype=np.float64)
    q[order] = q_sorted
    return q


def benjamini_yekutieli(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=np.float64)
    m = int(p.size)
    if m == 0:
        return p.copy()
    c_m = float(np.sum(1.0 / np.arange(1, m + 1, dtype=np.float64)))
    order = np.argsort(p, kind="mergesort")
    ranked = p[order]
    ranks = np.arange(1, m + 1, dtype=np.float64)
    q_sorted = np.minimum.accumulate((ranked * (m * c_m) / ranks)[::-1])[::-1]
    q_sorted = np.clip(q_sorted, 0.0, 1.0)
    q = np.empty(m, dtype=np.float64)
    q[order] = q_sorted
    return q


def gpd_pvalue_c1(
    z_obs,
    t_thresh: float,
    sigma: float,
    xi: float,
    n_exc: int,
    n_null: int,
    theta: float = GPD_SPLICE_THETA,
):
    """
    Evaluate Eq (3): C^1 tangent-exponentially spliced GPD tail p-value.
    Matches log-survival value and hazard slope at y_c = -theta * sigma / xi
    when xi < -GPD_XI_EPS, eliminating bounded-endpoint non-monotonic jumps.
    """
    z_arr = np.asarray(z_obs, dtype=np.float64)
    is_scalar = z_arr.ndim == 0
    z = np.atleast_1d(z_arr)

    if n_null <= 0 or n_exc <= 0 or sigma <= 0.0:
        out = np.ones_like(z, dtype=np.float64)
        return float(out[0]) if is_scalar else out

    if not (0.0 < theta < 1.0):
        theta = GPD_SPLICE_THETA

    p0 = float(n_exc) / float(n_null)
    log_p0 = math.log(p0)
    log_p_min = math.log(GPD_P_MIN)
    y = z - float(t_thresh)
    log_p = np.full_like(z, log_p0, dtype=np.float64)

    pos = y > 0.0
    if np.any(pos):
        yp = y[pos]
        if abs(xi) <= GPD_XI_EPS:
            log_s = -yp / sigma
        elif xi > 0.0:
            log_s = -(1.0 / xi) * np.log1p((xi * yp) / sigma)
        else:
            y_c = -theta * sigma / xi
            one_m_theta = 1.0 - theta
            log_s_yc = -(1.0 / xi) * math.log(one_m_theta)
            sigma_c = sigma * one_m_theta
            log_s = np.empty_like(yp)
            m_left = yp <= y_c
            if np.any(m_left):
                log_s[m_left] = -(1.0 / xi) * np.log1p((xi * yp[m_left]) / sigma)
            if np.any(~m_left):
                log_s[~m_left] = log_s_yc - (yp[~m_left] - y_c) / sigma_c
        log_p[pos] = log_p0 + log_s

    out = np.clip(np.exp(np.maximum(log_p, log_p_min)), GPD_P_MIN, 1.0)
    out[y <= 0.0] = float(np.clip(p0, GPD_P_MIN, 1.0))
    return float(out[0]) if is_scalar else out


def gpd_quantile_c1(
    u_surv,
    sigma: float,
    xi: float,
    theta: float = GPD_SPLICE_THETA,
) -> np.ndarray:
    """
    Evaluate exact inverse quantile Q_{C1}(u_surv) matching gpd_pvalue_c1 for
    SURVIVAL probability u_surv in (0, 1] (i.e., 1 - CDF_prob) in quantile-RMSE fits.
    """
    u_arr = np.asarray(u_surv, dtype=np.float64)
    is_scalar = u_arr.ndim == 0
    u = np.clip(np.atleast_1d(u_arr), GPD_P_MIN, 1.0)
    if sigma <= 0.0:
        out = np.zeros_like(u, dtype=np.float64)
        return float(out[0]) if is_scalar else out
    if not (0.0 < theta < 1.0):
        theta = GPD_SPLICE_THETA

    log_u = np.log(u)
    if abs(xi) <= GPD_XI_EPS:
        out = -sigma * log_u
    elif xi > 0.0:
        out = (sigma / xi) * (np.exp(-xi * log_u) - 1.0)
    else:
        one_m_theta = 1.0 - theta
        log_u_c = -(1.0 / xi) * math.log(one_m_theta)
        out = np.empty_like(u)
        m_left = log_u >= log_u_c
        if np.any(m_left):
            out[m_left] = (sigma / xi) * (np.exp(-xi * log_u[m_left]) - 1.0)
        if np.any(~m_left):
            y_c = -theta * sigma / xi
            sigma_c = sigma * one_m_theta
            out[~m_left] = y_c + sigma_c * (log_u_c - log_u[~m_left])
    return float(out[0]) if is_scalar else out


def knijnenburg_gpd_pvalues(
    z_obs: np.ndarray,
    is_zero: np.ndarray,
    marg_exceed: np.ndarray,
    b_perm: int,
    marg_z_sample: np.ndarray,
    min_exceed_emp: int = 10,
    theta: float = GPD_SPLICE_THETA,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Quantile-RMSE-regularized pooled Generalized Pareto tail approximation adapted
    from Knijnenburg et al. (2009) with C^1 tangent-exponential tail splicing.
    Uses empirical Phipson-Smyth p-values when exceedances >= min_exceed_emp, and fits
    GPD on positive pooled null exceedances (evaluating Q_{C1}(1 - probs) for quantile RMSE).
    """
    p_emp = np.where(
        is_zero.astype(bool),
        1.0,
        (marg_exceed.astype(np.float64) + 1.0) / float(b_perm + 1),
    )
    valid_null = marg_z_sample[marg_z_sample > -500.0]
    n_null = int(valid_null.size)
    pos_null = np.sort(valid_null[valid_null > -50.0])
    n_pos = int(pos_null.size)
    if n_null < 500 or n_pos < 200:
        return p_emp, {"gpd_used": 0.0, "n_exc": 0.0, "q_rmse": 9.9, "thresh": 0.0, "nonmono_jumps": 0.0}

    need_tail = (~is_zero.astype(bool)) & (marg_exceed < min_exceed_emp)
    if not np.any(need_tail):
        return p_emp, {"gpd_used": 0.0, "n_exc": 0.0, "q_rmse": 0.0, "thresh": float(pos_null[-1]), "nonmono_jumps": 0.0}

    best = None
    for frac in (0.02, 0.015, 0.01, 0.005):
        n_exc_raw = max(120, min(3000, int(n_pos * frac)))
        if n_exc_raw >= n_pos - 10:
            continue
        thresh = float(0.5 * (pos_null[-n_exc_raw] + pos_null[-n_exc_raw - 1]))
        exc = pos_null[-n_exc_raw:] - thresh
        exc_pos = exc[exc > 0.0]
        if exc_pos.size < 60 or float(np.std(exc_pos)) < 1e-8:
            continue
        try:
            c, _, scale = stats.genpareto.fit(exc_pos, floc=0.0)
            if scale <= 1e-8 or c < -0.45 or c > 0.6:
                continue
            probs = (np.arange(1, exc_pos.size + 1) - 0.5) / (exc_pos.size + 1.0)
            u_surv = 1.0 - probs
            fit_q = gpd_quantile_c1(u_surv, float(scale), float(c), theta=theta)
            q_rmse = float(np.sqrt(np.mean((exc_pos - fit_q) ** 2)))
            cand_tuple = (q_rmse, float(c), float(scale), thresh, int(exc_pos.size))
            if best is None or q_rmse < best[0]:
                best = cand_tuple
        except Exception:
            continue

    p_out = p_emp.copy()
    if best is not None and best[0] < 0.25:
        q_rmse, best_c, best_scale, best_thresh, best_nexc = best
        idx_cands = np.flatnonzero(need_tail & (z_obs > best_thresh))
        n_jumps = 0
        if idx_cands.size > 0:
            p_gpd = gpd_pvalue_c1(
                z_obs[idx_cands],
                best_thresh,
                best_scale,
                best_c,
                best_nexc,
                n_null,
                theta=theta,
            )
            p_out[idx_cands] = p_gpd
            if idx_cands.size > 1:
                order = np.argsort(z_obs[idx_cands], kind="mergesort")
                z_s = z_obs[idx_cands][order]
                p_s = p_gpd[order]
                strict_inc = np.diff(z_s) > 1e-12
                n_jumps = int(np.sum(strict_inc & (np.diff(p_s) > 1e-15)))
        return p_out, {
            "gpd_used": 1.0,
            "n_exc": float(best_nexc),
            "q_rmse": float(q_rmse),
            "xi": float(best_c),
            "sigma": float(best_scale),
            "thresh": float(best_thresh),
            "nonmono_jumps": float(n_jumps),
        }

    return p_emp, {"gpd_used": 0.0, "n_exc": 0.0, "q_rmse": float(best[0]) if best else 9.9, "thresh": 0.0, "nonmono_jumps": 0.0}


def scan_and_permute_genome(
    contig_id: np.ndarray,
    start_bp: np.ndarray,
    end_bp: np.ndarray,
    gene_score: np.ndarray,
    is_tail: np.ndarray,
    is_reg: np.ndarray,
    is_eff: np.ndarray,
    is_te: np.ndarray,
    is_anc: np.ndarray,
    b_base: int = 10_000,
    seed: int = 42,
    run_circular: bool = False,
    run_block: bool = False,
    block_size: int = 3,
    adaptive_cap: int = 0,
    alpha: float = 0.05,
) -> Dict[str, object]:
    """Run moment estimation, observed scan, gene-pool permutations, optional adaptive escalation, circular shift & block perm."""
    arrays = [contig_id, start_bp, end_bp, gene_score, is_tail, is_reg, is_eff, is_te, is_anc]
    if any(np.asarray(a).ndim != 1 for a in arrays):
        raise ValueError("All genome feature arrays must be 1-D")
    n = int(np.asarray(gene_score).shape[0])
    if n < 12 or any(int(np.asarray(a).shape[0]) != n for a in arrays):
        raise ValueError(f"Mismatched or too-short feature array lengths (expected uniform n >= 12, got n={n})")
    cid = np.ascontiguousarray(contig_id, dtype=np.int32)
    st = np.ascontiguousarray(start_bp, dtype=np.int32)
    en = np.ascontiguousarray(end_bp, dtype=np.int32)
    sc = np.ascontiguousarray(gene_score, dtype=np.float64)
    tl = np.ascontiguousarray(is_tail, dtype=np.uint8)
    rg = np.ascontiguousarray(is_reg, dtype=np.uint8)
    ef = np.ascontiguousarray(is_eff, dtype=np.uint8)
    te = np.ascontiguousarray(is_te, dtype=np.uint8)
    an = np.ascontiguousarray(is_anc, dtype=np.uint8)

    mu = np.zeros(8, dtype=np.float64)
    sd = np.zeros(8, dtype=np.float64)
    rc = LIB.estimate_moments(n, sc, tl, rg, ef, te, an, 10_000, int(seed), 1, mu, sd)
    if rc != 0:
        raise RuntimeError(f"estimate_moments failed rc={rc} n={n}")

    cap_w = n // 2 + 4
    w_start_idx = np.zeros(cap_w, dtype=np.int32)
    w_valid_mask = np.zeros(cap_w, dtype=np.uint8)
    w_is_anc = np.zeros(cap_w, dtype=np.uint8)
    w_is_zero = np.zeros(cap_w, dtype=np.uint8)
    z_obs = np.zeros(cap_w, dtype=np.float64)
    best_t = np.zeros(cap_w, dtype=np.float64)
    best_L = np.zeros(cap_w, dtype=np.uint8)

    m = int(
        LIB.score_observed_windows(
            n, cid, st, en, sc, tl, rg, ef, te, an, 55_000, mu, sd,
            w_start_idx, w_valid_mask, w_is_anc, w_is_zero, z_obs, best_t, best_L,
        )
    )
    if m <= 0:
        raise RuntimeError(f"score_observed_windows m={m} n={n}")

    w_start_idx = np.ascontiguousarray(w_start_idx[:m])
    w_valid_mask = np.ascontiguousarray(w_valid_mask[:m])
    w_is_anc = np.ascontiguousarray(w_is_anc[:m])
    w_is_zero = np.ascontiguousarray(w_is_zero[:m])
    z_obs = np.ascontiguousarray(z_obs[:m])
    best_t = np.ascontiguousarray(best_t[:m])
    best_L = np.ascontiguousarray(best_L[:m])

    # Run base B = 10,000 gene-pool permutations
    max_marg_samples = 240_000
    stride_w = max(1, (b_base * m) // max_marg_samples)
    z_max_base = np.zeros(b_base, dtype=np.float64)
    marg_exc_base = np.zeros(m, dtype=np.int32)
    marg_sample = np.full(max_marg_samples, -999.0, dtype=np.float64)

    rc = LIB.run_genepool_permutations(
        n, sc, tl, rg, ef, te, an,
        m, w_start_idx, w_valid_mask, mu, sd, z_obs, w_is_zero,
        b_base, int(seed) + 1000,
        z_max_base, marg_exc_base, marg_sample, stride_w, max_marg_samples,
    )
    if rc != 0:
        raise RuntimeError(f"run_genepool_permutations failed rc={rc}")

    # Optional adaptive escalation up to adaptive_cap when resolution dead-zone blocks top candidates
    b_adapt = b_base
    z_max_adapt = z_max_base
    marg_exc_adapt = marg_exc_base

    if adaptive_cap > b_base:
        z_sorted_base = np.sort(z_max_base)
        k_maxz_base = np.where(
            w_is_zero.astype(bool),
            b_base,
            b_base - np.searchsorted(z_sorted_base, z_obs - 1e-12, side="left"),
        )
        p_maxz_base = (k_maxz_base + 1.0) / float(b_base + 1)
        q_m1 = benjamini_hochberg(p_maxz_base)

        # Count top zero-exceedance or strong positive candidates blocked by resolution ceiling
        n_blocked_top = int(np.sum((~w_is_zero.astype(bool)) & (k_maxz_base == 0) & (q_m1 > alpha)))
        if n_blocked_top > 0:
            # Required B = ceil(M / (alpha * j)) - 1 for top candidate cluster rank j
            j_est = max(1, n_blocked_top)
            b_target = min(adaptive_cap, max(b_base, int(np.ceil(m / (alpha * j_est)))))
            if b_target > b_base:
                extra = b_target - b_base
                z_max_extra = np.zeros(extra, dtype=np.float64)
                marg_exc_extra = np.zeros(m, dtype=np.int32)
                dummy_sample = np.full(1024, -999.0, dtype=np.float64)
                rc2 = LIB.run_genepool_permutations(
                    n, sc, tl, rg, ef, te, an,
                    m, w_start_idx, w_valid_mask, mu, sd, z_obs, w_is_zero,
                    extra, int(seed) + 5_000_000,
                    z_max_extra, marg_exc_extra, dummy_sample, max(1, m), 1024,
                )
                if rc2 != 0:
                    raise RuntimeError(f"adaptive escalation failed rc={rc2}")
                b_adapt = b_target
                z_max_adapt = np.concatenate([z_max_base, z_max_extra])
                marg_exc_adapt = marg_exc_base + marg_exc_extra

    z_max_circ: Optional[np.ndarray] = None
    marg_exc_circ: Optional[np.ndarray] = None
    if run_circular:
        z_max_circ = np.zeros(b_base, dtype=np.float64)
        marg_exc_circ = np.zeros(m, dtype=np.int32)
        rc3 = LIB.run_circular_shift_permutations(
            n, cid, sc, tl, rg, ef, te, an,
            m, w_start_idx, w_valid_mask, mu, sd, z_obs, w_is_zero,
            b_base, int(seed) + 9_000_000,
            z_max_circ, marg_exc_circ,
        )
        if rc3 != 0:
            raise RuntimeError(f"run_circular_shift_permutations failed rc={rc3}")

    z_max_blk: Optional[np.ndarray] = None
    marg_exc_blk: Optional[np.ndarray] = None
    if run_block:
        z_max_blk = np.zeros(b_base, dtype=np.float64)
        marg_exc_blk = np.zeros(m, dtype=np.int32)
        rc4 = LIB.run_block_permutations(
            n, cid, sc, tl, rg, ef, te, an,
            m, w_start_idx, w_valid_mask, mu, sd, z_obs, w_is_zero,
            b_base, int(block_size), int(seed) + 13_000_000,
            z_max_blk, marg_exc_blk,
        )
        if rc4 != 0:
            raise RuntimeError(f"run_block_permutations failed rc={rc4}")

    return {
        "n_genes": n,
        "M": m,
        "mu": mu,
        "sd": sd,
        "w_start_idx": w_start_idx,
        "w_valid_mask": w_valid_mask,
        "w_is_anc": w_is_anc,
        "w_is_zero": w_is_zero,
        "z_obs": z_obs,
        "best_t": best_t,
        "best_L": best_L,
        "b_base": b_base,
        "z_max_base": z_max_base,
        "marg_exc_base": marg_exc_base,
        "marg_sample": marg_sample,
        "b_adapt": b_adapt,
        "z_max_adapt": z_max_adapt,
        "marg_exc_adapt": marg_exc_adapt,
        "z_max_circ": z_max_circ,
        "marg_exc_circ": marg_exc_circ,
        "z_max_blk": z_max_blk,
        "marg_exc_blk": marg_exc_blk,
    }


def evaluate_5_methods(scan_res: Dict[str, object], alpha: float = 0.05) -> Dict[str, object]:
    """Compute exact decisions for all 5 multiplicity-control methods + selective-inference trap."""
    m = int(scan_res["M"])
    z_obs = scan_res["z_obs"]
    is_zero = scan_res["w_is_zero"].astype(bool)
    b_base = int(scan_res["b_base"])
    b_adapt = int(scan_res["b_adapt"])

    # M1: Naive maxT + Full BH @ B=10,000
    z_sb = np.sort(scan_res["z_max_base"])
    k_m1 = np.where(is_zero, b_base, b_base - np.searchsorted(z_sb, z_obs - 1e-12, side="left"))
    p_m1 = (k_m1 + 1.0) / float(b_base + 1)
    q_m1 = benjamini_hochberg(p_m1)
    det_m1 = (~is_zero) & (q_m1 <= alpha)

    # M2: Adaptive maxT + Full BH @ B <= adaptive_cap
    z_sa = np.sort(scan_res["z_max_adapt"])
    k_m2 = np.where(is_zero, b_adapt, b_adapt - np.searchsorted(z_sa, z_obs - 1e-12, side="left"))
    p_m2 = (k_m2 + 1.0) / float(b_adapt + 1)
    q_m2 = benjamini_hochberg(p_m2)
    det_m2 = (~is_zero) & (q_m2 <= alpha)

    # M3: Pure Westfall-Young maxT (valid strong FWER <= alpha, no BH multiplication)
    det_m3 = (~is_zero) & (p_m1 <= alpha)

    # M4: Marginal per-window permutation p_w + BH and BY
    p_marg = np.where(is_zero, 1.0, (scan_res["marg_exc_base"].astype(np.float64) + 1.0) / float(b_base + 1))
    q_m4_bh = benjamini_hochberg(p_marg)
    q_m4_by = benjamini_yekutieli(p_marg)
    det_m4_bh = (~is_zero) & (q_m4_bh <= alpha)
    det_m4_by = (~is_zero) & (q_m4_by <= alpha)

    # M5: Knijnenburg (2009) GPD Tail Approximation + BH and BY
    p_gpd, gpd_meta = knijnenburg_gpd_pvalues(
        z_obs=z_obs,
        is_zero=is_zero,
        marg_exceed=scan_res["marg_exc_base"],
        b_perm=b_base,
        marg_z_sample=scan_res["marg_sample"],
    )
    q_m5_bh = benjamini_hochberg(p_gpd)
    q_m5_by = benjamini_yekutieli(p_gpd)
    det_m5_bh = (~is_zero) & (q_m5_bh <= alpha)
    det_m5_by = (~is_zero) & (q_m5_by <= alpha)

    # Bourgon Selective Inference Trap: post-filter BH using M_pos = count(~is_zero) denominator
    pos_idx = np.flatnonzero(~is_zero)
    det_sel_bh = np.zeros(m, dtype=bool)
    det_sel_wy = np.zeros(m, dtype=bool)
    if pos_idx.size > 0:
        q_sel_bh = benjamini_hochberg(p_marg[pos_idx])
        det_sel_bh[pos_idx] = q_sel_bh <= alpha
        q_sel_wy = benjamini_hochberg(p_m1[pos_idx])
        det_sel_wy[pos_idx] = q_sel_wy <= alpha

    out = {
        "M": m,
        "M_pos": int(pos_idx.size),
        "b_adapt": b_adapt,
        "det_m1": det_m1,
        "det_m2": det_m2,
        "det_m3": det_m3,
        "det_m4_bh": det_m4_bh,
        "det_m4_by": det_m4_by,
        "det_m5_bh": det_m5_bh,
        "det_m5_by": det_m5_by,
        "det_sel_bh": det_sel_bh,
        "det_sel_wy": det_sel_wy,
        "q_m1": q_m1,
        "q_m2": q_m2,
        "p_m1": p_m1,
        "p_marg": p_marg,
        "q_m4_bh": q_m4_bh,
        "q_m4_by": q_m4_by,
        "p_gpd": p_gpd,
        "q_m5_bh": q_m5_bh,
        "q_m5_by": q_m5_by,
        "gpd_meta": gpd_meta,
    }

    if scan_res.get("z_max_circ") is not None:
        z_sc = np.sort(scan_res["z_max_circ"])
        k_circ_wy = np.where(is_zero, b_base, b_base - np.searchsorted(z_sc, z_obs - 1e-12, side="left"))
        p_circ_wy = (k_circ_wy + 1.0) / float(b_base + 1)
        p_circ_marg = np.where(
            is_zero,
            1.0,
            (scan_res["marg_exc_circ"].astype(np.float64) + 1.0) / float(b_base + 1),
        )
        out["det_circ_wy"] = (~is_zero) & (p_circ_wy <= alpha)
        out["det_circ_marg_by"] = (~is_zero) & (benjamini_yekutieli(p_circ_marg) <= alpha)
        out["det_circ_marg_bh"] = (~is_zero) & (benjamini_hochberg(p_circ_marg) <= alpha)
    if scan_res.get("z_max_blk") is not None:
        z_sbk = np.sort(scan_res["z_max_blk"])
        k_blk_wy = np.where(is_zero, b_base, b_base - np.searchsorted(z_sbk, z_obs - 1e-12, side="left"))
        p_blk_wy = (k_blk_wy + 1.0) / float(b_base + 1)
        p_blk_marg = np.where(
            is_zero,
            1.0,
            (scan_res["marg_exc_blk"].astype(np.float64) + 1.0) / float(b_base + 1),
        )
        out["det_blk_wy"] = (~is_zero) & (p_blk_wy <= alpha)
        out["det_blk_marg_by"] = (~is_zero) & (benjamini_yekutieli(p_blk_marg) <= alpha)
        out["det_blk_marg_bh"] = (~is_zero) & (benjamini_hochberg(p_blk_marg) <= alpha)
    return out


def run_valid_adaptive_marginal(
    gene_score: np.ndarray,
    is_tail: np.ndarray,
    is_reg: np.ndarray,
    is_eff: np.ndarray,
    is_te: np.ndarray,
    is_anc: np.ndarray,
    scan_res: Dict[str, object],
    alpha: float = 0.05,
    screen_k: int = 20,
    b_cap: int = 500_000,
    seed: int = 42,
    run_by: bool = False,
) -> Dict[str, object]:
    """
    Two-stage independent Adaptive Marginal + BH/BY (Regime 3 without maxT chaining).
    Stage 1 screens positive windows via marg_exc_base <= screen_k at b_base.
    Stage 2 executes a FRESH independent permutation batch at predeclared deterministic
    b_target on ONLY the screened subset S (zero optional-stopping bias and zero pooling
    of Stage 1 + Stage 2 counts), setting p_stage2[~S] = 1.0 and applying full-M BH/BY.
    """
    m = int(scan_res["M"])
    n = int(scan_res["n_genes"])
    b_base = int(scan_res["b_base"])
    is_zero = scan_res["w_is_zero"].astype(bool)
    marg_exc_base = np.asarray(scan_res["marg_exc_base"], dtype=np.int32)
    screen_idx = np.flatnonzero((~is_zero) & (marg_exc_base <= screen_k))

    sc = np.ascontiguousarray(gene_score, dtype=np.float64)
    tl = np.ascontiguousarray(is_tail, dtype=np.uint8)
    rg = np.ascontiguousarray(is_reg, dtype=np.uint8)
    ef = np.ascontiguousarray(is_eff, dtype=np.uint8)
    te = np.ascontiguousarray(is_te, dtype=np.uint8)
    an = np.ascontiguousarray(is_anc, dtype=np.uint8)
    mu = np.ascontiguousarray(scan_res["mu"], dtype=np.float64)
    sd = np.ascontiguousarray(scan_res["sd"], dtype=np.float64)
    w_start_all = np.asarray(scan_res["w_start_idx"], dtype=np.int32)
    w_valid_all = np.asarray(scan_res["w_valid_mask"], dtype=np.uint8)
    z_obs_all = np.asarray(scan_res["z_obs"], dtype=np.float64)

    def _run_stage2_subset(b_target: int, stage2_seed: int) -> np.ndarray:
        p_stage2 = np.ones(m, dtype=np.float64)
        if screen_idx.size == 0:
            return p_stage2
        m_sub = int(screen_idx.size)
        sub_ws = np.ascontiguousarray(w_start_all[screen_idx], dtype=np.int32)
        sub_vm = np.ascontiguousarray(w_valid_all[screen_idx], dtype=np.uint8)
        sub_z = np.ascontiguousarray(z_obs_all[screen_idx], dtype=np.float64)
        sub_zero = np.zeros(m_sub, dtype=np.uint8)
        sub_zmax = np.zeros(b_target, dtype=np.float64)
        sub_exc = np.zeros(m_sub, dtype=np.int32)
        dummy_sample = np.full(1024, -999.0, dtype=np.float64)
        rc = LIB.run_genepool_permutations(
            n, sc, tl, rg, ef, te, an,
            m_sub, sub_ws, sub_vm, mu, sd, sub_z, sub_zero,
            int(b_target), int(stage2_seed),
            sub_zmax, sub_exc, dummy_sample, max(1, m_sub), 1024,
        )
        if rc != 0:
            raise RuntimeError(f"run_valid_adaptive_marginal stage 2 failed rc={rc}")
        p_stage2[screen_idx] = (1.0 + sub_exc.astype(np.float64)) / float(b_target + 1)
        return p_stage2

    b_req_bh = int(math.ceil(m / alpha))
    bh_cap_blocked = b_req_bh > b_cap
    b_target_bh = min(b_cap, max(b_base, b_req_bh))
    p_bh = _run_stage2_subset(b_target_bh, int(seed) + 17_000_000)
    q_bh = benjamini_hochberg(p_bh)
    det_bh = (~is_zero) & (q_bh <= alpha)

    h_m = float(np.sum(1.0 / np.arange(1, m + 1, dtype=np.float64)))
    b_req_by = int(math.ceil((m * h_m) / alpha))
    by_cap_blocked = b_req_by > b_cap
    b_target_by = b_req_by
    p_by = np.ones(m, dtype=np.float64)
    q_by = np.ones(m, dtype=np.float64)
    det_by = np.zeros(m, dtype=bool)
    if run_by and not by_cap_blocked:
        b_target_by = max(b_base, b_req_by)
        p_by = _run_stage2_subset(b_target_by, int(seed) + 23_000_000)
        q_by = benjamini_yekutieli(p_by)
        det_by = (~is_zero) & (q_by <= alpha)

    return {
        "n_screened": int(screen_idx.size),
        "screen_idx": screen_idx,
        "b_req_bh": b_req_bh,
        "b_target_bh": b_target_bh,
        "bh_cap_blocked": bh_cap_blocked,
        "p_adap_bh": p_bh,
        "q_adap_bh": q_bh,
        "det_adap_bh": det_bh,
        "b_req_by": b_req_by,
        "b_target_by": b_target_by,
        "by_cap_blocked": by_cap_blocked,
        "p_adap_by": p_by,
        "q_adap_by": q_by,
        "det_adap_by": det_by,
    }
