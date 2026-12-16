#!/usr/bin/env python3
"""
Reproduce Pillar 1 analytical grid and Pillar 2 Markov-autocorrelated synthetic benchmarks
calibrated from empirical role frequencies in Source_Data/manifest_1000g.tsv.
Outputs are written into ./reproduced_results/ so Source_Data/ stays clean.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

from permscan_wrapper import evaluate_5_methods, scan_and_permute_genome

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DATA = REPO_ROOT / "Source_Data"
OUT_DIR = REPO_ROOT / "reproduced_results"


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float, float]:
    if n <= 0:
        return 0.0, 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return p, max(0.0, center - half), min(1.0, center + half)


def compute_empirical_rates_from_manifest() -> Dict[str, float]:
    rows = list(csv.DictReader((SRC_DATA / "manifest_1000g.tsv").open("r", encoding="utf-8"), delimiter="\t"))
    n_tot = float(sum(int(r["n_genes"]) for r in rows))
    med_rho = float(np.median([float(r["lag1_rho1"]) for r in rows]))
    return {
        "p_tail": sum(int(r["n_tail"]) for r in rows) / n_tot,
        "p_reg": sum(int(r["n_reg"]) for r in rows) / n_tot,
        "p_eff": sum(int(r["n_efflux"]) for r in rows) / n_tot,
        "p_te": sum(int(r["n_te"]) for r in rows) / n_tot,
        "p_anc": sum(int(r["n_anchors"]) for r in rows) / n_tot,
        "rho_markov": max(0.10, min(0.45, med_rho)),
    }


def run_pillar1_analytical() -> None:
    m_grid = [500, 1000, 1500, 2000, 2500, 3000, 4000, 5000, 6000, 8000, 10000, 15000, 20000]
    b_grid = [1000, 5000, 10000, 50000, 100000, 250000, 500000, 1000000]
    alpha = 0.05
    rows = []
    for m in m_grid:
        c_m = float(np.sum(1.0 / np.arange(1, m + 1, dtype=np.float64)))
        b_req_bh_j1 = math.ceil(m / alpha) - 1
        b_req_by_j1 = math.ceil((m * c_m) / alpha) - 1
        for b in b_grid:
            p_min = 1.0 / (b + 1)
            j_min_bh = math.ceil(m / (alpha * (b + 1)))
            j_min_by = math.ceil((m * c_m) / (alpha * (b + 1)))
            alpha_eff_j1 = p_min if j_min_bh > 1 else min(alpha, (m * p_min))
            rows.append({
                "M_windows": m,
                "B_perm": b,
                "alpha": alpha,
                "p_min": f"{p_min:.8e}",
                "H_M_harmonic": f"{c_m:.4f}",
                "j_min_BH": j_min_bh,
                "j_min_BY": j_min_by,
                "q_min_BH_j1": f"{min(1.0, m * p_min):.5f}",
                "q_min_BY_j1": f"{min(1.0, m * c_m * p_min):.5f}",
                "B_req_BH_j1": b_req_bh_j1,
                "B_req_BY_j1": b_req_by_j1,
                "j1_blocked_BH": int(j_min_bh > 1),
                "j1_blocked_BY": int(j_min_by > 1),
                "alpha_eff_proxy": f"{alpha_eff_j1:.6e}",
            })
    out_p = OUT_DIR / "pillar1_analytical_grid.tsv"
    with out_p.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    ref_txt = (SRC_DATA / "results" / "pillar1_analytical_grid.tsv").read_text(encoding="utf-8")
    assert out_p.read_text(encoding="utf-8") == ref_txt, "Pillar 1 grid mismatch vs Source_Data!"
    print(f"Pillar 1 exact match ({len(rows)} rows) -> {out_p}")


def _simulate_markov_genome(rng, n_genes, p_tail, p_reg, p_eff, p_te, p_anc, rho_cluster=0.10, spike_L=0, spike_snr="none"):
    cid = np.zeros(n_genes, dtype=np.int32)
    st = np.arange(n_genes, dtype=np.int32) * 1400
    en = st + 1000

    tl = np.zeros(n_genes, dtype=np.uint8)
    state = int(rng.random() < p_tail)
    p11 = p_tail + rho_cluster * (1.0 - p_tail)
    p01 = p_tail * (1.0 - rho_cluster)
    u = rng.random(n_genes)
    for i in range(n_genes):
        state = int(u[i] < (p11 if state else p01))
        tl[i] = state

    rg = (rng.random(n_genes) < p_reg).astype(np.uint8)
    ef = (rng.random(n_genes) < p_eff).astype(np.uint8)
    te = (rng.random(n_genes) < p_te).astype(np.uint8)
    an = (rng.random(n_genes) < p_anc).astype(np.uint8)

    true_pos = None
    if spike_L > 0:
        s0 = n_genes // 2
        e0 = s0 + spike_L
        te[s0:e0] = 0
        an[s0:e0] = 0
        if spike_snr == "moderate":
            n_t = max(2, min(spike_L - 2, round(0.55 * spike_L)))
            tl[s0:e0] = 0; rg[s0:e0] = 0; ef[s0:e0] = 0
            tl[s0 : s0 + n_t] = 1
            rg[s0 + n_t] = 1
            ef[s0 + n_t + 1] = 1
        elif spike_snr == "strong":
            tl[s0 : e0 - 2] = 1
            rg[e0 - 2] = 1
            ef[e0 - 1] = 1
        true_pos = (s0, e0)

    tl[te == 1] = 0; rg[te == 1] = 0; ef[te == 1] = 0
    sc = (2.0 * tl + 1.3 * rg + 1.0 * ef).astype(np.float64)
    return cid, st, en, sc, tl, rg, ef, te, an, true_pos


def run_pillar2_synthetic(rates: Dict[str, float], quick: bool = False) -> None:
    t0 = time.perf_counter()
    rng = np.random.default_rng(202604)
    g_list = [2000, 4000] if quick else [2000, 4000, 8000, 15000]
    n_null_reps = 4 if quick else 500
    n_alt_reps = 4 if quick else 200
    b_base = 2000 if quick else 10_000
    methods = ["M1", "M2", "M3", "M4_BH", "M4_BY", "M5_BH", "M5_BY", "Sel_BH", "Circ_WY", "Circ_BY", "Blk_WY", "Blk_BY"]
    method_keys = {
        "M1": "det_m1", "M2": "det_m2", "M3": "det_m3",
        "M4_BH": "det_m4_bh", "M4_BY": "det_m4_by",
        "M5_BH": "det_m5_bh", "M5_BY": "det_m5_by",
        "Sel_BH": "det_sel_bh",
        "Circ_WY": "det_circ_wy", "Circ_BY": "det_circ_marg_by",
        "Blk_WY": "det_blk_wy", "Blk_BY": "det_blk_marg_by",
    }

    null_rows = []
    for g_size in g_list:
        fwer_hits = {k: 0 for k in methods}
        total_calls = {k: 0 for k in methods}
        b_adapt_sum = 0
        for rep in range(n_null_reps):
            cid, st, en, sc, tl, rg, ef, te, an, _ = _simulate_markov_genome(
                rng, g_size, rates["p_tail"], rates["p_reg"], rates["p_eff"], rates["p_te"], rates["p_anc"], rho_cluster=rates["rho_markov"]
            )
            res = scan_and_permute_genome(
                cid, st, en, sc, tl, rg, ef, te, an,
                b_base=b_base, seed=10_000 * g_size + rep, run_circular=True, run_block=True, block_size=3,
                adaptive_cap=40_000 if quick else 250_000, alpha=0.05,
            )
            ev = evaluate_5_methods(res, alpha=0.05)
            b_adapt_sum += int(ev["b_adapt"])
            for k in methods:
                n_det = int(np.sum(ev[method_keys[k]]))
                total_calls[k] += n_det
                if n_det > 0:
                    fwer_hits[k] += 1
        for k in methods:
            fwer, lo, hi = wilson_ci(fwer_hits[k], n_null_reps)
            null_rows.append({
                "G_genes": g_size, "n_reps": n_null_reps, "method": k, "fwer_hits": fwer_hits[k],
                "empirical_FWER": f"{fwer:.4f}", "FWER_CI95_low": f"{lo:.4f}", "FWER_CI95_high": f"{hi:.4f}",
                "mean_false_windows": f"{total_calls[k] / n_null_reps:.4f}", "mean_b_adapt": f"{b_adapt_sum / n_null_reps:.1f}",
            })

    out_null = OUT_DIR / "pillar2_synthetic_null_fwer_fdr.tsv"
    with out_null.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(null_rows[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(null_rows)

    power_rows = []
    l_list = (8,) if quick else (5, 8, 12)
    snr_list = ("moderate",) if quick else ("moderate", "strong")
    for g_idx, g_size in enumerate(g_list):
        for l_idx, sp_L in enumerate(l_list):
            for snr_idx, snr in enumerate(snr_list):
                tp_hits = {k: 0 for k in methods}
                fdr_sum = {k: 0.0 for k in methods}
                for rep in range(n_alt_reps):
                    cid, st, en, sc, tl, rg, ef, te, an, (s0, e0) = _simulate_markov_genome(
                        rng, g_size, rates["p_tail"], rates["p_reg"], rates["p_eff"], rates["p_te"], rates["p_anc"],
                        rho_cluster=rates["rho_markov"], spike_L=sp_L, spike_snr=snr,
                    )
                    cell_seed = 1_000_000 + g_idx * 200_000 + l_idx * 40_000 + snr_idx * 10_000 + rep
                    res = scan_and_permute_genome(
                        cid, st, en, sc, tl, rg, ef, te, an,
                        b_base=b_base, seed=cell_seed,
                        run_circular=True, run_block=True, block_size=3,
                        adaptive_cap=40_000 if quick else 250_000, alpha=0.05,
                    )
                    ev = evaluate_5_methods(res, alpha=0.05)
                    w_starts = res["w_start_idx"]
                    w_ends = w_starts + np.maximum(5, res["best_L"].astype(np.int32))
                    is_true_loc = (np.minimum(w_ends, e0) - np.maximum(w_starts, s0)) >= 3
                    for k in methods:
                        det = ev[method_keys[k]]
                        n_det = int(np.sum(det))
                        if np.any(det & is_true_loc):
                            tp_hits[k] += 1
                        if n_det > 0:
                            fp = int(np.sum(det & (~is_true_loc)))
                            fdr_sum[k] += fp / float(n_det)
                for k in methods:
                    pwr, lo, hi = wilson_ci(tp_hits[k], n_alt_reps)
                    power_rows.append({
                        "G_genes": g_size, "spike_L": sp_L, "SNR": snr, "n_reps": n_alt_reps,
                        "method": k, "tp_hits": tp_hits[k], "empirical_power": f"{pwr:.4f}",
                        "power_CI95_low": f"{lo:.4f}", "power_CI95_high": f"{hi:.4f}",
                        "empirical_FDR": f"{fdr_sum[k] / n_alt_reps:.4f}",
                    })

    out_pwr = OUT_DIR / "pillar2_synthetic_power_curves.tsv"
    with out_pwr.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(power_rows[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(power_rows)
    print(f"Pillar 2 saved in {time.perf_counter()-t0:.1f}s (quick={quick}) -> {out_null}, {out_pwr}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="Fast smoke run (G=2k,4k, 4 reps)")
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    run_pillar1_analytical()
    rates = compute_empirical_rates_from_manifest()
    print("Calibrated Markov rates from manifest:", json.dumps(rates))
    run_pillar2_synthetic(rates, quick=args.quick)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
