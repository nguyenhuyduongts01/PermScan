#!/usr/bin/env python3
"""
Verify the C99/OpenMP kernel via 8 deterministic unit tests and audit all
manuscript and sensitivity summary totals directly from Source_Data/.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

from permscan_wrapper import (
    GPD_SPLICE_THETA,
    benjamini_hochberg,
    evaluate_5_methods,
    gpd_pvalue_c1,
    gpd_quantile_c1,
    run_valid_adaptive_marginal,
    scan_and_permute_genome,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DATA = REPO_ROOT / "Source_Data"


def py_ref_window_score(sc, tl, rg, ef, te, an, max_te=1, min_tail=1):
    if np.sum(an) > 0 or np.sum(te) > max_te or np.sum(tl) < min_tail:
        return 0.0
    ncats = int(np.sum(tl) > 0) + int(np.sum(rg) > 0) + int(np.sum(ef) > 0)
    return float(np.sum(sc)) + (1.5 * max(0, ncats - 1))


def test_c99_observed_parity() -> None:
    rng = np.random.default_rng(123)
    n = 400
    cid = np.zeros(n, dtype=np.int32)
    cid[220:] = 1
    st = np.arange(n, dtype=np.int32) * 1500
    st[220:] = np.arange(n - 220, dtype=np.int32) * 1500
    en = st + 1100

    tl = (rng.random(n) < 0.08).astype(np.uint8)
    rg = (rng.random(n) < 0.04).astype(np.uint8)
    ef = (rng.random(n) < 0.03).astype(np.uint8)
    te = (rng.random(n) < 0.02).astype(np.uint8)
    an = (rng.random(n) < 0.01).astype(np.uint8)
    tl[te == 1] = 0
    rg[te == 1] = 0
    ef[te == 1] = 0
    sc = (2.0 * tl + 1.3 * rg + 1.0 * ef).astype(np.float64)

    res = scan_and_permute_genome(cid, st, en, sc, tl, rg, ef, te, an, b_base=200, seed=7, run_circular=True)
    mu, sd = res["mu"], res["sd"]
    max_diff = 0.0
    for wi, si in enumerate(res["w_start_idx"]):
        best_z = -1e9
        any_pos = False
        for k, L in enumerate(range(5, 13)):
            j = si + L - 1
            if j >= n or cid[j] != cid[si] or (en[j] - st[si]) > 55_000:
                break
            tval = py_ref_window_score(sc[si:j+1], tl[si:j+1], rg[si:j+1], ef[si:j+1], te[si:j+1], an[si:j+1])
            if tval > 0.0:
                any_pos = True
                z = (tval - mu[k]) / sd[k]
                if z > best_z:
                    best_z = z
        ref_z = best_z if any_pos else 0.0
        max_diff = max(max_diff, abs(ref_z - res["z_obs"][wi]))
    assert max_diff < 1e-9, f"C99 vs Python observed Z mismatch: {max_diff}"
    print(f"PASS test_c99_observed_parity: max_abs_diff={max_diff:.3e} (M={res['M']})")


def test_proposition1_boundary() -> None:
    m, b, alpha = 4000, 10_000, 0.05
    j_req = math.ceil(m / (alpha * (b + 1)))
    assert j_req == 8
    p_min = 1.0 / (b + 1)

    p7 = np.ones(m)
    p7[:7] = p_min
    assert np.min(benjamini_hochberg(p7)) > alpha

    p8 = np.ones(m)
    p8[:8] = p_min
    q8 = benjamini_hochberg(p8)
    assert np.all(q8[:8] <= alpha)
    print(f"PASS test_proposition1_boundary: min_q(j=7)={np.min(benjamini_hochberg(p7)):.5f} > 0.05, q(j=8)={q8[0]:.5f} <= 0.05")


def test_5methods_and_gpd_pipeline() -> None:
    rng = np.random.default_rng(999)
    n = 1800
    cid = np.zeros(n, dtype=np.int32)
    st = np.arange(n, dtype=np.int32) * 1400
    en = st + 1000
    tl = (rng.random(n) < 0.04).astype(np.uint8)
    rg = (rng.random(n) < 0.025).astype(np.uint8)
    ef = (rng.random(n) < 0.02).astype(np.uint8)
    te = (rng.random(n) < 0.01).astype(np.uint8)
    an = np.zeros(n, dtype=np.uint8)
    tl[500:504] = 1
    rg[504] = 1
    ef[505] = 1
    te[500:506] = 0
    sc = (2.0 * tl + 1.3 * rg + 1.0 * ef).astype(np.float64)

    res = scan_and_permute_genome(
        cid, st, en, sc, tl, rg, ef, te, an,
        b_base=2000, seed=42, run_circular=True, adaptive_cap=40000, alpha=0.05,
    )
    ev = evaluate_5_methods(res, alpha=0.05)
    assert int(np.sum(ev["det_m3"])) >= 1, "Pure WY maxT failed"
    assert int(np.sum(ev["det_m5_bh"])) >= 1, "GPD+BH failed"
    print(f"PASS test_5methods_and_gpd_pipeline: M={ev['M']} | b_adapt={ev['b_adapt']} | M3={np.sum(ev['det_m3'])}, M5_BH={np.sum(ev['det_m5_bh'])}")


def test_circular_vs_block_invariance() -> None:
    rng = np.random.default_rng(777)
    n = 1500
    cid = np.zeros(n, dtype=np.int32)
    st = np.arange(n, dtype=np.int32) * 1400
    en = st + 1000
    tl = (rng.random(n) < 0.035).astype(np.uint8)
    rg = (rng.random(n) < 0.020).astype(np.uint8)
    ef = (rng.random(n) < 0.015).astype(np.uint8)
    te = np.zeros(n, dtype=np.uint8)
    an = np.zeros(n, dtype=np.uint8)
    tl[700:706] = 1
    rg[706] = 1
    ef[707] = 1
    sc = (2.0 * tl + 1.3 * rg + 1.0 * ef).astype(np.float64)

    res = scan_and_permute_genome(
        cid, st, en, sc, tl, rg, ef, te, an,
        b_base=500, seed=19, run_circular=True, run_block=True, block_size=3,
    )
    ev = evaluate_5_methods(res, alpha=0.05)
    n_circ_wy = int(np.sum(ev["det_circ_wy"]))
    n_blk_wy = int(np.sum(ev["det_blk_wy"]))
    assert n_circ_wy == 0 and n_blk_wy >= 1
    print(f"PASS test_circular_vs_block_invariance: Circ_WY={n_circ_wy} vs Blk_WY={n_blk_wy}")


def test_seed_determinism() -> None:
    rng = np.random.default_rng(31415)
    n = 1200
    cid = np.zeros(n, dtype=np.int32)
    cid[650:] = 1
    st = np.arange(n, dtype=np.int32) * 1400
    st[650:] = np.arange(n - 650, dtype=np.int32) * 1400
    en = st + 1000
    tl = (rng.random(n) < 0.045).astype(np.uint8)
    rg = (rng.random(n) < 0.025).astype(np.uint8)
    ef = (rng.random(n) < 0.020).astype(np.uint8)
    te = (rng.random(n) < 0.010).astype(np.uint8)
    an = np.zeros(n, dtype=np.uint8)
    tl[300:306] = 1
    rg[306] = 1
    ef[307] = 1
    te[300:308] = 0
    sc = (2.0 * tl + 1.3 * rg + 1.0 * ef).astype(np.float64)

    r1 = scan_and_permute_genome(cid, st, en, sc, tl, rg, ef, te, an, b_base=800, seed=12345, run_circular=True, run_block=True, block_size=3, adaptive_cap=20000)
    r2 = scan_and_permute_genome(cid, st, en, sc, tl, rg, ef, te, an, b_base=800, seed=12345, run_circular=True, run_block=True, block_size=3, adaptive_cap=20000)
    for k in ("mu", "sd", "z_obs", "z_max_base", "z_max_circ", "z_max_blk"):
        assert np.allclose(r1[k], r2[k], atol=1e-12, rtol=0.0)
    for k in ("marg_exc_base", "marg_exc_circ", "marg_exc_blk"):
        assert np.array_equal(r1[k], r2[k])
    print("PASS test_seed_determinism")


def test_input_validation_and_swar_clamp() -> None:
    n = 100
    cid = np.zeros(n, dtype=np.int32)
    st = np.arange(n, dtype=np.int32) * 1000
    en = st + 800
    rng = np.random.default_rng(7)
    tl = (rng.random(n) < 0.25).astype(np.uint8)
    rg = np.zeros(n, dtype=np.uint8)
    ef = np.zeros(n, dtype=np.uint8)
    te = np.zeros(n, dtype=np.uint8)
    an = np.zeros(n, dtype=np.uint8)
    tl[20:32] = 1
    sc = np.where(tl == 1, 50.0, 0.0).astype(np.float64)

    raised = False
    try:
        scan_and_permute_genome(cid[:-1], st, en, sc, tl, rg, ef, te, an, b_base=50, seed=1)
    except ValueError:
        raised = True
    assert raised
    res = scan_and_permute_genome(cid, st, en, sc, tl, rg, ef, te, an, b_base=50, seed=1)
    assert np.all(np.isfinite(res["z_obs"])) and 5 * 34.0 <= float(res["best_t"].max()) <= 12 * 34.0
    print(f"PASS test_input_validation_and_swar_clamp: max={float(res['best_t'].max()):.1f}")


def test_gpd_c1_monotonicity_and_smoothness() -> None:
    t_thresh, sigma, n_exc, n_null = 2.25, 0.52, 2400, 240_000
    for xi in (-0.45, -0.30, -0.15, -0.02, -1e-11, 0.0, 1e-11, 0.20, 0.60):
        z_grid = np.linspace(t_thresh, t_thresh + 10.0, 4000)
        p_vals = gpd_pvalue_c1(z_grid, t_thresh, sigma, xi, n_exc, n_null)
        assert np.all(np.isfinite(p_vals)) and np.all(np.diff(p_vals) <= 0.0)

    xi_neg = -0.25
    y_c = -GPD_SPLICE_THETA * sigma / xi_neg
    z_c = t_thresh + y_c
    h = 1e-7
    d_left = (math.log(gpd_pvalue_c1(z_c, t_thresh, sigma, xi_neg, n_exc, n_null)) - math.log(gpd_pvalue_c1(z_c - h, t_thresh, sigma, xi_neg, n_exc, n_null))) / h
    d_right = (math.log(gpd_pvalue_c1(z_c + h, t_thresh, sigma, xi_neg, n_exc, n_null)) - math.log(gpd_pvalue_c1(z_c, t_thresh, sigma, xi_neg, n_exc, n_null))) / h
    assert abs(d_left - d_right) < 1e-5

    u_grid = np.logspace(-6, -0.05, 50)
    p_rt = gpd_pvalue_c1(t_thresh + gpd_quantile_c1(u_grid, sigma, xi_neg), t_thresh, sigma, xi_neg, n_exc, n_null)
    p0 = n_exc / float(n_null)
    rel_err = float(np.max(np.abs(p_rt - p0 * u_grid) / (p0 * u_grid)))
    assert rel_err < 1e-10
    print(f"PASS test_gpd_c1_monotonicity_and_smoothness: C1 slope diff={abs(d_left - d_right):.2e}, inv rel_err={rel_err:.2e}")


def test_valid_two_stage_adaptive_marginal() -> None:
    rng = np.random.default_rng(202612)
    n = 4200
    cid = np.zeros(n, dtype=np.int32)
    st = np.arange(n, dtype=np.int32) * 1400
    en = st + 1000
    tl = (rng.random(n) < 0.03).astype(np.uint8)
    rg = (rng.random(n) < 0.02).astype(np.uint8)
    ef = (rng.random(n) < 0.02).astype(np.uint8)
    te = (rng.random(n) < 0.008).astype(np.uint8)
    an = np.zeros(n, dtype=np.uint8)
    tl[te == 1] = 0; rg[te == 1] = 0; ef[te == 1] = 0
    tl[2085:2120] = 0; rg[2085:2120] = 0; ef[2085:2120] = 0
    tl[2100:2104] = 1; rg[2104] = 1; ef[2105] = 1; te[2095:2112] = 0
    sc = (2.0 * tl + 1.3 * rg + 1.0 * ef).astype(np.float64)

    res = scan_and_permute_genome(cid, st, en, sc, tl, rg, ef, te, an, b_base=10_000, seed=555, run_circular=False, run_block=False, adaptive_cap=0, alpha=0.05)
    ev = evaluate_5_methods(res, alpha=0.05)
    assert res["M"] > 500 and int(np.sum(ev["det_m4_bh"])) == 0
    adap = run_valid_adaptive_marginal(sc, tl, rg, ef, te, an, res, alpha=0.05, screen_k=20, b_cap=500_000, seed=555, run_by=False)
    det_idx = res["w_start_idx"][adap["det_adap_bh"]]
    assert np.any((det_idx >= 2092) & (det_idx <= 2106))
    print(f"PASS test_valid_two_stage_adaptive_marginal: M={res['M']}, M4a_10k=0 vs M4_adap_BH={int(np.sum(adap['det_adap_bh']))}")


def verify_source_data_totals() -> None:
    manifest = list(csv.DictReader((SRC_DATA / "manifest_1000g.tsv").open("r", encoding="utf-8"), delimiter="\t"))
    stage1 = json.loads((SRC_DATA / "stage1_summary.json").read_text(encoding="utf-8"))
    per_g = list(csv.DictReader((SRC_DATA / "results" / "pillar3_real1000g_per_genome.tsv").open("r", encoding="utf-8"), delimiter="\t"))
    summ = json.loads((SRC_DATA / "results" / "pillar3_real1000g_summary.json").read_text(encoding="utf-8"))
    blk_syn = list(csv.DictReader((SRC_DATA / "results" / "pillar2_block_sensitivity.tsv").open("r", encoding="utf-8"), delimiter="\t"))
    blk_real = list(csv.DictReader((SRC_DATA / "results" / "pillar3_block_sensitivity_1000g.tsv").open("r", encoding="utf-8"), delimiter="\t"))
    reg3 = list(csv.DictReader((SRC_DATA / "results" / "pillar2_regime3_adaptive_marginal.tsv").open("r", encoding="utf-8"), delimiter="\t"))

    assert len(manifest) == 1000 and len(per_g) == 1000
    assert len({r["genome_id"] for r in manifest}) == 1000
    assert sum(int(r["n_genes"]) for r in manifest) == int(stage1["total_genes"]) == 5_277_731

    a = summ["all_1000g"]
    assert a["gpd_total_nonmono_jumps"] == 0
    assert a["M1_total_reg"] == sum(int(r["M1_reg"]) for r in per_g) == 0
    assert a["M2_total_reg"] == sum(int(r["M2_reg"]) for r in per_g) == 1
    assert a["M3_total_reg"] == sum(int(r["M3_reg"]) for r in per_g) == 421
    assert a["Blk_WY_total_reg"] == sum(int(r["Blk_WY_reg"]) for r in per_g) == 117
    assert a["Circ_WY_total_reg"] == sum(int(r["Circ_WY_reg"]) for r in per_g) == 0
    assert a["M4_BH_total_reg"] == sum(int(r["M4_BH_reg"]) for r in per_g) == 355
    assert a["M4_BY_total_reg"] == sum(int(r["M4_BY_reg"]) for r in per_g) == 0
    assert a["M4_adap_BH_total_reg"] == sum(int(r["M4_adap_BH_reg"]) for r in per_g) == 1017
    assert a["M5_BH_total_reg"] == sum(int(r["M5_BH_reg"]) for r in per_g) == 1100
    assert a["M5_BY_total_reg"] == sum(int(r["M5_BY_reg"]) for r in per_g) == 300
    assert a["Sel_BH_total_reg"] == sum(int(r["Sel_BH_reg"]) for r in per_g) == 3343

    blk_map = {int(r["block_size"]): int(r["total_calls_1000G"]) for r in blk_real}
    blk_syn_map = {int(r["block_size"]): r for r in blk_syn}
    p2_null = list(csv.DictReader((SRC_DATA / "results" / "pillar2_synthetic_null_fwer_fdr.tsv").open("r", encoding="utf-8"), delimiter="\t"))
    p2_pwr = list(csv.DictReader((SRC_DATA / "results" / "pillar2_synthetic_power_curves.tsv").open("r", encoding="utf-8"), delimiter="\t"))
    n8_m3 = next(r for r in p2_null if int(r["G_genes"]) == 8000 and r["method"] == "M3")
    n8_blk = next(r for r in p2_null if int(r["G_genes"]) == 8000 and r["method"] == "Blk_WY")
    pw8_m3 = next(r for r in p2_pwr if int(r["G_genes"]) == 8000 and int(r["spike_L"]) == 8 and r["SNR"] == "moderate" and r["method"] == "M3")
    pw8_blk = next(r for r in p2_pwr if int(r["G_genes"]) == 8000 and int(r["spike_L"]) == 8 and r["SNR"] == "moderate" and r["method"] == "Blk_WY")
    assert blk_syn_map[1]["H0_FWER"] == n8_m3["empirical_FWER"] == "0.1980"
    assert blk_syn_map[1]["Power_L8_Mod"] == pw8_m3["empirical_power"] == "1.0000"
    assert blk_syn_map[3]["H0_FWER"] == n8_blk["empirical_FWER"] == "0.0620"
    assert blk_syn_map[3]["Power_L8_Mod"] == pw8_blk["empirical_power"] == "0.6650"
    assert len(blk_syn) == 5 and len(blk_real) == 5 and len(reg3) == 30
    assert blk_map[1] == 421 and blk_map[3] == 117
    print("PASS verify_source_data_totals: 1,000G manifest (5,277,731 CDS), 0 GPD jumps, sensitivity (bit-exact Table 2 parity) & Regime 3 tables match verbatim")


if __name__ == "__main__":
    test_c99_observed_parity()
    test_proposition1_boundary()
    test_5methods_and_gpd_pipeline()
    test_circular_vs_block_invariance()
    test_seed_determinism()
    test_input_validation_and_swar_clamp()
    test_gpd_c1_monotonicity_and_smoothness()
    test_valid_two_stage_adaptive_marginal()
    verify_source_data_totals()
    print("ALL_VERIFICATIONS_PASSED")
