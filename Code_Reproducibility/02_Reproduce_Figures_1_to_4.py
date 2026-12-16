#!/usr/bin/env python3
"""
Generate 4 PLOS Computational Biology compliant figures (Fig1.tif .. Fig4.tif):
  - TIFF LZW-compressed, flattened RGB (ZERO alpha channel)
  - 600 ppi (auto-stepped to 450/300 ppi only if > 10 MB)
  - Width strictly in [2.63, 7.50] inches (<= 4500 px @ 600 ppi), Height <= 8.75 in (<= 5250 px)
  - Sans-serif Arial / Liberation Sans typography sized legibly for 7.50 in max width
  - Fig 2 & Fig 4 cleanly reflowed into 2x2 GridSpecs so subplot labels never crush
  - Zero hardcoded metrics: loaded strictly from studies/permscan_1000g/results/
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd
from PIL import Image
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parent.parent
RES_DIR = REPO_ROOT / "Source_Data" / "results"
OUT_FIG_DIR = REPO_ROOT / "Figures"
OUT_SI_DIR = OUT_FIG_DIR

# Colorblind-safe Okabe-Ito + Nature palette
COL_M1 = "#7F8C8D"       # Gray (Naive maxT+BH 10k)
COL_M2 = "#1F618D"       # Deep Blue (Adaptive maxT+BH)
COL_M3 = "#0E6251"       # Teal (Pure WY maxT)
COL_M4BH = "#D35400"     # Burnt Orange (Marginal + BH)
COL_M4BY = "#8E44AD"     # Purple (Marginal + BY)
COL_M5BH = "#16A085"     # Emerald (GPD + BH)
COL_M5BY = "#2E86C1"     # Sky Blue (GPD + BY)
COL_SEL = "#C0392B"      # Crimson (Selective Inference Trap)
COL_CIRC = "#B7950B"     # Gold (Circular Shift)
COL_BLK = "#27AE60"      # Green (Block Permutation b=3)

METHOD_LABELS = {
    "M1": "M1: maxT+BH (10k)",
    "M2": "M2: Adaptive maxT+BH",
    "M3": "M3: Pure WY maxT",
    "M4_BH": "M4a: Marginal+BH",
    "M4_BY": "M4b: Marginal+BY",
    "M5_BH": "M5a: GPD Tail+BH",
    "M5_BY": "M5b: GPD Tail+BY",
    "Sel_BH": r"Selective Trap ($M_{\mathrm{pos}}$)",
    "Circ_WY": "Circular Shift WY",
    "Circ_BY": "Circular Shift BY",
    "Blk_WY": r"Block-Perm WY ($b$ = 3)",
    "Blk_BY": r"Block-Perm BY ($b$ = 3)",
}


def setup_plos_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans"],
        "mathtext.fontset": "dejavusans",
        "mathtext.default": "it",
        "font.size": 8.0,
        "axes.titlesize": 9.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.2,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.4,
        "legend.fontsize": 7.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.85,
        "savefig.dpi": 600,
    })


def _save_plos_tiff(fig: plt.Figure, out_name: str, out_dir: Path = OUT_FIG_DIR) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    tif_path = out_dir / out_name

    # Render tightly at 600 ppi first, then flatten RGBA -> pure white RGB and enforce <= 7.50 x 8.75 in
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=600, facecolor="#FFFFFF", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    buf.seek(0)

    im = Image.open(buf)
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im_rgba = im.convert("RGBA")
        rgb = Image.alpha_composite(bg, im_rgba).convert("RGB")
    else:
        rgb = im.convert("RGB")

    # Enforce PLOS hard ceiling: <= 7.50 in wide (4500 px @ 600 ppi) x <= 8.75 in tall (5250 px @ 600 ppi)
    max_w_600, max_h_600 = 4500, 5250
    if rgb.width > max_w_600 or rgb.height > max_h_600:
        rgb.thumbnail((max_w_600, max_h_600), Image.Resampling.LANCZOS)

    used_dpi = 600
    for cand_dpi in (600, 450, 300):
        work_im = rgb
        if cand_dpi != 600:
            scale = cand_dpi / 600.0
            work_im = rgb.resize((max(789, int(round(rgb.width * scale))), max(1, int(round(rgb.height * scale)))), Image.Resampling.LANCZOS)
        work_im.save(tif_path, format="TIFF", compression="tiff_lzw", dpi=(cand_dpi, cand_dpi))
        if tif_path.stat().st_size <= 10 * 1024 * 1024:
            used_dpi = cand_dpi
            rgb = work_im
            break
    else:
        raise RuntimeError(f"{out_name} exceeds 10 MB even at 300 ppi!")


    # Strict programmatic PLOS verification
    with Image.open(tif_path) as chk:
        w_px, h_px = chk.size
        mode = chk.mode
        w_in = w_px / used_dpi
        h_in = h_px / used_dpi
        sz_mb = tif_path.stat().st_size / (1024 * 1024)
        assert mode == "RGB", f"{out_name} mode must be RGB, got {mode}"
        assert 2.63 <= w_in <= 7.50 + 1e-3, f"{out_name} width {w_in:.2f} in out of [2.63, 7.50]"
        assert h_in <= 8.75 + 1e-3, f"{out_name} height {h_in:.2f} in exceeds 8.75 in"
        assert sz_mb <= 10.0, f"{out_name} size {sz_mb:.2f} MB > 10 MB"
        info = {
            "file": str(tif_path),
            "mode": mode,
            "px": f"{w_px}x{h_px}",
            "dpi": used_dpi,
            "inches": f"{w_in:.2f}x{h_in:.2f}",
            "size_mb": round(sz_mb, 2),
        }
        print("PLOS_FIG_OK:", json.dumps(info))
        return info


def build_plos_fig1(real_df: pd.DataFrame) -> dict:
    fig = plt.figure(figsize=(7.45, 3.45), facecolor="#FFFFFF")
    gs = GridSpec(1, 2, figure=fig, wspace=0.28, width_ratios=[1.08, 1.0])

    # Panel A: Analytical Phase Diagram (M, B)
    ax = fig.add_subplot(gs[0, 0])
    m_vals = np.logspace(np.log10(300), np.log10(25000), 300)
    alpha = 0.05
    b_bh_j1 = np.ceil(m_vals / alpha) - 1
    b_bh_j2 = np.ceil(m_vals / (alpha * 2)) - 1
    b_bh_j3 = np.ceil(m_vals / (alpha * 3)) - 1
    h_m = np.log(m_vals) + 0.5772156649
    b_by_j1 = np.ceil((m_vals * h_m) / alpha) - 1

    ax.fill_between(m_vals, 250, np.minimum(b_bh_j1, 3.0e6), color="#FADBD8", alpha=0.55, label=r"Dead-zone ($j$ = 1, BH)")
    ax.plot(m_vals, b_by_j1, "--", color=COL_M4BY, linewidth=1.6, label=r"BY ($j$ = 1): $B = M\cdot H_M/\alpha - 1$")
    ax.plot(m_vals, b_bh_j1, "-", color=COL_SEL, linewidth=1.8, label=r"BH ($j$ = 1): $B = M/\alpha - 1$")
    ax.plot(m_vals, b_bh_j2, "-.", color=COL_M4BH, linewidth=1.3, label=r"BH ($j$ = 2)")
    ax.plot(m_vals, b_bh_j3, ":", color=COL_M2, linewidth=1.3, label=r"BH ($j$ = 3)")

    ax.axhline(10_000, color="#1F2937", linestyle="--", linewidth=0.95)
    ax.text(325, 12_200, r"$B$ = 10k (blocks $j$ = 1 if $M$ > 500)", fontsize=6.7, fontweight="bold", color="#1F2937")
    ax.axhline(500_000, color=COL_M3, linestyle="--", linewidth=0.95)
    ax.text(325, 620_000, r"Cap $B$ = 500k (blocks $M$ > 25k)", fontsize=6.7, fontweight="bold", color=COL_M3)

    bact_m = real_df[real_df["kingdom"] == "bacteria"]["M"].to_numpy()
    fungi_m = real_df[real_df["kingdom"] == "fungi"]["M"].to_numpy()
    ax.scatter([np.median(bact_m)], [10_000], s=55, color=COL_M2, edgecolor="black", zorder=6, label=rf"Bacteria med $M$ = {np.median(bact_m):,.1f}")
    ax.scatter([np.median(fungi_m)], [10_000], s=55, marker="^", color=COL_M4BH, edgecolor="black", zorder=6, label=rf"Fungi med $M$ = {np.median(fungi_m):,.1f}")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(300, 25000)
    ax.set_ylim(250, 3.0e6)
    ax.set_xlabel(r"Tested Window Denominator $M = |W|$ (log)")
    ax.set_ylabel(r"Required Permutations $B$ (log)")
    ax.set_title(r"A. Resolution Phase Diagram ($\alpha$ = 0.05)")
    ax.legend(frameon=True, facecolor="white", edgecolor="#E5E7EB", framealpha=0.96, fontsize=6.0, loc="lower right")

    # Panel B: Empirical M distribution across 1,000 real genomes
    ax = fig.add_subplot(gs[0, 1])
    bins = np.linspace(0, max(real_df["M"].max(), 11000) + 300, 32)
    ax.hist(bact_m, bins=bins, alpha=0.72, color=COL_M2, edgecolor="white", label=rf"Bacteria ($N$ = {len(bact_m)})")
    ax.hist(fungi_m, bins=bins, alpha=0.72, color=COL_M4BH, edgecolor="white", label=rf"Fungi ($N$ = {len(fungi_m)})")
    ax.axvline(500, color=COL_SEL, linestyle="--", linewidth=1.3)
    ymax_b = ax.get_ylim()[1] * 1.22
    ax.set_ylim(0, ymax_b)
    pct_dead = 100.0 * float(np.mean(real_df["M"] > 500))
    ax.annotate(
        rf"$M$ > 500 Dead-Zone" + "\n" + rf"({pct_dead:.1f}% block $j$ = 1 at $B$ = 10k)",
        xy=(500, ymax_b * 0.62),
        xytext=(3400, ymax_b * 0.60),
        fontsize=6.9, fontweight="bold", color=COL_SEL,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FDEDEC", edgecolor=COL_SEL),
        arrowprops=dict(arrowstyle="->", color=COL_SEL, lw=1.1),
    )
    ax.set_xlabel(r"Step-2 Genomic Window Count $M = |W|$")
    ax.set_ylabel(r"Number of Genomes ($N$ = 1,000)")
    ax.set_title("B. Window Cardinality Across 1,000 Genomes")
    ax.legend(frameon=False, loc="upper right", fontsize=7.0)

    return _save_plos_tiff(fig, "Fig1.tif")


def build_plos_fig2(null_df: pd.DataFrame, pwr_df: pd.DataFrame) -> dict:
    # Reflowed into crisp 2x2 GridSpec (Panel A & B on top row, Panel C spanning full bottom row)
    fig = plt.figure(figsize=(7.45, 5.40), facecolor="#FFFFFF")
    gs = GridSpec(2, 2, figure=fig, hspace=0.36, wspace=0.26, height_ratios=[1.12, 1.0])

    g_vals = sorted(null_df["G_genes"].unique())

    # Panel A: Empirical FWER under autocorrelated H0
    ax = fig.add_subplot(gs[0, 0])
    show_m = [
        ("M1", COL_M1, "o--"),
        ("M2", COL_M2, "s-"),
        ("M3", COL_M3, "^-"),
        ("Blk_WY", COL_BLK, "P-"),
        ("M4_BY", COL_M4BY, "D-"),
        ("M5_BY", COL_M5BY, "v--"),
        ("Sel_BH", COL_SEL, "X:"),
    ]
    for m, col, sty in show_m:
        sub = null_df[null_df["method"] == m].sort_values("G_genes")
        ax.plot(sub["G_genes"], sub["empirical_FWER"], sty, color=col, linewidth=1.45, markersize=4.2, label=METHOD_LABELS[m])
    ax.axhline(0.05, color="#111827", linestyle="--", linewidth=1.0, label=r"Nominal $\alpha$ = 0.05")
    ax.set_xticks(g_vals)
    ax.set_xticklabels([f"{g//1000}k" for g in g_vals])
    ax.set_ylim(-0.015, max(0.42, float(null_df["empirical_FWER"].max()) * 1.28))
    ax.set_xlabel(r"Genome Size $G$ (genes, Markov $\rho_1 > 0$)")
    ax.set_ylabel("Empirical Null Error Rate (FWER)")
    ax.set_title(r"A. Autocorrelated $H_0$ FWER Calibration")
    ax.legend(frameon=True, facecolor="white", edgecolor="#E5E7EB", framealpha=0.95, fontsize=6.0, ncol=2, loc="upper right")

    # Panel B: Power for solitary L=5 moderate islands across G
    ax = fig.add_subplot(gs[0, 1])
    sub_p = pwr_df[(pwr_df["spike_L"] == 5) & (pwr_df["SNR"] == "moderate")]
    pwr_methods = [
        ("M1", COL_M1, "o--"),
        ("M2", COL_M2, "s-"),
        ("M3", COL_M3, "^-"),
        ("M4_BH", COL_M4BH, "d:"),
        ("M4_BY", COL_M4BY, "D-"),
        ("M5_BH", COL_M5BH, "P-"),
        ("M5_BY", COL_M5BY, "v--"),
    ]
    for m, col, sty in pwr_methods:
        s = sub_p[sub_p["method"] == m].sort_values("G_genes")
        ax.plot(s["G_genes"], s["empirical_power"], sty, color=col, linewidth=1.5, markersize=4.2, label=METHOD_LABELS[m])
    ax.set_xticks(g_vals)
    ax.set_xticklabels([f"{g//1000}k" for g in g_vals])
    ax.set_ylim(-0.04, 1.32)
    ax.set_xlabel(r"Genome Size $G$ (genes)")
    ax.set_ylabel(r"Empirical Power ($L$ = 5, Moderate SNR)")
    ax.set_title(r"B. Solitary Short-Island Power ($L$ = 5)")
    ax.legend(frameon=True, facecolor="white", edgecolor="#E5E7EB", framealpha=0.95, fontsize=6.0, ncol=2, loc="upper center")

    # Panel C: Mean Empirical FDR under H1 (spanning bottom row cleanly)
    ax = fig.add_subplot(gs[1, :])
    c_methods = ["M1", "M2", "M3", "M4_BH", "M4_BY", "M5_BH", "M5_BY", "Sel_BH"]
    c_cols = [COL_M1, COL_M2, COL_M3, COL_M4BH, COL_M4BY, COL_M5BH, COL_M5BY, COL_SEL]
    sub_fdr = pwr_df[pwr_df["G_genes"].isin([8000, 15000])]
    fdr_means = [float(sub_fdr[sub_fdr["method"] == m]["empirical_FDR"].mean()) for m in c_methods]
    y_pos = np.arange(len(c_methods))
    bars = ax.barh(y_pos, fdr_means, height=0.60, color=c_cols, edgecolor="black", linewidth=0.5)
    for b_obj, val in zip(bars, fdr_means):
        ax.text(val + 0.004, b_obj.get_y() + b_obj.get_height() / 2, f"{val:.3f}", va="center", fontsize=7.2)
    ax.axvline(0.05, color="#111827", linestyle="--", linewidth=1.0, label=r"Nominal $\alpha$ = 0.05")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([METHOD_LABELS[m] for m in c_methods], fontsize=7.3)
    ax.invert_yaxis()
    ax.set_xlim(0, max(0.14, max(fdr_means) * 1.18))
    ax.set_xlabel(r"Mean Empirical FDR ($G$ = 8k–15k, pooled $L$ = 5, 8, 12; Moderate + Strong SNR)")
    ax.set_title(r"C. Mean Empirical FDR at $G$ = 8k–15k Across Calibration Methods")
    ax.legend(frameon=True, facecolor="white", edgecolor="#E5E7EB", loc="upper right", fontsize=7.0)

    return _save_plos_tiff(fig, "Fig2.tif")


def build_plos_fig3(real_df: pd.DataFrame) -> dict:
    fig = plt.figure(figsize=(7.45, 5.75), facecolor="#FFFFFF")
    gs = GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.25)

    # Panel A: Mean called regions across Bacteria vs Filamentous Fungi
    ax = fig.add_subplot(gs[0, 0])
    a_methods = ["M1", "M2", "M3", "M4_BH", "M4_BY", "M5_BH", "M5_BY"]
    b_sub = real_df[real_df["kingdom"] == "bacteria"]
    f_sub = real_df[(real_df["kingdom"] == "fungi") & (real_df["is_yeast_control"] == 0)]
    b_rates = [float(b_sub[f"{m}_reg"].mean()) for m in a_methods]
    f_rates = [float(f_sub[f"{m}_reg"].mean()) for m in a_methods]
    x = np.arange(len(a_methods))
    w = 0.36
    b1 = ax.bar(x - w / 2, b_rates, w, color=COL_M2, edgecolor="black", linewidth=0.45, label=rf"Bacteria ($N$ = {len(b_sub)})")
    b2 = ax.bar(x + w / 2, f_rates, w, color=COL_M4BH, edgecolor="black", linewidth=0.45, label=rf"Filam. Fungi ($N$ = {len(f_sub)})")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.04, f"{h:.2f}", ha="center", va="bottom", fontsize=6.4, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels([m.replace("_", "\n") for m in a_methods], fontsize=7.0)
    ax.set_ylim(0, max(max(b_rates), max(f_rates)) * 1.32 + 0.25)
    ax.set_ylabel("Mean Candidate Islands / Genome")
    ax.set_title(f"A. Dual-Kingdom Yield ({len(b_sub)+len(f_sub)} Non-Yeast)")
    ax.legend(frameon=False, loc="upper left", fontsize=6.8)

    # Panel B: Rescue rate vs M quintiles across 1,000 genomes
    ax = fig.add_subplot(gs[0, 1])
    real_df = real_df.copy()
    real_df["M_quintile"] = pd.qcut(real_df["M"], 5, labels=["Q1\n(Smallest)", "Q2", "Q3", "Q4", "Q5\n(Largest)"])
    q_labels = ["Q1\n(Smallest)", "Q2", "Q3", "Q4", "Q5\n(Largest)"]
    q_x = np.arange(5)
    for col_m, lbl, col, sty in [
        ("M1_reg", "M1 (10k maxT+BH)", COL_M1, "o--"),
        ("M2_reg", "M2 (Adaptive maxT+BH)", COL_M2, "s-"),
        ("M3_reg", "M3 (Pure WY maxT)", COL_M3, "^-"),
        ("M5_BY_reg", "M5b (GPD Tail+BY)", COL_M5BY, "D-"),
    ]:
        pct_det = [100.0 * float((real_df[real_df["M_quintile"] == ql][col_m] > 0).mean()) for ql in q_labels]
        ax.plot(q_x, pct_det, sty, color=col, linewidth=1.6, markersize=4.5, label=lbl)
    ax.set_xticks(q_x)
    ax.set_xticklabels(q_labels, fontsize=7.0)
    ax.set_ylim(-4, 108)
    ax.set_xlabel(r"Window Cardinality Quintile $M$ ($N$ = 1,000)")
    ax.set_ylabel("% Genomes ≥1 Detected Island")
    ax.set_title(r"B. Resolution Collapse vs. Rescue ($M$ Quintiles)")
    ax.legend(frameon=False, fontsize=6.6, loc="upper left")

    # Panel C: Yeast Negative Controls Audit
    ax = fig.add_subplot(gs[1, 0])
    yeast = real_df[real_df["is_yeast_control"] == 1]
    y_methods = ["M1", "M2", "M3", "M4_BH", "M4_BY", "M5_BH", "M5_BY", "Sel_BH"]
    y_cols = [COL_M1, COL_M2, COL_M3, COL_M4BH, COL_M4BY, COL_M5BH, COL_M5BY, COL_SEL]
    y_totals = [int(yeast[f"{m}_reg"].sum()) for m in y_methods]
    bars = ax.bar(np.arange(len(y_methods)), y_totals, color=y_cols, edgecolor="black", linewidth=0.45)
    for bar, val in zip(bars, y_totals):
        ax.text(bar.get_x() + bar.get_width() / 2, val + max(1.5, max(y_totals) * 0.025), f"{val}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax.set_xticks(np.arange(len(y_methods)))
    ax.set_xticklabels([m.replace("_", "\n") for m in y_methods], fontsize=6.9)
    ax.set_ylim(0, max(5, max(y_totals) * 1.24))
    ax.set_ylabel(f"Total Calls ({len(yeast)} Yeast Controls)")
    ax.set_title(f"C. Specificity on {len(yeast)} Yeast Controls")

    # Panel D: Adaptive B_perm Escalation Tier Breakdown
    ax = fig.add_subplot(gs[1, 1])
    b_arr = real_df["b_adapt_used"].to_numpy()
    tiers = [
        (r"No escal." + "\n" + r"($B$ = 10k)", int(np.sum(b_arr == 10_000)), COL_M1),
        ("Escalated\n(10k–100k)", int(np.sum((b_arr > 10_000) & (b_arr <= 100_000))), COL_M2),
        ("High\n(100k–500k)", int(np.sum((b_arr > 100_000) & (b_arr < 500_000))), COL_M4BH),
        (r"Capped" + "\n" + r"($B$ = 500k)", int(np.sum(b_arr >= 500_000)), COL_SEL),
    ]
    t_lbls = [t[0] for t in tiers]
    t_cnts = [t[1] for t in tiers]
    t_cols = [t[2] for t in tiers]
    bars = ax.bar(np.arange(len(tiers)), t_cnts, color=t_cols, edgecolor="black", linewidth=0.45, width=0.56)
    for bar, val in zip(bars, t_cnts):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 15, f"{val}\n({100*val/len(real_df):.1f}%)", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax.set_xticks(np.arange(len(tiers)))
    ax.set_xticklabels(t_lbls, fontsize=7.0)
    ax.set_ylim(0, max(t_cnts) * 1.28 + 30)
    ax.set_ylabel(r"Genomes ($N$ = 1,000)")
    ax.set_title("D. Adaptive Escalation Tiers (1,000 Genomes)")

    return _save_plos_tiff(fig, "Fig3.tif")


def build_plos_fig4(real_df: pd.DataFrame) -> dict:
    # Reflowed into crisp 2x2 GridSpec (Panel A & B on top row, Panel C spanning bottom row)
    fig = plt.figure(figsize=(7.45, 5.30), facecolor="#FFFFFF")
    gs = GridSpec(2, 2, figure=fig, hspace=0.36, wspace=0.26, height_ratios=[1.05, 1.0])

    # Panel A: Gene-Pool vs Circular Shift vs Block-Perm WY by Contiguity
    ax = fig.add_subplot(gs[0, 0])
    strata = ["Complete_1c", "Moderate_2_19c", "Draft_ge20c"]
    s_labels, gp_rates, ci_rates, bk_rates = [], [], [], []
    for st in strata:
        sub = real_df[real_df["contiguity_stratum"] == st]
        s_labels.append(rf"{st.split('_')[0]}" + "\n" + rf"($n$ = {len(sub)})")
        gp_rates.append(float(sub["M3_reg"].mean()))
        ci_rates.append(float(sub["Circ_WY_reg"].mean()))
        bk_rates.append(float(sub["Blk_WY_reg"].mean()))
    x = np.arange(len(strata))
    w = 0.25
    b1 = ax.bar(x - w, gp_rates, w, color=COL_M3, edgecolor="black", linewidth=0.45, label="Gene-Pool WY (M3)")
    b2 = ax.bar(x, ci_rates, w, color=COL_CIRC, edgecolor="black", linewidth=0.45, label="Circular Shift WY")
    b3 = ax.bar(x + w, bk_rates, w, color=COL_BLK, edgecolor="black", linewidth=0.45, label=r"Block-Perm WY ($b$ = 3)")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.03, f"{h:.2f}", ha="center", va="bottom", fontsize=6.4)
    ax.set_xticks(x)
    ax.set_xticklabels(s_labels, fontsize=7.2)
    ax.set_ylim(0, max(max(gp_rates), max(ci_rates), max(bk_rates)) * 1.35 + 0.18)
    ax.set_ylabel("Mean Detected Islands / Genome")
    ax.set_title("A. Spatial Nulls by Assembly Contiguity")
    ax.legend(frameon=False, loc="upper left", fontsize=6.5)

    # Panel B: Bourgon Selective Inference Trap Across 1,000 Genomes
    ax = fig.add_subplot(gs[0, 1])
    shrink = real_df["M_pos"].to_numpy() / np.maximum(1, real_df["M"].to_numpy())
    excess = real_df["Sel_BH_reg"].to_numpy() - real_df["M4_BH_reg"].to_numpy()
    is_b = (real_df["kingdom"] == "bacteria").to_numpy()
    ax.scatter(shrink[is_b], excess[is_b], s=10, alpha=0.45, color=COL_M2, label=rf"Bacteria ($N$ = {int(is_b.sum())})")
    ax.scatter(shrink[~is_b], excess[~is_b], s=13, alpha=0.55, marker="^", color=COL_M4BH, label=rf"Fungi ($N$ = {int((~is_b).sum())})")
    r_sp, _ = stats.spearmanr(shrink, excess)
    ax.axhline(0, color="#111827", linestyle="--", linewidth=0.85)
    ax.text(
        0.03, 0.96,
        rf"Mean +{excess.mean():.2f}/g | Max +{excess.max()}" + "\n" + rf"Spearman $r$ = {r_sp:.2f}",
        transform=ax.transAxes, va="top", fontsize=6.6,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FDEDEC", edgecolor=COL_SEL),
    )
    ax.set_ylim(-3, max(12, float(excess.max()) * 1.28))
    ax.set_xlabel(r"Denominator Ratio ($M_{\mathrm{pos}} / M$)")
    ax.set_ylabel("Excess Calls (Selective − Full BH)")
    ax.set_title("B. Bourgon Selective-Inference Inflation")
    ax.legend(frameon=True, facecolor="white", edgecolor="#E5E7EB", framealpha=0.92, fontsize=6.6, loc="upper right")

    # Panel C: Monotonic C99/OpenMP Kernel Wall-Clock Scaling Across 1,000 Genomes
    ax = fig.add_subplot(gs[1, :])
    g_arr = real_df["n_genes"].to_numpy()
    t_ms = real_df["wall_ms"].astype(float).to_numpy() / 1000.0
    no_esc = real_df["b_adapt_used"].to_numpy() == 10_000
    esc = ~no_esc
    pct_le1s = 100.0 * float(np.mean(t_ms <= 1.0))
    ax.scatter(g_arr[no_esc], t_ms[no_esc], s=11, alpha=0.45, color=COL_M3, label=rf"Standard 10k + Circ + Block + GPD + M4_adap ($n$ = {int(no_esc.sum())}; med {np.median(t_ms):.3f} s)")
    if np.any(esc):
        ax.scatter(g_arr[esc], t_ms[esc], s=16, alpha=0.75, marker="s", color=COL_SEL, label=rf"M2 escalated $B \leq$ 500k ($n$ = {int(esc.sum())}; cohort max {np.max(t_ms):.2f} s, {pct_le1s:.1f}% $\leq$ 1.0 s)")
    ax.axhline(1.0, color="#6B7280", linestyle=":", linewidth=0.9, label="1.0 s/genome reference")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Annotated CDS Count per Genome $G$ (log scale)")
    ax.set_ylabel("Pipeline Kernel Wall Time / Genome (s, log)")
    ax.set_title("C. High-Throughput C99/OpenMP SWAR Scaling Across 1,000 Genomes")
    ax.legend(frameon=False, fontsize=6.6, loc="upper left")

    return _save_plos_tiff(fig, "Fig4.tif")


def build_plos_s1_fig(blk_syn_df: pd.DataFrame, blk_real_df: pd.DataFrame) -> dict:
    """S1 Fig: Block-size sensitivity b in {1, 2, 3, 4, 5} on exact Pillar 2 G=8k cohort (N0=500 H0, N1=200 H1) and 1,000 real genomes."""
    fig = plt.figure(figsize=(7.45, 3.45), facecolor="#FFFFFF")
    gs = GridSpec(1, 2, figure=fig, wspace=0.34, width_ratios=[1.0, 1.05])

    b_vals = blk_syn_df["block_size"].to_numpy()
    # Panel A: Synthetic G=8,000 H0 FWER and H1 Power
    ax = fig.add_subplot(gs[0, 0])
    ax.plot(b_vals, blk_syn_df["H0_FWER"], "o-", color=COL_SEL, linewidth=1.7, markersize=5.0, label=r"$H_0$ FWER (Markov $\rho$ = 0.10)")
    ax.plot(b_vals, blk_syn_df["Power_L8_Mod"], "s-", color=COL_M2, linewidth=1.7, markersize=5.0, label=r"$H_1$ Power ($L$ = 8, Mod SNR)")
    ax.plot(b_vals, blk_syn_df["Power_L5_Mod"], "^--", color=COL_M4BY, linewidth=1.5, markersize=4.8, label=r"$H_1$ Power ($L$ = 5, Mod SNR)")
    ax.axhline(0.05, color="#111827", linestyle="--", linewidth=1.0, label=r"Nominal $\alpha$ = 0.05")
    ax.axvline(3, color=COL_BLK, linestyle=":", linewidth=1.4, label=r"Selected $b$ = 3")
    ax.set_xticks(b_vals)
    ax.set_xticklabels(["1\n(i.i.d.)", "2", "3\n(rec.)", "4", r"5" + "\n" + r"($= L_{\mathrm{min}}$)"])
    ax.set_ylim(-0.04, 1.08)
    ax.set_xlabel(r"Circular Permutation Block Size $b$ (genes)")
    ax.set_ylabel(r"Empirical Rate ($N_0$ = 500 $H_0$; $N_1$ = 200 $H_1$)")
    ax.set_title(r"A. Synthetic $G$ = 8,000 Calibration vs. Power")
    ax.legend(frameon=True, facecolor="white", edgecolor="#E5E7EB", framealpha=0.95, fontsize=6.1, loc="upper right")

    # Panel B: 1,000 Real Genomes Total Calls and 20-Yeast Specificity
    ax = fig.add_subplot(gs[0, 1])
    calls = blk_real_df["total_calls_1000G"].to_numpy()
    y_pct = 100.0 * blk_real_df["yeast_fwer"].to_numpy()
    cols = [COL_M3 if b == 1 else (COL_BLK if b == 3 else COL_M2) for b in b_vals]
    bars = ax.bar(b_vals, calls, width=0.52, color=cols, edgecolor="black", linewidth=0.5, label="Total 1,000G Regions")
    for bar, val in zip(bars, calls):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 9, f"{int(val)}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax.set_xticks(b_vals)
    ax.set_xticklabels(["1\n(M3)", "2", "3\n(Blk_WY)", "4", "5"])
    ax.set_ylim(0, max(calls) * 1.18)
    ax.set_xlabel(r"Circular Permutation Block Size $b$ (genes)")
    ax.set_ylabel("Detected Regions (1,000 Genomes)")
    ax.set_title("B. 1,000-Genome Yield vs. Yeast FWER")

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(b_vals, y_pct, "D--", color=COL_SEL, linewidth=1.6, markersize=5.0, label=r"Yeast Controls $\geq$1 Call (%)")
    ax2.axhline(5.0, color=COL_SEL, linestyle=":", linewidth=0.9, alpha=0.75)
    ax2.set_ylim(-1.0, 15.0)
    ax2.set_ylabel(r"Yeast Controls $\geq$1 Call (%)", color=COL_SEL)
    ax2.tick_params(axis="y", colors=COL_SEL)

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, frameon=True, facecolor="white", edgecolor="#E5E7EB", framealpha=0.95, fontsize=6.1, loc="upper right")

    return _save_plos_tiff(fig, "S1_Fig.tif", out_dir=OUT_SI_DIR)


def main() -> int:
    setup_plos_style()
    null_df = pd.read_csv(RES_DIR / "pillar2_synthetic_null_fwer_fdr.tsv", sep="\t")
    pwr_df = pd.read_csv(RES_DIR / "pillar2_synthetic_power_curves.tsv", sep="\t")
    real_df = pd.read_csv(RES_DIR / "pillar3_real1000g_per_genome.tsv", sep="\t")
    blk_syn_df = pd.read_csv(RES_DIR / "pillar2_block_sensitivity.tsv", sep="\t")
    blk_real_df = pd.read_csv(RES_DIR / "pillar3_block_sensitivity_1000g.tsv", sep="\t")

    infos = [
        build_plos_fig1(real_df),
        build_plos_fig2(null_df, pwr_df),
        build_plos_fig3(real_df),
        build_plos_fig4(real_df),
        build_plos_s1_fig(blk_syn_df, blk_real_df),
    ]
    print(json.dumps({"status": "OK", "plos_figures": infos}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
