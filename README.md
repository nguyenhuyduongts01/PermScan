# Reproducibility Code Package: Permutation Resolution Ceilings and False-Discovery Inflation in Microbial Sliding-Window Genome Scans

**Manuscript Title:** *Permutation resolution ceilings and false-discovery inflation in microbial sliding-window genome scans: analytical bounds, dependency-aware calibration, and a 1,000-genome audit*  
**Authors:** Duong Huy Nguyen\*, Ngoc Tung Quach, Thuong Thi Ho, Hoai Thu Tran, Nhung Thi Doan, Quang Ho Tran, Duc Hoang Le, Van Ngoc Bui, Quyet Tien Phi, Ha Hoang Chu, Ngoc Bich Pham\*, Hung Khac Nguyen  
**Journal:** *PLOS Computational Biology*

---

## Overview

This repository provides all standalone C99/OpenMP resampling kernel code and Python scripts (`Code_Reproducibility/`) along with the curated 1,000-genome accession manifest and benchmark source data (`Source_Data/`) required to reproduce the finite-sample mathematical verifications, calibrated Markov synthetic benchmarks, manuscript summary tables (`Table 1`–`Table 6`), Supporting Information tables (`S1 Table`–`S7 Table`), and publication figures (`Fig1.tif`–`Fig4.tif` and `S1_Fig.tif`) reported in the manuscript.

All scripts resolve input tables directly from `Source_Data/` using relative repository paths.

---

## Repository Structure (`Code_Reproducibility/`)

| File | Language | Description |
|:---|:---|:---|
| `permscan_core.c` | C99 + OpenMP | 64-bit SWAR bit-packed sliding-window permutation kernel (`SplitMix64` -> `Xoshiro256**`) implementing moment estimation, observed scanning, gene-pool `maxT`, circular shifts, and circular block permutations (`b = 3` default; parameterized `block_size`). |
| `permscan_wrapper.py` | Python (`ctypes`) | Python bindings to `libpermscan_core.so`, Benjamini–Hochberg (`BH`) / Benjamini–Yekutieli (`BY`) control, $C^1$-continuous tangent-exponentially spliced Generalized Pareto Distribution (`GPD`) tail extrapolation (`gpd_pvalue_c1`, `gpd_quantile_c1`), valid two-stage independent Adaptive Marginal (`run_valid_adaptive_marginal`), and post-filter selective-inference audit. |
| `00_Verify_Tables_and_UnitTests.py` | Python | Verifies the C99 kernel across 8 deterministic unit tests (C99-vs-Python parity, Proposition 1 boundary, 5-method + $C^1$-GPD pipeline, circular-shift vs. block-permutation invariance, seed determinism, input validation & SWAR clamp, $C^1$ GPD monotonicity/smoothness/inverse, and valid 2-stage Adaptive Marginal) and audits all manuscript summary and sensitivity tables against `Source_Data/`. |
| `01_Reproduce_Pillar1_and_Pillar2_Benchmarks.py` | Python | Reproduces Pillar 1 analytical phase-diagram bounds (`M` × `B`) and Pillar 2 Markov-autocorrelated synthetic $H_0$ FWER and $H_1$ power/FDR benchmarks calibrated from `Source_Data/manifest_1000g.tsv`. Supports `--quick` smoke mode or full run (`N_0 = 500`, `N_1 = 200` with disjoint per-cell seeds). |
| `02_Reproduce_Figures_1_to_4.py` | Python | Generates all five publication figures (`Fig1.tif`–`Fig4.tif` and `S1_Fig.tif`, LZW-compressed 600 ppi RGB TIFFs formatted for *PLOS Computational Biology*) in `Figures/`. |

---

## Source Data (`Source_Data/`)

- `Source_Data/manifest_1000g.tsv`: Public NCBI GenBank/RefSeq assembly accessions (`GCA_`/`GCF_`), taxonomic labels, yeast negative-control flags, annotated CDS counts, CDS-bearing contig counts, step-2 window counts (`M`), and empirical lag-1 score autocorrelations (`rho_1`) for all 1,000 microbial genomes (`800` bacteria + `200` fungi).
- `Source_Data/stage1_summary.json`: Cohort-level summary counts across the 1,000 assemblies.
- `Source_Data/results/pillar1_analytical_grid.tsv`: Exact finite-sample BH/BY resolution floors across `M` × `B`.
- `Source_Data/results/pillar2_synthetic_null_fwer_fdr.tsv` & `pillar2_synthetic_power_curves.tsv`: Calibrated Markov synthetic FWER (`N_0 = 500`), power, and FDR (`N_1 = 200`) benchmarks across `G ∈ {2,000, 4,000, 8,000, 15,000}` genes.
- `Source_Data/results/pillar3_real1000g_per_genome.tsv` & `pillar3_real1000g_summary.json`: Per-genome empirical detection counts (including `C^1`-GPD and valid 2-stage `M4_adap_BH`), contiguity strata, zero-jump verification, and C99/OpenMP runtimes across all 1,000 assemblies.
- `Source_Data/results/pillar2_block_sensitivity.tsv` & `pillar3_block_sensitivity_1000g.tsv`: Block-size sensitivity (`b ∈ {1..5}`) across the exact paired `G = 8,000` Pillar 2 synthetic cohort (`N_0 = 500` H0, `N_1 = 200` H1) and all 1,000 real assemblies.
- `Source_Data/results/pillar2_regime3_adaptive_marginal.tsv`: Valid two-stage Regime 3 (`M4_adap+BH` and `M4_adap+BY`) validation under exchangeable (`rho = 0.00`) and autocorrelated (`rho = 0.10`) nulls.

---

## Software Requirements & Usage

- **C compiler:** GCC with OpenMP support (`gcc` with `-std=gnu99 -O3 -fopenmp`; on macOS where `gcc` defaults to Apple Clang without OpenMP, install Homebrew GCC via `brew install gcc` and use e.g. `gcc-14`)
- **Python:** `>= 3.10` (`numpy`, `pandas`, `scipy`, `matplotlib`, `Pillow`)

To compile the C99/OpenMP kernel, run all 8 unit tests, verify manuscript tables, reproduce synthetic benchmarks, and generate `Fig1.tif`–`Fig4.tif` + `S1_Fig.tif` from the repository root:

```bash
pip install -r requirements.txt

# 1. Compile C99/OpenMP kernel
gcc -std=gnu99 -O3 -fopenmp -shared -fPIC -Wall -Wextra \
  -o Code_Reproducibility/libpermscan_core.so \
  Code_Reproducibility/permscan_core.c -lm

# 2. Run all 8 unit tests and verify manuscript & sensitivity tables
OMP_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE \
  python3 Code_Reproducibility/00_Verify_Tables_and_UnitTests.py

# 3. Reproduce Pillar 1 analytical bounds & Pillar 2 Markov synthetic benchmarks
#    (use --quick for a ~15 s smoke test, or omit --quick for full 500/200-rep run)
OMP_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE \
  python3 Code_Reproducibility/01_Reproduce_Pillar1_and_Pillar2_Benchmarks.py --quick

# 4. Generate 600-ppi RGB TIFF figures (Figures/Fig1.tif .. Fig4.tif, S1_Fig.tif)
python3 Code_Reproducibility/02_Reproduce_Figures_1_to_4.py
```

---

## License & Archival

Code in `Code_Reproducibility/` is released under the **MIT License** (`LICENSE`). Derived data tables in `Source_Data/` are shared under **CC-BY 4.0**. Upon acceptance, a frozen GitHub release is archived via Zenodo with a persistent DOI.
