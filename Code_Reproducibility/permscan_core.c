/*
 * permscan_core.c - Fast C99 + OpenMP permutation kernel for sliding-window
 * genome scans using SWAR bit-packed 64-bit prefix sums and Xoshiro256**.
 *
 * Implements:
 *   1. Exact background moments (mu[8], sd[8]) via single-window L_max=12 draws
 *   2. Exact observed multi-scale window scanning (step=2, L in [5, 12], span<=55kb)
 *   3. Exact whole-genome gene-pool supremum permutations (maxT + marginal exceedances + tail pool)
 *   4. Exact per-contig circular genomic shift permutations (preserving operon clumping)
 */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>

#define MIN_L 5
#define MAX_L 12
#define N_SCALES 8

/* SWAR bit packing: every sum over L<=12 stays strictly within its lane */
#define SHIFT_SCORE 0
#define MASK_SCORE  ((uint64_t)0xFFFULL)
#define SHIFT_TAIL  12
#define SHIFT_REG   20
#define SHIFT_EFF   28
#define SHIFT_TE    36
#define SHIFT_ANC   44
#define MASK_CNT    ((uint64_t)0xFFULL)

static inline uint64_t rotl64(const uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

typedef struct {
    uint64_t s[4];
} xoshiro256ss_t;

static inline uint64_t splitmix64_next(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline void xoshiro_seed(xoshiro256ss_t *rng, uint64_t seed) {
    uint64_t sm = seed;
    rng->s[0] = splitmix64_next(&sm);
    rng->s[1] = splitmix64_next(&sm);
    rng->s[2] = splitmix64_next(&sm);
    rng->s[3] = splitmix64_next(&sm);
}

static inline uint64_t xoshiro_next(xoshiro256ss_t *rng) {
    const uint64_t result = rotl64(rng->s[1] * 5ULL, 7) * 9ULL;
    const uint64_t t = rng->s[1] << 17;
    rng->s[2] ^= rng->s[0];
    rng->s[3] ^= rng->s[1];
    rng->s[1] ^= rng->s[2];
    rng->s[0] ^= rng->s[3];
    rng->s[2] ^= t;
    rng->s[3] = rotl64(rng->s[3], 45);
    return result;
}

static inline uint32_t xoshiro_bounded(xoshiro256ss_t *rng, uint32_t bound) {
    uint64_t x = xoshiro_next(rng);
    uint64_t m = (uint64_t)(((__uint128_t)x) * ((__uint128_t)bound) >> 64);
    return (uint32_t)m;
}

static inline uint64_t pack_gene(
    double score,
    uint8_t is_tail,
    uint8_t is_reg,
    uint8_t is_eff,
    uint8_t is_te,
    uint8_t is_anc
) {
    /* Clamp per-gene units to 340 so 12 * 340 = 4080 <= 4095 (12-bit SWAR lane never overflows) */
    int64_t raw = llround(score * 10.0);
    if (raw < 0) raw = 0;
    if (raw > 340) raw = 340;
    uint64_t sc10 = (uint64_t)raw;
    return (sc10 << SHIFT_SCORE)
         | (((uint64_t)(is_tail ? 1 : 0)) << SHIFT_TAIL)
         | (((uint64_t)(is_reg  ? 1 : 0)) << SHIFT_REG)
         | (((uint64_t)(is_eff  ? 1 : 0)) << SHIFT_EFF)
         | (((uint64_t)(is_te   ? 1 : 0)) << SHIFT_TE)
         | (((uint64_t)(is_anc  ? 1 : 0)) << SHIFT_ANC);
}

static inline double eval_packed_diff(uint64_t diff, int max_te, int min_tail, int exclude_anchor) {
    uint64_t anc = (diff >> SHIFT_ANC) & MASK_CNT;
    if (exclude_anchor && anc > 0) return 0.0;
    uint64_t te = (diff >> SHIFT_TE) & MASK_CNT;
    if ((int)te > max_te) return 0.0;
    uint64_t tail = (diff >> SHIFT_TAIL) & MASK_CNT;
    if ((int)tail < min_tail) return 0.0;
    uint64_t reg = (diff >> SHIFT_REG) & MASK_CNT;
    uint64_t eff = (diff >> SHIFT_EFF) & MASK_CNT;
    double sc = (double)(diff & MASK_SCORE) * 0.1;
    int n_cats = (tail > 0) + (reg > 0) + (eff > 0);
    if (n_cats > 1) sc += 1.5 * (double)(n_cats - 1);
    return sc;
}

static inline double eval_packed_diff_noanc_check(uint64_t diff, int max_te, int min_tail) {
    uint64_t te = (diff >> SHIFT_TE) & MASK_CNT;
    if ((int)te > max_te) return 0.0;
    uint64_t tail = (diff >> SHIFT_TAIL) & MASK_CNT;
    if ((int)tail < min_tail) return 0.0;
    uint64_t reg = (diff >> SHIFT_REG) & MASK_CNT;
    uint64_t eff = (diff >> SHIFT_EFF) & MASK_CNT;
    double sc = (double)(diff & MASK_SCORE) * 0.1;
    int n_cats = (tail > 0) + (reg > 0) + (eff > 0);
    if (n_cats > 1) sc += 1.5 * (double)(n_cats - 1);
    return sc;
}

/* Estimate background moments mu[8], sd[8] from B_mom without-replacement L_max=12 draws */
int estimate_moments(
    int32_t n_genes,
    const double *gene_score,
    const uint8_t *is_tail,
    const uint8_t *is_reg,
    const uint8_t *is_eff,
    const uint8_t *is_te,
    const uint8_t *is_anc,
    int32_t b_mom,
    uint64_t seed,
    int32_t exclude_anchor_bg,
    double *out_mu,
    double *out_sd
) {
    if (n_genes < MAX_L || b_mom < 2) return -1;

    uint64_t *pool = (uint64_t *)malloc((size_t)n_genes * sizeof(uint64_t));
    if (!pool) return -2;
    int32_t n_pool = 0;
    for (int32_t i = 0; i < n_genes; ++i) {
        if (exclude_anchor_bg && is_anc[i]) continue;
        pool[n_pool++] = pack_gene(gene_score[i], is_tail[i], is_reg[i], is_eff[i], is_te[i], is_anc[i]);
    }
    if (n_pool < MAX_L) {
        free(pool);
        return -3;
    }

    int32_t n_threads = omp_get_max_threads();
    double *thr_sum1 = (double *)calloc((size_t)n_threads * N_SCALES, sizeof(double));
    double *thr_sum2 = (double *)calloc((size_t)n_threads * N_SCALES, sizeof(double));
    if (!thr_sum1 || !thr_sum2) {
        free(thr_sum1);
        free(thr_sum2);
        free(pool);
        return -4;
    }

    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        double *lsum1 = thr_sum1 + (size_t)tid * N_SCALES;
        double *lsum2 = thr_sum2 + (size_t)tid * N_SCALES;
        xoshiro256ss_t rng;
        int32_t picked[MAX_L];

        #pragma omp for schedule(static)
        for (int32_t b = 0; b < b_mom; ++b) {
            xoshiro_seed(&rng, seed + (uint64_t)b * 0x9e3779b97f4a7c15ULL + 17ULL);
            uint64_t acc = 0;
            for (int k = 0; k < MAX_L; ++k) {
                int32_t cand;
                int dup;
                do {
                    cand = (int32_t)xoshiro_bounded(&rng, (uint32_t)n_pool);
                    dup = 0;
                    for (int p = 0; p < k; ++p) {
                        if (picked[p] == cand) { dup = 1; break; }
                    }
                } while (dup);
                picked[k] = cand;
                acc += pool[cand];
                if (k + 1 >= MIN_L) {
                    double v = eval_packed_diff_noanc_check(acc, 1, 1);
                    int idx = (k + 1) - MIN_L;
                    lsum1[idx] += v;
                    lsum2[idx] += v * v;
                }
            }
        }
    }

    double sum1[N_SCALES] = {0};
    double sum2[N_SCALES] = {0};
    for (int t = 0; t < n_threads; ++t) {
        for (int k = 0; k < N_SCALES; ++k) {
            sum1[k] += thr_sum1[(size_t)t * N_SCALES + k];
            sum2[k] += thr_sum2[(size_t)t * N_SCALES + k];
        }
    }
    free(thr_sum1);
    free(thr_sum2);

    for (int k = 0; k < N_SCALES; ++k) {
        double mean = sum1[k] / (double)b_mom;
        double var = (sum2[k] - (sum1[k] * sum1[k]) / (double)b_mom) / (double)(b_mom - 1);
        if (var < 1e-12) var = 1e-12;
        out_mu[k] = mean;
        out_sd[k] = sqrt(var);
    }

    free(pool);
    return 0;
}

/* Score observed genome windows; returns valid start count M */
int32_t score_observed_windows(
    int32_t n_genes,
    const int32_t *contig_id,
    const int32_t *start_bp,
    const int32_t *end_bp,
    const double *gene_score,
    const uint8_t *is_tail,
    const uint8_t *is_reg,
    const uint8_t *is_eff,
    const uint8_t *is_te,
    const uint8_t *is_anc,
    int32_t max_span_bp,
    const double *mu,
    const double *sd,
    int32_t *out_start_idx,   /* size >= n_genes/2 */
    uint8_t *out_valid_mask,  /* bit k (0..7) = valid prefix length MIN_L+k */
    uint8_t *out_is_anchor_w, /* 1 if min prefix L=5 contains canonical anchor */
    uint8_t *out_is_zero_w,   /* 1 if all valid prefixes have T_L == 0 */
    double *out_z_obs,        /* size >= n_genes/2 */
    double *out_best_t,       /* size >= n_genes/2 */
    uint8_t *out_best_L       /* size >= n_genes/2 */
) {
    uint64_t *pref = (uint64_t *)malloc((size_t)(n_genes + 1) * sizeof(uint64_t));
    if (!pref) return -1;
    pref[0] = 0;
    for (int32_t i = 0; i < n_genes; ++i) {
        pref[i + 1] = pref[i] + pack_gene(gene_score[i], is_tail[i], is_reg[i], is_eff[i], is_te[i], is_anc[i]);
    }

    double inv_sd[N_SCALES];
    for (int k = 0; k < N_SCALES; ++k) inv_sd[k] = 1.0 / sd[k];

    int32_t m = 0;
    for (int32_t i = 0; i + MIN_L <= n_genes; i += 2) {
        int32_t cid = contig_id[i];
        int32_t s0 = start_bp[i];
        uint8_t vmask = 0;
        double best_z = -1e9;
        double best_t = 0.0;
        uint8_t best_l = 0;
        int any_valid = 0;
        int any_nonanc = 0;
        int any_pos_t = 0;

        for (int k = 0; k < N_SCALES; ++k) {
            int L = MIN_L + k;
            int32_t j = i + L - 1;
            if (j >= n_genes || contig_id[j] != cid) break;
            if (end_bp[j] - s0 > max_span_bp) break;

            uint64_t diff = pref[i + L] - pref[i];
            uint64_t anc_cnt = (diff >> SHIFT_ANC) & MASK_CNT;
            vmask |= (uint8_t)(1U << k);
            any_valid = 1;
            if (anc_cnt == 0) {
                any_nonanc = 1;
                double tval = eval_packed_diff(diff, 1, 1, 1);
                if (tval > 0.0) {
                    any_pos_t = 1;
                    double zval = (tval - mu[k]) * inv_sd[k];
                    if (zval > best_z) {
                        best_z = zval;
                        best_t = tval;
                        best_l = (uint8_t)L;
                    }
                }
            }
        }
        if (any_valid) {
            out_start_idx[m] = i;
            out_valid_mask[m] = vmask;
            out_is_anchor_w[m] = any_nonanc ? 0 : 1;
            out_is_zero_w[m] = any_pos_t ? 0 : 1;
            out_z_obs[m] = any_pos_t ? best_z : 0.0;
            out_best_t[m] = any_pos_t ? best_t : 0.0;
            out_best_L[m] = any_pos_t ? best_l : 0;
            m++;
        }
    }

    free(pref);
    return m;
}

/*
 * Run B whole-genome gene-pool permutations over OpenMP threads.
 * Computes:
 *   - out_z_max[B]: chromosome-wide supremum Z_max^(b)
 *   - out_marg_exceed[M]: count over (b, w) or single-window marginal exceedances >= z_obs[w]
 *   - out_null_sample[sample_cap]: exact reservoir/strided sample of positive-prefix single-window null Z
 *     values across permutations so marginal p-values & Knijnenburg GPD fit run on the exact same
 *     empirical whole-genome null!
 */
int run_genepool_permutations(
    int32_t n_genes,
    const double *gene_score,
    const uint8_t *is_tail,
    const uint8_t *is_reg,
    const uint8_t *is_eff,
    const uint8_t *is_te,
    const uint8_t *is_anc,
    int32_t m_windows,
    const int32_t *w_start_idx,
    const uint8_t *w_valid_mask,
    const double *mu,
    const double *sd,
    const double *z_obs,
    const uint8_t *w_is_zero,
    int32_t b_perm,
    uint64_t seed,
    double *out_z_max,
    int32_t *out_marg_exceed,
    double *out_marg_z_sample,
    int32_t marg_sample_stride_w,
    int32_t max_marg_samples
) {
    if (n_genes < MAX_L || m_windows <= 0 || b_perm <= 0) return -1;

    uint64_t *base_words = (uint64_t *)malloc((size_t)n_genes * sizeof(uint64_t));
    if (!base_words) return -2;
    for (int32_t i = 0; i < n_genes; ++i) {
        base_words[i] = pack_gene(gene_score[i], is_tail[i], is_reg[i], is_eff[i], is_te[i], is_anc[i]);
    }

    double inv_sd[N_SCALES];
    for (int k = 0; k < N_SCALES; ++k) inv_sd[k] = 1.0 / sd[k];

    memset(out_marg_exceed, 0, (size_t)m_windows * sizeof(int32_t));
    int32_t n_threads = omp_get_max_threads();
    int32_t *thr_exceed = (int32_t *)calloc((size_t)n_threads * (size_t)m_windows, sizeof(int32_t));
    if (!thr_exceed) { free(base_words); return -3; }

    int alloc_err = 0;
    #pragma omp parallel reduction(|:alloc_err)
    {
        int tid = omp_get_thread_num();
        int32_t *loc_exc = thr_exceed + (size_t)tid * (size_t)m_windows;
        uint64_t *perm = (uint64_t *)malloc((size_t)n_genes * sizeof(uint64_t));
        uint64_t *pref = (uint64_t *)malloc((size_t)(n_genes + 1) * sizeof(uint64_t));
        int32_t thr_cap = max_marg_samples / n_threads;
        int32_t thr_base = tid * thr_cap;
        int32_t thr_cnt = 0;
        xoshiro256ss_t rng;
        if (!perm || !pref) {
            alloc_err = 1;
        }

        #pragma omp for schedule(dynamic, 32)
        for (int32_t b = 0; b < b_perm; ++b) {
            if (alloc_err) continue;
            memcpy(perm, base_words, (size_t)n_genes * sizeof(uint64_t));
            xoshiro_seed(&rng, seed + (uint64_t)b * 0x9e3779b97f4a7c15ULL + 131ULL);
            for (int32_t i = n_genes - 1; i > 0; --i) {
                int32_t j = (int32_t)xoshiro_bounded(&rng, (uint32_t)(i + 1));
                uint64_t tmp = perm[i];
                perm[i] = perm[j];
                perm[j] = tmp;
            }
            pref[0] = 0;
            for (int32_t i = 0; i < n_genes; ++i) {
                pref[i + 1] = pref[i] + perm[i];
            }

            double z_max_b = 0.0;

            for (int32_t wi = 0; wi < m_windows; ++wi) {
                int32_t si = w_start_idx[wi];
                uint8_t vmask = w_valid_mask[wi];
                double wz = 0.0;
                int has_pos = 0;
                for (int k = 0; k < N_SCALES; ++k) {
                    if (!(vmask & (1U << k))) break;
                    int L = MIN_L + k;
                    uint64_t diff = pref[si + L] - pref[si];
                    uint64_t anc_cnt = (diff >> SHIFT_ANC) & MASK_CNT;
                    if (anc_cnt > 0) continue;
                    double tval = eval_packed_diff(diff, 1, 1, 1);
                    if (tval > 0.0) {
                        double zval = (tval - mu[k]) * inv_sd[k];
                        if (!has_pos || zval > wz) {
                            wz = zval;
                            has_pos = 1;
                        }
                    }
                }
                if (has_pos && wz > z_max_b) z_max_b = wz;
                if (!w_is_zero[wi] && has_pos && wz >= z_obs[wi] - 1e-12) {
                    loc_exc[wi] += 1;
                }
                if (thr_cnt < thr_cap && ((wi + b * 17) % marg_sample_stride_w == 0)) {
                    out_marg_z_sample[thr_base + thr_cnt] = has_pos ? wz : -99.0;
                    thr_cnt++;
                }
            }
            out_z_max[b] = z_max_b;
        }

        while (thr_cnt < thr_cap) {
            out_marg_z_sample[thr_base + thr_cnt] = -999.0;
            thr_cnt++;
        }

        free(perm);
        free(pref);
    }

    for (int t = 0; t < n_threads; ++t) {
        const int32_t *src = thr_exceed + (size_t)t * (size_t)m_windows;
        for (int32_t wi = 0; wi < m_windows; ++wi) {
            out_marg_exceed[wi] += src[wi];
        }
    }

    free(thr_exceed);
    free(base_words);
    return 0;
}

/*
 * Run B circular genomic shift permutations within each contig independently.
 * Preserves local physical clustering and lag-1 operon autocorrelation.
 */
int run_circular_shift_permutations(
    int32_t n_genes,
    const int32_t *contig_id,
    const double *gene_score,
    const uint8_t *is_tail,
    const uint8_t *is_reg,
    const uint8_t *is_eff,
    const uint8_t *is_te,
    const uint8_t *is_anc,
    int32_t m_windows,
    const int32_t *w_start_idx,
    const uint8_t *w_valid_mask,
    const double *mu,
    const double *sd,
    const double *z_obs,
    const uint8_t *w_is_zero,
    int32_t b_perm,
    uint64_t seed,
    double *out_z_max,
    int32_t *out_marg_exceed
) {
    if (n_genes < MAX_L || m_windows <= 0 || b_perm <= 0) return -1;

    uint64_t *base_words = (uint64_t *)malloc((size_t)n_genes * sizeof(uint64_t));
    if (!base_words) return -2;
    for (int32_t i = 0; i < n_genes; ++i) {
        base_words[i] = pack_gene(gene_score[i], is_tail[i], is_reg[i], is_eff[i], is_te[i], is_anc[i]);
    }

    /* Precompute contig boundaries [c_start[c], c_end[c]) */
    int32_t max_c = 1;
    for (int32_t i = 1; i < n_genes; ++i) {
        if (contig_id[i] != contig_id[i - 1]) max_c++;
    }
    int32_t *c_start = (int32_t *)malloc((size_t)max_c * sizeof(int32_t));
    int32_t *c_len = (int32_t *)malloc((size_t)max_c * sizeof(int32_t));
    if (!c_start || !c_len) { free(base_words); free(c_start); free(c_len); return -3; }

    int32_t nc = 0;
    int32_t cur_s = 0;
    for (int32_t i = 1; i <= n_genes; ++i) {
        if (i == n_genes || contig_id[i] != contig_id[cur_s]) {
            c_start[nc] = cur_s;
            c_len[nc] = i - cur_s;
            nc++;
            cur_s = i;
        }
    }

    double inv_sd[N_SCALES];
    for (int k = 0; k < N_SCALES; ++k) inv_sd[k] = 1.0 / sd[k];
    memset(out_marg_exceed, 0, (size_t)m_windows * sizeof(int32_t));

    int32_t n_threads = omp_get_max_threads();
    int32_t *thr_exceed = (int32_t *)calloc((size_t)n_threads * (size_t)m_windows, sizeof(int32_t));
    if (!thr_exceed) { free(base_words); free(c_start); free(c_len); return -4; }

    int alloc_err = 0;
    #pragma omp parallel reduction(|:alloc_err)
    {
        int tid = omp_get_thread_num();
        int32_t *loc_exc = thr_exceed + (size_t)tid * (size_t)m_windows;
        uint64_t *perm = (uint64_t *)malloc((size_t)n_genes * sizeof(uint64_t));
        uint64_t *pref = (uint64_t *)malloc((size_t)(n_genes + 1) * sizeof(uint64_t));
        xoshiro256ss_t rng;
        if (!perm || !pref) {
            alloc_err = 1;
        }

        #pragma omp for schedule(dynamic, 32)
        for (int32_t b = 0; b < b_perm; ++b) {
            if (alloc_err) continue;
            xoshiro_seed(&rng, seed + (uint64_t)b * 0x517cc1b727220a95ULL + 997ULL);
            for (int32_t c = 0; c < nc; ++c) {
                int32_t cs = c_start[c];
                int32_t cl = c_len[c];
                int32_t shift = (cl > 1) ? (int32_t)xoshiro_bounded(&rng, (uint32_t)cl) : 0;
                int32_t first_part = cl - shift;
                memcpy(perm + cs, base_words + cs + shift, (size_t)first_part * sizeof(uint64_t));
                if (shift > 0) {
                    memcpy(perm + cs + first_part, base_words + cs, (size_t)shift * sizeof(uint64_t));
                }
            }

            pref[0] = 0;
            for (int32_t i = 0; i < n_genes; ++i) {
                pref[i + 1] = pref[i] + perm[i];
            }

            double z_max_b = 0.0;
            for (int32_t wi = 0; wi < m_windows; ++wi) {
                int32_t si = w_start_idx[wi];
                uint8_t vmask = w_valid_mask[wi];
                double wz = 0.0;
                int has_pos = 0;
                for (int k = 0; k < N_SCALES; ++k) {
                    if (!(vmask & (1U << k))) break;
                    int L = MIN_L + k;
                    uint64_t diff = pref[si + L] - pref[si];
                    uint64_t anc_cnt = (diff >> SHIFT_ANC) & MASK_CNT;
                    if (anc_cnt > 0) continue;
                    double tval = eval_packed_diff(diff, 1, 1, 1);
                    if (tval > 0.0) {
                        double zval = (tval - mu[k]) * inv_sd[k];
                        if (!has_pos || zval > wz) {
                            wz = zval;
                            has_pos = 1;
                        }
                    }
                }
                if (has_pos && wz > z_max_b) z_max_b = wz;
                if (!w_is_zero[wi] && has_pos && wz >= z_obs[wi] - 1e-12) {
                    loc_exc[wi] += 1;
                }
            }
            out_z_max[b] = z_max_b;
        }

        free(perm);
        free(pref);
    }

    for (int t = 0; t < n_threads; ++t) {
        const int32_t *src = thr_exceed + (size_t)t * (size_t)m_windows;
        for (int32_t wi = 0; wi < m_windows; ++wi) {
            out_marg_exceed[wi] += src[wi];
        }
    }

    free(thr_exceed);
    free(base_words);
    free(c_start);
    free(c_len);
    return 0;
}

/*
 * Run B circular block permutations within/across contigs (block_size = 3 default).
 * Steps per replicate b:
 *   1. Rotate each contig circularly by uniform phase in [0, contig_len) so block boundaries
 *      never freeze at contig ends and single-contig genomes lose cyclic maxT invariance.
 *   2. Collect all contiguous full blocks of length `block_size` across contigs,
 *      Fisher-Yates shuffle the block order, and preserve trailing partial remainders (< block_size).
 * Preserves (block_size - 1)/block_size of lag-1 physical adjacency while breaking L in [5, 12] clusters.
 */
int run_block_permutations(
    int32_t n_genes,
    const int32_t *contig_id,
    const double *gene_score,
    const uint8_t *is_tail,
    const uint8_t *is_reg,
    const uint8_t *is_eff,
    const uint8_t *is_te,
    const uint8_t *is_anc,
    int32_t m_windows,
    const int32_t *w_start_idx,
    const uint8_t *w_valid_mask,
    const double *mu,
    const double *sd,
    const double *z_obs,
    const uint8_t *w_is_zero,
    int32_t b_perm,
    int32_t block_size,
    uint64_t seed,
    double *out_z_max,
    int32_t *out_marg_exceed
) {
    if (n_genes < MAX_L || m_windows <= 0 || b_perm <= 0 || block_size < 1) return -1;

    uint64_t *base_words = (uint64_t *)malloc((size_t)n_genes * sizeof(uint64_t));
    if (!base_words) return -2;
    for (int32_t i = 0; i < n_genes; ++i) {
        base_words[i] = pack_gene(gene_score[i], is_tail[i], is_reg[i], is_eff[i], is_te[i], is_anc[i]);
    }

    int32_t max_c = 1;
    for (int32_t i = 1; i < n_genes; ++i) {
        if (contig_id[i] != contig_id[i - 1]) max_c++;
    }
    int32_t *c_start = (int32_t *)malloc((size_t)max_c * sizeof(int32_t));
    int32_t *c_len = (int32_t *)malloc((size_t)max_c * sizeof(int32_t));
    if (!c_start || !c_len) { free(base_words); free(c_start); free(c_len); return -3; }

    int32_t nc = 0;
    int32_t cur_s = 0;
    int32_t n_full_blks = 0;
    for (int32_t i = 1; i <= n_genes; ++i) {
        if (i == n_genes || contig_id[i] != contig_id[cur_s]) {
            int32_t cl = i - cur_s;
            c_start[nc] = cur_s;
            c_len[nc] = cl;
            n_full_blks += cl / block_size;
            nc++;
            cur_s = i;
        }
    }

    int32_t *blk_slot_offsets = (int32_t *)malloc((size_t)(n_full_blks > 0 ? n_full_blks : 1) * sizeof(int32_t));
    if (!blk_slot_offsets) { free(base_words); free(c_start); free(c_len); return -4; }
    int32_t bi = 0;
    for (int32_t c = 0; c < nc; ++c) {
        int32_t nf = c_len[c] / block_size;
        for (int32_t k = 0; k < nf; ++k) {
            blk_slot_offsets[bi++] = c_start[c] + k * block_size;
        }
    }

    double inv_sd[N_SCALES];
    for (int k = 0; k < N_SCALES; ++k) inv_sd[k] = 1.0 / sd[k];
    memset(out_marg_exceed, 0, (size_t)m_windows * sizeof(int32_t));

    int32_t n_threads = omp_get_max_threads();
    int32_t *thr_exceed = (int32_t *)calloc((size_t)n_threads * (size_t)m_windows, sizeof(int32_t));
    if (!thr_exceed) {
        free(blk_slot_offsets);
        free(base_words);
        free(c_start);
        free(c_len);
        return -5;
    }

    int alloc_err = 0;
    #pragma omp parallel reduction(|:alloc_err)
    {
        int tid = omp_get_thread_num();
        int32_t *loc_exc = thr_exceed + (size_t)tid * (size_t)m_windows;
        uint64_t *rot = (uint64_t *)malloc((size_t)n_genes * sizeof(uint64_t));
        uint64_t *perm = (uint64_t *)malloc((size_t)n_genes * sizeof(uint64_t));
        uint64_t *pref = (uint64_t *)malloc((size_t)(n_genes + 1) * sizeof(uint64_t));
        int32_t *blk_order = (int32_t *)malloc((size_t)(n_full_blks > 0 ? n_full_blks : 1) * sizeof(int32_t));
        xoshiro256ss_t rng;
        if (!rot || !perm || !pref || !blk_order) {
            alloc_err = 1;
        }

        #pragma omp for schedule(dynamic, 32)
        for (int32_t b = 0; b < b_perm; ++b) {
            if (alloc_err) continue;
            xoshiro_seed(&rng, seed + (uint64_t)b * 0x94d049bb133111ebULL + 409ULL);
            for (int32_t c = 0; c < nc; ++c) {
                int32_t cs = c_start[c];
                int32_t cl = c_len[c];
                int32_t shift = (cl > 1) ? (int32_t)xoshiro_bounded(&rng, (uint32_t)cl) : 0;
                int32_t first_part = cl - shift;
                memcpy(rot + cs, base_words + cs + shift, (size_t)first_part * sizeof(uint64_t));
                if (shift > 0) {
                    memcpy(rot + cs + first_part, base_words + cs, (size_t)shift * sizeof(uint64_t));
                }
            }

            if (n_full_blks > 1) {
                for (int32_t k = 0; k < n_full_blks; ++k) blk_order[k] = k;
                for (int32_t k = n_full_blks - 1; k > 0; --k) {
                    int32_t j = (int32_t)xoshiro_bounded(&rng, (uint32_t)(k + 1));
                    int32_t tmp = blk_order[k];
                    blk_order[k] = blk_order[j];
                    blk_order[j] = tmp;
                }
                for (int32_t k = 0; k < n_full_blks; ++k) {
                    int32_t dst_off = blk_slot_offsets[k];
                    int32_t src_off = blk_slot_offsets[blk_order[k]];
                    memcpy(perm + dst_off, rot + src_off, (size_t)block_size * sizeof(uint64_t));
                }
                /* Copy any trailing contig remainders (< block_size) */
                for (int32_t c = 0; c < nc; ++c) {
                    int32_t rem = c_len[c] % block_size;
                    if (rem > 0) {
                        int32_t tail_off = c_start[c] + (c_len[c] - rem);
                        memcpy(perm + tail_off, rot + tail_off, (size_t)rem * sizeof(uint64_t));
                    }
                }
            } else {
                memcpy(perm, rot, (size_t)n_genes * sizeof(uint64_t));
            }

            pref[0] = 0;
            for (int32_t i = 0; i < n_genes; ++i) {
                pref[i + 1] = pref[i] + perm[i];
            }

            double z_max_b = 0.0;
            for (int32_t wi = 0; wi < m_windows; ++wi) {
                int32_t si = w_start_idx[wi];
                uint8_t vmask = w_valid_mask[wi];
                double wz = 0.0;
                int has_pos = 0;
                for (int k = 0; k < N_SCALES; ++k) {
                    if (!(vmask & (1U << k))) break;
                    int L = MIN_L + k;
                    uint64_t diff = pref[si + L] - pref[si];
                    uint64_t anc_cnt = (diff >> SHIFT_ANC) & MASK_CNT;
                    if (anc_cnt > 0) continue;
                    double tval = eval_packed_diff(diff, 1, 1, 1);
                    if (tval > 0.0) {
                        double zval = (tval - mu[k]) * inv_sd[k];
                        if (!has_pos || zval > wz) {
                            wz = zval;
                            has_pos = 1;
                        }
                    }
                }
                if (has_pos && wz > z_max_b) z_max_b = wz;
                if (!w_is_zero[wi] && has_pos && wz >= z_obs[wi] - 1e-12) {
                    loc_exc[wi] += 1;
                }
            }
            out_z_max[b] = z_max_b;
        }

        free(rot);
        free(perm);
        free(pref);
        free(blk_order);
    }

    for (int t = 0; t < n_threads; ++t) {
        const int32_t *src = thr_exceed + (size_t)t * (size_t)m_windows;
        for (int32_t wi = 0; wi < m_windows; ++wi) {
            out_marg_exceed[wi] += src[wi];
        }
    }

    free(thr_exceed);
    free(blk_slot_offsets);
    free(base_words);
    free(c_start);
    free(c_len);
    return 0;
}
