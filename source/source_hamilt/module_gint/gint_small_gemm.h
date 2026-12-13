#ifndef GINT_SMALL_GEMM_H
#define GINT_SMALL_GEMM_H

#include <cblas.h>

#if defined(__AVX512F__) || (defined(__AVX2__) && defined(__FMA__))
#include <immintrin.h>
#endif

#include <cstddef>
#include <cstdint>

namespace gint_gemm
{

#if defined(__AVX512F__)

namespace detail
{

static inline __mmask8 make_tail_mask(int rem)
{
    return static_cast<__mmask8>((1u << rem) - 1u);
}

// Prefetch a row segment of `n` doubles (unaligned-safe, covers up to ceil(n/8)+1 lines).
template <int NVECS>
static inline void pf_row_r_t0(const double *p, int n)
{
    if (NVECS >= 1)
    {
        _mm_prefetch(reinterpret_cast<const char *>(p), _MM_HINT_T0);
    }
    if (NVECS >= 2)
    {
        _mm_prefetch(reinterpret_cast<const char *>(p + 8), _MM_HINT_T0);
    }
    if (NVECS >= 3)
    {
        _mm_prefetch(reinterpret_cast<const char *>(p + 16), _MM_HINT_T0);
    }
    if (n > 0)
    {
        _mm_prefetch(reinterpret_cast<const char *>(p + (n - 1)), _MM_HINT_T0);
    }
}

template <int NVECS>
static inline void pf_row_w_t0(double *p)
{
    if (NVECS >= 1)
    {
        __builtin_prefetch(static_cast<const void *>(p), 1, 3);
    }
    if (NVECS >= 2)
    {
        __builtin_prefetch(static_cast<const void *>(p + 8), 1, 3);
    }
    if (NVECS >= 3)
    {
        __builtin_prefetch(static_cast<const void *>(p + 16), 1, 3);
    }
}

// Tiered prefetch for A row in TN pass 0: first strip into L1 (T0), rest into L2 (T1).
static inline void pf_row_a_tiered(const double *p, int M)
{
    _mm_prefetch(reinterpret_cast<const char *>(p), _MM_HINT_T0);
    for (int col = 8; col < M; col += 8)
    {
        _mm_prefetch(reinterpret_cast<const char *>(p + col), _MM_HINT_T1);
    }
    if (M > 8)
    {
        _mm_prefetch(reinterpret_cast<const char *>(p + (M - 1)), _MM_HINT_T1);
    }
}

// Epilogue helper: C = alpha * acc + beta * C (handles beta=0, beta=1, general alpha/beta)
template <int NVECS>
static inline void store_row_epilogue(
    double * __restrict__ cp,
    __m512d v0, __m512d v1, __m512d v2,
    __mmask8 m_last,
    double alpha, double beta)
{
    if (beta == 0.0)
    {
        if (alpha != 1.0)
        {
            const __m512d va = _mm512_set1_pd(alpha);
            if (NVECS >= 1) v0 = _mm512_mul_pd(va, v0);
            if (NVECS >= 2) v1 = _mm512_mul_pd(va, v1);
            if (NVECS >= 3) v2 = _mm512_mul_pd(va, v2);
        }
        if (NVECS == 1)
        {
            _mm512_mask_storeu_pd(cp, m_last, v0);
        }
        else if (NVECS == 2)
        {
            _mm512_storeu_pd(cp, v0);
            _mm512_mask_storeu_pd(cp + 8, m_last, v1);
        }
        else
        {
            _mm512_storeu_pd(cp, v0);
            _mm512_storeu_pd(cp + 8, v1);
            _mm512_mask_storeu_pd(cp + 16, m_last, v2);
        }
    }
    else if (beta == 1.0)
    {
        if (alpha == 1.0)
        {
            if (NVECS == 1)
            {
                __m512d o0 = _mm512_maskz_loadu_pd(m_last, cp);
                _mm512_mask_storeu_pd(cp, m_last, _mm512_add_pd(v0, o0));
            }
            else if (NVECS == 2)
            {
                __m512d o0 = _mm512_loadu_pd(cp);
                __m512d o1 = _mm512_maskz_loadu_pd(m_last, cp + 8);
                _mm512_storeu_pd(cp, _mm512_add_pd(v0, o0));
                _mm512_mask_storeu_pd(cp + 8, m_last, _mm512_add_pd(v1, o1));
            }
            else
            {
                __m512d o0 = _mm512_loadu_pd(cp);
                __m512d o1 = _mm512_loadu_pd(cp + 8);
                __m512d o2 = _mm512_maskz_loadu_pd(m_last, cp + 16);
                _mm512_storeu_pd(cp, _mm512_add_pd(v0, o0));
                _mm512_storeu_pd(cp + 8, _mm512_add_pd(v1, o1));
                _mm512_mask_storeu_pd(cp + 16, m_last, _mm512_add_pd(v2, o2));
            }
        }
        else
        {
            const __m512d va = _mm512_set1_pd(alpha);
            if (NVECS == 1)
            {
                __m512d o0 = _mm512_maskz_loadu_pd(m_last, cp);
                _mm512_mask_storeu_pd(cp, m_last, _mm512_fmadd_pd(va, v0, o0));
            }
            else if (NVECS == 2)
            {
                __m512d o0 = _mm512_loadu_pd(cp);
                __m512d o1 = _mm512_maskz_loadu_pd(m_last, cp + 8);
                _mm512_storeu_pd(cp, _mm512_fmadd_pd(va, v0, o0));
                _mm512_mask_storeu_pd(cp + 8, m_last, _mm512_fmadd_pd(va, v1, o1));
            }
            else
            {
                __m512d o0 = _mm512_loadu_pd(cp);
                __m512d o1 = _mm512_loadu_pd(cp + 8);
                __m512d o2 = _mm512_maskz_loadu_pd(m_last, cp + 16);
                _mm512_storeu_pd(cp, _mm512_fmadd_pd(va, v0, o0));
                _mm512_storeu_pd(cp + 8, _mm512_fmadd_pd(va, v1, o1));
                _mm512_mask_storeu_pd(cp + 16, m_last, _mm512_fmadd_pd(va, v2, o2));
            }
        }
    }
    else
    {
        const __m512d va = _mm512_set1_pd(alpha);
        const __m512d vb = _mm512_set1_pd(beta);
        if (NVECS == 1)
        {
            __m512d o0 = _mm512_maskz_loadu_pd(m_last, cp);
            _mm512_mask_storeu_pd(cp, m_last, _mm512_fmadd_pd(va, v0, _mm512_mul_pd(vb, o0)));
        }
        else if (NVECS == 2)
        {
            __m512d o0 = _mm512_loadu_pd(cp);
            __m512d o1 = _mm512_maskz_loadu_pd(m_last, cp + 8);
            _mm512_storeu_pd(cp, _mm512_fmadd_pd(va, v0, _mm512_mul_pd(vb, o0)));
            _mm512_mask_storeu_pd(cp + 8, m_last, _mm512_fmadd_pd(va, v1, _mm512_mul_pd(vb, o1)));
        }
        else
        {
            __m512d o0 = _mm512_loadu_pd(cp);
            __m512d o1 = _mm512_loadu_pd(cp + 8);
            __m512d o2 = _mm512_maskz_loadu_pd(m_last, cp + 16);
            _mm512_storeu_pd(cp, _mm512_fmadd_pd(va, v0, _mm512_mul_pd(vb, o0)));
            _mm512_storeu_pd(cp + 8, _mm512_fmadd_pd(va, v1, _mm512_mul_pd(vb, o1)));
            _mm512_mask_storeu_pd(cp + 16, m_last, _mm512_fmadd_pd(va, v2, _mm512_mul_pd(vb, o2)));
        }
    }
}

// ============================================================================
// General TN microkernel: C(MR, n_panel) = alpha * A(K, MR)^T * B(K, n_panel) + beta * C
// NVECS in {1, 2, 3} covers 1..24 columns with runtime tail mask `m_last`.
// ============================================================================
template <int MR, int NVECS, int PF_DIST>
static inline void tn_micro_avx512(
    const double * __restrict__ a_base, ptrdiff_t lda,
    const double * __restrict__ b_base, ptrdiff_t ldb,
    double * __restrict__ c_base, ptrdiff_t ldc,
    int K, int total_M, int n_panel, __mmask8 m_last,
    double alpha, double beta)
{
    __m512d c0[MR], c1[MR], c2[MR];
    #pragma GCC unroll 12
    for (int r = 0; r < MR; ++r)
    {
        c0[r] = _mm512_setzero_pd();
        if (NVECS >= 2) c1[r] = _mm512_setzero_pd();
        if (NVECS >= 3) c2[r] = _mm512_setzero_pd();
    }

    const double *ap = a_base;
    const double *bp = b_base;
    int p = 0;

    if (PF_DIST > 0)
    {
        const int prolog = K < PF_DIST ? K : PF_DIST;
        for (int q = 0; q < prolog; ++q)
        {
            pf_row_a_tiered(ap + q * lda, total_M);
            pf_row_r_t0<NVECS>(bp + q * ldb, n_panel);
        }
        const int main_end = K - PF_DIST;
        for (; p < main_end; ++p)
        {
            pf_row_a_tiered(ap + static_cast<ptrdiff_t>(PF_DIST) * lda, total_M);
            pf_row_r_t0<NVECS>(bp + static_cast<ptrdiff_t>(PF_DIST) * ldb, n_panel);
            const __m512d b0 = (NVECS == 1) ? _mm512_maskz_loadu_pd(m_last, bp) : _mm512_loadu_pd(bp);
            const __m512d b1 = (NVECS == 2) ? _mm512_maskz_loadu_pd(m_last, bp + 8)
                             : (NVECS == 3) ? _mm512_loadu_pd(bp + 8)
                                            : _mm512_setzero_pd();
            const __m512d b2 = (NVECS == 3) ? _mm512_maskz_loadu_pd(m_last, bp + 16) : _mm512_setzero_pd();
            #pragma GCC unroll 12
            for (int r = 0; r < MR; ++r)
            {
                const __m512d ar = _mm512_set1_pd(ap[r]);
                c0[r] = _mm512_fmadd_pd(ar, b0, c0[r]);
                if (NVECS >= 2) c1[r] = _mm512_fmadd_pd(ar, b1, c1[r]);
                if (NVECS >= 3) c2[r] = _mm512_fmadd_pd(ar, b2, c2[r]);
            }
            ap += lda;
            bp += ldb;
        }
    }

    for (; p < K; ++p)
    {
        const __m512d b0 = (NVECS == 1) ? _mm512_maskz_loadu_pd(m_last, bp) : _mm512_loadu_pd(bp);
        const __m512d b1 = (NVECS == 2) ? _mm512_maskz_loadu_pd(m_last, bp + 8)
                         : (NVECS == 3) ? _mm512_loadu_pd(bp + 8)
                                        : _mm512_setzero_pd();
        const __m512d b2 = (NVECS == 3) ? _mm512_maskz_loadu_pd(m_last, bp + 16) : _mm512_setzero_pd();
        #pragma GCC unroll 12
        for (int r = 0; r < MR; ++r)
        {
            const __m512d ar = _mm512_set1_pd(ap[r]);
            c0[r] = _mm512_fmadd_pd(ar, b0, c0[r]);
            if (NVECS >= 2) c1[r] = _mm512_fmadd_pd(ar, b1, c1[r]);
            if (NVECS >= 3) c2[r] = _mm512_fmadd_pd(ar, b2, c2[r]);
        }
        ap += lda;
        bp += ldb;
    }

    #pragma GCC unroll 12
    for (int r = 0; r < MR; ++r)
    {
        store_row_epilogue<NVECS>(c_base + r * ldc, c0[r], c1[r], c2[r], m_last, alpha, beta);
    }
}

template <int NVECS>
static inline void tn_npanel_avx512(
    int M, int K, int n_panel, __mmask8 m_last,
    double alpha, const double *a, ptrdiff_t lda,
    const double *b, ptrdiff_t ldb,
    double beta, double *c, ptrdiff_t ldc,
    bool do_pf_first)
{
    constexpr int MR_MAIN = (NVECS == 3) ? 8 : 12;
    int i = 0;
    if (i + MR_MAIN <= M)
    {
        if (do_pf_first)
        {
            tn_micro_avx512<MR_MAIN, NVECS, 4>(a, lda, b, ldb, c, ldc, K, M, n_panel, m_last, alpha, beta);
        }
        else
        {
            tn_micro_avx512<MR_MAIN, NVECS, 0>(a, lda, b, ldb, c, ldc, K, M, n_panel, m_last, alpha, beta);
        }
        i += MR_MAIN;
    }
    for (; i + MR_MAIN <= M; i += MR_MAIN)
    {
        tn_micro_avx512<MR_MAIN, NVECS, 0>(a + i, lda, b, ldb, c + i * ldc, ldc, K, M, n_panel, m_last, alpha, beta);
    }
    const int rem = M - i;
    if (rem == 0) return;
    const double *ai = a + i;
    double *ci = c + i * ldc;
    switch (rem)
    {
        case 1:  tn_micro_avx512<1,  NVECS, 0>(ai, lda, b, ldb, ci, ldc, K, M, n_panel, m_last, alpha, beta); break;
        case 2:  tn_micro_avx512<2,  NVECS, 0>(ai, lda, b, ldb, ci, ldc, K, M, n_panel, m_last, alpha, beta); break;
        case 3:  tn_micro_avx512<3,  NVECS, 0>(ai, lda, b, ldb, ci, ldc, K, M, n_panel, m_last, alpha, beta); break;
        case 4:  tn_micro_avx512<4,  NVECS, 0>(ai, lda, b, ldb, ci, ldc, K, M, n_panel, m_last, alpha, beta); break;
        case 5:  tn_micro_avx512<5,  NVECS, 0>(ai, lda, b, ldb, ci, ldc, K, M, n_panel, m_last, alpha, beta); break;
        case 6:  tn_micro_avx512<6,  NVECS, 0>(ai, lda, b, ldb, ci, ldc, K, M, n_panel, m_last, alpha, beta); break;
        case 7:  tn_micro_avx512<7,  NVECS, 0>(ai, lda, b, ldb, ci, ldc, K, M, n_panel, m_last, alpha, beta); break;
        case 8:  tn_micro_avx512<8,  NVECS, 0>(ai, lda, b, ldb, ci, ldc, K, M, n_panel, m_last, alpha, beta); break;
        case 9:  tn_micro_avx512<9,  NVECS, 0>(ai, lda, b, ldb, ci, ldc, K, M, n_panel, m_last, alpha, beta); break;
        case 10: tn_micro_avx512<10, NVECS, 0>(ai, lda, b, ldb, ci, ldc, K, M, n_panel, m_last, alpha, beta); break;
        case 11: tn_micro_avx512<11, NVECS, 0>(ai, lda, b, ldb, ci, ldc, K, M, n_panel, m_last, alpha, beta); break;
    }
}

// ============================================================================
// General NN microkernel: C(MR, n_panel) = alpha * A(MR, K) * D(K, n_panel) + beta * C
// Accumulates into zeroed registers and applies alpha/beta in epilogue:
//   - Zero extra instructions for alpha != 1 (e.g. alpha = 2 in symmetric DM)
//   - Delays C load until after the K-loop, hiding L3/DRAM read latency for C
//   - Interleaves next-block A/C prefetches inside k = 0..min(MR, K)-1
// ============================================================================
template <int MR, int NVECS, bool DO_PF>
static inline void nn_micro_avx512(
    const double * __restrict__ a, ptrdiff_t lda,
    const double * __restrict__ d, ptrdiff_t ldb,
    double * __restrict__ c, ptrdiff_t ldc,
    int K, __mmask8 m_last,
    double alpha, double beta)
{
    __m512d acc0[MR], acc1[MR], acc2[MR];
    const double *ar[MR];

    #pragma GCC unroll 8
    for (int r = 0; r < MR; ++r)
    {
        ar[r] = a + r * lda;
        acc0[r] = _mm512_setzero_pd();
        if (NVECS >= 2) acc1[r] = _mm512_setzero_pd();
        if (NVECS >= 3) acc2[r] = _mm512_setzero_pd();
    }

    const double *dp = d;
    int k = 0;
    if (DO_PF)
    {
        const double *apf = a + static_cast<ptrdiff_t>(MR) * lda;
        double *cpf = c + static_cast<ptrdiff_t>(MR) * ldc;
        const int pf_end = K < MR ? K : MR;
        for (; k < pf_end; ++k)
        {
            pf_row_r_t0<NVECS>(apf, K);
            pf_row_w_t0<NVECS>(cpf);
            apf += lda;
            cpf += ldc;
            const __m512d d0 = (NVECS == 1) ? _mm512_maskz_loadu_pd(m_last, dp) : _mm512_loadu_pd(dp);
            const __m512d d1 = (NVECS == 2) ? _mm512_maskz_loadu_pd(m_last, dp + 8)
                             : (NVECS == 3) ? _mm512_loadu_pd(dp + 8)
                                            : _mm512_setzero_pd();
            const __m512d d2 = (NVECS == 3) ? _mm512_maskz_loadu_pd(m_last, dp + 16) : _mm512_setzero_pd();
            #pragma GCC unroll 8
            for (int r = 0; r < MR; ++r)
            {
                const __m512d av = _mm512_set1_pd(ar[r][k]);
                acc0[r] = _mm512_fmadd_pd(av, d0, acc0[r]);
                if (NVECS >= 2) acc1[r] = _mm512_fmadd_pd(av, d1, acc1[r]);
                if (NVECS >= 3) acc2[r] = _mm512_fmadd_pd(av, d2, acc2[r]);
            }
            dp += ldb;
        }
    }

    for (; k < K; ++k)
    {
        const __m512d d0 = (NVECS == 1) ? _mm512_maskz_loadu_pd(m_last, dp) : _mm512_loadu_pd(dp);
        const __m512d d1 = (NVECS == 2) ? _mm512_maskz_loadu_pd(m_last, dp + 8)
                         : (NVECS == 3) ? _mm512_loadu_pd(dp + 8)
                                        : _mm512_setzero_pd();
        const __m512d d2 = (NVECS == 3) ? _mm512_maskz_loadu_pd(m_last, dp + 16) : _mm512_setzero_pd();
        #pragma GCC unroll 8
        for (int r = 0; r < MR; ++r)
        {
            const __m512d av = _mm512_set1_pd(ar[r][k]);
            acc0[r] = _mm512_fmadd_pd(av, d0, acc0[r]);
            if (NVECS >= 2) acc1[r] = _mm512_fmadd_pd(av, d1, acc1[r]);
            if (NVECS >= 3) acc2[r] = _mm512_fmadd_pd(av, d2, acc2[r]);
        }
        dp += ldb;
    }

    #pragma GCC unroll 8
    for (int r = 0; r < MR; ++r)
    {
        store_row_epilogue<NVECS>(c + r * ldc, acc0[r], acc1[r], acc2[r], m_last, alpha, beta);
    }
}

template <int NVECS>
static inline void nn_npanel_avx512(
    int M, int K, __mmask8 m_last,
    double alpha, const double *a, ptrdiff_t lda,
    const double *d, ptrdiff_t ldb,
    double beta, double *c, ptrdiff_t ldc)
{
    constexpr int MR_MAIN = (NVECS == 1) ? 8 : 6;
    const bool compact_panels = lda <= 64 && ldc <= 64;
    int p = 0;
    for (; p + 2 * MR_MAIN <= M; p += MR_MAIN)
    {
        if (compact_panels)
        {
            nn_micro_avx512<MR_MAIN, NVECS, false>(a + p * lda, lda, d, ldb, c + p * ldc, ldc, K, m_last, alpha, beta);
        }
        else
        {
            nn_micro_avx512<MR_MAIN, NVECS, true>(a + p * lda, lda, d, ldb, c + p * ldc, ldc, K, m_last, alpha, beta);
        }
    }
    if (p + MR_MAIN <= M)
    {
        nn_micro_avx512<MR_MAIN, NVECS, false>(a + p * lda, lda, d, ldb, c + p * ldc, ldc, K, m_last, alpha, beta);
        p += MR_MAIN;
    }
    const int rem = M - p;
    if (rem == 0) return;
    const double *ap = a + p * lda;
    double *cp = c + p * ldc;
    switch (rem)
    {
        case 1: nn_micro_avx512<1, NVECS, false>(ap, lda, d, ldb, cp, ldc, K, m_last, alpha, beta); break;
        case 2: nn_micro_avx512<2, NVECS, false>(ap, lda, d, ldb, cp, ldc, K, m_last, alpha, beta); break;
        case 3: nn_micro_avx512<3, NVECS, false>(ap, lda, d, ldb, cp, ldc, K, m_last, alpha, beta); break;
        case 4: nn_micro_avx512<4, NVECS, false>(ap, lda, d, ldb, cp, ldc, K, m_last, alpha, beta); break;
        case 5: nn_micro_avx512<5, NVECS, false>(ap, lda, d, ldb, cp, ldc, K, m_last, alpha, beta); break;
        case 6: nn_micro_avx512<6, NVECS, false>(ap, lda, d, ldb, cp, ldc, K, m_last, alpha, beta); break;
        case 7: nn_micro_avx512<7, NVECS, false>(ap, lda, d, ldb, cp, ldc, K, m_last, alpha, beta); break;
    }
}

} // namespace detail

#endif // __AVX512F__

// ============================================================================
// Public drop-in small-GEMM API (row-major, double precision)
// Precondition: output C must not alias A or B.
// ============================================================================

// C(M, N) = alpha * A(K, M)^T * B(K, N) + beta * C(M, N)
__attribute__((noinline))
inline void dgemm_tn(
    int M, int N, int K,
    double alpha, const double *a, int lda,
    const double *b, int ldb,
    double beta, double *c, int ldc)
{
    if (M <= 0 || N <= 0) return;
#if defined(__AVX512F__)
    if (K > 0 && M <= 64 && N <= 64)
    {
        const ptrdiff_t s_lda = lda;
        const ptrdiff_t s_ldb = ldb;
        const ptrdiff_t s_ldc = ldc;
        int j = 0;
        // For 25..32 cols, split evenly as 16 + (N-16) (two 2-vec panels) instead of 24 + tiny 1-vec tail.
        if (N > 24 && N <= 32)
        {
            detail::tn_npanel_avx512<2>(M, K, 16, 0xFF, alpha, a, s_lda, b, s_ldb, beta, c, s_ldc, true);
            const int rem = N - 16;
            detail::tn_npanel_avx512<2>(M, K, rem, detail::make_tail_mask(rem - 8), alpha, a, s_lda, b + 16, s_ldb, beta, c + 16, s_ldc, false);
            return;
        }
        for (; j + 24 <= N; j += 24)
        {
            const bool do_pf_first = (j == 0);
            detail::tn_npanel_avx512<3>(M, K, 24, 0xFF, alpha, a, s_lda, b + j, s_ldb, beta, c + j, s_ldc, do_pf_first);
        }
        const int rem = N - j;
        const bool do_pf_first = (j == 0);
        if (rem > 16)
        {
            detail::tn_npanel_avx512<3>(M, K, rem, detail::make_tail_mask(rem - 16), alpha, a, s_lda, b + j, s_ldb, beta, c + j, s_ldc, do_pf_first);
        }
        else if (rem > 8)
        {
            detail::tn_npanel_avx512<2>(M, K, rem, detail::make_tail_mask(rem - 8), alpha, a, s_lda, b + j, s_ldb, beta, c + j, s_ldc, do_pf_first);
        }
        else if (rem > 0)
        {
            detail::tn_npanel_avx512<1>(M, K, rem, detail::make_tail_mask(rem), alpha, a, s_lda, b + j, s_ldb, beta, c + j, s_ldc, do_pf_first);
        }
        return;
    }
#endif
    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                M, N, K, alpha, a, lda, b, ldb, beta, c, ldc);
}

// C(M, N) = alpha * A(M, K) * B(K, N) + beta * C(M, N)
__attribute__((noinline))
inline void dgemm_nn(
    int M, int N, int K,
    double alpha, const double *a, int lda,
    const double *b, int ldb,
    double beta, double *c, int ldc)
{
    if (M <= 0 || N <= 0) return;
#if defined(__AVX512F__)
    if (K > 0 && N <= 64 && K <= 64)
    {
        const ptrdiff_t s_lda = lda;
        const ptrdiff_t s_ldb = ldb;
        const ptrdiff_t s_ldc = ldc;
        int j = 0;
        if (N > 24 && N <= 32)
        {
            detail::nn_npanel_avx512<2>(M, K, 0xFF, alpha, a, s_lda, b, s_ldb, beta, c, s_ldc);
            const int rem = N - 16;
            detail::nn_npanel_avx512<2>(M, K, detail::make_tail_mask(rem - 8), alpha, a, s_lda, b + 16, s_ldb, beta, c + 16, s_ldc);
            return;
        }
        for (; j + 24 <= N; j += 24)
        {
            detail::nn_npanel_avx512<3>(M, K, 0xFF, alpha, a, s_lda, b + j, s_ldb, beta, c + j, s_ldc);
        }
        const int rem = N - j;
        if (rem > 16)
        {
            detail::nn_npanel_avx512<3>(M, K, detail::make_tail_mask(rem - 16), alpha, a, s_lda, b + j, s_ldb, beta, c + j, s_ldc);
        }
        else if (rem > 8)
        {
            detail::nn_npanel_avx512<2>(M, K, detail::make_tail_mask(rem - 8), alpha, a, s_lda, b + j, s_ldb, beta, c + j, s_ldc);
        }
        else if (rem > 0)
        {
            detail::nn_npanel_avx512<1>(M, K, detail::make_tail_mask(rem), alpha, a, s_lda, b + j, s_ldb, beta, c + j, s_ldc);
        }
        return;
    }
#endif
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                M, N, K, alpha, a, lda, b, ldb, beta, c, ldc);
}

// Float overloads: stay on OpenBLAS as required by ABACUS float path
inline void sgemm_tn(
    int M, int N, int K,
    float alpha, const float *a, int lda,
    const float *b, int ldb,
    float beta, float *c, int ldc)
{
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                M, N, K, alpha, a, lda, b, ldb, beta, c, ldc);
}

inline void sgemm_nn(
    int M, int N, int K,
    float alpha, const float *a, int lda,
    const float *b, int ldb,
    float beta, float *c, int ldc)
{
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                M, N, K, alpha, a, lda, b, ldb, beta, c, ldc);
}

} // namespace gint_gemm

#endif // GINT_SMALL_GEMM_H
