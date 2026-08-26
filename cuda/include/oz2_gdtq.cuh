/* SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 Tomonori Kouya
 * Part of mpoz2 -- Multiple Precision Ozaki scheme II.
 * https://github.com/tkouya/mpoz2
 */
// oz2_gdtq.cuh -- Ozaki-II GEMM on GPU operating DIRECTLY on gdtq's
// multi-component types (gdd_real/gtd_real/gqd_real = double2/3/4), with no
// mpc_cuda cu_freal<PB> intermediate anywhere.
//
// This is the GPU counterpart of the CPU direct-conversion path added in
// src/oz2_split.c (doc/asia27_ja.tex Sec 2.4): a multi-component value
//   x = sum_c x[c]     (each x[c] a binary64, non-overlapping expansion)
// is turned into the shared-exponent Q-bit fixed-point integer by
//   trunc(2^shift * x) = sum_c +/-( m_c << (e_c + shift - 53) )
// i.e. a handful of shifted 53-bit integers accumulated in two's complement
// -- entirely on device, with no dynamic allocation and no MPFR/cu_freal.
//
// Reuses the modulus set, Plan/Crt tables and the cuBLASLt INT8 GEMM of
// mpc_cuda_lu.cuh; only the split (S1-S3) and reconstruct (S5/S6) kernels
// are replaced by expansion-native versions.
//
// Copyright (C) 2026 Tomonori Kouya
#ifndef OZ2_GDTQ_CUH
#define OZ2_GDTQ_CUH

#include "mpc_cuda_lu.cuh"
#include <cuda_fp8.h>

// fixed-point accumulator width (limbs). Q = w*L stays <= ~250 bits for
// DD/TD/QD, so 6 limbs (384 bits) plus a guard limb is ample.
#define OZG_NW   6
#define OZG_TOT  (OZG_NW + 1)      /* [0] = guard word below the point */

// ---------------------------------------------------------------- helpers
// exponent (frexp convention) of an expansion = that of its leading nonzero
// component; returns 0 if the value is zero.
__host__ __device__ static inline int ozg_expo(const double *x, int nc, long *out)
{
    for (int c = 0; c < nc; c++) {
        double v = x[c];
        if (v != 0.0) {
            int e;
            frexp(v, &e);
            *out = (long)e;
            return 1;
        }
    }
    return 0;
}

// expansion -> Q-bit fixed point, rounded to nearest. acc[0] is a guard word
// holding the bits below the point; on return the OZG_NW-word magnitude sits
// in acc[0..OZG_NW-1] and *sgn is -1/0/+1.
__device__ static inline void ozg_to_fixed(const double *x, int nc, long shift,
                                           uint64_t *acc, int *sgn)
{
#pragma unroll
    for (int i = 0; i < OZG_TOT; i++) acc[i] = 0;

    for (int c = 0; c < nc; c++) {
        double v = x[c];
        if (v == 0.0) continue;
        int ec;
        double fr = frexp(v, &ec);
        uint64_t m = (uint64_t)ldexp(fabs(fr), 53);   // 53-bit mantissa
        if (m == 0) continue;
        long sh = shift + (long)ec - 53;
        long word = (sh >> 6) + 1;                     // +1 for the guard word
        int  bit  = (int)(sh - ((word - 1) << 6));
        uint64_t part[2];
        part[0] = m << bit;
        part[1] = bit ? (m >> (64 - bit)) : 0;

        if (v > 0.0) {
            for (int q = 0; q < 2; q++) {
                long w = word + q;
                if (w < 0) continue;
                if (w >= OZG_TOT) break;
                uint64_t old = acc[w];
                acc[w] = old + part[q];
                if (acc[w] < old)
                    for (long i = w + 1; i < OZG_TOT; i++) { if (++acc[i]) break; }
            }
        } else {
            for (int q = 0; q < 2; q++) {
                long w = word + q;
                if (w < 0) continue;
                if (w >= OZG_TOT) break;
                uint64_t old = acc[w];
                acc[w] = old - part[q];
                if (old < part[q])
                    for (long i = w + 1; i < OZG_TOT; i++) { if (acc[i]--) break; }
            }
        }
    }
    // round to nearest, then drop the guard word
    {
        uint64_t old = acc[0];
        acc[0] = old + (1ULL << 63);
        if (acc[0] < old)
            for (int i = 1; i < OZG_TOT; i++) { if (++acc[i]) break; }
    }
#pragma unroll
    for (int i = 0; i < OZG_NW; i++) acc[i] = acc[i + 1];

    int neg = (int)(acc[OZG_NW - 1] >> 63);
    if (neg) {
        uint64_t carry = 1;
#pragma unroll
        for (int i = 0; i < OZG_NW; i++) {
            uint64_t t2 = ~acc[i] + carry;
            carry = (carry && t2 == 0) ? 1 : 0;
            acc[i] = t2;
        }
    }
    int nz = 0;
#pragma unroll
    for (int i = 0; i < OZG_NW; i++) if (acc[i]) nz = 1;
    *sgn = nz ? (neg ? -1 : 1) : 0;
}

// w-bit window of a magnitude starting at bit 'pos'
__device__ static inline void ozg_window(const uint64_t *X, long pos, int w,
                                         uint64_t u[3])
{
    u[0] = u[1] = u[2] = 0;
    for (int q = 0; q < 3; q++) {
        long b = pos + 64 * q;
        long wd = b >> 6;
        int  s  = (int)(b - (wd << 6));
        uint64_t a = (wd >= 0 && wd < OZG_NW) ? X[wd] : 0;
        if (!s) { u[q] = a; continue; }
        uint64_t b2 = (wd + 1 >= 0 && wd + 1 < OZG_NW) ? X[wd + 1] : 0;
        u[q] = (a >> s) | (b2 << (64 - s));
    }
    int lb = w >> 6, sb = w & 63;
    for (int q = lb + 1; q < 3; q++) u[q] = 0;
    if (lb < 3) u[lb] &= sb ? ((1ULL << sb) - 1) : 0ULL;
}

// symmetric residue of a 3-limb magnitude with sign sa
__device__ static inline int ozg_symmod(const uint64_t u[3], int sa, uint32_t m)
{
    uint64_t r = 0;
    for (int q = 2; q >= 0; q--) {
        r = ((r << 32) % m + (u[q] >> 32)) % m;
        r = ((r << 32) % m + (u[q] & 0xffffffffULL)) % m;
    }
    int sr = (int)r;
    if (sa < 0 && sr) sr = (int)m - sr;
    if (2 * sr >= (int)m) sr -= (int)m;
    return sr;
}

// ------------------------------------------------------------ S1 kernel
// shared exponent per row (A) / per column (B), read straight from the
// expansion components.
__global__ static void ozg_maxexp(const double *base, long sIdx, long sScan,
                                  int nIdx, int nK, int nc, long *sh)
{
    GRID_STRIDE(e, (long)nIdx) {
        long mx = SHIFT_NONE;
        for (int h = 0; h < nK; h++) {
            const double *x = base + (e * sIdx + (long)h * sScan) * nc;
            long ek;
            if (ozg_expo(x, nc, &ek) && ek > mx) mx = ek;
        }
        sh[e] = mx;
    }
}

// --------------------------------------------------------- S2+S3 kernel
// expansion -> Q-bit fixed point -> balanced w-bit chunks -> INT8 residues,
// written straight into the cuBLASLt TN layout (same as k_split_mod).
template <class RT>
__global__ static void ozg_split_mod(const double *base, long sIdx, long sScan,
                                     int nIdx, int nK, int nc, const long *sh,
                                     int L, int w, long Q,
                                     const uint32_t *mods, int Nm,
                                     RT *R, size_t matStride, int ldR)
{
    GRID_STRIDE(e, (long)nIdx * nK) {
        int a1 = (int)(e / nK), kk = (int)(e % nK);
        const double *x = base + ((long)a1 * sIdx + (long)kk * sScan) * nc;
        long out0 = (long)a1 * ldR + kk;
        long shv = sh[a1];

        uint64_t X[OZG_TOT];
        int sa = 0;
        bool z = (shv == SHIFT_NONE);
        if (!z) {
            /* value scaled so that the shared exponent maps to bit Q */
            ozg_to_fixed(x, nc, (long)Q - shv, X, &sa);
            if (sa == 0) z = true;
        }
        if (z) {
            for (int t = 0; t < L; t++)
                for (int l = 0; l < Nm; l++)
                    R[((size_t)t * Nm + l) * matStride + out0] = (RT)0;
            continue;
        }

        int carry = 0;
        for (int t = 0; t < L; t++) {
            uint64_t u[3];
            ozg_window(X, (long)w * t, w, u);
            if (carry) { if (!++u[0]) { if (!++u[1]) ++u[2]; } }
            carry = 0;
            int neg = 0;
            if (t < L - 1) {                       /* balance all but the top */
                bool ge = false;
                int hb = w - 1, lb = hb >> 6, sb = hb & 63;
                if (u[lb] >> sb) ge = true;
                for (int q = lb + 1; q < 3; q++) if (u[q]) ge = true;
                if (ge) {
                    uint64_t tw[3] = {0, 0, 0};
                    tw[w >> 6] |= 1ULL << (w & 63);
                    uint64_t br = 0;
                    for (int q = 0; q < 3; q++) {
                        uint64_t s1 = tw[q] - u[q]; uint64_t b1 = tw[q] < u[q];
                        uint64_t s2 = s1 - br;      uint64_t b2 = s1 < br;
                        u[q] = s2; br = b1 | b2;
                    }
                    neg = 1; carry = 1;
                }
            }
            int s2 = sa * (neg ? -1 : 1);
            for (int l = 0; l < Nm; l++)
                R[((size_t)t * Nm + l) * matStride + out0] =
                    (RT)ozg_symmod(u, s2, mods[l]);
        }
    }
}

// ------------------------------------------------- S2+S3 kernel (FP8)
// FP8 E4M3 represents integers exactly only up to 16, so a centered residue
// |r| <= 127 cannot be stored in one element. As in the FP4 backend we use a
// redundant multi-digit form -- here balanced base 17:
//     r = 17*d1 + d0,   |d0|,|d1| <= 8
// (d1 = round(r/17) gives |d0| <= 8, and |d1| <= round(127/17) = 7).
// Both digits are exact in E4M3, so the full m <= 255 modulus set is usable
// and the CRT capacity is the same 362.8 bits as INT8; the cost is 4 GEMMs
// per modulus instead of 1 (products d0d0', d0d1'+d1d0', d1d1').
// Layout mirrors the FP4 path: d0 in rows [0,kpad), d1 in [kpad,2*kpad).
__global__ static void ozg_split_mod_fp8(const double *base, long sIdx, long sScan,
                                         int nIdx, int nK, int nc, const long *sh,
                                         int L, int w, long Q,
                                         const uint32_t *mods, int Nm,
                                         __nv_fp8_e4m3 *R, size_t matStride, int kpad)
{
    GRID_STRIDE(e, (long)nIdx * nK) {
        int a1 = (int)(e / nK), kk = (int)(e % nK);
        const double *x = base + ((long)a1 * sIdx + (long)kk * sScan) * nc;
        long shv = sh[a1];
        uint64_t X[OZG_TOT];
        int sa = 0;
        bool z = (shv == SHIFT_NONE);
        if (!z) { ozg_to_fixed(x, nc, (long)Q - shv, X, &sa); if (sa == 0) z = true; }

        int carry = 0;
        for (int t = 0; t < L; t++) {
            uint64_t u[3]; int neg = 0; int s2 = 0;
            if (!z) {
                ozg_window(X, (long)w * t, w, u);
                if (carry) { if (!++u[0]) { if (!++u[1]) ++u[2]; } }
                carry = 0;
                if (t < L - 1) {
                    bool ge = false;
                    int hb = w - 1, lb = hb >> 6, sb = hb & 63;
                    if (u[lb] >> sb) ge = true;
                    for (int q = lb + 1; q < 3; q++) if (u[q]) ge = true;
                    if (ge) {
                        uint64_t tw[3] = {0, 0, 0};
                        tw[w >> 6] |= 1ULL << (w & 63);
                        uint64_t br = 0;
                        for (int q = 0; q < 3; q++) {
                            uint64_t s1 = tw[q] - u[q]; uint64_t b1 = tw[q] < u[q];
                            uint64_t sx = s1 - br;      uint64_t b2 = s1 < br;
                            u[q] = sx; br = b1 | b2;
                        }
                        neg = 1; carry = 1;
                    }
                }
                s2 = sa * (neg ? -1 : 1);
            }
            for (int l = 0; l < Nm; l++) {
                int d0 = 0, d1 = 0;
                if (s2) {
                    int r = ozg_symmod(u, s2, mods[l]);      /* |r| <= 127 */
                    d1 = (int)lrintf((float)r / 17.0f);      /* nearest multiple */
                    d0 = r - 17 * d1;                        /* |d0| <= 8       */
                }
                __nv_fp8_e4m3 *M = R + ((size_t)t * Nm + l) * matStride;
                M[(size_t)a1 * (2 * kpad) + kk]        = (__nv_fp8_e4m3)(float)d0;
                M[(size_t)a1 * (2 * kpad) + kpad + kk] = (__nv_fp8_e4m3)(float)d1;
            }
        }
    }
}

// --------------------------------------------- expansion accumulation
__device__ static inline double ozg_two_sum(double a, double b, double *err)
{
    double s = a + b;
    double bb = s - a;
    *err = (a - (s - bb)) + (b - bb);
    return s;
}

/* dst[0..nc-1] += v[0..nc-1], renormalised back to an nc-component
 * non-overlapping expansion. Needed because each digit group g of the
 * limb-split (Sec 2.2) contributes one term that must be summed. */
__device__ static inline void ozg_exp_add(double *dst, const double *v, int nc)
{
    double t[8];
    int n = 0;
    for (int i = 0; i < nc; i++) t[n++] = dst[i];
    for (int i = 0; i < nc; i++) t[n++] = v[i];
    /* Priest-style distillation: each sweep of pairwise two-sums pushes the
     * error terms downward; n sweeps are enough to leave a non-overlapping
     * sequence in descending magnitude regardless of the input order.
     * (Two sweeps sufficed for nc=2 but not for nc=3,4 -- the sequence was
     * still overlapping, which cost ~40 bits on TD/QD.) */
    for (int pass = 0; pass < n; pass++)
        for (int i = n - 1; i > 0; i--) {
            double e;
            double sm = ozg_two_sum(t[i - 1], t[i], &e);
            t[i - 1] = sm; t[i] = e;
        }
    for (int i = 0; i < nc; i++) dst[i] = t[i];
}

// ------------------------------------------------------- S5+S6 kernel
// explicit CRT reconstruction, accumulated into an expansion-valued U.
// Mirrors k_crt_acc but writes gdtq-layout output (double[nc]) directly.
// WF != nullptr: multi-digit backend, c = W0 + base*W1 + base^2*W2
template <class CT>
__global__ static void ozg_crt_acc(const CT *C32, const float *WF, int wbase,
                                   int m, int nn, int mpad,
                                   size_t cStride, const uint32_t *mods,
                                   const uint32_t *yl, const uint64_t *Ml,
                                   const uint64_t *Pbig, int Nm,
                                   const long *mu, const long *nu, long E0,
                                   double *U, int ldu, int nc, int acc)
{
    GRID_STRIDE(e, (long)m * nn) {
        int i = (int)(e % m), j = (int)(e / m);
        cu_limb D[LPC] = {0, 0, 0, 0, 0, 0};
        double frac = 0.0;
        for (int l = 0; l < Nm; l++) {
            long c;
            size_t off = (size_t)l * cStride + (size_t)j * mpad + i;
            if (WF) {
                long w0 = (long)llrintf(WF[off]);
                long w1 = (long)llrintf(WF[(size_t)Nm * cStride + off]);
                long w2 = (long)llrintf(WF[(size_t)2 * Nm * cStride + off]);
                c = w0 + (long)wbase * w1 + (long)wbase * wbase * w2;
            } else {
                CT cv = C32[off];
                c = (long)llrint((double)cv);   /* exact: |c| < 2^24 by plan */
            }
            uint32_t mm = mods[l];
            long r = c % (long)mm; if (r < 0) r += mm;
            cu_limb t = ((cu_limb)r * yl[l]) % mm;
            if (!t) continue;
            frac += (double)t / (double)mm;
            cu_limb carry = 0;
            for (int u2 = 0; u2 < LPC; u2++) {
                cu_limb v = Ml[(size_t)l * LPC + u2];
                cu_limb hi = __umul64hi(v, t), lo = v * t;
                cu_limb s = D[u2] + lo; cu_limb c1 = (s < lo);
                s += carry; c1 += (s < carry);
                D[u2] = s; carry = hi + c1;
            }
        }
        cu_limb muq = (cu_limb)(frac + 0.5);
        cu_limb QP[LPC]; cu_limb carry = 0;
        for (int u2 = 0; u2 < LPC; u2++) {
            cu_limb hi = __umul64hi(Pbig[u2], muq), lo = Pbig[u2] * muq;
            cu_limb s = lo + carry; hi += (s < lo);
            QP[u2] = s; carry = hi;
        }
        int cmp = 0;
        for (int u2 = LPC - 1; u2 >= 0; u2--)
            if (D[u2] != QP[u2]) { cmp = D[u2] > QP[u2] ? 1 : -1; break; }
        double *dst = U + ((size_t)i * ldu + j) * nc;
        if (cmp == 0) { if (!acc) for (int c = 0; c < nc; c++) dst[c] = 0.0; continue; }
        const cu_limb *X = cmp > 0 ? D : QP, *Y = cmp > 0 ? QP : D;
        cu_limb S[LPC]; cu_limb br = 0;
        for (int u2 = 0; u2 < LPC; u2++) {
            cu_limb s1 = X[u2] - Y[u2]; cu_limb b1 = X[u2] < Y[u2];
            cu_limb s2 = s1 - br;       cu_limb b2 = s1 < br;
            S[u2] = s2; br = b1 | b2;
        }
        int hl = -1;
        for (int u2 = LPC - 1; u2 >= 0; u2--) if (S[u2]) { hl = u2; break; }
        if (hl < 0) { if (!acc) for (int c = 0; c < nc; c++) dst[c] = 0.0; continue; }
        int top = 63; while (!((S[hl] >> top) & 1)) top--;
        long msb = (long)hl * 64 + top;
        long ex = mu[i] + nu[j] + E0;
        double sign = (cmp > 0) ? 1.0 : -1.0;

        /* peel nc components of <=53 bits, most significant first; the last
         * one is rounded to nearest so the expansion carries <=0.5 ulp */
        double val[4] = {0.0, 0.0, 0.0, 0.0};
        long pos = msb;
        for (int c = 0; c < nc && pos >= 0; c++) {
            long lo = pos - 52; if (lo < 0) lo = 0;
            int nb = (int)(pos - lo + 1);
            uint64_t chunk = 0;
            for (int b = nb - 1; b >= 0; b--) {
                long bit = lo + b;
                int wd = (int)(bit >> 6), s = (int)(bit & 63);
                chunk = (chunk << 1) | ((wd <= hl) ? ((S[wd] >> s) & 1ULL) : 0ULL);
            }
            if (c == nc - 1 && lo > 0) {
                long rb = lo - 1;
                int wd = (int)(rb >> 6), s = (int)(rb & 63);
                if (wd <= hl && ((S[wd] >> s) & 1ULL)) {
                    chunk++;
                    if (chunk >> 53) { chunk >>= 1; lo++; }
                }
            }
            if (chunk) val[c] = sign * ldexp((double)chunk, (int)(lo + ex));
            pos = lo - 1;
            while (pos >= 0) {
                int wd = (int)(pos >> 6), s = (int)(pos & 63);
                if (wd <= hl && ((S[wd] >> s) & 1ULL)) break;
                pos--;
            }
        }
        if (acc) ozg_exp_add(dst, val, nc);
        else     for (int c = 0; c < nc; c++) dst[c] = val[c];
    }
}

// ====================================================================
//  context + GEMM driver (expansion in, expansion out)
// ====================================================================
enum ozg_backend { OZG_INT8 = 0, OZG_FP16 = 1, OZG_FP8 = 2, OZG_FP64 = 3 };

// ---- binary64 backend: the CPU construction of the original Ozaki-II paper,
// ported to the GPU. Centered residues are held exactly in binary64 and
// multiplied by an ordinary DGEMM. The modulus bound is the exactness
// condition for FP64 accumulation over k terms,
//     k * (m/2)^2 < 2^53   =>   m < sqrt(2^55 / k),
// i.e. about 23 bits per modulus at k = 512, versus 8 bits for INT8. The
// modulus count N therefore drops by roughly 3x, and with it the cost of the
// split and CRT stages -- which is what dominates on a machine whose FP64
// units are strong relative to its integer tensor cores (see the paper).
static uint32_t ozg_fp64_mmax(int k)
{
    double m = sqrt(ldexp(1.0, 55) / (double)((k + 31) & ~31));
    return (uint32_t)(m > 4294967295.0 ? 4294967295.0 : m);
}

// primes just below mmax, descending (largest first = fewest moduli needed)
static std::vector<uint32_t> ozg_fp64_mods(int k, int want)
{
    uint32_t hi = ozg_fp64_mmax(k);
    std::vector<uint32_t> out;
    // simple trial division downward; want is small (tens), hi ~ 8e6
    for (uint32_t c = hi | 1u; c > 3 && (int)out.size() < want; c -= 2) {
        bool prime = true;
        for (uint32_t d = 3; (uint64_t)d * d <= c; d += 2)
            if (c % d == 0) { prime = false; break; }
        if (prime) out.push_back(c);
    }
    return out;
}

// plan for the binary64 backend: same slicing rule, but the per-modulus
// capacity is log2(mmax) instead of ~8 bits.
static Plan make_plan_fp64(int p, int k, int gextra = 0)
{
    int slack = (int)ceil(log2(2.0 * k)) + 16 + gextra;
    double bits = log2((double)ozg_fp64_mmax(k)) - 0.5;   /* margin */
    for (int L = 1; L <= 160; L++) {
        int w = (p + slack + L - 1) / L;
        if (w > 176) continue;
        double need = 2.0 * w + log2((double)k) + log2((double)L) + 5.0;
        if (need > LPC * 64 - 8) continue;        /* CRT accumulator width */
        int N = (int)ceil(need / bits);
        if (N > 0 && N <= 256) return Plan{L, w, N, L * (L + 1) / 2, (long)w * L};
    }
    return Plan{0, 0, 0, 0, 0};
}

struct OzgCtx {
    Plan pl;
    Crt  crt;
    int  nc = 0;
    ozg_backend be = OZG_INT8;
    __half *HA = nullptr, *HB = nullptr;      /* FP16 residue planes    */
    __nv_fp8_e4m3 *EA = nullptr, *EB = nullptr; /* FP8 E4M3 residue planes */
    double *DA = nullptr, *DB = nullptr, *CD = nullptr; /* binary64 backend */
    float  *CF = nullptr;                     /* FP16/FP8 GEMM output   */
    uint32_t *dMods = nullptr, *dYl = nullptr;
    uint64_t *dMl = nullptr, *dP = nullptr;
    long *dmu = nullptr, *dnu = nullptr;
    int8_t  *RA = nullptr, *RB = nullptr;
    int32_t *C32 = nullptr;
    int kpad = 0, mpadmax = 0, npadmax = 0;
    cublasLtHandle_t lt = nullptr;
    void *ws = nullptr; size_t wsz = 32u << 20;
    float t_conv = 0, t_gemm = 0, t_crt = 0;

    bool setup(int p_bits, int nc_, int kb, int mmax, int nmax,
               ozg_backend be_ = OZG_INT8) {
        nc = nc_; be = be_;
        pl = (be_ == OZG_FP64) ? make_plan_fp64(p_bits, kb, 0)
                               : make_plan(p_bits, kb, 0);
        if (!pl.L) return false;
        if ((long)pl.w * pl.L > OZG_NW * 64 - 64) return false;
        /* FP16 stores the centered residue exactly (|r|<=127 needs 8 bits,
         * FP16 has 11 significand bits) but accumulates in FP32, whose exact
         * integer range is 2^24: require kpad*L*127^2 < 2^24. */
        if (be_ == OZG_FP16) {
            long kp = (kb + 31) & ~31;
            if (kp * (long)pl.L * 127L * 127L >= (1L << 24)) return false;
        }
        /* FP8 uses the balanced base-17 two-digit form (|d| <= 8), so the
         * usual m <= 255 set applies. Exactness of the FP32 accumulator:
         * |d d'| <= 64 and the cross plane W1 takes 2 products per k. */
        if (be_ == OZG_FP8) {
            long kp = (kb + 31) & ~31;
            if (kp * 2L * (long)pl.L * 64L >= (1L << 24)) return false;
        }
        std::vector<uint32_t> fmods;
        if (be == OZG_FP64) {
            fmods = ozg_fp64_mods(kb, pl.N);
            if ((int)fmods.size() < pl.N) return false;
            crt = make_crt(pl.N, fmods.data());
        } else {
            crt = make_crt(pl.N, MODS_BASE);
        }
        kpad = (kb + 31) & ~31;
        mpadmax = (mmax + 31) & ~31;
        npadmax = (nmax + 31) & ~31;
        int N = pl.N;
        CK(cudaMalloc(&dMods, N * 4)); CK(cudaMalloc(&dYl, N * 4));
        CK(cudaMalloc(&dMl, (size_t)N * LPC * 8)); CK(cudaMalloc(&dP, LPC * 8));
        CK(cudaMemcpy(dMods, crt.mods.data(), N * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dYl, crt.yl.data(), N * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dMl, crt.Ml.data(), (size_t)N * LPC * 8, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dP, crt.P.data(), LPC * 8, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&dmu, (size_t)mmax * 8)); CK(cudaMalloc(&dnu, (size_t)nmax * 8));
        if (be == OZG_FP64) {
            CK(cudaMalloc(&DA, (size_t)pl.L * N * kpad * mpadmax * sizeof(double)));
            CK(cudaMalloc(&DB, (size_t)pl.L * N * kpad * npadmax * sizeof(double)));
            CK(cudaMalloc(&CD, (size_t)N * mpadmax * npadmax * sizeof(double)));
        } else if (be == OZG_FP8) {
            /* two digit planes per matrix => 2*kpad rows */
            CK(cudaMalloc(&EA, (size_t)pl.L * N * 2 * kpad * mpadmax));
            CK(cudaMalloc(&EB, (size_t)pl.L * N * 2 * kpad * npadmax));
            CK(cudaMalloc(&CF, (size_t)3 * N * mpadmax * npadmax * sizeof(float)));
        } else if (be == OZG_FP16) {
            CK(cudaMalloc(&HA, (size_t)pl.L * N * kpad * mpadmax * sizeof(__half)));
            CK(cudaMalloc(&HB, (size_t)pl.L * N * kpad * npadmax * sizeof(__half)));
            CK(cudaMalloc(&CF, (size_t)N * mpadmax * npadmax * sizeof(float)));
        } else {
            CK(cudaMalloc(&RA, (size_t)pl.L * N * kpad * mpadmax));
            CK(cudaMalloc(&RB, (size_t)pl.L * N * kpad * npadmax));
            CK(cudaMalloc(&C32, (size_t)N * mpadmax * npadmax * 4));
        }
        cublasLtCreate(&lt);
        CK(cudaMalloc(&ws, wsz));
        return true;
    }
    void teardown() {
        cudaFree(dMods); cudaFree(dYl); cudaFree(dMl); cudaFree(dP);
        cudaFree(dmu); cudaFree(dnu);
        if (RA) cudaFree(RA); if (RB) cudaFree(RB); if (C32) cudaFree(C32);
        if (HA) cudaFree(HA); if (HB) cudaFree(HB); if (CF) cudaFree(CF);
        if (EA) cudaFree(EA); if (EB) cudaFree(EB);
        if (DA) cudaFree(DA); if (DB) cudaFree(DB); if (CD) cudaFree(CD);
        cudaFree(ws); if (lt) cublasLtDestroy(lt);
    }
};

// U(m x nn) = A(m x kb) * B(kb x nn), all expansion-valued (double[nc]).
// Strides are in ELEMENTS (each element is nc doubles).
static void ozg_gemm(OzgCtx &cx,
                     const double *Abase, long AsIdx, long AsScan,
                     const double *Bbase, long BsIdx, long BsScan,
                     int m, int nn, int kb, double *U, int ldu)
{
    const Plan &pl = cx.pl;
    const int N = pl.N, L = pl.L, w = pl.w;
    const long Q = pl.Q;
    int mpad = (m + 31) & ~31, npad = (nn + 31) & ~31, kpad = cx.kpad;
    size_t strA = (size_t)kpad * mpad, strB = (size_t)kpad * npad,
           strC = (size_t)mpad * npad;
    const int TH = 128;
    OzTimer tm;

    tm.start();
    if (cx.be == OZG_FP64) {
        CK(cudaMemset(cx.DA, 0, (size_t)L * N * strA * sizeof(double)));
        CK(cudaMemset(cx.DB, 0, (size_t)L * N * strB * sizeof(double)));
    } else if (cx.be == OZG_FP8) {
        CK(cudaMemset(cx.EA, 0, (size_t)L * N * 2 * strA));
        CK(cudaMemset(cx.EB, 0, (size_t)L * N * 2 * strB));
    } else if (cx.be == OZG_FP16) {
        CK(cudaMemset(cx.HA, 0, (size_t)L * N * strA * sizeof(__half)));
        CK(cudaMemset(cx.HB, 0, (size_t)L * N * strB * sizeof(__half)));
    } else {
        CK(cudaMemset(cx.RA, 0, (size_t)L * N * strA));
        CK(cudaMemset(cx.RB, 0, (size_t)L * N * strB));
    }
    ozg_maxexp<<<nblk(m, TH), TH>>>(Abase, AsIdx, AsScan, m, kb, cx.nc, cx.dmu);
    ozg_maxexp<<<nblk(nn, TH), TH>>>(Bbase, BsIdx, BsScan, nn, kb, cx.nc, cx.dnu);
    if (cx.be == OZG_FP64) {
        ozg_split_mod<double><<<nblk((long)m * kb, TH), TH>>>(Abase, AsIdx, AsScan,
            m, kb, cx.nc, cx.dmu, L, w, Q, cx.dMods, N, cx.DA, strA, kpad);
        ozg_split_mod<double><<<nblk((long)nn * kb, TH), TH>>>(Bbase, BsIdx, BsScan,
            nn, kb, cx.nc, cx.dnu, L, w, Q, cx.dMods, N, cx.DB, strB, kpad);
    } else if (cx.be == OZG_FP8) {
        ozg_split_mod_fp8<<<nblk((long)m * kb, TH), TH>>>(Abase, AsIdx, AsScan,
            m, kb, cx.nc, cx.dmu, L, w, Q, cx.dMods, N, cx.EA, 2 * strA, kpad);
        ozg_split_mod_fp8<<<nblk((long)nn * kb, TH), TH>>>(Bbase, BsIdx, BsScan,
            nn, kb, cx.nc, cx.dnu, L, w, Q, cx.dMods, N, cx.EB, 2 * strB, kpad);
    } else if (cx.be == OZG_FP16) {
        ozg_split_mod<__half><<<nblk((long)m * kb, TH), TH>>>(Abase, AsIdx, AsScan,
            m, kb, cx.nc, cx.dmu, L, w, Q, cx.dMods, N, cx.HA, strA, kpad);
        ozg_split_mod<__half><<<nblk((long)nn * kb, TH), TH>>>(Bbase, BsIdx, BsScan,
            nn, kb, cx.nc, cx.dnu, L, w, Q, cx.dMods, N, cx.HB, strB, kpad);
    } else {
        ozg_split_mod<int8_t><<<nblk((long)m * kb, TH), TH>>>(Abase, AsIdx, AsScan,
            m, kb, cx.nc, cx.dmu, L, w, Q, cx.dMods, N, cx.RA, strA, kpad);
        ozg_split_mod<int8_t><<<nblk((long)nn * kb, TH), TH>>>(Bbase, BsIdx, BsScan,
            nn, kb, cx.nc, cx.dnu, L, w, Q, cx.dMods, N, cx.RB, strB, kpad);
    }
    cx.t_conv += tm.stop();

    cublasLtMatmulDesc_t op;
    cublasLtMatrixLayout_t la, lb, lc;
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    if (cx.be == OZG_FP64) {
        cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_64F, CUDA_R_64F);
        cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
        cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
        cublasLtMatrixLayoutCreate(&la, CUDA_R_64F, kpad, mpad, kpad);
        cublasLtMatrixLayoutCreate(&lb, CUDA_R_64F, kpad, npad, kpad);
        cublasLtMatrixLayoutCreate(&lc, CUDA_R_64F, mpad, npad, mpad);
    } else if (cx.be == OZG_FP8) {
        cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
        cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
        cublasLtMatrixLayoutCreate(&la, CUDA_R_8F_E4M3, kpad, mpad, 2 * kpad);
        cublasLtMatrixLayoutCreate(&lb, CUDA_R_8F_E4M3, kpad, npad, 2 * kpad);
        cublasLtMatrixLayoutCreate(&lc, CUDA_R_32F, mpad, npad, mpad);
    } else if (cx.be == OZG_FP16) {
        cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
        cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
        cublasLtMatrixLayoutCreate(&la, CUDA_R_16F, kpad, mpad, kpad);
        cublasLtMatrixLayoutCreate(&lb, CUDA_R_16F, kpad, npad, kpad);
        cublasLtMatrixLayoutCreate(&lc, CUDA_R_32F, mpad, npad, mpad);
    } else {
        cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32I, CUDA_R_32I);
        cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
        cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
        cublasLtMatrixLayoutCreate(&la, CUDA_R_8I, kpad, mpad, kpad);
        cublasLtMatrixLayoutCreate(&lb, CUDA_R_8I, kpad, npad, kpad);
        cublasLtMatrixLayoutCreate(&lc, CUDA_R_32I, mpad, npad, mpad);
    }

    for (int g = L - 1; g <= 2 * L - 2; g++) {
        int gi = g - (L - 1);
        tm.start();
        bool first = true;
        for (int ta = (g > L - 1 ? g - (L - 1) : 0); ta <= (g < L - 1 ? g : L - 1); ta++) {
            int tb = g - ta;
            if (cx.be == OZG_FP64) {
                double alpha = 1.0, beta = first ? 0.0 : 1.0;
                for (int l = 0; l < N; l++)
                    CB(cublasLtMatmul(cx.lt, op, &alpha,
                        cx.DA + ((size_t)ta * N + l) * strA, la,
                        cx.DB + ((size_t)tb * N + l) * strB, lb, &beta,
                        cx.CD + (size_t)l * strC, lc,
                        cx.CD + (size_t)l * strC, lc, nullptr, cx.ws, cx.wsz, 0));
            } else if (cx.be == OZG_FP8) {
                /* r r' = d0d0' + 17(d0d1' + d1d0') + 289 d1d1' */
                float alpha = 1.f, b0 = first ? 0.f : 1.f, b1 = 1.f;
                for (int l = 0; l < N; l++) {
                    const __nv_fp8_e4m3 *A0 = cx.EA + ((size_t)ta * N + l) * 2 * strA;
                    const __nv_fp8_e4m3 *A1 = A0 + kpad;
                    const __nv_fp8_e4m3 *B0 = cx.EB + ((size_t)tb * N + l) * 2 * strB;
                    const __nv_fp8_e4m3 *B1 = B0 + kpad;
                    float *W0 = cx.CF + (size_t)l * strC;
                    float *W1 = cx.CF + ((size_t)N + l) * strC;
                    float *W2 = cx.CF + ((size_t)2 * N + l) * strC;
                    CB(cublasLtMatmul(cx.lt, op, &alpha, A0, la, B0, lb, &b0,
                                      W0, lc, W0, lc, nullptr, cx.ws, cx.wsz, 0));
                    CB(cublasLtMatmul(cx.lt, op, &alpha, A0, la, B1, lb, &b0,
                                      W1, lc, W1, lc, nullptr, cx.ws, cx.wsz, 0));
                    CB(cublasLtMatmul(cx.lt, op, &alpha, A1, la, B0, lb, &b1,
                                      W1, lc, W1, lc, nullptr, cx.ws, cx.wsz, 0));
                    CB(cublasLtMatmul(cx.lt, op, &alpha, A1, la, B1, lb, &b0,
                                      W2, lc, W2, lc, nullptr, cx.ws, cx.wsz, 0));
                }
            } else if (cx.be == OZG_FP16) {
                float alpha = 1.f, beta = first ? 0.f : 1.f;
                for (int l = 0; l < N; l++)
                    CB(cublasLtMatmul(cx.lt, op, &alpha,
                        cx.HA + ((size_t)ta * N + l) * strA, la,
                        cx.HB + ((size_t)tb * N + l) * strB, lb, &beta,
                        cx.CF + (size_t)l * strC, lc,
                        cx.CF + (size_t)l * strC, lc, nullptr, cx.ws, cx.wsz, 0));
            } else {
                int32_t alpha = 1, beta = first ? 0 : 1;
                for (int l = 0; l < N; l++)
                    CB(cublasLtMatmul(cx.lt, op, &alpha,
                        cx.RA + ((size_t)ta * N + l) * strA, la,
                        cx.RB + ((size_t)tb * N + l) * strB, lb, &beta,
                        cx.C32 + (size_t)l * strC, lc,
                        cx.C32 + (size_t)l * strC, lc, nullptr, cx.ws, cx.wsz, 0));
            }
            first = false;
        }
        cx.t_gemm += tm.stop();
        tm.start();
        long E0 = (long)w * g - 2 * Q;
        if (cx.be == OZG_FP64)
            ozg_crt_acc<double><<<nblk((long)m * nn, TH), TH>>>(cx.CD, nullptr, 0,
                m, nn, mpad, strC, cx.dMods, cx.dYl, cx.dMl, cx.dP, N,
                cx.dmu, cx.dnu, E0, U, ldu, cx.nc, gi ? 1 : 0);
        else if (cx.be == OZG_FP8)
            ozg_crt_acc<float><<<nblk((long)m * nn, TH), TH>>>(nullptr, cx.CF, 17,
                m, nn, mpad, strC, cx.dMods, cx.dYl, cx.dMl, cx.dP, N,
                cx.dmu, cx.dnu, E0, U, ldu, cx.nc, gi ? 1 : 0);
        else if (cx.be == OZG_FP16)
            ozg_crt_acc<float><<<nblk((long)m * nn, TH), TH>>>(cx.CF, nullptr, 0,
                m, nn, mpad, strC, cx.dMods, cx.dYl, cx.dMl, cx.dP, N,
                cx.dmu, cx.dnu, E0, U, ldu, cx.nc, gi ? 1 : 0);
        else
            ozg_crt_acc<int32_t><<<nblk((long)m * nn, TH), TH>>>(cx.C32, nullptr, 0,
                m, nn, mpad, strC, cx.dMods, cx.dYl, cx.dMl, cx.dP, N,
                cx.dmu, cx.dnu, E0, U, ldu, cx.nc, gi ? 1 : 0);
        cx.t_crt += tm.stop();
    }
    cublasLtMatrixLayoutDestroy(la); cublasLtMatrixLayoutDestroy(lb);
    cublasLtMatrixLayoutDestroy(lc); cublasLtMatmulDescDestroy(op);
}

#endif // OZ2_GDTQ_CUH
