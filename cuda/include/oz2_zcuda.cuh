/* SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 Tomonori Kouya
 * Part of mpoz2 -- Multiple Precision Ozaki scheme II.
 * https://github.com/tkouya/mpoz2
 */
// oz2_zcuda.cuh -- complex multiple-precision GEMM and HERK on the GPU by
// Ozaki scheme II with the 2M method [Caday, arXiv:2609.05419].
//
//   C(M,N) = A(M,K) B(K,N)        oz2_zcuda_gemm<PB>()
//   C(n,n) = A(n,k) A(n,k)^H      oz2_zcuda_herk<PB>()
//
// on row-major device arrays of cu_fp::cu_fcomplex<PB>.  Everything below the
// complex layer is the GPU construction already in mpc_cuda_lu.cuh: the
// significand is cut into L chunks of w bits, each chunk is reduced modulo a
// set of prime-power moduli <= 256, the residues are multiplied exactly on the
// INT8 Tensor Cores through cuBLASLt (CUBLAS_COMPUTE_32I) and the products are
// reconstructed by an explicit CRT.
//
// What the complex layer adds
// ---------------------------
// Modulo a modulus whose prime factors are all = 1 (mod 4) there is a
// j with j^2 = -1, so x^2 + 1 = (x-j)(x+j) splits and one complex product
// becomes two *independent* real ones:
//
//     Ahat = Ar + j Ai,  Acheck = Ar - j Ai      (mod m)
//     Chat = Ahat Bhat,  Ccheck = Acheck Bcheck
//     Cr = (Chat + Ccheck)/2,  Ci = (Chat - Ccheck)/(2j)
//
// i.e. 2 INT8 GEMMs per (modulus, chunk pair) instead of Karatsuba's 3, and
// for HERK -- where Bhat = Acheck^T and Bcheck = Ahat^T -- ONE, because the
// second product is the transpose of the first.  No operand rearrangement is
// needed for that on the GPU: the residues of both A-side operands are laid
// out (k, m) column-major, which is exactly the layout cuBLASLt wants for the
// transposed right-hand side, so Chat = Ahat Acheck^T is a single TN matmul
// over the *same* buffer.
//
// The price is the modulus supply.  Of the 54 prime powers <= 256 that the
// GPU back-end uses, only 24 are built on a prime = 1 (mod 4):
//
//   241 233 229 197 193 181 173 169 157 149 137 125 113 109 101 97 89 73
//    61  53  41  37  29  17                       (160.5 bits in total)
//
// against 362.8 bits for the full set.  A pure-2M plan therefore has to cut
// the significand into more chunks (each chunk pair is a separate GEMM group,
// and there are L(L+1)/2 of them), so the 2/3 saving on the GEMM count is
// partly given back through a larger L.  OZ2Z_HYB avoids that by ordering the
// moduli 2M-capable first and paying 3 GEMMs only on the tail.
//
// Copyright (C) 2026 Tomonori Kouya
#ifndef OZ2_ZCUDA_CUH
#define OZ2_ZCUDA_CUH

#include "mpc_cuda_lu.cuh"
#include "mpc_cuda/cu_fcomplex.cuh"

using cu_fp::cu_fcomplex;

// ----------------------------------------------------------------- methods
enum oz2_zcuda_method {
    OZ2Z_4M  = 0,   // four real Ozaki-II GEMMs, independent exponents
    OZ2Z_3M  = 1,   // Karatsuba: 3 GEMM planes per (modulus, chunk pair)
    OZ2Z_2M  = 2,   // 2 planes; every modulus must admit sqrt(-1)
    OZ2Z_HYB = 3    // 2M where possible, 3M on the rest
};

static const char *oz2_zcuda_method_name(int m)
{
    switch (m) { case OZ2Z_4M: return "4M"; case OZ2Z_3M: return "3M";
                 case OZ2Z_2M: return "2M"; default: return "hyb"; }
}

// --------------------------------------------------------- host modular bits
static uint32_t oz2z_powmod_h(uint64_t a, uint64_t e, uint64_t m)
{
    uint64_t r = 1 % m; a %= m;
    while (e) { if (e & 1) r = r * a % m; a = a * a % m; e >>= 1; }
    return (uint32_t)r;
}
static uint32_t oz2z_invmod_h(uint32_t a, uint32_t m)
{
    long t = 0, nt = 1, r = m, nr = a % m;
    while (nr) { long q = r / nr;
        long tmp = t - q * nt; t = nt; nt = tmp;
        tmp = r - q * nr; r = nr; nr = tmp; }
    if (r != 1) return 0;
    return (uint32_t)(t < 0 ? t + m : t);
}
// a square root of -1 mod m (m a prime power), 0 if none
static uint32_t oz2z_sqrtm1_h(uint32_t m)
{
    if (m < 3) return 0;
    uint32_t p = m;
    for (uint32_t d = 2; (uint64_t)d * d <= m; d++) if (m % d == 0) { p = d; break; }
    if (p % 4 != 1) return 0;
    { uint32_t q = m; while (q % p == 0) q /= p; if (q != 1) return 0; }
    uint64_t j = 0;
    for (uint32_t a = 2; a < 1000; a++) {
        uint64_t z = oz2z_powmod_h(a, (p - 1) / 4, p);
        if (z * z % p == (uint64_t)p - 1) { j = z; break; }
    }
    if (!j) return 0;
    while (m != p) {                       // Hensel lift to the prime power
        uint64_t f = (j * j + 1) % m;
        if (f == 0) break;
        uint32_t inv = oz2z_invmod_h((uint32_t)((2 * j) % m), m);
        if (!inv) return 0;
        j = (j + m - f % m * inv % m) % m;
    }
    return (uint32_t)j;
}

// ------------------------------------------------------------- complex plan
struct ZPlan {
    Plan pl;                        // chunk plan (L, w, N, terms, Q)
    std::vector<uint32_t> mods;     // the N moduli, in the order used
    std::vector<uint32_t> jr, inv2, inv2j;
    std::vector<uint8_t>  two;      // 1 = this modulus runs the 2M plan
    std::vector<int> pofsA, pofsC;  // plane offsets (operands / outputs)
    int NOPA = 0, NOPC = 0;         // total planes per chunk
    int n2m = 0, n3m = 0;
    int method = OZ2Z_3M, herk = 0;
    int gemms_per_pair() const { return NOPC; }   // INT8 GEMMs per chunk pair
};

// The GPU modulus table, reordered 2M-capable first (each still a prime power
// <= 256, so a centered residue is one signed byte).
static void oz2z_order_mods(std::vector<uint32_t>& out, int only_2m)
{
    out.clear();
    for (int i = 0; i < 54; i++)
        if (oz2z_sqrtm1_h(MODS_BASE[i])) out.push_back(MODS_BASE[i]);
    if (only_2m) return;
    for (int i = 0; i < 54; i++)
        if (!oz2z_sqrtm1_h(MODS_BASE[i])) out.push_back(MODS_BASE[i]);
}

// Chunk plan for a complex product: same uniqueness condition as make_plan(),
// but the moduli are drawn from the (possibly restricted) complex table.
static ZPlan oz2z_make_plan(int p, int k, int method, int herk, int gextra = 0)
{
    ZPlan z; z.method = method; z.herk = herk;
    std::vector<uint32_t> pool;
    oz2z_order_mods(pool, method == OZ2Z_2M);
    const int npool = (int)pool.size();
    int slack = (int)ceil(log2(2.0 * k)) + 16 + gextra;
    for (int L = 1; L <= 160; L++) {
        int w = (p + slack + L - 1) / L;
        if (w > 176) continue;
        double need = 2.0 * w + log2((double)k) + log2((double)L) + 5.0;
        double acc = 0; int N = -1;
        for (int i = 0; i < npool; i++) {
            acc += log2((double)pool[i]);
            if (acc > need) { N = i + 1; break; }
        }
        if (N <= 0) continue;
        long kpad = ((long)k + 31) & ~31L;
        if (kpad * L * 128 * 128 >= (long)INT32_MAX) continue;
        z.pl = Plan{L, w, N, L * (L + 1) / 2, (long)w * L};
        z.mods.assign(pool.begin(), pool.begin() + N);
        z.jr.resize(N); z.inv2.resize(N); z.inv2j.resize(N); z.two.resize(N);
        z.pofsA.resize(N); z.pofsC.resize(N);
        int oa = 0, oc = 0;
        for (int l = 0; l < N; l++) {
            uint32_t m = z.mods[l];
            uint32_t j = (method == OZ2Z_3M || method == OZ2Z_4M) ? 0 : oz2z_sqrtm1_h(m);
            z.two[l] = j != 0;
            z.jr[l]  = j;
            z.inv2[l]  = j ? oz2z_invmod_h(2, m) : 0;
            z.inv2j[l] = j ? oz2z_invmod_h((uint32_t)((2ull * j) % m), m) : 0;
            if (j && (!z.inv2[l] || !z.inv2j[l])) { z.two[l] = 0; z.jr[l] = 0; }
            z.pofsA[l] = oa; z.pofsC[l] = oc;
            if (herk) { oa += 2; oc += z.two[l] ? 1 : 3; }
            else      { oa += z.two[l] ? 2 : 3; oc += z.two[l] ? 2 : 3; }
            if (z.two[l]) z.n2m++; else z.n3m++;
        }
        z.NOPA = oa; z.NOPC = oc;
        return z;
    }
    z.pl = Plan{0,0,0,0,0};
    return z;
}

// ---------------------------------------------------------------- kernels
// shared exponent of a complex row/column: the max over BOTH parts, because
// 2M and 3M mix them before the product (see oz2_complex.h).
template<int PB> __global__ void k_zmaxexp(const cu_fcomplex<PB>* base,
    long sIdx, long sScan, int nIdx, int nK, long* sh)
{
    GRID_STRIDE(e, (long)nIdx) {
        long mx = SHIFT_NONE;
        for (int h = 0; h < nK; h++) {
            const cu_fcomplex<PB>& a = base[e * sIdx + (long)h * sScan];
            if (!a.re.is_zero() && a.re.exp > mx) mx = a.re.exp;
            if (!a.im.is_zero() && a.im.exp > mx) mx = a.im.exp;
        }
        sh[e] = mx;
    }
}

__device__ static inline int zcenter(long v, int m)
{
    long r = v % m;
    if (r < 0) r += m;
    if (2 * r >= m) r -= m;
    return (int)r;
}

// S2+S3, complex: fixed-point -> balanced chunks -> per-modulus operands.
// GEMM: 2M writes (Ahat, Acheck), 3M writes (Ar, Ai, Ar+Ai).
// HERK: 2M writes (Ahat, Acheck), 3M writes (Ar, Ai) -- the cross term of the
//       Karatsuba plan is not used, the symmetry-aware formulation needs only
//       the two parts.
template<int PB> __global__ void k_zsplit_mod(const cu_fcomplex<PB>* base,
    long sIdx, long sScan, int nIdx, int nK, const long* sh,
    int L, int w, long Q, const uint32_t* mods, const uint32_t* jrv,
    const uint8_t* two, const int* pofs, int Nm, int NOPA, int herk,
    int8_t* R, size_t matStride, int ldR)
{
    const int N64 = cu_freal<PB>::N;
    GRID_STRIDE(e, (long)nIdx * nK) {
        int a1 = (int)(e / nK), kk = (int)(e % nK);
        cu_fcomplex<PB> a = base[(long)a1 * sIdx + (long)kk * sScan];
        long out0 = (long)a1 * ldR + kk;
        long shv = sh[a1];
        bool zr = a.re.is_zero() || shv == SHIFT_NONE;
        bool zi = a.im.is_zero() || shv == SHIFT_NONE;
        long offr = zr ? 0 : ((long)N64 * 64 - Q + (shv - a.re.exp));
        long offi = zi ? 0 : ((long)N64 * 64 - Q + (shv - a.im.exp));
        int cr = 0, ci = 0;                       // per-part balancing carries
        for (int t = 0; t < L; t++) {
            cu_limb ur[3] = {0,0,0}, ui[3] = {0,0,0};
            int nr = 0, ni = 0;
            if (!zr) chunk_extract<PB>(a.re, offr, w, t, L, cr, ur, nr);
            if (!zi) chunk_extract<PB>(a.im, offi, w, t, L, ci, ui, ni);
            int sar = zr ? 0 : a.re.sign * (nr ? -1 : 1);
            int sai = zi ? 0 : a.im.sign * (ni ? -1 : 1);
            for (int l = 0; l < Nm; l++) {
                uint32_t m = mods[l];
                int rr = sar ? sym_mod(ur, sar, m) : 0;
                int ri = sai ? sym_mod(ui, sai, m) : 0;
                size_t pb = (size_t)t * NOPA + pofs[l];
                if (two[l]) {
                    long ja = (long)jrv[l] * ri;
                    R[(pb + 0) * matStride + out0] = (int8_t)zcenter(rr + ja, m);
                    R[(pb + 1) * matStride + out0] = (int8_t)zcenter(rr - ja, m);
                } else {
                    R[(pb + 0) * matStride + out0] = (int8_t)rr;
                    R[(pb + 1) * matStride + out0] = (int8_t)ri;
                    if (!herk)
                        R[(pb + 2) * matStride + out0] =
                            (int8_t)zcenter((long)rr + ri, m);
                }
            }
        }
    }
}

// CRT of one residue sum: D (LPC limbs) and the fractional estimate `frac`
// -> the signed integer S, as a cu_freal at weight 2^e_ij.  Returns false if
// the value is zero.  Lifted verbatim from k_crt_acc()'s tail so that the
// complex kernel can run it twice (real and imaginary part).
template<int PB> __device__ static inline bool zcrt_finish(
    const cu_limb D[LPC], double frac, const uint64_t* Pbig, long e_ij,
    cu_freal<PB>& out)
{
    cu_limb muq = (cu_limb)(frac + 0.5);
    cu_limb QP[LPC]; cu_limb carry = 0;
    for (int u = 0; u < LPC; u++) {
        cu_limb hi = __umul64hi(Pbig[u], muq), lo = Pbig[u] * muq;
        cu_limb s = lo + carry; hi += (s < lo);
        QP[u] = s; carry = hi;
    }
    int cmp = 0;
    for (int u = LPC - 1; u >= 0; u--)
        if (D[u] != QP[u]) { cmp = D[u] > QP[u] ? 1 : -1; break; }
    if (cmp == 0) return false;
    const cu_limb *X = cmp > 0 ? D : QP, *Y = cmp > 0 ? QP : D;
    cu_limb S[LPC]; cu_limb br = 0;
    for (int u = 0; u < LPC; u++) {
        cu_limb s1 = X[u] - Y[u]; cu_limb b1 = X[u] < Y[u];
        cu_limb s2 = s1 - br;     cu_limb b2 = s1 < br;
        S[u] = s2; br = b1 | b2;
    }
    int hl = -1;
    for (int u = LPC - 1; u >= 0; u--) if (S[u]) { hl = u; break; }
    if (hl < 0) return false;
    int top = 63; while (!((S[hl] >> top) & 1)) top--;
    int msb = hl * 64 + top;
    out = cu_freal<PB>::finalize(S, LPC, msb, e_ij + msb, 0, 0, cmp > 0 ? 1 : -1);
    return true;
}

// S5+S6, complex: the INT8 GEMM outputs of one chunk-pair group -> residues of
// Cr and Ci -> two CRT reconstructions -> accumulate into U.
template<int PB> __global__ void k_zcrt_acc(const int32_t* C32,
    int m_, int nn, int mpad, size_t cStride,
    const uint32_t* mods, const uint32_t* yl, const uint64_t* Ml,
    const uint64_t* Pbig, const uint32_t* inv2v, const uint32_t* inv2jv,
    const uint8_t* two, const int* pofsC, int Nm, int herk,
    const long* mu, const long* nu, long E0, cu_fcomplex<PB>* U, int ldu)
{
    GRID_STRIDE(e, (long)m_ * nn) {
        int i = (int)(e % m_), j = (int)(e / m_);
        cu_limb Dr[LPC] = {0,0,0,0,0,0}, Di[LPC] = {0,0,0,0,0,0};
        double fr = 0.0, fi = 0.0;
        const size_t oij = (size_t)j * mpad + i, oji = (size_t)i * mpad + j;
        for (int l = 0; l < Nm; l++) {
            const uint32_t mm = mods[l];
            const size_t p0 = (size_t)pofsC[l] * cStride;
            long cr, cio;
            if (two[l]) {
                long hp, hm;
                if (herk) {                       // one product, plus its transpose
                    hp = C32[p0 + oij];
                    hm = C32[p0 + oji];
                } else {
                    hp = C32[p0 + oij];
                    hm = C32[p0 + cStride + oij];
                }
                long a = hp % (long)mm; if (a < 0) a += mm;
                long b = hm % (long)mm; if (b < 0) b += mm;
                long s = a + b; if (s >= mm) s -= mm;
                long d = a - b; if (d < 0) d += mm;
                cr  = s * inv2v[l]  % mm;
                cio = d * inv2jv[l] % mm;
            } else if (herk) {                    // P1 = Ar Ar^T, P2 = Ai Ai^T,
                long p1 = C32[p0 + oij];          // P3 = Ai Ar^T
                long p2 = C32[p0 + cStride + oij];
                long p3 = C32[p0 + 2 * cStride + oij];
                long p3t = C32[p0 + 2 * cStride + oji];
                cr  = (p1 + p2) % (long)mm; if (cr  < 0) cr  += mm;
                cio = (p3 - p3t) % (long)mm; if (cio < 0) cio += mm;
            } else {                              // Karatsuba
                long t1 = C32[p0 + oij];
                long t2 = C32[p0 + cStride + oij];
                long t3 = C32[p0 + 2 * cStride + oij];
                cr  = (t1 - t2) % (long)mm;      if (cr  < 0) cr  += mm;
                cio = (t3 - t1 - t2) % (long)mm; if (cio < 0) cio += mm;
            }
            cu_limb tr = ((cu_limb)cr  * yl[l]) % mm;
            cu_limb ti = ((cu_limb)cio * yl[l]) % mm;
            if (tr) {
                fr += (double)tr / (double)mm;
                cu_limb carry = 0;
                for (int u = 0; u < LPC; u++) {
                    cu_limb v = Ml[(size_t)l * LPC + u];
                    cu_limb hi = __umul64hi(v, tr), lo = v * tr;
                    cu_limb s = Dr[u] + lo; cu_limb c1 = (s < lo);
                    s += carry; c1 += (s < carry);
                    Dr[u] = s; carry = hi + c1;
                }
            }
            if (ti) {
                fi += (double)ti / (double)mm;
                cu_limb carry = 0;
                for (int u = 0; u < LPC; u++) {
                    cu_limb v = Ml[(size_t)l * LPC + u];
                    cu_limb hi = __umul64hi(v, ti), lo = v * ti;
                    cu_limb s = Di[u] + lo; cu_limb c1 = (s < lo);
                    s += carry; c1 += (s < carry);
                    Di[u] = s; carry = hi + c1;
                }
            }
        }
        const long e_ij = mu[i] + nu[j] + E0;
        cu_freal<PB> v;
        cu_fcomplex<PB>& z = U[(size_t)i * ldu + j];
        if (zcrt_finish<PB>(Dr, fr, Pbig, e_ij, v)) z.re = dadd<PB>(z.re, v);
        if (zcrt_finish<PB>(Di, fi, Pbig, e_ij, v)) z.im = dadd<PB>(z.im, v);
    }
}

template<int PB> __global__ void k_zzero(cu_fcomplex<PB>* U, long cnt)
{ GRID_STRIDE(e, cnt) { U[e].re.set_zero(); U[e].im.set_zero(); } }

// real/imaginary part of a complex matrix -> a plain cu_freal matrix (4M)
template<int PB> __global__ void k_zpart(const cu_fcomplex<PB>* A, long lda,
    cu_freal<PB>* out, long ldo, int rows, int cols, int imag, int neg)
{
    GRID_STRIDE(e, (long)rows * cols) {
        int i = (int)(e / cols), j = (int)(e % cols);
        cu_freal<PB> v = imag ? A[(long)i * lda + j].im : A[(long)i * lda + j].re;
        if (neg && !v.is_zero()) v.sign = -v.sign;
        out[(long)i * ldo + j] = v;
    }
}
template<int PB> __global__ void k_zmerge(cu_fcomplex<PB>* C, long ldc,
    const cu_freal<PB>* Ur, const cu_freal<PB>* Ui, long ldu, int rows, int cols)
{
    GRID_STRIDE(e, (long)rows * cols) {
        int i = (int)(e / cols), j = (int)(e % cols);
        C[(long)i * ldc + j].re = Ur[(long)i * ldu + j];
        C[(long)i * ldc + j].im = Ui[(long)i * ldu + j];
    }
}

// ------------------------------------------------------------------ context
template<int PB>
struct oz2_zcuda_ctx {
    ZPlan zp;
    Crt crt;
    int method = OZ2Z_2M, herk = 0;
    int kpad = 0, mpadmax = 0, npadmax = 0;
    uint32_t *dMods = nullptr, *dYl = nullptr, *dJ = nullptr,
             *dInv2 = nullptr, *dInv2j = nullptr;
    uint8_t  *dTwo = nullptr;
    int      *dPofsA = nullptr, *dPofsC = nullptr;
    uint64_t *dMl = nullptr, *dP = nullptr;
    long *dmu = nullptr, *dnu = nullptr;
    int8_t *RA = nullptr, *RB = nullptr;
    int32_t *C32 = nullptr;
    cublasLtHandle_t lt = nullptr;
    void *ws = nullptr; size_t wsz = 32u << 20;
    // 4M scratch
    OzakiCtx<PB> cx4;  int have4 = 0;
    cu_freal<PB> *dAr = nullptr, *dAi = nullptr, *dBr = nullptr, *dBi = nullptr,
                 *dUr = nullptr, *dUi = nullptr;
    float t_conv = 0, t_gemm = 0, t_crt = 0;

    bool setup(int mth, int p_bits, int mmax, int nmax, int K, int is_herk = 0,
               int gextra = 0)
    {
        method = mth; herk = is_herk;
        kpad    = (K    + 31) & ~31;
        mpadmax = (mmax + 31) & ~31;
        npadmax = (nmax + 31) & ~31;
        if (method == OZ2Z_4M) {                  // four real Ozaki-II GEMMs
            Plan pl = make_plan(p_bits, K, gextra);
            if (pl.L == 0) return false;
            Crt c4 = make_crt(pl.N, MODS_BASE);
            cx4.setup(pl, c4, K, mmax, nmax);
            have4 = 1;
            zp.pl = pl; zp.method = method;
            CK(cudaMalloc(&dAr, (size_t)mmax * K * sizeof(cu_freal<PB>)));
            CK(cudaMalloc(&dAi, (size_t)mmax * K * sizeof(cu_freal<PB>)));
            CK(cudaMalloc(&dBr, (size_t)K * nmax * sizeof(cu_freal<PB>)));
            CK(cudaMalloc(&dBi, (size_t)K * nmax * sizeof(cu_freal<PB>)));
            CK(cudaMalloc(&dUr, (size_t)mmax * nmax * sizeof(cu_freal<PB>)));
            CK(cudaMalloc(&dUi, (size_t)mmax * nmax * sizeof(cu_freal<PB>)));
            return true;
        }
        zp = oz2z_make_plan(p_bits, K, method, herk, gextra);
        if (zp.pl.L == 0) return false;
        crt = make_crt(zp.pl.N, zp.mods.data());
        const int N = zp.pl.N, L = zp.pl.L;
        CK(cudaMalloc(&dMods, N * 4));  CK(cudaMalloc(&dYl, N * 4));
        CK(cudaMalloc(&dJ, N * 4));     CK(cudaMalloc(&dInv2, N * 4));
        CK(cudaMalloc(&dInv2j, N * 4)); CK(cudaMalloc(&dTwo, N));
        CK(cudaMalloc(&dPofsA, N * 4)); CK(cudaMalloc(&dPofsC, N * 4));
        CK(cudaMalloc(&dMl, (size_t)N * LPC * 8)); CK(cudaMalloc(&dP, LPC * 8));
        CK(cudaMemcpy(dMods, crt.mods.data(), N * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dYl,   crt.yl.data(),   N * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dJ,    zp.jr.data(),    N * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dInv2, zp.inv2.data(),  N * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dInv2j,zp.inv2j.data(), N * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dTwo,  zp.two.data(),   N,     cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dPofsA,zp.pofsA.data(), N * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dPofsC,zp.pofsC.data(), N * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dMl,   crt.Ml.data(), (size_t)N * LPC * 8, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dP,    crt.P.data(),  (size_t)LPC * 8,     cudaMemcpyHostToDevice));
        CK(cudaMalloc(&dmu, (size_t)mmax * 8));
        CK(cudaMalloc(&dnu, (size_t)nmax * 8));
        CK(cudaMalloc(&RA, (size_t)L * zp.NOPA * kpad * mpadmax));
        if (!herk) CK(cudaMalloc(&RB, (size_t)L * zp.NOPA * kpad * npadmax));
        CK(cudaMalloc(&C32, (size_t)zp.NOPC * mpadmax * npadmax * 4));
        cublasLtCreate(&lt);
        CK(cudaMalloc(&ws, wsz));
        return true;
    }
    void teardown()
    {
        if (have4) { cx4.teardown();
            cudaFree(dAr); cudaFree(dAi); cudaFree(dBr); cudaFree(dBi);
            cudaFree(dUr); cudaFree(dUi); have4 = 0; return; }
        cudaFree(dMods); cudaFree(dYl); cudaFree(dJ); cudaFree(dInv2);
        cudaFree(dInv2j); cudaFree(dTwo); cudaFree(dPofsA); cudaFree(dPofsC);
        cudaFree(dMl); cudaFree(dP); cudaFree(dmu); cudaFree(dnu);
        cudaFree(RA); if (RB) cudaFree(RB); cudaFree(C32); cudaFree(ws);
        if (lt) cublasLtDestroy(lt);
        lt = nullptr; RA = RB = nullptr; C32 = nullptr;
    }
    // diagnostics
    int chunks()  const { return zp.pl.L; }
    int moduli()  const { return zp.pl.L ? zp.pl.N : cx4.pl.N; }
    int n2m()     const { return zp.n2m; }
    int n3m()     const { return zp.n3m; }
    // INT8 GEMM calls per invocation
    long gemm_calls() const
    {
        if (method == OZ2Z_4M)
            return 4L * cx4.pl.terms * cx4.pl.N;
        return (long)zp.pl.terms * zp.NOPC;
    }
};

// --------------------------------------------------------------- the driver
// C(M,N) = A(M,K) B(K,N)  (herk = 0) or  C(n,n) = A(n,k) A^H  (herk = 1).
template<int PB>
static void oz2_zcuda_run(oz2_zcuda_ctx<PB>& cx,
                          const cu_fcomplex<PB>* dA, long lda,
                          const cu_fcomplex<PB>* dB, long ldb,
                          cu_fcomplex<PB>* dC, long ldc,
                          int M, int N, int K)
{
    const ZPlan& zp = cx.zp;
    const int L = zp.pl.L, w = zp.pl.w, Nm = zp.pl.N;
    const long Q = zp.pl.Q;
    const int mpad = (M + 31) & ~31, npad = (N + 31) & ~31, kpad = cx.kpad;
    const size_t strA = (size_t)kpad * mpad, strB = (size_t)kpad * npad;
    const size_t strC = (size_t)mpad * npad;
    const int TH = 128;
    OzTimer tm;

    k_zzero<PB><<<nblk((long)M * ldc, TH), TH>>>(dC, (long)M * ldc);

    // ---- S1-S3: shared exponents, chunking, per-modulus operands ----
    tm.start();
    CK(cudaMemset(cx.RA, 0, (size_t)L * zp.NOPA * strA));
    if (!cx.herk) CK(cudaMemset(cx.RB, 0, (size_t)L * zp.NOPA * strB));
    k_zmaxexp<PB><<<nblk(M, TH), TH>>>(dA, lda, 1, M, K, cx.dmu);
    k_zsplit_mod<PB><<<nblk((long)M * K, TH), TH>>>(dA, lda, 1, M, K, cx.dmu,
        L, w, Q, cx.dMods, cx.dJ, cx.dTwo, cx.dPofsA, Nm, zp.NOPA, cx.herk,
        cx.RA, strA, kpad);
    if (cx.herk) {
        // B = A^H shares A's row exponents, and its residues are A's: see the
        // header comment -- no second conversion and no transpose is needed.
        CK(cudaMemcpy(cx.dnu, cx.dmu, (size_t)M * 8, cudaMemcpyDeviceToDevice));
    } else {
        // B is read column-wise: (j,h) -> B[h*ldb + j]
        k_zmaxexp<PB><<<nblk(N, TH), TH>>>(dB, 1, ldb, N, K, cx.dnu);
        k_zsplit_mod<PB><<<nblk((long)N * K, TH), TH>>>(dB, 1, ldb, N, K, cx.dnu,
            L, w, Q, cx.dMods, cx.dJ, cx.dTwo, cx.dPofsA, Nm, zp.NOPA, 0,
            cx.RB, strB, kpad);
    }
    cx.t_conv += tm.stop();

    // ---- cuBLASLt descriptors (INT8 -> INT32, TN) ----
    cublasLtMatmulDesc_t op;
    cublasLtMatrixLayout_t la, lb, lc;
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32I, CUDA_R_32I);
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    cublasLtMatrixLayoutCreate(&la, CUDA_R_8I,  kpad, mpad, kpad);
    cublasLtMatrixLayoutCreate(&lb, CUDA_R_8I,  kpad, npad, kpad);
    cublasLtMatrixLayoutCreate(&lc, CUDA_R_32I, mpad, npad, mpad);

    const int8_t *Bbase = cx.herk ? cx.RA : cx.RB;
    const size_t strBB  = cx.herk ? strA : strB;

    for (int g = L - 1; g <= 2 * L - 2; g++) {
        tm.start();
        bool first = true;
        for (int ta = (g > L - 1 ? g - (L - 1) : 0); ta <= (g < L - 1 ? g : L - 1); ta++) {
            int tb = g - ta;
            int32_t alpha = 1, beta = first ? 0 : 1;
            for (int l = 0; l < Nm; l++) {
                const size_t a0 = ((size_t)ta * zp.NOPA + zp.pofsA[l]) * strA;
                const size_t b0 = ((size_t)tb * zp.NOPA + zp.pofsA[l]) * strBB;
                const size_t c0 = (size_t)zp.pofsC[l] * strC;
                if (zp.two[l]) {
                    if (cx.herk) {
                        // Chat = Ahat_ta Acheck_tb^T : one matmul
                        CB(cublasLtMatmul(cx.lt, op, &alpha,
                              cx.RA + a0, la, Bbase + b0 + strBB, lb, &beta,
                              cx.C32 + c0, lc, cx.C32 + c0, lc, nullptr,
                              cx.ws, cx.wsz, 0));
                    } else {
                        for (int q = 0; q < 2; q++)
                            CB(cublasLtMatmul(cx.lt, op, &alpha,
                                  cx.RA + a0 + (size_t)q * strA, la,
                                  Bbase + b0 + (size_t)q * strBB, lb, &beta,
                                  cx.C32 + c0 + (size_t)q * strC, lc,
                                  cx.C32 + c0 + (size_t)q * strC, lc, nullptr,
                                  cx.ws, cx.wsz, 0));
                    }
                } else if (cx.herk) {
                    // P1 = Ar Ar^T, P2 = Ai Ai^T, P3 = Ai Ar^T
                    const int aq[3] = {0, 1, 1}, bq[3] = {0, 1, 0};
                    for (int q = 0; q < 3; q++)
                        CB(cublasLtMatmul(cx.lt, op, &alpha,
                              cx.RA + a0 + (size_t)aq[q] * strA, la,
                              Bbase + b0 + (size_t)bq[q] * strBB, lb, &beta,
                              cx.C32 + c0 + (size_t)q * strC, lc,
                              cx.C32 + c0 + (size_t)q * strC, lc, nullptr,
                              cx.ws, cx.wsz, 0));
                } else {
                    for (int q = 0; q < 3; q++)
                        CB(cublasLtMatmul(cx.lt, op, &alpha,
                              cx.RA + a0 + (size_t)q * strA, la,
                              Bbase + b0 + (size_t)q * strBB, lb, &beta,
                              cx.C32 + c0 + (size_t)q * strC, lc,
                              cx.C32 + c0 + (size_t)q * strC, lc, nullptr,
                              cx.ws, cx.wsz, 0));
                }
            }
            first = false;
        }
        cx.t_gemm += tm.stop();

        tm.start();
        long E0 = (long)w * g - 2 * Q;
        k_zcrt_acc<PB><<<nblk((long)M * N, TH), TH>>>(cx.C32, M, N, mpad, strC,
            cx.dMods, cx.dYl, cx.dMl, cx.dP, cx.dInv2, cx.dInv2j, cx.dTwo,
            cx.dPofsC, Nm, cx.herk, cx.dmu, cx.dnu, E0, dC, ldc);
        cx.t_crt += tm.stop();
    }
    cublasLtMatrixLayoutDestroy(la); cublasLtMatrixLayoutDestroy(lb);
    cublasLtMatrixLayoutDestroy(lc); cublasLtMatmulDescDestroy(op);
}

// 4M: four real Ozaki-II GEMMs with independent exponents per part.
template<int PB>
static void oz2_zcuda_gemm_4m(oz2_zcuda_ctx<PB>& cx,
                              const cu_fcomplex<PB>* dA, long lda,
                              const cu_fcomplex<PB>* dB, long ldb,
                              cu_fcomplex<PB>* dC, long ldc,
                              int M, int N, int K)
{
    const int TH = 128;
    k_zpart<PB><<<nblk((long)M * K, TH), TH>>>(dA, lda, cx.dAr, K, M, K, 0, 0);
    k_zpart<PB><<<nblk((long)M * K, TH), TH>>>(dA, lda, cx.dAi, K, M, K, 1, 0);
    k_zpart<PB><<<nblk((long)K * N, TH), TH>>>(dB, ldb, cx.dBr, N, K, N, 0, 0);
    k_zpart<PB><<<nblk((long)K * N, TH), TH>>>(dB, ldb, cx.dBi, N, K, N, 1, 0);
    k_zeroF<PB><<<nblk((long)M * N, TH), TH>>>(cx.dUr, (long)M * N);
    k_zeroF<PB><<<nblk((long)M * N, TH), TH>>>(cx.dUi, (long)M * N);
    // Cr = Ar Br - Ai Bi : the subtraction is folded into the operand sign
    ozaki_gemm_acc<PB>(cx.cx4, cx.dAr, K, 1, cx.dBr, 1, N, M, N, K, cx.dUr, N);
    k_zpart<PB><<<nblk((long)K * N, TH), TH>>>(dB, ldb, cx.dBi, N, K, N, 1, 1);
    ozaki_gemm_acc<PB>(cx.cx4, cx.dAi, K, 1, cx.dBi, 1, N, M, N, K, cx.dUr, N);
    k_zpart<PB><<<nblk((long)K * N, TH), TH>>>(dB, ldb, cx.dBi, N, K, N, 1, 0);
    // Ci = Ar Bi + Ai Br
    ozaki_gemm_acc<PB>(cx.cx4, cx.dAr, K, 1, cx.dBi, 1, N, M, N, K, cx.dUi, N);
    ozaki_gemm_acc<PB>(cx.cx4, cx.dAi, K, 1, cx.dBr, 1, N, M, N, K, cx.dUi, N);
    k_zmerge<PB><<<nblk((long)M * N, TH), TH>>>(dC, ldc, cx.dUr, cx.dUi, N, M, N);
    cx.t_conv = cx.cx4.t_conv; cx.t_gemm = cx.cx4.t_gemm; cx.t_crt = cx.cx4.t_crt;
}

// C(M,N) = A(M,K) * B(K,N), row-major device arrays of cu_fcomplex<PB>.
template<int PB>
static void oz2_zcuda_gemm(oz2_zcuda_ctx<PB>& cx,
                           const cu_fcomplex<PB>* dA, long lda,
                           const cu_fcomplex<PB>* dB, long ldb,
                           cu_fcomplex<PB>* dC, long ldc,
                           int M, int N, int K)
{
    if (cx.method == OZ2Z_4M) oz2_zcuda_gemm_4m<PB>(cx, dA, lda, dB, ldb, dC, ldc, M, N, K);
    else                      oz2_zcuda_run<PB>(cx, dA, lda, dB, ldb, dC, ldc, M, N, K);
}

// C(n,n) = A(n,k) A(n,k)^H, written in full.
template<int PB>
static void oz2_zcuda_herk(oz2_zcuda_ctx<PB>& cx,
                           const cu_fcomplex<PB>* dA, long lda,
                           cu_fcomplex<PB>* dC, long ldc, int n, int k)
{
    oz2_zcuda_run<PB>(cx, dA, lda, nullptr, 0, dC, ldc, n, n, k);
}

#endif // OZ2_ZCUDA_CUH
