/* SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 Tomonori Kouya
 * Part of mpoz2 -- Multiple Precision Ozaki scheme II.
 * https://github.com/tkouya/mpoz2
 */
// mpc_cuda_lu.cuh
//
// mpc_cuda の固定精度型 cu_fp::cu_freal<PB> による GPU 多倍長 LU 分解の実装。
//   ・lu_normal<PB>  : ノーマルに並列化した右向き非ブロック化 LU
//   ・lu_ozaki<PB>   : Ozaki スキーム II（Schur 更新を INT8 GEMM + CRT で）
// mpc_cuda_lu.cu（CLI）と ozaki_bench.cu（B7/B8 実測）の両方から include する。
// アルゴリズムの設計メモは mpc_cuda_lu.cu の冒頭コメントを参照。
//
// Copyright (C) 2026 Tomonori Kouya

#ifndef MPC_CUDA_LU_CUH
#define MPC_CUDA_LU_CUH

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <climits>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cublasLt.h>

#include "mpc_cuda/cu_freal.cuh"   // cu_fp::cu_freal<PB>
#include "mpc_cuda/cu_fmath.cuh"   // cu_fp::cu_fdiv

using cu_fp::cu_freal;
using cu_fp::cu_limb;

#ifndef CK
#define CK(x)  do { cudaError_t e_=(x); if(e_!=cudaSuccess){ \
  printf("CUDA %s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(e_)); exit(1);} } while(0)
#endif
#ifndef CB
#define CB(x)  do { cublasStatus_t s_=(x); if(s_!=CUBLAS_STATUS_SUCCESS){ \
  printf("cuBLAS %s:%d status=%d\n",__FILE__,__LINE__,(int)s_); exit(1);} } while(0)
#endif

// ---------------------------------------------------------------- 計時
struct OzTimer {
  cudaEvent_t a, b;
  OzTimer(){ cudaEventCreate(&a); cudaEventCreate(&b); }
  ~OzTimer(){ cudaEventDestroy(a); cudaEventDestroy(b); }
  void start(){ cudaEventRecord(a); }
  float stop(){ cudaEventRecord(b); cudaEventSynchronize(b);
                float ms; cudaEventElapsedTime(&ms,a,b); return ms; }
};

// ======================================================================
//  法の集合・分割計画・CRT 前計算（ホスト側）
// ======================================================================

// 256 以下の互いに素な法（各素数の最大冪）、合計 362.8 bit（ozaki2_mp.py と同一）
static const uint32_t MODS_BASE[54] = {
  256,243,169,125,121,49,251,241,239,233,229,227,
  223,211,199,197,193,191,181,179,173,167,163,157,151,149,139,137,131,127,
  113,109,107,103,101,97,89,83,79,73,71,67,61,59,53,47,43,41,37,31,29,23,19,17};

// FP4 (E2M1) バックエンド用の法集合。E2M1 の 2 倍は整数集合
// D = {0,±1,±2,±3,±4,±6,±8} をなし、balanced base-13 の冗長 2 桁
// r = 13 d1 + d0 (d0,d1 in D) で表現できる連続範囲は |r| <= 56
// （±5, ±7 桁は隣接桁のキャリー 5=13-8, 7=13-6 で代替；13*5, 13*7 の
//   窓が欠けるため 57 以上に穴が開く）。したがって法は 113 以下に制限
// される。互いに素な素数冪 30 本、合計容量 168.1 bit（INT8 の約半分）。
static const uint32_t MODS_FP4[30] = {
  113,109,107,103,101,97,89,83,81,79,73,71,67,64,61,59,
  53,49,47,43,41,37,31,29,25,23,19,17,13,11};

enum { LPC = 6 };         // CRT 復元整数の limb 数（384 bit >= 容量 362.8 bit + 余裕）
enum { SHIFT_NONE = LONG_MIN/4 };  // 全零行/列の共通指数の番兵

struct Plan { int L, w, N, terms; long Q; int fp4 = 0; };

// balanced base-13 冗長 2 桁分解表: a in [0,56] -> (d0,d1), 13*d1+d0 = a
static void fp4_digit_tables(int8_t d0t[57], int8_t d1t[57])
{
  static const int DS[7] = {0,1,2,3,4,6,8};
  for (int a = 0; a <= 56; a++) {
    bool found = false;
    for (int i1 = 0; i1 < 7 && !found; i1++)
      for (int s1 = 1; s1 >= -1 && !found; s1 -= 2)
        for (int i0 = 0; i0 < 7 && !found; i0++)
          for (int s0 = 1; s0 >= -1 && !found; s0 -= 2) {
            int d1 = s1*DS[i1], d0 = s0*DS[i0];
            if (13*d1 + d0 == a) { d0t[a] = (int8_t)d0; d1t[a] = (int8_t)d1; found = true; }
          }
    if (!found) { printf("fp4 digit table: %d が分解不能\n", a); exit(1); }
  }
}

// 桁 d in {0,±1,±2,±3,±4,±6,±8} -> E2M1 ニブル（値 d/2 を符号化）
__host__ __device__ static inline uint8_t fp4_enc(int d)
{
  int a = d < 0 ? -d : d;
  uint8_t c;
  switch (a) { case 0: c = 0; break; case 1: c = 1; break; case 2: c = 2; break;
               case 3: c = 3; break; case 4: c = 4; break; case 6: c = 5; break;
               default: c = 6; }                     /* 8 -> 4.0 */
  return (uint8_t)(c | (d < 0 ? 8 : 0));
}

// p ビット精度、内側次元 k の Schur 更新に対する limb 分割計画。
// gextra: grading（行/列内の桁落ち・スケール差）への追加ガードビット。
// Hilbert/Lotkin 型のように 1 ブロック消去で ~5n_b bit 桁落ちする行列では、
// 固定小数点幅 Q をその分広げないと Schur 要素の相対精度が落ちる。
static Plan make_plan(int p, int k, int gextra = 0)
{
  int slack = (int)ceil(log2(2.0*k)) + 16 + gextra;  // 固定小数点の下位ガード
  for (int L = 1; L <= 160; L++) {
    int w = (p + slack + L - 1) / L;
    if (w > 176) continue;                       // チャンクは 3 limb (192bit) 以内
    // 一意性条件: P > 2 |S_g|, |S_g| <= k * L * 2^{2w}
    double need = 2.0*w + log2((double)k) + log2((double)L) + 5.0;
    double acc = 0; int N = -1;
    for (int i = 0; i < 54; i++) {
      acc += log2((double)MODS_BASE[i]);
      if (acc > need) { N = i + 1; break; }
    }
    if (N > 0) {
      // int32 GEMM 累積の非オーバーフロー確認（対称剰余 |r|<=128）
      long kpad = ((long)k + 31) & ~31L;
      if (kpad * L * 128 * 128 < (long)INT32_MAX)
        return Plan{L, w, N, L*(L+1)/2, (long)w*L};
    }
  }
  return Plan{0,0,0,0,0};
}

// FP4 (E2M1) バックエンドの分割計画。法 <= 113（容量 168 bit）なので
// チャンク幅は w <= 77 に縮み、同じ p でも L と GEMM 本数が増える。
// 追加条件: FP32 蓄積の厳密性 kpad * 2L * 64 < 2^24（積 |d d'| <= 64、
// 交差バッファ W1 は 1 対あたり 2 回累積）。
static Plan make_plan_fp4(int p, int k, int gextra = 0)
{
  int slack = (int)ceil(log2(2.0*k)) + 16 + gextra;
  for (int L = 1; L <= 256; L++) {
    int w = (p + slack + L - 1) / L;
    if (w > 77) continue;
    double need = 2.0*w + log2((double)k) + log2((double)L) + 5.0;
    double acc = 0; int N = -1;
    for (int i = 0; i < 30; i++) {
      acc += log2((double)MODS_FP4[i]);
      if (acc > need) { N = i + 1; break; }
    }
    if (N > 0) {
      long kpad = ((long)k + 31) & ~31L;
      if (kpad * 2L * L * 64 < (1L << 24))
        return Plan{L, w, N, L*(L+1)/2, (long)w*L, 1};
    }
  }
  return Plan{0,0,0,0,0,1};
}

// ---- 小さなホスト多倍長（CRT 定数 P, M_l = P/p_l, y_l = M_l^{-1} mod p_l）----
static void big_mul_small(uint64_t* w, uint32_t m)
{
  unsigned __int128 c = 0;
  for (int i = 0; i < LPC; i++) { c += (unsigned __int128)w[i] * m; w[i] = (uint64_t)c; c >>= 64; }
  if (c) { printf("CRT: P が %d limb を超過\n", LPC); exit(1); }
}
static uint32_t big_divmod_small(uint64_t* q, const uint64_t* x, uint32_t m)
{
  unsigned __int128 r = 0;
  for (int i = LPC-1; i >= 0; i--) { r = (r << 64) | x[i]; q[i] = (uint64_t)(r / m); r %= m; }
  return (uint32_t)r;
}
static uint32_t inv_mod(uint32_t a, uint32_t m)
{
  long t = 0, nt = 1, r = m, nr = a % m;
  while (nr) { long qq = r / nr;
    long tmp = t - qq*nt; t = nt; nt = tmp;
    tmp = r - qq*nr; r = nr; nr = tmp; }
  if (r != 1) { printf("CRT: 逆元なし a=%u m=%u\n", a, m); exit(1); }
  return (uint32_t)(t < 0 ? t + m : t);
}

struct Crt {
  std::vector<uint32_t> mods, yl;
  std::vector<uint64_t> Ml;       // N * LPC
  std::vector<uint64_t> P;        // LPC
};
static Crt make_crt(int N, const uint32_t* base = MODS_BASE)
{
  Crt c;
  c.mods.assign(base, base + N);
  c.P.assign(LPC, 0); c.P[0] = 1;
  for (int l = 0; l < N; l++) big_mul_small(c.P.data(), c.mods[l]);
  c.Ml.resize((size_t)N * LPC);
  c.yl.resize(N);
  for (int l = 0; l < N; l++) {
    uint32_t rem = big_divmod_small(&c.Ml[(size_t)l*LPC], c.P.data(), c.mods[l]);
    if (rem) { printf("CRT: P %% p_l != 0\n"); exit(1); }
    // M_l mod p_l
    unsigned __int128 rr = 0;
    for (int i = LPC-1; i >= 0; i--) { rr = ((rr << 64) | c.Ml[(size_t)l*LPC + i]) % c.mods[l]; }
    c.yl[l] = inv_mod((uint32_t)rr, c.mods[l]);
  }
  return c;
}

// ======================================================================
//  デバイス側の基本演算ラッパ（大きい comba 展開の実体化を 1 箇所に集める）
// ======================================================================
template<int PB> __device__ __noinline__ cu_freal<PB>
dmul(const cu_freal<PB>& a, const cu_freal<PB>& b){ return cu_fp::cu_fmul<PB>(a,b); }
template<int PB> __device__ __noinline__ cu_freal<PB>
dadd(const cu_freal<PB>& a, const cu_freal<PB>& b){ return cu_fp::cu_fadd<PB>(a,b); }
template<int PB> __device__ __noinline__ cu_freal<PB>
dsub(const cu_freal<PB>& a, const cu_freal<PB>& b){ return cu_fp::cu_fsub<PB>(a,b); }
template<int PB> __device__ __noinline__ cu_freal<PB>
ddiv(const cu_freal<PB>& a, const cu_freal<PB>& b){ return cu_fp::cu_fdiv<PB>(a,b); }

#ifndef GRID_STRIDE
#define GRID_STRIDE(e, tot) \
  for (long e = (long)blockIdx.x*blockDim.x + threadIdx.x; e < (tot); \
       e += (long)gridDim.x*blockDim.x)
#endif

static inline int nblk(long tot, int th)
{ long b = (tot + th - 1)/th; if (b > (1L<<20)) b = 1L<<20; if (b < 1) b = 1; return (int)b; }

// ======================================================================
//  共通カーネル
// ======================================================================

// 試験行列（決定的 LCG による一様乱数 [-1,1)、部分ピボットが実際に働く）
// rand()/srand() は処理系依存なので使わない。CPU/GPU で同一値を保証する。
static std::vector<double> rand_matrix(long cnt, unsigned seed = 20260821u)
{
  std::vector<double> v(cnt);
  unsigned s = seed;
  for (auto& x : v) { s = s*1664525u + 1013904223u;
                      x = ((double)s/4294967296.0)*2.0 - 1.0; }
  return v;
}

// 定数ベクトル（真の解 x = c 用）
template<int PB> __global__ void k_setd(cu_freal<PB>* x, long cnt, double v)
{ GRID_STRIDE(e, cnt) x[e] = cu_freal<PB>::from_double(v); }

// Lotkin 行列: 第 1 行は全て 1、それ以外は Hilbert（a_ij = 1/(i+j+1), 0 始まり）。
// 1/k は cu_div_ui（正しい丸め）で p ビット精度に作る。条件数は
// log2(cond) ~ 5.1 n で急増する悪条件行列（部分ピボット必須）。
template<int PB> __global__ void k_lotkin(cu_freal<PB>* A, int n)
{
  GRID_STRIDE(e, (long)n*n) {
    int i = (int)(e / n), j = (int)(e % n);
    A[e] = (i == 0) ? cu_freal<PB>::from_double(1.0)
                    : cu_fp::cu_div_ui<PB>(cu_freal<PB>::from_double(1.0),
                                           (unsigned long long)(i + j + 1));
  }
}

// y = A x（右辺ベクトル生成用、p ビット丸めの行内積）
template<int PB> __global__ void k_matvec(const cu_freal<PB>* A, const cu_freal<PB>* x,
                                          cu_freal<PB>* y, int n)
{
  GRID_STRIDE(e, (long)n) {
    cu_freal<PB> s; s.set_zero();
    for (int h = 0; h < n; h++)
      s = dadd<PB>(s, dmul<PB>(A[(size_t)e*n + h], x[h]));
    y[e] = s;
  }
}

// 乱数試験行列（gemmtest 用）: ホストで作った double から
template<int PB> __global__ void k_from_double(cu_freal<PB>* A, const double* s, long cnt)
{ GRID_STRIDE(e, cnt) A[e] = cu_freal<PB>::from_double(s[e]); }

// 列 k の乗数計算: A[i][k] /= A[k][k]  (i = k+1 .. n-1)
template<int PB> __global__ void k_div(cu_freal<PB>* A, int n, int k)
{
  GRID_STRIDE(e, (long)(n-k-1)) {
    int i = k + 1 + (int)e;
    A[(size_t)i*n + k] = ddiv<PB>(A[(size_t)i*n + k], A[(size_t)k*n + k]);
  }
}

// rank-1 更新: A[i][j] -= A[i][k]*A[k][j]  (i in [ilo,ihi), j in [jlo,jhi))
template<int PB> __global__ void k_rank1(cu_freal<PB>* A, int n, int k,
                                         int ilo, int ihi, int jlo, int jhi)
{
  long mm = (long)(ihi-ilo), nn2 = (long)(jhi-jlo);
  GRID_STRIDE(e, mm*nn2) {
    int i = ilo + (int)(e / nn2), j = jlo + (int)(e % nn2);
    A[(size_t)i*n + j] = dsub<PB>(A[(size_t)i*n + j],
                                  dmul<PB>(A[(size_t)i*n + k], A[(size_t)k*n + j]));
  }
}

// U 累積バッファのゼロ化（cu_freal のゼロは memset 不可）
template<int PB> __global__ void k_zeroF(cu_freal<PB>* U, long cnt)
{ GRID_STRIDE(e, cnt) U[e].set_zero(); }

// A22 -= U
template<int PB> __global__ void k_subU(cu_freal<PB>* A, int n, int r0, int c0,
                                        const cu_freal<PB>* U, int ldu, int m, int nn)
{
  GRID_STRIDE(e, (long)m*nn) {
    int i = (int)(e / nn), j = (int)(e % nn);
    size_t p = (size_t)(r0+i)*n + (c0+j);
    A[p] = dsub<PB>(A[p], U[(size_t)i*ldu + j]);
  }
}

// 参照 GEMM（cu_freal の内積）: C[i][j] = sum_h A[i*k+h]*B[h*n+j]
template<int PB> __global__ void k_gemm_ref(const cu_freal<PB>* A, const cu_freal<PB>* B,
                                            cu_freal<PB>* C, int m, int kk, int nn)
{
  GRID_STRIDE(e, (long)m*nn) {
    int i = (int)(e / nn), j = (int)(e % nn);
    cu_freal<PB> s; s.set_zero();
    for (int h = 0; h < kk; h++)
      s = dadd<PB>(s, dmul<PB>(A[(size_t)i*kk + h], B[(size_t)h*nn + j]));
    C[e] = s;
  }
}

// 参照 GEMM（ストライド指定版）: U[i*ldu+j] = sum_h A[i*AsIdx+h*AsScan]*B[j*BsIdx+h*BsScan]
// lu_ozaki と同じ行列ビューを取り、Schur 補元更新を素朴な cu_freal 内積で
// 行うためのもの。ブロック化 naive（\S 4.3 の公平な比較対象）に用いる。
template<int PB> __global__ void k_gemm_ref_strided(
    const cu_freal<PB>* Abase, long AsIdx, long AsScan,
    const cu_freal<PB>* Bbase, long BsIdx, long BsScan,
    int m, int nn, int kb, cu_freal<PB>* U, int ldu)
{
  GRID_STRIDE(e, (long)m*nn) {
    int i = (int)(e / nn), j = (int)(e % nn);
    cu_freal<PB> s; s.set_zero();
    for (int h = 0; h < kb; h++)
      s = dadd<PB>(s, dmul<PB>(Abase[(long)i*AsIdx + (long)h*AsScan],
                               Bbase[(long)j*BsIdx + (long)h*BsScan]));
    U[(size_t)i*ldu + j] = s;
  }
}

// 一致ビット数（min over elements of  X.exp - (X-Y).exp ）
template<int PB> __global__ void k_agree(const cu_freal<PB>* X, const cu_freal<PB>* Y,
                                         long cnt, int* minbits)
{
  GRID_STRIDE(e, cnt) {
    cu_freal<PB> d = dsub<PB>(X[e], Y[e]);
    if (d.is_zero()) continue;
    int bits = X[e].is_zero() ? 0 : (int)(X[e].exp - d.exp);
    atomicMin(minbits, bits);
  }
}

// double 化（列優先で格納）と L/U 抜き出し（残差確認用）
template<int PB> __global__ void k_cast(const cu_freal<PB>* A, int n, double* out)
{
  GRID_STRIDE(e, (long)n*n) {
    int i = (int)(e / n), j = (int)(e % n);
    out[(size_t)j*n + i] = A[e].to_double();
  }
}
template<int PB> __global__ void k_getLU(const cu_freal<PB>* A, int n, double* L, double* U)
{
  GRID_STRIDE(e, (long)n*n) {
    int i = (int)(e / n), j = (int)(e % n);
    double v = A[e].to_double();
    L[(size_t)j*n + i] = (i > j) ? v : (i == j ? 1.0 : 0.0);
    U[(size_t)j*n + i] = (i <= j) ? v : 0.0;
  }
}

// ======================================================================
//  部分ピボット選択と前進・後退代入
// ======================================================================

// 列 k の行 k..n-1 から |A[i][k]| 最大の行を選ぶ。大小は (指数, 最上位 limb)
// で判定する（それ以下の桁の差はピボット安定性に影響しない）。同値は最小添字。
// CPU 参照 (cpu_lu_normal) と同じ規則なので決定的に一致する。<<<1,256>>> 起動。
template<int PB> __global__ void k_pivot(const cu_freal<PB>* A, int n, int k,
                                         int* piv, int* ipiv)
{
  __shared__ long    se[256];
  __shared__ cu_limb sm[256];
  __shared__ int     si[256];
  long be = LONG_MIN; cu_limb bm = 0; int bi = INT_MAX;
  for (int i = k + threadIdx.x; i < n; i += blockDim.x) {
    const cu_freal<PB>& a = A[(size_t)i*n + k];
    if (a.is_zero()) continue;
    long e = a.exp; cu_limb mh = a.m[cu_freal<PB>::N-1];
    if (e > be || (e == be && (mh > bm || (mh == bm && i < bi))))
      { be = e; bm = mh; bi = i; }
  }
  se[threadIdx.x] = be; sm[threadIdx.x] = bm; si[threadIdx.x] = bi;
  __syncthreads();
  for (int s = blockDim.x/2; s > 0; s >>= 1) {
    if (threadIdx.x < s) {
      long e1 = se[threadIdx.x],   e2 = se[threadIdx.x+s];
      cu_limb m1 = sm[threadIdx.x], m2 = sm[threadIdx.x+s];
      int  i1 = si[threadIdx.x],   i2 = si[threadIdx.x+s];
      bool take = false;
      if (i2 != INT_MAX) {
        if (i1 == INT_MAX) take = true;
        else if (e2 > e1 || (e2 == e1 && (m2 > m1 || (m2 == m1 && i2 < i1))))
          take = true;
      }
      if (take) { se[threadIdx.x]=e2; sm[threadIdx.x]=m2; si[threadIdx.x]=i2; }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    int p = (si[0] == INT_MAX) ? k : si[0];
    *piv = p; ipiv[k] = p;
  }
}

// 行 k と ipiv[k] の交換（列範囲 [jlo1,jhi1) と [jlo2,jhi2) のみ）
template<int PB> __global__ void k_swap(cu_freal<PB>* A, int n, int k, const int* ipiv,
                                        int jlo1, int jhi1, int jlo2, int jhi2)
{
  int p = ipiv[k];
  if (p == k) return;
  long w1 = jhi1 - jlo1, w2 = jhi2 - jlo2;
  GRID_STRIDE(e, w1 + w2) {
    int j = (e < w1) ? (jlo1 + (int)e) : (jlo2 + (int)(e - w1));
    cu_freal<PB> t = A[(size_t)k*n + j];
    A[(size_t)k*n + j] = A[(size_t)p*n + j];
    A[(size_t)p*n + j] = t;
  }
}

// b <- P b（ipiv の逐次スワップ、単一スレッド）
template<int PB> __global__ void k_permute_b(cu_freal<PB>* x, const int* ipiv, int n)
{
  if (blockIdx.x || threadIdx.x) return;
  for (int k = 0; k < n; k++) {
    int p = ipiv[k];
    if (p != k) { cu_freal<PB> t = x[k]; x[k] = x[p]; x[p] = t; }
  }
}

// 前進代入の列更新: x[i] -= L[i][j]*x[j] (i > j)  ※ L は単位下三角
template<int PB> __global__ void k_fsub_col(const cu_freal<PB>* A, cu_freal<PB>* x,
                                            int n, int j)
{
  GRID_STRIDE(e, (long)(n-j-1)) {
    int i = j + 1 + (int)e;
    x[i] = dsub<PB>(x[i], dmul<PB>(A[(size_t)i*n + j], x[j]));
  }
}

// 後退代入: x[j] /= U[j][j]（単一スレッド）
template<int PB> __global__ void k_bdiv(const cu_freal<PB>* A, cu_freal<PB>* x,
                                        int n, int j)
{
  if (blockIdx.x || threadIdx.x) return;
  x[j] = ddiv<PB>(x[j], A[(size_t)j*n + j]);
}

// 後退代入の列更新: x[i] -= U[i][j]*x[j] (i < j)
template<int PB> __global__ void k_bsub_col(const cu_freal<PB>* A, cu_freal<PB>* x,
                                            int n, int j)
{
  GRID_STRIDE(e, (long)j) {
    int i = (int)e;
    x[i] = dsub<PB>(x[i], dmul<PB>(A[(size_t)i*n + j], x[j]));
  }
}

// PA = LU と b から前進・後退代入で解く（x: 入力 b、出力 x）。戻り値は秒。
template<int PB>
static double solve_lu(const cu_freal<PB>* dLU, const int* dipiv,
                       cu_freal<PB>* dx, int n)
{
  const int TH = (PB >= 2048) ? 64 : 128;
  OzTimer t; t.start();
  k_permute_b<PB><<<1,1>>>(dx, dipiv, n);
  for (int j = 0; j < n-1; j++)
    k_fsub_col<PB><<<nblk(n-j-1, TH), TH>>>(dLU, dx, n, j);
  for (int j = n-1; j >= 0; j--) {
    k_bdiv<PB><<<1,1>>>(dLU, dx, n, j);
    if (j > 0) k_bsub_col<PB><<<nblk(j, TH), TH>>>(dLU, dx, n, j);
  }
  float ms = t.stop();
  CK(cudaGetLastError());
  return ms * 1e-3;
}

// 一致ビット数のホスト側ヘルパ（INT_MAX なら全要素ビット一致）
template<int PB>
static int agree_bits(const cu_freal<PB>* X, const cu_freal<PB>* Y, long cnt)
{
  int *dmin, h = INT_MAX;
  CK(cudaMalloc(&dmin, 4));
  CK(cudaMemcpy(dmin, &h, 4, cudaMemcpyHostToDevice));
  k_agree<PB><<<nblk(cnt,128),128>>>(X, Y, cnt, dmin);
  CK(cudaMemcpy(&h, dmin, 4, cudaMemcpyDeviceToHost));
  cudaFree(dmin);
  return h;
}

// ======================================================================
//  Ozaki II: S1-S3 変換カーネル
// ======================================================================

// M（nl limb, 下位から）のビット bit からの 64bit 窓（範囲外は 0）
__device__ static inline cu_limb win64(const cu_limb* M, int nl, long bit)
{
  long w0 = bit >> 6;                       // 算術シフト = floor
  int  s  = (int)(bit - (w0 << 6));
  cu_limb a = (w0 >= 0 && w0 < nl) ? M[w0] : 0;
  if (!s) return a;
  cu_limb b = (w0+1 >= 0 && w0+1 < nl) ? M[w0+1] : 0;
  return (a >> s) | (b << (64 - s));
}

// 行/列共通指数（S1）: sh[t] = max_h exp( base[t*sIdx + h*sScan] )、全零は番兵
template<int PB> __global__ void k_maxexp(const cu_freal<PB>* base, long sIdx, long sScan,
                                          int nIdx, int nK, long* sh)
{
  GRID_STRIDE(e, (long)nIdx) {
    long mx = SHIFT_NONE;
    for (int h = 0; h < nK; h++) {
      const cu_freal<PB>& a = base[e*sIdx + (long)h*sScan];
      if (!a.is_zero() && a.exp > mx) mx = a.exp;
    }
    sh[e] = mx;
  }
}

// チャンク抽出（S2 の 1 チャンク分）: 平衡化とキャリーを含む。
// u[3] にチャンクの絶対値、neg に平衡化による符号反転、carry は次段へ。
template<int PB> __device__ static inline void
chunk_extract(const cu_freal<PB>& a, long off, int w, int t, int L,
              int& carry, cu_limb u[3], int& neg)
{
  const int N64 = cu_freal<PB>::N;
  u[0] = u[1] = u[2] = 0; neg = 0;
  long pos = off + (long)w*t;
  u[0] = win64(a.m, N64, pos);
  u[1] = win64(a.m, N64, pos+64);
  u[2] = win64(a.m, N64, pos+128);
  { int lb = w >> 6, sb = w & 63;            // w ビットにマスク
    for (int q2 = lb+1; q2 < 3; q2++) u[q2] = 0;
    if (lb < 3) u[lb] &= sb ? ((1ULL << sb) - 1) : 0ULL; }
  if (carry) { if (!++u[0]) { if (!++u[1]) ++u[2]; } }
  carry = 0;
  if (t < L-1) {                             // 平衡化（最上位チャンク以外）
    bool ge = false;
    { int hb = w-1, lb = hb >> 6, sb = hb & 63;
      if (u[lb] >> sb) ge = true;
      for (int q2 = lb+1; q2 < 3; q2++) if (u[q2]) ge = true; }
    if (ge) {                                // u <- 2^w - u, 繰り上げ
      cu_limb tw[3] = {0,0,0}; tw[w >> 6] |= 1ULL << (w & 63);
      cu_limb br = 0;
      for (int q2 = 0; q2 < 3; q2++) {
        cu_limb s1 = tw[q2] - u[q2]; cu_limb b1 = tw[q2] < u[q2];
        cu_limb s2 = s1 - br;         cu_limb b2 = s1 < br;
        u[q2] = s2; br = b1 | b2;
      }
      neg = 1; carry = 1;
    }
  }
}

// 3 limb の絶対値の対称剰余（符号 sa 込み、[-m/2, m/2] 相当へ折り返し）
__device__ static inline int sym_mod(const cu_limb u[3], int sa, uint32_t m)
{
  uint64_t r = 0;
  for (int q2 = 2; q2 >= 0; q2--) {          // Horner（32bit 刻み）
    r = ((r << 32) % m + (u[q2] >> 32)) % m;
    r = ((r << 32) % m + (u[q2] & 0xffffffffULL)) % m;
  }
  int sr = (int)r;
  if (sa < 0 && sr) sr = (int)m - sr;
  if (2*sr >= (int)m) sr -= (int)m;
  return sr;
}

// S2+S3: 要素を Q ビット固定小数点化 -> 平衡チャンク分割 -> N 本の対称剰余 (int8)
// 出力 R[(t*Nm+l)*matStride + nonk*ldR + kk]（GEMM の TN 配置に直接書く）
template<int PB> __global__ void k_split_mod(const cu_freal<PB>* base, long sIdx, long sScan,
    int nIdx, int nK, const long* sh, int L, int w, long Q,
    const uint32_t* mods, int Nm, int8_t* R, size_t matStride, int ldR)
{
  const int N64 = cu_freal<PB>::N;
  GRID_STRIDE(e, (long)nIdx*nK) {
    int a1 = (int)(e / nK);                 // 共通指数側の添字
    int kk = (int)(e % nK);                 // 内側 (k) 添字
    cu_freal<PB> a = base[(long)a1*sIdx + (long)kk*sScan];
    long out0 = (long)a1*ldR + kk;
    long shv = sh[a1];
    bool z = a.is_zero() || shv == SHIFT_NONE;
    // X = floor(|x| * 2^{Q - shv}) のビット j は仮数 M のビット j+off
    long off = z ? 0 : ((long)N64*64 - Q + (shv - a.exp));
    int carry = 0;
    for (int t = 0; t < L; t++) {
      cu_limb u[3] = {0,0,0};
      int neg = 0;
      if (!z) chunk_extract<PB>(a, off, w, t, L, carry, u, neg);
      int sa = z ? 0 : a.sign * (neg ? -1 : 1);
      for (int l = 0; l < Nm; l++) {
        int8_t v = 0;
        if (sa) v = (int8_t)sym_mod(u, sa, mods[l]);
        R[((size_t)t*Nm + l)*matStride + out0] = v;
      }
    }
  }
}

// S2+S3 の FP4 版: 対称剰余（|r|<=56）を balanced base-13 の 2 桁
// (d0,d1) に分解し E2M1 ニブルで書く。行列は (2*kpad) x nIdx の列優先
// （行 [0,kpad) が d0、[kpad,2kpad) が d1）を 2 ニブル/バイトで詰める。
// バイト内の 2 ニブルは隣接 k 要素なので、1 スレッドが k 方向の 2 要素を
// まとめて処理して 1 バイトずつ書く（レースなし）。
template<int PB> __global__ void k_split_mod_fp4(const cu_freal<PB>* base,
    long sIdx, long sScan, int nIdx, int nK, const long* sh,
    int L, int w, long Q, const uint32_t* mods, int Nm,
    const int8_t* dig0, const int8_t* dig1,
    uint8_t* R, size_t matStrideBytes, int kpad)
{
  const int N64 = cu_freal<PB>::N;
  int nK2 = (nK + 1) / 2;
  GRID_STRIDE(e, (long)nIdx*nK2) {
    int a1 = (int)(e / nK2);
    int j2 = (int)(e % nK2);
    int kk0 = 2*j2;
    long shv = sh[a1];
    cu_freal<PB> a[2];
    bool z[2]; long off[2]; int carry[2] = {0,0};
    for (int q = 0; q < 2; q++) {
      int kk = kk0 + q;
      if (kk < nK) {
        a[q] = base[(long)a1*sIdx + (long)kk*sScan];
        z[q] = a[q].is_zero() || shv == SHIFT_NONE;
        off[q] = z[q] ? 0 : ((long)N64*64 - Q + (shv - a[q].exp));
      } else { z[q] = true; off[q] = 0; }
    }
    for (int t = 0; t < L; t++) {
      cu_limb u[2][3]; int neg[2] = {0,0}, sa[2] = {0,0};
      for (int q = 0; q < 2; q++) {
        u[q][0] = u[q][1] = u[q][2] = 0;
        if (!z[q]) {
          chunk_extract<PB>(a[q], off[q], w, t, L, carry[q], u[q], neg[q]);
          sa[q] = a[q].sign * (neg[q] ? -1 : 1);
        }
      }
      for (int l = 0; l < Nm; l++) {
        uint32_t m = mods[l];
        uint8_t b0 = 0, b1 = 0;                    // d0 バイト, d1 バイト
        for (int q = 0; q < 2; q++) {
          int d0 = 0, d1 = 0;
          if (sa[q]) {
            int r = sym_mod(u[q], sa[q], m);       // |r| <= 56 (m <= 113)
            int av = r < 0 ? -r : r;
            d0 = dig0[av]; d1 = dig1[av];
            if (r < 0) { d0 = -d0; d1 = -d1; }
          }
          b0 |= (uint8_t)(fp4_enc(d0) << (4*q));
          b1 |= (uint8_t)(fp4_enc(d1) << (4*q));
        }
        uint8_t* M = R + ((size_t)t*Nm + l)*matStrideBytes;
        M[(size_t)a1*kpad + j2] = b0;              // 要素行 kk0..kk0+1 (d0)
        M[(size_t)a1*kpad + kpad/2 + j2] = b1;     // 要素行 kpad+kk0.. (d1)
      }
    }
  }
}

// ======================================================================
//  Ozaki II: S5+S6 明示 CRT + cu_freal 累積カーネル
// ======================================================================
// WF != nullptr のとき FP4 バックエンド: 剰余 GEMM の結果は 3 本の FP32
// バッファ W0,W1,W2（厳密な整数値）にあり c = W0 + 13 W1 + 169 W2。
template<int PB> __global__ void k_crt_acc(const int32_t* C32, const float* WF,
    int m, int nn, int mpad,
    size_t cStride, const uint32_t* mods, const uint32_t* yl,
    const uint64_t* Ml, const uint64_t* Pbig, int Nm,
    const long* mu, const long* nu, long E0,
    cu_freal<PB>* U, int ldu)
{
  GRID_STRIDE(e, (long)m*nn) {
    int i = (int)(e % m), j = (int)(e / m);
    cu_limb D[LPC] = {0,0,0,0,0,0};
    double frac = 0.0;
    for (int l = 0; l < Nm; l++) {
      long c;
      size_t off = (size_t)l*cStride + (size_t)j*mpad + i;
      if (WF) {
        long w0 = (long)llrintf(WF[off]);
        long w1 = (long)llrintf(WF[(size_t)Nm*cStride + off]);
        long w2 = (long)llrintf(WF[(size_t)2*Nm*cStride + off]);
        c = w0 + 13*w1 + 169*w2;
      } else
        c = C32[off];
      uint32_t mm = mods[l];
      long r = c % (long)mm; if (r < 0) r += mm;
      cu_limb t = ((cu_limb)r * yl[l]) % mm;     // t_l < 256
      if (!t) continue;
      frac += (double)t / (double)mm;
      cu_limb carry = 0;
      for (int u2 = 0; u2 < LPC; u2++) {         // D += t * M_l
        cu_limb v  = Ml[(size_t)l*LPC + u2];
        cu_limb hi = __umul64hi(v, t), lo = v * t;
        cu_limb s = D[u2] + lo; cu_limb c1 = (s < lo);
        s += carry; c1 += (s < carry);
        D[u2] = s; carry = hi + c1;
      }
    }
    cu_limb muq = (cu_limb)(frac + 0.5);         // 一意性余裕 >= 2^4 なので安全
    cu_limb QP[LPC]; cu_limb carry = 0;
    for (int u2 = 0; u2 < LPC; u2++) {           // QP = muq * P
      cu_limb hi = __umul64hi(Pbig[u2], muq), lo = Pbig[u2] * muq;
      cu_limb s = lo + carry; hi += (s < lo);
      QP[u2] = s; carry = hi;
    }
    int cmp = 0;
    for (int u2 = LPC-1; u2 >= 0; u2--)
      if (D[u2] != QP[u2]) { cmp = D[u2] > QP[u2] ? 1 : -1; break; }
    if (cmp == 0) continue;                      // S_g = 0
    const cu_limb *X = cmp > 0 ? D : QP, *Y = cmp > 0 ? QP : D;
    cu_limb S[LPC]; cu_limb br = 0;
    for (int u2 = 0; u2 < LPC; u2++) {
      cu_limb s1 = X[u2] - Y[u2]; cu_limb b1 = X[u2] < Y[u2];
      cu_limb s2 = s1 - br;       cu_limb b2 = s1 < br;
      S[u2] = s2; br = b1 | b2;
    }
    int hl = -1;
    for (int u2 = LPC-1; u2 >= 0; u2--) if (S[u2]) { hl = u2; break; }
    if (hl < 0) continue;
    int top = 63; while (!((S[hl] >> top) & 1)) top--;
    int msb = hl*64 + top;
    long e_ij = mu[i] + nu[j] + E0;              // 値 = sgn * S * 2^{e_ij}
    cu_freal<PB> v = cu_freal<PB>::finalize(S, LPC, msb, e_ij + msb, 0, 0,
                                            cmp > 0 ? 1 : -1);
    U[(size_t)i*ldu + j] = dadd<PB>(U[(size_t)i*ldu + j], v);
  }
}

// ======================================================================
//  Ozaki II GEMM 累積: U += A_view * B_view  （A: m x kb, B: kb x nn）
// ======================================================================
template<int PB>
struct OzakiCtx {
  Plan pl;
  uint32_t *dMods = nullptr, *dYl = nullptr;
  uint64_t *dMl = nullptr, *dP = nullptr;
  long *dmu = nullptr, *dnu = nullptr;
  int8_t  *RA = nullptr, *RB = nullptr;   // int8 剰余 / FP4 では 2 桁パック(同サイズ)
  int32_t *C32 = nullptr;                 // int8 バックエンドの GEMM 出力
  float   *WF = nullptr;                  // FP4 バックエンドの GEMM 出力 (W0,W1,W2)
  int8_t  *dDig0 = nullptr, *dDig1 = nullptr;   // base-13 2 桁分解表
  uint8_t *dScale = nullptr;              // 全て 1.0 の UE4M3 スケール
  int kpad = 0, mpadmax = 0, npadmax = 0;
  cublasLtHandle_t lt = nullptr;
  void *ws = nullptr; size_t wsz = 32u << 20;
  float t_conv = 0, t_gemm = 0, t_crt = 0;      // 累積 [ms]

  void setup(const Plan& p, const Crt& crt, int b, int mmax, int nmax) {
    pl = p;
    kpad    = (b    + 31) & ~31;
    mpadmax = (mmax + 31) & ~31;
    npadmax = (nmax + 31) & ~31;
    int N = pl.N;
    CK(cudaMalloc(&dMods, N*4));
    CK(cudaMalloc(&dYl,   N*4));
    CK(cudaMalloc(&dMl,  (size_t)N*LPC*8));
    CK(cudaMalloc(&dP,   (size_t)LPC*8));
    CK(cudaMemcpy(dMods, crt.mods.data(), N*4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dYl,   crt.yl.data(),   N*4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dMl,   crt.Ml.data(), (size_t)N*LPC*8, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dP,    crt.P.data(),  (size_t)LPC*8,   cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dmu, (size_t)mmax*8));
    CK(cudaMalloc(&dnu, (size_t)nmax*8));
    CK(cudaMalloc(&RA,  (size_t)pl.L*N*kpad*mpadmax));
    CK(cudaMalloc(&RB,  (size_t)pl.L*N*kpad*npadmax));
    if (pl.fp4) {
      CK(cudaMalloc(&WF, (size_t)3*N*mpadmax*npadmax*4));
      int8_t h0[57], h1[57];
      fp4_digit_tables(h0, h1);
      CK(cudaMalloc(&dDig0, 57)); CK(cudaMalloc(&dDig1, 57));
      CK(cudaMemcpy(dDig0, h0, 57, cudaMemcpyHostToDevice));
      CK(cudaMemcpy(dDig1, h1, 57, cudaMemcpyHostToDevice));
      // VEC16_UE4M3 スケールテンソル（値は全て 1.0 = 0x38）。
      // 外側次元 128・内側 4 の切り上げ分を含めて余裕を持って確保
      size_t so = ((size_t)(mpadmax > npadmax ? mpadmax : npadmax) + 127)/128*128;
      size_t si = (((size_t)2*kpad/16) + 3)/4*4;
      CK(cudaMalloc(&dScale, so*si + 4096));
      CK(cudaMemset(dScale, 0x38, so*si + 4096));
    } else {
      CK(cudaMalloc(&C32, (size_t)N*mpadmax*npadmax*4));
    }
    cublasLtCreate(&lt);
    CK(cudaMalloc(&ws, wsz));
  }
  void teardown() {
    cudaFree(dMods); cudaFree(dYl); cudaFree(dMl); cudaFree(dP);
    cudaFree(dmu); cudaFree(dnu);
    cudaFree(RA); cudaFree(RB);
    if (C32) cudaFree(C32);
    if (WF) { cudaFree(WF); cudaFree(dDig0); cudaFree(dDig1); cudaFree(dScale); }
    cudaFree(ws);
    if (lt) cublasLtDestroy(lt);
  }
};

template<int PB>
static void ozaki_gemm_acc(OzakiCtx<PB>& cx,
    const cu_freal<PB>* Abase, long AsIdx, long AsScan,   // (i,h) -> Abase[i*AsIdx+h*AsScan]
    const cu_freal<PB>* Bbase, long BsIdx, long BsScan,   // (j,h) -> Bbase[j*BsIdx+h*BsScan]
    int m, int nn, int kb,
    cu_freal<PB>* U, int ldu)
{
  const Plan& pl = cx.pl;
  const int N = pl.N, L = pl.L, w = pl.w;
  const long Q = pl.Q;
  int mpad = (m  + 31) & ~31;
  int npad = (nn + 31) & ~31;
  int kpad = cx.kpad;
  size_t strA = (size_t)kpad*mpad, strB = (size_t)kpad*npad, strC = (size_t)mpad*npad;
  const int TH = 128;
  OzTimer tm;

  // ---- S1-S3: 共通指数 + 分割 + 剰余化 ----
  tm.start();
  CK(cudaMemset(cx.RA, 0, (size_t)L*N*strA));
  CK(cudaMemset(cx.RB, 0, (size_t)L*N*strB));
  k_maxexp<PB><<<nblk(m, TH), TH>>>(Abase, AsIdx, AsScan, m,  kb, cx.dmu);
  k_maxexp<PB><<<nblk(nn,TH), TH>>>(Bbase, BsIdx, BsScan, nn, kb, cx.dnu);
  if (pl.fp4) {
    k_split_mod_fp4<PB><<<nblk((long)m*((kb+1)/2), TH), TH>>>(Abase, AsIdx, AsScan,
        m, kb, cx.dmu, pl.L, w, Q, cx.dMods, N, cx.dDig0, cx.dDig1,
        (uint8_t*)cx.RA, strA, kpad);
    k_split_mod_fp4<PB><<<nblk((long)nn*((kb+1)/2), TH), TH>>>(Bbase, BsIdx, BsScan,
        nn, kb, cx.dnu, pl.L, w, Q, cx.dMods, N, cx.dDig0, cx.dDig1,
        (uint8_t*)cx.RB, strB, kpad);
  } else {
    k_split_mod<PB><<<nblk((long)m*kb, TH), TH>>>(Abase, AsIdx, AsScan, m,  kb, cx.dmu,
        pl.L, w, Q, cx.dMods, N, cx.RA, strA, kpad);
    k_split_mod<PB><<<nblk((long)nn*kb, TH), TH>>>(Bbase, BsIdx, BsScan, nn, kb, cx.dnu,
        pl.L, w, Q, cx.dMods, N, cx.RB, strB, kpad);
  }
  cx.t_conv += tm.stop();

  // ---- cuBLASLt 記述子 ----
  cublasLtMatmulDesc_t op;
  cublasLtMatrixLayout_t la, lb, lc;
  cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
  cublasLtMatmulHeuristicResult_t heur; int nheur = 0;
  if (pl.fp4) {
    // FP4: D(fp32) = alpha * A(e2m1)^T B(e2m1)、VEC16_UE4M3 スケール（全て 1.0）
    cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    int32_t smode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &smode, sizeof(smode));
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &smode, sizeof(smode));
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &cx.dScale, sizeof(cx.dScale));
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &cx.dScale, sizeof(cx.dScale));
    cublasLtMatrixLayoutCreate(&la, CUDA_R_4F_E2M1, kpad, mpad, 2*kpad);
    cublasLtMatrixLayoutCreate(&lb, CUDA_R_4F_E2M1, kpad, npad, 2*kpad);
    cublasLtMatrixLayoutCreate(&lc, CUDA_R_32F,     mpad, npad, mpad);
    cublasLtMatmulPreference_t pref;
    cublasLtMatmulPreferenceCreate(&pref);
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                         &cx.wsz, sizeof(cx.wsz));
    cublasLtMatmulAlgoGetHeuristic(cx.lt, op, la, lb, lc, lc, pref, 1, &heur, &nheur);
    cublasLtMatmulPreferenceDestroy(pref);
    if (nheur <= 0) {
      printf("FP4 GEMM: cuBLASLt が経路を返さない (kpad=%d mpad=%d npad=%d)\n",
             kpad, mpad, npad);
      exit(1);
    }
  } else {
    cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32I, CUDA_R_32I);
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    cublasLtMatrixLayoutCreate(&la, CUDA_R_8I,  kpad, mpad, kpad);
    cublasLtMatrixLayoutCreate(&lb, CUDA_R_8I,  kpad, npad, kpad);
    cublasLtMatrixLayoutCreate(&lc, CUDA_R_32I, mpad, npad, mpad);
  }

  // ---- グループ g = ta+tb = L-1 .. 2L-2 ----
  for (int g = L-1; g <= 2*L-2; g++) {
    tm.start();
    bool first = true;
    for (int ta = (g > L-1 ? g-(L-1) : 0); ta <= (g < L-1 ? g : L-1); ta++) {
      int tb = g - ta;
      if (pl.fp4) {
        // 剰余 r = 13 d1 + d0 の積: W0 = d0 d0', W1 = d0 d1' + d1 d0',
        // W2 = d1 d1'（alpha=4 で FP4 値 d/2 を整数積 d d' に戻す）
        float alpha = 4.f, b0 = first ? 0.f : 1.f, b1 = 1.f;
        for (int l = 0; l < N; l++) {
          const uint8_t *A0 = (const uint8_t*)cx.RA + ((size_t)ta*N + l)*strA;
          const uint8_t *A1 = A0 + kpad/2;
          const uint8_t *B0 = (const uint8_t*)cx.RB + ((size_t)tb*N + l)*strB;
          const uint8_t *B1 = B0 + kpad/2;
          float *W0 = cx.WF + (size_t)l*strC;
          float *W1 = cx.WF + ((size_t)N + l)*strC;
          float *W2 = cx.WF + ((size_t)2*N + l)*strC;
          CB(cublasLtMatmul(cx.lt, op, &alpha, A0, la, B0, lb, &b0,
                            W0, lc, W0, lc, &heur.algo, cx.ws, cx.wsz, 0));
          CB(cublasLtMatmul(cx.lt, op, &alpha, A0, la, B1, lb, &b0,
                            W1, lc, W1, lc, &heur.algo, cx.ws, cx.wsz, 0));
          CB(cublasLtMatmul(cx.lt, op, &alpha, A1, la, B0, lb, &b1,
                            W1, lc, W1, lc, &heur.algo, cx.ws, cx.wsz, 0));
          CB(cublasLtMatmul(cx.lt, op, &alpha, A1, la, B1, lb, &b0,
                            W2, lc, W2, lc, &heur.algo, cx.ws, cx.wsz, 0));
        }
      } else {
        int32_t alpha = 1, beta = first ? 0 : 1;
        for (int l = 0; l < N; l++) {
          CB(cublasLtMatmul(cx.lt, op, &alpha,
                cx.RA + ((size_t)ta*N + l)*strA, la,
                cx.RB + ((size_t)tb*N + l)*strB, lb, &beta,
                cx.C32 + (size_t)l*strC, lc,
                cx.C32 + (size_t)l*strC, lc, nullptr, cx.ws, cx.wsz, 0));
        }
      }
      first = false;
    }
    cx.t_gemm += tm.stop();

    tm.start();
    long E0 = (long)w*g - 2*Q;
    k_crt_acc<PB><<<nblk((long)m*nn, TH), TH>>>(cx.C32, cx.WF, m, nn, mpad, strC,
        cx.dMods, cx.dYl, cx.dMl, cx.dP, N, cx.dmu, cx.dnu, E0, U, ldu);
    cx.t_crt += tm.stop();
  }
  cublasLtMatrixLayoutDestroy(la); cublasLtMatrixLayoutDestroy(lb);
  cublasLtMatrixLayoutDestroy(lc); cublasLtMatmulDescDestroy(op);
}

// ======================================================================
//  LU 分解本体
// ======================================================================

// (1) ノーマル: 右向き・非ブロック化・部分ピボット付き・全面 rank-1 更新
template<int PB>
static double lu_normal(cu_freal<PB>* dA, int n, int* dipiv)
{
  const int TH = (PB >= 2048) ? 64 : 128;
  int* dpv; CK(cudaMalloc(&dpv, 4));
  OzTimer t; t.start();
  for (int k = 0; k < n; k++) {
    k_pivot<PB><<<1,256>>>(dA, n, k, dpv, dipiv);
    k_swap<PB><<<nblk(n, TH), TH>>>(dA, n, k, dipiv, 0, n, 0, 0);   // 全行交換
    if (k < n-1) {
      k_div<PB><<<nblk(n-k-1, TH), TH>>>(dA, n, k);
      k_rank1<PB><<<nblk((long)(n-k-1)*(n-k-1), TH), TH>>>(dA, n, k, k+1, n, k+1, n);
    }
  }
  float ms = t.stop();
  CK(cudaGetLastError());
  cudaFree(dpv);
  return ms * 1e-3;
}

// (2) Ozaki II: ブロック化右向き・部分ピボット付き（LAPACK getrf 流）。
//     パネル内はパネル列 [k0,r0) のみ行交換 -> パネル後に残り列へ一括適用
//     (laswp) -> U12 前進消去 -> Schur 更新（Ozaki II）。
// schur_naive != 0: identical blocked algorithm but the Schur complement
// update is a plain cu_freal GEMM. This is the "blocked naive" baseline that
// isolates the update method from the blocking itself (the CPU experiment has
// had it all along; lu_normal is unblocked and so conflates the two).
template<int PB>
static double lu_ozaki(cu_freal<PB>* dA, int n, int b, OzakiCtx<PB>& cx,
                       cu_freal<PB>* dU, int* dipiv, float* t_panel, float* t_sub,
                       int schur_naive)
{
  const int TH = (PB >= 2048) ? 64 : 128;
  int* dpv; CK(cudaMalloc(&dpv, 4));
  OzTimer tt, tp; tt.start();
  *t_panel = 0; *t_sub = 0;
  for (int k0 = 0; k0 < n; k0 += b) {
    int kb = (k0 + b <= n) ? b : (n - k0);
    int r0 = k0 + kb;
    tp.start();
    // --- パネル分解（行交換はパネル列のみ）---
    for (int k = k0; k < r0; k++) {
      k_pivot<PB><<<1,256>>>(dA, n, k, dpv, dipiv);
      k_swap<PB><<<nblk(kb, TH), TH>>>(dA, n, k, dipiv, k0, r0, 0, 0);
      if (k < n-1) k_div<PB><<<nblk(n-k-1, TH), TH>>>(dA, n, k);
      if (k+1 < r0)
        k_rank1<PB><<<nblk((long)(n-k-1)*(r0-k-1), TH), TH>>>(dA, n, k, k+1, n, k+1, r0);
    }
    // --- laswp: パネル外の列 [0,k0) と [r0,n) へ行交換を適用 ---
    for (int k = k0; k < r0; k++)
      k_swap<PB><<<nblk(n-kb, TH), TH>>>(dA, n, k, dipiv, 0, k0, r0, n);
    // --- U12 前進消去（行 k+1..r0-1、列 r0..n-1）---
    if (r0 < n)
      for (int k = k0; k < r0-1; k++)
        k_rank1<PB><<<nblk((long)(r0-k-1)*(n-r0), TH), TH>>>(dA, n, k, k+1, r0, r0, n);
    *t_panel += tp.stop();
    // --- Schur 更新 A22 -= L21 * U12 （Ozaki II）---
    if (r0 >= n) break;
    int m = n - r0, nn = n - r0;
    k_zeroF<PB><<<nblk((long)m*nn, TH), TH>>>(dU, (long)m*nn);
    if (schur_naive)
      k_gemm_ref_strided<PB><<<nblk((long)m*nn, TH), TH>>>(
          dA + (size_t)r0*n + k0, n, 1, dA + (size_t)k0*n + r0, 1, n,
          m, nn, kb, dU, nn);
    else
      ozaki_gemm_acc<PB>(cx, dA + (size_t)r0*n + k0, n, 1,
                             dA + (size_t)k0*n + r0, 1, n,
                         m, nn, kb, dU, nn);
    tp.start();
    k_subU<PB><<<nblk((long)m*nn, TH), TH>>>(dA, n, r0, r0, dU, nn, m, nn);
    *t_sub += tp.stop();
  }
  float ms = tt.stop();
  CK(cudaGetLastError());
  cudaFree(dpv);
  return ms * 1e-3;
}

// ---------------- CPU 参照（check 用、GPU ノーマル版と同一演算順・同一ピボット規則） ----------------
template<int PB>
static void cpu_lu_normal(cu_freal<PB>* A, int n, int* ipiv)
{
  for (int k = 0; k < n; k++) {
    // 部分ピボット選択（(指数, 最上位 limb) 比較、同値は最小添字 = GPU と同一）
    long be = LONG_MIN; cu_limb bm = 0; int bi = INT_MAX;
    for (int i = k; i < n; i++) {
      const cu_freal<PB>& a = A[(size_t)i*n + k];
      if (a.is_zero()) continue;
      long e = a.exp; cu_limb mh = a.m[cu_freal<PB>::N-1];
      if (e > be || (e == be && (mh > bm || (mh == bm && i < bi))))
        { be = e; bm = mh; bi = i; }
    }
    int p = (bi == INT_MAX) ? k : bi;
    ipiv[k] = p;
    if (p != k)
      for (int j = 0; j < n; j++) std::swap(A[(size_t)k*n+j], A[(size_t)p*n+j]);
    if (k == n-1) break;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int i = k+1; i < n; i++)
      A[(size_t)i*n + k] = cu_fp::cu_fdiv<PB>(A[(size_t)i*n + k], A[(size_t)k*n + k]);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int i = k+1; i < n; i++)
      for (int j = k+1; j < n; j++)
        A[(size_t)i*n + j] = cu_fp::cu_fsub<PB>(A[(size_t)i*n + j],
            cu_fp::cu_fmul<PB>(A[(size_t)i*n + k], A[(size_t)k*n + j]));
  }
}

// ---------------- FP64 残差 ||A0 - L*U||_F / ||A0||_F （構造確認用） ----------------
template<int PB>
static double residual_fp64(const cu_freal<PB>* dA, const double* dA0, int n,
                            cublasHandle_t h)
{
  double *dLl, *dUu, *dC;
  CK(cudaMalloc(&dLl, (size_t)n*n*8));
  CK(cudaMalloc(&dUu, (size_t)n*n*8));
  CK(cudaMalloc(&dC,  (size_t)n*n*8));
  k_getLU<PB><<<nblk((long)n*n,128),128>>>(dA, n, dLl, dUu);
  double one = 1.0, zero = 0.0;
  CB(cublasDgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, dLl, n, dUu, n, &zero, dC, n));
  std::vector<double> C((size_t)n*n), A0((size_t)n*n);
  CK(cudaMemcpy(C.data(),  dC,  (size_t)n*n*8, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(A0.data(), dA0, (size_t)n*n*8, cudaMemcpyDeviceToHost));
  double num = 0, den = 0;
  for (size_t e = 0; e < (size_t)n*n; e++) {
    double d = A0[e] - C[e]; num += d*d; den += A0[e]*A0[e];
  }
  cudaFree(dLl); cudaFree(dUu); cudaFree(dC);
  return sqrt(num) / sqrt(den);
}

// 実行時精度 -> テンプレート実体のディスパッチ（対応: 128..16384）
#ifndef DISPATCH_P
#define DISPATCH_P(p, CALL) do { \
  switch (p) { \
    case 128:   { const int PB = 128;   CALL; } break; \
    case 160:   { const int PB = 160;   CALL; } break; \
    case 224:   { const int PB = 224;   CALL; } break; \
    case 3136:  { const int PB = 3136;  CALL; } break; \
    case 6272:  { const int PB = 6272;  CALL; } break; \
    case 11520: { const int PB = 11520; CALL; } break; \
    case 12544: { const int PB = 12544; CALL; } break; \
    case 256:   { const int PB = 256;   CALL; } break; \
    case 512:   { const int PB = 512;   CALL; } break; \
    case 1024:  { const int PB = 1024;  CALL; } break; \
    case 2048:  { const int PB = 2048;  CALL; } break; \
    case 4096:  { const int PB = 4096;  CALL; } break; \
    case 8192:  { const int PB = 8192;  CALL; } break; \
    case 16384: { const int PB = 16384; CALL; } break; \
    default: printf("未対応精度 p=%d\n", p); \
  } } while (0)
#endif

#endif // MPC_CUDA_LU_CUH
