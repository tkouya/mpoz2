/* SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 Tomonori Kouya
 * Part of mpoz2 -- Multiple Precision Ozaki scheme II.
 * https://github.com/tkouya/mpoz2
 */
// mpc_cuda_lu.cu
//
// GB10 (Blackwell sm_121a) 上で mpc_cuda の固定精度型 cu_freal<PB> を使い、
//   (1) ノーマルに並列化した多倍長 LU 分解（右向き・非ブロック化）
//   (2) Ozaki スキーム II による多倍長 LU 分解
//       （ブロック化右向き、Schur 更新 A22 -= L21*U12 を
//         S1 共通指数 -> S2 limb 分割 -> S3 剰余化 -> S4 INT8 GEMM (cuBLASLt)
//         -> S5 明示 CRT 復元 -> S6 p ビット丸め で実行）
// を実装し、時間と精度を比較する。設計ノート ozaki2_mp_note.tex /
// ozaki2_mp.py 対応。実装本体は mpc_cuda_lu.cuh（ozaki_bench.cu と共有）。
//
// 行列要素は mpc_cuda 付属の固定精度型 cu_fp::cu_freal<PB>（レジスタ常駐、
// MPFR RNDN とビット互換、ヘッダオンリ）で保持する。PB はコンパイル時定数
// なので {128,256,512,1024,2048,4096} bit を実体化し実行時に選択する。
//
// Ozaki II 側の設計（本ファイルの流儀。ozaki2_mp.py の limb_plan と同系）:
//   ・要素 x を行/列共通指数 mu で Q=w*L ビット固定小数点整数 X に変換
//     （Q = p + slack, slack = ceil(log2 2k) + 16）
//   ・X を w ビットの L 個の平衡チャンク v_t に分割（|v_t| <= 2^(w-1)、
//     最上位のみ <= 2^w）: X = sum_t v_t 2^{w t}
//   ・積 X*Y = sum_{ta,tb} v_ta u_tb 2^{w(ta+tb)} のうち ta+tb >= L-1 の
//     グループ（L(L+1)/2 項）だけを残す（落とした項の相対寄与 < 2^{-p-5}）
//   ・グループ g の総和 S_g = sum_{ta+tb=g} A_ta B_tb を、互いに素な
//     256 以下の法 N 本の対称剰余 (int8) で INT8 GEMM し（同一グループは
//     beta=1 で int32 に累積）、明示 CRT で厳密復元
//   ・S_g * 2^{mu_i + nu_j + w g - 2Q} を cu_freal に丸めて累積し A22 から引く
//
// ビルド:
//   make mpc_cuda_lu
//   （nvcc -O3 -arch=sm_121a -fmad=false -Xcompiler -fopenmp
//         -I /usr/local/include src/mpc_cuda_lu.cu -lcublas -lcublasLt。
//     ヘッダオンリの cu_freal のみ使用するので libmpc_cuda.a のリンクは不要）
// 実行:
//   ./mpc_cuda_lu lu [n] [p_min] [p_max] [b] [check]   # LU 比較（既定 512 128 1024 64 0）
//   ./mpc_cuda_lu gemmtest [m] [k] [n] [p]             # Schur 更新単体の正当性確認
//
// 部分ピボット選択付き（PA = LU）。ピボットの大小判定は (指数, 最上位 limb) で
// 行い、同値は最小添字（CPU/GPU で決定的に一致）。ブロック版は LAPACK getrf 流
// （パネル内はパネル列のみ交換 -> laswp -> U12 前進消去 -> Schur）。
// 求解は b <- Pb -> Ly=b 前進代入 -> Ux=y 後退代入（列並列）。
// check=1 のとき CPU 上で同一ピボット規則・同一演算順の cu_freal LU を実行し、
// ノーマル版 GPU 結果とのビット単位一致を確認する（決定的なので完全一致するはず）。
//
// Copyright (C) 2026 Tomonori Kouya

#include "mpc_cuda_lu.cuh"

// ======================================================================
//  実行ケース（1 精度）
// ======================================================================
static inline int limbs_of(int prec) { return (prec + 63) / 64; }
static double lu_limb_mults(int n, int prec)
{ double L = (double)limbs_of(prec); return (2.0/3.0)*(double)n*n*n*L*L; }

// PA = LU の FP64 残差用: 元行列（row-major ホスト doubles）へ ipiv の行交換を
// 適用し、列優先に転置してデバイスへ置く
static void upload_permuted_A0(const std::vector<double>& hv, const int* dipiv,
                               int n, double* dA0)
{
  std::vector<int> ip(n);
  CK(cudaMemcpy(ip.data(), dipiv, (size_t)n*4, cudaMemcpyDeviceToHost));
  std::vector<double> hp = hv;
  for (int k = 0; k < n; k++)
    if (ip[k] != k)
      for (int j = 0; j < n; j++) std::swap(hp[(size_t)k*n+j], hp[(size_t)ip[k]*n+j]);
  std::vector<double> cm((size_t)n*n);
  for (int i = 0; i < n; i++)
    for (int j = 0; j < n; j++) cm[(size_t)j*n+i] = hp[(size_t)i*n+j];
  CK(cudaMemcpy(dA0, cm.data(), (size_t)n*n*8, cudaMemcpyHostToDevice));
}

template<int PB>
static void run_case(int n, int b, int do_check, cublasHandle_t hcb,
                     int mat /*0=rand,1=lotkin*/, int gbits, int only_oz,
                     int ozb /*0=int8,1=fp4*/)
{
  typedef cu_freal<PB> F;
  Plan pl = ozb ? make_plan_fp4(PB, b, gbits) : make_plan(PB, b, gbits);
  if (!pl.L) {
    printf("%6d %4d | %s\n", PB, limbs_of(PB), "容量超過（plan なし）");
    return;
  }
  Crt crt = make_crt(pl.N, ozb ? MODS_FP4 : MODS_BASE);

  // 試験行列と真の解 x=1 から b = A x を p ビットで生成
  // （hv は FP64 残差評価と CPU 検証用のホスト側 double 近似）
  std::vector<double> hv;
  F *dA, *dB, *dU, *dbn, *dbo, *dxt;
  int *ipn, *ipo;
  double *dA0;
  CK(cudaMalloc(&dA, (size_t)n*n*sizeof(F)));
  CK(cudaMalloc(&dB, (size_t)n*n*sizeof(F)));
  CK(cudaMalloc(&dU, (size_t)n*n*sizeof(F)));
  CK(cudaMalloc(&dbn, (size_t)n*sizeof(F)));
  CK(cudaMalloc(&dbo, (size_t)n*sizeof(F)));
  CK(cudaMalloc(&dxt, (size_t)n*sizeof(F)));
  CK(cudaMalloc(&ipn, (size_t)n*4));
  CK(cudaMalloc(&ipo, (size_t)n*4));
  CK(cudaMalloc(&dA0, (size_t)n*n*8));
  if (mat == 1) {
    hv.resize((size_t)n*n);
    for (int i = 0; i < n; i++)
      for (int j = 0; j < n; j++)
        hv[(size_t)i*n+j] = (i == 0) ? 1.0 : 1.0/(double)(i+j+1);
    k_lotkin<PB><<<nblk((long)n*n,128),128>>>(dA, n);
  } else {
    hv = rand_matrix((long)n*n);
    double *dv;
    CK(cudaMalloc(&dv, (size_t)n*n*8));
    CK(cudaMemcpy(dv, hv.data(), (size_t)n*n*8, cudaMemcpyHostToDevice));
    k_from_double<PB><<<nblk((long)n*n,128),128>>>(dA, dv, (long)n*n);
    CK(cudaDeviceSynchronize());
    cudaFree(dv);
  }
  CK(cudaMemcpy(dB, dA, (size_t)n*n*sizeof(F), cudaMemcpyDeviceToDevice));
  k_setd<PB><<<nblk(n,128),128>>>(dxt, n, 1.0);
  k_matvec<PB><<<nblk(n,128),128>>>(dA, dxt, dbn, n);
  CK(cudaMemcpy(dbo, dbn, (size_t)n*sizeof(F), cudaMemcpyDeviceToDevice));
  CK(cudaDeviceSynchronize());

  /* keep an untouched copy of the matrix: lu_normal factorises dA in place,
     so the blocked-naive run below cannot re-copy from it afterwards. */
  F *dOrig = nullptr;
  if (!only_oz) {
    CK(cudaMalloc(&dOrig, (size_t)n*n*sizeof(F)));
    CK(cudaMemcpy(dOrig, dB, (size_t)n*n*sizeof(F), cudaMemcpyDeviceToDevice));
  }

  // ---- (1) ノーマル並列 LU + 求解（only_oz=1 なら省略）----
  double t_nm = -1, ts_nm = -1; int xb_nm = 0;
  if (!only_oz) {
    t_nm  = lu_normal<PB>(dA, n, ipn);
    ts_nm = solve_lu<PB>(dA, ipn, dbn, n);
    xb_nm = agree_bits<PB>(dbn, dxt, n);
  }

  // ---- (2) Ozaki II LU + 求解 ----
  OzakiCtx<PB> cx;
  cx.setup(pl, crt, b, n, n);
  float t_panel = 0, t_sub = 0;
  double t_oz  = lu_ozaki<PB>(dB, n, b, cx, dU, ipo, &t_panel, &t_sub, 0);
  /* blocked naive: same panel/pivot code, plain cu_freal Schur update.
     Isolates the update method from the blocking (lu_normal is unblocked). */
  float t_panel_bn = 0, t_sub_bn = 0;
  double t_bn = 0.0;
  if (!only_oz) {
    CK(cudaMemcpy(dB, dOrig, (size_t)n*n*sizeof(F), cudaMemcpyDeviceToDevice));
    t_bn = lu_ozaki<PB>(dB, n, b, cx, dU, ipo, &t_panel_bn, &t_sub_bn, 1);
    /* restore the Ozaki-II factors so the solve/accuracy check below uses them */
    CK(cudaMemcpy(dB, dOrig, (size_t)n*n*sizeof(F), cudaMemcpyDeviceToDevice));
    t_oz = lu_ozaki<PB>(dB, n, b, cx, dU, ipo, &t_panel, &t_sub, 0);
    cudaFree(dOrig);
  }
  double ts_oz = solve_lu<PB>(dB, ipo, dbo, n);
  int    xb_oz = agree_bits<PB>(dbo, dxt, n);

  // ---- 検証: 2 方式の解の一致、PA=LU の FP64 残差 ----
  int xagree = only_oz ? 0 : agree_bits<PB>(dbn, dbo, n);
  double r_nm = -1;
  if (!only_oz) {
    upload_permuted_A0(hv, ipn, n, dA0);
    r_nm = residual_fp64<PB>(dA, dA0, n, hcb);
  }
  upload_permuted_A0(hv, ipo, n, dA0);
  double r_oz = residual_fp64<PB>(dB, dA0, n, hcb);

  double work = lu_limb_mults(n, PB);
  /* correct bits -> relative error as a decimal exponent. At p = 12544 the
   * error is ~1e-645, far below the smallest binary64, so it is printed as a
   * power of ten rather than computed in double. */
  int xb_nm_e = (xb_nm == INT_MAX ? PB : xb_nm);
  int xb_oz_e = (xb_oz == INT_MAX ? PB : xb_oz);
  double rel_nm_log10 = -(double)xb_nm_e * 0.30102999566398120;
  double rel_oz_log10 = -(double)xb_oz_e * 0.30102999566398120;
  printf("%6d %4d | ", PB, limbs_of(PB));
  if (!only_oz)
    printf("%9.3f %8.2f %7.3f %6d | ", t_nm, work/t_nm/1e9, ts_nm,
           (xb_nm==INT_MAX? PB: xb_nm));
  else
    printf("%9s %8s %7s %6s | ", "-", "-", "-", "-");
  printf("%9.3f %8.2f %7.3f %6d | ",
         t_oz, work/t_oz/1e9, ts_oz, (xb_oz==INT_MAX? PB: xb_oz));
  if (!only_oz) printf("%5.2f | ", t_nm/t_oz);
  else          printf("%5s | ", "-");
  if (only_oz)               printf("%7s |", "-");
  else if (xagree == INT_MAX) printf("%7s |", "exact");
  else                       printf("%7d |", xagree);
  if (!only_oz) printf(" %7.1e", r_nm); else printf(" %7s", "-");
  printf(" %7.1e | %s L=%d w=%d N=%d\n", r_oz, ozb ? "FP4" : "I8", pl.L, pl.w, pl.N);
  printf("%6s %4s |   (ozaki 内訳: panel %.3fs  conv %.3fs  gemm %.3fs  crt %.3fs  sub %.3fs)\n",
         "", "", t_panel*1e-3, cx.t_conv*1e-3, cx.t_gemm*1e-3, cx.t_crt*1e-3, t_sub*1e-3);
  printf("%6s %4s |   (相対誤差: nm ~ 1e%.0f   oz ~ 1e%.0f)\n",
         "", "", rel_nm_log10, rel_oz_log10);
  if (!only_oz)
    printf("%6s %4s |   (ブロック化 naive: %.3f s = panel %.3fs + schur %.3fs"
           "   -> oz は %.2f 倍)\n", "", "", t_bn,
           t_panel_bn*1e-3, t_bn - t_panel_bn*1e-3, t_bn/t_oz);

  // ---- CPU 一致確認（同一ピボット規則・同一演算順なのでビット単位一致のはず）----
  if (do_check) {
    std::vector<F> hA((size_t)n*n), hG((size_t)n*n);
    std::vector<int> hip(n), gip(n);
    if (mat == 1) {
      for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
          hA[(size_t)i*n+j] = (i == 0) ? F::from_double(1.0)
              : cu_fp::cu_div_ui<PB>(F::from_double(1.0),
                                     (unsigned long long)(i+j+1));
    } else {
      for (size_t e = 0; e < (size_t)n*n; e++) hA[e] = F::from_double(hv[e]);
    }
    cpu_lu_normal<PB>(hA.data(), n, hip.data());
    CK(cudaMemcpy(hG.data(), dA, (size_t)n*n*sizeof(F), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(gip.data(), ipn, (size_t)n*4, cudaMemcpyDeviceToHost));
    long mism = 0, pmism = 0;
    for (size_t e = 0; e < (size_t)n*n; e++) {
      bool eq = hA[e].sign == hG[e].sign && hA[e].exp == hG[e].exp;
      for (int q2 = 0; eq && q2 < F::N; q2++) eq = hA[e].m[q2] == hG[e].m[q2];
      if (!eq) mism++;
    }
    for (int k = 0; k < n; k++) if (hip[k] != gip[k]) pmism++;
    printf("%6s %4s |   CPU(cu_freal) との一致: %s (%ld/%ld 要素, ピボット不一致 %ld)\n",
           "", "", (mism || pmism) ? "NG" : "OK(bit-exact)", mism, (long)n*n, pmism);
  }

  cx.teardown();
  cudaFree(dA); cudaFree(dB); cudaFree(dU); cudaFree(dA0);
  cudaFree(dbn); cudaFree(dbo); cudaFree(dxt); cudaFree(ipn); cudaFree(ipo);
}

// ======================================================================
//  gemmtest: Schur 更新（U += A*B）単体の正当性確認
// ======================================================================
template<int PB>
static void run_gemmtest(int m, int kb, int nn, int ozb)
{
  typedef cu_freal<PB> F;
  Plan pl = ozb ? make_plan_fp4(PB, kb) : make_plan(PB, kb);
  if (!pl.L) { printf("p=%d: 容量超過\n", PB); return; }
  Crt crt = make_crt(pl.N, ozb ? MODS_FP4 : MODS_BASE);
  printf("gemmtest[%s] p=%d m=%d k=%d n=%d : plan L=%d w=%d Q=%ld N=%d terms=%d "
         "GEMM=%d\n", ozb ? "FP4" : "INT8",
         PB, m, kb, nn, pl.L, pl.w, pl.Q, pl.N, pl.terms,
         pl.terms*pl.N*(ozb ? 4 : 1));

  std::vector<double> ha((size_t)m*kb), hb((size_t)kb*nn);
  srand(12345);
  for (auto& v : ha) v = (rand()/(double)RAND_MAX - 0.5) * ldexp(1.0, rand()%40 - 20);
  for (auto& v : hb) v = (rand()/(double)RAND_MAX - 0.5) * ldexp(1.0, rand()%40 - 20);
  double *da, *db;
  CK(cudaMalloc(&da, ha.size()*8)); CK(cudaMalloc(&db, hb.size()*8));
  CK(cudaMemcpy(da, ha.data(), ha.size()*8, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(db, hb.data(), hb.size()*8, cudaMemcpyHostToDevice));
  F *dA, *dB, *dU, *dR;
  CK(cudaMalloc(&dA, ha.size()*sizeof(F)));
  CK(cudaMalloc(&dB, hb.size()*sizeof(F)));
  CK(cudaMalloc(&dU, (size_t)m*nn*sizeof(F)));
  CK(cudaMalloc(&dR, (size_t)m*nn*sizeof(F)));
  k_from_double<PB><<<nblk((long)ha.size(),128),128>>>(dA, da, (long)ha.size());
  k_from_double<PB><<<nblk((long)hb.size(),128),128>>>(dB, db, (long)hb.size());
  k_zeroF<PB><<<nblk((long)m*nn,128),128>>>(dU, (long)m*nn);

  OzakiCtx<PB> cx;
  cx.setup(pl, crt, kb, m, nn);
  ozaki_gemm_acc<PB>(cx, dA, kb, 1, dB, 1, nn, m, nn, kb, dU, nn);
  CK(cudaDeviceSynchronize());
  // 2 回目を計時（1 回目はヒューリスティクス等のウォームアップ込み）
  cx.t_conv = cx.t_gemm = cx.t_crt = 0;
  k_zeroF<PB><<<nblk((long)m*nn,128),128>>>(dU, (long)m*nn);
  ozaki_gemm_acc<PB>(cx, dA, kb, 1, dB, 1, nn, m, nn, kb, dU, nn);
  k_gemm_ref<PB><<<nblk((long)m*nn,128),128>>>(dA, dB, dR, m, kb, nn);
  CK(cudaDeviceSynchronize());
  CK(cudaGetLastError());
  printf("  時間: conv %.3fms  gemm %.3fms  crt %.3fms  計 %.3fms\n",
         cx.t_conv, cx.t_gemm, cx.t_crt, cx.t_conv + cx.t_gemm + cx.t_crt);

  int *dmin; CK(cudaMalloc(&dmin, 4));
  int hmin = INT_MAX;
  CK(cudaMemcpy(dmin, &hmin, 4, cudaMemcpyHostToDevice));
  k_agree<PB><<<nblk((long)m*nn,128),128>>>(dR, dU, (long)m*nn, dmin);
  CK(cudaMemcpy(&hmin, dmin, 4, cudaMemcpyDeviceToHost));
  if (hmin == INT_MAX) printf("  一致: exact（全要素ビット一致）\n");
  else                 printf("  一致: 最小 %d bit（目標 >= %d bit 程度）\n", hmin, PB-8);
  cx.teardown();
  cudaFree(da); cudaFree(db); cudaFree(dA); cudaFree(dB);
  cudaFree(dU); cudaFree(dR); cudaFree(dmin);
}

// ======================================================================
//  main
// ======================================================================
static const int PRECS[] = {128, 160, 224, 256, 512, 1024, 2048, 3136, 4096, 6272, 8192, 11520, 12544, 16384};
enum { NPRECS = 14 };

static void usage(const char* p0)
{
  printf("usage:\n"
         "  %s lu [n] [p_min] [p_max] [b] [check] [mat] [gbits] [only] [oz]\n"
         "     n,p_min,p_max,b : 既定 512 128 1024 64\n"
         "     check : 1 で CPU 参照とのビット一致確認（既定 0）\n"
         "     mat   : 0=一様乱数[-1,1)（既定）, 1=Lotkin（悪条件、要 p >~ 5.1n）\n"
         "     gbits : Ozaki II の固定小数点への追加ガードビット（既定 0）\n"
         "     only  : 1 で Ozaki II のみ実行（巨大ケース用、既定 0）\n"
         "     oz    : Ozaki II のバックエンド 0=INT8（既定）, 1=FP4(E2M1)\n"
         "  %s gemmtest [m] [k] [n] [p] [oz]       # Schur 更新単体の検証\n"
         "対応精度: 128 256 512 1024 2048 4096 8192 16384 bit\n", p0, p0);
}

int main(int argc, char** argv)
{
  const char* mode = (argc > 1) ? argv[1] : "lu";
  if (!strcmp(mode, "-h") || !strcmp(mode, "--help")) { usage(argv[0]); return 0; }

  CK(cudaSetDevice(0));
  CK(cudaDeviceSetLimit(cudaLimitStackSize, (size_t)64*1024));
  cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, 0));
  printf("device: %s  sm_%d%d  SM=%d\n", pr.name, pr.major, pr.minor,
         pr.multiProcessorCount);

  if (!strcmp(mode, "gemmtest")) {
    int m  = (argc > 2) ? atoi(argv[2]) : 96;
    int k  = (argc > 3) ? atoi(argv[3]) : 64;
    int nn = (argc > 4) ? atoi(argv[4]) : 96;
    int p  = (argc > 5) ? atoi(argv[5]) : 256;
    int oz = (argc > 6) ? atoi(argv[6]) : 0;
    DISPATCH_P(p, run_gemmtest<PB>(m, k, nn, oz));
    return 0;
  }

  // lu モード
  int n     = (argc > 2) ? atoi(argv[2]) : 512;
  int pmin  = (argc > 3) ? atoi(argv[3]) : 128;
  int pmax  = (argc > 4) ? atoi(argv[4]) : 1024;
  int b     = (argc > 5) ? atoi(argv[5]) : 64;
  int chk   = (argc > 6) ? atoi(argv[6]) : 0;
  int mat   = (argc > 7) ? atoi(argv[7]) : 0;
  int gbits = (argc > 8) ? atoi(argv[8]) : 0;
  int oonly = (argc > 9) ? atoi(argv[9]) : 0;   // 1: Ozaki II のみ（巨大ケース用）
  int ozb   = (argc > 10) ? atoi(argv[10]) : 0; // 0=INT8, 1=FP4
  if (b > n) b = n;

  cublasHandle_t hcb; CB(cublasCreate(&hcb));

  printf("\n=== mpc_cuda 多倍長 LU: ノーマル並列 vs Ozaki II (n=%d, b=%d, 部分ピボット付き) ===\n", n, b);
  if (mat == 1)
    printf("行列: Lotkin（第1行=1, 以下 Hilbert; log2(cond)~5.1n）  gbits=%d  要素型: cu_freal<p>\n",
           gbits);
  else
    printf("行列: 一様乱数 [-1,1)（決定的 LCG）  要素型: cu_freal<p>\n");
  printf("真の解 x=1, b=Ax を p ビットで生成し PA=LU と前進・後退代入で求解\n");
  printf("指標: Glimb/s = (2/3) n^3 L^2 / lu[s],  x[bit] = 解の正しいビット数(最小)\n\n");
  printf("%6s %4s | %9s %8s %7s %6s | %9s %8s %7s %6s | %5s | %7s | %7s %7s | %s\n",
         "p[bit]", "L", "nm lu[s]", "Glimb/s", "slv[s]", "x[bit]",
         "oz lu[s]", "Glimb/s", "slv[s]", "x[bit]",
         "倍率", "x一致", "res(nm)", "res(oz)", "plan");

  for (int pi = 0; pi < NPRECS; pi++) {
    int p = PRECS[pi];
    if (p < pmin || p > pmax) continue;
    DISPATCH_P(p, run_case<PB>(n, b, chk, hcb, mat, gbits, oonly, ozb));
  }
  printf("\n読み方: x[bit] は真の解 x=1 に対する正しいビット数（p - log2(cond) 程度が上限）。\n"
         "        相対誤差 1e-E は E = x[bit] * log10(2) から換算（binary64 の範囲外のため）。\n"
         "        相対誤差 ≈ 2^-x[bit]。x一致 は 2 方式の解の一致ビット数。\n"
         "        res は FP64 で評価した ||PA - L*U||_F / ||A||_F（構造確認用、~1e-13 が上限）。\n");
  CB(cublasDestroy(hcb));
  return 0;
}
