/* blas_rate.c -- CPU SGEMM vs DGEMM rate (does Ozaki I on binary32 pay off
 * on the CPU?).  ./bench/blas_rate [M=2048] [N=2048] [K=128,512] */
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <cblas.h>

static double now_s(void)
{ struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + 1e-9 * ts.tv_nsec; }

int main(int argc, char **argv)
{
    int M = argc > 1 ? atoi(argv[1]) : 2048, N = argc > 2 ? atoi(argv[2]) : 2048;
    int Ks[] = { 128, 256, 512 };
    for (int ik = 0; ik < 3; ik++) {
        int K = Ks[ik];
        float *a = malloc(sizeof(float) * M * K), *b = malloc(sizeof(float) * K * N), *c = malloc(sizeof(float) * M * N);
        double *A = malloc(sizeof(double) * M * K), *B = malloc(sizeof(double) * K * N), *C = malloc(sizeof(double) * M * N);
        for (long i = 0; i < (long)M * K; i++) a[i] = A[i] = (rand() % 511) - 255;
        for (long i = 0; i < (long)K * N; i++) b[i] = B[i] = (rand() % 511) - 255;
        double ts = 1e30, td = 1e30;
        for (int r = 0; r < 5; r++) {
            double t0 = now_s();
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, M, N, K, 1.f, a, K, b, N, 0.f, c, N);
            double t1 = now_s();
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, M, N, K, 1.0, A, K, B, N, 0.0, C, N);
            double t2 = now_s();
            if (t1 - t0 < ts) ts = t1 - t0;
            if (t2 - t1 < td) td = t2 - t1;
        }
        double fl = 2.0 * M * N * K;
        printf("M=%d N=%d K=%d  SGEMM %.1f GF/s  DGEMM %.1f GF/s  ratio %.2f\n", M, N, K, fl / ts * 1e-9, fl / td * 1e-9, td / ts);
        free(a); free(b); free(c); free(A); free(B); free(C);
    }
    return 0;
}
