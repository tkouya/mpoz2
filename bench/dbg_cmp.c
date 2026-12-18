/* dbg_cmp.c -- compare factors of classic vs predicted panel, block by block */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mpfr.h>
#include "oz2.h"
#include "oz2_lu2.h"
int main(int argc, char **argv)
{
    size_t n = atol(argv[1]); unsigned p = atoi(argv[2]); size_t b = atol(argv[3]);
    mpfr_t *A1 = malloc(n*n*sizeof(mpfr_t)), *A2 = malloc(n*n*sizeof(mpfr_t));
    for (size_t i = 0; i < n; i++) for (size_t j = 0; j < n; j++) {
        mpfr_init2(A1[i*n+j], p); mpfr_set_ui(A1[i*n+j], 1, MPFR_RNDN);
        if (i) mpfr_div_ui(A1[i*n+j], A1[i*n+j], i+j+1, MPFR_RNDN);
        mpfr_init2(A2[i*n+j], p); mpfr_set(A2[i*n+j], A1[i*n+j], MPFR_RNDN); }
    int *ip1 = malloc(n*sizeof(int)), *ip2 = malloc(n*sizeof(int));
    oz2_opts o; oz2_opts_default(&o); o.backend = OZ2_FP64;
    oz2_lu2_opts l; oz2_lu2_opts_default(&l); if (getenv("LU2_MARGIN")) l.plo_margin = atoi(getenv("LU2_MARGIN"));
    if (getenv("LU2_KMIN")) l.kmin = atol(getenv("LU2_KMIN"));
    l.panel = OZ2_PANEL_CLASSIC; l.trsm = OZ2_TRSM_CLASSIC; oz2_lu2(n, A1, n, ip1, b, &o, &l, NULL);
    l.panel = OZ2_PANEL_PRED;  oz2_lu2(n, A2, n, ip2, b, &o, &l, NULL);
    unsigned ph = p + 4000;
    mpfr_t *A3 = malloc(n*n*sizeof(mpfr_t)); int *ip3 = malloc(n*sizeof(int));
    for (size_t i = 0; i < n; i++) for (size_t j = 0; j < n; j++) {
        mpfr_init2(A3[i*n+j], ph); mpfr_set_ui(A3[i*n+j], 1, MPFR_RNDN);
        if (i) mpfr_div_ui(A3[i*n+j], A3[i*n+j], i+j+1, MPFR_RNDN); }
    l.panel = OZ2_PANEL_CLASSIC; oz2_lu2(n, A3, n, ip3, b, &o, &l, NULL);
    size_t firstdiff = n; for (size_t k = 0; k < n; k++) if (ip1[k] != ip2[k]) { firstdiff = k; break; }
    printf("first ipiv difference at k=%zu\n", firstdiff);
    mpfr_t d; mpfr_init2(d, ph);
    size_t nb = n / b;
  for (int which = 0; which < 2; which++) {
    mpfr_t *X = which ? A2 : A1; printf("%s vs high-precision classic\n", which ? "pred" : "classic");
    for (size_t bi = 0; bi < nb; bi++) { printf("rows %4zu:", bi*b);
      for (size_t bj = 0; bj < nb; bj++) { long worst = 99999;
        for (size_t i = bi*b; i < (bi+1)*b; i++) for (size_t j = bj*b; j < (bj+1)*b; j++) {
          mpfr_sub(d, A3[i*n+j], X[i*n+j], MPFR_RNDN);
          if (!mpfr_zero_p(d) && mpfr_regular_p(A3[i*n+j])) { long r = mpfr_get_exp(A3[i*n+j]) - mpfr_get_exp(d); if (r < worst) worst = r; } }
        printf(" %6ld", worst); } printf("\n"); }
  }
    return 0;
}
