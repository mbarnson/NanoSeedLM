// ML5 projections, including a partial tile and non-contiguous pair order.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "kernel_backend.h"
#include "kernels_ml5_cuda.h"

// Check the BF16 projections on both sides of the MXFP4 experts and the normalized routed sum.
// Use partial warps, a partial row tile and a larger output stride as in the GDP projections.
static int projections(void) {
    enum { D = 263, K = 43, LD = D + 3, T = 5, N = 3 };
    typedef struct {
        uint16_t w[D * K];
        float x[T * K], y[T * LD], rows[T * N * D], wt[T * N], norm[D], sum[T * D];
    } Data;
    Data* p = NULL;
    if (cudaMallocManaged((void**) &p, sizeof *p, cudaMemAttachGlobal) != cudaSuccess) return 1;
    for (int i = 0; i < D * K; ++i) p->w[i] = i % 3 ? 0x3f00 : 0xbf80;   // +0.5, -1
    for (int i = 0; i < T * K; ++i) p->x[i] = sinf(0.73f * i);
    for (int i = 0; i < T * LD; ++i) p->y[i] = -123.0f;
    for (int i = 0; i < T * N * D; ++i) p->rows[i] = cosf(i * 0.3f);
    for (int i = 0; i < T * N; ++i) p->wt[i] = (i + 1) * 0.1f;
    for (int i = 0; i < D; ++i) p->norm[i] = 1.0f / (i % 7 + 1);
    Ml5Cfg c = {0};
    c.latent = D;
    c.top_k = N;
    c.eps = 1e-5f;
    kc_ml5_linear(0, p->w, K, D, p->x, p->y, LD, T, 0);
    kc_ml5_linear(0, p->w, K, D, p->x, p->y, LD, T, 1);
    kc_ml5_combine(0, &c, p->rows, p->wt, p->norm, p->sum, T);
    int bad = cudaDeviceSynchronize() != cudaSuccess;
    for (int t = 0; !bad && t < T; ++t) {
        float v[D] = {0}, ref[D];
        for (int d = 0; d < D; ++d) {
            double dot = 0;
            for (int j = 0; j < K; ++j) dot += ((d * K + j) % 3 ? 0.5 : -1.0) * p->x[t * K + j];
            bad |= !(fabs(p->y[t * LD + d] - 2 * dot) < 1e-5);
            for (int k = t * N; k < (t + 1) * N; ++k) v[d] += p->wt[k] * p->rows[k * D + d];
        }
        for (int d = D; d < LD; ++d) bad |= p->y[t * LD + d] != -123.0f;
        ml5_rmsnorm(v, D, p->norm, c.eps, ref);
        for (int d = 0; d < D; ++d) bad |= !(fabs(p->sum[t * D + d] - ref[d]) < 1e-5);
    }
    cudaFree(p);
    printf("ML5 strided BF16 linear and routed sum: %s\n", bad ? "FAIL" : "ok");
    return bad;
}

static int check(int R, int K, int xdiv) {
    enum { S = 3, P = 11 };
    const int32_t sel[P] = {2, 0, 2, 1, 0, 2, 1, 2, 0, 2, 1}, perm[P] = {1, 4, 8, 3, 6, 10, 0, 2, 5, 7, 9};
    const MmTile tiles[S] = {{0, 0, 3, 0}, {1, 3, 3, 0}, {2, 6, 5, 0}};
    const size_t n = (size_t) S * R * K;
    uint8_t *q = malloc(n / 2), *s = malloc(n / 32);
    float *x = malloc(4 * P * K), *y = malloc(4 * P * R), *z = malloc(4 * P * R);
    if (!q || !s || !x || !y || !z) {
        free(q); free(s); free(x); free(y); free(z);
        return 1;
    }
    KtWeight w = {MF_MXFP4, S, R, K, q, s, NULL, NULL, n / 2, n / 32, 0, 0, 32};
    uint32_t seed = 11;
    for (size_t i = 0; i < n / 2; ++i) { seed = 1664525u * seed + 1013904223u; q[i] = seed >> 24; }
    for (size_t i = 0; i < n / 32; ++i) s[i] = (uint8_t) (121 + i % 8);
    for (int i = 0; i < P * K; ++i) x[i] = sinf(i * 0.37f);
    int bad = kt_mv_sel(&w, P, xdiv, sel, x, y) || kt_mm_grouped(&w, P, xdiv, perm, tiles, S, x, z);
    double worst = 0, peak = 0;
    for (int p = 0; !bad && p < P; ++p) {
        for (int r = 0; r < R; ++r) {
            double dot = 0;
            for (int k = 0; k < K; ++k) {
                static const double v[] = {0, .5, 1, 1.5, 2, 3, 4, 6};
                const size_t i = ((size_t) sel[p] * R + r) * K + k;
                const int c = (q[i / 2] >> (4 * (k % 2))) & 15;
                dot += ldexp((c & 8 ? -1 : 1) * v[c & 7], s[i / 32] - 127) * x[p / xdiv * K + k];
            }
            const int j = p * R + r;
            bad |= !isfinite(y[j]) || !isfinite(z[j]);
            worst = fmax(worst, fmax(fabs(dot - y[j]), fabs(dot - z[j])));
            peak = fmax(peak, fabs(dot));
        }
    }
    printf("MXFP4 %dx%d, xdiv %d: relative error %.3g\n", R, K, xdiv, worst / peak);
    free(q); free(s); free(x); free(y); free(z);
    return bad || !(worst < 1e-5 * peak);
}

int main(void) {
    char err[256];
    if (kt_open(err, sizeof err)) { printf("SKIP: %s\n", err); return 77; }
    int rc = !kt_has_fmt(MF_MXFP4) || projections() || check(17, 32, 3) || check(4096, 768, 10) || check(768, 4096, 1);
    kt_close();
    return rc;
}
