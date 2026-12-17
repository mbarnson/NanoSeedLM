// CUDA-specific strided projections. The MXFP4 tests use the shared backend on Metal and CUDA.
#include <math.h>
#include <stdio.h>
#include "kernels_ml5_cuda.h"

// Check the BF16 projections on both sides of the MXFP4 experts and the normalized routed sum.
// Use partial warps, a partial row tile and a larger output stride as in the GDP projections.
int main(void) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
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
