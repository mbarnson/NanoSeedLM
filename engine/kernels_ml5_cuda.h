// ML5 CUDA operations. The config and weight descriptors live on the host, all tensor pointers on the device.
#pragma once
#include "kernels_cuda.h"
#include "ml5_ops.h"

#ifdef __cplusplus
extern "C" {
#endif

// GDP for the tiny and Nano geometries: dk and dv <= 128, state and one head's channels fit in shared memory.
// With save, conv and state have T slots. Slot 0 receives the final state, slot i the state after i rows.
void kc_ml5_gdp(cudaStream_t s, const Ml5Cfg* c, const Ml5GdpW* w, const float* raw, const float* z, const float* a,
                const float* b, int ld, float* conv, float* state, float* y, int T, int save);
void kc_ml5_wide(cudaStream_t s, const Ml5Cfg* c, float* S, const float* u, const float* wl, const float* tl,
                 const float* r0, const float* w0, float* x0, const float* r1, const float* w1, float* x1, int T);
void kc_ml5_route(cudaStream_t s, const Ml5Cfg* c, const float* logits, const float* bias, int32_t* ids, float* wt, int T);
void kc_ml5_crelu2(cudaStream_t s, float* x, int n, float clamp);
void kc_ml5_layernorm(cudaStream_t s, const float* x, int n, const float* w, const float* b, float eps, float* y, int T);
// scratch holds T * npos floats. When every row is dense, it can be NULL.
void kc_ml5_ix(cudaStream_t s, const Ml5Cfg* c, const float* iq, const float* w, const float* IK, int npos,
               int pos0, int32_t* sel, int32_t* nsel, int T, float* scratch);
// One thread per output channel, head_dim <= 256.
void kc_ml5_attend(cudaStream_t s, const Ml5Cfg* c, const float* q, const uint16_t* K, const uint16_t* V, int pos0,
                   const int32_t* sel, const int32_t* nsel, float* o, int T);
// One selected slice per pair, or a tile of pairs with the same slice when tiles is non-NULL.
void kc_ml5_mxfp4(cudaStream_t s, const WSlice* slices, int K, int R, const float* x, float* y, int xdiv,
                  const int32_t* pairs, const MmTile* tiles, int count);
// BF16 weights [R][K] times float rows [T][K], output in the first R columns of a float row of stride ld.
void kc_ml5_linear(cudaStream_t s, const uint16_t* W, int K, int R, const float* x, float* y, int ld, int T, int add);
void kc_ml5_combine(cudaStream_t s, const Ml5Cfg* c, const float* rows, const float* wt, const float* norm, float* y, int T);
// Single-stream MTP residual. Optionally add u to x in place, then RMS-normalize x into y.
void kc_ml5_resnorm(cudaStream_t s, float* x, const float* u, const float* w, float* y, int d, int T, float eps);

#ifdef __cplusplus
}
#endif
