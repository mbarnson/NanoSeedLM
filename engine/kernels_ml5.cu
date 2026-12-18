// CUDA operations for Mistral Large 5. The CPU definitions are in nslm/lib_ml5_ops.c.
#include "kernels_ml5_cuda.h"
#include <cuda_bf16.h>
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cooperative_groups/scan.h>
#include <float.h>
#include <math.h>
#include <string.h>

namespace cg = cooperative_groups;

static __device__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

// The whole block participates. Its size is a multiple of 32.
static __device__ float block_sum(float x) {
    auto warp = cg::tiled_partition<32>(cg::this_thread_block());
    __shared__ float sums[32];
    int i = threadIdx.x;
    x = cg::reduce(warp, x, cg::plus<float>());
    if (!(i & 31)) sums[i / 32] = x;
    __syncthreads();
    x = cg::reduce(warp, (i & 31) < blockDim.x / 32 ? sums[i & 31] : 0.0f, cg::plus<float>());
    __syncthreads();
    return x;
}

static __global__ void crelu2(float* x, int n, float clamp) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < n) {
        float y = clamp * tanhf(fmaxf(x[j], 0.0f) / clamp);
        x[j] = y * y;
    }
}

static __global__ void layernorm(const float* x, int n, const float* w, const float* b, float eps, float* y) {
    x += (size_t) blockIdx.x * n;
    y += (size_t) blockIdx.x * n;
    float sum = 0;
    for (int j = threadIdx.x; j < n; j += blockDim.x) sum += x[j];
    float m = block_sum(sum) / n;
    float ss = 0;
    for (int j = threadIdx.x; j < n; j += blockDim.x) ss += (x[j] - m) * (x[j] - m);
    float scale = rsqrtf(block_sum(ss) / n + eps);
    for (int j = threadIdx.x; j < n; j += blockDim.x) y[j] = (x[j] - m) * scale * w[j] + b[j];
}

static __global__ void resnorm(float* x, const float* u, const float* w, float* y, int d, float eps) {
    size_t base = (size_t) blockIdx.x * d;
    float ss = 0;
    for (int j = threadIdx.x; j < d; j += blockDim.x) {
        float v = x[base + j];
        if (u) x[base + j] = v = v + u[base + j];
        ss += v * v;
    }
    float scale = rsqrtf(block_sum(ss) / d + eps);
    for (int j = threadIdx.x; j < d; j += blockDim.x) y[base + j] = x[base + j] * (scale * w[j]);
}

void kc_ml5_resnorm(cudaStream_t s, float* x, const float* u, const float* w, float* y, int d, int T, float eps) {
    resnorm<<<T, 256, 0, s>>>(x, u, w, y, d, eps);
}

// One block per token. A second reader can use the same updated residual streams.
static __global__ void wide(int d, int streams, float eps, float forget, float* S, const float* u,
                            const float* wl, const float* tl, const float* r0, const float* w0, float* x0,
                            const float* r1, const float* w1, float* x1) {
    int t = blockIdx.x;
    S += (size_t) t * streams * d;
    size_t row = (size_t) t * d;
    float ss0 = 0, ss1 = 0;
    for (int j = threadIdx.x; j < d; j += blockDim.x) {
        float a = 0, b = 0;
        for (int i = 0; i < streams; ++i) {
            float v = S[i * d + j];
            if (u) {
                v = v * (1 - forget * sigmoid(-tl[i])) + 2 * sigmoid(wl[i]) * u[row + j];
                S[i * d + j] = v;
            }
            if (r0) a += v * sigmoid(r0[i]);
            if (r1) b += v * sigmoid(r1[i]);
        }
        if (r0) x0[row + j] = a;
        ss0 += a * a;
        if (r1) { x1[row + j] = b; ss1 += b * b; }
    }
    if (!r0) return;   // write only
    float scale0 = rsqrtf(block_sum(ss0) / d + eps);
    float scale1 = r1 ? rsqrtf(block_sum(ss1) / d + eps) : 0;
    for (int j = threadIdx.x; j < d; j += blockDim.x) {
        x0[row + j] *= scale0 * w0[j];
        if (r1) x1[row + j] *= scale1 * w1[j];
    }
}

// Reduce score and index together. Only the selection uses the router bias.
static __global__ void route(int E, int k, float scale, const float* logits, const float* bias, int* ids, float* wt) {
    extern __shared__ double score[];
    __shared__ int best[256];
    int i = threadIdx.x;
    logits += (size_t) blockIdx.x * E;
    ids += (size_t) blockIdx.x * k;
    wt += (size_t) blockIdx.x * k;
    for (int e = i; e < E; e += blockDim.x) score[e] = 1.0 / (1.0 + exp(-(double) logits[e])) + bias[e];
    __syncthreads();
    double sum = 0;
    for (int j = 0; j < k; ++j) {
        int pick = -1;
        for (int e = i; e < E; e += blockDim.x)
            if (pick < 0 || score[e] > score[pick]) pick = e;
        best[i] = pick;
        __syncthreads();
        for (int d = 128; d; d >>= 1) {
            if (i < d) {
                int a = best[i], b = best[i + d];
                if (b >= 0 && (a < 0 || score[b] > score[a] || (score[b] == score[a] && b < a))) best[i] = b;
            }
            __syncthreads();
        }
        if (!i) {
            int e = best[0];
            ids[j] = e;
            double v = 1.0 / (1.0 + exp(-(double) logits[e]));
            wt[j] = (float) v;
            sum += v;
            score[e] = -DBL_MAX;
        }
        __syncthreads();
    }
    if (!i) for (int j = 0; j < k; ++j) wt[j] = (float) (wt[j] / sum * scale);
}

// One block owns a head for the whole sequence. Keep its [dk][dv] state in shared memory.
// The convolution history stays in channel order across calls, even for short chunks.
static __global__ void gdp(int H, int dk, int dv, int hh, int K, float eps, Ml5GdpW w,
                           const float* raw, const float* z, const float* a, const float* b, int ld,
                           float* conv, float* state, float* y, int T, int save) {
    extern __shared__ float sm[];
    int h = blockIdx.x, i = threadIdx.x;
    int width = dk + hh * (dk + dv), C = H * width;
    float *q = sm, *keys = q + dk, *values = keys + hh * dk, *S = sm + width;
    state += (size_t) h * dk * dv;
    for (int j = i; j < dk * dv; j += blockDim.x) S[j] = state[j];
    __syncthreads();
    for (int t = 0; t < T; ++t) {
        size_t row = (size_t) t * ld;
        for (int j = i; j < width; j += blockDim.x) {
            int ch = j < dk ? h * dk + j :
                     j < (1 + hh) * dk ? H * dk + h * hh * dk + j - dk :
                     H * dk * (1 + hh) + h * hh * dv + j - (1 + hh) * dk;
            const float* cw = w.conv_w + ch * K;
            float cur = raw[row + ch], acc = cw[K - 1] * cur;
            for (int r = 0; r < K - 1; ++r) {
                acc += cw[r] * conv[r * C + ch];
                conv[r * C + ch] = r == K - 2 ? cur : conv[(r + 1) * C + ch];
                if (save && t + 1 < T) conv[((size_t) (t + 1) * (K - 1) + r) * C + ch] = conv[r * C + ch];
            }
            sm[j] = acc * sigmoid(acc);
        }
        __syncthreads();
        for (int r = 0; r <= hh; ++r) {
            float* vec = q + r * dk;
            float v = i < dk ? vec[i] : 0;
            float norm = rsqrtf(block_sum(v * v) + 1e-6f);
            if (i < dk) vec[i] = v * norm * (r ? 1.0f : rsqrtf((float) dk));
        }
        __syncthreads();
        float u = a[row + h] + w.dt_bias[h];
        float decay = expf(-expf(w.A_log[h]) * (u > 20 ? u : log1pf(expf(u))));
        float out = 0;
        if (i < dv) {
            for (int j = 0; j < dk; ++j) S[j * dv + i] *= decay;
            for (int r = 0; r < hh; ++r) {
                const float* key = keys + r * dk;
                float dot = 0;
                for (int j = 0; j < dk; ++j) dot += S[j * dv + i] * key[j];
                float delta = sigmoid(b[row + h * hh + r]) * (values[r * dv + i] - dot);
                for (int j = 0; j < dk; ++j) S[j * dv + i] += key[j] * delta;
            }
            for (int j = 0; j < dk; ++j) out += S[j * dv + i] * q[j];
            float gate = z[row + h * dv + i];
            out *= gate * sigmoid(gate);
        }
        float norm = rsqrtf(block_sum(out * out) / dv + eps);
        if (i < dv) y[((size_t) t * H + h) * dv + i] = out * norm * w.norm_w[h * dv + i];
        // block_sum synchronized the state writes. Keep the prefix before processing the next row.
        if (save && t + 1 < T)
            for (int j = i; j < dk * dv; j += blockDim.x) state[(size_t) (t + 1) * H * dk * dv + j] = S[j];
    }
    __syncthreads();
    for (int j = i; j < dk * dv; j += blockDim.x) state[j] = S[j];
}

// One warp scores a key. Omit the dense prefix from the expensive part of the indexer.
static __global__ void ix_scores(int H, int D, int npos, int pos0, int k, const float* iq, const float* w,
                                 const float* IK, float* scores) {
    auto warp = cg::tiled_partition<32>(cg::this_thread_block());
    int t = blockIdx.y, j = blockIdx.x * 8 + threadIdx.x / 32;
    if (pos0 + t < k || j > pos0 + t) return;
    float score = 0;
    for (int h = 0; h < H; ++h) {
        float dot = 0;
        for (int d = threadIdx.x & 31; d < D; d += 32)
            dot += iq[((size_t) t * H + h) * D + d] * IK[(size_t) j * D + d];
        score += w[t * H + h] * fmaxf(cg::reduce(warp, dot, cg::plus<float>()), 0.0f);
    }
    if (!(threadIdx.x & 31)) scores[(size_t) t * npos + j] = score;
}

// Map finite floats to unsigned keys in increasing order. Both signed zeros have the same key.
static __device__ unsigned ordered(float x) {
    unsigned u;
    memcpy(&u, &x, sizeof u);
    if (x == 0) u = 0;
    return u ^ ((u >> 31) ? 0xffffffffu : 0x80000000u);
}

// Count set flags in earlier lanes and warps, then broadcast the block total.
static __device__ int prefix(bool flag, int* total) {
    __shared__ int count[8];
    int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    auto group = cg::tiled_partition<32>(cg::this_thread_block());
    int offset = cg::exclusive_scan(group, (int) flag);
    if (lane == 31) count[warp] = offset + flag;
    __syncthreads();
    int n = 0;
    for (int j = 0; j < 8; ++j) {
        if (j < warp) offset += count[j];
        n += count[j];
    }
    __syncthreads();
    *total = n;
    return offset;
}

// Find the kth score by radix selection. Emit keys in position order, taking only the first ties.
static __global__ void ix_select(int k, int npos, int pos0, const float* scores, int* sel, int* nsel) {
    int t = blockIdx.x, n = pos0 + t + 1, i = threadIdx.x;
    if (!i) nsel[t] = n > k ? k : 0;
    if (n <= k) return;
    scores += (size_t) t * npos;
    sel += (size_t) t * k;
    unsigned cut = 0, mask = 0;
    int rank = k;
    for (unsigned bit = 1u << 31; bit; bit >>= 1) {
        mask |= bit;
        int count = 0;
        for (int j = i; j < n; j += blockDim.x) count += (ordered(scores[j]) & mask) == (cut | bit);
        int above = (int) block_sum((float) count);
        if (rank <= above) cut |= bit;
        else rank -= above;
    }
    int out = 0;
    for (int base = 0; base < n; base += blockDim.x) {
        int j = base + i, total;
        unsigned key = j < n ? ordered(scores[j]) : 0;
        int eq = prefix(j < n && key == cut, &total);
        bool take = j < n && (key > cut || (key == cut && eq < rank));
        rank -= total;
        int at = prefix(take, &total);
        if (take) sel[out + at] = j;
        out += total;
    }
}

// Eight warps share a query. Each warp computes one score at a time. Tile the softmax
// so the same operation also handles dense rows longer than the indexer's top k.
static __global__ void attend(int heads, int kv, int hd, int k, const float* q, const __nv_bfloat16* K,
                              const __nv_bfloat16* V, int pos0, const int* sel, const int* nsel, float* o) {
    __shared__ float p[256], maxima[8];
    auto warp = cg::tiled_partition<32>(cg::this_thread_block());
    int t = blockIdx.y, h = blockIdx.x, i = threadIdx.x, lane = i % 32;
    int sparse = nsel && nsel[t], n = sparse ? nsel[t] : pos0 + t + 1;
    int kh = h / (heads / kv);
    if (sparse) sel += (size_t) t * k;
    size_t row = ((size_t) t * heads + h) * hd;
    float m = -FLT_MAX, sum = 0, acc = 0;
    for (int start = 0; start < n; start += 256) {
        int count = min(256, n - start);
        for (int j = i / 32; j < count; j += 8) {
            int key = sparse ? sel[start + j] : start + j;
            size_t idx = ((size_t) key * kv + kh) * hd;
            float dot = 0;
            for (int d = lane; d < hd; d += 32) dot += q[row + d] * (float) K[idx + d];
            dot = cg::reduce(warp, dot, cg::plus<float>());
            if (!lane) p[j] = dot * rsqrtf((float) hd);
        }
        __syncthreads();
        float mx = cg::reduce(warp, i < count ? p[i] : -FLT_MAX, cg::greater<float>());
        if (!lane) maxima[i / 32] = mx;
        __syncthreads();
        mx = m;
        for (int j = 0; j < 8; ++j) mx = fmaxf(mx, maxima[j]);
        float rescale = expf(m - mx);
        float prob = i < count ? expf(p[i] - mx) : 0;
        p[i] = prob;
        sum = sum * rescale + block_sum(prob);
        m = mx;
        acc *= rescale;
        if (i < hd) {
            for (int j = 0; j < count; ++j) {
                int key = sparse ? sel[start + j] : start + j;
                acc += p[j] * (float) V[((size_t) key * kv + kh) * hd + i];
            }
        }
        __syncthreads();
    }
    if (i < hd) o[row + i] = acc / sum;
}

// A warp decodes 64 weights per iteration. Each half warp shares a scale.
static __device__ float e2m1(unsigned q) {
    const float table[8] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
    float v = table[q & 7];
    return q & 8 ? -v : v;
}

static __global__ void mxfp4(const WSlice* slices, int K, int R, const float* x, float* y, int xdiv,
                             const int* pairs, const MmTile* tiles) {
    auto warp = cg::tiled_partition<32>(cg::this_thread_block());
    int r = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (r >= R) return;
    int start = blockIdx.y, count = 1, slice;
    if (tiles) {
        MmTile tile = tiles[blockIdx.y];
        start = tile.start;
        count = tile.count;
        slice = tile.slice;
    } else slice = pairs[start];
    const uint8_t* codes = (const uint8_t*) slices[slice].p[0] + (size_t) r * (K / 2);
    const uint8_t* scales = (const uint8_t*) slices[slice].p[1] + (size_t) r * (K / 32);
    for (int j = 0; j < count; j += 4) {
        float dot[4] = {};
        int p[4];
        for (int a = 0; a < 4 && j + a < count; ++a) p[a] = tiles ? pairs[start + j + a] : start;
        for (int col = 2 * lane; col < K; col += 64) {
            int code = codes[col / 2];
            unsigned e = scales[col / 32];
            unsigned bits = e == 0 ? 0x00400000u : e == 255 ? 0x7fc00000u : e << 23;
            float scale;
            memcpy(&scale, &bits, sizeof scale);
            float lo = e2m1(code) * scale, hi = e2m1(code >> 4) * scale;
            for (int a = 0; a < 4 && j + a < count; ++a) {
                const float* row = x + (size_t) (p[a] / xdiv) * K + col;
                dot[a] += lo * row[0] + hi * row[1];
            }
        }
        for (int a = 0; a < 4 && j + a < count; ++a) {
            float v = cg::reduce(warp, dot[a], cg::plus<float>());
            if (!lane) y[(size_t) p[a] * R + r] = v;
        }
    }
}

void kc_ml5_gdp(cudaStream_t s, const Ml5Cfg* c, const Ml5GdpW* w, const float* raw, const float* z, const float* a,
                const float* b, int ld, float* conv, float* state, float* y, int T, int save) {
    int dk = c->g_dk, dv = c->g_dv;
    size_t shared = sizeof(float) * (dk * dv + dk + c->g_hh * (dk + dv));
    gdp<<<c->g_heads, 128, shared, s>>>(c->g_heads, dk, dv, c->g_hh, c->g_conv, c->eps, *w, raw, z, a, b, ld,
                                       conv, state, y, T, save);
}

void kc_ml5_wide(cudaStream_t s, const Ml5Cfg* c, float* S, const float* u, const float* wl, const float* tl,
                 const float* r0, const float* w0, float* x0, const float* r1, const float* w1, float* x1, int T) {
    wide<<<T, 256, 0, s>>>(c->d, c->streams, c->eps, c->max_forget, S, u, wl, tl, r0, w0, x0, r1, w1, x1);
}

void kc_ml5_route(cudaStream_t s, const Ml5Cfg* c, const float* logits, const float* bias, int32_t* ids, float* wt, int T) {
    route<<<T, 256, sizeof(double) * c->n_exp, s>>>(c->n_exp, c->top_k, c->routed_scale, logits, bias, ids, wt);
}

void kc_ml5_crelu2(cudaStream_t s, float* x, int n, float clamp) {
    crelu2<<<(n + 255) / 256, 256, 0, s>>>(x, n, clamp);
}

void kc_ml5_layernorm(cudaStream_t s, const float* x, int n, const float* w, const float* b, float eps, float* y, int T) {
    layernorm<<<T, 256, 0, s>>>(x, n, w, b, eps, y);
}

void kc_ml5_ix(cudaStream_t s, const Ml5Cfg* c, const float* iq, const float* w, const float* IK, int npos,
               int pos0, int32_t* sel, int32_t* nsel, int T, float* scratch) {
    if (pos0 + T <= c->ix_topk || !c->ix_topk) {
        cudaMemsetAsync(nsel, 0, sizeof(int32_t) * T, s);
        return;
    }
    ix_scores<<<dim3((pos0 + T + 7) / 8, T), 256, 0, s>>>(c->ix_heads, c->ix_dim, npos, pos0, c->ix_topk,
                                                           iq, w, IK, scratch);
    ix_select<<<T, 256, 0, s>>>(c->ix_topk, npos, pos0, scratch, sel, nsel);
}

void kc_ml5_attend(cudaStream_t s, const Ml5Cfg* c, const float* q, const uint16_t* K, const uint16_t* V, int pos0,
                   const int32_t* sel, const int32_t* nsel, float* o, int T) {
    attend<<<dim3(c->n_head, T), 256, 0, s>>>(c->n_head, c->n_kv, c->head_dim, c->ix_topk, q,
        (const __nv_bfloat16*) K, (const __nv_bfloat16*) V, pos0, sel, nsel, o);
}

void kc_ml5_mxfp4(cudaStream_t s, const WSlice* slices, int K, int R, const float* x, float* y, int xdiv,
                  const int32_t* pairs, const MmTile* tiles, int count) {
    mxfp4<<<dim3((R + 7) / 8, count), 256, 0, s>>>(slices, K, R, x, y, xdiv, pairs, tiles);
}

// Preserve the float activations between projections. Four prompt rows share a weight load.
static __global__ void linear(const __nv_bfloat16* W, int K, int R, const float* x, float* y, int ld, int T, int add) {
    auto warp = cg::tiled_partition<32>(cg::this_thread_block());
    int r = blockIdx.x * 8 + threadIdx.x / 32, t = blockIdx.y * 4, lane = threadIdx.x % 32;
    if (r >= R) return;
    float a[4] = {};
    for (int j = lane; j < K; j += 32) {
        float v = (float) W[(size_t) r * K + j];
        for (int i = 0; i < 4 && t + i < T; ++i) a[i] += v * x[(size_t) (t + i) * K + j];
    }
    for (int i = 0; i < 4 && t + i < T; ++i) {
        float v = cg::reduce(warp, a[i], cg::plus<float>());
        size_t at = (size_t) (t + i) * ld + r;
        if (!lane) y[at] = add ? y[at] + v : v;
    }
}

void kc_ml5_linear(cudaStream_t s, const uint16_t* W, int K, int R, const float* x, float* y, int ld, int T, int add) {
    linear<<<dim3((R + 7) / 8, (T + 3) / 4), 256, 0, s>>>((const __nv_bfloat16*) W, K, R, x, y, ld, T, add);
}

static __global__ void combine(int d, int k, float eps, const float* rows, const float* wt, const float* norm, float* y) {
    size_t start = (size_t) blockIdx.x * k;
    y += (size_t) blockIdx.x * d;
    float ss = 0;
    for (int j = threadIdx.x; j < d; j += blockDim.x) {
        float v = 0;
        for (int i = 0; i < k; ++i) v += wt[start + i] * rows[(start + i) * d + j];
        y[j] = v;
        ss += v * v;
    }
    float scale = rsqrtf(block_sum(ss) / d + eps);
    for (int j = threadIdx.x; j < d; j += blockDim.x) y[j] *= norm[j] * scale;
}

void kc_ml5_combine(cudaStream_t s, const Ml5Cfg* c, const float* rows, const float* wt, const float* norm, float* y, int T) {
    combine<<<T, 256, 0, s>>>(c->latent, c->top_k, c->eps, rows, wt, norm, y);
}
