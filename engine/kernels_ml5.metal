// engine/kernels_ml5.metal - Metal kernels of Mistral Large 5 (out/res/kernels_ml5.metallib), the counterparts of
// nslm/ml5_ops.h (plan nemochonk-nano, NC4).  f32 values and sums, compiled without fast math.  C includes this file
// for the argument structs only.
#ifndef NSLM_KERNELS_ML5_METAL
#define NSLM_KERNELS_ML5_METAL

typedef struct { int n; float clamp; int pad[2]; } Ml5ActArgs;                 // clamped ReLU^2 of n values
typedef struct { int n; float eps; int pad[2]; } Ml5LnArgs;                    // LayerNorm of rows of n values
typedef struct { int E, k; float scale; int pad; } Ml5RouteArgs;               // experts (<= 1024), top k (<= 32), routed_scale
typedef struct { int d, R; float eps, forget; int write, nread, pad[2]; } Ml5WideArgs;   // R streams (<= 8) of d values; 0 to 2 reads
typedef struct { int n, stride, add; float eps; } Ml5ResArgs;                 // residual and RMSNorm, output stride in floats
typedef struct { int C, K, T, ld, save, pad[3]; } Ml5ConvArgs;                // save: store state after every tentative row
typedef struct { int H, dk, dv, hh, T, ld, aoff, boff, save; } Ml5GdpArgs;
typedef struct { int H, dv, T, ld, zoff; float eps; int pad[2]; } Ml5GNormArgs;   // GDP output: z at row offset zoff
typedef struct { int nh, nkv, hd, pos0, k, qld; float scale; int pad; } Ml5AttArgs;   // MQA rows at pos0 + t; k: sel's row width
typedef struct { int R, K, P, xdiv; } Ml5MxArgs;                           // MXFP4 rows: R x K a slice, P pairs
typedef struct { int R, K, T, xs, ys, pad[3]; } Ml5MvArgs;                  // f32-out BF16 rows: R x K, T <= 8 rows of x
typedef struct { int w, ss, pos0, pad; } Ml5StoreArgs;                     // cache rows: width, source row stride, first position
typedef struct { int R, K, P, xdiv, xs, ys, which, pad; } Ml5MxTabArgs;    // MXFP4 rows by an expert table (which: 0 w1, 1 w2)
typedef struct { int L, k, n, pad; } Ml5SumArgs;                           // expert sum: width, top k; add / rmsnorm: n values
typedef struct { int H, D, n0, ld; float scale; int pad[3]; } Ml5IxArgs;  // indexer scores: heads, width, first row's position, row stride
#define ML5_MV_T 8
#define ML5_ROUTE_TG 1024
#define ML5_MAXHH 4   // Householder steps a GDP token (k_ml5_gdp_step)
#define ML5_ATT_SG 8   // simdgroups of an attention threadgroup

#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;

static inline float sigm(float x) { return 1.0f / (1.0f + exp(-x)); }
// The sum of v over the threadgroup (nsg simdgroups), the same value in every thread
static inline float tg_sum(float v, threadgroup float* red, uint lane, uint sg, uint nsg) {
    v = simd_sum(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) red[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s = 0;
    for (uint k = 0; k < nsg; ++k) s += red[k];
    return s;
}

// ---- pointwise and norms ----------------------------------------------------------------------------------------------

kernel void k_ml5_crelu2(constant Ml5ActArgs& a [[buffer(0)]], device float* x [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    if ((int) i >= a.n) return;
    const float t = a.clamp * tanh(x[i] / a.clamp);
    x[i] = t > 0 ? t * t : 0.0f;
}

// One output row per group. The two halves of the MTP projection input use stride 2 * n.
kernel void k_ml5_resnorm(constant Ml5ResArgs& a [[buffer(0)]], device float* x [[buffer(1)]], device const float* u [[buffer(2)]],
                          device const float* w [[buffer(3)]], device float* y [[buffer(4)]], uint t [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float red[32];
    const ulong base = (ulong) t * a.n;
    float ss = 0;
    for (int j = (int) tid; j < a.n; j += 256) {
        float v = x[base + j];
        if (a.add) x[base + j] = v = v + u[base + j];
        ss += v * v;
    }
    const float r = rsqrt(tg_sum(ss, red, lane, sg, 8) / a.n + a.eps);
    for (int j = (int) tid; j < a.n; j += 256) y[(ulong) t * a.stride + j] = x[base + j] * (r * w[j]);
}

// Threadgroup = one row (256 threads)
kernel void k_ml5_layernorm(constant Ml5LnArgs& a [[buffer(0)]], device const float* x [[buffer(1)]], device const float* w [[buffer(2)]],
                            device const float* b [[buffer(3)]], device float* y [[buffer(4)]], uint t [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float red[32];
    device const float* xi = x + (ulong) t * a.n;
    float s = 0;
    for (int k = (int) tid; k < a.n; k += 256) s += xi[k];
    const float m = tg_sum(s, red, lane, sg, 8) / a.n;
    float v = 0;
    for (int k = (int) tid; k < a.n; k += 256) v += (xi[k] - m) * (xi[k] - m);
    const float r = rsqrt(tg_sum(v, red, lane, sg, 8) / a.n + a.eps);
    for (int k = (int) tid; k < a.n; k += 256) y[(ulong) t * a.n + k] = (xi[k] - m) * r * w[k] + b[k];
}

// ---- the residual streams ---------------------------------------------------------------------------------------------

// Threadgroup = one row t (256 threads): S[t] gets the write of u[t] (a.write), then with a.nread >= 1
// x0[t] = RMSNorm(read r0) w0, and with a.nread 2 x1[t] = RMSNorm(read r1) w1.  ml5_write, ml5_read, ml5_rmsnorm.
kernel void k_ml5_wide(constant Ml5WideArgs& a [[buffer(0)]], device float* S [[buffer(1)]], device const float* u [[buffer(2)]],
                       device const float* wl [[buffer(3)]], device const float* tl [[buffer(4)]], device const float* r0 [[buffer(5)]],
                       device const float* w0 [[buffer(6)]], device float* x0 [[buffer(7)]], device const float* r1 [[buffer(8)]],
                       device const float* w1 [[buffer(9)]], device float* x1 [[buffer(10)]], uint t [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float red[32];
    float keep[8], wr[8], f0[8], f1[8];
    for (int i = 0; i < a.R; ++i) {
        keep[i] = 1.0f - a.forget * sigm(-tl[i]);
        wr[i] = 2.0f * sigm(wl[i]);
        f0[i] = sigm(r0[i]);
        f1[i] = a.nread > 1 ? sigm(r1[i]) : 0.0f;
        if (a.nread < 1) f0[i] = 0.0f;
    }
    device float* St = S + (ulong) t * a.R * a.d;
    float s0 = 0, s1 = 0;
    for (int j = (int) tid; j < a.d; j += 256) {
        const float uu = a.write ? u[(ulong) t * a.d + j] : 0.0f;
        float m0 = 0, m1 = 0;
        for (int i = 0; i < a.R; ++i) {
            float v = St[(ulong) i * a.d + j];
            if (a.write) { v = v * keep[i] + wr[i] * uu; St[(ulong) i * a.d + j] = v; }
            m0 += f0[i] * v;
            m1 += f1[i] * v;
        }
        if (a.nread > 0) { x0[(ulong) t * a.d + j] = m0; s0 += m0 * m0; }
        if (a.nread > 1) { x1[(ulong) t * a.d + j] = m1; s1 += m1 * m1; }
    }
    if (a.nread < 1) return;
    const float q0 = rsqrt(tg_sum(s0, red, lane, sg, 8) / a.d + a.eps);
    const float q1 = a.nread > 1 ? rsqrt(tg_sum(s1, red, lane, sg, 8) / a.d + a.eps) : 0.0f;
    for (int j = (int) tid; j < a.d; j += 256) {   // each thread rescales the values it wrote
        x0[(ulong) t * a.d + j] *= q0 * w0[j];
        if (a.nread > 1) x1[(ulong) t * a.d + j] *= q1 * w1[j];
    }
}

// ---- the router -------------------------------------------------------------------------------------------------------

// Threadgroup = one token, ML5_ROUTE_TG threads (one expert each): k rounds of the best key s + bias, ties to the lower
// expert; then wt = s / sum s * scale.  ml5_route.
static inline bool key_better(float va, int ia, float vb, int ib) { return ia >= 0 && (ib < 0 || va > vb || (va == vb && ia < ib)); }
kernel void k_ml5_route(constant Ml5RouteArgs& a [[buffer(0)]], device const float* logits [[buffer(1)]], device const float* bias [[buffer(2)]],
                        device int* ids [[buffer(3)]], device float* wt [[buffer(4)]], uint t [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float bv_[32];
    threadgroup int bi_[32];
    threadgroup int pick[32];
    threadgroup float sc[32];
    const int e = (int) tid;
    const float s = e < a.E ? sigm(logits[(ulong) t * a.E + e]) : 0.0f, key = e < a.E ? s + bias[e] : 0.0f;
    bool used = e >= a.E;
    for (int r = 0; r < a.k; ++r) {
        float bv = key;
        int bi = used ? -1 : e;
        for (ushort o = 16; o > 0; o >>= 1) {
            const float ov = simd_shuffle_xor(bv, o);
            const int oi = simd_shuffle_xor(bi, o);
            if (key_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { bv_[sg] = bv; bi_[sg] = bi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float b = bv_[0];
            int i0 = bi_[0];
            for (uint g = 1; g < ML5_ROUTE_TG / 32; ++g)
                if (key_better(bv_[g], bi_[g], b, i0)) { b = bv_[g]; i0 = bi_[g]; }
            pick[r] = i0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (pick[r] == e) { used = true; sc[r] = s; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        float sum = 0;
        for (int r = 0; r < a.k; ++r) sum += sc[r];
        for (int r = 0; r < a.k; ++r) { ids[(ulong) t * a.k + r] = pick[r]; wt[(ulong) t * a.k + r] = sc[r] / sum * a.scale; }
    }
}

// ---- Gated DeltaProduct -----------------------------------------------------------------------------------------------

// One thread per channel, the T tokens in order: cv[t] = silu(causal conv of the last K inputs); conv keeps the last K - 1
kernel void k_ml5_gdp_conv(constant Ml5ConvArgs& a [[buffer(0)]], device const float* w [[buffer(1)]], device const float* raw [[buffer(2)]],
                           device float* conv [[buffer(3)]], device float* cv [[buffer(4)]], uint gid [[thread_position_in_grid]]) {
    const int ch = (int) gid, C = a.C, K = a.K;
    if (ch >= C) return;
    float st[7], wk[8];
    for (int k = 0; k < K - 1; ++k) st[k] = conv[(ulong) k * C + ch];
    for (int k = 0; k < K; ++k) wk[k] = w[(ulong) ch * K + k];
    for (int t = 0; t < a.T; ++t) {
        const float x = raw[(ulong) t * a.ld + ch];
        float acc = wk[K - 1] * x;
        for (int k = 0; k < K - 1; ++k) acc += wk[k] * st[k];
        cv[(ulong) t * C + ch] = acc * sigm(acc);
        for (int k = 0; k + 1 < K - 1; ++k) st[k] = st[k + 1];
        if (K > 1) st[K - 2] = x;
        if (a.save && t + 1 < a.T)
            for (int k = 0; k < K - 1; ++k) conv[((ulong) (t + 1) * (K - 1) + k) * C + ch] = st[k];
    }
    for (int k = 0; k < K - 1; ++k) conv[(ulong) k * C + ch] = st[k];
}

// Threadgroup = 32 value columns i of head h (grid H x ceil(dv / 32)); SPLIT adjacent lanes hold one column of the
// state S[h][.][i], DK / SPLIT values each, over the T tokens.  Each token: S *= exp(g); for each Householder step,
// S += beta k (v - S^T k)^T; y = S^T q (raw: k_ml5_gdp_norm gates and normalises it).  ml5_gdp_token.
#define GDP_STEP_ARGS                                                                                                   \
    constant Ml5GdpArgs& a [[buffer(0)]], device const float* cv [[buffer(1)]], device const float* rows [[buffer(2)]], \
        device const float* A_log [[buffer(3)]], device const float* dt_bias [[buffer(4)]], device float* S [[buffer(5)]], \
        device float* y [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
template <int DK, int SPLIT>
kernel void k_ml5_gdp_step(GDP_STEP_ARGS) {
    constexpr int DJ = DK / SPLIT;
    const int h = (int) tg.x, p = (int) tid % SPLIT, i = (int) tg.y * 32 + (int) tid / SPLIT, H = a.H, hh = a.hh, dv = a.dv;
    const bool live = i < dv;
    const int C = H * DK * (1 + hh) + H * hh * dv;
    threadgroup float q[DK], k[ML5_MAXHH][DK], sk[ML5_MAXHH];
    float s[DJ];
    device float* St = S + (ulong) h * DK * dv + (ulong) p * DJ * dv + (live ? i : 0);
    for (int j = 0; j < DJ; ++j) s[j] = live ? St[(ulong) j * dv] : 0.0f;
    const float A = exp(A_log[h]), dtb = dt_bias[h];
    for (int t = 0; t < a.T; ++t) {
        device const float* c = cv + (ulong) t * C;
        device const float* r = rows + (ulong) t * a.ld;
        threadgroup_barrier(mem_flags::mem_threadgroup);   // the previous token's reads are done
        for (int j = (int) tid; j < DK; j += 32 * SPLIT) {
            q[j] = c[h * DK + j];
            for (int u = 0; u < hh; ++u) k[u][j] = c[H * DK + (h * hh + u) * DK + j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < (uint) hh) {   // the steps' L2 norms
            float kk = 0;
            for (int j = 0; j < DK; ++j) kk += k[tid][j] * k[tid][j];
            sk[tid] = rsqrt(kk + 1e-6f);
        }
        float qq = 0;
        for (int j = 0; j < DK; ++j) qq += q[j] * q[j];
        const float sq = rsqrt(qq + 1e-6f) * rsqrt((float) DK);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float ap = r[a.aoff + h] + dtb, sp = ap > 20.0f ? ap : log(1.0f + exp(ap));
        const float g = exp(-A * sp);
        for (int j = 0; j < DJ; ++j) s[j] *= g;
        for (int u = 0; u < hh; ++u) {
            threadgroup const float* kp = k[u] + p * DJ;
            float kv = 0;
            for (int j = 0; j < DJ; ++j) kv += s[j] * kp[j];
            for (ushort o = 1; o < SPLIT; o <<= 1) kv += simd_shuffle_xor(kv, o);
            const float beta = sigm(r[a.boff + h * hh + u]);
            const float v = live ? c[H * DK * (1 + hh) + (h * hh + u) * dv + i] : 0.0f;
            const float delta = (v - kv * sk[u]) * beta;
            for (int j = 0; j < DJ; ++j) s[j] += delta * kp[j] * sk[u];
        }
        threadgroup const float* qp = q + p * DJ;
        float yq = 0;
        for (int j = 0; j < DJ; ++j) yq += s[j] * qp[j];
        for (ushort o = 1; o < SPLIT; o <<= 1) yq += simd_shuffle_xor(yq, o);
        if (p == 0 && live) y[(ulong) t * H * dv + (ulong) h * dv + i] = yq * sq;
        if (a.save && live && t + 1 < a.T)
            for (int j = 0; j < DJ; ++j) St[((ulong) (t + 1) * H * DK + j) * dv] = s[j];
    }
    if (live)
        for (int j = 0; j < DJ; ++j) St[(ulong) j * dv] = s[j];
}
template [[host_name("k_ml5_gdp_step_16")]] kernel void k_ml5_gdp_step<16, 1>(GDP_STEP_ARGS);
template [[host_name("k_ml5_gdp_step_128")]] kernel void k_ml5_gdp_step<128, 4>(GDP_STEP_ARGS);

// Threadgroup (head, token), thread = value column (dv threads): y = RMSNorm over the head of (y silu(z)) times w
kernel void k_ml5_gdp_norm(constant Ml5GNormArgs& a [[buffer(0)]], device const float* w [[buffer(1)]], device const float* rows [[buffer(2)]],
                           device float* y [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float red[32];
    const ulong o = ((ulong) tg.y * a.H + tg.x) * a.dv + tid;
    const float z = rows[(ulong) tg.y * a.ld + a.zoff + tg.x * a.dv + tid];
    const float v = y[o] * z * sigm(z);
    const float r = rsqrt(tg_sum(v * v, red, lane, sg, ((uint) a.dv + 31) / 32) / a.dv + a.eps);
    y[o] = v * r * w[tg.x * a.dv + tid];
}

// ---- MXFP4 rows (the routed experts) ----------------------------------------------------------------------------------

constant float ML5_E2M1[16] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6, -0.0f, -0.5f, -1, -1.5f, -2, -3, -4, -6};
static inline float e8m0(uint e) { return as_type<float>(e == 0 ? 0x00400000u : e == 255 ? 0x7FC00000u : e << 23); }
// Threadgroup = 4 simdgroups, simdgroup = row r of pair p (grid ceil(R / 4) x P): y[p][r] = W_sel[p][r] . x[p / xdiv] in
// f32.  W: E2M1 codes [S][R][K / 2], elements 2c and 2c + 1 in byte c (low nibble first); E: E8M0 [S][R][K / 32].  A lane
// takes 8 values (4 bytes, one scale) at a time.
kernel void k_ml5_mx_sel(constant Ml5MxArgs& a [[buffer(0)]], device const uchar* W [[buffer(1)]], device const uchar* E [[buffer(2)]],
                         device const float* x [[buffer(3)]], device const int* sel [[buffer(4)]], device float* y [[buffer(5)]],
                         uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]]) {
    const int r = (int) tg.x * 4 + (int) sg, p = (int) tg.y;
    if (r >= a.R) return;
    const ulong row = (ulong) sel[p] * a.R + r;
    device const uchar* q = W + row * (ulong) (a.K / 2);
    device const uchar* e = E + row * (ulong) (a.K / 32);
    device const float* xp = x + (ulong) (p / a.xdiv) * a.K;
    float acc = 0;
    for (int c = (int) lane * 8; c < a.K; c += 256) {
        const uint b4 = *(device const uint*) (q + c / 2);   // 4 bytes: K / 2 is a multiple of 16, so they are aligned
        float part = 0;
        for (int i = 0; i < 4; ++i) {
            const uint b = (b4 >> (8 * i)) & 255u;
            part += ML5_E2M1[b & 15u] * xp[c + 2 * i] + ML5_E2M1[b >> 4] * xp[c + 2 * i + 1];
        }
        acc += part * e8m0(e[c / 32]);
    }
    acc = simd_sum(acc);
    if (lane == 0) y[(ulong) p * a.R + r] = acc;
}

// ---- engine helpers ---------------------------------------------------------------------------------------------------

static inline float bf(ushort h) { return as_type<float>(uint(h) << 16); }
static inline ushort f2bf(float f) { uint u = as_type<uint>(f); u += 0x7FFFu + ((u >> 16) & 1u); return ushort(u >> 16); }
// y[t][r] = W[r] . x[t] in f32 (the router and the output head, which vLLM computes in f32): W BF16 [R][K], T <= 8 rows
// of x (stride xs), y with stride ys.  Threadgroup = 4 simdgroups, simdgroup = row r, lanes over K.
kernel void k_ml5_mv_f32(constant Ml5MvArgs& a [[buffer(0)]], device const ushort* W [[buffer(1)]], device const float* x [[buffer(2)]],
                         device float* y [[buffer(3)]], uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]]) {
    const int r = (int) tg * 4 + (int) sg;
    if (r >= a.R) return;
    device const ushort* w = W + (ulong) r * a.K;
    float acc[ML5_MV_T];
    for (int t = 0; t < ML5_MV_T; ++t) acc[t] = 0;
    for (int c = (int) lane * 4; c < a.K; c += 128) {
        const float4 wv = float4(bf(w[c]), bf(w[c + 1]), bf(w[c + 2]), bf(w[c + 3]));
        for (int t = 0; t < a.T; ++t) {
            device const float* xt = x + (ulong) t * a.xs + c;
            acc[t] += dot(wv, float4(xt[0], xt[1], xt[2], xt[3]));
        }
    }
    for (int t = 0; t < a.T; ++t) {
        const float v = simd_sum(acc[t]);
        if (lane == 0) y[(ulong) t * a.ys + r] = v;
    }
}

// grid (w, T): dst[(pos0 + t) * w + i] = bf16(src[t * ss + i]) (the BF16 key and value caches)
kernel void k_ml5_store_bf16(constant Ml5StoreArgs& a [[buffer(0)]], device ushort* dst [[buffer(1)]], device const float* src [[buffer(2)]],
                             uint2 g [[thread_position_in_grid]]) {
    if ((int) g.x >= a.w) return;
    dst[(ulong) (a.pos0 + g.y) * a.w + g.x] = f2bf(src[(ulong) g.y * a.ss + g.x]);
}

// MXFP4 rows of the routed experts in the snapshot's shards (no copy): tab[e][4] = (shard << 48 | byte offset) of
// expert e's w1 codes, w1 scales, w2 codes, w2 scales.  Pair p = (token t, slot j): y[p][r] = W_ids[p][r] . x[p / xdiv].
// Threadgroup = 4 simdgroups, simdgroup = row r; a lane takes 8 values (4 bytes, read one by one: the shards' offsets
// are not aligned) at a time.
static inline device const uchar* shard_at(ulong v, device const uchar* s0, device const uchar* s1, device const uchar* s2,
                                           device const uchar* s3) {
    const uint s = (uint) (v >> 48);
    device const uchar* b = s == 0 ? s0 : s == 1 ? s1 : s == 2 ? s2 : s3;
    return b + (v & 0xFFFFFFFFFFFFul);
}
kernel void k_ml5_mx_tab(constant Ml5MxTabArgs& a [[buffer(0)]], device const uchar* s0 [[buffer(1)]], device const uchar* s1 [[buffer(2)]],
                         device const uchar* s2 [[buffer(3)]], device const uchar* s3 [[buffer(4)]], device const ulong* tab [[buffer(5)]],
                         device const int* ids [[buffer(6)]], device const float* x [[buffer(7)]], device float* y [[buffer(8)]],
                         uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]]) {
    const int r = (int) tg.x * 4 + (int) sg, p = (int) tg.y;
    if (r >= a.R) return;
    const int ex = ids[p];
    device const uchar* q = shard_at(tab[(ulong) ex * 4 + 2 * a.which], s0, s1, s2, s3) + (ulong) r * (ulong) (a.K / 2);
    device const uchar* e = shard_at(tab[(ulong) ex * 4 + 2 * a.which + 1], s0, s1, s2, s3) + (ulong) r * (ulong) (a.K / 32);
    device const float* xp = x + (ulong) (p / a.xdiv) * a.xs;
    float acc = 0;
    for (int c = (int) lane * 8; c < a.K; c += 256) {
        float part = 0;
        for (int i = 0; i < 4; ++i) {
            const uint b = q[c / 2 + i];
            part += ML5_E2M1[b & 15u] * xp[c + 2 * i] + ML5_E2M1[b >> 4] * xp[c + 2 * i + 1];
        }
        acc += part * e8m0(e[c / 32]);
    }
    acc = simd_sum(acc);
    if (lane == 0) y[(ulong) p * a.ys + r] = acc;
}

// grid (L, T): out[t][i] = sum_j wt[t][j] Y[t * k + j][i] (the routed experts' weighted sum)
kernel void k_ml5_wsum(constant Ml5SumArgs& a [[buffer(0)]], device const float* Y [[buffer(1)]], device const float* wt [[buffer(2)]],
                       device float* out [[buffer(3)]], uint2 g [[thread_position_in_grid]]) {
    if ((int) g.x >= a.L) return;
    float s = 0;
    for (int j = 0; j < a.k; ++j) s += wt[(ulong) g.y * a.k + j] * Y[((ulong) g.y * a.k + j) * a.L + g.x];
    out[(ulong) g.y * a.L + g.x] = s;
}
// Threadgroup = one row of n values (256 threads), in place: x = x rsqrt(mean x^2 + eps) w (the latent norm)
kernel void k_ml5_rmsnorm(constant Ml5SumArgs& a [[buffer(0)]], device float* x [[buffer(1)]], device const float* w [[buffer(2)]],
                          constant float& eps [[buffer(3)]], uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float red[32];
    device float* xi = x + (ulong) t * a.n;
    float ss = 0;
    for (int k = (int) tid; k < a.n; k += 256) ss += xi[k] * xi[k];
    const float r = rsqrt(tg_sum(ss, red, lane, sg, 8) / a.n + eps);
    for (int k = (int) tid; k < a.n; k += 256) xi[k] = xi[k] * r * w[k];
}
kernel void k_ml5_add(constant Ml5SumArgs& a [[buffer(0)]], device float* y [[buffer(1)]], device const float* x [[buffer(2)]],
                      uint i [[thread_position_in_grid]]) {
    if ((int) i < a.n) y[i] += x[i];
}

// grid (keys, T): sc[t][j] = sum_h (w[t][h] scale) relu(iq[t][h] . IK[j]) for keys j <= n0 + t (the DSA indexer's scores,
// fp8_mqa_logits in f32: ml5_ix_select)
kernel void k_ml5_ix_scores(constant Ml5IxArgs& a [[buffer(0)]], device const float* iq [[buffer(1)]], device const float* w [[buffer(2)]],
                            device const float* IK [[buffer(3)]], device float* sc [[buffer(4)]], uint2 g [[thread_position_in_grid]]) {
    const int j = (int) g.x, t = (int) g.y;
    if (j > a.n0 + t) return;
    float tot = 0;
    for (int h = 0; h < a.H; ++h) {
        device const float* q = iq + ((ulong) t * a.H + h) * a.D;
        device const float* k = IK + (ulong) j * a.D;
        float dot = 0;
        for (int d = 0; d < a.D; ++d) dot += q[d] * k[d];
        if (dot > 0) tot += (w[(ulong) t * a.H + h] * a.scale) * dot;
    }
    sc[(ulong) t * a.ld + j] = tot;
}

// ---- MQA --------------------------------------------------------------------------------------------------------------

static inline float bf2f(ushort h) { return as_type<float>(uint(h) << 16); }
// Threadgroup = (row t, query head h), ML5_ATT_SG simdgroups: simdgroup g takes every ML5_ATT_SG-th key of the row's
// keys (0 .. pos0 + t, or its nsel[t] keys of sel[t]), with an online softmax; lane l holds dimensions l, l + 32, ...
// of the head (hd <= 256).  The simdgroups then merge.  ml5_attend.
kernel void k_ml5_attend(constant Ml5AttArgs& a [[buffer(0)]], device const float* q [[buffer(1)]], device const ushort* K [[buffer(2)]],
                         device const ushort* V [[buffer(3)]], device const int* sel [[buffer(4)]], device const int* nsel [[buffer(5)]],
                         device float* o [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr int D = 8;   // dimensions a lane (hd <= 256)
    threadgroup float tm[ML5_ATT_SG], tl[ML5_ATT_SG], tacc[ML5_ATT_SG][256];
    const int t = (int) tg.x, h = (int) tg.y, hd = a.hd, kvh = h / (a.nh / a.nkv);
    const int ns = nsel[t], n = ns ? ns : a.pos0 + t + 1;
    device const float* qh = q + (ulong) t * a.qld + (ulong) h * hd;
    float qv[D], acc[D];
    for (int d = 0; d < D; ++d) { const int c = (int) lane + 32 * d; qv[d] = c < hd ? qh[c] : 0.0f; acc[d] = 0; }
    float m = -INFINITY, l = 0;
    for (int i = (int) sg; i < n; i += ML5_ATT_SG) {
        const int j = ns ? sel[(ulong) t * a.k + i] : i;
        device const ushort* kj = K + ((ulong) j * a.nkv + kvh) * hd;
        float dot = 0;
        for (int d = 0; d < D; ++d) { const int c = (int) lane + 32 * d; if (c < hd) dot += qv[d] * bf2f(kj[c]); }
        const float sc = simd_sum(dot) * a.scale, mn = max(m, sc), f = exp(m - mn), pj = exp(sc - mn);
        device const ushort* vj = V + ((ulong) j * a.nkv + kvh) * hd;
        for (int d = 0; d < D; ++d) { const int c = (int) lane + 32 * d; acc[d] = acc[d] * f + (c < hd ? pj * bf2f(vj[c]) : 0.0f); }
        l = l * f + pj;
        m = mn;
    }
    if (lane == 0) { tm[sg] = m; tl[sg] = l; }
    for (int d = 0; d < D; ++d) { const int c = (int) lane + 32 * d; if (c < hd) tacc[sg][c] = acc[d]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    float M = -INFINITY;
    for (int g = 0; g < ML5_ATT_SG; ++g) M = max(M, tm[g]);
    float L = 0;
    for (int g = 0; g < ML5_ATT_SG; ++g) L += tm[g] == -INFINITY ? 0.0f : tl[g] * exp(tm[g] - M);
    for (int d = 0; d < D; ++d) {
        const int c = (int) lane + 32 * d;
        if (c >= hd) continue;
        float s = 0;
        for (int g = 0; g < ML5_ATT_SG; ++g) s += tm[g] == -INFINITY ? 0.0f : tacc[g][c] * exp(tm[g] - M);
        o[(ulong) t * a.nh * hd + (ulong) h * hd + c] = s / L;
    }
}

#endif
#endif
