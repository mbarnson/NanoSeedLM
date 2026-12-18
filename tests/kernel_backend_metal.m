// tests/kernel_backend_metal.m - tests/kernel_backend.h on the Metal kernels (engine/kernels_moe.metal and
// engine/kernels_qwen4.metal, from out/res/*.metallib), dispatched as the Metal engine dispatches them.  Shared-storage
// buffers: outputs are read straight from them.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "kernel_backend.h"
#include "kernels_qwen4.metal"   // Q4*Args
#include "kernels_ml5.metal"     // Ml5*Args
#include "lfsr.h"
#include "trellis.h"

static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static id<MTLLibrary> lib, lib4, lib5;   // kernels_moe.metallib; kernels_qwen4.metallib (nil: the qwen4 calls fail)
static id<MTLBuffer> g24, g32;   // the seed tables: lfsr_stream24 (SEED4) and lfsr_stream32 (SEED4P4)

static id<MTLBuffer> buf(const void* p, size_t n) {
    id<MTLBuffer> b = [dev newBufferWithLength:n > 0 ? n : 16 options:MTLResourceStorageModeShared];
    if (p) memcpy(b.contents, p, n);
    else memset(b.contents, 0, n > 0 ? n : 16);
    return b;
}
// gs: the affine group of Q8 / Q4 weights (function constant 2); 0 or 64 leave it unset (group 64, as the engine).
// MF_TCQ: gs is the trellis group L | K << 8 | T << 16 (function constant 3)
static id<MTLComputePipelineState> pipe_g(const char* name, int fmt, int T, int gs) {
    MTLFunctionConstantValues* cv = [MTLFunctionConstantValues new];
    short f = (short) fmt, t = (short) T, g = (short) gs;
    int tq = gs;
    [cv setConstantValue:&f type:MTLDataTypeShort atIndex:0];
    [cv setConstantValue:&t type:MTLDataTypeShort atIndex:1];
    if (fmt == MF_TCQ) [cv setConstantValue:&tq type:MTLDataTypeInt atIndex:3];
    else if (gs && gs != 64) [cv setConstantValue:&g type:MTLDataTypeShort atIndex:2];
    NSError* err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name] constantValues:cv error:&err];
    id<MTLComputePipelineState> p = fn ? [dev newComputePipelineStateWithFunction:fn error:&err] : nil;
    if (!p) printf("FAIL: pipeline %s: %s\n", name, err ? err.localizedDescription.UTF8String : "not found");
    return p;
}
static id<MTLComputePipelineState> pipe_(const char* name, int fmt, int T) { return pipe_g(name, fmt, T, 0); }
typedef void (^Enc)(id<MTLComputeCommandEncoder>);
static int run(Enc enc) {
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    enc(e);
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) { printf("FAIL: command buffer: %s\n", cb.error.localizedDescription.UTF8String); return -1; }
    return 0;
}
static id<MTLBuffer> table(uint32_t (*f)(uint16_t)) {
    uint32_t* g = malloc(65536 * 4);
    for (uint32_t s = 0; s < 65536; ++s) g[s] = f((uint16_t) s);
    id<MTLBuffer> b = buf(g, 65536 * 4);
    free(g);
    return b;
}
static uint32_t stream24(uint16_t s) { return lfsr_stream24(s); }
static uint32_t stream32(uint16_t s) { return lfsr_stream32(s); }

int kt_open(char* err, int errlen) {
    dev = MTLCreateSystemDefaultDevice();
    if (!dev) { snprintf(err, (size_t) errlen, "no Metal device"); return -1; }
    queue = [dev newCommandQueue];
    NSError* e = nil;
    lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:@"out/res/kernels_moe.metallib"] error:&e];
    if (!lib) { snprintf(err, (size_t) errlen, "no out/res/kernels_moe.metallib"); return -1; }
    lib4 = [dev newLibraryWithURL:[NSURL fileURLWithPath:@"out/res/kernels_qwen4.metallib"] error:&e];
    lib5 = [dev newLibraryWithURL:[NSURL fileURLWithPath:@"out/res/kernels_ml5.metallib"] error:&e];
    g24 = table(stream24);
    g32 = table(stream32);
    return 0;
}
void kt_close(void) { lib = lib4 = nil; queue = nil; dev = nil; g24 = g32 = nil; }
const char* kt_name(void) { return "Metal"; }
int kt_mm_tile(void) { return MM_BN; }
int kt_attn_key_tile(void) { return ATTF_BK; }
int kt_seed_gemm_exact(int on) { (void) on; return 0; }   // the Metal GEMM always multiplies the f32 seed weights
int kt_has_fmt(int fmt) { return (fmt >= MF_BF16 && fmt <= MF_SEED6P8) || fmt == MF_TCQ || fmt == MF_MXFP4; }   // MF_TCQ: the gathers

// The weight's buffers (the kernels address slices themselves) and its seed table.
typedef struct { id<MTLBuffer> W, S, B, N, G; } MW;
static MW mw(const KtWeight* w) {
    MW m;
    m.W = buf(w->w, w->wn);
    m.S = buf(w->s, w->sn);
    m.B = buf(w->b, w->bn);
    m.N = buf(w->e, w->en);
    m.G = w->fmt == MF_SEED4P4 || w->fmt == MF_SEED6P8 ? g32 : g24;
    return m;
}
static int mv_dispatch(const KtWeight* w, MvArgs a, int T, int groups, id<MTLBuffer> xb, id<MTLBuffer> yb, id<MTLBuffer> sel) {
    const MW m = mw(w);
    id<MTLComputePipelineState> p = pipe_g("k_mv", w->fmt, T, w->group);
    if (!p) return -1;
    return run(^(id<MTLComputeCommandEncoder> e) {
        [e setComputePipelineState:p];
        [e setBytes:&a length:sizeof a atIndex:0];
        [e setBuffer:m.W offset:0 atIndex:1]; [e setBuffer:m.S offset:0 atIndex:2]; [e setBuffer:m.B offset:0 atIndex:3];
        [e setBuffer:xb offset:0 atIndex:4]; [e setBuffer:yb offset:0 atIndex:5]; [e setBuffer:sel offset:0 atIndex:6];
        [e setBuffer:m.G offset:0 atIndex:7]; [e setBuffer:m.N offset:0 atIndex:8];
        [e dispatchThreadgroups:MTLSizeMake((w->R + MV_RPT_G(w->fmt, T, w->K) - 1) / MV_RPT_G(w->fmt, T, w->K), groups, 1)
          threadsPerThreadgroup:MTLSizeMake(32 * MV_ROWS, 1, 1)];
    });
}
int kt_mv(const KtWeight* w, int T, int add, const float* x, float* y) {
    if (w->fmt == MF_TCQ) return 1;   // trellis rows: gathers only
    if (w->group && w->group != 32 && w->group != 64) return 1;   // affine groups 32 and 64
    const size_t yn = 4 * (size_t) T * w->R;
    id<MTLBuffer> xb = buf(x, 4 * (size_t) T * w->K), yb = buf(y, yn), sel = buf((int32_t[]) {0}, 4);
    MvArgs a = {w->K, w->R, T, 1, w->K, w->R, 0, add};
    if (mv_dispatch(w, a, T, 1, xb, yb, sel)) return -1;
    memcpy(y, yb.contents, yn);
    return 0;
}
static int ml5_mx_sel(const KtWeight* w, int P, int xdiv, const int32_t* sel, const float* x, float* y);
int kt_mv_sel(const KtWeight* w, int P, int xdiv, const int32_t* sel, const float* x, float* y) {
    if (w->fmt == MF_MXFP4) return ml5_mx_sel(w, P, xdiv, sel, x, y);
    if (w->fmt != MF_TCQ && w->group && w->group != 64) return 1;   // the Metal kernels take group 64 only
    const size_t yn = 4 * (size_t) P * w->R;
    id<MTLBuffer> xb = buf(x, 4 * (size_t) ((P + xdiv - 1) / xdiv) * w->K), yb = buf(NULL, yn), sb = buf(sel, 4 * (size_t) P);
    MvArgs a = {w->K, w->R, P, xdiv, w->K, w->R, 0, 0};
    if (mv_dispatch(w, a, 0, P, xb, yb, sb)) return -1;
    memcpy(y, yb.contents, yn);
    return 0;
}
int kt_mv_gu(const KtWeight* w, int P, int xdiv, const int32_t* sel, const float* x, float* out) {
    if (w->fmt != MF_TCQ && w->group && w->group != 64) return 1;   // the Metal kernels take group 64 only
    const int fmt = w->fmt, R = w->R, K = w->K;
    const size_t yn = 4 * (size_t) P * R;
    id<MTLBuffer> xb = buf(x, 4 * (size_t) ((P + xdiv - 1) / xdiv) * K), yb = buf(NULL, yn), sb = buf(sel, 4 * (size_t) P);
    MvArgs a = {K, R, P, xdiv, K, R, 0, 0};
    // up = the same buffers one slice on
    const size_t wsl = fmt == MF_BF16 ? 2 * (size_t) R * K : fmt == MF_Q8 ? (size_t) R * K : fmt == MF_Q4 ? (size_t) R * K / 2 : 2 * (size_t) R * K / 8;
    const size_t ssl = fmt == MF_SEED4 || fmt == MF_SEED4P4 ? 2 * (size_t) R * K / 8 : (fmt == MF_Q8 || fmt == MF_Q4) ? 2 * (size_t) R * K / 64 : 0;
    const size_t bsl = fmt == MF_SEED4 || fmt == MF_SEED4P4 ? 4 : (fmt == MF_Q8 || fmt == MF_Q4) ? 2 * (size_t) R * K / 64 : 0;
    const size_t nsl = fmt == MF_SEED4P4 ? (size_t) R * K / 16 : 0;   // one slice of exponent nibbles
    const int tqL = w->group & 255, tqK = (w->group >> 8) & 255, tqT = w->group >> 16;
    const size_t twsl = fmt == MF_TCQ ? 4 * (size_t) R * nslm_tq_row_words(K, tqT, tqL, tqK) : 0, tssl = fmt == MF_TCQ ? 2 * (size_t) R * (K / tqT) : 0;
    const MW m = mw(w);
    id<MTLComputePipelineState> p = pipe_g("k_mv_gu", fmt, 0, fmt == MF_TCQ ? w->group : 0);
    if (!p) return -1;
    if (run(^(id<MTLComputeCommandEncoder> e) {
            [e setComputePipelineState:p];
            [e setBytes:&a length:sizeof a atIndex:0];
            [e setBuffer:m.W offset:0 atIndex:1]; [e setBuffer:m.S offset:0 atIndex:2]; [e setBuffer:m.B offset:0 atIndex:3];
            [e setBuffer:xb offset:0 atIndex:4]; [e setBuffer:yb offset:0 atIndex:5]; [e setBuffer:sb offset:0 atIndex:6];
            [e setBuffer:m.G offset:0 atIndex:7];
            [e setBuffer:m.W offset:fmt == MF_TCQ ? twsl : wsl atIndex:8]; [e setBuffer:m.S offset:fmt == MF_TCQ ? tssl : ssl atIndex:9];
            [e setBuffer:m.B offset:bsl atIndex:10];
            [e setBuffer:m.N offset:0 atIndex:11]; [e setBuffer:m.N offset:nsl atIndex:12];
            [e dispatchThreadgroups:MTLSizeMake((R + MV_RPT(fmt) - 1) / MV_RPT(fmt), P, 1) threadsPerThreadgroup:MTLSizeMake(32 * MV_ROWS, 1, 1)];
        }))
        return -1;
    memcpy(out, yb.contents, yn);
    return 0;
}
static int mm_dispatch(const KtWeight* w, MmArgs a, int dense, int gy, id<MTLBuffer> xb, id<MTLBuffer> yb, id<MTLBuffer> pb,
                       id<MTLBuffer> tb) {
    const MW m = mw(w);
    id<MTLComputePipelineState> p = pipe_g("k_mm", w->fmt, dense, w->group);
    if (!p) return -1;
    return run(^(id<MTLComputeCommandEncoder> e) {
        [e setComputePipelineState:p]; [e setBytes:&a length:sizeof a atIndex:0];
        [e setBuffer:m.W offset:0 atIndex:1]; [e setBuffer:m.S offset:0 atIndex:2]; [e setBuffer:m.B offset:0 atIndex:3];
        [e setBuffer:xb offset:0 atIndex:4]; [e setBuffer:yb offset:0 atIndex:5]; [e setBuffer:pb offset:0 atIndex:6];
        [e setBuffer:m.G offset:0 atIndex:7]; [e setBuffer:tb offset:0 atIndex:8]; [e setBuffer:m.N offset:0 atIndex:9];
        [e setBuffer:yb offset:0 atIndex:10];
        [e dispatchThreadgroups:MTLSizeMake((w->R + MM_BM - 1) / MM_BM, gy, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    });
}
int kt_mm(const KtWeight* w, int T, const float* x, float* y) {
    if (w->group && w->group != 32 && w->group != 64) return 1;   // affine groups 32 and 64
    const size_t yn = 4 * (size_t) T * w->R;
    id<MTLBuffer> xb = buf(x, 4 * (size_t) T * w->K), yb = buf(y, yn);
    MmArgs a = {w->K, w->R, T, w->K, w->R, 1, 1, 0};
    if (mm_dispatch(w, a, 1, (T + MM_BN - 1) / MM_BN, xb, yb, buf(NULL, 16), buf(NULL, 16))) return -1;
    memcpy(y, yb.contents, yn);
    return 0;
}
int kt_mm_grouped(const KtWeight* w, int P, int xdiv, const int32_t* perm, const MmTile* tiles, int nt, const float* x,
                  float* y) {
    if (w->fmt == MF_MXFP4) {   // MXFP4 (ML5's experts): each tile's pairs through the selected-row kernel, for now
        int32_t* sel = (int32_t*) calloc((size_t) P, sizeof(int32_t));
        for (int i = 0; i < nt; ++i)
            for (int j = 0; j < tiles[i].count; ++j) sel[perm[tiles[i].start + j]] = tiles[i].slice;
        const int rc = ml5_mx_sel(w, P, xdiv, sel, x, y);
        free(sel);
        return rc;
    }
    if (w->fmt != MF_TCQ && w->group && w->group != 64) return 1;   // the Metal kernels take group 64 only
    const size_t yn = 4 * (size_t) P * w->R;
    id<MTLBuffer> xb = buf(x, 4 * (size_t) ((P + xdiv - 1) / xdiv) * w->K), yb = buf(NULL, yn);
    MmArgs a = {w->K, w->R, 0, w->K, w->R, xdiv, 0, 0};
    if (mm_dispatch(w, a, 0, nt, xb, yb, buf(perm, 4 * (size_t) P), buf(tiles, sizeof(MmTile) * (size_t) nt))) return -1;
    memcpy(y, yb.contents, yn);
    return 0;
}

int kt_gnorm(int d, float eps, const float* x, const uint16_t* w, float* y, int T) {
    const size_t n = 4 * (size_t) T * d;
    id<MTLBuffer> xb = buf(x, n), wb = buf(w, 2 * (size_t) d), yb = buf(NULL, n);
    id<MTLComputePipelineState> p = pipe_("k_gnorm", 0, 0);
    const int32_t dd = d;
    if (!p || run(^(id<MTLComputeCommandEncoder> e) {
            [e setComputePipelineState:p]; [e setBytes:&dd length:4 atIndex:0]; [e setBytes:&eps length:4 atIndex:1];
            [e setBuffer:xb offset:0 atIndex:2]; [e setBuffer:wb offset:0 atIndex:3]; [e setBuffer:yb offset:0 atIndex:4];
            [e dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }))
        return -1;
    memcpy(y, yb.contents, n);
    return 0;
}
static void topk_encode(id<MTLComputeCommandEncoder> e, id<MTLComputePipelineState> pt, const RouterArgs* a, id<MTLBuffer> scb,
                        id<MTLBuffer> sb, id<MTLBuffer> ib, id<MTLBuffer> tb, int T) {
    const int32_t TT = T;
    [e setComputePipelineState:pt]; [e setBytes:a length:sizeof *a atIndex:0];
    [e setBuffer:scb offset:0 atIndex:1]; [e setBuffer:sb offset:0 atIndex:2]; [e setBuffer:ib offset:0 atIndex:3];
    [e setBuffer:tb offset:0 atIndex:4]; [e setBytes:&TT length:4 atIndex:5];
    [e dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}
int kt_router(RouterArgs a, const uint16_t* W, const uint16_t* bias, const float* x, int T, int32_t* ind, float* wt) {
    id<MTLBuffer> wb = buf(W, 2 * (size_t) a.n * a.d), bb = buf(bias, 2 * (size_t) a.n), xb = buf(x, 4 * (size_t) T * a.d),
                  ib = buf(NULL, 4 * (size_t) T * a.top_k), tb = buf(NULL, 4 * (size_t) T * a.top_k),
                  sb = buf(NULL, 4 * (size_t) T * a.n), scb = buf(NULL, 4 * (size_t) T * a.n);
    id<MTLComputePipelineState> pl = pipe_("k_router_logits", 0, 0), pt = pipe_("k_router_topk", 0, 0);
    if (!pl || !pt || run(^(id<MTLComputeCommandEncoder> e) {
            [e setComputePipelineState:pl]; [e setBytes:&a length:sizeof a atIndex:0];
            [e setBuffer:wb offset:0 atIndex:1]; [e setBuffer:bb offset:0 atIndex:2]; [e setBuffer:xb offset:0 atIndex:3];
            [e setBuffer:scb offset:0 atIndex:4]; [e setBuffer:sb offset:0 atIndex:5];
            [e dispatchThreadgroups:MTLSizeMake((a.n + 7) / 8, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            topk_encode(e, pt, &a, scb, sb, ib, tb, T);
        }))
        return -1;
    memcpy(ind, ib.contents, 4 * (size_t) T * a.top_k);
    memcpy(wt, tb.contents, 4 * (size_t) T * a.top_k);
    return 0;
}
int kt_router_topk(RouterArgs a, const float* score, const float* sel, int T, int32_t* ind, float* wt) {
    id<MTLBuffer> scb = buf(score, 4 * (size_t) T * a.n), sb = buf(sel, 4 * (size_t) T * a.n),
                  ib = buf(NULL, 4 * (size_t) T * a.top_k), tb = buf(NULL, 4 * (size_t) T * a.top_k);
    id<MTLComputePipelineState> pt = pipe_("k_router_topk", 0, 0);
    if (!pt || run(^(id<MTLComputeCommandEncoder> e) { topk_encode(e, pt, &a, scb, sb, ib, tb, T); })) return -1;
    memcpy(ind, ib.contents, 4 * (size_t) T * a.top_k);
    memcpy(wt, tb.contents, 4 * (size_t) T * a.top_k);
    return 0;
}
int kt_swiglu(const float* g, const float* u, float* a, int n) {
    id<MTLBuffer> gb = buf(g, 4 * (size_t) n), ub = buf(u, 4 * (size_t) n), ab = buf(NULL, 4 * (size_t) n);
    id<MTLComputePipelineState> p = pipe_("k_swiglu", 0, 0);
    const int32_t nn = n;
    if (!p || run(^(id<MTLComputeCommandEncoder> e) {
            [e setComputePipelineState:p]; [e setBuffer:gb offset:0 atIndex:0]; [e setBuffer:ub offset:0 atIndex:1];
            [e setBuffer:ab offset:0 atIndex:2]; [e setBytes:&nn length:4 atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake((n + 63) / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }))
        return -1;
    memcpy(a, ab.contents, 4 * (size_t) n);
    return 0;
}
int kt_combine(const float* D, const float* w, const float* shared, float* x, float* v, int d, int k, int T) {
    id<MTLBuffer> Db = buf(D, 4 * (size_t) T * k * d), wb = buf(w, 4 * (size_t) T * k), shb = buf(shared, 4 * (size_t) T * d),
                  xb = buf(x, 4 * (size_t) T * d), vb = buf(NULL, 4 * (size_t) T * d);
    const int32_t dk2[2] = {d, k}, *dk = dk2;   // blocks cannot capture arrays
    id<MTLComputePipelineState> pc = pipe_("k_moe_combine", 0, 0), pv = pipe_("k_vcombine", 0, 0);
    if (!pc || !pv || run(^(id<MTLComputeCommandEncoder> e) {
            [e setComputePipelineState:pc]; [e setBuffer:Db offset:0 atIndex:0]; [e setBuffer:wb offset:0 atIndex:1];
            [e setBuffer:shb offset:0 atIndex:2]; [e setBuffer:xb offset:0 atIndex:3]; [e setBytes:dk length:8 atIndex:4];
            [e dispatchThreads:MTLSizeMake(d, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [e setComputePipelineState:pv]; [e setBuffer:Db offset:0 atIndex:0]; [e setBuffer:wb offset:0 atIndex:1];
            [e setBuffer:vb offset:0 atIndex:2]; [e setBytes:dk length:8 atIndex:3];
            [e dispatchThreads:MTLSizeMake(d, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }))
        return -1;
    memcpy(x, xb.contents, 4 * (size_t) T * d);
    memcpy(v, vb.contents, 4 * (size_t) T * d);
    return 0;
}
static void attn_encode(id<MTLComputeCommandEncoder> e, id<MTLComputePipelineState> pa, id<MTLComputePipelineState> pd,
                        const AttnArgs* a, id<MTLBuffer> qb, id<MTLBuffer> Kb, id<MTLBuffer> Vb, id<MTLBuffer> rb,
                        id<MTLBuffer> pb, id<MTLBuffer> gb, id<MTLBuffer> ob, int T) {
    [e setComputePipelineState:pa]; [e setBytes:a length:sizeof *a atIndex:0];
    [e setBuffer:qb offset:0 atIndex:1]; [e setBuffer:Kb offset:0 atIndex:2]; [e setBuffer:Vb offset:0 atIndex:3];
    [e setBuffer:rb offset:0 atIndex:4]; [e setBuffer:pb offset:0 atIndex:5];
    [e dispatchThreadgroups:MTLSizeMake(a->n_splits, a->n_kv, T) threadsPerThreadgroup:MTLSizeMake(32 * ATT_SG, 1, 1)];
    [e setComputePipelineState:pd]; [e setBytes:a length:sizeof *a atIndex:0]; [e setBuffer:pb offset:0 atIndex:1];
    [e setBuffer:gb offset:0 atIndex:2]; [e setBuffer:ob offset:0 atIndex:3];
    [e dispatchThreadgroups:MTLSizeMake(a->n_head, T, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}
int kt_rope_attn(AttnArgs a, float* q, const float* k, const float* v, uint16_t* Kc, uint16_t* Vc, int npos,
                 const RowInfo* ri, const float* inv, const float* g, float* o, int T) {
    const size_t qn = 4 * (size_t) T * a.n_head * 128, kn = 4 * (size_t) T * a.n_kv * 128, cn = 2 * (size_t) npos * a.n_kv * 128;
    id<MTLBuffer> qb = buf(q, qn), kb = buf(k, kn), vb = buf(v, kn), Kb = buf(Kc, cn), Vb = buf(Vc, cn),
                  rb = buf(ri, sizeof(RowInfo) * (size_t) T), ib = buf(inv, 4 * 64), gb = buf(g, qn), ob = buf(NULL, qn),
                  pb = buf(NULL, 4 * (size_t) T * a.n_head * a.n_splits * 130);
    const int32_t hk2[2] = {a.n_head, a.n_kv}, *hk = hk2;   // blocks cannot capture arrays
    id<MTLComputePipelineState> pr = pipe_("k_rope_kv", 0, 0), pa = pipe_("k_attn", 0, 0), pd = pipe_("k_attn_reduce", 0, 0);
    if (!pr || !pa || !pd || run(^(id<MTLComputeCommandEncoder> e) {
            [e setComputePipelineState:pr];
            [e setBuffer:qb offset:0 atIndex:0]; [e setBuffer:kb offset:0 atIndex:1]; [e setBuffer:vb offset:0 atIndex:2];
            [e setBuffer:Kb offset:0 atIndex:3]; [e setBuffer:Vb offset:0 atIndex:4]; [e setBuffer:rb offset:0 atIndex:5];
            [e setBuffer:ib offset:0 atIndex:6]; [e setBytes:hk length:8 atIndex:7];
            [e dispatchThreads:MTLSizeMake(a.n_head * 64, T, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            attn_encode(e, pa, pd, &a, qb, Kb, Vb, rb, pb, gb, ob, T);
        }))
        return -1;
    memcpy(q, qb.contents, qn);
    memcpy(Kc, Kb.contents, cn);
    memcpy(Vc, Vb.contents, cn);
    memcpy(o, ob.contents, qn);
    return 0;
}
int kt_attn(AttnArgs a, const float* q, const uint16_t* Kc, const uint16_t* Vc, int npos, const RowInfo* ri,
            const float* g, float* o, int T) {
    const size_t qn = 4 * (size_t) T * a.n_head * 128, cn = 2 * (size_t) npos * a.n_kv * 128;
    id<MTLBuffer> qb = buf(q, qn), Kb = buf(Kc, cn), Vb = buf(Vc, cn), rb = buf(ri, sizeof(RowInfo) * (size_t) T),
                  gb = buf(g, qn), ob = buf(NULL, qn), pb = buf(NULL, 4 * (size_t) T * a.n_head * a.n_splits * 130);
    id<MTLComputePipelineState> pa = pipe_("k_attn", 0, 0), pd = pipe_("k_attn_reduce", 0, 0);
    if (!pa || !pd || run(^(id<MTLComputeCommandEncoder> e) { attn_encode(e, pa, pd, &a, qb, Kb, Vb, rb, pb, gb, ob, T); }))
        return -1;
    memcpy(o, ob.contents, qn);
    return 0;
}
int kt_attn_prefill(AttnArgs a, const float* q, const uint16_t* Kc, const uint16_t* Vc, int npos, const RowInfo* ri,
                    const float* g, float* o, int T) {
    const size_t qn = 4 * (size_t) T * a.n_head * 128, cn = 2 * (size_t) npos * a.n_kv * 128;
    id<MTLBuffer> qb = buf(q, qn), Kb = buf(Kc, cn), Vb = buf(Vc, cn), rb = buf(ri, sizeof(RowInfo) * (size_t) T),
                  gb = buf(g, qn), ob = buf(NULL, qn);
    const int32_t TT = T;
    id<MTLComputePipelineState> pf = pipe_("k_attn_prefill", 0, 0);
    if (!pf || run(^(id<MTLComputeCommandEncoder> e) {
            [e setComputePipelineState:pf]; [e setBytes:&a length:sizeof a atIndex:0];
            [e setBuffer:qb offset:0 atIndex:1]; [e setBuffer:Kb offset:0 atIndex:2]; [e setBuffer:Vb offset:0 atIndex:3];
            [e setBuffer:rb offset:0 atIndex:4]; [e setBuffer:gb offset:0 atIndex:5]; [e setBuffer:ob offset:0 atIndex:6];
            [e setBytes:&TT length:4 atIndex:7];
            [e dispatchThreadgroups:MTLSizeMake((T + 8 * ATTF_RS - 1) / (8 * ATTF_RS), a.n_kv, 1)
              threadsPerThreadgroup:MTLSizeMake(32 * ATTF_G * ATTF_RS, 1, 1)];
        }))
        return -1;
    memcpy(o, ob.contents, qn);
    return 0;
}
// The 8-bit caches: values at buffers (K, V), scales at (K + 6, V + 6) of the rope kernel, (6, 7) of the decode and
// (8, 9) of the prefill kernel.
int kt_rope_kv_q8(AttnArgs a, float* q, const float* k, const float* v, KtKvQ8 kv, int npos, const RowInfo* ri,
                  const float* inv, int T) {
    const size_t qn = 4 * (size_t) T * a.n_head * 128, kn = 4 * (size_t) T * a.n_kv * 128;
    const size_t cn = (size_t) npos * a.n_kv * 128, sn = 4 * (size_t) npos * a.n_kv;
    id<MTLBuffer> qb = buf(q, qn), kb = buf(k, kn), vb = buf(v, kn), Kb = buf(kv.k, cn), Vb = buf(kv.v, cn), Ksb = buf(kv.ks, sn),
                  Vsb = buf(kv.vs, sn), rb = buf(ri, sizeof(RowInfo) * (size_t) T), ib = buf(inv, 4 * 64);
    const int32_t hk2[2] = {a.n_head, a.n_kv}, *hk = hk2;   // blocks cannot capture arrays
    id<MTLComputePipelineState> pr = pipe_("k_rope_kv_q8", 0, 0);
    if (!pr || run(^(id<MTLComputeCommandEncoder> e) {
            [e setComputePipelineState:pr];
            [e setBuffer:qb offset:0 atIndex:0]; [e setBuffer:kb offset:0 atIndex:1]; [e setBuffer:vb offset:0 atIndex:2];
            [e setBuffer:Kb offset:0 atIndex:3]; [e setBuffer:Vb offset:0 atIndex:4]; [e setBuffer:rb offset:0 atIndex:5];
            [e setBuffer:ib offset:0 atIndex:6]; [e setBytes:hk length:8 atIndex:7];
            [e setBuffer:Ksb offset:0 atIndex:8]; [e setBuffer:Vsb offset:0 atIndex:9];
            [e dispatchThreads:MTLSizeMake(a.n_head * 64, T, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }))
        return -1;
    memcpy(q, qb.contents, qn);
    memcpy(kv.k, Kb.contents, cn);
    memcpy(kv.v, Vb.contents, cn);
    memcpy(kv.ks, Ksb.contents, sn);
    memcpy(kv.vs, Vsb.contents, sn);
    return 0;
}
int kt_attn_q8(AttnArgs a, const float* q, KtKvQ8 kv, int npos, const RowInfo* ri, const float* g, float* o, int T) {
    const size_t qn = 4 * (size_t) T * a.n_head * 128, cn = (size_t) npos * a.n_kv * 128, sn = 4 * (size_t) npos * a.n_kv;
    id<MTLBuffer> qb = buf(q, qn), Kb = buf(kv.k, cn), Vb = buf(kv.v, cn), Ksb = buf(kv.ks, sn), Vsb = buf(kv.vs, sn),
                  rb = buf(ri, sizeof(RowInfo) * (size_t) T), gb = buf(g, qn), ob = buf(NULL, qn),
                  pb = buf(NULL, 4 * (size_t) T * a.n_head * a.n_splits * 130);
    id<MTLComputePipelineState> pa = pipe_("k_attn_q8", 0, 0), pd = pipe_("k_attn_reduce", 0, 0);
    if (!pa || !pd || run(^(id<MTLComputeCommandEncoder> e) {
            [e setBuffer:Ksb offset:0 atIndex:6]; [e setBuffer:Vsb offset:0 atIndex:7];   // kept across the pipeline switch
            attn_encode(e, pa, pd, &a, qb, Kb, Vb, rb, pb, gb, ob, T);
        }))
        return -1;
    memcpy(o, ob.contents, qn);
    return 0;
}
int kt_attn_prefill_q8(AttnArgs a, const float* q, KtKvQ8 kv, int npos, const RowInfo* ri, const float* g, float* o, int T) {
    const size_t qn = 4 * (size_t) T * a.n_head * 128, cn = (size_t) npos * a.n_kv * 128, sn = 4 * (size_t) npos * a.n_kv;
    id<MTLBuffer> qb = buf(q, qn), Kb = buf(kv.k, cn), Vb = buf(kv.v, cn), Ksb = buf(kv.ks, sn), Vsb = buf(kv.vs, sn),
                  rb = buf(ri, sizeof(RowInfo) * (size_t) T), gb = buf(g, qn), ob = buf(NULL, qn);
    const int32_t TT = T;
    id<MTLComputePipelineState> pf = pipe_("k_attn_prefill_q8", 0, 0);
    if (!pf || run(^(id<MTLComputeCommandEncoder> e) {
            [e setComputePipelineState:pf]; [e setBytes:&a length:sizeof a atIndex:0];
            [e setBuffer:qb offset:0 atIndex:1]; [e setBuffer:Kb offset:0 atIndex:2]; [e setBuffer:Vb offset:0 atIndex:3];
            [e setBuffer:rb offset:0 atIndex:4]; [e setBuffer:gb offset:0 atIndex:5]; [e setBuffer:ob offset:0 atIndex:6];
            [e setBytes:&TT length:4 atIndex:7]; [e setBuffer:Ksb offset:0 atIndex:8]; [e setBuffer:Vsb offset:0 atIndex:9];
            [e dispatchThreadgroups:MTLSizeMake((T + 8 * ATTF_RS - 1) / (8 * ATTF_RS), a.n_kv, 1)
              threadsPerThreadgroup:MTLSizeMake(32 * ATTF_G * ATTF_RS, 1, 1)];
        }))
        return -1;
    memcpy(o, ob.contents, qn);
    return 0;
}
// ---- MLA -------------------------------------------------------------------------------------------------------------
int kt_heads_mv(int H, int O, int I, const uint16_t* W, const float* x, int xs, int hs, const float* g, float* y, int T) {
    const size_t xn = 4 * ((size_t) (T - 1) * xs + (size_t) (H - 1) * hs + I), yn = 4 * (size_t) T * H * O;
    id<MTLBuffer> wb = buf(W, 2 * (size_t) H * O * I), xb = buf(x, xn), gb = buf(g, g ? yn : 16), yb = buf(NULL, yn);
    const int R = I / 8 > 16 ? 1 : O * H / 8 >= 2048 ? 8 : 2;   // rows per simdgroup, as the engine
    const HmvArgs a = {H, O, I, xs, hs, g != NULL, {R, 0}};
    if (T > MV_MAXT) {   // prompt rows, as the engine runs them: a GEMM per head (k_mm), with the gate
        const MmArgs m = {I, O, T, xs, H * O, 1, g ? 2 : 0, 0};
        id<MTLComputePipelineState> pm = pipe_("k_mm", MF_BF16, 1);
        if (!pm || run(^(id<MTLComputeCommandEncoder> e) {
                [e setComputePipelineState:pm]; [e setBytes:&m length:sizeof m atIndex:0];
                for (int i = 2; i <= 9; ++i) if (i != 4 && i != 5) [e setBuffer:wb offset:0 atIndex:(NSUInteger) i];
                for (int h = 0; h < H; ++h) {
                    [e setBuffer:wb offset:(NSUInteger) h * O * I * 2 atIndex:1];
                    [e setBuffer:xb offset:(NSUInteger) h * hs * 4 atIndex:4];
                    [e setBuffer:yb offset:(NSUInteger) h * O * 4 atIndex:5];
                    [e setBuffer:(g ? gb : yb) offset:(NSUInteger) h * O * 4 atIndex:10];
                    [e dispatchThreadgroups:MTLSizeMake((O + MM_BM - 1) / MM_BM, (T + MM_BN - 1) / MM_BN, 1)
                      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
            }))
            return -1;
        memcpy(y, yb.contents, yn);
        return 0;
    }
    id<MTLComputePipelineState> pp = pipe_("k_heads_mv", 0, 0);
    if (!pp || run(^(id<MTLComputeCommandEncoder> e) {
            [e setComputePipelineState:pp]; [e setBytes:&a length:sizeof a atIndex:0];
            [e setBuffer:wb offset:0 atIndex:1]; [e setBuffer:xb offset:0 atIndex:2]; [e setBuffer:gb offset:0 atIndex:3];
            [e setBuffer:yb offset:0 atIndex:4];
            [e dispatchThreads:MTLSizeMake((size_t) (O + R - 1) / R * 32, H, T) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }))
        return -1;
    memcpy(y, yb.contents, yn);
    return 0;
}
// MLA cache bytes a position for n values in fmt (ENG_KV_*: 0 BF16, 2 FP8, 3 FP4): codes, block scales
// (key: the RoPE key, all FP8 when quantized; else the latent)
static int kv_lead(int fmt, int n, int key) { return fmt == 3 && !key ? (n < MLA_FP4_LEAD ? n : MLA_FP4_LEAD) : n; }
static size_t kv_rowb(int fmt, int n, int key) {
    return fmt >= 2 ? (size_t) (kv_lead(fmt, n, key) + (n - kv_lead(fmt, n, key)) / 2) : 2 * (size_t) n;
}
static size_t kv_srowb(int fmt, int n, int key) {
    return fmt >= 2 ? (size_t) (kv_lead(fmt, n, key) / 32 + (n - kv_lead(fmt, n, key)) / 16) : 0;
}
static int mla_attn_x(int fmt, int n_head, float scale, const int* kb, int nb, const float* qn, const float* qr, const float* kn,
                      const float* vn, const void* Kc, const uint8_t* Ks, int npos, const RowInfo* ri, const float* g, float* o, int T) {
    const int ld = n_head * 128, Tp = (T + 8 * MLPF_R - 1) / (8 * MLPF_R) * (8 * MLPF_R), nk = kb[nb];
    const size_t qn_n = 4 * (size_t) T * ld, pad_n = 4 * (size_t) Tp * ld, kv_n = 4 * (size_t) nk * ld;
    id<MTLBuffer> qb = buf(NULL, pad_n), rb_ = buf(NULL, pad_n), kb_ = buf(NULL, kv_n + 4 * (size_t) MLPF_BK * ld),
                  vb = buf(NULL, kv_n + 4 * (size_t) MLPF_BK * ld), Kb = buf(Kc, kv_rowb(fmt, 128, 1) * (size_t) npos),
                  Sb = buf(Ks, kv_srowb(fmt, 128, 1) * (size_t) npos),
                  rib = buf(ri, sizeof(RowInfo) * (size_t) T), mb = buf(NULL, 4 * (size_t) Tp * n_head),
                  lb = buf(NULL, 4 * (size_t) Tp * n_head), ob = buf(NULL, pad_n), gb = buf(g, qn_n), out = buf(NULL, qn_n);
    memcpy(qb.contents, qn, qn_n);
    memcpy(rb_.contents, qr, qn_n);
    memcpy(kb_.contents, kn, kv_n);
    memcpy(vb.contents, vn, kv_n);
    id<MTLComputePipelineState> pp = pipe_("k_mla_prefill", fmt, 0);
    if (!pp || run(^(id<MTLComputeCommandEncoder> e) {
            [e setComputePipelineState:pp];
            for (int i = 0; i < nb; ++i) {
                const MlpArgs a = {n_head, kb[i], kb[i + 1], i == 0, i == nb - 1, scale, T, 0};
                [e setBytes:&a length:sizeof a atIndex:0];
                [e setBuffer:qb offset:0 atIndex:1]; [e setBuffer:rb_ offset:0 atIndex:2];
                [e setBuffer:kb_ offset:(NSUInteger) kb[i] * ld * 4 atIndex:3]; [e setBuffer:vb offset:(NSUInteger) kb[i] * ld * 4 atIndex:4];
                [e setBuffer:Kb offset:0 atIndex:5]; [e setBuffer:rib offset:0 atIndex:6]; [e setBuffer:mb offset:0 atIndex:7];
                [e setBuffer:lb offset:0 atIndex:8]; [e setBuffer:ob offset:0 atIndex:9]; [e setBuffer:gb offset:0 atIndex:10];
                [e setBuffer:out offset:0 atIndex:11]; [e setBuffer:Sb offset:0 atIndex:12];
                [e dispatchThreadgroups:MTLSizeMake((NSUInteger) Tp / (8 * MLPF_R), (NSUInteger) n_head, 1)
                  threadsPerThreadgroup:MTLSizeMake(32 * MLPF_R, 1, 1)];
            }
        }))
        return -1;
    memcpy(o, out.contents, qn_n);
    return 0;
}
int kt_mla_attn_x(int n_head, float scale, const int* kb, int nb, const float* qn, const float* qr, const float* kn,
                  const float* vn, const uint16_t* Kc, int npos, const RowInfo* ri, const float* g, float* o, int T) {
    return mla_attn_x(0, n_head, scale, kb, nb, qn, qr, kn, vn, Kc, NULL, npos, ri, g, o, T);
}
int kt_mla_attn_xq(int fmt, int n_head, float scale, const int* kb, int nb, const float* qn, const float* qr, const float* kn,
                   const float* vn, const uint8_t* Kq, const uint8_t* Ks, int npos, const RowInfo* ri, const float* g, float* o, int T) {
    return mla_attn_x(fmt, n_head, scale, kb, nb, qn, qr, kn, vn, Kq, Ks, npos, ri, g, o, T);
}
static int mla_rope(MlaArgs a, int fmt, float* qr, const float* kr, const float* c, void* Kc, void* Vc, uint8_t* Ks, uint8_t* Vs,
                    int npos, const RowInfo* ri, const float* inv, int T) {
    const size_t qn = 4 * (size_t) T * a.n_head * 128, kn = kv_rowb(fmt, 128, 1) * npos, vn = kv_rowb(fmt, a.r, 0) * npos;
    const size_t ksn = kv_srowb(fmt, 128, 1) * npos, vsn = kv_srowb(fmt, a.r, 0) * npos;
    id<MTLBuffer> qb = buf(qr, qn), kb = buf(kr, 4 * (size_t) T * 128), cb = buf(c, 4 * (size_t) T * a.r),
                  Kb = buf(Kc, kn), Vb = buf(Vc, vn), Ksb = buf(Ks, ksn), Vsb = buf(Vs, vsn),
                  rb = buf(ri, sizeof(RowInfo) * (size_t) T), ib = buf(inv, 4 * 64);
    id<MTLComputePipelineState> pp = pipe_("k_mla_rope", fmt, 0);
    const int nx = (a.n_head + 1) * 64 > a.r ? (a.n_head + 1) * 64 : a.r;
    if (!pp || run(^(id<MTLComputeCommandEncoder> e) {
            [e setComputePipelineState:pp]; [e setBytes:&a length:sizeof a atIndex:0];
            [e setBuffer:qb offset:0 atIndex:1]; [e setBuffer:kb offset:0 atIndex:2]; [e setBuffer:cb offset:0 atIndex:3];
            [e setBuffer:Kb offset:0 atIndex:4]; [e setBuffer:Vb offset:0 atIndex:5]; [e setBuffer:rb offset:0 atIndex:6];
            [e setBuffer:ib offset:0 atIndex:7]; [e setBuffer:Ksb offset:0 atIndex:8]; [e setBuffer:Vsb offset:0 atIndex:9];
            [e dispatchThreads:MTLSizeMake(nx, T, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }))
        return -1;
    memcpy(qr, qb.contents, qn);
    memcpy(Kc, Kb.contents, kn);
    memcpy(Vc, Vb.contents, vn);
    if (Ks) { memcpy(Ks, Ksb.contents, ksn); memcpy(Vs, Vsb.contents, vsn); }
    return 0;
}
int kt_mla_rope(MlaArgs a, float* qr, const float* kr, const float* c, uint16_t* Kc, uint16_t* Vc, int npos,
                const RowInfo* ri, const float* inv, int T) {
    return mla_rope(a, 0, qr, kr, c, Kc, Vc, NULL, NULL, npos, ri, inv, T);
}
int kt_mla_rope_q(MlaArgs a, int fmt, float* qr, const float* kr, const float* c, KtKvMla kv, int npos, const RowInfo* ri,
                  const float* inv, int T) {
    return mla_rope(a, fmt, qr, kr, c, kv.k, kv.v, kv.ks, kv.vs, npos, ri, inv, T);
}
static int mla_attn(MlaArgs a, int fmt, const float* ql, const float* qr, const void* Kc, const void* Vc, const uint8_t* Ks,
                    const uint8_t* Vs, int npos, const RowInfo* ri, float* olat, int T) {
    const size_t on = 4 * (size_t) T * a.n_head * a.r;
    id<MTLBuffer> lb = buf(ql, on), qb = buf(qr, 4 * (size_t) T * a.n_head * 128), Kb = buf(Kc, kv_rowb(fmt, 128, 1) * npos),
                  Vb = buf(Vc, kv_rowb(fmt, a.r, 0) * npos), Ksb = buf(Ks, kv_srowb(fmt, 128, 1) * npos),
                  Vsb = buf(Vs, kv_srowb(fmt, a.r, 0) * npos), rb = buf(ri, sizeof(RowInfo) * (size_t) T), ob = buf(NULL, on),
                  pb = buf(NULL, 4 * (size_t) T * a.n_head * a.n_splits * (a.r + 2));
    id<MTLComputePipelineState> pa = pipe_("k_mla_attn", fmt, (a.r + MLAF_DC - 1) / MLAF_DC), pd = pipe_("k_mla_reduce", 0, 0);
    if (!pa || !pd) return -1;
    const int ng = (a.n_head + MLAF_Q - 1) / MLAF_Q;
    if (run(^(id<MTLComputeCommandEncoder> e) {
            [e setComputePipelineState:pa]; [e setBytes:&a length:sizeof a atIndex:0];
            [e setBuffer:lb offset:0 atIndex:1]; [e setBuffer:qb offset:0 atIndex:2]; [e setBuffer:Kb offset:0 atIndex:3];
            [e setBuffer:Vb offset:0 atIndex:4]; [e setBuffer:rb offset:0 atIndex:5];
            [e setBuffer:(a.n_splits > 1 ? pb : ob) offset:0 atIndex:6];
            [e setBuffer:Ksb offset:0 atIndex:7]; [e setBuffer:Vsb offset:0 atIndex:8];
            [e dispatchThreadgroups:MTLSizeMake(a.n_splits, ng, T) threadsPerThreadgroup:MTLSizeMake(32 * MLAF_SG, 1, 1)];
            if (a.n_splits > 1) {
                [e setComputePipelineState:pd]; [e setBytes:&a length:sizeof a atIndex:0];
                [e setBuffer:pb offset:0 atIndex:1]; [e setBuffer:ob offset:0 atIndex:2];
                [e dispatchThreadgroups:MTLSizeMake(a.n_head, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }))
        return -1;
    memcpy(olat, ob.contents, on);
    return 0;
}
int kt_mla_attn(MlaArgs a, const float* ql, const float* qr, const uint16_t* Kc, const uint16_t* Vc, int npos,
                const RowInfo* ri, float* olat, int T) {
    return mla_attn(a, 0, ql, qr, Kc, Vc, NULL, NULL, npos, ri, olat, T);
}
int kt_mla_attn_q(MlaArgs a, int fmt, const float* ql, const float* qr, KtKvMla kv, int npos, const RowInfo* ri, float* olat, int T) {
    return mla_attn(a, fmt, ql, qr, kv.k, kv.v, kv.ks, kv.vs, npos, ri, olat, T);
}

int kt_embed(int fmt, const uint16_t* E, const uint32_t* q8, const uint16_t* s8, const uint16_t* b8, int V, int d,
             const int32_t* ids, int n, float* x) {
    id<MTLBuffer> Eb = buf(E, 2 * (size_t) V * d), Qb = buf(q8, (size_t) V * d), Sb = buf(s8, 2 * (size_t) V * d / 64),
                  Bb = buf(b8, 2 * (size_t) V * d / 64), ib = buf(ids, 4 * (size_t) n), xb = buf(NULL, 4 * (size_t) n * d);
    const int32_t d2 = d;
    id<MTLComputePipelineState> p = pipe_("k_embed", fmt, 0);
    if (!p || run(^(id<MTLComputeCommandEncoder> e) {
            [e setComputePipelineState:p]; [e setBytes:&d2 length:4 atIndex:0]; [e setBuffer:Eb offset:0 atIndex:1];
            [e setBuffer:Qb offset:0 atIndex:2]; [e setBuffer:Sb offset:0 atIndex:3]; [e setBuffer:Bb offset:0 atIndex:4];
            [e setBuffer:ib offset:0 atIndex:5]; [e setBuffer:xb offset:0 atIndex:6];
            [e dispatchThreads:MTLSizeMake(d, n, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }))
        return -1;
    memcpy(x, xb.contents, 4 * (size_t) n * d);
    return 0;
}
int kt_embed_seed(const KtWeight* w, const int32_t* ids, int n, float* x) {
    const MW m = mw(w);
    id<MTLBuffer> ib = buf(ids, 4 * (size_t) n), xb = buf(NULL, 4 * (size_t) n * w->K);
    const int32_t d2 = w->K;
    id<MTLComputePipelineState> p = pipe_("k_embed", w->fmt, 0);
    if (!p || run(^(id<MTLComputeCommandEncoder> e) {   // 1 seeds, 3 coefficient words, 4 bias, 7 the 32-bit table, 8 codes
            [e setComputePipelineState:p]; [e setBytes:&d2 length:4 atIndex:0]; [e setBuffer:m.W offset:0 atIndex:1];
            [e setBuffer:m.W offset:0 atIndex:2]; [e setBuffer:m.S offset:0 atIndex:3]; [e setBuffer:m.B offset:0 atIndex:4];
            [e setBuffer:ib offset:0 atIndex:5]; [e setBuffer:xb offset:0 atIndex:6]; [e setBuffer:m.G offset:0 atIndex:7];
            [e setBuffer:m.N offset:0 atIndex:8];
            [e dispatchThreads:MTLSizeMake(w->K, n, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }))
        return -1;
    memcpy(x, xb.contents, 4 * (size_t) n * w->K);
    return 0;
}
int kt_heads_q(int fmt, int tr, int H, int O, int I, const void* codes, const uint16_t* scales, const uint16_t* biases,
               const float* x, int xs, int hs, const float* g, float* y, int T) {
    const size_t n = (size_t) O * I, cb = fmt == MF_BF16 ? 2 * n : fmt == MF_Q8 ? n : n / 2, sb = n / 64 * 2;
    const size_t xn = 4 * ((size_t) (T - 1) * xs + (size_t) (H - 1) * hs + I), yn = 4 * (size_t) T * H * O;
    id<MTLBuffer> wb = buf(codes, cb * H), sbuf = buf(scales, fmt == MF_BF16 ? 0 : sb * H), bbuf = buf(biases, fmt == MF_BF16 ? 0 : sb * H),
                  xb = buf(x, xn), gb = buf(g, g ? yn : 16), yb = buf(NULL, yn);
    if (T <= MV_MAXT && !tr) {   // the decode matvec
        const int R = I / 8 > 16 ? 1 : O * H / 8 >= 2048 ? 8 : 2;   // rows per simdgroup, as the engine
    const HmvArgs a = {H, O, I, xs, hs, g != NULL, {R, 0}};
        id<MTLComputePipelineState> pp = pipe_("k_heads_mv", fmt, 0);
        if (!pp || run(^(id<MTLComputeCommandEncoder> e) {
                [e setComputePipelineState:pp]; [e setBytes:&a length:sizeof a atIndex:0];
                [e setBuffer:wb offset:0 atIndex:1]; [e setBuffer:xb offset:0 atIndex:2]; [e setBuffer:gb offset:0 atIndex:3];
                [e setBuffer:yb offset:0 atIndex:4]; [e setBuffer:sbuf offset:0 atIndex:5]; [e setBuffer:bbuf offset:0 atIndex:6];
                [e dispatchThreads:MTLSizeMake((size_t) (O + R - 1) / R * 32, H, T) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }))
            return -1;
    } else {   // prompt rows: a GEMM per head (tr: W_h read transposed)
        const MmArgs m = {I, O, T, xs, H * O, 1, g ? 2 : 0, 0};
        id<MTLComputePipelineState> pm = pipe_("k_mm", fmt, tr ? 2 : 1);
        if (!pm || run(^(id<MTLComputeCommandEncoder> e) {
                [e setComputePipelineState:pm]; [e setBytes:&m length:sizeof m atIndex:0];
                for (int i = 6; i <= 9; ++i) [e setBuffer:wb offset:0 atIndex:(NSUInteger) i];
                for (int h = 0; h < H; ++h) {
                    [e setBuffer:wb offset:(NSUInteger) (h * cb) atIndex:1];
                    [e setBuffer:(fmt == MF_BF16 ? wb : sbuf) offset:(NSUInteger) (fmt == MF_BF16 ? 0 : h * sb) atIndex:2];
                    [e setBuffer:(fmt == MF_BF16 ? wb : bbuf) offset:(NSUInteger) (fmt == MF_BF16 ? 0 : h * sb) atIndex:3];
                    [e setBuffer:xb offset:(NSUInteger) h * hs * 4 atIndex:4];
                    [e setBuffer:yb offset:(NSUInteger) h * O * 4 atIndex:5];
                    [e setBuffer:(g ? gb : yb) offset:(NSUInteger) h * O * 4 atIndex:10];
                    [e dispatchThreadgroups:MTLSizeMake((O + MM_BM - 1) / MM_BM, (T + MM_BN - 1) / MM_BN, 1)
                      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
            }))
            return -1;
    }
    memcpy(y, yb.contents, yn);
    return 0;
}
static int heads_seed(int fmt, int tr, int H, int O, int I, const uint16_t* seeds, const void* coefs, const int32_t* ebias,
                      const uint8_t* ecodes, const float* x, int xs, int hs, const float* g, float* y, int T) {
    const size_t nb = (size_t) O * I / 8, cw = fmt == MF_SEED6P8 ? 4 : 2;
    const size_t xn = 4 * ((size_t) (T - 1) * xs + (size_t) (H - 1) * hs + I), yn = 4 * (size_t) T * H * O;
    static id<MTLBuffer> tab;
    if (!tab) {   // the 32-bit stream table (lfsr.h)
        tab = buf(NULL, 4 * 65536);
        for (uint32_t s = 0; s < 65536; ++s) ((uint32_t*) tab.contents)[s] = lfsr_stream32((uint16_t) s);
    }
    id<MTLBuffer> sb = buf(seeds, 2 * nb * H), cb = buf(coefs, cw * nb * H), eb = buf(ebias, 4 * (size_t) H), nb4 = buf(ecodes, nb * H / 2),
                  xb = buf(x, xn), gb = buf(g, g ? yn : 16), yb = buf(NULL, yn);
    if (T <= MV_MAXT && !tr) {
        const int R = I / 8 > 16 ? 1 : O * H / 8 >= 2048 ? 8 : 2;   // rows per simdgroup, as the engine
    const HmvArgs a = {H, O, I, xs, hs, g != NULL, {R, 0}};
        id<MTLComputePipelineState> pp = pipe_("k_heads_mv", fmt, 0);
        if (!pp || run(^(id<MTLComputeCommandEncoder> e) {
                [e setComputePipelineState:pp]; [e setBytes:&a length:sizeof a atIndex:0];
                [e setBuffer:sb offset:0 atIndex:1]; [e setBuffer:xb offset:0 atIndex:2]; [e setBuffer:gb offset:0 atIndex:3];
                [e setBuffer:yb offset:0 atIndex:4]; [e setBuffer:cb offset:0 atIndex:5]; [e setBuffer:eb offset:0 atIndex:6];
                [e setBuffer:tab offset:0 atIndex:7]; [e setBuffer:nb4 offset:0 atIndex:8];
                [e dispatchThreads:MTLSizeMake((size_t) (O + R - 1) / R * 32, H, T) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }))
            return -1;
    } else {   // prompt rows, as the engine: the map decoded to BF16 once (k_heads_deq), then the BF16 GEMMs
        const int32_t da2[4] = {tr ? I : O, tr ? O : I, H, fmt == MF_SEED6P8}, *da = da2;   // the stored [H][rows][cols]; blocks cannot capture arrays
        id<MTLBuffer> wb = buf(NULL, 2 * nb * 8 * H);
        const MmArgs m = {I, O, T, xs, H * O, 1, g ? 2 : 0, 0};
        id<MTLComputePipelineState> pd = pipe_("k_heads_deq", 0, 0), pm = pipe_("k_mm", MF_BF16, tr ? 2 : 1);
        if (!pd || !pm || run(^(id<MTLComputeCommandEncoder> e) {
                [e setComputePipelineState:pd];
                [e setBuffer:sb offset:0 atIndex:0]; [e setBuffer:cb offset:0 atIndex:1]; [e setBuffer:eb offset:0 atIndex:2];
                [e setBuffer:tab offset:0 atIndex:3]; [e setBuffer:nb4 offset:0 atIndex:4]; [e setBuffer:wb offset:0 atIndex:5];
                [e setBytes:da length:sizeof da2 atIndex:6];
                [e dispatchThreads:MTLSizeMake(nb * H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                [e setComputePipelineState:pm]; [e setBytes:&m length:sizeof m atIndex:0];
                for (int i = 2; i <= 9; ++i) if (i != 4 && i != 5) [e setBuffer:wb offset:0 atIndex:(NSUInteger) i];
                for (int h = 0; h < H; ++h) {
                    [e setBuffer:wb offset:(NSUInteger) (h * nb * 16) atIndex:1];
                    [e setBuffer:xb offset:(NSUInteger) h * hs * 4 atIndex:4];
                    [e setBuffer:yb offset:(NSUInteger) h * O * 4 atIndex:5];
                    [e setBuffer:(g ? gb : yb) offset:(NSUInteger) h * O * 4 atIndex:10];
                    [e dispatchThreadgroups:MTLSizeMake((O + MM_BM - 1) / MM_BM, (T + MM_BN - 1) / MM_BN, 1)
                      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
            }))
            return -1;
    }
    memcpy(y, yb.contents, yn);
    return 0;
}
int kt_heads_seed(int tr, int H, int O, int I, const uint16_t* seeds, const uint16_t* coefs, const int32_t* ebias,
                  const uint8_t* ecodes, const float* x, int xs, int hs, const float* g, float* y, int T) {
    return heads_seed(MF_SEED4P4, tr, H, O, I, seeds, coefs, ebias, ecodes, x, xs, hs, g, y, T);
}
int kt_heads_seed8(int tr, int H, int O, int I, const uint16_t* seeds, const uint32_t* coefs, const int32_t* ebias,
                   const uint8_t* ecodes, const float* x, int xs, int hs, const float* g, float* y, int T) {
    return heads_seed(MF_SEED6P8, tr, H, O, I, seeds, coefs, ebias, ecodes, x, xs, hs, g, y, T);
}
int kt_heads_mm_t(int H, int O, int I, const uint16_t* W, const float* x, int xs, int hs, float* y, int T) {
    const size_t xn = 4 * ((size_t) (T - 1) * xs + (size_t) (H - 1) * hs + I), yn = 4 * (size_t) T * H * O;
    id<MTLBuffer> wb = buf(W, 2 * (size_t) H * O * I), xb = buf(x, xn), yb = buf(NULL, yn);
    const MmArgs m = {I, O, T, xs, H * O, 1, 0, 0};
    id<MTLComputePipelineState> pm = pipe_("k_mm", MF_BF16, 2);
    if (!pm || run(^(id<MTLComputeCommandEncoder> e) {
            [e setComputePipelineState:pm]; [e setBytes:&m length:sizeof m atIndex:0];
            for (int i = 2; i <= 10; ++i) if (i != 4 && i != 5) [e setBuffer:wb offset:0 atIndex:(NSUInteger) i];
            for (int h = 0; h < H; ++h) {
                [e setBuffer:wb offset:(NSUInteger) h * O * I * 2 atIndex:1];
                [e setBuffer:xb offset:(NSUInteger) h * hs * 4 atIndex:4];
                [e setBuffer:yb offset:(NSUInteger) h * O * 4 atIndex:5];
                [e dispatchThreadgroups:MTLSizeMake((O + MM_BM - 1) / MM_BM, (T + MM_BN - 1) / MM_BN, 1)
                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        }))
        return -1;
    memcpy(y, yb.contents, yn);
    return 0;
}
int kt_kv_f32(int fmt, const uint8_t* codes, const uint8_t* scales, int len, int rows, float* y) {
    const uint32_t n = (uint32_t) len * rows, l = (uint32_t) len;
    id<MTLBuffer> cb = buf(codes, kv_rowb(fmt, len, 0) * rows), sb = buf(scales, kv_srowb(fmt, len, 0) * rows), yb = buf(NULL, 4 * (size_t) n);
    id<MTLComputePipelineState> pp = pipe_("k_kv_f32", fmt, 0);
    if (!pp || run(^(id<MTLComputeCommandEncoder> e) {
            [e setComputePipelineState:pp]; [e setBuffer:cb offset:0 atIndex:0]; [e setBuffer:yb offset:0 atIndex:1];
            [e setBytes:&n length:4 atIndex:2]; [e setBuffer:sb offset:0 atIndex:3]; [e setBytes:&l length:4 atIndex:4];
            [e dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }))
        return -1;
    memcpy(y, yb.contents, 4 * (size_t) n);
    return 0;
}
int kt_bf16_f32(const uint16_t* x, float* y, int n) {
    id<MTLBuffer> xb = buf(x, 2 * (size_t) n), yb = buf(NULL, 4 * (size_t) n);
    const uint32_t nn = (uint32_t) n;
    id<MTLComputePipelineState> pp = pipe_("k_bf16_f32", 0, 0);
    if (!pp || run(^(id<MTLComputeCommandEncoder> e) {
            [e setComputePipelineState:pp]; [e setBuffer:xb offset:0 atIndex:0]; [e setBuffer:yb offset:0 atIndex:1];
            [e setBytes:&nn length:4 atIndex:2];
            [e dispatchThreads:MTLSizeMake((NSUInteger) n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }))
        return -1;
    memcpy(y, yb.contents, 4 * (size_t) n);
    return 0;
}
int kt_xtx(const float* x, int T, int xs, int D, int nb, float* H) {
    const size_t hn = 4 * (size_t) nb * D * D;
    id<MTLBuffer> xb = buf(x, 4 * ((size_t) (T - 1) * xs + (size_t) nb * D)), hb = buf(H, hn);
    const int32_t a2[4] = {D, T, xs, D}, *a = a2;   // blocks cannot capture arrays
    id<MTLComputePipelineState> pp = pipe_("k_xtx", 0, 0);
    if (!pp || run(^(id<MTLComputeCommandEncoder> e) {
            [e setComputePipelineState:pp]; [e setBuffer:xb offset:0 atIndex:0]; [e setBuffer:hb offset:0 atIndex:1];
            [e setBytes:a length:16 atIndex:2];
            [e dispatchThreadgroups:MTLSizeMake((NSUInteger) D / 32, (NSUInteger) D / 32, (NSUInteger) nb) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }))
        return -1;
    memcpy(H, hb.contents, hn);
    return 0;
}
int kt_argmax(const float* logits, int V, int n, int32_t* out) {
    id<MTLBuffer> lb = buf(logits, 4 * (size_t) V * n), ob = buf(NULL, 4 * (size_t) n);
    const int32_t vv = V;
    id<MTLComputePipelineState> p = pipe_("k_argmax", 0, 0);
    if (!p || run(^(id<MTLComputeCommandEncoder> e) {
            [e setComputePipelineState:p]; [e setBuffer:lb offset:0 atIndex:0]; [e setBuffer:ob offset:0 atIndex:1];
            [e setBytes:&vv length:4 atIndex:2];
            [e dispatchThreadgroups:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
        }))
        return -1;
    memcpy(out, ob.contents, 4 * (size_t) n);
    return 0;
}
int kt_mla_prefill(MlaArgs a, const float* q, const float* qr, const uint16_t* Kc, const uint16_t* Vc, int npos, const RowInfo* ri,
                   const uint16_t* Wql, const uint16_t* Wvu, const float* g, float* o, int T, int dec_keys, uint16_t* Kn, uint16_t* Vd) {
    (void) a; (void) q; (void) qr; (void) Kc; (void) Vc; (void) npos; (void) ri; (void) Wql; (void) Wvu; (void) g; (void) o; (void) T;
    (void) dec_keys; (void) Kn; (void) Vd;
    return 1;   // the Metal engine computes prompt rows absorbed (k_mla_attn)
}
int kt_mla_decomp_q(MlaArgs a, int qfmt, const void* qc, const uint16_t* qs, const uint16_t* qb, int vfmt, const void* vc,
                    const uint16_t* vs, const uint16_t* vb, const uint16_t* c, int n, uint16_t* Kn, uint16_t* Vd) {
    (void) a; (void) qfmt; (void) qc; (void) qs; (void) qb; (void) vfmt; (void) vc; (void) vs; (void) vb; (void) c; (void) n;
    (void) Kn; (void) Vd;
    return 1;   // (as kt_mla_prefill)
}

// ---- qwen4 (engine/kernels_qwen4.metal, from out/res/kernels_qwen4.metallib) ---------------------------------------

static id<MTLComputePipelineState> pipe4(const char* name) {
    if (!lib4) { printf("FAIL: no out/res/kernels_qwen4.metallib\n"); return nil; }
    NSError* err = nil;
    id<MTLFunction> fn = [lib4 newFunctionWithName:[NSString stringWithUTF8String:name]];
    id<MTLComputePipelineState> p = fn ? [dev newComputePipelineStateWithFunction:fn error:&err] : nil;
    if (!p) printf("FAIL: pipeline %s: %s\n", name, err ? err.localizedDescription.UTF8String : "not found");
    return p;
}
// The pipeline, the args at buffer 0 and the buffers at 1 ..
static void enc4(id<MTLComputeCommandEncoder> e, id<MTLComputePipelineState> p, const void* args, size_t an, NSArray<id<MTLBuffer>>* bs) {
    [e setComputePipelineState:p];
    [e setBytes:args length:an atIndex:0];
    for (NSUInteger i = 0; i < bs.count; ++i) [e setBuffer:bs[i] offset:0 atIndex:i + 1];
}
#define TGS(x, y) MTLSizeMake((NSUInteger) (x), (NSUInteger) (y), 1)
// The inverse RoPE frequencies as the C ops round them (f32 of a double power)
static id<MTLBuffer> rope_inv(const Qwen4Cfg* c) {
    float inv[512];
    for (int i = 0; i < c->rot_dim / 2; ++i) inv[i] = (float) pow((double) c->rope_theta, -2.0 * i / c->rot_dim);
    return buf(inv, 4 * (size_t) (c->rot_dim / 2));
}

int kt_q4_gdn(const Qwen4Cfg* c, const Qwen4GdnW* w, const float* qkv, const float* z, const float* a, const float* b,
              float* conv, float* S, float* y, int T) {
    const int dk = c->lin_dk, dv = c->lin_dv, K = c->lin_conv, hv = c->lin_hv;
    if (K < 1 || K > 8 || dv % 32 || dv > 1024 || (dk != 32 && dk != 64 && dk != 128)) {
        printf("FAIL: kt_q4_gdn: head widths not supported\n");
        return -1;
    }
    const size_t cd = (size_t) 2 * c->lin_hk * dk + (size_t) hv * dv, vd = (size_t) hv * dv;
    const size_t nc = qwen4_gdn_conv_len(c), ns = qwen4_gdn_state_len(c);
    id<MTLComputePipelineState> pc = pipe4("k_q4_gdn_conv"), pn = pipe4("k_q4_gdn_norm");
    id<MTLComputePipelineState> ps = pipe4(dk == 32 ? "k_q4_gdn_step_32" : dk == 64 ? "k_q4_gdn_step_64" : "k_q4_gdn_step_128");
    if (!pc || !ps || !pn) return -1;
    id<MTLBuffer> wb = buf(w->conv_w, 4 * cd * K), Ab = buf(w->A_log, 4 * (size_t) hv), db = buf(w->dt_bias, 4 * (size_t) hv),
                  nb = buf(w->norm_w, 4 * (size_t) dv), qb = buf(qkv, 4 * cd * T), zb = buf(z, 4 * vd * T),
                  ab = buf(a, 4 * (size_t) hv * T), bb = buf(b, 4 * (size_t) hv * T), cb = buf(conv, 4 * nc), Sb = buf(S, 4 * ns),
                  cvb = buf(NULL, 4 * cd * T), yb = buf(NULL, 4 * vd * T);
    const Q4ConvArgs ca = {(int) cd, K, T, 0, 0, {0, 0, 0}};
    const Q4GdnArgs ga = {(int) cd, c->lin_hk * dk, (int) vd, hv, hv / c->lin_hk, dv, T, 0, 0, {0, 0, 0}};
    const Q4GNormArgs na = {hv, dv, c->eps, 0};
    const int split = Q4_GDN_SPLIT(dk);
    if (run(^(id<MTLComputeCommandEncoder> e) {
            enc4(e, pc, &ca, sizeof ca, @[wb, qb, cb, cvb, cb, cb, cb]);   // k0 .. k2: the state itself, as the engine's bind_keep
            [e dispatchThreads:TGS(cd, 1) threadsPerThreadgroup:TGS(256, 1)];
            enc4(e, ps, &ga, sizeof ga, @[cvb, ab, bb, Ab, db, Sb, yb, Sb, Sb, Sb]);
            [e dispatchThreadgroups:TGS(hv, dv / 32) threadsPerThreadgroup:TGS(32 * split, 1)];
            enc4(e, pn, &na, sizeof na, @[nb, zb, yb]);
            [e dispatchThreadgroups:TGS(hv, T) threadsPerThreadgroup:TGS(dv, 1)];
        }))
        return -1;
    memcpy(conv, cb.contents, 4 * nc);
    memcpy(S, Sb.contents, 4 * ns);
    memcpy(y, yb.contents, 4 * vd * T);
    return 0;
}
int kt_q4_norm1p(const float* x, int len, int g, const float* w, float eps, float* y, int T) {
    id<MTLComputePipelineState> p = pipe4("k_q4_norm1p");
    if (!p) return -1;
    id<MTLBuffer> xb = buf(x, 4 * (size_t) len * T), wb = buf(w, 4 * (size_t) len), yb = buf(NULL, 4 * (size_t) len * T);
    const Q4NormArgs na = {len, g, eps, 0};
    if (run(^(id<MTLComputeCommandEncoder> e) {
            enc4(e, p, &na, sizeof na, @[xb, wb, yb]);
            [e dispatchThreadgroups:TGS(T * (len / g), 1) threadsPerThreadgroup:TGS(256, 1)];
        }))
        return -1;
    memcpy(y, yb.contents, 4 * (size_t) len * T);
    return 0;
}
int kt_q4_hc(const Qwen4Cfg* c, float* lo, const float* normed, const float* up, float* mixed, float* inj, float* H,
             const float* branch, int T) {
    const size_t HD = (size_t) c->hc * c->d, nl = (size_t) c->hc_rank * T, ni = (size_t) c->hc * T, nm = (size_t) c->d * T;
    id<MTLComputePipelineState> pa = pipe4("k_q4_hc_act"), pm = pipe4("k_q4_hc_mix"), pg = pipe4("k_q4_hc_gate"), pd = pipe4("k_q4_hc_add");
    if (!pa || !pm || !pg || !pd) return -1;
    id<MTLBuffer> lb = buf(lo, 4 * nl), nb = buf(normed, 4 * HD * T), ub = buf(up, 4 * HD * T), mb = buf(NULL, 4 * nm),
                  ib = buf(inj, 4 * ni), Hb = buf(H, 4 * HD * T), bb = buf(branch, 4 * nm);
    const float ih = 1.0f / (float) c->hc;
    const Q4HcArgs act = {c->hc, c->d, (int) nl, ih, 0, 0, {0, 0}}, gate = {c->hc, c->d, (int) ni, ih, 0, 0, {0, 0}}, mix = {c->hc, c->d, 0, ih, 0, 0, {0, 0}};
    if (run(^(id<MTLComputeCommandEncoder> e) {
            enc4(e, pa, &act, sizeof act, @[lb]);
            [e dispatchThreads:TGS(nl, 1) threadsPerThreadgroup:TGS(256, 1)];
            enc4(e, pm, &mix, sizeof mix, @[nb, ub, mb]);
            [e dispatchThreads:TGS(c->d, T) threadsPerThreadgroup:TGS(256, 1)];
            enc4(e, pg, &gate, sizeof gate, @[ib]);
            [e dispatchThreads:TGS(ni, 1) threadsPerThreadgroup:TGS(256, 1)];
            enc4(e, pd, &mix, sizeof mix, @[Hb, bb, ib]);
            [e dispatchThreads:TGS(c->d, T) threadsPerThreadgroup:TGS(256, 1)];
        }))
        return -1;
    memcpy(lo, lb.contents, 4 * nl);
    memcpy(mixed, mb.contents, 4 * nm);
    memcpy(inj, ib.contents, 4 * ni);
    memcpy(H, Hb.contents, 4 * HD * T);
    return 0;
}
int kt_q4_head_norm_rope(const Qwen4Cfg* c, float* x, int rs, int nh, int hs, int hd, const float* w, int pos0, int T) {
    if (hd > 1024 || c->rot_dim > hd || c->rot_dim % 2 || c->rot_dim > 1024) { printf("FAIL: kt_q4_head_norm_rope: widths\n"); return -1; }
    id<MTLComputePipelineState> p = pipe4("k_q4_head_norm_rope");
    if (!p) return -1;
    id<MTLBuffer> xb = buf(x, 4 * (size_t) rs * T), wb = buf(w, 4 * (size_t) hd), ib = rope_inv(c);
    const Q4RopeArgs ra = {rs, hs, hd, c->rot_dim, pos0, 1, c->eps, 0};
    if (run(^(id<MTLComputeCommandEncoder> e) {
            enc4(e, p, &ra, sizeof ra, @[xb, wb, ib]);
            [e dispatchThreadgroups:TGS(nh, T) threadsPerThreadgroup:TGS(128, 1)];
        }))
        return -1;
    memcpy(x, xb.contents, 4 * (size_t) rs * T);
    return 0;
}
int kt_q4_route(const Qwen4Cfg* c, const float* logits, int32_t* ind, float* wt, int T) {
    if (c->top_k > 32 || c->n_exp > 1024) { printf("FAIL: kt_q4_route: top_k above 32 or experts above 1024\n"); return -1; }
    id<MTLComputePipelineState> p = pipe4("k_q4_route");
    if (!p) return -1;
    const size_t nk = (size_t) T * c->top_k;
    id<MTLBuffer> lb = buf(logits, 4 * (size_t) T * c->n_exp), ib = buf(NULL, 4 * nk), wb = buf(NULL, 4 * nk);
    const Q4RouteArgs ra = {c->n_exp, c->top_k, {0, 0}};
    if (run(^(id<MTLComputeCommandEncoder> e) {
            enc4(e, p, &ra, sizeof ra, @[lb, ib, wb]);
            [e dispatchThreadgroups:TGS(T, 1) threadsPerThreadgroup:TGS(256, 1)];
        }))
        return -1;
    memcpy(ind, ib.contents, 4 * nk);
    memcpy(wt, wb.contents, 4 * nk);
    return 0;
}
int kt_q4_ple(const Qwen4Cfg* c, const float* keys, const float* qs, const float* vals, float* gated, const float* w, const float* cin,
              float* hist, float* H, int T) {
    if ((c->ple_conv - 1) * c->ngram > 32) { printf("FAIL: kt_q4_ple: conv history above 32\n"); return -1; }
    id<MTLComputePipelineState> pg = pipe4("k_q4_ple_gate"), pc = pipe4("k_q4_ple_conv");
    if (!pg || !pc) return -1;
    const size_t HD = (size_t) c->hc * c->d, nh = qwen4_ple_hist_len(c);
    id<MTLBuffer> kb = buf(keys, 4 * HD * T), qb = buf(qs, 4 * HD * T), vb = buf(vals, 4 * (size_t) c->d * T), gb = buf(NULL, 4 * HD * T),
                  wb = buf(w, 4 * HD * c->ple_conv), cb = buf(cin, 4 * HD * T), hb = buf(hist, 4 * nh), Hb = buf(H, 4 * HD * T);
    const Q4PleGateArgs ga = {c->hc, c->d, {0, 0}};
    const Q4PleConvArgs ca = {(int) HD, c->ple_conv, c->ngram, T, 0, {0, 0, 0}};
    if (run(^(id<MTLComputeCommandEncoder> e) {
            enc4(e, pg, &ga, sizeof ga, @[kb, qb, vb, gb]);
            [e dispatchThreadgroups:TGS(c->hc, T) threadsPerThreadgroup:TGS(256, 1)];
            enc4(e, pc, &ca, sizeof ca, @[wb, cb, gb, hb, Hb, hb, hb, hb]);
            [e dispatchThreads:TGS(HD, 1) threadsPerThreadgroup:TGS(256, 1)];
        }))
        return -1;
    memcpy(gated, gb.contents, 4 * HD * T);
    memcpy(hist, hb.contents, 4 * nh);
    memcpy(H, Hb.contents, 4 * HD * T);
    return 0;
}
int kt_q4_qsa(const Qwen4Cfg* c, const float* raw, const float* w, int nb, float* blk, const float* iq, int rs, const int32_t* done,
              int32_t* sel, int T) {
    const int D = c->ix_dim, k = c->ix_budget / c->ix_ratio;
    if (D > 1024 || c->rot_dim > D) { printf("FAIL: kt_q4_qsa: widths\n"); return -1; }
    int maxdone = 0;
    for (int t = 0; t < T; ++t) if (done[t] > maxdone) maxdone = done[t];
    id<MTLComputePipelineState> pm = pipe4("k_q4_qsa_mean"), pr = pipe4("k_q4_head_norm_rope"), ps = pipe4("k_q4_qsa_scores"),
                                pt = pipe4("k_q4_qsa_topk");
    if (!pm || !pr || !ps || !pt) return -1;
    id<MTLBuffer> rb = buf(raw, 4 * (size_t) nb * c->ix_ratio * D), wb = buf(w, 4 * (size_t) D), bb = buf(NULL, 4 * (size_t) nb * D),
                  ib = rope_inv(c), qb = buf(iq, 4 * (size_t) rs * T), db = buf(done, 4 * (size_t) T),
                  scb = buf(NULL, 4 * (size_t) T * (maxdone ? maxdone : 1)), sb = buf(sel, 4 * (size_t) T * k);
    const Q4QsaMeanArgs ma = {D, c->ix_ratio, {0, 0}};
    const Q4RopeArgs ra = {D, D, D, c->rot_dim, 0, c->ix_ratio, c->eps, 0};   // block j at position j * ratio
    const Q4QsaArgs qa = {c->ix_heads, D, rs, maxdone, k, {0, 0, 0}};
    if (run(^(id<MTLComputeCommandEncoder> e) {
            enc4(e, pm, &ma, sizeof ma, @[rb, bb]);
            [e dispatchThreadgroups:TGS(nb, 1) threadsPerThreadgroup:TGS(128, 1)];
            enc4(e, pr, &ra, sizeof ra, @[bb, wb, ib]);
            [e dispatchThreadgroups:TGS(1, nb) threadsPerThreadgroup:TGS(128, 1)];
            if (maxdone > 0) {
                enc4(e, ps, &qa, sizeof qa, @[qb, bb, db, scb]);
                [e dispatchThreadgroups:TGS((maxdone + 7) / 8, T) threadsPerThreadgroup:TGS(256, 1)];
                enc4(e, pt, &qa, sizeof qa, @[scb, db, sb]);
                [e dispatchThreadgroups:TGS(T, 1) threadsPerThreadgroup:TGS(256, 1)];
            }
        }))
        return -1;
    memcpy(blk, bb.contents, 4 * (size_t) nb * D);
    memcpy(sel, sb.contents, 4 * (size_t) T * k);
    return 0;
}
int kt_q4_attend(const Qwen4Cfg* c, const float* q, const float* K, const float* V, int npos, int pos0, const int32_t* sel,
                 const int32_t* nsel, float* o, int T) {
    if (c->head_dim % 32 || c->head_dim > 256) { printf("FAIL: kt_q4_attend: head_dim not supported\n"); return -1; }
    // as the engine: the grouped kernel (the group's heads as matrix rows) for prompt rows, or with KT_ATTEND_G=1;
    // KT_ATTEND_SPLIT=N: the grouped kernel in N key splits, merged by k_q4_attend_comb (the engine's long decode rows)
    const int nsplit = getenv("KT_ATTEND_SPLIT") ? atoi(getenv("KT_ATTEND_SPLIT")) : 0;
    const int grouped = (T > MV_MAXT || getenv("KT_ATTEND_G") || nsplit > 1) && c->n_head / c->n_kv <= 16;
    id<MTLComputePipelineState> p = pipe4(grouped ? "k_q4_attend_g" : "k_q4_attend"), pc = nsplit > 1 ? pipe4("k_q4_attend_comb") : nil;
    if (!p || (nsplit > 1 && !pc)) return -1;
    const size_t kv = (size_t) npos * c->n_kv * c->head_dim, no = (size_t) T * c->n_head * c->head_dim;
    const int topk = c->ix_budget / c->ix_ratio;
    uint16_t* kh = (uint16_t*) malloc(2 * kv), *vh = (uint16_t*) malloc(2 * kv);   // the BF16 cache (plan K)
    for (size_t i = 0; i < kv; ++i) { kh[i] = nslm_f2bf(K[i]); vh[i] = nslm_f2bf(V[i]); }
    id<MTLBuffer> qb = buf(NULL, 4 * (no * 2 + (size_t) 32 * c->head_dim)), Kb = buf(kh, 2 * kv), Vb = buf(vh, 2 * kv),
                  sb = buf(sel, 4 * (size_t) T * topk), nb = buf(nsel, 4 * (size_t) T), ob = buf(NULL, 4 * no);
    free(kh);
    free(vh);
    memcpy(qb.contents, q, 4 * no * 2);   // + 16 heads of slack: k_q4_attend_g reads its padding heads
    const int ns = nsplit > 1 ? nsplit : 1;
    id<MTLBuffer> pb = buf(NULL, 4 * (size_t) T * c->n_head * ns * (c->head_dim + 2));
    const Q4AttArgs aa = {c->n_head, c->n_kv, c->head_dim, c->ix_ratio, topk, pos0, 1.0f / sqrtf((float) c->head_dim), ns, 0, 1, 0, 0};
    if (run(^(id<MTLComputeCommandEncoder> e) {
            enc4(e, p, &aa, sizeof aa, @[qb, Kb, Vb, sb, nb, ob, pb]);
            if (grouped) [e dispatchThreadgroups:MTLSizeMake((NSUInteger) c->n_kv, (NSUInteger) T, (NSUInteger) ns) threadsPerThreadgroup:TGS(64 * ATG_NQ, 1)];
            else [e dispatchThreadgroups:TGS(c->n_head, T) threadsPerThreadgroup:TGS(256, 1)];
            if (ns > 1) {
                [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                enc4(e, pc, &aa, sizeof aa, @[qb, pb, ob, nb]);
                [e dispatchThreadgroups:TGS(c->n_head, T) threadsPerThreadgroup:TGS(256, 1)];
            }
        }))
        return -1;
    memcpy(o, ob.contents, 4 * no);
    return 0;
}

// ---- Mistral Large 5 (engine/kernels_ml5.metal, from out/res/kernels_ml5.metallib; plan nemochonk-nano NC4) -------

static id<MTLComputePipelineState> pipe5(const char* name) {
    if (!lib5) { printf("FAIL: no out/res/kernels_ml5.metallib\n"); return nil; }
    NSError* err = nil;
    id<MTLFunction> fn = [lib5 newFunctionWithName:[NSString stringWithUTF8String:name]];
    id<MTLComputePipelineState> p = fn ? [dev newComputePipelineStateWithFunction:fn error:&err] : nil;
    if (!p) printf("FAIL: pipeline %s: %s\n", name, err ? err.localizedDescription.UTF8String : "not found");
    return p;
}

int kt_ml5_gdp(const Ml5Cfg* c, const Ml5GdpW* w, const float* raw, const float* z, const float* a, const float* b, int ld,
               float* conv, float* S, float* y, int T) {
    const int H = c->g_heads, dk = c->g_dk, dv = c->g_dv, C = ml5_cfg_gdp_conv(c);
    const long zo = z - raw, ao = a - raw, bo = b - raw;
    if ((dk != 16 && dk != 128) || c->g_hh > ML5_MAXHH || c->g_conv > 8 || dv > 1024 || zo < 0 || ao < 0 || bo < 0 ||
        zo + H * dv > ld || ao + H > ld || bo + H * c->g_hh > ld) {
        printf("FAIL: kt_ml5_gdp: geometry or row layout not supported\n");
        return -1;
    }
    const size_t nc = ml5_gdp_conv_len(c), ns = ml5_gdp_state_len(c);
    id<MTLComputePipelineState> pc = pipe5("k_ml5_gdp_conv"), pn = pipe5("k_ml5_gdp_norm");
    id<MTLComputePipelineState> ps = pipe5(dk == 16 ? "k_ml5_gdp_step_16" : "k_ml5_gdp_step_128");
    if (!pc || !ps || !pn) return -1;
    const int split = dk == 128 ? 4 : 1;
    id<MTLBuffer> wb = buf(w->conv_w, 4 * (size_t) C * c->g_conv), Ab = buf(w->A_log, 4 * (size_t) H), db = buf(w->dt_bias, 4 * (size_t) H),
                  nb = buf(w->norm_w, 4 * (size_t) H * dv), rb = buf(raw, 4 * (size_t) ld * T), cb = buf(conv, 4 * nc),
                  Sb = buf(S, 4 * ns), cvb = buf(NULL, 4 * (size_t) C * T), yb = buf(NULL, 4 * (size_t) H * dv * T);
    const Ml5ConvArgs ca = {C, c->g_conv, T, ld, 0, {0, 0, 0}};
    const Ml5GdpArgs ga = {H, dk, dv, c->g_hh, T, ld, (int) ao, (int) bo, 0};
    const Ml5GNormArgs na = {H, dv, T, ld, (int) zo, c->eps, {0, 0}};
    if (run(^(id<MTLComputeCommandEncoder> e) {
            enc4(e, pc, &ca, sizeof ca, @[wb, rb, cb, cvb]);
            [e dispatchThreads:TGS(C, 1) threadsPerThreadgroup:TGS(256, 1)];
            enc4(e, ps, &ga, sizeof ga, @[cvb, rb, Ab, db, Sb, yb]);
            [e dispatchThreadgroups:TGS(H, (dv + 31) / 32) threadsPerThreadgroup:TGS(32 * split, 1)];
            enc4(e, pn, &na, sizeof na, @[nb, rb, yb]);
            [e dispatchThreadgroups:TGS(H, T) threadsPerThreadgroup:TGS(dv, 1)];
        }))
        return -1;
    memcpy(conv, cb.contents, 4 * nc);
    memcpy(S, Sb.contents, 4 * ns);
    memcpy(y, yb.contents, 4 * (size_t) H * dv * T);
    return 0;
}

int kt_ml5_wide(const Ml5Cfg* c, float* S, const float* u, const float* write_logit, const float* retention_logit,
                const float* r0, const float* w0, float* x0, const float* r1, const float* w1, float* x1, int T) {
    id<MTLComputePipelineState> p = pipe5("k_ml5_wide");
    if (!p || c->streams > 8) return -1;
    const size_t SD = (size_t) c->streams * c->d, D = (size_t) c->d;
    id<MTLBuffer> Sb = buf(S, 4 * SD * T), ub = buf(u, u ? 4 * D * T : 4), wlb = buf(write_logit, 4 * (size_t) c->streams),
                  tlb = buf(retention_logit, 4 * (size_t) c->streams), r0b = buf(r0, 4 * (size_t) c->streams), w0b = buf(w0, 4 * D),
                  x0b = buf(NULL, 4 * D * T), r1b = buf(r1 ? r1 : r0, 4 * (size_t) c->streams), w1b = buf(r1 ? w1 : w0, 4 * D),
                  x1b = buf(NULL, 4 * D * T);
    const Ml5WideArgs wa = {c->d, c->streams, c->eps, c->max_forget, u != NULL, r1 != NULL ? 2 : 1, {0, 0}};
    if (run(^(id<MTLComputeCommandEncoder> e) {
            enc4(e, p, &wa, sizeof wa, @[Sb, ub, wlb, tlb, r0b, w0b, x0b, r1b, w1b, x1b]);
            [e dispatchThreadgroups:TGS(T, 1) threadsPerThreadgroup:TGS(256, 1)];
        }))
        return -1;
    memcpy(S, Sb.contents, 4 * SD * T);
    memcpy(x0, x0b.contents, 4 * D * T);
    if (r1) memcpy(x1, x1b.contents, 4 * D * T);
    return 0;
}

int kt_ml5_route(const Ml5Cfg* c, const float* logits, const float* bias, int32_t* ids, float* wt, int T) {
    id<MTLComputePipelineState> p = pipe5("k_ml5_route");
    if (!p) return -1;
    if (c->n_exp > ML5_ROUTE_TG || c->top_k > 32 || p.maxTotalThreadsPerThreadgroup < ML5_ROUTE_TG) {
        printf("FAIL: kt_ml5_route: %d experts, top %d, %lu threads\n", c->n_exp, c->top_k, (unsigned long) p.maxTotalThreadsPerThreadgroup);
        return -1;
    }
    id<MTLBuffer> lb = buf(logits, 4 * (size_t) c->n_exp * T), bb = buf(bias, 4 * (size_t) c->n_exp),
                  ib = buf(NULL, 4 * (size_t) c->top_k * T), wb = buf(NULL, 4 * (size_t) c->top_k * T);
    const Ml5RouteArgs ra = {c->n_exp, c->top_k, c->routed_scale, 0};
    if (run(^(id<MTLComputeCommandEncoder> e) {
            enc4(e, p, &ra, sizeof ra, @[lb, bb, ib, wb]);
            [e dispatchThreadgroups:TGS(T, 1) threadsPerThreadgroup:TGS(ML5_ROUTE_TG, 1)];
        }))
        return -1;
    memcpy(ids, ib.contents, 4 * (size_t) c->top_k * T);
    memcpy(wt, wb.contents, 4 * (size_t) c->top_k * T);
    return 0;
}

int kt_ml5_crelu2(float* x, int n, float clamp) {
    id<MTLComputePipelineState> p = pipe5("k_ml5_crelu2");
    if (!p) return -1;
    id<MTLBuffer> xb = buf(x, 4 * (size_t) n);
    const Ml5ActArgs aa = {n, clamp, {0, 0}};
    if (run(^(id<MTLComputeCommandEncoder> e) {
            enc4(e, p, &aa, sizeof aa, @[xb]);
            [e dispatchThreads:TGS(n, 1) threadsPerThreadgroup:TGS(256, 1)];
        }))
        return -1;
    memcpy(x, xb.contents, 4 * (size_t) n);
    return 0;
}

int kt_ml5_resnorm(float* x, const float* u, int n, const float* w, float eps, float* y, int T) {
    id<MTLComputePipelineState> p = pipe5("k_ml5_resnorm");
    if (!p) return -1;
    size_t row = sizeof(float) * (size_t) n, size = row*T;
    id<MTLBuffer> xb = buf(x, size), ub = buf(u, size), wb = buf(w, row), yb = buf(NULL, size);
    const Ml5ResArgs a = {n, n, u != NULL, eps};
    if (run(^(id<MTLComputeCommandEncoder> e) {
            enc4(e, p, &a, sizeof a, @[xb, ub, wb, yb]);
            [e dispatchThreadgroups:TGS(T, 1) threadsPerThreadgroup:TGS(256, 1)];
        })) return -1;
    memcpy(x, xb.contents, size);
    memcpy(y, yb.contents, size);
    return 0;
}

int kt_ml5_layernorm(const float* x, int n, const float* w, const float* b, float eps, float* y, int T) {
    id<MTLComputePipelineState> p = pipe5("k_ml5_layernorm");
    if (!p) return -1;
    id<MTLBuffer> xb = buf(x, 4 * (size_t) n * T), wb = buf(w, 4 * (size_t) n), bb = buf(b, 4 * (size_t) n), yb = buf(NULL, 4 * (size_t) n * T);
    const Ml5LnArgs la = {n, eps, {0, 0}};
    if (run(^(id<MTLComputeCommandEncoder> e) {
            enc4(e, p, &la, sizeof la, @[xb, wb, bb, yb]);
            [e dispatchThreadgroups:TGS(T, 1) threadsPerThreadgroup:TGS(256, 1)];
        }))
        return -1;
    memcpy(y, yb.contents, 4 * (size_t) n * T);
    return 0;
}

// The indexer's GPU top k comes with plan step NC7 (prompts beyond ix_topk tokens)
int kt_ml5_ix(const Ml5Cfg* c, const float* iq, const float* w, const float* IK, int npos, int pos0, int32_t* sel, int32_t* nsel, int T) { return 1; }

int kt_ml5_attend(const Ml5Cfg* c, const float* q, const uint16_t* K, const uint16_t* V, int npos, int pos0, const int32_t* sel,
                  const int32_t* nsel, float* o, int T) {
    id<MTLComputePipelineState> p = pipe5("k_ml5_attend");
    if (!p) return -1;
    if (c->head_dim > 256 || c->n_head % c->n_kv) { printf("FAIL: kt_ml5_attend: head %d\n", c->head_dim); return -1; }
    const size_t nq = (size_t) c->n_head * c->head_dim, kvw = (size_t) c->n_kv * c->head_dim, k = (size_t) (c->ix_topk > 0 ? c->ix_topk : 1);
    id<MTLBuffer> qb = buf(q, 4 * nq * T), Kb = buf(K, 2 * kvw * npos), Vb = buf(V, 2 * kvw * npos), sb = buf(sel, sel ? 4 * k * T : 4),
                  nb = buf(nsel, nsel ? 4 * (size_t) T : 4 * (size_t) T), ob = buf(NULL, 4 * nq * T);
    if (!nsel) memset(nb.contents, 0, 4 * (size_t) T);
    const Ml5AttArgs aa = {c->n_head, c->n_kv, c->head_dim, pos0, (int) k, (int) nq, 1.0f / sqrtf((float) c->head_dim), 0};
    if (run(^(id<MTLComputeCommandEncoder> e) {
            enc4(e, p, &aa, sizeof aa, @[qb, Kb, Vb, sb, nb, ob]);
            [e dispatchThreadgroups:TGS(T, c->n_head) threadsPerThreadgroup:TGS(32 * ML5_ATT_SG, 1)];
        }))
        return -1;
    memcpy(o, ob.contents, 4 * nq * T);
    return 0;
}

// MXFP4 rows (kt_mv_sel and kt_mm_grouped with MF_MXFP4): k_ml5_mx_sel, f32 out
static int ml5_mx_sel(const KtWeight* w, int P, int xdiv, const int32_t* sel, const float* x, float* y) {
    id<MTLComputePipelineState> p = pipe5("k_ml5_mx_sel");
    if (!p) return -1;
    if (w->K % 32 || (size_t) w->S * w->R * w->K / 2 != w->wn || (size_t) w->S * w->R * w->K / 32 != w->sn) {
        printf("FAIL: MXFP4 weight: K %d, %zu code bytes, %zu scale bytes\n", w->K, w->wn, w->sn);
        return -1;
    }
    id<MTLBuffer> Wb = buf(w->w, w->wn), Eb = buf(w->s, w->sn), xb = buf(x, 4 * (size_t) ((P + xdiv - 1) / xdiv) * w->K),
                  sb = buf(sel, 4 * (size_t) P), yb = buf(NULL, 4 * (size_t) P * w->R);
    const Ml5MxArgs ma = {w->R, w->K, P, xdiv};
    if (run(^(id<MTLComputeCommandEncoder> e) {
            enc4(e, p, &ma, sizeof ma, @[Wb, Eb, xb, sb, yb]);
            [e dispatchThreadgroups:TGS((w->R + 3) / 4, P) threadsPerThreadgroup:TGS(128, 1)];
        }))
        return -1;
    memcpy(y, yb.contents, 4 * (size_t) P * w->R);
    return 0;
}
