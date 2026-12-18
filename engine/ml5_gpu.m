// engine/ml5_gpu.m - the Mistral Large 5 Metal engine (engine/ml5_eng.h): the steps of nslm/ml5_ref.h on the kernels of
// engine/kernels_ml5.metal.  Unified memory: the routed experts stay in the snapshot's shards (no-copy buffers over the
// mapping, an offset table a layer, plan nemochonk-nano), and the other weights are copied once into GPU buffers (the
// shards do not align them).  Each forward of up to M5EOpts.rows rows is one command buffer.  The embedding rows come
// from the mapping on the CPU.  BF16 weights times f32 activations, f32 results (no BF16 rounding between kernels).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ml5_eng.h"
#include "ml5_ops.h"

#include "format.h"
#include "kernels_ml5.metal"   // argument structs and constants only
#include "model_st.h"

typedef struct {   // a BF16 matrix in a GPU buffer
    id<MTLBuffer> b;
    int rows, cols;
} MW;

typedef struct {
    id<MTLBuffer> ar, aw, at, an;   // attention connection: read, write, retention logits; attention_norm
    id<MTLBuffer> fr, fw, ft, fn;   // FFN connection; ffn_norm
    id<MTLBuffer> sr, sn;           // the shortcut's read logits and shortcut_moe_pre_norm
    MW wq, wk, wv, wz, wa, wb, wo;  // GDP: q, k, v, wo_gate, w_decay, w_beta, wo
    id<MTLBuffer> conv_w, A_log, dt_bias, onorm, conv, S;
    MW q, k, v, o;                  // MQA
    id<MTLBuffer> K, V;             // BF16 caches [max_pos][n_kv * head_dim]
    MW iwq, iwk, iwp;               // DSA indexer: wq_b, wk, weights_proj
    id<MTLBuffer> iqn_w, iqn_b, ikn_w, ikn_b, IK;   // its LayerNorms, and its key cache [max_pos][ix_dim] (f32)
    MW w1, w2;                      // the dense FFN, or the shared expert
    MW gate, down, up;              // MoE: router, latent down and up projections
    id<MTLBuffer> bias, lnorm, tab; // router biases, routed_expert_norm, expert table [E][4]
} Blk;

typedef struct {
    int depth, pending;
    int32_t batch[4];
    MW proj;
    id<MTLBuffer> ne, nh, norm, embed, pair, res, prev, hid;
} Mtp;

struct M5Eng {
    Ml5Cfg c;
    NsModel nm;
    char err[256];
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> lib;
    NSMutableArray* buffers;
    NSMutableDictionary<NSString*, id<MTLComputePipelineState>>* pipes;
    id<MTLCommandBuffer> cb;
    id<MTLComputeCommandEncoder> enc;
    int max_pos, rows, pos;
    size_t kv_snap_bytes;
    int kv_nsnap;
    uint8_t* kv_snap, *kv_snap_ok;
    Blk* blk;
    Mtp mt;
    const NsTensor* emb;
    MW out;
    id<MTLBuffer> readout, fnorm;
    id<MTLBuffer> shard[4], dummy, nsel;
    // activations for up to rows rows
    id<MTLBuffer> S, xm, xs, xf, u, u2, G, cv, y, Q, KK, VV, O, lg, ids, wt, lat, Hx, YE, rs, SH, LG;
    id<MTLBuffer> QN, IQ, IW, IKr, SC, sel;   // the indexer's rows: normed input, queries, weights, raw keys, scores, selection
};

static int fail(M5Eng* e, const char* fmt, ...) {
    if (!e->err[0]) {
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(e->err, sizeof e->err, fmt, ap);
        va_end(ap);
    }
    return -1;
}

static size_t ml5_snapshot_bytes(const M5Eng* e) {
    size_t n = e->mt.depth ? (size_t) e->c.d * sizeof(float) : 0;
    for (int b = 0; b < e->c.n_blocks; ++b)
        if (e->c.mixer[b] == 'M')
            n += (ml5_gdp_conv_len(&e->c) + ml5_gdp_state_len(&e->c)) * sizeof(float);
    return n;
}
static size_t ml5_token_bytes(const M5Eng* e) {
    size_t n = 0;
    const int nb = e->c.n_blocks + (e->mt.depth != 0);
    for (int b = 0; b < nb; ++b)
        if (e->blk[b].K) {
            n += (size_t) e->c.n_kv * (size_t) e->c.head_dim * 2 * sizeof(uint16_t);
            if (e->c.ix_topk) n += (size_t) e->c.ix_dim * sizeof(float);
        }
    return n;
}
static void ml5_snapshot_take(M5Eng* e) {
    if (!e->kv_snap || e->kv_nsnap < 1 || e->pos <= 0 || e->pos % M5E_CACHE_BLOCK) return;
    const int k = e->pos / M5E_CACHE_BLOCK - 1;
    if (k < 0 || k >= e->kv_nsnap) return;
    uint8_t* p = e->kv_snap + (size_t) k * e->kv_snap_bytes;
    for (int b = 0; b < e->c.n_blocks; ++b) {
        Blk* L = &e->blk[b];
        if (e->c.mixer[b] != 'M') continue;
        size_t n = ml5_gdp_conv_len(&e->c) * sizeof(float);
        memcpy(p, L->conv.contents, n); p += n;
        n = ml5_gdp_state_len(&e->c) * sizeof(float);
        memcpy(p, L->S.contents, n); p += n;
    }
    if (e->mt.depth) memcpy(p, e->mt.prev.contents, (size_t) e->c.d * sizeof(float));
    e->kv_snap_ok[k] = 1;
}

int64_t m5e_kv_bytes(const M5Eng* e) {
    if (!e->kv_snap || e->kv_nsnap < 1) return 0;
    return (int64_t) ml5_token_bytes(e) + (int64_t) ((e->kv_snap_bytes + M5E_CACHE_BLOCK - 1) / M5E_CACHE_BLOCK);
}

int m5e_kv_read(M5Eng* e, int p0, int p1, void* dst) {
    if (!e || !dst || p0 < 0 || p1 - p0 != M5E_CACHE_BLOCK || p0 % M5E_CACHE_BLOCK || p1 > e->pos) return -1;
    const int k = p1 / M5E_CACHE_BLOCK - 1;
    if (!e->kv_snap || k < 0 || k >= e->kv_nsnap || !e->kv_snap_ok[k]) return -1;
    uint8_t* d = (uint8_t*) dst;
    memcpy(d, e->kv_snap + (size_t) k * e->kv_snap_bytes, e->kv_snap_bytes);
    d += e->kv_snap_bytes;
    const size_t nkv = (size_t) e->c.n_kv * (size_t) e->c.head_dim, nb = (size_t) (p1 - p0);
    for (int b = 0; b < e->c.n_blocks + (e->mt.depth != 0); ++b) {
        Blk* L = &e->blk[b];
        if (!L->K) continue;
        memcpy(d, (const uint8_t*) L->K.contents + (size_t) p0 * nkv * 2, nb * nkv * 2); d += nb * nkv * 2;
        memcpy(d, (const uint8_t*) L->V.contents + (size_t) p0 * nkv * 2, nb * nkv * 2); d += nb * nkv * 2;
        if (L->IK) {
            const size_t bytes = (size_t) e->c.ix_dim * sizeof(float);
            memcpy(d, (const uint8_t*) L->IK.contents + (size_t) p0 * bytes, nb * bytes); d += nb * bytes;
        }
    }
    return 0;
}

int m5e_kv_write(M5Eng* e, const int32_t* ids, int p0, int p1, const void* src) {
    (void) ids;
    if (!e || !src || p0 < 0 || p1 - p0 != M5E_CACHE_BLOCK || p0 % M5E_CACHE_BLOCK ||
        p1 > e->max_pos || !e->kv_snap || p1 > e->kv_nsnap * M5E_CACHE_BLOCK) return -1;
    const uint8_t* d = (const uint8_t*) src;
    for (int b = 0; b < e->c.n_blocks; ++b) {
        Blk* L = &e->blk[b];
        if (e->c.mixer[b] != 'M') continue;
        size_t n = ml5_gdp_conv_len(&e->c) * sizeof(float);
        memcpy(L->conv.contents, d, n); d += n;
        n = ml5_gdp_state_len(&e->c) * sizeof(float);
        memcpy(L->S.contents, d, n); d += n;
    }
    if (e->mt.depth) {
        memcpy(e->mt.prev.contents, d, (size_t) e->c.d * sizeof(float));
        d += (size_t) e->c.d * sizeof(float);
    }
    const size_t nkv = (size_t) e->c.n_kv * (size_t) e->c.head_dim, nb = (size_t) (p1 - p0);
    for (int b = 0; b < e->c.n_blocks + (e->mt.depth != 0); ++b) {
        Blk* L = &e->blk[b];
        if (!L->K) continue;
        memcpy((uint8_t*) L->K.contents + (size_t) p0 * nkv * 2, d, nb * nkv * 2); d += nb * nkv * 2;
        memcpy((uint8_t*) L->V.contents + (size_t) p0 * nkv * 2, d, nb * nkv * 2); d += nb * nkv * 2;
        if (L->IK) {
            const size_t bytes = (size_t) e->c.ix_dim * sizeof(float);
            memcpy((uint8_t*) L->IK.contents + (size_t) p0 * bytes, d, nb * bytes); d += nb * bytes;
        }
    }
    e->pos = p1;
    e->mt.pending = 0;
    memset(e->kv_snap_ok, 0, (size_t) e->kv_nsnap);
    return 0;
}

// ---- buffers, pipelines, commands ------------------------------------------------------------------------------------

static id<MTLBuffer> dbuf(M5Eng* e, const void* p, size_t n) {   // a shared buffer, zeroed or a copy of p
    id<MTLBuffer> b = [e->dev newBufferWithLength:(n ? (n + 255) & ~(size_t) 255 : 256) options:MTLResourceStorageModeShared];
    if (!b) { fail(e, "out of GPU memory (%zu bytes)", n); return nil; }
    if (p) memcpy(b.contents, p, n);
    else memset(b.contents, 0, b.length);
    [e->buffers addObject:b];
    return b;
}
#define F(n) dbuf(e, NULL, sizeof(float) * (size_t) (n))

static id<MTLComputePipelineState> kpipe(M5Eng* e, const char* name) {
    NSString* key = [NSString stringWithUTF8String:name];
    id<MTLComputePipelineState> p = e->pipes[key];
    if (p) return p;
    NSError* err = nil;
    id<MTLFunction> fn = [e->lib newFunctionWithName:key];
    p = fn ? [e->dev newComputePipelineStateWithFunction:fn error:&err] : nil;
    if (!p) { fprintf(stderr, "ML5 engine: kernel %s: %s\n", name, err ? err.localizedDescription.UTF8String : "not found"); abort(); }
    e->pipes[key] = p;
    return p;
}
static void cmd_begin(M5Eng* e) {
    e->cb = [e->queue commandBufferWithUnretainedReferences];
    e->enc = [e->cb computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
}
static int cmd_wait(M5Eng* e) {
    [e->enc endEncoding];
    [e->cb commit];
    [e->cb waitUntilCompleted];
    const int bad = e->cb.status == MTLCommandBufferStatusError;
    if (bad) fail(e, "GPU error: %s", e->cb.error.localizedDescription.UTF8String);
    e->enc = nil;
    e->cb = nil;
    return bad ? -1 : 0;
}
static void K_(M5Eng* e, const char* name) { [e->enc setComputePipelineState:kpipe(e, name)]; }
static void B(M5Eng* e, int i, id<MTLBuffer> b, uint64_t off) { [e->enc setBuffer:b offset:off atIndex:(NSUInteger) i]; }
static void A_(M5Eng* e, const void* p, size_t n) { [e->enc setBytes:p length:n atIndex:0]; }
static void tgs(M5Eng* e, uint64_t x, uint64_t y, uint64_t tx) {
    [e->enc dispatchThreadgroups:MTLSizeMake(x, y, 1) threadsPerThreadgroup:MTLSizeMake(tx, 1, 1)];
}
static void thr(M5Eng* e, uint64_t x, uint64_t y, uint64_t tx) {
    [e->enc dispatchThreads:MTLSizeMake(x, y, 1) threadsPerThreadgroup:MTLSizeMake(tx, 1, 1)];
}

// ---- weights ---------------------------------------------------------------------------------------------------------

// Block b's tensor `leaf`: at its mixer's sublayer, else at its FFN's (nslm/ml5_cfg.h)
static const NsTensor* bt(M5Eng* e, int b, const char* leaf) {
    char name[192];
    if (b == e->c.n_blocks) {
        snprintf(name, sizeof name, "mtp_layers.0.%s", leaf);
        const NsTensor* t = ns_find(&e->nm, name);
        if (!t) fail(e, "%s missing", name);
        return t;
    }
    for (int k = 0; k < 2; ++k) {
        const int sub = k ? e->c.sub_ffn[b] : e->c.sub_mix[b];
        if (sub < 0) continue;
        snprintf(name, sizeof name, "layers.%d.%s", sub, leaf);
        const NsTensor* t = ns_find(&e->nm, name);
        if (t) return t;
    }
    fail(e, "block %d: %s missing", b, leaf);
    return NULL;
}
static MW mw_of(M5Eng* e, const NsTensor* t, int rows, int cols) {   // a BF16 matrix, copied
    MW w = {nil, rows, cols};
    if (!t) return w;
    if (t->enc != NS_BF16 || t->slices != 1 || t->rows != rows || t->cols != cols || cols % 4) {
        fail(e, "%s: not BF16 [%d, %d]", t->name, rows, cols);
        return w;
    }
    w.b = dbuf(e, t->s[0].p, t->s[0].len);
    return w;
}
static MW bmw(M5Eng* e, int b, const char* leaf, int rows, int cols) { return mw_of(e, bt(e, b, leaf), rows, cols); }
static id<MTLBuffer> vec_of(M5Eng* e, const NsTensor* t, int64_t n) {   // a BF16 tensor of n values as f32
    if (!t) return nil;
    if (t->enc != NS_BF16 || (int64_t) t->slices * t->rows * t->cols != n) { fail(e, "%s: not BF16 with %lld values", t->name, (long long) n); return nil; }
    id<MTLBuffer> b = F(n);
    float* v = b ? (float*) b.contents : NULL;
    for (int64_t i = 0; v && i < n; ++i) { const uint32_t u = (uint32_t) ((const uint16_t*) t->s[0].p)[i] << 16; memcpy(&v[i], &u, 4); }
    return b;
}
static id<MTLBuffer> bvec(M5Eng* e, int b, const char* leaf, int64_t n) { return vec_of(e, bt(e, b, leaf), n); }
static id<MTLBuffer> f32_entry(M5Eng* e, const char* name, int n) {   // an F32 entry of the shards (the routers' biases)
    for (int s = 0; s < e->nm.nsh; ++s) {
        const StEntry* x = st_find(&e->nm.sh[s], name);
        if (!x) continue;
        if (strcmp(x->dtype, "F32") || x->end - x->begin != 4 * (uint64_t) n) { fail(e, "%s: not F32 with %d values", name, n); return nil; }
        return dbuf(e, st_data(&e->nm.sh[s], x), 4 * (size_t) n);
    }
    fail(e, "%s missing", name);
    return nil;
}
// The shards as no-copy buffers (the routed experts are read where they are)
static int map_shards(M5Eng* e) {
    if (e->nm.nsh > 4) return fail(e, "%d shards: the expert table takes 4", e->nm.nsh);
    for (int s = 0; s < 4; ++s) {
        if (s >= e->nm.nsh) { e->shard[s] = e->dummy; continue; }
        const StFile* f = &e->nm.sh[s];
        const uint64_t len = (f->size + NS_PAGE - 1) & ~(uint64_t) (NS_PAGE - 1);
        if (len > e->dev.maxBufferLength) return fail(e, "shard %d: %.1f GB is beyond Metal's %.1f GB a buffer", s, len / 1e9, e->dev.maxBufferLength / 1e9);
        e->shard[s] = [e->dev newBufferWithBytesNoCopy:(void*) f->map length:len options:MTLResourceStorageModeShared deallocator:nil];
        if (!e->shard[s]) return fail(e, "shard %d: cannot map it as a GPU buffer", s);
        [e->buffers addObject:e->shard[s]];
    }
    return 0;
}
static uint64_t where(M5Eng* e, const NsStream* st) {   // shard << 48 | the byte offset in its mapping
    return (uint64_t) st->shard << 48 | (uint64_t) (st->p - e->nm.sh[st->shard].map);
}
static id<MTLBuffer> expert_table(M5Eng* e, int b) {
    const Ml5Cfg* c = &e->c;
    uint64_t* tab = (uint64_t*) calloc((size_t) c->n_exp * 4, sizeof(uint64_t));
    for (int x = 0; x < c->n_exp && !e->err[0]; ++x)
        for (int w = 0; w < 2; ++w) {
            char leaf[64];
            snprintf(leaf, sizeof leaf, "experts.%d.w%d.weight", x, w + 1);
            const NsTensor* t = bt(e, b, leaf);
            const int R = w ? c->latent : c->ff_exp, K = w ? c->ff_exp : c->latent;
            if (t && (t->enc != NS_MXFP4 || t->rows != R || t->cols != K)) { fail(e, "%s: not MXFP4 [%d, %d]", t->name, R, K); break; }
            if (t) { tab[x * 4 + 2 * w] = where(e, &t->s[0]); tab[x * 4 + 2 * w + 1] = where(e, &t->s[1]); }
        }
    id<MTLBuffer> buf = dbuf(e, tab, sizeof(uint64_t) * (size_t) c->n_exp * 4);
    free(tab);
    return buf;
}

static void load_block(M5Eng* e, int b) {
    const Ml5Cfg* c = &e->c;
    Blk* L = &e->blk[b];
    const int d = c->d, R = c->streams;
    const int draft = b == c->n_blocks;
    const char ffn_kind = draft ? 'E' : c->ffn[b];
    if (!draft) {
        L->ar = bvec(e, b, "attention_connection.reader.read_logit", R);
        L->aw = bvec(e, b, "attention_connection.writer.write_logit", R);
        L->at = bvec(e, b, "attention_connection.writer.discount.retention_logit", R);
    }
    L->an = bvec(e, b, "attention_norm.weight", d);
    if (!draft && c->mixer[b] == 'M') {
        const int H = c->g_heads, dk = c->g_dk, dv = c->g_dv, hh = c->g_hh, K = c->g_conv;
        const int nq = H * dk, nk = H * hh * dk, nv = H * hh * dv, C = ml5_cfg_gdp_conv(c);
        L->wq = bmw(e, b, "attention.wq.weight", nq, d);
        L->wk = bmw(e, b, "attention.wk.weight", nk, d);
        L->wv = bmw(e, b, "attention.wv.weight", nv, d);
        L->wz = bmw(e, b, "attention.wo_gate.weight", H * dv, d);
        L->wa = bmw(e, b, "attention.w_decay.weight", H, d);
        L->wb = bmw(e, b, "attention.w_beta.weight", H * hh, d);
        L->wo = bmw(e, b, "attention.wo.weight", d, H * dv);
        L->conv_w = F((size_t) C * K);
        const char* cn[3] = {"attention.q_conv1d.weight", "attention.k_conv1d.weight", "attention.v_conv1d.weight"};
        const int cc[3] = {nq, nk, nv};
        size_t at = 0;
        for (int i = 0; i < 3 && L->conv_w; ++i) {   // q, then k, then v rows: the order of the conv's channels
            id<MTLBuffer> v = bvec(e, b, cn[i], (int64_t) cc[i] * K);
            if (v) memcpy((float*) L->conv_w.contents + at, v.contents, sizeof(float) * (size_t) cc[i] * K);
            at += (size_t) cc[i] * K;
        }
        L->A_log = bvec(e, b, "attention.decay.A_log", H);
        L->dt_bias = bvec(e, b, "attention.decay.dt_bias", H);
        L->onorm = bvec(e, b, "attention.o_norm.weight", H * dv);
        L->conv = F((1 + e->mt.depth) * ml5_gdp_conv_len(c));
        L->S = F((1 + e->mt.depth) * ml5_gdp_state_len(c));
    } else {
        const int nq = c->n_head * c->head_dim, nkv = c->n_kv * c->head_dim;
        L->q = bmw(e, b, "attention.wq.weight", nq, d);
        L->k = bmw(e, b, "attention.wk.weight", nkv, d);
        L->v = bmw(e, b, "attention.wv.weight", nkv, d);
        L->o = bmw(e, b, "attention.wo.weight", d, nq);
        L->K = dbuf(e, NULL, 2 * (size_t) e->max_pos * nkv);
        L->V = dbuf(e, NULL, 2 * (size_t) e->max_pos * nkv);
        if (c->ix_topk) {
            const int Hh = c->ix_heads, D = c->ix_dim;
            L->iwq = bmw(e, b, "attention.indexer.wq_b.weight", Hh * D, d);
            L->iwk = bmw(e, b, "attention.indexer.wk.weight", D, d);
            L->iwp = bmw(e, b, "attention.indexer.weights_proj.weight", Hh, d);
            L->iqn_w = bvec(e, b, "attention.indexer.q_input_norm.weight", d);
            L->iqn_b = bvec(e, b, "attention.indexer.q_input_norm.bias", d);
            L->ikn_w = bvec(e, b, "attention.indexer.k_norm.weight", D);
            L->ikn_b = bvec(e, b, "attention.indexer.k_norm.bias", D);
            L->IK = F((size_t) e->max_pos * D);
        }
    }
    if (ffn_kind) {
        if (!draft) {
            L->fr = bvec(e, b, "ffn_connection.reader.read_logit", R);
            L->fw = bvec(e, b, "ffn_connection.writer.write_logit", R);
            L->ft = bvec(e, b, "ffn_connection.writer.discount.retention_logit", R);
        }
        L->fn = bvec(e, b, "ffn_norm.weight", d);
    }
    if (ffn_kind == '-') {
        L->w1 = bmw(e, b, "ffn.ffn.w1.weight", c->ff_dense, d);
        L->w2 = bmw(e, b, "ffn.ffn.w2.weight", d, c->ff_dense);
    } else if (ffn_kind == 'E') {
        char name[96];
        if (!draft) L->sr = bvec(e, b, "shortcut_moe_reader.read_logit", R);
        L->sn = bvec(e, b, "shortcut_moe_pre_norm.weight", d);
        L->gate = bmw(e, b, "gate.weight", c->n_exp, d);
        L->down = bmw(e, b, "routed_expert_down_proj.weight", c->latent, d);
        L->up = bmw(e, b, "routed_expert_up_proj.weight", d, c->latent);
        L->lnorm = bvec(e, b, "routed_expert_norm.weight", c->latent);
        if (draft) snprintf(name, sizeof name, "mtp_layers.0.router_biases");
        else snprintf(name, sizeof name, "layers.%d.router_biases", c->sub_mix[b]);
        L->bias = f32_entry(e, name, c->n_exp);
        L->w1 = bmw(e, b, "shared_experts.w1.weight", c->ff_shared, d);
        L->w2 = bmw(e, b, "shared_experts.w2.weight", d, c->ff_shared);
        L->tab = expert_table(e, b);
    }
}

static int check_shapes(M5Eng* e) {   // what the kernels take (as tests/kernel_backend_metal.m checks them)
    const Ml5Cfg* c = &e->c;
    if (c->g_dk != 16 && c->g_dk != 128) return fail(e, "GDP key width %d: the kernels take 16 or 128", c->g_dk);
    if (c->g_hh > ML5_MAXHH || c->g_conv > 8 || c->g_dv > 1024) return fail(e, "GDP: %d steps, conv %d, value %d", c->g_hh, c->g_conv, c->g_dv);
    if (c->head_dim > 256 || c->n_head % c->n_kv) return fail(e, "MQA: head %d, %d / %d heads", c->head_dim, c->n_head, c->n_kv);
    if (c->n_exp > ML5_ROUTE_TG || c->top_k > 32 || c->streams > 8) return fail(e, "MoE: %d experts, top %d; %d streams", c->n_exp, c->top_k, c->streams);
    if (kpipe(e, "k_ml5_route").maxTotalThreadsPerThreadgroup < ML5_ROUTE_TG) return fail(e, "the router kernel needs %d threads", ML5_ROUTE_TG);
    return 0;
}

// ---- open, close ------------------------------------------------------------------------------------------------------

M5Eng* m5e_open(const char* model_dir, const M5EOpts* o, char* err, int errlen) {
    M5Eng* e = (M5Eng*) calloc(1, sizeof *e);
    if (!e) { snprintf(err, errlen, "out of host memory"); return NULL; }
    if (ml5_cfg_load(&e->c, model_dir, err, errlen) || ns_open(&e->nm, model_dir, err, errlen)) { free(e); return NULL; }
    const Ml5Cfg* c = &e->c;
    e->max_pos = o && o->max_pos > 0 ? o->max_pos : 4096;
    e->rows = o && o->rows > 0 ? o->rows : M5E_ROWS;
    int depth = o ? o->mtp : 0;
    if (depth == -1) depth = c->mtp_depth;
    if (depth < 0 || depth > c->mtp_depth || depth >= e->rows) {
        snprintf(err, errlen, "ML5 MTP needs Nano draft weights and at least depth + 1 rows");
        m5e_close(e);
        return NULL;
    }
    e->mt.depth = depth;
    e->dev = MTLCreateSystemDefaultDevice();
    if (!e->dev) { snprintf(err, (size_t) errlen, "no Metal device"); m5e_close(e); return NULL; }
    e->queue = [e->dev newCommandQueue];
    e->buffers = [NSMutableArray array];
    e->pipes = [NSMutableDictionary dictionary];
    const char* res = getenv("NSLM_RES") ? getenv("NSLM_RES") : o && o->resource_dir ? o->resource_dir : "out/res";
    NSError* lerr = nil;
    e->lib = [e->dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithFormat:@"%s/kernels_ml5.metallib", res]] error:&lerr];
    if (!e->lib) { snprintf(err, (size_t) errlen, "%s/kernels_ml5.metallib: %s", res, lerr.localizedDescription.UTF8String); m5e_close(e); return NULL; }
    e->dummy = dbuf(e, NULL, 256);
    if (check_shapes(e) || map_shards(e)) { snprintf(err, (size_t) errlen, "%s", e->err); m5e_close(e); return NULL; }
    e->emb = ns_find(&e->nm, "tok_embeddings.weight");
    if (!e->emb || e->emb->enc != NS_BF16 || e->emb->rows != c->vocab || e->emb->cols != c->d) fail(e, "tok_embeddings.weight: not BF16 [%d, %d]", c->vocab, c->d);
    e->out = mw_of(e, ns_find(&e->nm, "output.weight"), c->vocab, c->d);
    if (!e->out.b) fail(e, "output.weight: missing");
    e->readout = vec_of(e, ns_find(&e->nm, "wide_residual_readout.read_logit"), c->streams);
    e->fnorm = vec_of(e, ns_find(&e->nm, "norm.weight"), c->d);
    int blocks = c->n_blocks + (depth != 0);
    e->blk = (Blk*) calloc((size_t) blocks, sizeof(Blk));
    if (!e->blk) fail(e, "out of host memory");
    for (int b = 0; b < blocks && !e->err[0]; ++b) load_block(e, b);
    const int Rw = e->rows, d = c->d, Fm = c->ff_dense > c->ff_shared ? c->ff_dense : c->ff_shared;
    const int ld = ml5_cfg_gdp_conv(c) + c->g_heads * c->g_dv + c->g_heads + c->g_heads * c->g_hh, P = Rw * c->top_k;
    e->S = F((size_t) Rw * c->streams * d);
    e->xm = F((size_t) Rw * d); e->xs = F((size_t) Rw * d); e->xf = F((size_t) Rw * d); e->u = F((size_t) Rw * d); e->u2 = F((size_t) Rw * d);
    e->G = F((size_t) Rw * ld); e->cv = F((size_t) Rw * ml5_cfg_gdp_conv(c)); e->y = F((size_t) Rw * c->g_heads * c->g_dv);
    e->Q = F((size_t) Rw * c->n_head * c->head_dim); e->O = F((size_t) Rw * c->n_head * c->head_dim);
    e->KK = F((size_t) Rw * c->n_kv * c->head_dim); e->VV = F((size_t) Rw * c->n_kv * c->head_dim);
    e->lg = F((size_t) Rw * c->n_exp); e->ids = dbuf(e, NULL, 4 * (size_t) P); e->wt = F((size_t) P);
    e->lat = F((size_t) Rw * c->latent); e->Hx = F((size_t) P * c->ff_exp); e->YE = F((size_t) P * c->latent); e->rs = F((size_t) Rw * c->latent);
    e->SH = F((size_t) Rw * Fm); e->LG = F((size_t) Rw * c->vocab); e->nsel = dbuf(e, NULL, 4 * (size_t) Rw);
    if (c->ix_topk) {
        e->QN = F((size_t) Rw * d); e->IQ = F((size_t) Rw * c->ix_heads * c->ix_dim); e->IW = F((size_t) Rw * c->ix_heads);
        e->IKr = F((size_t) Rw * c->ix_dim); e->SC = F((size_t) Rw * e->max_pos); e->sel = dbuf(e, NULL, 4 * (size_t) Rw * c->ix_topk);
    }
    if (depth && !e->err[0]) {
        Mtp* m = &e->mt;
        m->ne = vec_of(e, ns_find(&e->nm, "mtp_norm_e.weight"), d);
        m->nh = vec_of(e, ns_find(&e->nm, "mtp_norm_h.weight"), d);
        m->norm = vec_of(e, ns_find(&e->nm, "mtp_norm.weight"), d);
        m->proj = mw_of(e, ns_find(&e->nm, "mtp_linear.weight"), d, 2*d);
        if (!m->ne || !m->nh || !m->norm || !m->proj.b) fail(e, "missing ML5 MTP projection or norm");
        m->embed = F((size_t) Rw*d);
        m->pair = F(2 * (size_t) Rw*d);
        m->res = F((size_t) Rw*d);
        m->prev = F(d);
        m->hid = F((size_t) Rw*d);
    }
    if (!e->err[0]) {
        e->kv_snap_bytes = ml5_snapshot_bytes(e);
        e->kv_nsnap = e->max_pos / M5E_CACHE_BLOCK;
        if (e->kv_nsnap > 128) e->kv_nsnap = 128;
        if (e->kv_snap_bytes && e->kv_nsnap) {
            e->kv_snap = (uint8_t*) malloc(e->kv_snap_bytes * (size_t) e->kv_nsnap);
            e->kv_snap_ok = (uint8_t*) calloc((size_t) e->kv_nsnap, 1);
            if (!e->kv_snap || !e->kv_snap_ok) fail(e, "out of host memory for cache snapshots");
        } else e->kv_nsnap = 0;
    }
    if (e->err[0]) { snprintf(err, (size_t) errlen, "%s", e->err); m5e_close(e); return NULL; }
    return e;
}
void m5e_close(M5Eng* e) {
    if (!e) return;
    // These ARC fields live in calloc storage. Release them before unmapping the shared shards.
    if (e->blk)
        for (int b = 0; b < e->c.n_blocks + (e->mt.depth != 0); ++b) e->blk[b] = (Blk){0};
    free(e->blk);
    free(e->kv_snap);
    free(e->kv_snap_ok);
    NsModel nm = e->nm;
    *e = (M5Eng){0};
    ns_close(&nm);
    free(e);
}
const Ml5Cfg* m5e_cfg(const M5Eng* e) { return &e->c; }
int m5e_pos(const M5Eng* e) { return e->pos; }
const char* m5e_error(const M5Eng* e) { return e->err; }
void m5e_reset(M5Eng* e) {
    e->err[0] = 0;
    e->mt.pending = 0;
    if (e->kv_snap_ok) memset(e->kv_snap_ok, 0, (size_t) e->kv_nsnap);
    for (int b = 0; b < e->c.n_blocks; ++b)
        if (e->c.mixer[b] == 'M') { memset(e->blk[b].conv.contents, 0, e->blk[b].conv.length); memset(e->blk[b].S.contents, 0, e->blk[b].S.length); }
    e->pos = 0;
}

// ---- the forward ------------------------------------------------------------------------------------------------------

// y[t] = W x[t] for T rows (row strides xs, ys; byte offsets xo, yo), f32 out: k_ml5_mv_f32 a group of 8 rows at a time
static void mv(M5Eng* e, const MW* w, id<MTLBuffer> X, uint64_t xo, int xs, id<MTLBuffer> Y, uint64_t yo, int ys, int T) {
    for (int t0 = 0; t0 < T; t0 += ML5_MV_T) {
        const Ml5MvArgs a = {w->rows, w->cols, T - t0 < ML5_MV_T ? T - t0 : ML5_MV_T, xs, ys, {0, 0, 0}};
        K_(e, "k_ml5_mv_f32");
        A_(e, &a, sizeof a);
        B(e, 1, w->b, 0);
        B(e, 2, X, xo + 4 * (uint64_t) t0 * xs);
        B(e, 3, Y, yo + 4 * (uint64_t) t0 * ys);
        tgs(e, (uint64_t) (w->rows + 3) / 4, 1, 128);
    }
}
static void mv0(M5Eng* e, const MW* w, id<MTLBuffer> X, id<MTLBuffer> Y, int T) { mv(e, w, X, 0, w->cols, Y, 0, w->rows, T); }

// The streams' write of u (wl, tl; nil: none), then up to two read + RMSNorm (k_ml5_wide)
static void wio(M5Eng* e, int T, id<MTLBuffer> wl, id<MTLBuffer> tl, id<MTLBuffer> r0, id<MTLBuffer> w0, id<MTLBuffer> x0, id<MTLBuffer> r1,
                 id<MTLBuffer> w1, id<MTLBuffer> x1) {
    const Ml5Cfg* c = &e->c;
    const Ml5WideArgs a = {c->d, c->streams, c->eps, c->max_forget, wl != nil, r1 ? 2 : r0 ? 1 : 0, {0, 0}};
    K_(e, "k_ml5_wide");
    A_(e, &a, sizeof a);
    id<MTLBuffer> D = e->dummy;
    B(e, 1, e->S, 0); B(e, 2, e->u, 0); B(e, 3, wl ? wl : D, 0); B(e, 4, tl ? tl : D, 0);
    B(e, 5, r0 ? r0 : D, 0); B(e, 6, w0 ? w0 : D, 0); B(e, 7, x0 ? x0 : D, 0);
    B(e, 8, r1 ? r1 : D, 0); B(e, 9, w1 ? w1 : D, 0); B(e, 10, x1 ? x1 : D, 0);
    tgs(e, (uint64_t) T, 1, 256);
}
static void crelu2(M5Eng* e, id<MTLBuffer> X, int n) {
    const Ml5ActArgs a = {n, e->c.clamp, {0, 0}};
    K_(e, "k_ml5_crelu2");
    A_(e, &a, sizeof a);
    B(e, 1, X, 0);
    thr(e, (uint64_t) n, 1, 256);
}

static void gdp(M5Eng* e, Blk* L, int T) {
    const Ml5Cfg* c = &e->c;
    const int H = c->g_heads, dv = c->g_dv, hh = c->g_hh, C = ml5_cfg_gdp_conv(c), d = c->d;
    const int nq = H * c->g_dk, nk = H * hh * c->g_dk, ld = C + H * dv + H + H * hh;
    mv(e, &L->wq, e->xm, 0, d, e->G, 0, ld, T);
    mv(e, &L->wk, e->xm, 0, d, e->G, 4 * (uint64_t) nq, ld, T);
    mv(e, &L->wv, e->xm, 0, d, e->G, 4 * (uint64_t) (nq + nk), ld, T);
    mv(e, &L->wz, e->xm, 0, d, e->G, 4 * (uint64_t) C, ld, T);
    mv(e, &L->wa, e->xm, 0, d, e->G, 4 * (uint64_t) (C + H * dv), ld, T);
    mv(e, &L->wb, e->xm, 0, d, e->G, 4 * (uint64_t) (C + H * dv + H), ld, T);
    const Ml5ConvArgs ca = {C, c->g_conv, T, ld, e->mt.pending != 0, {0, 0, 0}};
    K_(e, "k_ml5_gdp_conv");
    A_(e, &ca, sizeof ca);
    B(e, 1, L->conv_w, 0); B(e, 2, e->G, 0); B(e, 3, L->conv, 0); B(e, 4, e->cv, 0);
    thr(e, (uint64_t) C, 1, 256);
    const Ml5GdpArgs ga = {H, c->g_dk, dv, hh, T, ld, C + H * dv, C + H * dv + H, e->mt.pending != 0};
    K_(e, c->g_dk == 16 ? "k_ml5_gdp_step_16" : "k_ml5_gdp_step_128");
    A_(e, &ga, sizeof ga);
    B(e, 1, e->cv, 0); B(e, 2, e->G, 0); B(e, 3, L->A_log, 0); B(e, 4, L->dt_bias, 0); B(e, 5, L->S, 0); B(e, 6, e->y, 0);
    tgs(e, (uint64_t) H, (uint64_t) (dv + 31) / 32, c->g_dk == 128 ? 128 : 32);
    const Ml5GNormArgs na = {H, dv, T, ld, C, c->eps, {0, 0}};
    K_(e, "k_ml5_gdp_norm");
    A_(e, &na, sizeof na);
    B(e, 1, L->onorm, 0); B(e, 2, e->G, 0); B(e, 3, e->y, 0);
    tgs(e, (uint64_t) H, (uint64_t) T, (uint64_t) dv);
    mv(e, &L->wo, e->y, 0, H * dv, e->u, 0, d, T);
}

static void layernorm(M5Eng* e, id<MTLBuffer> X, int n, id<MTLBuffer> w, id<MTLBuffer> b, id<MTLBuffer> Y, uint64_t yo, int T) {
    const Ml5LnArgs a = {n, e->c.ix_eps, {0, 0}};
    K_(e, "k_ml5_layernorm");
    A_(e, &a, sizeof a);
    B(e, 1, X, 0); B(e, 2, w, 0); B(e, 3, b, 0); B(e, 4, Y, yo);
    tgs(e, (uint64_t) T, 1, 256);
}
typedef struct { float v; int32_t j; } Sc;
static int by_score(const void* a, const void* b) {   // higher score first, then the lower key (ml5_ix_select)
    const Sc *x = (const Sc*) a, *y = (const Sc*) b;
    return x->v > y->v ? -1 : x->v < y->v ? 1 : (x->j > y->j) - (x->j < y->j);
}
static int ascending(const void* a, const void* b) { return (*(const int32_t*) a > *(const int32_t*) b) - (*(const int32_t*) a < *(const int32_t*) b); }
// The DSA indexer of rows pos0 .. pos0 + T - 1: their keys into the key cache always; when a row sees more than ix_topk
// keys, the scores on the GPU and the top keys on the CPU (ties to the lower key) into sel, nsel.  1: some row selects;
// 0: every row sees all its keys; -1: an error.
static int indexer(M5Eng* e, Blk* L, int T, int pos0) {
    const Ml5Cfg* c = &e->c;
    const int Hh = c->ix_heads, D = c->ix_dim, k = c->ix_topk;
    int32_t* nsel = (int32_t*) e->nsel.contents;
    if (pos0 + T <= k) { memset(nsel, 0, 4 * (size_t) T); return 0; }
    layernorm(e, e->xm, c->d, L->iqn_w, L->iqn_b, e->QN, 0, T);
    mv0(e, &L->iwq, e->QN, e->IQ, T);
    mv0(e, &L->iwp, e->xm, e->IW, T);
    const Ml5IxArgs ia = {Hh, D, pos0, e->max_pos, 1.0f / sqrtf((float) D) / sqrtf((float) Hh), {0, 0, 0}};
    K_(e, "k_ml5_ix_scores");
    A_(e, &ia, sizeof ia);
    B(e, 1, e->IQ, 0); B(e, 2, e->IW, 0); B(e, 3, L->IK, 0); B(e, 4, e->SC, 0);
    thr(e, (uint64_t) (pos0 + T), (uint64_t) T, 256);
    if (cmd_wait(e)) return -1;
    const float* sc = (const float*) e->SC.contents;
    int32_t* sel = (int32_t*) e->sel.contents;
    Sc* tmp = (Sc*) malloc(sizeof(Sc) * (size_t) (pos0 + T));
    if (!tmp) return fail(e, "out of host memory for the indexer");
    for (int t = 0; t < T; ++t) {
        const int n = pos0 + t + 1;
        if (n <= k) { nsel[t] = 0; continue; }
        for (int j = 0; j < n; ++j) tmp[j] = (Sc) {sc[(size_t) t * e->max_pos + j], j};
        qsort(tmp, (size_t) n, sizeof(Sc), by_score);
        for (int i = 0; i < k; ++i) sel[(size_t) t * k + i] = tmp[i].j;
        qsort(sel + (size_t) t * k, (size_t) k, sizeof(int32_t), ascending);
        nsel[t] = k;
    }
    free(tmp);
    cmd_begin(e);
    return 1;
}

static void cache_keys(M5Eng* e, Blk* L, int T, int pos0) {
    const Ml5Cfg* c = &e->c;
    const int nkv = c->n_kv * c->head_dim;
    mv0(e, &L->k, e->xm, e->KK, T);
    mv0(e, &L->v, e->xm, e->VV, T);
    const Ml5StoreArgs sa = {nkv, nkv, pos0, 0};
    for (int i = 0; i < 2; ++i) {
        K_(e, "k_ml5_store_bf16");
        A_(e, &sa, sizeof sa);
        B(e, 1, i ? L->V : L->K, 0); B(e, 2, i ? e->VV : e->KK, 0);
        thr(e, (uint64_t) nkv, (uint64_t) T, 256);
    }
    if (c->ix_topk) {
        mv0(e, &L->iwk, e->xm, e->IKr, T);
        layernorm(e, e->IKr, c->ix_dim, L->ikn_w, L->ikn_b, L->IK, 4 * (uint64_t) pos0 * c->ix_dim, T);
    }
}

static int mqa(M5Eng* e, Blk* L, int T, int pos0) {
    const Ml5Cfg* c = &e->c;
    const int nq = c->n_head * c->head_dim;
    mv0(e, &L->q, e->xm, e->Q, T);
    cache_keys(e, L, T, pos0);
    const int sparse = c->ix_topk ? indexer(e, L, T, pos0) : 0;
    if (sparse < 0) return -1;
    const Ml5AttArgs aa = {c->n_head, c->n_kv, c->head_dim, pos0, c->ix_topk ? c->ix_topk : 1, nq, 1.0f / sqrtf((float) c->head_dim), 0};
    K_(e, "k_ml5_attend");
    A_(e, &aa, sizeof aa);
    B(e, 1, e->Q, 0); B(e, 2, L->K, 0); B(e, 3, L->V, 0); B(e, 4, sparse ? e->sel : e->dummy, 0); B(e, 5, e->nsel, 0);
    B(e, 6, e->O, 0);
    tgs(e, (uint64_t) T, (uint64_t) c->n_head, 32 * ML5_ATT_SG);
    mv0(e, &L->o, e->O, e->u, T);
    return 0;
}

static void dense(M5Eng* e, Blk* L, id<MTLBuffer> X, id<MTLBuffer> Y, int T) {   // w2 crelu2(w1 x)
    mv0(e, &L->w1, X, e->SH, T);
    crelu2(e, e->SH, T * L->w1.rows);
    mv0(e, &L->w2, e->SH, Y, T);
}

static void moe(M5Eng* e, Blk* L, int T) {
    const Ml5Cfg* c = &e->c;
    const int P = T * c->top_k;
    mv0(e, &L->gate, e->xs, e->lg, T);
    const Ml5RouteArgs ra = {c->n_exp, c->top_k, c->routed_scale, 0};
    K_(e, "k_ml5_route");
    A_(e, &ra, sizeof ra);
    B(e, 1, e->lg, 0); B(e, 2, L->bias, 0); B(e, 3, e->ids, 0); B(e, 4, e->wt, 0);
    tgs(e, (uint64_t) T, 1, ML5_ROUTE_TG);
    mv0(e, &L->down, e->xs, e->lat, T);
    for (int w = 0; w < 2; ++w) {   // w1 on the latent of each pair's token, then w2 on its hidden values
        const int R = w ? c->latent : c->ff_exp, K = w ? c->ff_exp : c->latent;
        const Ml5MxTabArgs ma = {R, K, P, w ? 1 : c->top_k, K, R, w, 0};
        K_(e, "k_ml5_mx_tab");
        A_(e, &ma, sizeof ma);
        for (int s = 0; s < 4; ++s) B(e, 1 + s, e->shard[s], 0);
        B(e, 5, L->tab, 0); B(e, 6, e->ids, 0); B(e, 7, w ? e->Hx : e->lat, 0); B(e, 8, w ? e->YE : e->Hx, 0);
        tgs(e, (uint64_t) (R + 3) / 4, (uint64_t) P, 128);
        if (!w) crelu2(e, e->Hx, P * c->ff_exp);
    }
    const Ml5SumArgs sa = {c->latent, c->top_k, c->latent, 0};
    K_(e, "k_ml5_wsum");
    A_(e, &sa, sizeof sa);
    B(e, 1, e->YE, 0); B(e, 2, e->wt, 0); B(e, 3, e->rs, 0);
    thr(e, (uint64_t) c->latent, (uint64_t) T, 256);
    K_(e, "k_ml5_rmsnorm");
    A_(e, &sa, sizeof sa);
    B(e, 1, e->rs, 0); B(e, 2, L->lnorm, 0);
    [e->enc setBytes:&c->eps length:4 atIndex:3];
    tgs(e, (uint64_t) T, 1, 256);
    mv0(e, &L->up, e->rs, e->u, T);
    dense(e, L, e->xf, e->u2, T);   // the shared expert
    const Ml5SumArgs aa = {0, 0, T * c->d, 0};
    K_(e, "k_ml5_add");
    A_(e, &aa, sizeof aa);
    B(e, 1, e->u, 0); B(e, 2, e->u2, 0);
    thr(e, (uint64_t) T * c->d, 1, 256);
}

static void resnorm(M5Eng* e, id<MTLBuffer> x, id<MTLBuffer> u, id<MTLBuffer> w, id<MTLBuffer> y,
                    int offset, int stride, int T) {
    const Ml5ResArgs a = {e->c.d, stride, u != nil, e->c.eps};
    K_(e, "k_ml5_resnorm");
    A_(e, &a, sizeof a);
    B(e, 1, x, 0); B(e, 2, u ? u : e->dummy, 0); B(e, 3, w, 0); B(e, 4, y, sizeof(float) * (size_t) offset);
    tgs(e, (uint64_t) T, 1, 256);
}

static void embedding(M5Eng* e, int32_t id, float* out) {
    const uint16_t* r = (const uint16_t*) e->emb->s[0].p + (size_t) id * e->c.d;
    for (int j = 0; j < e->c.d; ++j) {
        const uint32_t u = (uint32_t) r[j] << 16;
        memcpy(out+j, &u, sizeof u);
    }
}

// The projection reads [next embedding, preceding normalized hidden state].
static void mt_input(M5Eng* e, const int32_t* ids, id<MTLBuffer> hidden, int T) {
    Mtp* m = &e->mt;
    const int d = e->c.d;
    for (int i = 0; i < T; ++i) embedding(e, ids[i], (float*) m->embed.contents + i*d);
    resnorm(e, m->embed, nil, m->ne, m->pair, 0, 2*d, T);
    resnorm(e, hidden, nil, m->nh, m->pair, d, 2*d, T);
    mv0(e, &m->proj, m->pair, m->res, T);
    resnorm(e, m->res, nil, e->blk[e->c.n_blocks].an, e->xm, 0, d, T);
}

// All buffers are shared. The preceding command has completed before we read the target rows.
static int mt_update(M5Eng* e, const int32_t* ids, int T, int pos) {
    Mtp* m = &e->mt;
    const int d = e->c.d, boundary = pos > 0 && !m->pending;
    const size_t row = sizeof(float) * (size_t) d;
    if (boundary) memcpy(m->hid.contents, m->prev.contents, row);
    if (T > 1) memcpy((float*) m->hid.contents + boundary*d, e->xm.contents, (T-1)*row);
    memcpy(m->prev.contents, (float*) e->xm.contents + (T-1)*d, row);
    int n = T - 1 + boundary;
    if (!n) return 0;
    cmd_begin(e);
    mt_input(e, ids + (1-boundary), m->hid, n);
    cache_keys(e, &e->blk[e->c.n_blocks], n, pos - boundary);
    return cmd_wait(e);
}

static int mt_predict(M5Eng* e, int depth) {
    Mtp* m = &e->mt;
    const int d = e->c.d;
    Blk* L = &e->blk[e->c.n_blocks];
    for (int i = 0; i < depth; ++i) {
        cmd_begin(e);
        mt_input(e, m->batch+i, i ? m->hid : m->prev, 1);
        resnorm(e, m->res, nil, L->sn, e->xs, 0, d, 1);
        if (mqa(e, L, 1, e->pos - 1 + i)) return -1;
        resnorm(e, m->res, e->u, L->fn, e->xf, 0, d, 1);
        moe(e, L, 1);
        resnorm(e, m->res, e->u, m->norm, m->hid, 0, d, 1);
        mv0(e, &e->out, m->hid, e->LG, 1);
        if (cmd_wait(e)) return -1;
        const float* l = (const float*) e->LG.contents;
        int best = 0;
        for (int v = 1; v < e->c.vocab; ++v) if (l[v] > l[best]) best = v;
        m->batch[i+1] = best;
    }
    return 0;
}

static int forward_rows(M5Eng* e, const int32_t* ids, int T, float* logits) {
    const Ml5Cfg* c = &e->c;
    const int d = c->d, SD = c->streams * d;
    float* S = (float*) e->S.contents;
    for (int t = 0; t < T; ++t) {   // each stream starts as the embedding
        if (ids[t] < 0 || ids[t] >= c->vocab) return fail(e, "token %d out of range", ids[t]);
        embedding(e, ids[t], S + (size_t) t * SD);
        for (int s = 1; s < c->streams; ++s) memcpy(&S[(size_t) t * SD + (size_t) s * d], &S[(size_t) t * SD], sizeof(float) * (size_t) d);
    }
    cmd_begin(e);
    for (int b = 0; b < c->n_blocks; ++b) {
        Blk* L = &e->blk[b];
        const int isE = c->ffn[b] == 'E';
        wio(e, T, nil, nil, L->ar, L->an, e->xm, isE ? L->sr : nil, isE ? L->sn : nil, isE ? e->xs : nil);
        if (c->mixer[b] == 'M') gdp(e, L, T);
        else if (mqa(e, L, T, e->pos)) return -1;
        if (!c->ffn[b]) { wio(e, T, L->aw, L->at, nil, nil, nil, nil, nil, nil); continue; }
        wio(e, T, L->aw, L->at, L->fr, L->fn, e->xf, nil, nil, nil);
        if (isE) moe(e, L, T);
        else dense(e, L, e->xf, e->u, T);
        wio(e, T, L->fw, L->ft, nil, nil, nil, nil, nil, nil);
    }
    if (logits || e->mt.depth)
        wio(e, T, nil, nil, e->readout, e->fnorm, e->xm, nil, nil, nil);
    if (logits) mv0(e, &e->out, e->xm, e->LG, T);
    if (cmd_wait(e)) return -1;
    if (logits) memcpy(logits, e->LG.contents, sizeof(float) * (size_t) T * c->vocab);
    if (e->mt.depth && !e->mt.pending && mt_update(e, ids, T, e->pos)) return -1;
    e->pos += T;
    return 0;
}

int m5e_drafts(const M5Eng* e) { return e->mt.depth; }

int m5e_verify(M5Eng* e, int32_t pending, int depth, int32_t* batch, float* logits) {
    Mtp* m = &e->mt;
    if (e->err[0]) return -1;
    if (!batch || !logits || !e->pos || m->pending || depth < 1 || depth > m->depth ||
        depth >= e->max_pos - e->pos || pending < 0 || pending >= e->c.vocab)
        return fail(e, "invalid ML5 draft request");
    m->batch[0] = pending;
    @autoreleasepool {
        if (mt_predict(e, depth)) return -1;
        m->pending = depth + 1;
        memcpy(batch, m->batch, m->pending * sizeof(*batch));
        return forward_rows(e, m->batch, m->pending, logits);
    }
}

int m5e_commit(M5Eng* e, int keep) {
    Mtp* m = &e->mt;
    if (e->err[0]) return -1;
    if (keep < 1 || keep > m->pending) return fail(e, "invalid ML5 commit");
    if (keep < m->pending) {
        // The GDP kernels store prefix i in slot i. Both attention caches overwrite the rejected suffix.
        const size_t ns = ml5_gdp_state_len(&e->c), nc = ml5_gdp_conv_len(&e->c);
        for (int b = 0; b < e->c.n_blocks; ++b) {
            Blk* L = &e->blk[b];
            if (!L->S) continue;
            memcpy(L->S.contents, (float*) L->S.contents + keep*ns, sizeof(float) * ns);
            memcpy(L->conv.contents, (float*) L->conv.contents + keep*nc, sizeof(float) * nc);
        }
    }
    int pos = e->pos - m->pending;
    @autoreleasepool {
        if (mt_update(e, m->batch, keep, pos)) return -1;
    }
    m->pending = 0;
    e->pos = pos + keep;
    ml5_snapshot_take(e);
    return 0;
}

int m5e_forward(M5Eng* e, const int32_t* ids, int n, float* logits) {
    const Ml5Cfg* c = &e->c;
    if (e->err[0]) return -1;
    if (e->mt.pending) return fail(e, "uncommitted ML5 verification");
    if (n < 0 || n > e->max_pos - e->pos || (n && !ids)) return fail(e, "invalid input or context exceeded");
    for (int t = 0; t < n; t += e->rows) @autoreleasepool {
        const int T = n - t < e->rows ? n - t : e->rows;
        if (forward_rows(e, ids + t, T, logits ? logits + (size_t) t * c->vocab : NULL)) return -1;
        ml5_snapshot_take(e);
    }
    return 0;
}
