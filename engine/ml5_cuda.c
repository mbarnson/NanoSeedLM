// engine/ml5_cuda.c - Mistral Large 5. Keep dense BF16 weights and recurrent state on the device.
// Read embeddings from the snapshot. Cache selected MXFP4 experts as packed weights and scales.
#include "ml5_eng.h"
#include "kernels_ml5_cuda.h"
#include "model_st.h"

#include <limits.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef struct {
    const uint16_t* b;
    int rows, cols;
} MW;

typedef struct {
    float *ar, *aw, *at, *an, *fr, *fw, *ft, *fn, *sr, *sn;
    MW wq, wk, wv, wz, wa, wb, wo;
    float *conv_w, *A_log, *dt_bias, *onorm, *conv, *S;
    MW q, k, v, o;
    uint16_t *K, *V;
    MW iwq, iwk, iwp;
    float *iqn_w, *iqn_b, *ikn_w, *ikn_b, *IK;
    MW w1, w2, gate, down, up;
    float *bias, *lnorm;
    int layer;
} Blk;

typedef struct {
    int depth, pending;
    int32_t batch[4], *best;
    MW proj;
    float *ne, *nh, *norm, *pair, *res, *prev, *hid;
} Mtp;

enum { STAGE_THREADS = 4 };
typedef struct {
    M5Eng* e;
    pthread_t thread;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    int first, base, count, ready;   // count: 0 idle, -1 stop. ready: one past the last copied slot
} StageWorker;

struct M5Eng {
    Ml5Cfg c;
    NsModel nm;
    char err[256];
    int max_pos, rows, pos;
    size_t kv_snap_bytes;
    int kv_nsnap;
    uint8_t* kv_snap, *kv_snap_ok;
    Blk* blk;
    Mtp mt;
    const NsTensor* emb;
    MW out;
    float *readout, *fnorm;
    float *S, *xm, *xs, *xf, *u, *G, *y, *Q, *KK, *VV, *O, *lg, *wt, *lat, *Hx, *YE, *rs, *SH, *LG;
    float *QN, *IQ, *IW, *IKr, *SC;
    int32_t *ids, *sel, *nsel;
    float* embed;
    void** alloc;
    size_t nalloc, cap;
    CachePool pool;
    int layers, nstage;
    const NsTensor** experts;
    int32_t* jobs;
    uint8_t* stage;
    cudaEvent_t jobs_ready;
    StageWorker workers[STAGE_THREADS - 1];
    int nworkers;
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

static int gpu(M5Eng* e, cudaError_t rc, const char* what) {
    return rc == cudaSuccess ? 0 : fail(e, "%s: %s", what, cudaGetErrorString(rc));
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
        if (gpu(e, cudaMemcpy(p, L->conv, n, cudaMemcpyDeviceToHost), "cache snapshot")) return;
        p += n;
        n = ml5_gdp_state_len(&e->c) * sizeof(float);
        if (gpu(e, cudaMemcpy(p, L->S, n, cudaMemcpyDeviceToHost), "cache snapshot")) return;
        p += n;
    }
    if (e->mt.depth) {
        if (gpu(e, cudaMemcpy(p, e->mt.prev, (size_t) e->c.d * sizeof(float), cudaMemcpyDeviceToHost), "cache snapshot")) return;
    }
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
        if (gpu(e, cudaMemcpy(d, L->K + (size_t) p0 * nkv, nb * nkv * 2, cudaMemcpyDeviceToHost), "cache read")) return -1;
        d += nb * nkv * 2;
        if (gpu(e, cudaMemcpy(d, L->V + (size_t) p0 * nkv, nb * nkv * 2, cudaMemcpyDeviceToHost), "cache read")) return -1;
        d += nb * nkv * 2;
        if (L->IK) {
            const size_t bytes = (size_t) e->c.ix_dim * sizeof(float);
            if (gpu(e, cudaMemcpy(d, L->IK + (size_t) p0 * e->c.ix_dim, nb * bytes, cudaMemcpyDeviceToHost), "cache read")) return -1;
            d += nb * bytes;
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
        if (gpu(e, cudaMemcpy(L->conv, d, n, cudaMemcpyHostToDevice), "cache write")) return -1;
        d += n;
        n = ml5_gdp_state_len(&e->c) * sizeof(float);
        if (gpu(e, cudaMemcpy(L->S, d, n, cudaMemcpyHostToDevice), "cache write")) return -1;
        d += n;
    }
    if (e->mt.depth) {
        if (gpu(e, cudaMemcpy(e->mt.prev, d, (size_t) e->c.d * sizeof(float), cudaMemcpyHostToDevice), "cache write")) return -1;
        d += (size_t) e->c.d * sizeof(float);
    }
    const size_t nkv = (size_t) e->c.n_kv * (size_t) e->c.head_dim, nb = (size_t) (p1 - p0);
    for (int b = 0; b < e->c.n_blocks + (e->mt.depth != 0); ++b) {
        Blk* L = &e->blk[b];
        if (!L->K) continue;
        if (gpu(e, cudaMemcpy(L->K + (size_t) p0 * nkv, d, nb * nkv * 2, cudaMemcpyHostToDevice), "cache write")) return -1;
        d += nb * nkv * 2;
        if (gpu(e, cudaMemcpy(L->V + (size_t) p0 * nkv, d, nb * nkv * 2, cudaMemcpyHostToDevice), "cache write")) return -1;
        d += nb * nkv * 2;
        if (L->IK) {
            const size_t bytes = (size_t) e->c.ix_dim * sizeof(float);
            if (gpu(e, cudaMemcpy(L->IK + (size_t) p0 * e->c.ix_dim, d, nb * bytes, cudaMemcpyHostToDevice), "cache write")) return -1;
            d += nb * bytes;
        }
    }
    e->pos = p1;
    e->mt.pending = 0;
    memset(e->kv_snap_ok, 0, (size_t) e->kv_nsnap);
    return 0;
}

static void* dbuf(M5Eng* e, const void* src, size_t bytes) {
    if (e->err[0] || !bytes) return NULL;
    if (e->nalloc == e->cap) {
        size_t cap = e->cap ? 2 * e->cap : 256;
        void** p = realloc(e->alloc, cap * sizeof(*p));
        if (!p) { fail(e, "out of host memory"); return NULL; }
        e->alloc = p;
        e->cap = cap;
    }
    void* p;
    if (gpu(e, cudaMalloc(&p, bytes), "allocate ML5 buffer")) return NULL;
    e->alloc[e->nalloc++] = p;
    if (src && gpu(e, cudaMemcpy(p, src, bytes, cudaMemcpyHostToDevice), "upload ML5 weights")) return NULL;
    return p;
}
#define F(n) dbuf(e, NULL, sizeof(float) * (size_t) (n))

static void bf_to_float(float* out, const uint8_t* p, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        uint16_t bf;
        memcpy(&bf, p + 2 * i, 2);
        uint32_t u = (uint32_t) bf << 16;
        memcpy(out + i, &u, 4);
    }
}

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
    MW w = {NULL, rows, cols};
    if (!t) return w;
    if (t->enc != NS_BF16 || t->slices != 1 || t->rows != rows || t->cols != cols || t->s[0].len != 2ull * rows * cols) {
        fail(e, "%s: not BF16 [%d, %d]", t->name, rows, cols);
        return w;
    }
    w.b = dbuf(e, t->s[0].p, t->s[0].len);
    return w;
}
static MW bmw(M5Eng* e, int b, const char* leaf, int rows, int cols) { return mw_of(e, bt(e, b, leaf), rows, cols); }

static float* vec_of(M5Eng* e, const NsTensor* t, int64_t n) {
    if (!t || t->enc != NS_BF16 || t->s[0].len != 2 * (uint64_t) n) {
        fail(e, "missing or wrong BF16 vector: %s", t ? t->name : "readout or norm");
        return NULL;
    }
    float* h = malloc((size_t) n * sizeof(float));
    if (!h) { fail(e, "out of host memory"); return NULL; }
    bf_to_float(h, t->s[0].p, (size_t) n);
    float* d = dbuf(e, h, sizeof(float) * (size_t) n);
    free(h);
    return d;
}
static float* bvec(M5Eng* e, int b, const char* leaf, int64_t n) { return vec_of(e, bt(e, b, leaf), n); }
static float* f32_entry(M5Eng* e, const char* name, int n) {   // an F32 entry of the shards (the routers' biases)
    for (int s = 0; s < e->nm.nsh; ++s) {
        const StEntry* x = st_find(&e->nm.sh[s], name);
        if (!x) continue;
        if (strcmp(x->dtype, "F32") || x->end - x->begin != 4 * (uint64_t) n) { fail(e, "%s: not F32 with %d values", name, n); return NULL; }
        return dbuf(e, st_data(&e->nm.sh[s], x), 4 * (size_t) n);
    }
    fail(e, "%s missing", name);
    return NULL;
}

static void expert_table(M5Eng* e, int b) {
    const Ml5Cfg* c = &e->c;
    int layer = e->blk[b].layer = e->layers++;
    for (int x = 0; x < c->n_exp && !e->err[0]; ++x) {
        for (int w = 0; w < 2; ++w) {
            char leaf[64];
            snprintf(leaf, sizeof leaf, "experts.%d.w%d.weight", x, w + 1);
            const NsTensor* t = bt(e, b, leaf);
            int R = w ? c->latent : c->ff_exp, K = w ? c->ff_exp : c->latent;
            if (!t || t->enc != NS_MXFP4 || t->slices != 1 || t->rows != R || t->cols != K ||
                t->s[0].len != (size_t) R * K / 2 || t->s[1].len != (size_t) R * K / 32) {
                fail(e, "block %d: expected MXFP4 [%d, %d] for %s", b, R, K, leaf);
                return;
            }
            e->experts[2 * (layer * c->n_exp + x) + w] = t;
        }
    }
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
            float* v = bvec(e, b, cn[i], (int64_t) cc[i] * K);
            if (v) gpu(e, cudaMemcpy(L->conv_w + at, v, sizeof(float) * (size_t) cc[i] * K, cudaMemcpyDeviceToDevice), "pack GDP convolution");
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
        expert_table(e, b);
    }
}


// Each cache slot holds w1, scale1, w2 and scale2. Reserve display memory after all other allocations.
static void build_cache(M5Eng* e) {
    if (!e->layers || e->err[0]) return;
    CachePool* p = &e->pool;
    const int E = e->c.n_exp, units = e->layers * E;
    p->per_layer = E;
    p->ntens = 2;
    memset(p->off, 0xff, sizeof p->off);
    for (int w = 0; w < 2; ++w) {
        for (int j = 0; j < 2; ++j) {
            p->off[w][j] = (uint32_t) p->unit_bytes;
            p->unit_bytes += e->experts[w]->s[j].len;
        }
    }
    size_t avail, total;
    if (gpu(e, cudaMemGetInfo(&avail, &total), "query VRAM")) return;
    size_t reserve = (size_t) 2560 << 20;
    size_t slots = avail > reserve ? (avail - reserve) / p->unit_bytes : 0;
    if (slots < (size_t) E) {
        fail(e, "expert cache needs %zu MiB plus 2560 MiB reserve, %zu MiB available",
             (size_t) (E * p->unit_bytes) >> 20, avail >> 20);
        return;
    }
    p->slots = slots > (size_t) units ? units : (int) slots;
    p->unit_slot = dbuf(e, NULL, 4 * (size_t) units);
    p->slot_unit = dbuf(e, NULL, 4 * (size_t) p->slots);
    p->slot_last = dbuf(e, NULL, 4 * (size_t) p->slots);
    const uint32_t tick[4] = {CACHE_TICK_BASE, 0, 0, 0};
    p->tick = dbuf(e, tick, sizeof tick);
    p->stats = dbuf(e, NULL, 16);
    p->jobs = dbuf(e, NULL, 8 * E);
    p->njobs = dbuf(e, NULL, 4);
    p->tab = dbuf(e, NULL, sizeof(WSlice) * 2 * units);
    p->vram = dbuf(e, NULL, (size_t) p->slots * p->unit_bytes);
    if (e->err[0]) return;
    gpu(e, cudaMemset(p->unit_slot, 0xff, 4 * (size_t) units), "init units");
    gpu(e, cudaMemset(p->slot_unit, 0xff, 4 * (size_t) p->slots), "init slots");
    gpu(e, cudaMemset(p->slot_last, 0, 4 * (size_t) p->slots), "init LRU");
    gpu(e, cudaMemset(p->stats, 0, 16), "init cache stats");
    e->nstage = E < 16 ? E : 16;
    gpu(e, cudaMallocHost((void**) &e->stage, p->unit_bytes * e->nstage), "pin expert staging area");
    gpu(e, cudaMallocHost((void**) &e->jobs, 8 * E + 4), "pin expert jobs");
    gpu(e, cudaEventCreateWithFlags(&e->jobs_ready, cudaEventDisableTiming), "create expert job event");
}

// The shortcut router reads the input to the mixer. Queue the miss list first so the host can
// stage weights while the GPU executes the mixer. All copies and kernels stay on one stream.
static int request_experts(M5Eng* e, int layer, int pairs) {
    CachePool* p = &e->pool;
    kc_cache_admit(0, p, layer, e->ids, pairs, 0);
    if (gpu(e, cudaMemcpyAsync(e->jobs, p->njobs, 4, cudaMemcpyDeviceToHost, 0), "cache count") ||
        gpu(e, cudaMemcpyAsync(e->jobs + 1, p->jobs, 8 * p->per_layer, cudaMemcpyDeviceToHost, 0), "cache jobs") ||
        gpu(e, cudaEventRecord(e->jobs_ready, 0), "record expert jobs")) return -1;
    return 0;
}

// Divide a batch of misses into stripes. The caller copies stripe zero and is the only
// thread that calls CUDA. A helper publishes one ready slot at a time so DMA can start
// before the other copies finish. The next batch starts only after all the uploads.
static void copy_expert(M5Eng* e, int base, int at) {
    const CachePool* p = &e->pool;
    int unit = e->jobs[2 * (base + at) + 1];
    uint8_t* dst = e->stage + at * p->unit_bytes;
    for (int w = 0; w < 2; ++w) {
        const NsTensor* t = e->experts[2 * unit + w];
        for (int s = 0; s < 2; ++s) memcpy(dst + p->off[w][s], t->s[s].p, t->s[s].len);
    }
}

static void* stage_worker(void* arg) {
    StageWorker* w = arg;
    pthread_mutex_lock(&w->mu);
    for (;;) {
        while (!w->count) pthread_cond_wait(&w->cv, &w->mu);
        if (w->count < 0) break;
        const int base = w->base, count = w->count;
        for (int at = w->first; at < count; at += w->e->nworkers + 1) {
            pthread_mutex_unlock(&w->mu);
            copy_expert(w->e, base, at);
            pthread_mutex_lock(&w->mu);
            w->ready = at + 1;
            pthread_cond_signal(&w->cv);
        }
        w->count = 0;
    }
    pthread_mutex_unlock(&w->mu);
    return NULL;
}

static void stage_start(M5Eng* e, int threads) {
    for (int i = 1; i < threads; ++i) {
        StageWorker* w = &e->workers[i - 1];
        w->e = e;
        w->first = i;
        if (pthread_mutex_init(&w->mu, NULL)) break;
        if (pthread_cond_init(&w->cv, NULL)) { pthread_mutex_destroy(&w->mu); break; }
        if (pthread_create(&w->thread, NULL, stage_worker, w)) {
            pthread_cond_destroy(&w->cv);
            pthread_mutex_destroy(&w->mu);
            break;
        }
        ++e->nworkers;
    }
    if (e->nworkers + 1 < threads && getenv("ML5_STAGE_THREADS"))
        fail(e, "cannot start %d ML5 staging threads", threads);
}

static void stage_dispatch(StageWorker* w, int base, int count) {
    pthread_mutex_lock(&w->mu);
    w->base = base;
    w->count = count;
    w->ready = 0;
    pthread_cond_signal(&w->cv);
    pthread_mutex_unlock(&w->mu);
}

static void stage_wait(StageWorker* w, int at) {
    pthread_mutex_lock(&w->mu);
    while (w->ready <= at) pthread_cond_wait(&w->cv, &w->mu);
    pthread_mutex_unlock(&w->mu);
}

static int upload_experts(M5Eng* e) {
    CachePool* p = &e->pool;
    // This event also covers the previous block's reads of the pinned staging area.
    if (gpu(e, cudaEventSynchronize(e->jobs_ready), "read cache jobs")) return -1;
    const int total = e->jobs[0];
    for (int base = 0; base < total; base += e->nstage) {
        if (base && gpu(e, cudaStreamSynchronize(0), "refill expert staging area")) return -1;
        int n = total - base < e->nstage ? total - base : e->nstage;
        for (int i = 1; i < n && i <= e->nworkers; ++i) stage_dispatch(&e->workers[i - 1], base, n);
        for (int at = 0; at < n; ++at) {
            int i = at % (e->nworkers + 1);
            if (i) stage_wait(&e->workers[i - 1], at);
            else copy_expert(e, base, at);
            // Drain all helpers even on a failed enqueue. Reset may reuse the job list.
            if (e->err[0]) continue;
            int slot = e->jobs[2 * (base + at) + 2];
            gpu(e, cudaMemcpyAsync(p->vram + slot * p->unit_bytes, e->stage + at * p->unit_bytes,
                                   p->unit_bytes, cudaMemcpyHostToDevice, 0), "load MXFP4 expert");
        }
        if (e->err[0]) return -1;
    }
    return 0;
}

void m5e_close(M5Eng* e) {
    if (!e) return;
    for (int i = 0; i < e->nworkers; ++i) {
        StageWorker* w = &e->workers[i];
        stage_dispatch(w, 0, -1);
        pthread_join(w->thread, NULL);
        pthread_cond_destroy(&w->cv);
        pthread_mutex_destroy(&w->mu);
    }
    if (e->nalloc) cudaStreamSynchronize(0);
    if (e->jobs_ready) cudaEventDestroy(e->jobs_ready);
    for (size_t i = 0; i < e->nalloc; ++i) cudaFree(e->alloc[i]);
    if (e->jobs) cudaFreeHost(e->jobs);
    if (e->stage) cudaFreeHost(e->stage);
    free(e->alloc);
    free(e->experts);
    free(e->embed);
    free(e->kv_snap);
    free(e->kv_snap_ok);
    free(e->blk);
    ns_close(&e->nm);
    free(e);
}

const Ml5Cfg* m5e_cfg(const M5Eng* e) { return &e->c; }
int m5e_pos(const M5Eng* e) { return e->pos; }
const char* m5e_error(const M5Eng* e) { return e->err; }

void m5e_reset(M5Eng* e) {
    e->pos = 0;
    e->mt.pending = 0;
    if (e->kv_snap_ok) memset(e->kv_snap_ok, 0, (size_t) e->kv_nsnap);
    // An interrupted upload may have left a slot marked present before its copy finished.
    int invalidate = e->err[0] && e->pool.slots;
    e->err[0] = 0;
    if (invalidate) {
        CachePool* p = &e->pool;
        gpu(e, cudaMemset(p->unit_slot, 0xff, 4ull * e->layers * p->per_layer), "clear units");
        gpu(e, cudaMemset(p->slot_unit, 0xff, 4ull * p->slots), "clear slots");
        gpu(e, cudaMemset(p->slot_last, 0, 4ull * p->slots), "clear LRU");
    }
    for (int b = 0; b < e->c.n_blocks; ++b) {
        Blk* L = &e->blk[b];
        if (L->conv) gpu(e, cudaMemset(L->conv, 0, 4 * ml5_gdp_conv_len(&e->c)), "reset convolution");
        if (L->S) gpu(e, cudaMemset(L->S, 0, 4 * ml5_gdp_state_len(&e->c)), "reset GDP state");
    }
}

M5Eng* m5e_open(const char* model_dir, const M5EOpts* o, char* err, int errlen) {
    const char* setting = getenv("ML5_STAGE_THREADS");
    if (setting && (setting[0] < '1' || setting[0] > '0' + STAGE_THREADS || setting[1])) {
        snprintf(err, errlen, "ML5_STAGE_THREADS must be 1 to %d", STAGE_THREADS);
        return NULL;
    }
    const long cpus = sysconf(_SC_NPROCESSORS_ONLN);
    int threads = cpus >= STAGE_THREADS ? STAGE_THREADS : cpus > 1 ? (int) cpus : 1;
    if (setting) threads = setting[0] - '0';
    M5Eng* e = calloc(1, sizeof *e);
    if (!e) { snprintf(err, errlen, "out of host memory"); return NULL; }
    if (ml5_cfg_load(&e->c, model_dir, err, errlen) || ns_open(&e->nm, model_dir, err, errlen)) { free(e); return NULL; }
    const Ml5Cfg* c = &e->c;
    e->max_pos = o && o->max_pos > 0 ? o->max_pos : 4096;
    e->rows = o && o->rows > 0 ? o->rows : M5E_ROWS;
    if (e->rows > M5E_ROWS) e->rows = M5E_ROWS;
    if (e->rows > e->max_pos) e->rows = e->max_pos;
    if (c->g_dk > 128 || c->g_dv > 128 || c->g_hh > 8 || c->g_heads > 128 || c->g_conv > 8 ||
        c->g_dk * c->g_dv + ml5_cfg_gdp_conv(c) / c->g_heads > 12000 ||
        c->n_head > 256 || c->head_dim > 256 || (c->n_kv * c->head_dim) % 8 || c->ix_heads > 128 || c->ix_dim > 1024 ||
        c->n_exp > CACHE_MAX_PER_LAYER || c->top_k > 32 || c->latent > 8192 || c->ff_exp > 65536 ||
        c->ff_dense > 131072 || c->d > 65536 || c->vocab > 1048576 || e->max_pos > 1048576) {
        snprintf(err, errlen, "unsupported ML5 CUDA dimensions or context");
        m5e_close(e);
        return NULL;
    }
    int depth = o ? o->mtp : 0;
    if (depth == -1) depth = c->mtp_depth;
    if (depth < 0 || depth > c->mtp_depth || depth >= e->rows) {
        snprintf(err, errlen, "ML5 MTP needs Nano draft weights and at least depth + 1 rows");
        m5e_close(e);
        return NULL;
    }
    e->mt.depth = depth;
    int blocks = c->n_blocks + (depth != 0);
    e->experts = calloc((size_t) blocks * c->n_exp * 2, sizeof(*e->experts));
    e->embed = malloc(4 * (size_t) e->rows * c->streams * c->d);
    e->blk = calloc(blocks, sizeof(Blk));
    if (!e->embed || !e->experts || !e->blk) fail(e, "out of host memory");
    e->emb = ns_find(&e->nm, "tok_embeddings.weight");
    if (!e->emb || e->emb->enc != NS_BF16 || e->emb->rows != c->vocab || e->emb->cols != c->d) fail(e, "tok_embeddings.weight: not BF16 [%d, %d]", c->vocab, c->d);
    e->out = mw_of(e, ns_find(&e->nm, "output.weight"), c->vocab, c->d);
    if (!e->out.b) fail(e, "output.weight: missing");
    e->readout = vec_of(e, ns_find(&e->nm, "wide_residual_readout.read_logit"), c->streams);
    e->fnorm = vec_of(e, ns_find(&e->nm, "norm.weight"), c->d);
    for (int b = 0; b < blocks && !e->err[0]; ++b) load_block(e, b);
    const int Rw = e->rows, d = c->d, Fm = c->ff_dense > c->ff_shared ? c->ff_dense : c->ff_shared;
    const int ld = ml5_cfg_gdp_conv(c) + c->g_heads * c->g_dv + c->g_heads + c->g_heads * c->g_hh, P = Rw * c->top_k;
    e->S = F((size_t) Rw * c->streams * d);
    e->xm = F((size_t) Rw * d); e->xs = F((size_t) Rw * d); e->xf = F((size_t) Rw * d); e->u = F((size_t) Rw * d);
    e->G = F((size_t) Rw * ld); e->y = F((size_t) Rw * c->g_heads * c->g_dv);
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
        if (!m->proj.b) fail(e, "missing mtp_linear.weight");
        m->pair = F(2 * Rw * d);
        m->res = F(Rw * d);
        m->prev = F(d);
        m->hid = F(Rw * d);
        m->best = dbuf(e, NULL, sizeof(int32_t));
    }
    build_cache(e);
    if (e->layers && !e->err[0]) stage_start(e, threads);
    if (!e->err[0]) m5e_reset(e);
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
    if (e->err[0]) { snprintf(err, errlen, "%s", e->err); m5e_close(e); return NULL; }
    return e;
}

static void mv(MW w, const float* x, float* y, int T) {
    kc_ml5_linear(0, w.b, w.cols, w.rows, x, y, w.rows, T, 0);
}

static int copy_device(M5Eng* e, float* dst, const float* src, size_t n) {
    return gpu(e, cudaMemcpyAsync(dst, src, n * sizeof(float), cudaMemcpyDeviceToDevice, 0), "copy ML5 state");
}

static void gdp(M5Eng* e, Blk* L, int T) {
    const Ml5Cfg* c = &e->c;
    int C = ml5_cfg_gdp_conv(c), H = c->g_heads, hd = H * c->g_dv;
    int ld = C + hd + H + H * c->g_hh;
    const MW weights[] = {L->wq, L->wk, L->wv, L->wz, L->wa, L->wb};
    int col = 0;
    for (int i = 0; i < 6; ++i) {
        MW w = weights[i];
        kc_ml5_linear(0, w.b, w.cols, w.rows, e->xm, e->G + col, ld, T, 0);
        col += w.rows;
    }
    Ml5GdpW gw = {L->conv_w, L->A_log, L->dt_bias, L->onorm};
    kc_ml5_gdp(0, c, &gw, e->G, e->G + C, e->G + C + hd, e->G + C + hd + H, ld,
                L->conv, L->S, e->y, T, e->mt.pending != 0);
    mv(L->wo, e->y, e->u, T);
}

static void cache_keys(M5Eng* e, Blk* L, int T, int pos) {
    const Ml5Cfg* c = &e->c;
    int width = c->head_dim * c->n_kv;
    mv(L->k, e->xm, e->KK, T);
    mv(L->v, e->xm, e->VV, T);
    kc_pack_input_bf16(0, e->KK, L->K + (size_t) pos * width, (size_t) T * width);
    kc_pack_input_bf16(0, e->VV, L->V + (size_t) pos * width, (size_t) T * width);
    if (c->ix_topk) {
        mv(L->iwk, e->xm, e->IKr, T);
        kc_ml5_layernorm(0, e->IKr, c->ix_dim, L->ikn_w, L->ikn_b, c->ix_eps, L->IK + (size_t) pos * c->ix_dim, T);
    }
}

static void mqa(M5Eng* e, Blk* L, int T, int pos) {
    const Ml5Cfg* c = &e->c;
    mv(L->q, e->xm, e->Q, T);
    cache_keys(e, L, T, pos);
    int sparse = c->ix_topk && pos + T > c->ix_topk;
    if (sparse) {
        kc_ml5_layernorm(0, e->xm, c->d, L->iqn_w, L->iqn_b, c->ix_eps, e->QN, T);
        mv(L->iwq, e->QN, e->IQ, T);
        mv(L->iwp, e->xm, e->IW, T);
        // The common positive score scale does not change the ordering.
        kc_ml5_ix(0, c, e->IQ, e->IW, L->IK, pos + T, pos, e->sel, e->nsel, T, e->SC);
    }
    kc_ml5_attend(0, c, e->Q, L->K, L->V, pos, e->sel, sparse ? e->nsel : NULL, e->O, T);
    mv(L->o, e->O, e->u, T);
}

static int ffn(M5Eng* e, Blk* L, int T, int moe) {
    const Ml5Cfg* c = &e->c;
    if (moe) {
        int P = T * c->top_k;
        if (upload_experts(e)) return -1;
        const WSlice* tab = e->pool.tab + 2 * L->layer * c->n_exp;
        mv(L->down, e->xs, e->lat, T);
        kc_ml5_mxfp4(0, tab, c->latent, c->ff_exp, e->lat, e->Hx, c->top_k, e->ids, NULL, P);
        kc_ml5_crelu2(0, e->Hx, P * c->ff_exp, c->clamp);
        kc_ml5_mxfp4(0, tab + c->n_exp, c->ff_exp, c->latent, e->Hx, e->YE, 1, e->ids, NULL, P);
        kc_ml5_combine(0, c, e->YE, e->wt, L->lnorm, e->rs, T);
        mv(L->up, e->rs, e->u, T);
    }
    mv(L->w1, e->xf, e->SH, T);
    kc_ml5_crelu2(0, e->SH, T * L->w1.rows, c->clamp);
    kc_ml5_linear(0, L->w2.b, L->w2.cols, L->w2.rows, e->SH, e->u, c->d, T, moe);
    return 0;
}

// Megatron MTP pairs the next token embedding with the preceding normalized hidden row.
// During a draft chain the next hidden row comes from the draft head itself.
static int mt_input(M5Eng* e, const int32_t* ids, float* hidden, int T) {
    Mtp* m = &e->mt;
    const int d = e->c.d;
    const size_t row = sizeof(float) * d;
    for (int i = 0; i < T; ++i)
        bf_to_float(e->embed + i*d, e->emb->s[0].p + 2 * (size_t) ids[i] * d, d);
    if (gpu(e, cudaMemcpy(e->xf, e->embed, T*row, cudaMemcpyHostToDevice), "draft embedding")) return -1;
    kc_ml5_resnorm(0, e->xf, NULL, m->ne, e->u, d, T, e->c.eps);
    kc_ml5_resnorm(0, hidden, NULL, m->nh, e->xs, d, T, e->c.eps);
    if (gpu(e, cudaMemcpy2DAsync(m->pair, 2*row, e->u, row, row, T, cudaMemcpyDeviceToDevice, 0), "draft tokens") ||
        gpu(e, cudaMemcpy2DAsync(m->pair+d, 2*row, e->xs, row, row, T, cudaMemcpyDeviceToDevice, 0), "draft hidden")) return -1;
    mv(m->proj, m->pair, m->res, T);
    kc_ml5_resnorm(0, m->res, NULL, e->blk[e->c.n_blocks].an, e->xm, d, T, e->c.eps);
    return 0;
}

// Update the draft cache with target states, including the boundary between prompt chunks.
// During verification the first pair already used the correct target state. Its KV stays.
static int mt_update(M5Eng* e, const int32_t* ids, int T, int pos) {
    Mtp* m = &e->mt;
    const int d = e->c.d, boundary = pos > 0 && !m->pending;
    if (boundary && copy_device(e, m->hid, m->prev, d)) return -1;
    if (T > 1 && copy_device(e, m->hid + boundary*d, e->xm, (size_t) (T-1)*d)) return -1;
    if (copy_device(e, m->prev, e->xm + (T-1)*d, d)) return -1;
    int n = T - 1 + boundary;
    if (n) {
        if (mt_input(e, ids + (1-boundary), m->hid, n)) return -1;
        cache_keys(e, &e->blk[e->c.n_blocks], n, pos - boundary);
    }
    return 0;
}

static int mt_predict(M5Eng* e, int depth) {
    Mtp* m = &e->mt;
    const Ml5Cfg* c = &e->c;
    Blk* L = &e->blk[c->n_blocks];
    for (int i = 0; i < depth; ++i) {
        if (mt_input(e, m->batch + i, i ? m->hid : m->prev, 1)) return -1;
        kc_ml5_resnorm(0, m->res, NULL, L->sn, e->xs, c->d, 1, c->eps);
        mv(L->gate, e->xs, e->lg, 1);
        kc_ml5_route(0, c, e->lg, L->bias, e->ids, e->wt, 1);
        if (request_experts(e, L->layer, c->top_k)) return -1;
        mqa(e, L, 1, e->pos - 1 + i);
        kc_ml5_resnorm(0, m->res, e->u, L->fn, e->xf, c->d, 1, c->eps);
        if (ffn(e, L, 1, 1)) return -1;
        kc_ml5_resnorm(0, m->res, e->u, m->norm, m->hid, c->d, 1, c->eps);
        mv(e->out, m->hid, e->LG, 1);
        kc_argmax(0, e->LG, m->best, c->vocab, 1);
        if (gpu(e, cudaMemcpy(m->batch+i+1, m->best, sizeof(int32_t), cudaMemcpyDeviceToHost), "draft id")) return -1;
        if (m->batch[i+1] < 0 || m->batch[i+1] >= c->vocab) return fail(e, "invalid draft id");
    }
    return 0;
}

static int forward_rows(M5Eng* e, const int32_t* ids, int T, float* logits) {
    const Ml5Cfg* c = &e->c;
    const int d = c->d, SD = c->streams * d;
    for (int t = 0; t < T; ++t) {
        float* row = e->embed + (size_t) t * SD;
        bf_to_float(row, e->emb->s[0].p + 2 * (size_t) ids[t] * d, d);
        for (int i = 1; i < c->streams; ++i) memcpy(row + i * d, row, 4 * d);
    }
    if (gpu(e, cudaMemcpy(e->S, e->embed, 4 * (size_t) T * SD, cudaMemcpyHostToDevice), "embedding")) return -1;
    for (int b = 0; b < c->n_blocks; ++b) {
        Blk* L = &e->blk[b];
        kc_ml5_wide(0, c, e->S, NULL, NULL, NULL, L->ar, L->an, e->xm, L->sr, L->sn, e->xs, T);
        if (c->ffn[b] == 'E') {
            mv(L->gate, e->xs, e->lg, T);
            kc_ml5_route(0, c, e->lg, L->bias, e->ids, e->wt, T);
            if (request_experts(e, L->layer, T * c->top_k)) return -1;
        }
        if (c->mixer[b] == 'M') gdp(e, L, T);
        else mqa(e, L, T, e->pos);
        kc_ml5_wide(0, c, e->S, e->u, L->aw, L->at, L->fr, L->fn, e->xf, NULL, NULL, NULL, T);
        if (c->ffn[b]) {
            if (ffn(e, L, T, c->ffn[b] == 'E')) return -1;
            kc_ml5_wide(0, c, e->S, e->u, L->fw, L->ft, NULL, NULL, NULL, NULL, NULL, NULL, T);
        }
        if (gpu(e, cudaGetLastError(), "ML5 block")) return -1;
    }
    if (logits || e->mt.depth)
        kc_ml5_wide(0, c, e->S, NULL, NULL, NULL, e->readout, e->fnorm, e->xm, NULL, NULL, NULL, T);
    if (logits) {
        mv(e->out, e->xm, e->LG, T);
        if (gpu(e, cudaMemcpy(logits, e->LG, 4 * (size_t) T * c->vocab, cudaMemcpyDeviceToHost), "logits")) return -1;
    }
    if (e->mt.depth && !e->mt.pending && mt_update(e, ids, T, e->pos)) return -1;
    if (gpu(e, cudaStreamSynchronize(0), "ML5 forward")) return -1;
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
    if (mt_predict(e, depth)) return -1;
    m->pending = depth + 1;
    memcpy(batch, m->batch, m->pending * sizeof(*batch));
    return forward_rows(e, m->batch, m->pending, logits);
}

int m5e_commit(M5Eng* e, int keep) {
    Mtp* m = &e->mt;
    if (e->err[0]) return -1;
    if (keep < 1 || keep > m->pending) return fail(e, "invalid ML5 commit");
    // Both attention caches overwrite rejected rows on the next step. Only GDP needs explicit restoration.
    if (keep < m->pending) {
        size_t ns = ml5_gdp_state_len(&e->c), nc = ml5_gdp_conv_len(&e->c);
        for (int b = 0; b < e->c.n_blocks; ++b) {
            Blk* L = &e->blk[b];
            if (!L->S) continue;
            if (copy_device(e, L->S, L->S + keep*ns, ns) ||
                copy_device(e, L->conv, L->conv + keep*nc, nc)) return -1;
        }
    }
    int pos = e->pos - m->pending;
    if (mt_update(e, m->batch, keep, pos) || gpu(e, cudaStreamSynchronize(0), "ML5 commit")) return -1;
    m->pending = 0;
    e->pos = pos + keep;
    ml5_snapshot_take(e);
    return 0;
}

int m5e_forward(M5Eng* e, const int32_t* ids, int n, float* logits) {
    if (e->err[0]) return -1;
    if (e->mt.pending) return fail(e, "uncommitted ML5 verification");
    if (n < 0 || n > e->max_pos - e->pos || (n && !ids)) return fail(e, "invalid input or context exceeded");
    for (int i = 0; i < n; ++i)
        if (ids[i] < 0 || ids[i] >= e->c.vocab) return fail(e, "token %d out of range", ids[i]);
    for (int i = 0; i < n; i += e->rows) {
        int T = n - i < e->rows ? n - i : e->rows;
        if (forward_rows(e, ids + i, T, logits ? logits + (size_t) i * e->c.vocab : NULL)) return -1;
        ml5_snapshot_take(e);
    }
    return 0;
}
