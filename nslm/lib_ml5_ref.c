// nslm/lib_ml5_ref.c - the Mistral Large 5 CPU reference forward (nslm/ml5_ref.h), from the snapshot's names:
// layers.N.* by sublayer (nslm/ml5_cfg.h), tok_embeddings, norm, output, wide_residual_readout.  The order of the work
// follows the fork's MistralLarge5DecoderLayer.forward (model.py) without its fusions.
#include "ml5_ref.h"

#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "format.h"
#include "ml5_ops.h"
#include "model_st.h"
#include "rows.h"

struct Ml5Ref {
    Ml5Cfg c;
    NsModel nm;
    NsRows* rows;
    int threads;
    char err[256];
};

static void fail(Ml5Ref* r, const char* fmt, ...) {
    if (r->err[0]) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(r->err, sizeof r->err, fmt, ap);
    va_end(ap);
}

// Block b's tensor `leaf`: at its mixer's sublayer, else at its FFN's (a dense FFN's tensors are at its own)
static const NsTensor* bt(Ml5Ref* r, int b, const char* leaf) {
    char name[192];
    for (int k = 0; k < 2; ++k) {
        const int sub = k ? r->c.sub_ffn[b] : r->c.sub_mix[b];
        if (sub < 0) continue;
        snprintf(name, sizeof name, "layers.%d.%s", sub, leaf);
        const NsTensor* t = ns_find(&r->nm, name);
        if (t) return t;
    }
    fail(r, "block %d: %s missing", b, leaf);
    return NULL;
}
static const NsTensor* top(Ml5Ref* r, const char* name) {
    const NsTensor* t = ns_find(&r->nm, name);
    if (!t) fail(r, "%s missing", name);
    return t;
}

// A BF16 tensor's n values, or zeros and an error
static float* vec(Ml5Ref* r, const NsTensor* t, int n) {
    float* v = (float*) calloc((size_t) n, sizeof(float));
    if (!t) return v;
    if (t->enc != NS_BF16 || (int64_t) t->slices * t->rows * t->cols != n) { fail(r, "%s: not BF16 with %d values", t->name, n); return v; }
    for (int i = 0; i < t->rows; ++i) ns_row_f32(r->rows, t, 0, i, 0, v + (size_t) i * t->cols);
    return v;
}
static float* bvec(Ml5Ref* r, int b, const char* leaf, int n) { return vec(r, bt(r, b, leaf), n); }

// An F32 entry of the shards (the routers' biases): n values, or zeros and an error
static float* f32(Ml5Ref* r, const char* name, int n) {
    float* v = (float*) calloc((size_t) n, sizeof(float));
    for (int s = 0; s < r->nm.nsh; ++s) {
        const StEntry* e = st_find(&r->nm.sh[s], name);
        if (!e) continue;
        if (strcmp(e->dtype, "F32") || e->end - e->begin != 4 * (uint64_t) n) { fail(r, "%s: not F32 with %d values", name, n); return v; }
        memcpy(v, st_data(&r->nm.sh[s], e), 4 * (size_t) n);
        return v;
    }
    fail(r, "%s missing", name);
    return v;
}

// ---- linears on threads: y[i][rows] = W x[i] for the n rows of x (stride cols) ------------------------------------------

#define CH 16   // output rows per work item
typedef struct {
    Ml5Ref* r;
    const NsTensor* t;
    const float* x;
    int n;
    float* y;
    int next;
    pthread_mutex_t mu;
} Lin;

static void* lin_worker(void* arg) {
    Lin* L = (Lin*) arg;
    const int K = L->t->cols, R = L->t->rows;
    float* w = (float*) malloc(sizeof(float) * (size_t) K);
    for (;;) {
        pthread_mutex_lock(&L->mu);
        const int r0 = L->next;
        L->next += CH;
        pthread_mutex_unlock(&L->mu);
        if (r0 >= R) break;
        for (int o = r0; o < r0 + CH && o < R; ++o) {
            ns_row_f32(L->r->rows, L->t, 0, o, 0, w);
            for (int i = 0; i < L->n; ++i) {
                const float* xi = L->x + (size_t) i * K;
                double acc = 0;
                for (int c = 0; c < K; ++c) acc += (double) w[c] * xi[c];
                L->y[(size_t) i * R + o] = (float) acc;
            }
        }
    }
    free(w);
    return NULL;
}
static void lin(Ml5Ref* r, const NsTensor* t, const float* x, int n, float* y) {
    if (!t || !n) return;
    Lin L;
    memset(&L, 0, sizeof L);
    L.r = r; L.t = t; L.x = x; L.n = n; L.y = y;
    pthread_mutex_init(&L.mu, NULL);
    const int nt = t->rows >= 4 * CH && r->threads > 1 ? (r->threads < 64 ? r->threads : 64) : 1;
    if (nt == 1) {
        lin_worker(&L);
    } else {
        pthread_t th[64];
        for (int i = 0; i < nt; ++i) pthread_create(&th[i], NULL, lin_worker, &L);
        for (int i = 0; i < nt; ++i) pthread_join(th[i], NULL);
    }
    pthread_mutex_destroy(&L.mu);
}
static void blin(Ml5Ref* r, int b, const char* leaf, const float* x, int n, float* y) { lin(r, bt(r, b, leaf), x, n, y); }
static float* alloc(size_t n) { return (float*) calloc(n ? n : 1, sizeof(float)); }

// ---- open ---------------------------------------------------------------------------------------------------------------

Ml5Ref* ml5_ref_open(const char* dir, char* err, int errlen) {
    Ml5Ref* r = (Ml5Ref*) calloc(1, sizeof(Ml5Ref));
    if (ml5_cfg_load(&r->c, dir, err, errlen) || ns_open(&r->nm, dir, err, errlen)) { free(r); return NULL; }
    r->rows = (NsRows*) malloc(sizeof(NsRows));
    ns_rows_init(r->rows);
    const char* th = getenv("ML5_REF_THREADS");
    r->threads = th && atoi(th) > 0 ? atoi(th) : 8;
    return r;
}
void ml5_ref_close(Ml5Ref* r) {
    if (!r) return;
    ns_close(&r->nm);
    free(r->rows);
    free(r);
}
const Ml5Cfg* ml5_ref_cfg(const Ml5Ref* r) { return &r->c; }
const char* ml5_ref_error(const Ml5Ref* r) { return r->err; }

// ---- mixers -------------------------------------------------------------------------------------------------------------

static void gdp(Ml5Ref* r, int b, const float* xm, int n, float* out) {
    const Ml5Cfg* c = &r->c;
    const int H = c->g_heads, dk = c->g_dk, dv = c->g_dv, hh = c->g_hh, C = ml5_cfg_gdp_conv(c);
    const int nq = H * dk, nk = H * hh * dk, nv = H * hh * dv;
    float *q = alloc((size_t) n * nq), *k = alloc((size_t) n * nk), *v = alloc((size_t) n * nv), *raw = alloc(C);
    float *z = alloc((size_t) n * H * dv), *a = alloc((size_t) n * H), *bb = alloc((size_t) n * H * hh), *y = alloc((size_t) n * H * dv);
    blin(r, b, "attention.wq.weight", xm, n, q);
    blin(r, b, "attention.wk.weight", xm, n, k);
    blin(r, b, "attention.wv.weight", xm, n, v);
    blin(r, b, "attention.wo_gate.weight", xm, n, z);
    blin(r, b, "attention.w_decay.weight", xm, n, a);
    blin(r, b, "attention.w_beta.weight", xm, n, bb);
    float* cw = alloc((size_t) C * c->g_conv);
    float* cq = bvec(r, b, "attention.q_conv1d.weight", nq * c->g_conv);
    float* ck = bvec(r, b, "attention.k_conv1d.weight", nk * c->g_conv);
    float* cvv = bvec(r, b, "attention.v_conv1d.weight", nv * c->g_conv);
    memcpy(cw, cq, sizeof(float) * (size_t) nq * c->g_conv);
    memcpy(cw + (size_t) nq * c->g_conv, ck, sizeof(float) * (size_t) nk * c->g_conv);
    memcpy(cw + (size_t) (nq + nk) * c->g_conv, cvv, sizeof(float) * (size_t) nv * c->g_conv);
    Ml5GdpW w = {cw, bvec(r, b, "attention.decay.A_log", H), bvec(r, b, "attention.decay.dt_bias", H), bvec(r, b, "attention.o_norm.weight", H * dv)};
    float *conv = alloc(ml5_gdp_conv_len(c)), *S = alloc(ml5_gdp_state_len(c));
    for (int t = 0; t < n && !r->err[0]; ++t) {
        memcpy(raw, q + (size_t) t * nq, sizeof(float) * (size_t) nq);
        memcpy(raw + nq, k + (size_t) t * nk, sizeof(float) * (size_t) nk);
        memcpy(raw + nq + nk, v + (size_t) t * nv, sizeof(float) * (size_t) nv);
        ml5_gdp_token(c, &w, raw, z + (size_t) t * H * dv, a + (size_t) t * H, bb + (size_t) t * H * hh, conv, S, y + (size_t) t * H * dv);
    }
    blin(r, b, "attention.wo.weight", y, n, out);
    free((void*) w.A_log); free((void*) w.dt_bias); free((void*) w.norm_w);
    free(cq); free(ck); free(cvv); free(cw); free(conv); free(S);
    free(q); free(k); free(v); free(raw); free(z); free(a); free(bb); free(y);
}

static void mqa(Ml5Ref* r, int b, const float* xm, int n, float* out) {
    const Ml5Cfg* c = &r->c;
    const int d = c->d, nq = c->n_head * c->head_dim, nkv = c->n_kv * c->head_dim;
    float *q = alloc((size_t) n * nq), *K = alloc((size_t) n * nkv), *V = alloc((size_t) n * nkv), *o = alloc((size_t) n * nq);
    blin(r, b, "attention.wq.weight", xm, n, q);
    blin(r, b, "attention.wk.weight", xm, n, K);
    blin(r, b, "attention.wv.weight", xm, n, V);
    float *iq = NULL, *ik = NULL, *iw = NULL;
    int32_t* sel = NULL;
    if (c->ix_topk) {   // the indexer reads the same normed input (indexer.py)
        const int Hh = c->ix_heads, D = c->ix_dim;
        float *qn = alloc((size_t) n * d), *kr = alloc((size_t) n * D);
        float *lw = bvec(r, b, "attention.indexer.q_input_norm.weight", d), *lb = bvec(r, b, "attention.indexer.q_input_norm.bias", d);
        float *kw = bvec(r, b, "attention.indexer.k_norm.weight", D), *kb = bvec(r, b, "attention.indexer.k_norm.bias", D);
        iq = alloc((size_t) n * Hh * D); ik = alloc((size_t) n * D); iw = alloc((size_t) n * Hh);
        for (int t = 0; t < n; ++t) ml5_layernorm(xm + (size_t) t * d, d, lw, lb, c->ix_eps, qn + (size_t) t * d);
        blin(r, b, "attention.indexer.wq_b.weight", qn, n, iq);
        blin(r, b, "attention.indexer.wk.weight", xm, n, kr);
        blin(r, b, "attention.indexer.weights_proj.weight", xm, n, iw);
        for (int t = 0; t < n; ++t) ml5_layernorm(kr + (size_t) t * D, D, kw, kb, c->ix_eps, ik + (size_t) t * D);
        const double s = 1.0 / sqrt((double) D) / sqrt((double) Hh);
        for (int i = 0; i < n * Hh; ++i) iw[i] = (float) (iw[i] * s);
        sel = (int32_t*) malloc(sizeof(int32_t) * (size_t) c->ix_topk);
        free(qn); free(kr); free(lw); free(lb); free(kw); free(kb);
    }
    for (int t = 0; t < n && !r->err[0]; ++t) {
        const int ns = c->ix_topk ? ml5_ix_select(c, iq + (size_t) t * c->ix_heads * c->ix_dim, iw + (size_t) t * c->ix_heads, ik, t + 1, sel) : 0;
        ml5_attend(c, q + (size_t) t * nq, K, V, t + 1, sel, ns, o + (size_t) t * nq);
    }
    blin(r, b, "attention.wo.weight", o, n, out);
    free(q); free(K); free(V); free(o); free(iq); free(ik); free(iw); free(sel);
}

// ---- FFNs ---------------------------------------------------------------------------------------------------------------

static void dense(Ml5Ref* r, int b, const char* w1, const char* w2, int hid, const float* x, int n, float* out) {
    float* h = alloc((size_t) n * hid);
    blin(r, b, w1, x, n, h);
    ml5_crelu2(h, n * hid, r->c.clamp);
    blin(r, b, w2, h, n, out);
    free(h);
}

static void moe(Ml5Ref* r, int b, const float* xf, const float* xs, int n, float* out, int32_t* routes) {
    const Ml5Cfg* c = &r->c;
    const int E = c->n_exp, k = c->top_k, L = c->latent, F = c->ff_exp, d = c->d;
    float *lg = alloc((size_t) n * E), *lat = alloc((size_t) n * L), *y = alloc((size_t) n * L), *wt = alloc((size_t) n * k);
    int32_t* ids = (int32_t*) malloc(sizeof(int32_t) * (size_t) n * k);
    char name[96];
    snprintf(name, sizeof name, "layers.%d.router_biases", c->sub_mix[b]);
    float* bias = f32(r, name, E);
    blin(r, b, "gate.weight", xs, n, lg);
    for (int t = 0; t < n; ++t) ml5_route(c, lg + (size_t) t * E, bias, ids + (size_t) t * k, wt + (size_t) t * k);
    if (routes) memcpy(routes, ids, sizeof(int32_t) * (size_t) n * k);
    blin(r, b, "routed_expert_down_proj.weight", xs, n, lat);
    float *xe = alloc((size_t) n * L), *he = alloc((size_t) n * F), *ye = alloc((size_t) n * L);
    int* who = (int*) malloc(sizeof(int) * (size_t) n * 2);
    for (int e = 0; e < E && !r->err[0]; ++e) {   // each expert once, over the tokens routed to it
        int m = 0;
        for (int t = 0; t < n; ++t)
            for (int j = 0; j < k; ++j)
                if (ids[t * k + j] == e) { who[2 * m] = t; who[2 * m + 1] = j; memcpy(xe + (size_t) m * L, lat + (size_t) t * L, sizeof(float) * (size_t) L); ++m; }
        if (!m) continue;
        char l1[64], l2[64];
        snprintf(l1, sizeof l1, "experts.%d.w1.weight", e);
        snprintf(l2, sizeof l2, "experts.%d.w2.weight", e);
        blin(r, b, l1, xe, m, he);
        ml5_crelu2(he, m * F, c->clamp);
        blin(r, b, l2, he, m, ye);
        for (int i = 0; i < m; ++i) {
            const int t = who[2 * i];
            const float g = wt[t * k + who[2 * i + 1]];
            for (int j = 0; j < L; ++j) y[(size_t) t * L + j] += g * ye[(size_t) i * L + j];
        }
    }
    float* nw = bvec(r, b, "routed_expert_norm.weight", L);
    for (int t = 0; t < n; ++t) ml5_rmsnorm(y + (size_t) t * L, L, nw, c->eps, y + (size_t) t * L);
    float* sh = alloc((size_t) n * d);
    blin(r, b, "routed_expert_up_proj.weight", y, n, out);
    dense(r, b, "shared_experts.w1.weight", "shared_experts.w2.weight", c->ff_shared, xf, n, sh);
    for (size_t i = 0; i < (size_t) n * d; ++i) out[i] += sh[i];
    free(sh); free(nw); free(who); free(xe); free(he); free(ye); free(bias); free(ids); free(lg); free(lat); free(y); free(wt);
}

// ---- the forward --------------------------------------------------------------------------------------------------------

// x[t] = norm(read(S[t])) for each row
static void read_norm(Ml5Ref* r, const float* S, const float* logit, const float* w, int n, float* x) {
    const Ml5Cfg* c = &r->c;
    float* tmp = alloc(c->d);
    for (int t = 0; t < n; ++t) {
        ml5_read(c, S + (size_t) t * c->streams * c->d, logit, tmp);
        ml5_rmsnorm(tmp, c->d, w, c->eps, x + (size_t) t * c->d);
    }
    free(tmp);
}
static void write_all(Ml5Ref* r, float* S, const float* u, int b, const char* conn, int n) {
    const Ml5Cfg* c = &r->c;
    char a[96], k[96];
    snprintf(a, sizeof a, "%s.writer.write_logit", conn);
    snprintf(k, sizeof k, "%s.writer.discount.retention_logit", conn);
    float *wl = bvec(r, b, a, c->streams), *rl = bvec(r, b, k, c->streams);
    for (int t = 0; t < n; ++t) ml5_write(c, S + (size_t) t * c->streams * c->d, u + (size_t) t * c->d, wl, rl);
    free(wl); free(rl);
}

int ml5_ref_forward_s(Ml5Ref* r, const int32_t* ids, int n, float* logits, float* Sout, int32_t* routes) {
    const Ml5Cfg* c = &r->c;
    const int d = c->d, SD = c->streams * d;
    r->err[0] = 0;
    float *S = alloc((size_t) n * SD), *xm = alloc((size_t) n * d), *xs = alloc((size_t) n * d), *xf = alloc((size_t) n * d);
    float* u = alloc((size_t) n * d);
    const NsTensor* emb = top(r, "tok_embeddings.weight");
    for (int t = 0; t < n && emb; ++t) {   // each stream starts as the embedding
        if (ids[t] < 0 || ids[t] >= emb->rows) { fail(r, "token %d out of range", ids[t]); break; }
        ns_row_f32(r->rows, emb, 0, ids[t], 0, S + (size_t) t * SD);
        for (int i = 1; i < c->streams; ++i) memcpy(S + (size_t) t * SD + (size_t) i * d, S + (size_t) t * SD, sizeof(float) * (size_t) d);
    }
    int moe_i = 0;
    for (int b = 0; b < c->n_blocks && !r->err[0]; ++b) {
        float *rl = bvec(r, b, "attention_connection.reader.read_logit", c->streams), *nw = bvec(r, b, "attention_norm.weight", d);
        read_norm(r, S, rl, nw, n, xm);
        free(rl); free(nw);
        if (c->ffn[b] == 'E') {   // the shortcut: the router and the latent projection read the block's input
            rl = bvec(r, b, "shortcut_moe_reader.read_logit", c->streams); nw = bvec(r, b, "shortcut_moe_pre_norm.weight", d);
            read_norm(r, S, rl, nw, n, xs);
            free(rl); free(nw);
        }
        if (c->mixer[b] == 'M') gdp(r, b, xm, n, u);
        else mqa(r, b, xm, n, u);
        write_all(r, S, u, b, "attention_connection", n);
        if (c->ffn[b]) {
            rl = bvec(r, b, "ffn_connection.reader.read_logit", c->streams); nw = bvec(r, b, "ffn_norm.weight", d);
            read_norm(r, S, rl, nw, n, xf);
            free(rl); free(nw);
            if (c->ffn[b] == '-') dense(r, b, "ffn.ffn.w1.weight", "ffn.ffn.w2.weight", c->ff_dense, xf, n, u);
            else moe(r, b, xf, xs, n, u, routes ? routes + (size_t) moe_i * n * c->top_k : NULL);
            moe_i += c->ffn[b] == 'E';
            write_all(r, S, u, b, "ffn_connection", n);
        }
        if (Sout) memcpy(Sout + (size_t) b * n * SD, S, sizeof(float) * (size_t) n * SD);
    }
    if (!r->err[0]) {
        float *rl = vec(r, top(r, "wide_residual_readout.read_logit"), c->streams), *nw = vec(r, top(r, "norm.weight"), d);
        read_norm(r, S, rl, nw, n, xm);
        lin(r, top(r, "output.weight"), xm, n, logits);
        free(rl); free(nw);
    }
    free(S); free(xm); free(xs); free(xf); free(u);
    return r->err[0] ? -1 : 0;
}

int ml5_ref_forward(Ml5Ref* r, const int32_t* ids, int n, float* logits) { return ml5_ref_forward_s(r, ids, n, logits, NULL, NULL); }
