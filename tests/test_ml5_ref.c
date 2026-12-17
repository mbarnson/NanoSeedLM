// tests/test_ml5_ref.c - the Mistral Large 5 CPU reference (nslm/ml5_ref.h) against tools/ml5_golden.py: the tiny model
// (tests/data/ml5_tiny): its MXFP4 experts, the streams after each block, the routes and the logits (gate NB).  With
// ML5_DIR (the snapshot) and ML5_GOLDEN (`ml5_golden.py logits` of its prompts), the real model's KL and top tokens.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "format.h"
#include "ml5_ref.h"
#include "model_st.h"
#include "rows.h"

static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { ++fails; printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

static const StEntry* entry(const StFile* f, const char* name, const char* dtype) {
    const StEntry* e = st_find(f, name);
    return e && !strcmp(e->dtype, dtype) ? e : NULL;
}

// The MXFP4 reader: an expert's rows against E2M1 times 2^(e - 127) from the stored bytes
static void mxfp4_rows(void) {
    NsModel m;
    char err[256] = "";
    CHECK(ns_open(&m, "tests/data/ml5_tiny", err, sizeof err) == 0, "ns_open: %s", err);
    const NsTensor* t = ns_find(&m, "layers.3.experts.5.w1.weight");
    CHECK(t && t->enc == NS_MXFP4 && t->slices == 1 && t->rows == 64 && t->cols == 32, "experts.5.w1: %s", t ? "wrong shape" : "missing");
    const NsTensor* e = ns_find(&m, "tok_embeddings.weight");
    CHECK(e && e->enc == NS_BF16 && e->rows == 256 && e->cols == 64, "tok_embeddings");
    if (t && t->enc == NS_MXFP4) {
        static const float V[8] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6};
        NsRows* rw = (NsRows*) malloc(sizeof(NsRows));
        ns_rows_init(rw);
        float row[32];
        int bad = 0;
        for (int r = 0; r < t->rows; ++r) {
            ns_row_f32(rw, t, 0, r, 0, row);
            for (int c = 0; c < 32; ++c) {
                const int code = (t->s[0].p[r * 16 + c / 2] >> (4 * (c & 1))) & 15;
                const float want = (code & 8 ? -1 : 1) * V[code & 7] * powf(2.0f, (float) t->s[1].p[r] - 127);
                bad += row[c] != want;
            }
        }
        CHECK(!bad, "%d MXFP4 values differ", bad);
        free(rw);
    }
    ns_close(&m);
}

static double kl(const float* p_logits, const float* q_logits, int V) {   // KL(softmax p || softmax q)
    double mp = -INFINITY, mq = -INFINITY, zp = 0, zq = 0, k = 0;
    for (int v = 0; v < V; ++v) { if (p_logits[v] > mp) mp = p_logits[v]; if (q_logits[v] > mq) mq = q_logits[v]; }
    for (int v = 0; v < V; ++v) { zp += exp(p_logits[v] - mp); zq += exp(q_logits[v] - mq); }
    for (int v = 0; v < V; ++v) {
        const double lp = p_logits[v] - mp - log(zp), lq = q_logits[v] - mq - log(zq);
        k += exp(lp) * (lp - lq);
    }
    return k;
}
static int argmax(const float* l, int V) { int b = 0; for (int v = 1; v < V; ++v) if (l[v] > l[b]) b = v; return b; }

static void tiny(void) {
    char err[256] = "";
    Ml5Ref* r = ml5_ref_open("tests/data/ml5_tiny", err, sizeof err);
    CHECK(r, "open: %s", err);
    StFile g;
    CHECK(st_open_file(&g, "tests/data/ml5_tiny_golden.safetensors", err, sizeof err) == 0, "golden: %s", err);
    if (!r || !g.map) return;
    const Ml5Cfg* c = ml5_ref_cfg(r);
    const StEntry *ei = entry(&g, "ids", "I32"), *el = entry(&g, "logits", "F32"), *es = entry(&g, "streams", "F32");
    const StEntry* er = entry(&g, "routes", "I32");
    CHECK(ei && el && es && er, "golden entries");
    if (!ei || !el || !es || !er) return;
    const int n = (int) ei->shape[0], V = c->vocab, SD = c->streams * c->d, nmoe = (int) er->shape[0];
    const int32_t* ids = (const int32_t*) st_data(&g, ei);
    const float *want = (const float*) st_data(&g, el), *wS = (const float*) st_data(&g, es);
    const int32_t* wr = (const int32_t*) st_data(&g, er);
    float* lg = (float*) malloc(sizeof(float) * (size_t) n * V);
    float* S = (float*) malloc(sizeof(float) * (size_t) c->n_blocks * n * SD);
    int32_t* routes = (int32_t*) malloc(sizeof(int32_t) * (size_t) nmoe * n * c->top_k);
    CHECK(ml5_ref_forward_s(r, ids, n, lg, S, routes) == 0, "forward: %s", ml5_ref_error(r));
    for (int b = 0; b < c->n_blocks; ++b) {   // the first block whose streams differ locates a bug
        double worst = 0, scale = 0;
        for (size_t i = 0; i < (size_t) n * SD; ++i) {
            const double d = fabs(S[(size_t) b * n * SD + i] - wS[(size_t) b * n * SD + i]);
            if (d > worst) worst = d;
            if (fabs(wS[(size_t) b * n * SD + i]) > scale) scale = fabs(wS[(size_t) b * n * SD + i]);
        }
        CHECK(worst <= 1e-4 * (1 + scale), "block %d (%c%c): streams differ by %.3g (scale %.3g)", b, c->mixer[b], c->ffn[b] ? c->ffn[b] : '.', worst, scale);
        if (worst > 1e-4 * (1 + scale)) break;
    }
    int same_routes = 1;
    for (int L = 0; L < nmoe; ++L)
        for (int t = 0; t < n; ++t)
            for (int j = 0; j < c->top_k; ++j) {   // as sets: the golden's are in key order too
                int found = 0;
                for (int i = 0; i < c->top_k; ++i) found |= routes[((size_t) L * n + t) * c->top_k + i] == wr[((size_t) L * n + t) * c->top_k + j];
                same_routes &= found;
            }
    CHECK(same_routes, "routes differ");
    double worst = 0, kmax = 0;
    int agree = 0;
    for (int t = 0; t < n; ++t) {
        for (int v = 0; v < V; ++v) {
            const double d = fabs(lg[(size_t) t * V + v] - want[(size_t) t * V + v]);
            if (d > worst) worst = d;
        }
        const double k = kl(want + (size_t) t * V, lg + (size_t) t * V, V);
        if (k > kmax) kmax = k;
        agree += argmax(lg + (size_t) t * V, V) == argmax(want + (size_t) t * V, V);
    }
    printf("tiny: max logit difference %.3g, max KL %.3g, top token %d of %d\n", worst, kmax, agree, n);
    CHECK(worst < 1e-4, "gate NB (tiny): logits differ by %.3g", worst);
    CHECK(agree == n, "top tokens differ");
    free(routes);
    free(S);
    free(lg);
    st_close_file(&g);
    ml5_ref_close(r);
}

// The real model: each prompt of ML5_GOLDEN (ids0, logits0, ..) against the C forward (gate NB: KL below 1e-4)
static void real(const char* dir, const char* golden) {
    char err[256] = "";
    Ml5Ref* r = ml5_ref_open(dir, err, sizeof err);
    StFile g;
    CHECK(r, "open %s: %s", dir, err);
    CHECK(st_open_file(&g, golden, err, sizeof err) == 0, "%s: %s", golden, err);
    if (!r || !g.map) return;
    const int V = ml5_ref_cfg(r)->vocab;
    for (int p = 0;; ++p) {
        char ki[32], kl_[32];
        snprintf(ki, sizeof ki, "ids%d", p);
        snprintf(kl_, sizeof kl_, "logits%d", p);
        const StEntry *ei = entry(&g, ki, "I32"), *el = entry(&g, kl_, "F32");
        if (!ei || !el) break;
        const int n = (int) ei->shape[0];
        float* lg = (float*) malloc(sizeof(float) * (size_t) n * V);
        CHECK(ml5_ref_forward(r, (const int32_t*) st_data(&g, ei), n, lg) == 0, "forward: %s", ml5_ref_error(r));
        const float* want = (const float*) st_data(&g, el);
        double kmax = 0, ksum = 0;
        int agree = 0;
        for (int t = 0; t < n; ++t) {
            const double k = kl(want + (size_t) t * V, lg + (size_t) t * V, V);
            ksum += k;
            if (k > kmax) kmax = k;
            agree += argmax(lg + (size_t) t * V, V) == argmax(want + (size_t) t * V, V);
        }
        printf("prompt %d (%d tokens): mean KL %.3g, max KL %.3g, top token %d of %d\n", p, n, ksum / n, kmax, agree, n);
        CHECK(kmax < 1e-4 && agree == n, "gate NB (prompt %d)", p);
        free(lg);
    }
    st_close_file(&g);
    ml5_ref_close(r);
}

int main(void) {
    mxfp4_rows();
    tiny();
    const char *dir = getenv("ML5_DIR"), *golden = getenv("ML5_GOLDEN");
    if (dir && *dir && golden && *golden) real(dir, golden);
    else printf("ML5_DIR and ML5_GOLDEN not both set: the real model's checks skipped\n");
    if (fails) { printf("%d failures\n", fails); return 1; }
    printf("test_ml5_ref: ok\n");
    return 0;
}
