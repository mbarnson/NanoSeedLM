// tests/test_ml5_engine.c - the Mistral Large 5 GPU engine (engine/ml5_eng.h) against tools/ml5_golden.py (plan
// nemochonk-nano, gate NE): the tiny model's 24 tokens in forwards of 4 rows (its indexer selects past 6 keys), a prompt
// then single tokens, and with ML5_DIR and ML5_GOLDEN the real model's prompts (gate NE mean KL and top tokens, with
// a top-token change allowed only at a reference near tie).  Exit 77 without a GPU.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "format.h"
#include "ml5_eng.h"

static int fails = 0;
static double all_kl = 0;
static int all_rows = 0;
#define CHECK(c, ...) do { if (!(c)) { ++fails; printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

static const StEntry* entry(const StFile* f, const char* name, const char* dtype) {
    const StEntry* e = st_find(f, name);
    return e && !strcmp(e->dtype, dtype) ? e : NULL;
}
static double kl(const float* p, const float* q, int V) {   // KL(softmax p || softmax q)
    double mp = -INFINITY, mq = -INFINITY, zp = 0, zq = 0, k = 0;
    for (int v = 0; v < V; ++v) { if (p[v] > mp) mp = p[v]; if (q[v] > mq) mq = q[v]; }
    for (int v = 0; v < V; ++v) { zp += exp(p[v] - mp); zq += exp(q[v] - mq); }
    for (int v = 0; v < V; ++v) { const double lp = p[v] - mp - log(zp), lq = q[v] - mq - log(zq); k += exp(lp) * (lp - lq); }
    return k;
}
static int argmax(const float* l, int V) { int b = 0; for (int v = 1; v < V; ++v) if (l[v] > l[b]) b = v; return b; }
static int near_tie(const float* l, int V) {   // the reference's top two logits are closer than gate NE's 0.01
    float a = -INFINITY, b = -INFINITY;
    for (int v = 0; v < V; ++v) { if (l[v] > a) { b = a; a = l[v]; } else if (l[v] > b) b = l[v]; }
    return (double) a - (double) b < 0.01;
}

// logits of n rows against want: the largest difference, the KL, the rows with the same top token
static void compare(const char* what, const float* got, const float* want, int n, int V, double tol_diff, double tol_kl,
                    int mean_kl, int tie_ok) {
    double worst = 0, kmax = 0, ksum = 0;
    int agree = 0, allowed = 0;
    for (int t = 0; t < n; ++t) {
        for (int v = 0; v < V; ++v) worst = fmax(worst, fabs((double) got[(size_t) t * V + v] - want[(size_t) t * V + v]));
        const double kt = kl(want + (size_t) t * V, got + (size_t) t * V, V);
        kmax = fmax(kmax, kt);
        ksum += kt;
        if (argmax(got + (size_t) t * V, V) == argmax(want + (size_t) t * V, V)) ++agree;
        else if (tie_ok && near_tie(want + (size_t) t * V, V)) ++allowed;
    }
    printf("%s: %d rows, largest logit difference %.3g, mean KL %.3g, largest KL %.3g, top token %d of %d\n", what, n, worst,
           ksum / n, kmax, agree, n);
    for (int t = 0; t < n; ++t) {   // only a top-token change needs a row line
        const int ga = argmax(got + (size_t) t * V, V), wa = argmax(want + (size_t) t * V, V);
        if (ga != wa) printf("  row %d: top got %d want %d, near tie %d, KL %.3g\n", t, ga, wa,
                             near_tie(want + (size_t) t * V, V), kl(want + (size_t) t * V, got + (size_t) t * V, V));
    }
    if (worst > tol_diff && tol_diff > 0)
        for (int t = 0; t < n; ++t) {   // the rows that differ locate a bug (a block, the indexer's rows past its top k)
            double w = 0;
            for (int v = 0; v < V; ++v) w = fmax(w, fabs((double) got[(size_t) t * V + v] - want[(size_t) t * V + v]));
            if (w > tol_diff) printf("  row %d: largest difference %.3g\n", t, w);
        }
    const double k = mean_kl ? ksum / n : kmax;
    if (mean_kl) { all_kl += ksum; all_rows += n; }
    CHECK((tol_diff <= 0 || worst <= tol_diff) && k <= tol_kl && agree + allowed == n, "%s differs", what);
}

static void tiny(void) {
    char err[256] = "";
    M5EOpts o = {64, 4, "out/res", 0};
    M5Eng* e = m5e_open("tests/data/ml5_tiny", &o, err, sizeof err);
    if (!e) { CHECK(0, "open: %s", err); return; }
    StFile g;
    CHECK(st_open_file(&g, "tests/data/ml5_tiny_golden.safetensors", err, sizeof err) == 0, "golden: %s", err);
    const StEntry *ei = entry(&g, "ids", "I32"), *el = entry(&g, "logits", "F32"), *ek = entry(&g, "logits_kv_bf16", "F32");
    if (!ei || !el || !ek) { CHECK(0, "golden entries"); m5e_close(e); return; }
    const int n = (int) ei->shape[0], V = m5e_cfg(e)->vocab;
    const int32_t* ids = (const int32_t*) st_data(&g, ei);
    const float* want = (const float*) st_data(&g, el);
    float* lg = (float*) malloc(sizeof(float) * (size_t) n * V);
    CHECK(m5e_forward(e, ids, n, lg) == 0, "forward: %s", m5e_error(e));
    // the engine's KV cache is BF16: against the golden with BF16 keys and values tightly, against the f32 golden by KL
    compare("tiny, forwards of 4 rows, against the BF16-cache golden", lg, (const float*) st_data(&g, ek), n, V, 1e-3, 1e-8, 0, 0);
    compare("tiny, forwards of 4 rows, against the f32 golden", lg, want, n, V, 0, 1e-3, 0, 0);
    m5e_reset(e);   // a prompt of 10, then one token at a time: the same logits
    float* one = (float*) malloc(sizeof(float) * (size_t) V);
    CHECK(m5e_forward(e, ids, 10, NULL) == 0, "prompt: %s", m5e_error(e));
    double worst = 0;
    for (int t = 10; t < n; ++t) {
        CHECK(m5e_forward(e, ids + t, 1, one) == 0, "token %d: %s", t, m5e_error(e));
        for (int v = 0; v < V; ++v) worst = fmax(worst, fabs((double) one[v] - lg[(size_t) t * V + v]));
    }
    printf("tiny, prompt then single tokens: largest difference to the forwards of 4 rows %.3g\n", worst);
    CHECK(worst < 1e-4, "single tokens differ");
    CHECK(m5e_pos(e) == n, "position %d", m5e_pos(e));
    free(one);
    free(lg);
    st_close_file(&g);
    m5e_close(e);
}

static void cache_snapshot(void) {
    char err[256] = "";
    M5EOpts o = {1024, 4, "out/res", 0};
    M5Eng* e = m5e_open("tests/data/ml5_tiny", &o, err, sizeof err);
    if (!e) { CHECK(0, "cache open: %s", err); return; }
    const int V = m5e_cfg(e)->vocab, n = M5E_CACHE_BLOCK;
    int32_t ids[M5E_CACHE_BLOCK];
    float* a = (float*) malloc(sizeof(float) * (size_t) V);
    float* b = (float*) malloc(sizeof(float) * (size_t) V);
    CHECK(a && b, "cache logits memory");
    for (int i = 0; i < n; ++i) ids[i] = i * 17 % V;
    CHECK(m5e_forward(e, ids, n, NULL) == 0, "cache prefill: %s", m5e_error(e));
    CHECK(m5e_forward(e, ids, 1, a) == 0, "cache first token: %s", m5e_error(e));
    const int64_t per = m5e_kv_bytes(e);
    CHECK(per > 0, "cache block bytes %lld", (long long) per);
    uint8_t* buf = (uint8_t*) malloc((size_t) per * M5E_CACHE_BLOCK);
    CHECK(buf && m5e_kv_read(e, 0, n, buf) == 0, "KV block read");
    m5e_reset(e);
    CHECK(m5e_pos(e) == 0, "cache reset position");
    CHECK(m5e_kv_write(e, ids, 0, n, buf) == 0, "KV block write");
    CHECK(m5e_pos(e) == n, "cache restored position %d", m5e_pos(e));
    CHECK(m5e_forward(e, ids, 1, b) == 0, "cache restored token: %s", m5e_error(e));
    CHECK(!memcmp(a, b, sizeof(float) * (size_t) V), "cache restore changes logits");
    printf("ML5 cache snapshot: a 256-token block restores the next-token logits\n");
    free(buf);
    free(a);
    free(b);
    m5e_close(e);
}

static void real(const char* dir, const char* golden) {
    char err[256] = "";
    M5EOpts o = {4096, 0, "out/res", 0};
    M5Eng* e = m5e_open(dir, &o, err, sizeof err);
    if (!e) { CHECK(0, "open %s: %s", dir, err); return; }
    StFile g;
    if (st_open_file(&g, golden, err, sizeof err)) { CHECK(0, "%s: %s", golden, err); m5e_close(e); return; }
    const int V = m5e_cfg(e)->vocab;
    for (int p = 0;; ++p) {
        char ki[32], kl_[32];
        snprintf(ki, sizeof ki, "ids%d", p);
        snprintf(kl_, sizeof kl_, "logits%d", p);
        const StEntry *ei = entry(&g, ki, "I32"), *el = entry(&g, kl_, "F32");
        if (!ei || !el) break;
        const int n = (int) ei->shape[0];
        float* lg = (float*) malloc(sizeof(float) * (size_t) n * V);
        m5e_reset(e);
        CHECK(m5e_forward(e, (const int32_t*) st_data(&g, ei), n, lg) == 0, "forward: %s", m5e_error(e));
        char what[64];
        snprintf(what, sizeof what, "real, prompt %d", p);
        // gate NE: mean KL below 1e-3 on the prompts; a top-token change is allowed only at a near tie (gap < 0.01)
        compare(what, lg, (const float*) st_data(&g, el), n, V, 0, 1e-3, 1, 1);
        free(lg);
    }
    st_close_file(&g);
    m5e_close(e);
}

int main(void) {
    tiny();
    cache_snapshot();
    const char *dir = getenv("ML5_DIR"), *golden = getenv("ML5_GOLDEN");
    if (dir && *dir && golden && *golden) real(dir, golden);
    else printf("ML5_DIR and ML5_GOLDEN not both set: the real model's checks skipped\n");
    if (all_rows) {
        printf("real, all prompts: %d rows, mean KL %.3g\n", all_rows, all_kl / all_rows);
        CHECK(all_kl / all_rows < 1e-3, "gate NE mean KL");
    }
    if (fails) { printf("%d failures\n", fails); return 1; }
    printf("test_ml5_engine: ok\n");
    return 0;
}
