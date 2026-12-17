// tests/test_ml5_greedy.c - gate NE's greedy check on the Metal engine: 128 greedy tokens of two prompts against
// tests/data/ml5_greedy_golden.json (tools/ml5_golden.py greedy --kv-bf16).  A changed token is allowed only after a
// near tie (the top two logits below 0.01 apart) in this run's logits.  Exit 77 without ML5_DIR.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "json.h"
#include "ml5_eng.h"

static int argmax(const float* l, int V) { int b = 0; for (int v = 1; v < V; ++v) if (l[v] > l[b]) b = v; return b; }
static double top_gap(const float* l, int V) {
    float a = -INFINITY, b = -INFINITY;
    for (int v = 0; v < V; ++v) { if (l[v] > a) { b = a; a = l[v]; } else if (l[v] > b) b = l[v]; }
    return (double) a - (double) b;
}

int main(int argc, char** argv) {
    const char* dir = argc > 1 ? argv[1] : getenv("ML5_DIR");
    if (!dir) { printf("SKIP: no model folder (ML5_DIR)\n"); return 77; }
    char err[512] = "";
    M5EOpts o = {4096, 0, "out/res", 0};
    M5Eng* e = m5e_open(dir, &o, err, sizeof err);
    if (!e) { printf("FAIL: open: %s\n", err); return 1; }
    FILE* f = fopen("tests/data/ml5_greedy_golden.json", "rb");
    if (!f) { printf("FAIL: tests/data/ml5_greedy_golden.json missing\n"); return 1; }
    fseek(f, 0, SEEK_END);
    const long len = ftell(f);
    fseek(f, 0, SEEK_SET);
    char* js = (char*) malloc((size_t) len + 1);
    const size_t got = fread(js, 1, (size_t) len, f);
    fclose(f);
    js[got] = 0;
    Json* g = json_parse(js, got, err, sizeof err);
    free(js);
    if (!g || g->t != J_ARR) { printf("FAIL: golden: %s\n", err); return 1; }
    const int V = m5e_cfg(e)->vocab;
    float* lg = (float*) malloc(sizeof(float) * (size_t) V);
    int fails = 0;
    for (int c = 0; c < g->n; ++c) {
        const Json* ids = json_get(g->v[c], "ids");
        const Json* want = json_get(g->v[c], "greedy");
        const int n = ids->n, k = want->n;
        int32_t* p = (int32_t*) malloc(sizeof(int32_t) * (size_t) n);
        for (int i = 0; i < n; ++i) p[i] = (int32_t) ids->v[i]->i;
        m5e_reset(e);
        int bad = 0, allowed = 0, matched = 0;
        if (m5e_forward(e, p, n - 1, NULL) || m5e_forward(e, p + n - 1, 1, lg)) bad = 1;
        for (int i = 0; i < k && !bad; ++i) {
            const int t = argmax(lg, V), w = (int) want->v[i]->i;
            if (t != w) {
                if (top_gap(lg, V) < 0.01) { allowed = 1; break; }
                printf("FAIL %s at token %d: got %d want %d, top gap %.3g\n", json_gets(g->v[c], "name"), i, t, w, top_gap(lg, V));
                bad = 1;
                break;
            }
            ++matched;
            if (w == 2) break;   // end of sequence
            if (i + 1 < k) {
                const int32_t ww = (int32_t) w;
                if (m5e_forward(e, &ww, 1, lg)) bad = 1;
            }
        }
        printf("greedy, %s: %d of %d tokens matched%s%s\n", json_gets(g->v[c], "name"), matched, k,
               allowed ? ", then a near tie" : "", bad ? " FAIL" : "");
        if (bad) ++fails;
        free(p);
    }
    if (fails) printf("test_ml5_greedy: FAIL: %d of %d prompts\n", fails, g->n);
    else printf("test_ml5_greedy: %d prompts: PASS\n", g->n);
    free(lg); json_free(g); m5e_close(e);
    return fails != 0;
}
