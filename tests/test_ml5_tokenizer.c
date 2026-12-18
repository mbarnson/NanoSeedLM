// tests/test_ml5_tokenizer.c - harness/tokenizer.c's tekken.json reader against mistral-common's Tekkenizer:
// every text in tests/data/ml5_tokenizer_golden.json gives the same ids, and decodes back to the text.
//   test_ml5_tokenizer [ML5_DIR]      (or ML5_DIR=DIR; skipped without a tekken.json)
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "json.h"
#include "tokenizer.h"

typedef struct { Tok* t; const Json* g; int first, bad; } Conc;
static void* conc_run(void* p) {   // every case three times, starting at a different case in each thread
    Conc* c = (Conc*) p;
    int32_t* ids = (int32_t*) malloc(sizeof(int32_t) * 65536);
    for (int k = 0; k < 3 * c->g->n; ++k) {
        const Json* cs = c->g->v[(c->first + k) % c->g->n];
        const Json* want = json_get(cs, "ids");
        const int n = tok_encode(c->t, json_gets(cs, "text"), 0, ids, 65536);
        int same = n == want->n;
        for (int i = 0; same && i < n; ++i) same = ids[i] == (int32_t) want->v[i]->i;
        c->bad += !same;
    }
    free(ids);
    return NULL;
}

int main(int argc, char** argv) {
    const char* dir = argc > 1 ? argv[1] : getenv("ML5_DIR");
    if (!dir) { printf("SKIP: no model folder (ML5_DIR)\n"); return 77; }
    char err[512] = "";
    Tok* t = tok_open_model(dir, err, sizeof err);
    if (!t) { printf("SKIP: %s\n", err); return 77; }
    FILE* f = fopen("tests/data/ml5_tokenizer_golden.json", "rb");
    if (!f) { printf("FAIL: tests/data/ml5_tokenizer_golden.json missing\n"); return 1; }
    fseek(f, 0, SEEK_END);
    const long len = ftell(f);
    fseek(f, 0, SEEK_SET);
    char* js = (char*) malloc((size_t) len + 1);
    const size_t got = fread(js, 1, (size_t) len, f);
    fclose(f);
    js[got] = 0;
    Json* g = json_parse(js, got, err, sizeof err);
    if (!g || g->t != J_ARR) { printf("FAIL: golden: %s\n", err); return 1; }
    int fails = 0;
    int32_t* ids = (int32_t*) malloc(sizeof(int32_t) * 65536);
    for (int c = 0; c < g->n; ++c) {
        const char* text = json_gets(g->v[c], "text");
        const Json* want = json_get(g->v[c], "ids");
        const int n = tok_encode(t, text, 0, ids, 65536);
        int same = n == want->n;
        for (int i = 0; same && i < n; ++i) same = ids[i] == (int32_t) want->v[i]->i;
        if (!same) {
            ++fails;
            printf("FAIL case %d (%d ids, want %d): \"%.60s\"\n  got ", c, n, want->n, text);
            for (int i = 0; i < n && i < 24; ++i) printf("%d ", ids[i]);
            printf("\n  want ");
            for (int i = 0; i < want->n && i < 24; ++i) printf("%lld ", (long long) want->v[i]->i);
            printf("\n");
        }
        int valid = 0;
        char* back = tok_decode(t, ids, n < 0 ? 0 : n, &valid);
        if (strcmp(back, text)) { ++fails; printf("FAIL case %d: decode differs: \"%.60s\"\n", c, back); }
        free(back);
    }
    {
        enum { NT = 4 };
        Conc cc[NT];
        pthread_t th[NT];
        for (int i = 0; i < NT; ++i) { cc[i] = (Conc) {t, g, i, 0}; pthread_create(&th[i], NULL, conc_run, &cc[i]); }
        int bad = 0;
        for (int i = 0; i < NT; ++i) { pthread_join(th[i], NULL); bad += cc[i].bad; }
        printf("ml5 tokenizer: %d threads x %d cases x 3 rounds: %d mismatches\n", NT, g->n, bad);
        if (bad) ++fails;
    }
    printf("ml5 tokenizer: %d cases: %s\n", g->n, fails ? "FAIL" : "PASS");
    json_free(g); free(js); free(ids); tok_close(t);
    return fails != 0;
}
