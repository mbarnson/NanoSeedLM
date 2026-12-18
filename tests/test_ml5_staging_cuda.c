// tests/test_ml5_staging_cuda.c - compare serial and parallel host copies, including cold starts,
// partial batches, reuse, and a cache invalidation followed by another forward.
#define _DEFAULT_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <cuda_runtime_api.h>

#include "json.h"
#include "ml5_eng.h"
#include "platform.h"
#include "sha256.h"

static void threads(const char* n) {
#ifdef _WIN32
    _putenv_s("ML5_STAGE_THREADS", n);
#else
    setenv("ML5_STAGE_THREADS", n, 1);
#endif
}

// Optional real-model replay. Use the first greedy fixture so every thread count sees the same
// cache accesses. Time only the forward passes and hash all logits after the timer stops.
static int bench(void) {
    enum { N = 40 };
    const char* dir = getenv("ML5_DIR");
    if (!dir || !*dir) { fprintf(stderr, "--bench requires ML5_DIR\n"); return 1; }
    char err[256] = "";
    size_t len;
    char* js = plat_slurp("tests/data/ml5_greedy_golden.json", &len);
    Json* fixture = js ? json_parse(js, len, err, sizeof err) : NULL;
    free(js);
    Json* first = fixture && fixture->t == J_ARR && fixture->n ? fixture->v[0] : NULL;
    Json *prompt = json_get(first, "ids"), *tokens = json_get(first, "greedy");
    if (!prompt || prompt->t != J_ARR || prompt->n < 2 || !tokens || tokens->t != J_ARR || tokens->n < N - 1) {
        fprintf(stderr, "cannot read greedy fixture: %s\n", err);
        json_free(fixture);
        return 1;
    }
    int n = prompt->n - 1;
    int32_t* ids = malloc(sizeof(*ids) * (n + N));
    if (!ids) { json_free(fixture); return 1; }
    for (int i = 0; i <= n; ++i) ids[i] = (int32_t) prompt->v[i]->i;
    for (int i = 1; i < N; ++i) ids[n + i] = (int32_t) tokens->v[i - 1]->i;
    json_free(fixture);

    M5EOpts opts = {4096, 0, NULL, 0};
    M5Eng* e = m5e_open(dir, &opts, err, sizeof err);
    if (!e) { fprintf(stderr, "open: %s\n", err); free(ids); return 1; }
    const int V = m5e_cfg(e)->vocab;
    size_t bytes = sizeof(float) * (size_t) N * V;
    float* logits = malloc(bytes);
    int bad = !logits;
    char digest[2][65];
    for (int pass = 0; pass < 2 && !bad; ++pass) {
        m5e_reset(e);
        double cpu = self_cpu_s(), start = now_s();
        if (m5e_forward(e, ids, n, NULL)) { bad = 1; break; }
        double pre = now_s();
        for (int i = 0; i < N; ++i)
            if (m5e_forward(e, ids + n + i, 1, logits + (size_t) i * V)) { bad = 1; break; }
        double end = now_s(), cores = (self_cpu_s() - cpu) / (end - start);
        if (bad) break;
        Sha256 sha;
        uint8_t hash[32];
        sha256_init(&sha);
        sha256_update(&sha, logits, bytes);
        sha256_final(&sha, hash);
        sha256_hex(hash, digest[pass]);
        printf("%s: prefill %d in %.3f s, decode %d at %.2f tok/s, %.2f CPU cores, logits %s\n",
               pass ? "repeat" : "first", n, pre - start, N, N / (end - pre), cores, digest[pass]);
    }
    if (bad) fprintf(stderr, "replay failed: %s\n", m5e_error(e));
    else if (strcmp(digest[0], digest[1])) { fprintf(stderr, "repeat differed\n"); bad = 1; }
    free(logits);
    free(ids);
    m5e_close(e);
    return bad;
}

int main(int argc, char** argv) {
    plat_init(&argc, &argv);
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    if (argc == 2 && !strcmp(argv[1], "--bench")) return bench();
    if (argc != 1) return 2;
    const char* dir = "tests/data/ml5_tiny";
    char err[256] = "";
    M5EOpts opts = {32, 8, NULL, 0};
    threads("5");
    M5Eng* e = m5e_open(dir, &opts, err, sizeof err);
    if (e || !strstr(err, "ML5_STAGE_THREADS")) {
        m5e_close(e);
        fprintf(stderr, "out-of-range ML5_STAGE_THREADS did not report an error\n");
        return 1;
    }

    enum { N = 23, V = 256 };
    int32_t ids[N];
    for (int i = 0; i < N; ++i) ids[i] = (i * 79 + 17) % V;
    float serial[N * V], got[N * V];
    const char* counts[] = {"1", "2", "3", "4"};
    for (int i = 0; i < 4; ++i) {
        threads(counts[i]);
        e = m5e_open(dir, &opts, err, sizeof err);
        if (!e) { fprintf(stderr, "open: %s\n", err); return 1; }
        int bad = m5e_cfg(e)->vocab != V;
        for (int pass = 0; !bad && pass < 6; ++pass) {
            if (pass > 1) {
                const int32_t invalid = -1;
                if (!m5e_forward(e, &invalid, 1, NULL)) bad = 1;
            }
            m5e_reset(e);
            int chunk = pass % 3 + 1;
            if (m5e_forward(e, ids, chunk, got) ||
                m5e_forward(e, ids + chunk, N - chunk, got + chunk * V)) bad = 1;
            if (bad) break;
            if (!i && !pass) memcpy(serial, got, sizeof got);
            else bad = memcmp(serial, got, sizeof got) != 0;
        }
        if (bad) fprintf(stderr, "ML5_STAGE_THREADS=%s: staging parity failed (%s)\n", counts[i], m5e_error(e));
        m5e_close(e);
        if (bad) return 1;
    }
    puts("ML5 CUDA staging: identical logits with 1 to 4 threads");
    return 0;
}
