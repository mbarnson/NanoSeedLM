// Verify tentative forwards, rejection at every row, stop handling and deterministic sampling.
#define _DEFAULT_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "engine_api.h"
#include "ml5_eng.h"
#include "qwen4_ext.h"
#include "sample.h"
#include "ml5_policy.h"
#include "platform.h"
#include "sha256.h"
#include "tokenizer.h"

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "line %d: %s\n", __LINE__, #x); exit(1); } } while (0)
static const char* tiny = "tests/data/ml5_tiny";

static void adaptive_test(void) {
    M5Policy policy = {0};
    // A correct guess earns a token at half the cost of another target step.
    // Change the number of predictable tokens, including a stretch of complete misses.
    const int matches[] = {3, 0, 1, 2, 3};
    for (int i = 0; i < 5; ++i) {
        int best = matches[i], count = 0;
        for (int t = 0; t < 512; ++t) {
            int k = m5_depth(&policy);
            CHECK(k >= 0 && k <= 3);
            if (t >= 384 && k == best) ++count;
            m5_observe(&policy, k, k < best ? k : best, .010 + .005*k);
        }
        CHECK(count >= 115);
    }
}

static void rollbacks(void) {
    M5EOpts opts = {64, 8, NULL, 3};
    char err[256];
    M5Eng* m = m5e_open(tiny, &opts, err, sizeof err);
    opts.mtp = 0;
    M5Eng* base = m5e_open(tiny, &opts, err, sizeof err);
    CHECK(m && base && m5e_drafts(m) == 3 && !m5e_drafts(base));
    int32_t ids[23], batch[4], again[4];
    float got[4*256], want[4*256];
    for (int i = 0; i < 23; ++i) ids[i] = i * 17 % 256;
    for (int keep = 1; keep <= 4; ++keep) {
        m5e_reset(m); m5e_reset(base);
        CHECK(!m5e_forward(m, ids, 23, NULL) && !m5e_forward(base, ids, 23, NULL));
        CHECK(!m5e_verify(m, 7, 3, batch, got));
        // PyTorch, BF16 KV, using the fixture's final normalized target states.
        const int32_t reference[4] = {7, 200, 190, 183};
        CHECK(!memcmp(batch, reference, sizeof reference));
        for (int i = 0; i < 4; ++i) CHECK(!m5e_forward(base, batch+i, 1, want+i*256));
        CHECK(!memcmp(got, want, sizeof got));
        CHECK(!m5e_commit(m, keep) && m5e_pos(m) == 23+keep);
        CHECK(!m5e_verify(m, 54, 3, again, got));
        CHECK(!m5e_commit(m, 1));
        m5e_reset(m);
        CHECK(!m5e_forward(m, ids, 23, NULL) && !m5e_forward(m, batch, keep, NULL));
        CHECK(!m5e_verify(m, 54, 3, batch, want));
        CHECK(!memcmp(again, batch, sizeof batch) && !memcmp(got, want, sizeof got));
        CHECK(!m5e_commit(m, 4));
    }
    m5e_close(base); m5e_close(m);
}

typedef struct { Sampler sampler; int left; } Picker;
static int32_t pick(void* ctx, const float* l, int v, int32_t draft, const EngDraftQ* q) {
    Picker* p = ctx;
    if (p->left-- <= 0) return -1;
    return sample_pick(&p->sampler, l, v, draft, q);
}

static void api_test(const char* setting, int max, int32_t* expected) {
    char err[256] = "";
    EngOpts opts = {0};
    opts.model_dir = tiny;
    opts.kv_tokens = 64;
    opts.ml5_mtp = setting;
    Eng* e = eng_open(&opts, err, sizeof err);
    CHECK(e && eng_draft_limit(e) == max);
    if (!setting) CHECK(strstr(eng_describe(e), "adaptive up to 3"));
    int32_t prompt[] = {1, 25, 9, 120, 5, 3, 34}, out[64];
    for (int sample = 0; sample < 2; ++sample) {
        Picker pk = {{sample, 1, .005, 0, 0, 123}, 48};
        EngStats stats = {0};
        CHECK(!eng_prefill(e, 0, prompt, 7));
        CHECK(eng_generate_pick(e, 0, 55, pick, &pk, out, &stats) == 48);
        CHECK(eng_len(e, 0) == 55 && stats.tokens == 48 && stats.accepted <= stats.proposals);
        CHECK(max ? stats.proposals > 0 : stats.proposals == 0);
        if (!max) memcpy(expected+48*sample, out, 48*sizeof(*out));
        else CHECK(!memcmp(expected+48*sample, out, 48*sizeof(*out)));
        CHECK(!eng_rewind(e, 0, 7));
        if (sample) {
            pk = (Picker) {{1, 1, .005, 0, 0, 123}, 48};
            int n = 0;
            while (pk.left >= 0) {
                EngStats step = {0};
                int got = eng_generate_chunk(e, 0, 4, pick, &pk, out+n, &step);
                CHECK(got >= 0 && got <= max+1 && step.forwards == 1 && (got || pk.left == -1));
                n += got;
            }
            CHECK(n == 48 && !memcmp(expected+48, out, 48*sizeof(*out)));
        } else {
            EngStats plain = {0};
            CHECK(!eng_generate(e, (int[]){0}, 1, 57, ENG_MODE_AR, out, &plain));
            CHECK(!plain.proposals && eng_len(e, 0) == 64 && !memcmp(expected, out, 48*sizeof(*out)));
        }
    }
    eng_close(e);
}

// Optional long greedy run through the same streaming interface as the server.
// Run from a fixed source checkout so the input IDs agree across builds.
static void digest(const int32_t* ids, int n, char hex[65]) {
    Sha256 s;
    uint8_t hash[32];
    sha256_init(&s);
    sha256_update(&s, ids, sizeof(*ids) * (size_t) n);
    sha256_final(&s, hash);
    sha256_hex(hash, hex);
}

static void source_prompt(Tok* tok, int32_t* ids, int n) {
    const char* question = "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]Review these excerpts from the CUDA inference engine for a 16 GiB RTX 4080."
        " Write an engineering note identifying the two most likely decode bottlenecks, citing the relevant functions."
        " For each, suggest one experiment, a risk to correctness and a way to test it."
        " Conclude with a prioritized plan for optimizing this engine. The excerpts may end mid-function.\n\n";
    int count = tok_encode_chat(tok, question, 0, ids, 65536);
    CHECK(count > 0);
    const char* paths[] = {"engine/ml5_cuda.c", "engine/kernels_ml5.cu", "engine/ml5_api.c", "engine/kernels_moe.cu"};
    for (int i = 0; i < 4 && count < n; ++i) {
        char* text = plat_slurp(paths[i], NULL);
        CHECK(text);
        int k = tok_encode(tok, text, 0, ids+count, 65536-count);
        free(text);
        CHECK(k > 0);
        count += k;
    }
    CHECK(count >= n && tok_encode_chat(tok, "[/INST]", 0, ids+n-1, 4) == 1);
}

static int32_t greedy(void* ctx, const float* row, int v, int32_t draft, const EngDraftQ* q) {
    (void) draft; (void) q;
    int id = 0;
    for (int i = 1; i < v; ++i) if (row[i] > row[id]) id = i;
    if (id == 2) { *(int*) ctx = 1; return -1; }
    return id;
}

static void bench(int argc, char** argv) {
    const char* dir = getenv("ML5_DIR");
    CHECK(dir && *dir);
    char err[256] = "";
    Tok* tok = tok_open_model(dir, err, sizeof err);
    CHECK(tok);
    EngOpts opts = {0};
    opts.model_dir = dir;
    opts.kv_tokens = 32768;
    Eng* e = eng_open(&opts, err, sizeof err);
    if (!e) fprintf(stderr, "%s\n", err);
    CHECK(e);
    puts(eng_describe(e));
    int32_t *ids = malloc(65536*sizeof(*ids)), *out = malloc(16384*sizeof(*out));
    CHECK(ids && out);
    for (int a = 2; a < argc; ++a) {
        int n = atoi(argv[a]);
        CHECK(n == 4096 || n == 8192 || n == 16384);
        source_prompt(tok, ids, n);
        char hex[65];
        digest(ids, n, hex);
        printf("prompt n=%d sha256=%s\n", n, hex);
        double start = now_s();
        CHECK(!eng_prefill(e, 0, ids, n));
        printf("prefill %.3fs\n", now_s()-start);
        int t = 0, stop = 0, last = 0, depths[4] = {0};
        EngStats st = {0};
        double cpu = self_cpu_s();
        start = now_s();
        while (t < n) {
            int left = n-t;
            int64_t prev = st.proposals;
            int got = eng_generate_chunk(e, 0, left < 4 ? left : 4, greedy, &stop, out+t, &st);
            CHECK(got >= 0 && got <= left && st.proposals-prev >= 0 && st.proposals-prev <= 3);
            ++depths[st.proposals-prev];
            t += got;
            if (stop) break;
            CHECK(got);
            if (t-last >= 256) {
                printf("progress n=%d t=%d speed=%.2f\n", n, t, t/(now_s()-start));
                last = t;
            }
        }
        double elapsed = now_s()-start;
        double cores = (self_cpu_s()-cpu)/elapsed;
        CHECK(eng_len(e, 0) == n+t && st.tokens == t);
        digest(out, t, hex);
        printf("result n=%d max_tokens=%d output=%d %.3fs %.3f t/s cpu=%.2f accepted=%lld/%lld sha256=%s\n",
               n, n, t, elapsed, t/elapsed, cores, (long long) st.accepted, (long long) st.proposals, hex);
        printf("depths %d %d %d %d\n", depths[0], depths[1], depths[2], depths[3]);
    }
    free(ids); free(out);
    eng_close(e);
    tok_close(tok);
}

int main(int argc, char** argv) {
    plat_init(&argc, &argv);
    setvbuf(stdout, NULL, _IONBF, 0);
    adaptive_test();
    if (argc > 2 && !strcmp(argv[1], "--bench")) { bench(argc, argv); return 0; }
    CHECK(argc == 1);
    char err[256] = "";
    EngOpts opts = {0};
    opts.model_dir = tiny;
    opts.kv_tokens = 64;
#ifdef _WIN32
    _putenv_s("ML5_MTP", "4");
#else
    setenv("ML5_MTP", "4", 1);
#endif
    Eng* e = eng_open(&opts, err, sizeof err);
    CHECK(!e && strstr(err, "ML5_MTP"));
    rollbacks();
    int32_t expected[96];
    api_test("off", 0, expected);   // CLI overrides an invalid environment setting
    api_test("auto", 3, expected);
    api_test("on", 3, expected);
    api_test("1", 1, expected);
    api_test("2", 2, expected);
    api_test("3", 3, expected);
#ifdef _WIN32
    _putenv_s("ML5_MTP", "");
#else
    unsetenv("ML5_MTP");
#endif
    api_test(NULL, 3, expected);
    puts("ML5 MTP: adaptive depth, all commit lengths, rewind, stop, greedy and seeded sampling passed");
    return 0;
}
