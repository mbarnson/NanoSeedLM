// tests/test_ml5_cfg.c - the Mistral Large 5 params.json reader (nslm/ml5_cfg.h): the tiny model, the real snapshot
// when ML5_DIR names it, and the refusal of each feature the engines do not implement.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ml5_cfg.h"

static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { ++fails; printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

static char* slurp(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    const long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char* s = (char*) malloc((size_t) n + 1);
    s[fread(s, 1, (size_t) n, f)] = 0;
    fclose(f);
    return s;
}

static void kinds(const Ml5Cfg* c, char* out) {   // "M-", "*E", "M." for each block
    for (int b = 0; b < c->n_blocks; ++b) { out[2 * b] = c->mixer[b]; out[2 * b + 1] = c->ffn[b] ? c->ffn[b] : '.'; }
    out[2 * c->n_blocks] = 0;
}

// The tiny params.json with `from` replaced by `to`: the parse must fail with an error that names `what`.
static void refuses(const char* base, const char* from, const char* to, const char* what) {
    const char* at = strstr(base, from);
    CHECK(at, "fixture: no %s", from);
    if (!at) return;
    char* s = (char*) malloc(strlen(base) + strlen(to) + 1);
    memcpy(s, base, (size_t) (at - base));
    strcpy(s + (at - base), to);
    strcat(s, at + strlen(from));
    Ml5Cfg c;
    char err[256] = "";
    CHECK(ml5_cfg_parse(&c, s, err, sizeof err) != 0, "accepted %s", to);
    CHECK(strstr(err, what), "error for %s: '%s' does not name %s", to, err, what);
    free(s);
}

int main(void) {
    Ml5Cfg c;
    char err[256] = "", k[2 * ML5_MAX_BLOCKS + 1];
    CHECK(ml5_cfg_load(&c, "tests/data/ml5_tiny", err, sizeof err) == 0, "tiny: %s", err);
    CHECK(c.mtp_depth == 3, "tiny MTP");
    CHECK(c.d == 64 && c.vocab == 256 && c.n_sub == 11 && c.n_blocks == 6, "tiny geometry %d %d %d %d", c.d, c.vocab, c.n_sub, c.n_blocks);
    kinds(&c, k);
    CHECK(!strcmp(k, "M-M.*EME*EM-"), "tiny blocks %s", k);
    CHECK(c.sub_mix[2] == 3 && c.sub_ffn[2] == 4 && c.sub_mix[1] == 2 && c.sub_ffn[1] == -1 && c.sub_ffn[5] == 10, "tiny sublayers");
    CHECK(c.n_head == 4 && c.n_kv == 1 && c.head_dim == 16 && c.ff_dense == 96, "tiny attention");
    CHECK(c.g_heads == 2 && c.g_dk == 16 && c.g_dv == 8 && c.g_conv == 4 && c.g_hh == 3, "tiny GDP");
    CHECK(c.n_exp == 8 && c.top_k == 3 && c.latent == 32 && c.ff_exp == 64 && c.ff_shared == 64, "tiny MoE");
    CHECK(c.routed_scale == 3.16f && c.clamp == 2.0f && c.streams == 3 && c.max_forget == 0.1f && c.eps == 1e-5f, "tiny scalars");
    CHECK(c.ix_topk == 6 && c.ix_heads == 2 && c.ix_dim == 16 && c.ix_eps == 1e-6f, "tiny indexer");
    CHECK(c.bos == 1 && c.eos == 2, "tiny special tokens");
    CHECK(ml5_cfg_gdp_conv(&c) == 2 * 16 + 2 * 3 * 16 + 2 * 3 * 8, "conv channels %d", ml5_cfg_gdp_conv(&c));

    char* base = slurp("tests/data/ml5_tiny/params.json");
    CHECK(base, "tiny params.json");
    if (base) {
        refuses(base, "\"lower_bound\": null", "\"lower_bound\": -5.0", "lower_bound");
        refuses(base, "\"output_gate\": \"mamba2\"", "\"output_gate\": \"sigmoid\"", "output_gate");
        refuses(base, "\"renorm_strategy\": \"NORMALIZED_SIGMOID\"", "\"renorm_strategy\": \"SOFTMAX\"", "renorm_strategy");
        refuses(base, "\"router_bias_space\": \"score\"", "\"router_bias_space\": \"logit\"", "router_bias_space");
        refuses(base, "\"shortcut_moe_pos1\": true", "\"shortcut_moe_pos1\": false", "shortcut_moe_pos1");
        refuses(base, "\"ffn_type\": \"squared_relu\"", "\"ffn_type\": \"swiglu\"", "ffn_type");
        refuses(base, "\"nope\": \"nope\"", "\"nope\": \"rope\"", "nope");
        refuses(base, "off,off,off,full", "off,off,off,shared", "sharing");
        refuses(base, "\"hybrid_layer_pattern\": \"M-M*EME*EM-\"", "\"hybrid_layer_pattern\": \"M-M*EEME*EM\"", "hybrid_layer_pattern");
        refuses(base, "\"num_shared_experts\": 1", "\"num_shared_experts\": 2", "num_shared_experts");
        refuses(base, "\"num_residuals\": 3", "\"num_residuals\": 9", "num_residuals");
        refuses(base, "\"tied_embeddings\": false", "\"tied_embeddings\": true", "tied_embeddings");
        char* strategy = strstr(base, "megatron");
        CHECK(strategy, "tiny draft strategy");
        if (strategy) {
            *strategy = '?';
            CHECK(!ml5_cfg_parse(&c, base, err, sizeof err) && !c.mtp_depth, "unsupported head should leave the target usable");
        }
        free(base);
    }

    const char* dir = getenv("ML5_DIR");
    if (dir && *dir) {
        CHECK(ml5_cfg_load(&c, dir, err, sizeof err) == 0, "%s: %s", dir, err);
        CHECK(c.mtp_depth == 3, "real MTP");
        kinds(&c, k);
        int n[4] = {0};
        for (int b = 0; b < c.n_blocks; ++b)
            ++n[c.mixer[b] == '*' ? 0 : c.ffn[b] == 'E' ? 1 : c.ffn[b] == '-' ? 2 : 3];
        CHECK(c.n_blocks == 40 && c.n_sub == 72 && n[0] == 8 && n[1] == 20 && n[2] == 4 && n[3] == 8, "real blocks %s", k);
        CHECK(c.d == 3072 && c.vocab == 262144 && c.n_head == 16 && c.n_kv == 1 && c.head_dim == 256, "real geometry");
        CHECK(c.n_exp == 512 && c.top_k == 10 && c.latent == 768 && c.ff_exp == 4096 && c.ff_dense == 12288, "real MoE");
        CHECK(c.g_heads == 24 && c.g_dk == 128 && c.g_dv == 64 && c.g_hh == 3 && c.ix_topk == 2048 && c.clamp == 16.0f, "real GDP, DSA");
        CHECK(c.sub_mix[3] == 5 && c.sub_ffn[3] == 6, "real block 3: sublayers %d %d", c.sub_mix[3], c.sub_ffn[3]);
        printf("ML5_DIR: %s\n", k);
    } else {
        printf("ML5_DIR not set: the real snapshot's checks skipped\n");
    }
    if (fails) { printf("%d failures\n", fails); return 1; }
    printf("test_ml5_cfg: ok\n");
    return 0;
}
