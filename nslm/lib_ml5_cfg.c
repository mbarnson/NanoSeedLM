// nslm/lib_ml5_cfg.c - the Mistral Large 5 text configuration (nslm/ml5_cfg.h).
#include "ml5_cfg.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "json.h"

static int64_t num(const Json* o, const char* key, int64_t dflt) {
    const Json* v = json_get(o, key);
    return v && v->t == J_INT ? v->i : v && v->t == J_NUM ? (int64_t) v->d : dflt;
}
static double flt(const Json* o, const char* key, double dflt) {
    const Json* v = json_get(o, key);
    return v && v->t == J_NUM ? v->d : v && v->t == J_INT ? (double) v->i : dflt;
}
static int is(const Json* o, const char* key, const char* want) {
    const char* s = json_gets(o, key);
    return s && !strcmp(s, want);
}
static int absent(const Json* o, const char* key) {   // missing, null, false or 0: a feature that is off
    return !json_truthy(json_get(o, key));
}

int ml5_cfg_parse(Ml5Cfg* c, const char* json, char* err, int errlen) {
    memset(c, 0, sizeof *c);
    Json* j = json_parse(json, strlen(json), err, errlen);
    if (!j) return -1;
    int rc = -1;
#define NEED(ok, ...) do { if (!(ok)) { snprintf(err, (size_t) errlen, __VA_ARGS__); goto done; } } while (0)
    const Json *g = json_get(j, "gdp"), *m = json_get(j, "moe"), *dsa = json_get(j, "dsa"), *res = json_get(j, "residual");
    const Json* wr = json_get(res, "wide_residual");
    const Json* dec = json_get(g, "decay");
    const char* pat = json_gets(j, "hybrid_layer_pattern");
    NEED(pat && g && m && wr, "not a Mistral Large 5 params.json (hybrid_layer_pattern, gdp, moe, residual.wide_residual)");
    NEED(is(j, "layer_naming_convention", "megatron"), "layer_naming_convention: only megatron");
    NEED(is(j, "ffn_type", "squared_relu"), "ffn_type: only squared_relu");
    NEED(is(j, "nope", "nope"), "nope: only \"nope\" (no RoPE in attention)");
    NEED(absent(j, "tied_embeddings"), "tied_embeddings: only false");
    for (const char* const* f = (const char* const[]) {"ragged_attention", "softmax_tanh_gating", "llama_4_scaling", "q_lora_rank",
                                                        "kv_lora_rank", "ssmax_scaling", "lerope", "yarn", "kv_sharing", NULL};
         *f; ++f)
        NEED(absent(j, *f), "%s: not implemented", *f);
    NEED(is(g, "output_gate", "mamba2"), "gdp.output_gate: only mamba2");
    NEED(dec ? is(dec, "activation", "softplus") && absent(dec, "lower_bound") : absent(g, "decay_lower_bound"),
         "gdp.decay: only softplus without a lower_bound");
    NEED(num(g, "n_v_heads", -1) == num(g, "n_qk_heads", -2), "gdp: n_v_heads must equal n_qk_heads");
    NEED(is(m, "renorm_strategy", "NORMALIZED_SIGMOID"), "moe.renorm_strategy: only NORMALIZED_SIGMOID");
    NEED(is(m, "router_bias_space", "score") && json_truthy(json_get(m, "use_load_balancing_bias")),
         "moe.router_bias_space: only a bias on the scores");
    NEED(json_truthy(json_get(m, "shortcut_moe_pos1")), "moe.shortcut_moe_pos1: only true");
    NEED(json_truthy(json_get(m, "expert_latent_rms_norm")), "moe.expert_latent_rms_norm: only true");
    NEED(num(m, "num_shared_experts", 1) == 1, "moe.num_shared_experts: only 1");
    NEED(num(m, "num_expert_groups", 1) == 1 && num(m, "route_every_n", 1) == 1 && num(m, "first_k_dense_replace", 0) == 0,
         "moe: expert groups, route_every_n and first_k_dense_replace are not implemented");
    NEED(absent(res, "residual_discount") && absent(wr, "wide_embedding"), "residual: residual_discount and wide_embedding are not implemented");

    c->d = (int) num(j, "dim", 0); c->vocab = (int) num(j, "vocab_size", 0); c->eps = (float) flt(j, "norm_eps", 1e-5);
    c->bos = 1; c->eos = 2;
    c->n_head = (int) num(j, "n_heads", 0); c->n_kv = (int) num(j, "n_kv_heads", 0); c->head_dim = (int) num(j, "head_dim", 0);
    c->ff_dense = (int) num(j, "hidden_dim", 0);
    c->g_heads = (int) num(g, "n_qk_heads", 0); c->g_dk = (int) num(g, "qk_head_dim", 0); c->g_dv = (int) num(g, "v_head_dim", 0);
    c->g_conv = (int) num(g, "conv_kernel_size", 0); c->g_hh = (int) num(g, "num_householder", 1);
    c->n_exp = (int) num(m, "num_experts", 0); c->top_k = (int) num(m, "num_experts_per_tok", 0);
    c->latent = (int) num(m, "expert_latent_dim", 0); c->ff_exp = (int) num(m, "expert_hidden_dim", 0); c->ff_shared = c->ff_exp;
    c->routed_scale = (float) flt(m, "routed_scale", 1.0); c->clamp = (float) flt(j, "squared_relu_tanh_clamp_scale", 0);
    c->streams = (int) num(wr, "num_residuals", 0); c->max_forget = (float) flt(json_get(wr, "retention"), "max_forget", -1);
    NEED(c->d > 0 && c->vocab > 0 && c->eps > 0 && c->n_head > 0 && c->n_kv > 0 && c->n_head % c->n_kv == 0 && c->head_dim > 0,
         "bad attention geometry");
    NEED(c->g_heads > 0 && c->g_dk > 0 && c->g_dv > 0 && c->g_conv > 0 && c->g_hh > 0, "bad GDP geometry");
    NEED(c->n_exp > 0 && c->top_k > 0 && c->top_k <= c->n_exp && c->latent > 0 && c->latent % 32 == 0 && c->ff_exp > 0 &&
         c->ff_exp % 32 == 0 && c->ff_dense > 0, "bad MoE geometry (MXFP4 needs widths in multiples of 32)");
    NEED(c->clamp > 0 && c->routed_scale > 0, "bad squared_relu_tanh_clamp_scale or routed_scale");
    NEED(c->streams >= 1 && c->streams <= 8 && c->max_forget >= 0 && c->max_forget <= 1, "residual: num_residuals must be 1 to 8");

    c->n_sub = (int) strlen(pat);
    NEED(c->n_sub == num(j, "n_layers", -1) && c->n_sub <= ML5_MAX_SUB, "hybrid_layer_pattern: %d sublayers, n_layers %d", c->n_sub,
         (int) num(j, "n_layers", -1));
    for (int i = 0; i < c->n_sub; ++i) {
        const char ch = pat[i];
        if (ch == 'M' || ch == '*') {
            NEED(c->n_blocks < ML5_MAX_BLOCKS, "hybrid_layer_pattern: more than %d blocks", ML5_MAX_BLOCKS);
            c->mixer[c->n_blocks] = ch; c->ffn[c->n_blocks] = 0;
            c->sub_mix[c->n_blocks] = (int16_t) i; c->sub_ffn[c->n_blocks] = -1;
            ++c->n_blocks;
        } else {
            NEED((ch == '-' || ch == 'E') && c->n_blocks && !c->ffn[c->n_blocks - 1],
                 "hybrid_layer_pattern: '%c' at %d is not an FFN after a mixer", ch, i);
            c->ffn[c->n_blocks - 1] = ch; c->sub_ffn[c->n_blocks - 1] = (int16_t) i;
        }
    }
    if (dsa && json_truthy(json_get(dsa, "topk"))) {
        c->ix_topk = (int) num(dsa, "topk", 0); c->ix_heads = (int) num(dsa, "n_heads", 0); c->ix_dim = (int) num(dsa, "head_dim", 0);
        c->ix_eps = (float) flt(dsa, "norm_eps", 1e-6);
        NEED(c->ix_topk > 0 && c->ix_heads > 0 && c->ix_dim > 0 && num(dsa, "rope_head_dim", 0) == 0 && absent(dsa, "ssmax_scaling"),
             "dsa: bad geometry, or RoPE or SSMax in the indexer");
        const char* sh = json_gets(dsa, "sharing");   // one mode per sublayer: each '*' must have its own indexer ("full")
        for (int i = 0; sh && i < c->n_sub; ++i) {
            const char* comma = strchr(sh, ',');
            const size_t len = comma ? (size_t) (comma - sh) : strlen(sh);
            NEED(pat[i] != '*' || (len == 4 && !strncmp(sh, "full", 4)), "dsa.sharing: sublayer %d is not \"full\" (only own indexers)", i);
            NEED(comma || i == c->n_sub - 1, "dsa.sharing: %d sublayers, the pattern has %d", i + 1, c->n_sub);
            sh = comma ? comma + 1 : NULL;
        }
    }
    // The target can still decode a checkpoint with no supported draft head.
    const Json* mt = json_get(j, "mtp");
    const Json* ix = json_get(mt, "dsa");
    if (num(mt, "n_layers", 0) == 1 && num(mt, "depth", 0) == 3 && is(mt, "norm_strategy", "megatron") &&
        is(mt, "target_activation_layers", "-1") && is(mt, "nope", "nope") && json_truthy(json_get(mt, "is_moe")) &&
        json_truthy(json_get(mt, "shortcut_moe")) && absent(mt, "ragged_attention") && absent(mt, "dspark") &&
        c->ix_topk && num(ix, "topk", 0) == c->ix_topk && num(ix, "n_heads", 0) == c->ix_heads &&
        num(ix, "head_dim", 0) == c->ix_dim && (float) flt(ix, "norm_eps", 1e-6) == c->ix_eps &&
        !num(ix, "rope_head_dim", 0) && absent(ix, "ssmax_scaling") && absent(ix, "sharing")) c->mtp_depth = 3;
    rc = 0;
done:
#undef NEED
    json_free(j);
    return rc;
}

int ml5_cfg_load(Ml5Cfg* c, const char* model_dir, char* err, int errlen) {
    char path[2048];
    snprintf(path, sizeof path, "%s/params.json", model_dir);
    FILE* f = fopen(path, "rb");
    if (!f) { snprintf(err, (size_t) errlen, "%s: cannot open", path); return -1; }
    fseek(f, 0, SEEK_END);
    const long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char* s = (char*) malloc((size_t) n + 1);
    s[fread(s, 1, (size_t) n, f)] = 0;
    fclose(f);
    const int rc = ml5_cfg_parse(c, s, err, errlen);
    free(s);
    return rc;
}
