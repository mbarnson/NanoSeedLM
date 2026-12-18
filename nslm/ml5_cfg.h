// nslm/ml5_cfg.h - the Mistral Large 5 text configuration (params.json of a consolidated checkpoint, as
// NemoChonk-Nano-95B-A7B-Preview ships it): what the reference and the engines implement, and nothing else.  The parse
// fails on each feature they do not implement.  Plan docs/plans/2026-12-17-nemochonk-nano.md.
//
// hybrid_layer_pattern lists sublayers: a mixer, 'M' (Gated DeltaProduct) or '*' (MQA with a DSA indexer), then at most
// one FFN, '-' (dense) or 'E' (latent MoE).  A block is a mixer and its FFN.  Weights are named by sublayer
// (layers.N.*): a block's tensors are at its mixer's sublayer, a dense FFN's at its own.
#pragma once
#include <stdint.h>

#define ML5_MAX_BLOCKS 128
#define ML5_MAX_SUB 256

typedef struct {
    int d, vocab, n_sub, n_blocks;
    int bos, eos;                           // tekken's <s> and </s>
    float eps;                              // the RMSNorms
    int n_head, n_kv, head_dim;             // MQA, no RoPE, scale head_dim^-0.5
    int ix_topk, ix_heads, ix_dim;          // DSA indexer (0: none): keys kept, heads, head width
    float ix_eps;                           // its LayerNorms
    int g_heads, g_dk, g_dv, g_conv, g_hh;  // GDP: heads, key and value widths, conv kernel, Householder steps
    int n_exp, top_k, latent, ff_exp, ff_shared, ff_dense;   // MoE and the dense FFN
    float routed_scale, clamp;              // the routed weights' factor; clamped ReLU^2 = relu(clamp tanh(x / clamp))^2
    int streams;                            // residual streams
    float max_forget;                       // retention = 1 - max_forget sigmoid(-retention_logit)
    char mixer[ML5_MAX_BLOCKS];             // 'M' or '*'
    char ffn[ML5_MAX_BLOCKS];               // 0, '-' or 'E'
    int16_t sub_mix[ML5_MAX_BLOCKS];        // the mixer's sublayer
    int16_t sub_ffn[ML5_MAX_BLOCKS];        // the FFN's sublayer, or -1
    int mtp_depth;                          // 0 unless the optional Nano draft head matches this geometry
} Ml5Cfg;

int ml5_cfg_parse(Ml5Cfg* c, const char* json, char* err, int errlen);   // params.json text
int ml5_cfg_load(Ml5Cfg* c, const char* model_dir, char* err, int errlen);
// GDP conv channels: q, then the Householder steps' keys, then their values
static inline int ml5_cfg_gdp_conv(const Ml5Cfg* c) { return c->g_heads * (c->g_dk + c->g_hh * (c->g_dk + c->g_dv)); }
