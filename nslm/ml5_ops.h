// nslm/ml5_ops.h - the Mistral Large 5 operations of one token: the reference forward (nslm/ml5_ref.h) is built from
// them, and the GPU kernels are tested against them (test_ml5_kernels).  f32 values, sums in double.  Each operation
// names the code of the vLLM fork (mistral/Mistral5-NemoChonk-Preview 16916ca) that it follows.
#pragma once
#include <stddef.h>
#include <stdint.h>

#include "ml5_cfg.h"

// Residual streams S[streams][d] (wide_residual.py).  Read: x = sum_i sigmoid(logit_i) S_i.  Write:
// S_i = S_i (1 - max_forget sigmoid(-retention_i)) + 2 sigmoid(write_i) u.
void ml5_read(const Ml5Cfg* c, const float* S, const float* read_logit, float* x);
void ml5_write(const Ml5Cfg* c, float* S, const float* u, const float* write_logit, const float* retention_logit);
// y = x rsqrt(mean x^2 + eps) w over n values (RMSNorm: w is the plain weight)
void ml5_rmsnorm(const float* x, int n, const float* w, float eps, float* y);
// y = (x - mean) rsqrt(var + eps) w + b (LayerNorm, the indexer's)
void ml5_layernorm(const float* x, int n, const float* w, const float* b, float eps, float* y);
// x = relu(clamp tanh(x / clamp))^2 in place (mlp._clamped_relu2)
void ml5_crelu2(float* x, int n, float clamp);

// Gated DeltaProduct (gdp.py).  A layer's state: conv[(g_conv - 1)][C] (the last inputs, oldest first, C =
// ml5_cfg_gdp_conv) and S[heads][dk][dv].
typedef struct {
    const float* conv_w;            // [C][g_conv]: the checkpoint's q_conv1d, k_conv1d, v_conv1d rows, in that order
    const float *A_log, *dt_bias;   // [heads]
    const float* norm_w;            // [heads * dv]: o_norm
} Ml5GdpW;
size_t ml5_gdp_conv_len(const Ml5Cfg* c);
size_t ml5_gdp_state_len(const Ml5Cfg* c);
// One token: raw[C] (wq, wk, wv of the normed input), z[heads dv] (wo_gate), a[heads] (w_decay), b[heads hh] (w_beta,
// head-major) -> y[heads dv], the input of wo.  silu(causal conv); q and each step's k L2-normed (eps 1e-6), q times
// dk^-0.5; S = exp(g) S with g = -exp(A_log) softplus(a + dt_bias); for each Householder step s,
// S += sigmoid(b_s) k_s (v_s - S^T k_s)^T; o = S^T q; y = RMSNorm per head (o silu(z)) norm_w.  conv and S are updated.
void ml5_gdp_token(const Ml5Cfg* c, const Ml5GdpW* w, const float* raw, const float* z, const float* a, const float* b,
                   float* conv, float* S, float* y);

// MoE router (moe.sigmoid_bias_routing): s = sigmoid(logits); the top_k of s + bias (ties to the lower expert, in
// order of s + bias); wt = s / sum s * routed_scale over them
void ml5_route(const Ml5Cfg* c, const float* logits, const float* bias, int32_t* ids, float* wt);

// DSA indexer (indexer.py, fp8_mqa_logits in float): the score of key j is sum_h w[h] relu(iq[h] . IK[j]) for the
// query iq[ix_heads][ix_dim] and its weights w[ix_heads] (weights_proj times ix_dim^-0.5 ix_heads^-0.5), over keys
// IK[n][ix_dim].  The ix_topk best keys into sel in ascending order (ties to the lower key), and their count; 0 when
// n <= ix_topk: every key.
int ml5_ix_select(const Ml5Cfg* c, const float* iq, const float* w, const float* IK, int n, int32_t* sel);
// MQA (sparse_mqa.py) of q[n_head][head_dim] over K, V [n][n_kv][head_dim], no RoPE, scale head_dim^-0.5: keys
// 0 .. n - 1 when nsel is 0, else the nsel keys of sel -> o[n_head][head_dim]
void ml5_attend(const Ml5Cfg* c, const float* q, const float* K, const float* V, int n, const int32_t* sel, int nsel, float* o);
