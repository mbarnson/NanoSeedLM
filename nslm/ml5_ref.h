// nslm/ml5_ref.h - the Mistral Large 5 forward on the CPU from a consolidated checkpoint (params.json, the snapshot's
// shards): the reference of the GPU engines (plan nemochonk-nano, gate NB).  f32 values, sums in double, the weights as
// stored (BF16; MXFP4 experts).  The linears run on several threads; each output keeps one summation order, so the
// results do not depend on the thread count.  A fresh context for each call; the whole sequence goes through one
// block at a time.
#pragma once
#include <stdint.h>

#include "ml5_cfg.h"

typedef struct Ml5Ref Ml5Ref;

Ml5Ref* ml5_ref_open(const char* model_dir, char* err, int errlen);
void ml5_ref_close(Ml5Ref* r);
const Ml5Cfg* ml5_ref_cfg(const Ml5Ref* r);
const char* ml5_ref_error(const Ml5Ref* r);
// The logits of every row of ids[0..n-1]: logits[t * vocab ..].  0 on success, else see ml5_ref_error.
int ml5_ref_forward(Ml5Ref* r, const int32_t* ids, int n, float* logits);
// The same, and (each may be NULL) the streams after each block, S[n_blocks][n][streams][d], and each MoE block's
// experts, routes[moe blocks][n][top_k] in the router's order
int ml5_ref_forward_s(Ml5Ref* r, const int32_t* ids, int n, float* logits, float* S, int32_t* routes);
