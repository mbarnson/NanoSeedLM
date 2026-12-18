// engine/ml5_eng.h - the Mistral Large 5 engine (plan nemochonk-nano, NC5): a consolidated checkpoint (params.json and
// consolidated-*.safetensors, as Mistral ships it) on the GPU, tokens in, logits out.  Metal: engine/ml5_gpu.m; CUDA:
// engine/ml5_cuda.c.  engine/ml5_api.c puts engine_api.h over it.  The arithmetic is nslm/ml5_ops.h's, checked against
// the C reference (nslm/ml5_ref.h) by tests/test_ml5_engine.c.
#pragma once
#include <stdint.h>

#include "ml5_cfg.h"

#define M5E_ROWS 64   // default rows of one forward (a prompt goes through in chunks of this many tokens)

typedef struct M5Eng M5Eng;

typedef struct {
    int max_pos;              // context positions (0: 4096)
    int rows;                 // rows of one forward (0: M5E_ROWS)
    const char* resource_dir; // Metal: the folder of kernels_ml5.metallib (NULL: out/res). NSLM_RES, when set, overrides it
    int mtp;                  // 0 for target only, -1 for backend default, 1..3 to require a draft head
} M5EOpts;

M5Eng* m5e_open(const char* model_dir, const M5EOpts* o, char* err, int errlen);
void m5e_close(M5Eng* e);
const Ml5Cfg* m5e_cfg(const M5Eng* e);
// Appends ids[0 .. n) to the context.  logits: the logits of each of the n rows, logits[n][vocab] (NULL: none).  0, or -1
// (m5e_error).  A row at position p attends the indexer's top keys when p + 1 > ix_topk.
int m5e_forward(M5Eng* e, const int32_t* ids, int n, float* logits);
void m5e_reset(M5Eng* e);   // an empty context
int m5e_pos(const M5Eng* e);
const char* m5e_error(const M5Eng* e);

// A verification consumes a pending token and up to three guesses. Commit the first
// 1..depth+1 input rows before another forward. Reset also discards any pending verification.
int m5e_drafts(const M5Eng* e);
int m5e_verify(M5Eng* e, int32_t pending, int depth, int32_t* batch, float* logits);
int m5e_commit(M5Eng* e, int keep);
