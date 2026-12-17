// engine/qwen4_ext.h - qwen4-engine extensions to engine_api.h: decode with the MTP head's drafts and any sampler.
#pragma once
#include <stdint.h>

#include "engine_api.h"

// eng_generate for one sequence, each token by pick: with Q4E_DRAFTS = K (<= ENG_MAX_DRAFTS), each forward verifies up
// to K MTP drafts, drafted on the pending token.  Returns the tokens committed (< n_new after a stop), or -1 (also for
// the MoVA engine).
int eng_generate_pick(struct Eng* e, int seq, int n_new, EngPick pick, void* ctx, int32_t* out, EngStats* st);
// eng_generate_pick's drafts from now on: sampled from the head at temp (its top ENG_DRAFT_Q), with their own random
// stream from seed, so a seeded request repeats.  temp <= 0: the head's arg max.  -1: the MoVA engine
int eng_draft_sampling(struct Eng* e, float temp, uint64_t seed);
