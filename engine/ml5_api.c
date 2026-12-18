// engine/ml5_api.c - engine_api.h over the Mistral Large 5 engine (engine/ml5_eng.h), one sequence slot. A prompt that
// extends what the engine holds continues its recurrent state; other prompts and rewinds compute from the start.
// MTP proposes a chain. Only the target sampler decides which tokens enter the history.
#include "engine_ml5.h"
#include "engine_api.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "ml5_eng.h"
#include "ml5_policy.h"
#include "qwen4_ext.h"   // EngPick, eng_generate_pick (renamed by engine_ml5.h)

struct Eng {   // M5Api: hist[0 .. n) committed; the engine holds hist[0 .. at), at = n - 1, or n after eng_step
    M5Eng* m;
    int vocab, max_pos, cap, n, at;
    int32_t* hist;
    float* last;   // the logits of hist[at - 1] while has_last
    int has_last;
    int limit, adaptive;
    M5Policy policy;
    char desc[192];
};

static int fail_reset(M5Api* e) { m5e_reset(e->m); e->n = e->at = 0; e->has_last = 0; return -1; }
// The engine through hist[at .. to); logits: the last row's into e->last
static int fwd(M5Api* e, int to, int logits) {
    if (to <= e->at) return 0;
    const int n = to - e->at;
    if (!logits) {
        if (m5e_forward(e->m, e->hist + e->at, n, NULL)) return fail_reset(e);
    } else {   // all rows but the last without logits, then the last with them
        if (n > 1 && m5e_forward(e->m, e->hist + e->at, n - 1, NULL)) return fail_reset(e);
        if (m5e_forward(e->m, e->hist + to - 1, 1, e->last)) return fail_reset(e);
    }
    e->at = to;
    e->has_last = logits;
    return 0;
}
static int reserve(M5Api* e, int n) {
    if (n <= e->cap) return 0;
    const int cap = n > 2 * e->cap ? n : 2 * e->cap;
    int32_t* h = (int32_t*) realloc(e->hist, sizeof(int32_t) * (size_t) cap);
    if (!h) return -1;
    e->hist = h;
    e->cap = cap;
    return 0;
}
// The history ids[0 .. n): the engine keeps its state if it holds a prefix of ids, else starts over. *reused: positions kept
static int begin(M5Api* e, int seq, const int32_t* ids, int n, int* reused) {
    if (seq || n < 1 || n > e->max_pos || reserve(e, n)) return -1;
    if (e->at > n - 1 || memcmp(e->hist, ids, sizeof(int32_t) * (size_t) e->at)) { m5e_reset(e->m); e->at = 0; }
    memmove(e->hist, ids, sizeof(int32_t) * (size_t) n);
    e->n = n;
    e->has_last = 0;
    memset(&e->policy, 0, sizeof e->policy);
    if (reused) *reused = e->at;
    return 0;
}

Eng* eng_open(const EngOpts* o, char* err, int errlen) {
    if (o->max_seqs > 1 || o->kv_format) {
        snprintf(err, (size_t) errlen, "Mistral Large 5: one sequence slot and the BF16 KV cache only (max_seqs %d, kv %d)", o->max_seqs,
                 o->kv_format);
        return NULL;
    }
    const char* mode = o->ml5_mtp ? o->ml5_mtp : getenv("ML5_MTP");
    int depth = -1, adaptive = 1;
    if (mode) {
        if (!strcmp(mode, "off") || !strcmp(mode, "0")) depth = 0;
        else if (!strcmp(mode, "auto") || !strcmp(mode, "on")) depth = 3;
        else if (*mode >= '1' && *mode <= '3' && !mode[1]) { depth = *mode - '0'; adaptive = 0; }
        else {
            snprintf(err, (size_t) errlen, "ML5_MTP or --mtp must be auto, on, off, 1, 2 or 3");
            return NULL;
        }
    }
    M5EOpts mo = {(int) (o->kv_tokens > 0 ? o->kv_tokens : 4096), 0, o->resource_dir, depth};
    M5Api* e = (M5Api*) calloc(1, sizeof *e);
    if (!e) { snprintf(err, (size_t) errlen, "out of memory"); return NULL; }
    e->m = m5e_open(o->model_dir, &mo, err, errlen);
    if (!e->m && depth == -1) {
        // An implicit default must not make an otherwise usable target fail to fit.
        fprintf(stderr, "ML5: %s. Retrying without MTP.\n", err);
        mo.mtp = 0;
        err[0] = 0;
        e->m = m5e_open(o->model_dir, &mo, err, errlen);
    }
    if (!e->m) { free(e); return NULL; }
    e->limit = m5e_drafts(e->m);
    e->adaptive = e->limit && adaptive;
    const Ml5Cfg* c = m5e_cfg(e->m);
    e->vocab = c->vocab;
    e->max_pos = mo.max_pos;
    if (!(e->last = (float*) malloc(sizeof(float) * (size_t) e->vocab * (e->limit+1)))) { eng_close(e); snprintf(err, (size_t) errlen, "out of memory"); return NULL; }
    snprintf(e->desc, sizeof e->desc, "Mistral Large 5: %d blocks, %d experts (MXFP4), one sequence of %d positions", c->n_blocks,
             c->n_exp, e->max_pos);
    size_t len = strlen(e->desc);
    if (e->limit) snprintf(e->desc+len, sizeof e->desc-len, ", MTP %s %d", e->adaptive ? "adaptive up to" : "fixed", e->limit);
    else snprintf(e->desc+len, sizeof e->desc-len, ", MTP off");
    return e;
}
void eng_close(Eng* e) {
    if (!e) return;
    m5e_close(e->m);
    free(e->hist); free(e->last); free(e);
}
const char* eng_describe(Eng* e) { return e->desc; }
int eng_vocab(Eng* e) { return e->vocab; }
void eng_mem(Eng* e, EngMem* m) { (void) e; memset(m, 0, sizeof *m); }

int eng_prefill(Eng* e, int seq, const int32_t* ids, int n) {
    m5e_reset(e->m);
    e->at = 0;
    return eng_prefill_cached(e, seq, ids, n, NULL);
}
int eng_prefill_cached(Eng* e, int seq, const int32_t* ids, int n, int* reused) {
    return begin(e, seq, ids, n, reused) ? -1 : fwd(e, n - 1, 0);
}
int eng_prefill_begin(Eng* e, int seq, const int32_t* ids, int n, int* reused) { return begin(e, seq, ids, n, reused); }
int eng_prefill_next(Eng* e, int seq, int max_rows) {
    if (seq || max_rows < 1) return -1;
    const int left = e->n - 1 - e->at, to = e->at + (max_rows < left ? max_rows : left);   // max_rows may be INT_MAX
    return fwd(e, to, 0) ? -1 : e->n - 1 - e->at > 0 ? e->n - 1 - e->at : 0;
}
int eng_rewind(Eng* e, int seq, int n) {
    if (seq || n < 1 || n > e->n) return -1;
    if (n < e->n) { m5e_reset(e->m); e->at = 0; e->n = n; e->has_last = 0; }
    return fwd(e, n - 1, 0);
}
int eng_fork(Eng* e, int dst, int src) { (void) e; return dst == 0 && src == 0 ? 0 : -1; }
void eng_free(Eng* e, int seq) { if (!seq) { m5e_reset(e->m); e->n = e->at = 0; e->has_last = 0; } }
int eng_len(Eng* e, int seq) { return seq ? 0 : e->n; }

int eng_step(Eng* e, int seq, float* logits) {
    if (seq || e->n < 1 || e->at < e->n - 1) return -1;
    if (e->at < e->n && fwd(e, e->n, 1)) return -1;
    if (!e->has_last) return -1;
    memcpy(logits, e->last, sizeof(float) * (size_t) e->vocab);
    return 0;
}
int eng_push(Eng* e, int seq, int32_t tok) {
    if (seq || e->n < 1 || e->at < e->n - 1 || e->n >= e->max_pos || fwd(e, e->n, 0) || reserve(e, e->n + 1)) return -1;
    e->hist[e->n++] = tok;
    e->has_last = 0;
    return 0;
}
int eng_step_batch(Eng* e, const int* seqs, int n, float* logits) { return n == 1 ? eng_step(e, seqs[0], logits) : -1; }
static int amax(const float* l, int n) {   // ties: the lowest id
    int b = 0;
    float x = l[0];
    for (int v = 1; v < n; ++v) if (l[v] > x) { x = l[v]; b = v; }
    return b;
}
int m5_eng_draft_limit(Eng* e) { return e->limit; }
int eng_draft_sampling(Eng* e, float temp, uint64_t seed) { (void) e; (void) temp; (void) seed; return 0; }

static double timestamp(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec + 1e-9 * ts.tv_nsec;
}

// The target draws once per emitted token, with the same RNG stream as ordinary decoding.
// Stop tokens are consumed by the sampler but never enter the committed history.
static int generate(Eng* e, int seq, int n_new, EngPick pick, void* ctx, int32_t* out, EngStats* st,
                    int one_forward, int ar) {
    if (seq || n_new < 0 || !pick || (n_new && !out)) return -1;
    int j = 0;
    while (j < n_new) {
        if (e->n < 1 || e->at < e->n - 1 || e->n >= e->max_pos) return -1;
        int room = n_new - j;
        if (room > e->max_pos - e->n) room = e->max_pos - e->n;
        int ready = !ar && e->at > 0 && e->at == e->n-1;
        int k = !ready ? 0 : e->adaptive ? m5_depth(&e->policy) : e->limit;
        int measure = ready && e->adaptive && k < room;
        if (k >= room) k = room - 1;
        if (reserve(e, e->n + k + 1)) return -1;
        double start = measure ? timestamp() : 0;
        int32_t batch[ENG_MAX_DRAFTS + 1];
        if (k) {
            if (m5e_verify(e->m, e->hist[e->at], k, batch, e->last)) return fail_reset(e);
        } else if (fwd(e, e->n, 1) || !e->has_last) return -1;
        int used = 0, matched = 0, stop = 0;
        while (used <= k) {
            const float* row = e->last + (size_t) used * e->vocab;
            ++used;
            int32_t t = pick(ctx, row, e->vocab, -1, NULL);
            if (t < 0) { stop = 1; break; }
            if (t >= e->vocab) return fail_reset(e);
            out[j++] = e->hist[e->n++] = t;
            if (used > k || t != batch[used]) break;
            ++matched;
        }
        if (k) {
            if (m5e_commit(e->m, used)) return fail_reset(e);
            e->at += used;
            if (stop && used > 1) memcpy(e->last, e->last + (size_t) (used-1) * e->vocab, sizeof(float) * e->vocab);
        }
        e->has_last = stop;
        if (measure && !stop) m5_observe(&e->policy, k, matched, timestamp()-start);
        if (st) {
            st->tokens += used-stop;
            ++st->forwards;
            st->rows += k+1;
            ++st->cycles;
            st->proposals += k;
            st->accepted += matched;
        }
        if (stop || one_forward) break;
    }
    return j;
}
int eng_generate_pick(Eng* e, int seq, int n_new, EngPick pick, void* ctx, int32_t* out, EngStats* st) {
    return generate(e, seq, n_new, pick, ctx, out, st, 0, 0);
}
int m5_eng_generate_chunk(Eng* e, int seq, int n_new, EngPick pick, void* ctx, int32_t* out, EngStats* st) {
    return generate(e, seq, n_new, pick, ctx, out, st, 1, 0);
}
static int32_t pick_max(void* ctx, const float* l, int V, int32_t draft, const EngDraftQ* q) { (void) ctx; (void) draft; (void) q; return amax(l, V); }
int eng_generate(Eng* e, const int* seqs, int nseq, int n_new, int mode, int32_t* out, EngStats* st) {
    return nseq != 1 || generate(e, seqs[0], n_new, pick_max, NULL, out, st, 0, mode == ENG_MODE_AR) != n_new ? -1 : 0;
}

int64_t eng_kv_bytes(Eng* e) { return m5e_kv_bytes(e->m); }
int eng_kv_read(Eng* e, int seq, int p0, int p1, void* dst) {
    return seq ? -1 : m5e_kv_read(e->m, p0, p1, dst);
}
int eng_kv_write(Eng* e, int seq, const int32_t* ids, int p0, int p1, const void* src) {
    if (seq || !ids || p1 < 0 || p1 > e->max_pos || reserve(e, p1) || m5e_kv_write(e->m, ids, p0, p1, src)) return -1;
    memcpy(e->hist, ids, sizeof(int32_t) * (size_t) p1);
    e->n = e->at = p1;
    e->has_last = 0;
    memset(&e->policy, 0, sizeof e->policy);
    return 0;
}

int eng_score(Eng* e, int seq, const int32_t* ids, int from, int count, float* logits) {
    if (seq || from < 1 || count < 1 || begin(e, 0, ids, from + count, NULL)) return -1;
    m5e_reset(e->m);
    e->at = 0;
    if (fwd(e, from - 1, 0)) return -1;
    if (m5e_forward(e->m, e->hist + from - 1, count, logits)) return fail_reset(e);
    e->at = from - 1 + count;
    e->has_last = 0;
    return 0;
}
