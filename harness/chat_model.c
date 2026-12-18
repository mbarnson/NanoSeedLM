// harness/chat_model.c - see chat_model.h.
#include "chat_model.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ml5_cfg.h"
#include "qwen4_cfg.h"
#include "tool_calls.h"

static const char* const K2_TAGS[] = {"<ifm|think>", "<ifm|think_fast>", "<ifm|think_faster>",
                                      "</ifm|think>", "</ifm|think_fast>", "</ifm|think_faster>"};
static const char* const QWEN_TAGS[] = {"<think>", "</think>"};
static const char* const ML5_TAGS[] = {"[THINK]", "[/THINK]"};

void cm_init(ChatModel* m, int qwen) {
    m->qwen = qwen;
    m->ml5 = 0;
    m->tags = qwen ? QWEN_TAGS : K2_TAGS;
    m->ntags = qwen ? 1 : 3;
    m->stop[0] = m->stop[1] = -1;
    m->top_k = qwen ? 20 : 0;   // Qwen: generation_config.json
}
void cm_init_ml5(ChatModel* m) {
    cm_init(m, 0);
    m->ml5 = 1;
    m->tags = ML5_TAGS;
    m->ntags = 1;
    m->top_k = 0;
}

int cm_open(ChatModel* m, const char* dir, Tok* tok, char* err, int errlen) {
    Ml5Cfg mc;
    Qwen4Cfg c;
    if (dir && !ml5_cfg_load(&mc, dir, err, errlen)) {
        cm_init_ml5(m);
        m->stop[0] = mc.eos;
        if (err && errlen) err[0] = 0;
        return 0;
    }
    cm_init(m, dir && !qwen4_cfg_load(&c, dir, err, errlen));
    err[0] = 0;
    const char* names[2] = {m->qwen ? "<|endoftext|>" : "<|ifm|endoftext|>", m->qwen ? "<|im_end|>" : "<|ifm|im_end|>"};
    for (int i = 0; i < 2 && tok; ++i)
        if (tok_encode_chat(tok, names[i], 0, &m->stop[i], 1) != 1) {
            snprintf(err, (size_t) errlen, "the tokenizer has no %s token", names[i]);
            return -1;
        }
    return 0;
}

const char* cm_effort(const ChatModel* m, const char* effort) {
    if (m->ml5) return effort;   // v15 validates low, high, max itself
    if (effort && !strcmp(effort, "minimal")) return "low";
    return m->qwen && effort && !strcmp(effort, "high") ? "xhigh" : effort;
}

const char* cm_close_tag(const ChatModel* m, const CtOpts* o) {
    if (m->ml5) return o->no_thinking ? NULL : ML5_TAGS[1];
    if (m->qwen) return o->no_thinking ? NULL : QWEN_TAGS[1];
    const char* e = o->effort ? o->effort : "high";
    return K2_TAGS[3 + (!strcmp(e, "low") ? 2 : !strcmp(e, "medium") ? 1 : 0)];
}

char* cm_render(const ChatModel* m, const Json* messages, const Json* tools, const CtOpts* o, char* err, int errlen) {
    if (m->ml5) return ct_render_mistral(messages, tools, o, err, errlen);
    return (m->qwen ? ct_render_qwen : ct_render)(messages, tools, o, err, errlen);
}

// A piece of template text and its control-token spans.  Every byte outside a span is ordinary text.
static int append_ids(int32_t** ids, int* n, int* cap, const int32_t* v, int k) {
    if (*n + k > *cap) {
        *cap = 2 * *cap + k + 64;
        int32_t* q = (int32_t*) realloc(*ids, sizeof(int32_t) * (size_t) *cap);
        if (!q) return -1;
        *ids = q;
    }
    if (v) memcpy(*ids + *n, v, sizeof(int32_t) * (size_t) k);
    *n += k;
    return 0;
}

int cm_encode(const ChatModel* m, const Json* messages, const Json* tools, const CtOpts* o, Tok* tok,
              int32_t** ids, int* nids, char* err, int errlen) {
    if (!ids || !nids) return -1;
    *ids = NULL;
    *nids = 0;
    if (!m->ml5) {
        char* text = cm_render(m, messages, tools, o, err, errlen);
        if (!text) return -1;
        int n = tok_encode_chat(tok, text, 0, NULL, 0);
        if (n < 0) { free(text); snprintf(err, (size_t) errlen, "tokenizer: cannot encode the prompt"); return -1; }
        int32_t* v = (int32_t*) malloc(sizeof(int32_t) * (size_t) (n ? n : 1));
        if (n && tok_encode_chat(tok, text, 0, v, n) != n) {
            free(text); free(v); snprintf(err, (size_t) errlen, "tokenizer: cannot encode the prompt"); return -1;
        }
        free(text);
        *ids = v; *nids = n;
        return 0;
    }
    CtSpan* spans = NULL;
    int nspan = 0;
    char* text = ct_render_mistral_spans(messages, tools, o, &spans, &nspan, err, errlen);
    if (!text) return -1;
    int32_t* v = NULL;
    int n = 0, cap = 0;
    const size_t end = strlen(text);
    size_t pos = 0;
    int bad = 0;
    for (int i = 0; i <= nspan && !bad; ++i) {
        const size_t stop = i < nspan ? spans[i].off : end;
        if (i < nspan && (spans[i].off < pos || spans[i].len < 0 || spans[i].off + (size_t) spans[i].len > end)) { bad = 1; break; }
        if (stop > pos) {   // plain text: tok_encode does NOT map special-token spellings (for tekken)
            char saved = text[stop];
            text[stop] = 0;
            const int k = tok_encode(tok, text + pos, 0, NULL, 0);
            if (k < 0) { text[stop] = saved; bad = 1; break; }
            if (append_ids(&v, &n, &cap, NULL, k)) { text[stop] = saved; bad = 1; break; }
            const int got = tok_encode(tok, text + pos, 0, v + n - k, k);
            text[stop] = saved;
            if (got != k) { bad = 1; break; }
        }
        if (i < nspan) {   // the template's own marker: exactly one control id
            char tmp[64];
            if (spans[i].len <= 0 || spans[i].len >= (int) sizeof tmp) { bad = 1; break; }
            memcpy(tmp, text + spans[i].off, (size_t) spans[i].len);
            tmp[spans[i].len] = 0;
            int32_t id = -1;
            if (tok_encode_chat(tok, tmp, 0, &id, 1) != 1) { bad = 1; break; }
            if (append_ids(&v, &n, &cap, &id, 1)) { bad = 1; break; }
            pos = spans[i].off + (size_t) spans[i].len;
        }
    }
    free(text);
    ct_spans_free(spans);
    if (bad) { free(v); snprintf(err, (size_t) errlen, "tokenizer: cannot encode the prompt"); return -1; }
    *ids = v; *nids = n;
    return 0;
}

int cm_tool_calls(const ChatModel* m, const char* text, const Json* tools, char** visible, Json** calls, char* err, int errlen) {
    if (m->ml5) return tc_parse_mistral(text, tools, visible, calls, err, errlen);
    return (m->qwen ? tc_parse_qwen : tc_parse)(text, tools, visible, calls, err, errlen);
}
