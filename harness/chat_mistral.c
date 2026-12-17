// harness/chat_mistral.c - Mistral v15 chat template in C99 (see chat_template.h).  It follows the tokenizer's
// generated v15 template: [MODEL_SETTINGS], tools at the first user turn, [THINK] blocks, [TOOL_CALLS] / [ARGS] and
// [TOOL_RESULTS].  The tests compare it token for token with mistral-common (tests/data/ml5_template_golden.json,
// tools/ml5_template_golden.py).
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "chat_template.h"

typedef struct {
    Buf out;
    char* err;
    int errlen, failed;
    CtSpan* spans;
    int nspans, spancap;
} V15;

static void fail(V15* v, const char* fmt, ...) {
    if (v->failed) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(v->err, (size_t) v->errlen, fmt, ap);
    va_end(ap);
    v->failed = 1;
}
static const char* role_of(const Json* m) { const char* r = json_gets(m, "role"); return r ? r : ""; }
static void put(V15* v, const char* s) { buf_puts(&v->out, s); }
// The template's own special-token strings: record the range so a tokenizer can map only these occurrences.
static void put_span(V15* v, const char* s) {
    if (v->nspans == v->spancap) {
        v->spancap = 2 * v->spancap + 16;
        v->spans = (CtSpan*) realloc(v->spans, sizeof(CtSpan) * (size_t) v->spancap);
    }
    v->spans[v->nspans++] = (CtSpan) {v->out.n, (int) strlen(s)};
    buf_puts(&v->out, s);
}

// A Python list of strings, joined with a separator.
typedef struct { char** v; int n, cap; } SL;
static void sl_push(SL* l, char* s) {
    if (l->n == l->cap) { l->cap = 2 * l->cap + 8; l->v = (char**) realloc(l->v, sizeof(char*) * (size_t) l->cap); }
    l->v[l->n++] = s;
}
static void sl_free(SL* l) { for (int i = 0; i < l->n; ++i) free(l->v[i]); free(l->v); memset(l, 0, sizeof *l); }
static char* sl_join(SL* l, const char* sep) {
    Buf b = {0}; buf_puts(&b, "");
    for (int i = 0; i < l->n; ++i) { if (i) buf_puts(&b, sep); buf_puts(&b, l->v[i]); }
    return buf_take(&b);
}
static char* sdup(const char* s) { char* d = strdup(s ? s : ""); return d; }

static int type_is(const Json* b, const char* t) { const char* s = json_gets(b, "type"); return s && !strcmp(s, t); }

// render_content: a string or a list of text/thinking chunks.  `thinking` permits ThinkChunk (assistant contents).
static void content(V15* v, const Json* c, int thinking) {
    if (!c || c->t == J_NULL) return;
    if (c->t == J_STR) { put(v, c->s); return; }
    if (c->t != J_ARR) { fail(v, "message content must be a string or a list of chunks."); return; }
    for (int i = 0; i < c->n && !v->failed; ++i) {
        const Json* b = c->v[i];
        if (type_is(b, "text")) {
            const char* t = json_gets(b, "text");
            if (t) put(v, t);
        } else if (thinking && type_is(b, "thinking")) {
            const char* t = json_gets(b, "thinking");
            put_span(v, "[THINK]");
            if (t) put(v, t);
            const Json* cl = json_get(b, "closed");
            if (!cl || json_truthy(cl)) put_span(v, "[/THINK]");
        } else if (type_is(b, "image") || type_is(b, "image_url")) {
            fail(v, "Only text chunks are supported in this message.");
        } else {
            fail(v, "Only text chunks are supported in this message.");
        }
    }
}

// A group of consecutive messages of the same role, merged as the v15 template does: contents join with "\n\n",
// a reasoning string becomes a leading [THINK] chunk, and tool calls collect in order.  Returns a new message.
static Json* merge_group(V15* v, const Json* messages) {
    const char* r = role_of(messages->v[0]);
    SL tp = {0};                 // text parts
    Json* chunks = json_new(J_ARR);
    Json* calls = json_new(J_ARR);
    int has_chunks = 0, has_calls = 0;
    for (int i = 0; i < messages->n && !v->failed; ++i) {
        const Json* m = messages->v[i];
        const Json* c = json_get(m, "content");
        const Json* rc = json_get(m, "reasoning_content");
        if (!rc) rc = json_get(m, "reasoning");
        const char* reasoning = rc && rc->t == J_STR ? rc->s : NULL;
        Json* nc = NULL;
        if (reasoning && *reasoning) {
            if (c && c->t == J_ARR)
                for (int j = 0; j < c->n; ++j)
                    if (type_is(c->v[j], "thinking")) { fail(v, "Message cannot have both thinking chunks in content and a top-level `reasoning` or `reasoning_content` field."); break; }
            nc = json_new(J_ARR);
            Json* tc = json_new(J_OBJ);
            json_set(tc, "type", json_str("thinking"));
            json_set(tc, "thinking", json_str(reasoning));
            json_push(nc, tc);
            if (c && c->t == J_STR && c->s[0]) {
                Json* tx = json_new(J_OBJ); json_set(tx, "type", json_str("text")); json_set(tx, "text", json_str(c->s)); json_push(nc, tx);
            } else if (c && c->t == J_ARR) {
                for (int j = 0; j < c->n; ++j) json_push(nc, json_copy(c->v[j]));
            }
            c = nc;
        }
        if (c && c->t == J_STR) sl_push(&tp, sdup(c->s));
        else if (c && c->t == J_ARR) {
            Buf mtp = {0}; buf_puts(&mtp, "");
            for (int j = 0; j < c->n && !v->failed; ++j) {
                const Json* b = c->v[j];
                if (type_is(b, "text")) {
                    const char* t = json_gets(b, "text");
                    if (t) buf_puts(&mtp, t);
                } else if (type_is(b, "thinking")) {
                    if (mtp.n) { sl_push(&tp, buf_take(&mtp)); buf_puts(&mtp, ""); }
                    if (tp.n) {
                        char* t = sl_join(&tp, "\n\n");
                        Json* tco = json_new(J_OBJ); json_set(tco, "type", json_str("text")); json_set(tco, "text", json_str(t));
                        json_push(chunks, tco); free(t); sl_free(&tp);
                    }
                    json_push(chunks, json_copy(b)); has_chunks = 1;
                } else { fail(v, "Only text and thinking chunks are supported in this message."); break; }
            }
            if (mtp.n) { sl_push(&tp, buf_take(&mtp)); }
            else free(mtp.p);
        } else if (c && c->t != J_NULL) fail(v, "message content must be a string or a list of chunks.");
        const Json* tc = json_get(m, "tool_calls");
        if (tc && tc->t == J_ARR)
            for (int j = 0; j < tc->n; ++j) { json_push(calls, json_copy(tc->v[j])); has_calls = 1; }
        if (nc) json_free(nc);
    }
    Json* out = json_new(J_OBJ);
    json_set(out, "role", json_str(r));
    if (has_chunks) {
        if (tp.n) {
            char* t = sl_join(&tp, "\n\n");
            Json* tco = json_new(J_OBJ); json_set(tco, "type", json_str("text")); json_set(tco, "text", json_str(t));
            json_push(chunks, tco); free(t);
        }
        json_set(out, "content", chunks);
    } else {
        char* t = sl_join(&tp, "\n\n");
        json_set(out, "content", json_str(t)); free(t);
        json_free(chunks);
    }
    if (has_calls) json_set(out, "tool_calls", calls); else json_free(calls);
    sl_free(&tp);
    return out;
}

static void assistant_tool_calls(V15* v, const Json* calls) {
    for (int i = 0; calls && calls->t == J_ARR && i < calls->n && !v->failed; ++i) {
        const Json* tc = json_get(calls->v[i], "function") ? json_get(calls->v[i], "function") : calls->v[i];
        const char* name = json_gets(tc, "name");
        put_span(v, "[TOOL_CALLS]");
        put(v, name ? name : "");
        put_span(v, "[ARGS]");
        const Json* a = json_get(tc, "arguments");
        if (a && a->t == J_STR) put(v, a->s[0] ? a->s : "{}");
        else if (a) json_dump(&v->out, a, 0);
        else put(v, "{}");
    }
}

// Run the template over one message (after merging).
static void one_message(V15* v, const Json* m, const Json* tools, const char* effort, int* emitted) {
    const char* r = role_of(m);
    if (!strcmp(r, "user")) {
        if (!*emitted) {
            if (tools && tools->t == J_ARR && tools->n) {
                put_span(v, "[AVAILABLE_TOOLS]"); json_dump(&v->out, tools, 0); put_span(v, "[/AVAILABLE_TOOLS]");
            }
            put_span(v, "[MODEL_SETTINGS]");
            put(v, "{\"reasoning_effort\": \""); put(v, effort); put(v, "\"}");
            put_span(v, "[/MODEL_SETTINGS]");
            *emitted = 1;
        }
        put_span(v, "[INST]"); content(v, json_get(m, "content"), 0); put_span(v, "[/INST]");
    } else if (!strcmp(r, "assistant")) {
        const Json* c = json_get(m, "content");
        const int empty = !c || c->t == J_NULL || (c->t == J_STR && !c->s[0]) || (c->t == J_ARR && !c->n);
        const Json* tc = json_get(m, "tool_calls");
        if (empty && !(tc && tc->t == J_ARR && tc->n))
            fail(v, "Assistant message must have a string or a list of chunks in content or a list of tool calls.");
        content(v, c, 1);
        assistant_tool_calls(v, tc);
        put_span(v, "</s>");
    } else if (!strcmp(r, "tool")) {
        put_span(v, "[TOOL_RESULTS]"); content(v, json_get(m, "content"), 0); put_span(v, "[/TOOL_RESULTS]");
    } else if (!strcmp(r, "system")) {
        put_span(v, "[SYSTEM_PROMPT]"); content(v, json_get(m, "content"), 0); put_span(v, "[/SYSTEM_PROMPT]");
    } else fail(v, "Only user, assistant, system and tool roles are supported, got %s.", r);
}

static char* v15_render(const Json* messages, const Json* tools, const CtOpts* o, CtSpan** spans, int* nspans,
                        char* err, int errlen) {
    V15 v;
    memset(&v, 0, sizeof v);
    v.err = err;
    v.errlen = errlen;
    const char* effort = o && o->effort ? o->effort : "high";
    if (err && errlen) err[0] = 0;
    if (strcmp(effort, "low") && strcmp(effort, "high") && strcmp(effort, "max")) {
        snprintf(err, (size_t) errlen, "reasoning_effort must be one of \"low\", \"high\", \"max\"");
        return NULL;
    }
    if (!messages || messages->t != J_ARR || !messages->n) { snprintf(err, (size_t) errlen, "messages must be a non-empty list"); return NULL; }
    const char* r0 = role_of(messages->v[0]);
    if (strcmp(r0, "user") && strcmp(r0, "system")) {
        snprintf(err, (size_t) errlen, "Conversation must start with a user or system message, got %s.", r0);
        return NULL;
    }
    buf_puts(&v.out, "");
    put_span(&v, "<s>");
    int emitted = 0;
    for (int i = 0; i < messages->n && !v.failed;) {
        const char* r = role_of(messages->v[i]);
        if (!strcmp(r, "system") || !strcmp(r, "tool")) {
            one_message(&v, messages->v[i], tools, effort, &emitted);
            ++i;
            continue;
        }
        int j = i + 1;
        while (j < messages->n && !strcmp(role_of(messages->v[j]), r)) ++j;
        Json* g = json_new(J_ARR);
        for (int k = i; k < j; ++k) json_push(g, json_copy(messages->v[k]));
        Json* merged = merge_group(&v, g);
        json_free(g);
        if (!v.failed) one_message(&v, merged, tools, effort, &emitted);
        json_free(merged);
        i = j;
    }
    if (v.failed) { free(v.out.p); free(v.spans); return NULL; }
    if (spans) { *spans = v.spans; *nspans = v.nspans; }
    else free(v.spans);
    return buf_take(&v.out);
}

char* ct_render_mistral(const Json* messages, const Json* tools, const CtOpts* o, char* err, int errlen) {
    return v15_render(messages, tools, o, NULL, NULL, err, errlen);
}
char* ct_render_mistral_spans(const Json* messages, const Json* tools, const CtOpts* o, CtSpan** spans, int* nspans,
                              char* err, int errlen) {
    if (spans) *spans = NULL;
    if (nspans) *nspans = 0;
    return v15_render(messages, tools, o, spans, nspans, err, errlen);
}
void ct_spans_free(CtSpan* spans) { free(spans); }

// OpenAI request messages -> the template's input for v15.  Content chunk lists stay lists (the template joins them),
// developer becomes system, and the JSON-string tool arguments become objects.
int ct_normalize_mistral(Json* messages, char* err, int errlen) {
    if (!messages || messages->t != J_ARR) { snprintf(err, (size_t) errlen, "messages must be a list"); return -1; }
    for (int i = 0; i < messages->n; ++i) {
        Json* m = messages->v[i];
        if (m->t != J_OBJ) { snprintf(err, (size_t) errlen, "messages[%d] must be an object", i); return -1; }
        const char* role = role_of(m);
        if (!strcmp(role, "developer")) { json_set(m, "role", json_str("system")); role = "system"; }
        if (!strcmp(role, "assistant")) {
            Json* calls = json_get(m, "tool_calls");
            for (int k = 0; calls && calls->t == J_ARR && k < calls->n; ++k) {
                Json* fn = json_get(calls->v[k], "function");
                Json* args = json_get(fn, "arguments");
                if (!args || args->t != J_STR) continue;
                Json* parsed = args->s[0] ? json_parse(args->s, strlen(args->s), NULL, 0) : json_new(J_OBJ);
                if (!parsed || parsed->t != J_OBJ) {
                    json_free(parsed);
                    snprintf(err, (size_t) errlen, "messages[%d].tool_calls[%d].function.arguments is not a JSON object", i, k);
                    return -1;
                }
                json_set(fn, "arguments", parsed);
            }
        }
    }
    return 0;
}
