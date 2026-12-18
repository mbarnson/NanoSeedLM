// harness/chat_template.h - K2-Horizon chat_template.jinja in C99: messages, tools and tool calls to the prompt text.
// Tool presentation: markdown (default) or json; tool-call format: xml (default), json or xml_typed.
#pragma once
#include <stddef.h>

#include "json.h"

typedef struct {
    const char* presentation;   // NULL = "markdown"
    const char* call_format;    // NULL = "xml"
    const char* effort;         // NULL = "high" (K2), "xhigh" (Qwen: xhigh, medium or low)
    int add_generation_prompt;
    int no_thinking, no_preserve_thinking;   // Qwen: enable_thinking / preserve_thinking false
} CtOpts;

// The prompt as the template renders it (with BOS), or NULL with the template's error message in err.
char* ct_render(const Json* messages, const Json* tools, const CtOpts* o, char* err, int errlen);
// The same for Qwen3.8-Flash-Next's template (harness/chat_qwen.c); no BOS
char* ct_render_qwen(const Json* messages, const Json* tools, const CtOpts* o, char* err, int errlen);
// The same for Mistral's v15 chat format (harness/chat_mistral.c): [MODEL_SETTINGS], [THINK] and [TOOL_CALLS].
char* ct_render_mistral(const Json* messages, const Json* tools, const CtOpts* o, char* err, int errlen);
// The same text, plus the byte ranges of the special-token strings that the template itself inserted.  A tokenizer
// can then map only those ranges to control ids: text from a message stays text, even when it spells [INST].
typedef struct { size_t off; int len; } CtSpan;
char* ct_render_mistral_spans(const Json* messages, const Json* tools, const CtOpts* o, CtSpan** spans, int* nspans,
                              char* err, int errlen);
void ct_spans_free(CtSpan* spans);

// OpenAI request messages -> the template's input, in place: developer -> system; text-part lists -> text (not for
// tool messages); tool_calls[].function.arguments JSON strings -> objects; an assistant message without a thinking
// field gets one (split from <ifm|think...> tags in its content, else empty).  0, or -1 with err.
int ct_normalize(Json* messages, char* err, int errlen);
// The v15 normalizer: developer -> system and JSON-string tool arguments -> objects.  Content chunk lists stay intact
// because the v15 template joins them itself.
int ct_normalize_mistral(Json* messages, char* err, int errlen);
