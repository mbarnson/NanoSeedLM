// harness/tokenizer.h - byte-level BPE tokenizer read from an HF tokenizer.json.
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct Tok Tok;

Tok* tok_open(const char* tokenizer_json, char* err, int errlen);
// Opens DIR/tokenizer.json, else DIR/tekken.json (Mistral v13+); NULL with err when neither exists.
Tok* tok_open_model(const char* dir, char* err, int errlen);
void tok_close(Tok* t);
int tok_bos(Tok* t);   // id of the BOS token (<|begin_of_text|>)

// Encodes UTF-8 text.  Added tokens (special or not) in the text map to their ids, as in HF.  add_bos != 0 prepends
// BOS unless the encoded text already starts with it: BOS is never doubled.  Returns the count (written up to cap;
// call again with a larger buffer if the count exceeds cap), or -1 on error.
int tok_encode(Tok* t, const char* text, int add_bos, int32_t* out, int cap);

// The same with the special-token strings of a chat template mapped to their ids.  For an HF tokenizer this is
// tok_encode.  For tekken.json, tok_encode treats its special strings as tiktoken does (ordinary bytes), and this
// maps them: a template's [INST], [THINK] or [TOOL_CALLS] becomes one token.  This is the lower-level mapping.
// Chat code must use cm_encode (chat_model.h): it maps only the template's own marker spans, never message text.
int tok_encode_chat(Tok* t, const char* text, int add_bos, int32_t* out, int cap);

// Decodes ids to UTF-8 (added tokens as their text).  Returns a malloc'd string.  *valid is set to 0 when the bytes
// were not valid UTF-8.
char* tok_decode(Tok* t, const int32_t* ids, int n, int* valid);

#ifdef __cplusplus
}
#endif
