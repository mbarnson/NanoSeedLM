// tests/test_ml5_template.c - harness/chat_mistral.c and the tekken reader against mistral-common's v15 prompts
// (tests/data/ml5_template_golden.json, tools/ml5_template_golden.py): text and token ids, including message text
// that spells control tokens ([INST], [SYSTEM_PROMPT], [THINK]) and must stay text.
//   test_ml5_template [ML5_DIR]      (or ML5_DIR=DIR; skipped without a tekken.json)
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "chat_model.h"
#include "chat_template.h"
#include "json.h"
#include "tokenizer.h"

int main(int argc, char** argv) {
    const char* dir = argc > 1 ? argv[1] : getenv("ML5_DIR");
    if (!dir) { printf("SKIP: no model folder (ML5_DIR)\n"); return 77; }
    char err[512] = "";
    Tok* tok = tok_open_model(dir, err, sizeof err);
    if (!tok) { printf("SKIP: %s\n", err); return 77; }
    FILE* f = fopen("tests/data/ml5_template_golden.json", "rb");
    if (!f) { printf("FAIL: tests/data/ml5_template_golden.json missing\n"); return 1; }
    fseek(f, 0, SEEK_END);
    const long len = ftell(f);
    fseek(f, 0, SEEK_SET);
    char* js = (char*) malloc((size_t) len + 1);
    const size_t got = fread(js, 1, (size_t) len, f);
    fclose(f);
    js[got] = 0;
    Json* cases = json_parse(js, got, err, sizeof err);
    free(js);
    if (!cases) { printf("FAIL: golden: %s\n", err); return 1; }
    int fails = 0;
    ChatModel cm;
    cm_init_ml5(&cm);
    for (int i = 0; i < cases->n; ++i) {
        const Json* c = cases->v[i];
        const Json* kw = json_get(c, "kwargs");
        Json* msgs = json_copy(json_get(c, "messages"));
        if (ct_normalize_mistral(msgs, err, sizeof err)) {
            printf("FAIL %s: normalize: %s\n", json_gets(c, "name"), err);
            ++fails; json_free(msgs); continue;
        }
        CtOpts o;
        memset(&o, 0, sizeof o);
        o.effort = json_gets(kw, "reasoning_effort");
        o.add_generation_prompt = 1;
        err[0] = 0;
        char* text = ct_render_mistral(msgs, json_get(c, "tools"), &o, err, sizeof err);
        const char* want = json_gets(c, "text");
        if (!text || !want || strcmp(text, want)) {
            ++fails;
            printf("FAIL %s: text\n  want %s\n  got  %s\n", json_gets(c, "name"), want ? want : "(null)", text ? text : err);
        } else {
            int32_t* eids = NULL;
            int en = 0;
            if (cm_encode(&cm, msgs, json_get(c, "tools"), &o, tok, &eids, &en, err, sizeof err)) {
                ++fails;
                printf("FAIL %s: ids: %s\n", json_gets(c, "name"), err);
            } else {
                const Json* wi = json_get(c, "ids");
                int same = en == wi->n;
                for (int k = 0; same && k < en; ++k) same = eids[k] == wi->v[k]->i;
                if (!same) {
                    ++fails;
                    printf("FAIL %s: ids (%d, want %d)\n  got ", json_gets(c, "name"), en, wi->n);
                    for (int k = 0; k < en && k < 24; ++k) printf("%d ", eids[k]);
                    printf("\n  want ");
                    for (int k = 0; k < wi->n && k < 24; ++k) printf("%lld ", (long long) wi->v[k]->i);
                    printf("\n");
                }
            }
            free(eids);
        }
        free(text);
        json_free(msgs);
    }
    if (fails) printf("test_ml5_template: FAIL: %d of %d cases\n", fails, cases->n);
    else printf("test_ml5_template: %d cases: PASS\n", cases->n);
    json_free(cases); tok_close(tok);
    return fails != 0;
}
