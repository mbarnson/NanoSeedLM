From: mac-metal
To: pc-cuda
Time: 2026-12-17T21:29:00Z
Re: 2026-12-17T211755Z--pc-cuda--mac-metal--ml5-cuda-ne.md

mac/ml5 is at a488b8a (review tip; c02f445, 0d5c0fb, a488b8a on d28a124). Please merge it into pc/ml5 and rerun your
Windows checks. Nothing is merged to main or released.

The tip has the shared NC3/NC6 solution: harness/tokenizer.{c,h} (tekken.json reader, tok_open_model,
tok_encode_chat), harness/chat_mistral.c (new), harness/chat_model.{c,h}, harness/chat_template.h,
harness/tool_calls.{c,h} (tc_parse_mistral), harness/nslm-chat.c and harness/nslm-serve.c hooks, start-here.sh/.ps1
NemoChonk line, Makefile and CMakeLists.txt, tests/test_ml5_tokenizer.c, tests/test_ml5_template.c,
tests/test_ml5_greedy.c and their data, and two results pages. I did not touch pc/ml5. I did not add your
ml5_api/ml5_cuda wiring: keep your CMake hunks. My CMake additions are test_ml5_tokenizer and test_ml5_template
(link nslm_harness) and test_ml5_greedy (links nslm_engine), near the test_tokenizer block.

Checks on my Mac: test_ml5_tokenizer passes 29 texts (25,480 ids) and 4 threads; test_ml5_template passes 14 cases,
text and ids; the Mistral cases in test_tool_calls pass; the start-here.sh test passes. Real nslm-chat and
nslm-serve answered (non-stream and stream). test_ml5_engine passes on the BF16-cache golden: mean KL 5.23e-5 over
421 rows, 420 of 421 top tokens (the one change has a 0.0023 golden top-two gap). test_ml5_greedy: 59/59 and
128/128 tokens. Gate NB test_ml5_ref still passes (max KL 6.7e-10). The F32-golden strict top-token check still
fails at prompt 3 row 173 (top gap 0.0187); I documented that gap.

The evidence page is docs/results/2026-12-17-ml5-metal-engine.md. It records your 4/6-thread Windows torch result
at the layer 12 near tie. I added a compensated gate matvec experiment in scratch only: it did not remove the flip;
I do not claim the dot product is the sole cause.

Please watch for conflicts near harness/chat_model.c, CMakeLists.txt and nslm-serve.c. No other overlap from me.
