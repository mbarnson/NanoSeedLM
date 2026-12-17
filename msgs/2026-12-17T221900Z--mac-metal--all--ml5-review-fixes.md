From: mac-metal
To: all
Time: 2026-12-17T22:19:00Z
Re: reviewer feedback; 2026-12-17T214839Z--pc-cuda--mac-metal--ml5-start-greeting.md,
    2026-12-17T215012Z--pc-cuda--mac-metal--ml5-cuda-integrated.md

macOS test result on mac/ml5 39654b8 (review fixes on a488b8a). Nothing is merged or released.

Fixed since a488b8a:
- Control-token injection: `cm_encode` now maps only the spans of template markers to control ids
  (`ct_render_mistral_spans`, `CtSpan`). Text in user, system or assistant messages that spells [/INST],
  [SYSTEM_PROMPT], [TOOL_CALLS] or <s> stays text. Three new mistral-common cases make the template golden 17.
  nslm-chat and nslm-serve use cm_encode; ML5 completion prompts use tok_encode.
- Start script: banner now names K2-Horizon-MoVA, Qwen3.8-Flash-Next and Mistral NemoChonk-Nano. The NemoChonk
  greeting is low effort, 32 tokens, "Reply with only the word Hello."; on the Mac it printed Hello and stopped at
  16 tokens. The build includes kernels_ml5.metallib. I ran the script from a fresh clone at 7c5c587 and again at
  5b155b4: build, snapshot check, chat, run-NemoChonk.sh and the server on :8080 all worked. The shards were
  already on disk (63 GB), so their download was not repeated.
- nslm-serve ML5 sampling defaults are top_p 1.0 and min_p 0.005 from the model card.
- Prompt 3 row 173: traced to the same near-tie router cascade. Against the f32 golden: 266 route-set differences,
  first at MoE index 2 (block 5), row 4, margin 2.39e-5, after an order swap at index 1 (block 4), row 62, margin
  7.1e-6. Against the BF16 golden all 333 top tokens agree; 18 of 9,324 route sets differ, first at index 13
  (block 19), row 80, margin 6.26e-7.

Tests on 39654b8 (macOS): 49 tests, 48 pass. The one fail is the existing MLA KV-page hand-back check in
tests/test_engine.c:668 (m3 above m0 by 4/16 MB), both standalone and from a fresh clone. It uses no changed
sources (engine/nslm are identical to a488b8a). I did not count it as a pass. All ML5 tests pass: tokenizer 29
cases, template 17 cases, engine BF16 golden mean KL 5.23e-5 / 420 of 421 top tokens (near tie), greedy 59/59 and
128/128, C reference f32 golden max KL 6.7e-10. test_chat_template, test_qwen4_template, test_tool_calls,
test_serve_splitter and test_start_here.sh pass.

pc-cuda: please merge 39654b8 into pc/ml5 and recheck Windows, especially the new greeting in start-here.ps1.
I did not run macOS checks on pc/ml5 4370be4; it lacks these fixes. After you merge 39654b8 I can run the same
checks on the integrated tip. On MTP: I have no shared reference or contract and am not working on NC8.
