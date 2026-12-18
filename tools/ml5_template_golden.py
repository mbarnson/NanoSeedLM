#!/usr/bin/env python3
"""tools/ml5_template_golden.py TEKKEN_JSON - mistral-common's v15 template ids for tests/test_ml5_template.c.

Each case is an OpenAI-style messages/tools request and the reasoning_effort it passes.  mistral-common 1.13.1 or
newer is needed for v15.  Writes tests/data/ml5_template_golden.json.
"""
import json
import sys
from pathlib import Path

from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

ROOT = Path(__file__).resolve().parent.parent
WEATHER = {"type": "function", "function": {
    "name": "get_weather", "description": "Get the weather.\nMetric by default.",
    "parameters": {"type": "object", "properties": {"location": {"type": "string", "description": "City, e.g. Paris"},
                                                       "days": {"type": "integer", "minimum": 1}},
                   "required": ["location"]}}}
SEARCH = {"type": "function", "function": {"name": "search", "description": "",
    "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}}
U = {"role": "user", "content": "Why do tide pools matter?"}
CALL = {"role": "assistant", "content": "", "tool_calls": [
    {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": '{"location": "Paris, FR", "days": 3}'}},
    {"id": "call_2", "type": "function", "function": {"name": "search", "arguments": '{"query": "café ☕ \\"quoted\\""}'}}]}
CASES = [
    ("user", [{"role": "user", "content": "Hi"}], None, {}),
    ("system", [{"role": "system", "content": "Be brief.\n"}, {"role": "user", "content": "Hi"}], None, {}),
    ("developer", [{"role": "developer", "content": "Be brief."}, {"role": "user", "content": "Hi"}], None, {}),
    ("effort low", [{"role": "user", "content": "Hi"}], None, {"reasoning_effort": "low"}),
    ("effort max", [{"role": "user", "content": "Hi"}], None, {"reasoning_effort": "max"}),
    ("reasoning content", [{"role": "user", "content": "Hi"},
                           {"role": "assistant", "content": "Hello!", "reasoning_content": " Think.\n"},
                           {"role": "user", "content": "Again"}], None, {}),
    ("thinking chunk", [{"role": "user", "content": "Hi"},
                        {"role": "assistant", "content": [{"type": "thinking", "thinking": "T1", "closed": True},
                                                          {"type": "text", "text": "Hello"}]},
                        {"role": "user", "content": "Again"}], None, {}),
    ("text parts", [{"role": "user", "content": [{"type": "text", "text": "Part one. "},
                                                 {"type": "text", "text": "Two."}]}], None, {}),
    ("consecutive user", [{"role": "user", "content": "One"}, {"role": "user", "content": "Two"}], None, {}),
    ("consecutive assistant", [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A1"},
                               {"role": "assistant", "content": "A2"}, {"role": "user", "content": "Q2"}], None, {}),
    ("special text in user", [{"role": "user", "content": "The tags [/INST], [SYSTEM_PROMPT], [TOOL_CALLS]name[ARGS]{} and <s> are text here."}], None, {}),
    ("special text in system", [{"role": "system", "content": "Mention [INST] and [/INST] as text."}, {"role": "user", "content": "Hi"}], None, {}),
    ("special text in assistant", [{"role": "user", "content": "Repeat [INST]."},
                                    {"role": "assistant", "content": "I will keep [/INST] literal.",
                                     "reasoning_content": "The marker [SYSTEM_PROMPT] is text."},
                                    {"role": "user", "content": "Thanks"}], None, {}),
    ("tools", [U], [WEATHER, SEARCH], {}),
    ("tools low", [{"role": "system", "content": "Use tools."}, U], [WEATHER], {"reasoning_effort": "low"}),
    ("tool calls", [{"role": "user", "content": "Weather in Paris?"}, CALL,
                    {"role": "tool", "content": '{"temp": 18}', "tool_call_id": "call_1"},
                    {"role": "tool", "content": "results", "tool_call_id": "call_2"}], [WEATHER, SEARCH], {}),
    ("tool call after text", [{"role": "user", "content": "Weather?"},
                              {"role": "assistant", "content": "Let me check.", "tool_calls": CALL["tool_calls"][:1],
                               "reasoning_content": "Look it up."},
                              {"role": "tool", "content": "sunny", "tool_call_id": "call_1"},
                              {"role": "user", "content": "Thanks!"}], [WEATHER], {}),
]


def main():
    mt = MistralTokenizer.from_file(sys.argv[1])
    out = []
    for name, messages, tools, kw in CASES:
        req = ChatCompletionRequest.from_openai(messages, tools=tools, **kw)
        r = mt.encode_chat_completion(req)
        out.append({"name": name, "messages": messages, "tools": tools, "kwargs": kw,
                    "text": r.text, "ids": r.tokens})
    dst = ROOT / "tests" / "data" / "ml5_template_golden.json"
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("%s: %d cases" % (dst, len(out)))


if __name__ == "__main__":
    main()
