"""Smoke test the running local NemoChonk text server with the OpenAI Python SDK.

    nslm-serve --model SNAPSHOT --model-id NemoChonk-Nano-95B-A7B-Preview --ctx 4096
    python tools/ml5_serve_check.py [--port 8080]

Needs openai and requests. Uses NSLM_API_KEY when set. No external requests.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
import time

from openai import BadRequestError, OpenAI
import requests


def check(port):
    url = f"http://127.0.0.1:{port}"
    model = "NemoChonk-Nano-95B-A7B-Preview"
    key = os.getenv("NSLM_API_KEY") or "local"
    headers = {"Authorization": f"Bearer {key}"}
    client = OpenAI(base_url=url + "/v1", api_key=key, max_retries=0, timeout=240)
    requests.get(url + "/health", headers=headers, timeout=10).raise_for_status()
    assert model in [m.id for m in client.models.list().data]
    args = dict(model=model, temperature=0)
    chat = dict(**args, messages=[dict(role="user", content="What is 2+2? Reply only with the digit.")],
                reasoning_effort="low", max_completion_tokens=128)
    answer = client.chat.completions.create(**chat)
    choice = answer.choices[0]
    assert choice.finish_reason == "stop" and choice.message.content.strip() == "4"
    assert answer.usage.prompt_tokens == 28 and answer.usage.completion_tokens > 0
    started = time.monotonic()
    text = reasoning = ""
    finish = None
    for chunk in client.chat.completions.create(**chat, stream=True):
        if not chunk.choices:
            continue
        result = chunk.choices[0]
        text += result.delta.content or ""
        reasoning += getattr(result.delta, "reasoning_content", None) or ""
        finish = result.finish_reason or finish
    assert text == choice.message.content and reasoning and finish == "stop"
    assert "[THINK]" not in reasoning and "[/THINK]" not in reasoning
    print(f"Chat and stream agree. Stream took {time.monotonic() - started:.2f} s.")
    for messages in ([], [dict(role="user", content="hello " * 5000)]):
        try:
            client.chat.completions.create(**args, messages=messages, max_tokens=2)
        except BadRequestError:
            continue
        raise AssertionError("invalid messages accepted")

    def complete(country):
        prompt = f"The capital of {country} is"
        r = client.completions.create(**args, prompt=prompt, max_tokens=4, stop=["."])
        assert r.choices[0].text.strip() == {"France": "Paris", "Italy": "Rome"}[country]
        assert r.choices[0].finish_reason == "stop"

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(complete, ("Italy", "France")))
    body = dict(**args, prompt="The capital of France is", max_tokens=2, stream=True)
    response = requests.post(url + "/v1/completions", json=body, headers=headers, timeout=120)
    response.raise_for_status()
    assert response.headers["Content-Type"].startswith("text/event-stream")
    assert "Paris" in response.text and response.text.rstrip().endswith("data: [DONE]")
    print("Invalid requests rejected, queued completions correct, SSE terminated.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8080)
    check(parser.parse_args().port)
