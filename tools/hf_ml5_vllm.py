# tools/hf_ml5_vllm.py - plan nemochonk-nano, gate NA item 4: Mistral's vLLM fork on one HF Jobs H200 scores our
# prompts, and we compare its log-probs with the golden (tools/ml5_golden.py).  The job writes its results to its log
# only (lines ML5REF and ML5GREEDY); nothing is uploaded.
#   python tools/hf_ml5_vllm.py run out/ml5/prompts.json [--flavor h200] [--timeout 90m]   (starts the job, detached)
#   hf jobs logs JOB > out/ml5/vllm.log
#   python tools/hf_ml5_vllm.py compare out/ml5/vllm.log out/ml5/golden.safetensors [out/ml5/greedy.txt]
import base64
import json
import math
import subprocess
import sys

IMAGE = "vllm/vllm-openai:nightly-5443de9e975463966b139b7d0432f074b3f0cfc2"   # the fork's precompiled base
FORK = "https://github.com/mistral/Mistral5-NemoChonk-Preview.git"
FORK_SHA = "16916ca8d880553d3fa46e40715654c1b6d2f2c3"
BASE_SHA = "5443de9e975463966b139b7d0432f074b3f0cfc2"
MODEL, REVISION = "mistralai/NemoChonk-Nano-95B-A7B-Preview", "9cd610c3f4de49ebdaed5ca745acee74757713d6"

JOB_SH = f"""set -euxo pipefail
nvidia-smi
command -v git || (apt-get update -qq && apt-get install -y -qq git)
git clone --depth 1 {FORK} /tmp/fork
cd /tmp/fork
[ "$(git rev-parse HEAD)" = {FORK_SHA} ] || (git fetch --depth 1 origin {FORK_SHA} && git checkout -q {FORK_SHA})
pip install -q 'setuptools>=78.1.1,<81.0.0' 'setuptools-rust>=1.9.0,<1.14'
VLLM_USE_PRECOMPILED=1 VLLM_PRECOMPILED_WHEEL_COMMIT={BASE_SHA} pip install -q -e . --no-build-isolation
cd /tmp
echo "$ML5_PY" | base64 -d > run.py
python3 run.py
"""

RUN_PY = f"""import json, os, time


def main():   # vLLM's engine process imports this module (spawn): all the work stays under the __main__ guard
    t0 = time.time()
    from huggingface_hub import snapshot_download   # the fork reads the shards' headers from a local folder (fp8_scales.py)
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    lists = json.loads(os.environ["ML5_IDS"])
    path = snapshot_download("{MODEL}", revision="{REVISION}", local_dir="/tmp/model")
    print(f"ML5 downloaded in {{time.time() - t0:.0f}} s", flush=True)
    llm = LLM(model=path, tokenizer_mode="mistral", config_format="mistral", load_format="mistral", max_model_len=4096,
              enforce_eager=True, max_logprobs=20, gpu_memory_utilization=0.90, limit_mm_per_prompt={{"image": 0}})
    print(f"ML5 loaded in {{time.time() - t0:.0f}} s", flush=True)
    sp = SamplingParams(max_tokens=1, temperature=0.0, logprobs=20, prompt_logprobs=20, detokenize=False)
    for i, o in enumerate(llm.generate([TokensPrompt(prompt_token_ids=ids) for ids in lists], sp)):
        # prompt_logprobs[t] predicts token t from tokens < t; the generated token's log-probs follow the last row
        rows = [{{k: v.logprob for k, v in d.items()}} for d in o.prompt_logprobs[1:]]
        rows.append({{k: v.logprob for k, v in o.outputs[0].logprobs[0].items()}})
        print("ML5REF " + json.dumps({{"prompt": i, "rows": rows}}), flush=True)
    g = llm.generate([TokensPrompt(prompt_token_ids=ids) for ids in lists[:3]], SamplingParams(max_tokens=160, temperature=0.0))
    for i, o in enumerate(g):
        print("ML5GREEDY " + json.dumps({{"prompt": i, "ids": list(o.outputs[0].token_ids), "text": o.outputs[0].text}}), flush=True)
    print(f"ML5 done in {{time.time() - t0:.0f}} s", flush=True)


if __name__ == "__main__":
    main()
"""


def run(prompts, flavor, timeout):
    ids = json.load(open(prompts))["ids"]
    b64 = lambda s: base64.b64encode(s.encode()).decode()
    cmd = ["hf", "jobs", "run", "--flavor", flavor, "--timeout", timeout, "--secrets", "HF_TOKEN", "-d",
           "-e", "ML5_IDS=" + json.dumps(ids, separators=(",", ":")), "-e", "ML5_SH=" + b64(JOB_SH), "-e", "ML5_PY=" + b64(RUN_PY),
           IMAGE, "bash", "-c", 'echo "$ML5_SH" | base64 -d > /tmp/job.sh && bash /tmp/job.sh']
    subprocess.run(cmd, check=True)


def compare(log, golden, greedy=None):
    import torch
    from safetensors.torch import load_file
    g = load_file(golden)
    ref, gen = {}, {}
    lines, buf = [], ""
    for raw in open(log, errors="replace"):   # HF's job logs cut lines at 16384 characters: join the pieces
        raw = raw.rstrip("\n")
        if buf and not raw:   # an empty line inside a cut record
            continue
        buf += raw
        if len(raw) != 16384:
            lines.append(buf)
            buf = ""
    for line in lines + ([buf] if buf else []):
        i = line.find("ML5REF ")
        if i >= 0:
            d = json.loads(line[i + 7:])
            ref[d["prompt"]] = d["rows"]
        i = line.find("ML5GREEDY ")
        if i >= 0:
            d = json.loads(line[i + 10:])
            gen[d["prompt"]] = d
    same = total = 0
    for p in sorted(ref):
        lp = torch.log_softmax(g[f"logits{p}"].double(), -1)
        rows = ref[p]
        assert len(rows) == lp.shape[0], (p, len(rows), lp.shape)
        kls, mass = [], []
        for t, row in enumerate(rows):
            ids = torch.tensor([int(k) for k in row])
            lv = torch.tensor(list(row.values()), dtype=torch.float64)
            pv = lv.exp()   # the top 20 of vLLM (and the prompt token); the rest of its mass is not in the log
            kls.append(float((pv * (lv - lp[t, ids])).sum()))
            mass.append(float(pv.sum()))
            same += int(ids[lv.argmax()]) == int(lp[t].argmax())
            total += 1
        kls.sort()
        print(f"prompt {p} ({len(rows)} rows): KL over vLLM's top 20, mean {sum(kls) / len(kls):.5f}, median "
              f"{kls[len(kls) // 2]:.5f}, max {kls[-1]:.5f}; top-20 mass {min(mass):.3f} to {max(mass):.3f}")
    print(f"top token the same at {same} of {total} positions ({100 * same / max(total, 1):.1f}%)")
    if greedy:
        mine = [json.loads(l)["greedy"] for l in open(greedy) if l.startswith("{")]
        for p in sorted(gen):
            a, b = gen[p]["ids"], mine[p]
            n = next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), min(len(a), len(b)))
            print(f"greedy {p}: vLLM {len(a)} tokens, golden {len(b)}; the same for the first {n} tokens")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "run":
        fl = a[a.index("--flavor") + 1] if "--flavor" in a else "h200"
        to = a[a.index("--timeout") + 1] if "--timeout" in a else "90m"
        run(a[1], fl, to)
    elif a[0] == "compare":
        compare(a[1], a[2], a[3] if len(a) > 3 else None)
