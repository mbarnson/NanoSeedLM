# tools/ml5_golden.py - a float32 torch forward of a Mistral Large 5 checkpoint (NemoChonk-Nano-95B-A7B-Preview), and a
# tiny random model in the same format.  Plan docs/plans/2026-12-17-nemochonk-nano.md, step NC1.
#
# The forward follows the vLLM fork mistral/Mistral5-NemoChonk-Preview at 16916ca
# (vllm/models/mistral/mistral_large5/nvidia): model.py (blocks), wide_residual.py (streams), gdp.py (Gated
# DeltaProduct), sparse_mqa.py and indexer.py (sparse MQA), moe.py and mlp.py (latent MoE, clamped ReLU^2).  It keeps
# float32 everywhere; vLLM rounds activations and the streams to BF16.  --mxfp8 emulates vLLM's Blackwell path: each
# weight with a qscale_weight and its input in MXFP8, and the experts' inputs in MXFP8.
#
#   python tools/ml5_golden.py tiny DIR                   a tiny model in DIR, its golden in DIR_golden.safetensors
#   python tools/ml5_golden.py prompts SNAP OUT.json      the token IDs of the NC1 prompts (needs mistral-common)
#   python tools/ml5_golden.py logits SNAP IDS.json OUT.safetensors [--mxfp8]   logits of each ID list
#   python tools/ml5_golden.py nll SNAP IDS.json [--mxfp8]                     mean NLL of each list (gate NA 1)
#   python tools/ml5_golden.py greedy SNAP IDS.json N [--mxfp8]                N greedy tokens after each list (NA 2)
#   python tools/ml5_golden.py agree SNAP IDS.json                             top tokens, BF16 against MXFP8 (NA 3)
#   --kv-bf16: MQA keys and values rounded to BF16, as the engines' cache holds them
#   --w8: only the weights with a qscale_weight in MXFP8, their inputs not (vLLM's Hopper path: HummingMxfp8LinearKernel)
import json
import math
import os
import sys

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from st_pad import pad8  # noqa: E402

E2M1 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6])


def mxfp4(w, s):
    """MXFP4 rows: w U8 [rows, cols / 2] (the even element in the low nibble), s E8M0 U8 [rows, cols / 32]."""
    v = torch.stack((E2M1[(w & 15).long()], E2M1[(w >> 4).long()]), -1).reshape(*s.shape, 32)
    return (v * torch.exp2(s.float() - 127).unsqueeze(-1)).reshape(w.shape[0], -1)


def fp8_weight(w, s):
    """model.quantize_weight_to_mxfp8, back in float: w / s to E4M3 (clamped), times s."""
    m, n = s.shape
    bm, bn = w.shape[0] // m, w.shape[1] // n
    q = (w.view(m, bm, n, bn) / s.view(m, 1, n, 1)).clamp(-448, 448).to(torch.float8_e4m3fn).float()
    return (q * s.view(m, 1, n, 1)).reshape(w.shape)


def fp8_act(x):
    """wide_residual._rms_norm_store's MXFP8: an E8M0 scale per 32 values, amax / 448 rounded up, values to E4M3."""
    y = x.reshape(*x.shape[:-1], -1, 32)
    bits = (y.abs().amax(-1, keepdim=True) / 448).contiguous().view(torch.int32)
    e, mant = (bits >> 23) & 255, bits & 0x7FFFFF
    e8 = (e + ((mant != 0) & ((e != 0) | (mant > 0x400000))).int()).clamp(max=254)
    inv = torch.where(e8 == 0, 0.0, torch.exp2(127 - e8.float()))
    q = (y * inv).clamp(-448, 448).to(torch.float8_e4m3fn).float()
    return (q * torch.exp2(e8.float() - 127)).reshape(x.shape)


class Ckpt:
    """The tensors of a consolidated checkpoint folder (an index and shards, or one consolidated.safetensors)."""

    def __init__(self, d):
        ix = os.path.join(d, "consolidated.safetensors.index.json")
        if os.path.exists(ix):
            self.map = json.load(open(ix))["weight_map"]
        else:
            with safe_open(os.path.join(d, "consolidated.safetensors"), "pt") as f:
                self.map = {k: "consolidated.safetensors" for k in f.keys()}
        self.files = {s: safe_open(os.path.join(d, s), "pt") for s in set(self.map.values())}

    def has(self, k):
        return k in self.map

    def raw(self, k):
        return self.files[self.map[k]].get_tensor(k)


def rms(x, w, eps):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * w


def crelu2(x, c):   # moe.clamped_relu2 / mlp._clamped_relu2: relu(c tanh(x / c))^2
    return torch.relu(c * torch.tanh(x / c)).square()


def l2n(x):   # FLA l2norm: x / sqrt(sum x^2 + 1e-6)
    return x / torch.sqrt(x.square().sum(-1, keepdim=True) + 1e-6)


class ML5:
    def __init__(self, d, mxfp8=False, w8=False, kv_bf16=False):
        self.p = p = json.load(open(os.path.join(d, "params.json")))
        self.ck, self.mxfp8, self.w8, self.w = Ckpt(d), mxfp8, w8 or mxfp8, {}
        self.kv_bf16 = kv_bf16   # keys and values rounded to BF16, as the engines' cache holds them
        self.d, self.eps = p["dim"], p["norm_eps"]
        self.nh, self.hd, self.nkv = p["n_heads"], p["head_dim"], p["n_kv_heads"]
        g = p["gdp"]
        self.gh, self.gdk, self.gdv, self.gK, self.gH = g["n_qk_heads"], g["qk_head_dim"], g["v_head_dim"], g["conv_kernel_size"], g["num_householder"]
        assert g["n_v_heads"] == self.gh and g["output_gate"] == "mamba2" and g["decay"]["activation"] == "softplus"
        assert g["decay"].get("lower_bound") is None
        m = p["moe"]
        self.ne, self.topk, self.rscale = m["num_experts"], m["num_experts_per_tok"], m["routed_scale"]
        assert m["renorm_strategy"] == "NORMALIZED_SIGMOID" and m["router_bias_space"] == "score" and m["shortcut_moe_pos1"]
        assert p["ffn_type"] == "squared_relu" and p["nope"] == "nope" and p["layer_naming_convention"] == "megatron"
        self.clamp = p["squared_relu_tanh_clamp_scale"]
        wr = p["residual"]["wide_residual"]
        self.R, self.forget = wr["num_residuals"], wr["retention"]["max_forget"]
        dsa = p.get("dsa") or {}
        self.ix_topk, self.ix_h, self.ix_d, self.ix_eps = dsa.get("topk", 0), dsa.get("n_heads", 0), dsa.get("head_dim", 0), dsa.get("norm_eps", 1e-6)
        self.blocks = []   # (mixer, ffn, sublayer of the mixer, sublayer of the ffn)
        for i, ch in enumerate(p["hybrid_layer_pattern"]):
            if ch in "M*":
                self.blocks.append([ch, None, i, None])
            else:
                assert ch in "-E" and self.blocks and self.blocks[-1][1] is None
                self.blocks[-1][1], self.blocks[-1][3] = ch, i
        self.indexed = [b[0] == "*" and self.ix_topk > 0 for b in self.blocks]
        if dsa.get("sharing"):   # each '*' sublayer's mode; this plan implements "full" (its own indexer) only
            modes = dsa["sharing"].split(",")
            for b, blk in enumerate(self.blocks):
                if blk[0] == "*":
                    assert modes[blk[2]] == "full", f"indexer sharing {modes[blk[2]]} at sublayer {blk[2]}"

    # -- weights ---------------------------------------------------------------------------------------------------
    def name(self, b, leaf):   # the block's tensor: at the mixer's sublayer, else at the ffn's
        blk = self.blocks[b]
        for i in (blk[2], blk[3]):
            if i is not None and self.ck.has(f"layers.{i}.{leaf}"):
                return f"layers.{i}.{leaf}"
        raise KeyError(f"block {b}: {leaf}")

    def W(self, k):
        if k not in self.w:
            t = self.ck.raw(k).float()
            if self.w8 and k.endswith(".weight") and self.ck.has(k[:-7] + ".qscale_weight"):
                t = fp8_weight(t, self.ck.raw(k[:-7] + ".qscale_weight").float())
            self.w[k] = t
        return self.w[k]

    def lin(self, x, k):   # x @ W^T; with --mxfp8, the input of an MXFP8 weight in MXFP8 too
        if self.mxfp8 and self.ck.has(k[:-7] + ".qscale_weight"):
            x = fp8_act(x)
        return x @ self.W(k).T

    def bw(self, b, leaf):
        return self.W(self.name(b, leaf))

    def blin(self, x, b, leaf):
        return self.lin(x, self.name(b, leaf))

    # -- residual streams (wide_residual.py) -----------------------------------------------------------------------
    def read(self, S, b, logit):   # S [T, R, d]: sum_i sigmoid(read_logit_i) S_i
        return torch.einsum("r,trd->td", torch.sigmoid(self.bw(b, logit)), S)

    def write(self, S, u, b, conn):   # S_i (1 - max_forget sigmoid(-retention_i)) + 2 sigmoid(write_i) u
        ret = 1 - self.forget * torch.sigmoid(-self.bw(b, conn + ".writer.discount.retention_logit"))
        wr = 2 * torch.sigmoid(self.bw(b, conn + ".writer.write_logit"))
        return S * ret[None, :, None] + u[:, None, :] * wr[None, :, None]

    # -- Gated DeltaProduct (gdp.py) -------------------------------------------------------------------------------
    def gdp(self, b, x, st):
        T, H, dk, dv, nh, K = x.shape[0], self.gh, self.gdk, self.gdv, self.gH, self.gK
        A = "attention."
        raw = torch.cat([self.blin(x, b, A + "wq.weight"), self.blin(x, b, A + "wk.weight"), self.blin(x, b, A + "wv.weight")], -1)
        z = self.blin(x, b, A + "wo_gate.weight")
        a = self.blin(x, b, A + "w_decay.weight")
        bl = self.blin(x, b, A + "w_beta.weight")
        cw = torch.cat([self.bw(b, A + c + "_conv1d.weight") for c in "qkv"], 0)   # [C, K]
        if "conv" not in st:
            st["conv"] = torch.zeros(K - 1, raw.shape[1])
            st["S"] = torch.zeros(H, dk, dv)
        win = torch.cat([st["conv"], raw], 0)   # causal_conv1d: out[t] = sum_j w[:, j] in[t - (K - 1) + j]
        cv = sum(cw[:, j] * win[j:j + T] for j in range(K))
        cv = F.silu(cv)
        st["conv"] = win[T:]
        q, k, v = cv.split([H * dk, H * nh * dk, H * nh * dv], -1)
        q = l2n(q.view(T, H, dk)) * dk ** -0.5
        k = l2n(k.view(T, H, nh, dk))
        v = v.view(T, H, nh, dv)
        g = -torch.exp(self.bw(b, A + "decay.A_log")) * F.softplus(a + self.bw(b, A + "decay.dt_bias"))   # [T, H]
        beta = torch.sigmoid(bl).view(T, H, nh)
        S, o = st["S"], torch.empty(T, H, dv)
        for t in range(T):   # the decay, then the token's Householder steps (gated delta rule), then q reads
            S = S * torch.exp(g[t])[:, None, None]
            for s in range(nh):
                kk, vv = k[t, :, s], v[t, :, s]
                S = S + beta[t, :, s, None, None] * kk[:, :, None] * (vv - torch.einsum("hkv,hk->hv", S, kk))[:, None, :]
            o[t] = torch.einsum("hkv,hk->hv", S, q[t])
        st["S"] = S
        y = o * F.silu(z.view(T, H, dv))   # RMSNormGated, norm_before_gate=False, a group per head
        y = rms(y, self.bw(b, A + "o_norm.weight").view(H, dv), self.eps).reshape(T, H * dv)
        return self.blin(y, b, A + "wo.weight")

    # -- sparse MQA and its indexer (sparse_mqa.py, indexer.py) ----------------------------------------------------
    def selection(self, b, x, st, pos0):
        """For each new token, the keys it attends: None (all earlier keys) or a bool mask over the cache.  Equal scores
        go to the lower key (pc-cuda, 2026-12-17: torch.topk breaks the relu's zero ties differently on each platform)."""
        A = "attention.indexer."
        T, h, d = x.shape[0], self.ix_h, self.ix_d
        qn = F.layer_norm(x, (x.shape[1],), self.bw(b, A + "q_input_norm.weight"), self.bw(b, A + "q_input_norm.bias"), self.ix_eps)
        q = self.blin(qn, b, A + "wq_b.weight").view(T, h, d)
        k = F.layer_norm(self.blin(x, b, A + "wk.weight"), (d,), self.bw(b, A + "k_norm.weight"), self.bw(b, A + "k_norm.bias"), self.ix_eps)
        w = self.blin(x, b, A + "weights_proj.weight") * d ** -0.5 * h ** -0.5
        st["IK"] = torch.cat([st.get("IK", torch.zeros(0, d)), k], 0)
        sc = torch.einsum("th,ths->ts", w, torch.relu(torch.einsum("thd,sd->ths", q, st["IK"])))   # fp8_mqa_logits
        masks = []
        for t in range(T):
            n = pos0 + t + 1
            if n <= self.ix_topk:
                masks.append(None)
                continue
            m = torch.zeros(st["IK"].shape[0], dtype=torch.bool)
            m[torch.argsort(sc[t, :n], descending=True, stable=True)[:self.ix_topk]] = True   # ties: the lower key
            masks.append(m)
        return masks

    def mqa(self, b, x, st, pos0):
        T, nh, hd = x.shape[0], self.nh, self.hd
        A = "attention."
        q = self.blin(x, b, A + "wq.weight").view(T, nh, hd)
        k, v = self.blin(x, b, A + "wk.weight"), self.blin(x, b, A + "wv.weight")
        if self.kv_bf16:
            k, v = k.to(torch.bfloat16).float(), v.to(torch.bfloat16).float()
        st["K"] = torch.cat([st.get("K", torch.zeros(0, hd)), k], 0)
        st["V"] = torch.cat([st.get("V", torch.zeros(0, hd)), v], 0)
        assert self.nkv == 1
        sel = self.selection(b, x, st, pos0) if self.indexed[b] else [None] * T
        o = torch.empty(T, nh, hd)
        for t in range(T):
            n = pos0 + t + 1
            s = torch.einsum("hd,sd->hs", q[t], st["K"][:n]) * hd ** -0.5
            if sel[t] is not None:
                s = s.masked_fill(~sel[t][:n], float("-inf"))
            o[t] = torch.softmax(s, -1) @ st["V"][:n]
        return self.blin(o.reshape(T, nh * hd), b, A + "wo.weight")

    # -- FFNs (moe.py, mlp.py) -------------------------------------------------------------------------------------
    def dense(self, b, x):
        return self.blin(crelu2(self.blin(x, b, "ffn.ffn.w1.weight"), self.clamp), b, "ffn.ffn.w2.weight")

    def expert(self, b, e):
        k = self.name(b, f"experts.{e}.w1.weight")[:-len("w1.weight")]
        return (mxfp4(self.ck.raw(k + "w1.weight"), self.ck.raw(k + "w1.weight_scale")),
                mxfp4(self.ck.raw(k + "w2.weight"), self.ck.raw(k + "w2.weight_scale")))

    def route(self, b, xs):   # moe.sigmoid_bias_routing: top k of sigmoid + bias, weights renormalised times routed_scale
        sc = torch.sigmoid(self.blin(xs, b, "gate.weight"))
        ids = torch.argsort(sc + self.bw(b, "router_biases"), dim=-1, descending=True, stable=True)[:, :self.topk]   # ties: the lower
        wt = sc.gather(1, ids)
        return ids, wt / wt.sum(-1, keepdim=True) * self.rscale

    def moe(self, b, xf, xs, trace):
        ids, wt = self.route(b, xs)
        if trace is not None:
            trace.append(ids)
        lat = self.blin(xs, b, "routed_expert_down_proj.weight")
        y = torch.zeros_like(lat)
        for e in ids.unique().tolist():
            tok, slot = (ids == e).nonzero(as_tuple=True)
            w1, w2 = self.expert(b, e)
            xin = fp8_act(lat[tok]) if self.mxfp8 else lat[tok]
            h = crelu2(xin @ w1.T, self.clamp)
            if self.mxfp8:
                h = fp8_act(h)
            y.index_add_(0, tok, (h @ w2.T) * wt[tok, slot, None])
        routed = self.blin(rms(y, self.bw(b, "routed_expert_norm.weight"), self.eps), b, "routed_expert_up_proj.weight")
        shared = self.blin(crelu2(self.blin(xf, b, "shared_experts.w1.weight"), self.clamp), b, "shared_experts.w2.weight")
        return routed + shared

    # -- the model -------------------------------------------------------------------------------------------------
    def forward(self, ids, cache, streams=None, trace=None):
        """Logits [T, vocab] of the new tokens ids, after cache["pos"] earlier ones; cache is updated."""
        pos0 = cache.setdefault("pos", 0)
        st = cache.setdefault("blocks", [dict() for _ in self.blocks])
        x = self.W("tok_embeddings.weight")[torch.tensor(ids)]
        S = x[:, None, :].repeat(1, self.R, 1)
        for b, (mix, ffn, _, _) in enumerate(self.blocks):
            xm = rms(self.read(S, b, "attention_connection.reader.read_logit"), self.bw(b, "attention_norm.weight"), self.eps)
            if ffn == "E":   # the shortcut: the router and the latent projection read the block's input
                xs = rms(self.read(S, b, "shortcut_moe_reader.read_logit"), self.bw(b, "shortcut_moe_pre_norm.weight"), self.eps)
            m = self.gdp(b, xm, st[b]) if mix == "M" else self.mqa(b, xm, st[b], pos0)
            S = self.write(S, m, b, "attention_connection")
            if ffn:
                xf = rms(self.read(S, b, "ffn_connection.reader.read_logit"), self.bw(b, "ffn_norm.weight"), self.eps)
                u = self.dense(b, xf) if ffn == "-" else self.moe(b, xf, xs, trace)
                S = self.write(S, u, b, "ffn_connection")
            if streams is not None:
                streams.append(S.clone())
        r = torch.sigmoid(self.W("wide_residual_readout.read_logit"))
        h = rms(torch.einsum("r,trd->td", r, S), self.W("norm.weight"), self.eps)
        cache["pos"] = pos0 + len(ids)
        return self.lin(h, "output.weight")


# -- the tiny model ------------------------------------------------------------------------------------------------
TINY = {
    "dim": 64, "n_layers": 11, "head_dim": 16, "hidden_dim": 96, "n_heads": 4, "n_kv_heads": 1, "rope_theta": 10000.0,
    "norm_eps": 1e-05, "vocab_size": 256, "tied_embeddings": False, "max_position_embeddings": 4096, "nope": "nope",
    "dsa": {"topk": 6, "n_heads": 2, "head_dim": 16, "rope_head_dim": 0, "match_nope": True, "ssmax_scaling": False,
            "norm_eps": 1e-06, "sharing": "off,off,off,full,off,off,off,full,off,off,off", "fp8_indexer": True,
            "fp8_kv_cache": True},
    "moe": {"route_every_n": 1, "first_k_dense_replace": 0, "num_experts": 8, "num_experts_per_tok": 3,
            "num_expert_groups": 1, "num_expert_groups_per_tok": 1, "routed_scale": 3.16, "expert_hidden_dim": 64,
            "num_shared_experts": 1, "expert_latent_dim": 32, "expert_latent_rms_norm": True, "shortcut_moe_pos1": True,
            "experts_fake_quant": "mxfp4", "renorm_strategy": "NORMALIZED_SIGMOID", "use_load_balancing_bias": True,
            "router_bias_space": "score"},
    "mtp": {"n_layers": 1, "depth": 3, "target_activation_layers": "-1", "norm_strategy": "megatron",
            "is_moe": True, "nope": "nope", "shortcut_moe": True,
            "dsa": {"topk": 6, "n_heads": 2, "head_dim": 16, "rope_head_dim": 0, "norm_eps": 1e-6}},
    "hybrid_layer_pattern": "M-M*EME*EM-",
    "layer_naming_convention": "megatron", "ffn_type": "squared_relu", "squared_relu_tanh_clamp_scale": 2.0,
    "unemb_logits_in_fp32": True,
    "gdp": {"n_qk_heads": 2, "n_v_heads": 2, "qk_head_dim": 16, "v_head_dim": 8, "conv_kernel_size": 4,
            "output_gate": "mamba2", "decay": {"activation": "softplus", "lower_bound": None}, "num_householder": 3},
    "residual": {"residual_discount": None, "wide_residual": {"num_residuals": 3, "wide_embedding": False,
                 "write_init_scale": 0.01, "retention": {"init": 0.999, "max_forget": 0.1}}},
    "quantization": {"qscheme_act": "BLOCK", "qformat_weight": "fp8_e4m3", "qdynamic_act": True, "qscheme_weight": "BLOCK",
                     "use_ue8m0_for_qscales": True, "block_size_out": 1, "block_size_in": 32, "quantize_kv_a": False,
                     "qformat_act": "fp8_e4m3", "quantize_attn_projections": True, "quantize_indexer_q_projection": True},
    "converted": {"PackMxfp4RoutedExperts": True},
}


def to_mxfp4(w):   # nearest E2M1 with an E8M0 scale per 32 that puts the block's largest value at 6 or below
    blk = w.reshape(w.shape[0], -1, 32)
    e = torch.ceil(torch.log2(blk.abs().amax(-1).clamp_min(1e-30) / 6)).clamp(-127, 127)
    v = blk / torch.exp2(e)[..., None]
    code = (v[..., None] - E2M1[:8]).abs().argmin(-1) + 8 * (v < 0)   # the magnitude's code, sign in bit 3
    code = code.reshape(w.shape[0], -1).to(torch.uint8)
    return code[:, 0::2] | (code[:, 1::2] << 4), (e + 127).to(torch.uint8)


def tiny_mtp(out, T, shard):
    d = T["norm.weight"].numel()
    size = sum(v.numel() * v.element_size() for v in T.values())
    # A separate tiny draft head. Keep the target tensors, prompt RNG and golden unchanged.
    draft = {key.replace("layers.3.", "mtp_layers.0."): v.contiguous() for key, v in T.items()
             if key.startswith("layers.3.") and "connection." not in key and "reader." not in key}
    for name in ("mtp_norm_e", "mtp_norm_h", "mtp_norm"):
        draft[name + ".weight"] = T["norm.weight"].clone()
    draft["mtp_linear.weight"] = torch.cat((T["output.weight"][:d], T["output.weight"][d:2*d]), dim=1)
    mtp = "consolidated-mtp.safetensors"
    save_file(draft, os.path.join(out, mtp))
    pad8(os.path.join(out, mtp))
    size += sum(v.numel() * v.element_size() for v in draft.values())
    weight_map = {k: shard for k in sorted(T)}
    weight_map.update({k: mtp for k in sorted(draft)})
    json.dump({"metadata": {"total_size": size}, "weight_map": weight_map},
              open(os.path.join(out, "consolidated.safetensors.index.json"), "w"), indent=2)
    return size


def tiny(out):
    torch.manual_seed(1234)
    p, T = TINY, {}
    d, V = p["dim"], p["vocab_size"]
    g, m, ix = p["gdp"], p["moe"], p["dsa"]
    bf = torch.bfloat16

    def lin(name, rows, cols, scaled=False, gain=1.0):
        w = (torch.randn(rows, cols) * gain / math.sqrt(cols)).to(bf)
        T[name + ".weight"] = w
        if scaled:   # an FP32 power of 2 for each 32 values, so that the largest is at most 448
            a = w.float().view(rows, cols // 32, 32).abs().amax(-1)
            T[name + ".qscale_weight"] = torch.exp2(torch.ceil(torch.log2(a.clamp_min(1e-30) / 448)))

    def vec(name, n, base=1.0, sd=0.1, dt=bf):
        T[name] = (base + sd * torch.randn(n)).to(dt)

    def conn(prefix):
        for leaf in ("reader.read_logit", "writer.discount.retention_logit", "writer.write_logit"):
            vec(f"{prefix}.{leaf}", 3, 0.0, 1.0)

    T["tok_embeddings.weight"] = torch.randn(V, d).to(bf)
    lin("output", V, d)
    vec("norm.weight", d)
    vec("wide_residual_readout.read_logit", 3, 0.0, 1.0)
    pat = p["hybrid_layer_pattern"]
    H, dk, dv, nh = g["n_qk_heads"], g["qk_head_dim"], g["v_head_dim"], g["num_householder"]
    for i, ch in enumerate(pat):
        L = f"layers.{i}"
        if ch in "M*":
            mix = i
            conn(L + ".attention_connection")
            vec(L + ".attention_norm.weight", d)
        if ch == "M":
            a = L + ".attention"
            lin(a + ".wq", H * dk, d)
            lin(a + ".wk", H * nh * dk, d)
            lin(a + ".wv", H * nh * dv, d)
            lin(a + ".wo_gate", H * dv, d)
            lin(a + ".w_decay", H, d)
            lin(a + ".w_beta", H * nh, d)
            lin(a + ".wo", d, H * dv)
            for c, n in (("q", H * dk), ("k", H * nh * dk), ("v", H * nh * dv)):
                T[f"{a}.{c}_conv1d.weight"] = (0.5 * torch.randn(n, g["conv_kernel_size"])).to(bf)
            T[a + ".decay.A_log"] = torch.log(torch.empty(H).uniform_(1, 16)).to(bf)
            vec(a + ".decay.dt_bias", H, 0.0, 0.5)
            vec(a + ".o_norm.weight", H * dv)
        elif ch == "*":
            a = L + ".attention"
            lin(a + ".wq", p["n_heads"] * p["head_dim"], d, True)
            lin(a + ".wk", p["head_dim"], d, True, 2.0)
            lin(a + ".wv", p["head_dim"], d, True)
            lin(a + ".wo", d, p["n_heads"] * p["head_dim"], True)
            x = a + ".indexer"
            vec(x + ".q_input_norm.weight", d)
            vec(x + ".q_input_norm.bias", d, 0.0)
            lin(x + ".wq_b", ix["n_heads"] * ix["head_dim"], d, True)
            lin(x + ".wk", ix["head_dim"], d)
            vec(x + ".k_norm.weight", ix["head_dim"])
            vec(x + ".k_norm.bias", ix["head_dim"], 0.0)
            lin(x + ".weights_proj", ix["n_heads"], d, gain=4.0)
        elif ch == "-":
            conn(L + ".ffn_connection")
            vec(L + ".ffn_norm.weight", d)
            lin(L + ".ffn.ffn.w1", p["hidden_dim"], d, True, 2.0)
            lin(L + ".ffn.ffn.w2", d, p["hidden_dim"], True)
        else:   # the MoE's tensors sit at its mixer's sublayer, as in the checkpoint
            M = f"layers.{mix}"
            conn(M + ".ffn_connection")
            vec(M + ".shortcut_moe_reader.read_logit", 3, 0.0, 1.0)
            vec(M + ".ffn_norm.weight", d)
            vec(M + ".shortcut_moe_pre_norm.weight", d)
            lin(M + ".gate", m["num_experts"], d, gain=2.0)
            T[M + ".router_biases"] = 0.1 * torch.randn(m["num_experts"])
            lat, hid = m["expert_latent_dim"], m["expert_hidden_dim"]
            lin(M + ".routed_expert_down_proj", lat, d)
            vec(M + ".routed_expert_norm.weight", lat)
            lin(M + ".routed_expert_up_proj", d, lat)
            lin(M + ".shared_experts.w1", hid, d, True, 2.0)
            lin(M + ".shared_experts.w2", d, hid, True)
            for e in range(m["num_experts"]):
                for wn, (r, c) in (("w1", (hid, lat)), ("w2", (lat, hid))):
                    q, s = to_mxfp4(torch.randn(r, c) * 2.0 / math.sqrt(c))
                    T[f"{M}.experts.{e}.{wn}.weight"], T[f"{M}.experts.{e}.{wn}.weight_scale"] = q, s
    os.makedirs(out, exist_ok=True)
    json.dump(p, open(os.path.join(out, "params.json"), "w"), indent=2)
    shard = "consolidated-00001-of-00001.safetensors"
    save_file({k: v.contiguous() for k, v in T.items()}, os.path.join(out, shard))
    pad8(os.path.join(out, shard))
    size = tiny_mtp(out, T, shard)

    model = ML5(out)
    ids = [int(i) for i in torch.randint(0, V, (24,))]
    streams, trace = [], []
    logits = model.forward(ids, {}, streams, trace)
    cache = {}   # the same tokens in pieces: a prompt of 10, then one at a time
    pieces = [model.forward(ids[:10], cache)] + [model.forward([t], cache) for t in ids[10:]]
    diff = (torch.cat(pieces) - logits).abs().max().item()
    assert diff < 1e-4, f"chunked forward differs by {diff}"
    logits8 = ML5(out, mxfp8=True).forward(ids, {})
    logits_kv = ML5(out, kv_bf16=True).forward(ids, {})
    gold = {"ids": torch.tensor(ids, dtype=torch.int32), "logits": logits, "logits_mxfp8": logits8, "logits_kv_bf16": logits_kv,
            "streams": torch.stack(streams), "routes": torch.stack(trace).to(torch.int32)}
    path = out.rstrip("/") + "_golden.safetensors"
    save_file({k: v.contiguous() for k, v in gold.items()}, path)
    pad8(path)
    print(f"{out}: {len(T)} tensors, {size} bytes; {path}: chunked diff {diff:.2e}, "
          f"MXFP8 max diff {(logits8 - logits).abs().max().item():.3f}, argmax {logits.argmax(-1).tolist()[:8]}")


# -- the real model ------------------------------------------------------------------------------------------------
PROMPTS = [   # (system, user), rendered with mistral-common's v15 chat format, and one raw text for the NLL
    (None, "What is the capital of France? Answer in one sentence."),
    ("You are a concise assistant.", "Write a haiku about the sea."),
    (None, "Explain what a mixture-of-experts language model is, in three sentences."),
]
NLL_TEXT = (
    "The Moon is Earth's only natural satellite. It orbits at an average distance of 384,400 km, about 30 times the "
    "diameter of Earth. Tidal forces between Earth and the Moon have synchronized the Moon's orbital period with its "
    "rotation period at 29.5 Earth days, causing the same side of the Moon to always face Earth. The Moon's "
    "gravitational pull, and to a lesser extent the Sun's, are the main drivers of Earth's tides. In geophysical terms, "
    "the Moon is a planetary-mass object or satellite planet. Its mass is 1.2% that of the Earth, and its diameter is "
    "3,474 km, roughly one-quarter of Earth's, about as wide as Australia. Within the Solar System, it is the largest "
    "and most massive satellite in relation to its parent planet, the fifth-largest and fifth-most massive moon "
    "overall, and larger and more massive than all known dwarf planets. Its surface gravity is about one-sixth of "
    "Earth's, about half that of Mars, and the second-highest among all moons in the Solar System, after Jupiter's "
    "moon Io. The body of the Moon is differentiated and terrestrial, with only a minuscule hydrosphere, atmosphere, "
    "and magnetic field. The lunar surface is covered in regolith dust, which mainly consists of the fine material "
    "ejected from the lunar crust by impact events. The lunar crust is marked by large impact craters, some of which "
    "are filled with solidified lava. The bright highlands are made of calcium-rich anorthosite, while the darker "
    "maria are basaltic plains."
)


def prompts(snap, out):
    from mistral_common.protocol.instruct.messages import SystemMessage, UserMessage
    from mistral_common.protocol.instruct.request import ChatCompletionRequest
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
    mt = MistralTokenizer.from_file(os.path.join(snap, "tekken.json"))
    lists, texts = [], []
    for sys_, user in PROMPTS:
        msgs = ([SystemMessage(content=sys_)] if sys_ else []) + [UserMessage(content=user)]
        r = mt.encode_chat_completion(ChatCompletionRequest(messages=msgs))
        lists.append(r.tokens)
        texts.append(r.text)
    lists.append(mt.instruct_tokenizer.tokenizer.encode(NLL_TEXT, bos=True, eos=False))
    texts.append("<s>" + NLL_TEXT)
    json.dump({"ids": lists, "text": texts}, open(out, "w"), indent=1)
    print(out, [len(x) for x in lists])


def main(a):
    mxfp8, w8, kvb = "--mxfp8" in a, "--w8" in a, "--kv-bf16" in a
    a = [x for x in a if x not in ("--mxfp8", "--w8", "--kv-bf16")]
    if a[0] == "tiny":
        return tiny(a[1])
    if a[0] == "prompts":
        return prompts(a[1], a[2])
    torch.set_grad_enabled(False)
    lists = json.load(open(a[2]))["ids"]
    if a[0] == "logits":
        model = ML5(a[1], mxfp8, w8, kvb)
        save_file({f"logits{i}": model.forward(ids, {}) for i, ids in enumerate(lists)} |
                  {f"ids{i}": torch.tensor(ids, dtype=torch.int32) for i, ids in enumerate(lists)}, a[3])
    elif a[0] == "nll":
        model = ML5(a[1], mxfp8)
        for ids in lists:
            lp = torch.log_softmax(model.forward(ids, {}), -1)
            nll = -lp[:-1].gather(1, torch.tensor(ids[1:])[:, None]).mean().item()
            print(f"{len(ids)} tokens: mean NLL {nll:.4f} nats, perplexity {math.exp(nll):.2f}")
    elif a[0] == "greedy":
        model = ML5(a[1], mxfp8, w8, kvb)
        for ids in lists:
            cache, out = {}, []
            lg = model.forward(ids, cache)[-1]
            for _ in range(int(a[3])):
                out.append(int(lg.argmax()))
                if out[-1] == 2:   # </s>
                    break
                lg = model.forward([out[-1]], cache)[-1]
            print(json.dumps({"prompt": len(ids), "greedy": out}))
    elif a[0] == "agree":
        m1, m8 = ML5(a[1]), ML5(a[1], True)
        same = total = 0
        for ids in lists:
            l1, l8 = m1.forward(ids, {}), m8.forward(ids, {})
            same += int((l1.argmax(-1) == l8.argmax(-1)).sum())
            total += len(ids)
            kl = (torch.softmax(l1, -1) * (torch.log_softmax(l1, -1) - torch.log_softmax(l8, -1))).sum(-1).mean().item()
            print(f"{len(ids)} tokens: KL(BF16 || MXFP8) {kl:.5f}")
        print(f"top token the same at {same} of {total} positions ({100 * same / total:.1f}%)")


if __name__ == "__main__":
    main(sys.argv[1:])
