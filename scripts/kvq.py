"""KV fake-quant schemes and the hook that applies them inside the model's attention.

Every scheme maps a [batch, kv_heads, tokens, head_dim] tensor to its dequantized values.
The per-token schemes quantize each token independently, so applying them to the whole
prefill gives exactly what a decode step sees (the token is quantized when appended).
kivi4 groups K per channel over 32-token blocks; the trailing partial block stays FP16. That is
exactly the KIVI4 kernel's format (V per token over the head, FP16 scale and min).
Real KIVI also keeps the most recent tokens in FP16 for every query, which a single
prefill pass cannot model, so kivi4 here is somewhat pessimistic.
"""
from pathlib import Path

import torch
from transformers import AttentionInterface, AutoModelForCausalLM, AutoTokenizer
from transformers.integrations.sdpa_attention import sdpa_attention_forward

MODEL = Path("C:/Github/llama-cuda-inference/models/Llama-3.2-1B")
TEXT = Path(__file__).resolve().parent.parent / "data" / "text"
BOOKS = ("pg1342", "pg2701", "pg98")   # Pride and Prejudice, Moby Dick, A Tale of Two Cities


def _sym(x, qmax, fp8=False):
    """Per-token-per-head symmetric, as the CUDA append: scale = amax / qmax, round to even."""
    s = x.abs().amax(-1, keepdim=True) / qmax
    y = torch.where(s > 0, x / s, torch.zeros_like(x)).clamp(-qmax, qmax)
    y = y.to(torch.float8_e4m3fn).float() if fp8 else y.round()
    return y * s


def _asym(x, bits, dim):
    """Asymmetric min/max along dim, scale and min stored as FP16 as in the KIVI4 kernel."""
    lo, hi = x.amin(dim, keepdim=True), x.amax(dim, keepdim=True)
    s, m = ((hi - lo) / (2**bits - 1)).half().float(), lo.half().float()
    q = torch.where(s > 0, ((x - m) / s).round().clamp(0, 2**bits - 1), torch.zeros_like(x))
    return q * s + m


def _per_channel_groups(x, bits, group=32):
    t = x.shape[-2] // group * group
    if t == 0:
        return x
    head = x[..., :t, :].unflatten(-2, (t // group, group))
    head = _asym(head, bits, -2).flatten(-3, -2)
    return torch.cat([head, x[..., t:, :]], -2)


SCHEMES = {
    "fp16": (lambda k: k, lambda v: v),
    "int8": (lambda k: _sym(k, 127.0), lambda v: _sym(v, 127.0)),
    "fp8": (lambda k: _sym(k, 448.0, True), lambda v: _sym(v, 448.0, True)),
    "int4": (lambda k: _asym(k, 4, -1), lambda v: _asym(v, 4, -1)),
    "kivi4": (lambda k: _per_channel_groups(k, 4), lambda v: _asym(v, 4, -1)),
}
# Only one of K / V quantized, the other left FP16
ABLATIONS = {
    "fp8_k": (lambda k: _sym(k, 448.0, True), lambda v: v),
    "fp8_v": (lambda k: k, lambda v: _sym(v, 448.0, True)),
    "int4_k": (lambda k: _asym(k, 4, -1), lambda v: v),
    "int4_v": (lambda k: k, lambda v: _asym(v, 4, -1)),
    "int4ch_k": (lambda k: _per_channel_groups(k, 4), lambda v: v),
}
SCHEMES_ALL = {**SCHEMES, **ABLATIONS}


class Hook:
    """Replaces the model's SDPA: K/V go through the active scheme, then an optional
    observer sees (layer, q, k, v, k_hat, v_hat) before attention runs."""

    def __init__(self):
        self.scheme = "fp16"
        self.observer = None
        AttentionInterface.register("sdpa", self)

    def __call__(self, module, query, key, value, attention_mask, **kwargs):
        if self.scheme != "fp16" or self.observer:
            fk, fv = SCHEMES_ALL[self.scheme]
            kh = fk(key.float()).to(key.dtype)
            vh = fv(value.float()).to(value.dtype)
            if self.observer:
                self.observer(module.layer_idx, query, key, value, kh, vh)
            key, value = kh, vh
        return sdpa_attention_forward(module, query, key, value, attention_mask, **kwargs)


def load():
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16, attn_implementation="sdpa").cuda().eval()
    return tok, model


def book_tokens(tok, name):
    text = (TEXT / f"{name}.txt").read_text(encoding="utf-8")
    start = text.find("*** START OF")
    end = text.find("*** END OF")
    text = text[text.find("\n", start) + 1 : end]
    return tok(text, add_special_tokens=False, return_tensors="pt").input_ids[0]
