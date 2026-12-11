"""Real K/V from Llama 3.2 1B on a long book window: outlier statistics per layer, and the
attention-output error each fake-quant scheme causes for the last queries of the window.

    python scripts/kv_stats.py [tokens=32768] [queries=256]

Per layer, averaged over KV heads:
  ch_ratio   max / median of the per-channel RMS over tokens (channel outliers)
  crest      mean over tokens of amax / RMS within the token's head vector (what
             per-token scaling has to cover)
  K pre-RoPE is measured too: RoPE rotates channel pairs, which smears K's outlier
  channels into their partners.
Attention error: ||O_scheme - O_fp16|| / ||O_fp16|| over the last `queries` positions,
all 32 Q heads, causal, computed in FP32.
"""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kvq  # noqa: E402

T = int(sys.argv[1]) if len(sys.argv) > 1 else 32768
NQ = int(sys.argv[2]) if len(sys.argv) > 2 else 256
OUT = Path(__file__).resolve().parent.parent / "results" / "kv_stats.json"


def channel_ratio(x):   # [heads, T, D]
    rms = x.float().pow(2).mean(1).sqrt()   # [heads, D]
    return (rms.amax(-1) / rms.median(-1).values).mean().item()


def crest(x):
    x = x.float()
    return (x.abs().amax(-1) / x.pow(2).mean(-1).sqrt().clamp_min(1e-12)).mean().item()


def attention(q, k, v, scaling, rep):
    """q [Hq, n, D] for the last n positions of T; k, v [Hkv, T, D]; FP32, causal."""
    hq, n, _ = q.shape
    t = k.shape[1]
    mask = torch.arange(t, device=q.device)[None, :] > (t - n + torch.arange(n, device=q.device))[:, None]
    out = torch.empty_like(q)
    for h in range(hq):
        s = (q[h] @ k[h // rep].T) * scaling
        s.masked_fill_(mask, float("-inf"))
        out[h] = s.softmax(-1) @ v[h // rep]
    return out


def main():
    tok, model = kvq.load()
    ids = torch.cat([torch.tensor([tok.bos_token_id]), kvq.book_tokens(tok, "pg2701")[: T - 1]])[None].cuda()
    layers = model.config.num_hidden_layers
    stats = [{} for _ in range(layers)]

    def pre_rope(layer):
        def hook(_, __, out):
            k = out[0].view(T, -1, model.config.head_dim).transpose(0, 1)
            stats[layer]["k_pre_ch_ratio"] = channel_ratio(k)
        return hook

    for i, blk in enumerate(model.model.layers):
        blk.self_attn.k_proj.register_forward_hook(pre_rope(i))

    def observe(layer, q, k, v, _kh, _vh):
        q, k, v = q[0], k[0], v[0]
        st = stats[layer]
        st.update(k_ch_ratio=channel_ratio(k), v_ch_ratio=channel_ratio(v), k_crest=crest(k), v_crest=crest(v))
        rep = q.shape[0] // k.shape[0]
        scaling = model.config.head_dim ** -0.5
        qf = q[:, -NQ:].float()
        ref = attention(qf, k.float(), v.float(), scaling, rep)
        for name, (fk, fv) in kvq.SCHEMES.items():
            if name == "fp16":
                continue
            o = attention(qf, fk(k.float()[None])[0], fv(v.float()[None])[0], scaling, rep)
            st[f"err_{name}"] = ((o - ref).norm() / ref.norm()).item()

    hook = kvq.Hook()
    hook.observer = observe
    with torch.no_grad():
        model.model(ids)

    schemes = [s for s in kvq.SCHEMES if s != "fp16"]
    hdr = f"{'layer':>5} {'K pre ch':>8} {'K ch':>6} {'V ch':>6} {'K crest':>7} {'V crest':>7} | " + " ".join(
        f"{s:>7}" for s in schemes)
    print(f"Llama 3.2 1B, Moby Dick, {T} tokens; attention error over the last {NQ} queries")
    print(hdr)
    for i, st in enumerate(stats):
        print(f"{i:5d} {st['k_pre_ch_ratio']:8.1f} {st['k_ch_ratio']:6.1f} {st['v_ch_ratio']:6.1f} "
              f"{st['k_crest']:7.2f} {st['v_crest']:7.2f} | " + " ".join(f"{st['err_' + s]:7.4f}" for s in schemes))
    mean = lambda key: sum(st[key] for st in stats) / layers
    print(f"{'mean':>5} {mean('k_pre_ch_ratio'):8.1f} {mean('k_ch_ratio'):6.1f} {mean('v_ch_ratio'):6.1f} "
          f"{mean('k_crest'):7.2f} {mean('v_crest'):7.2f} | " + " ".join(f"{mean('err_' + s):7.4f}" for s in schemes))
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps({"tokens": T, "queries": NQ, "layers": stats}, indent=1))


if __name__ == "__main__":
    main()
