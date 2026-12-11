"""Perplexity of Llama 3.2 1B (FP16) with the KV cache fake-quantized, at several context
lengths. The same 3 × 96K tokens of book text are cut into non-overlapping windows of each
length; every window starts with BOS and is scored on all its tokens.

    python scripts/ppl.py [schemes=fp16,int8,fp8,int4,kivi4] [lengths=4096,16384,32768]

Schemes also take the K-only / V-only ablations in kvq.ABLATIONS. Results merge into
results/ppl.json.
"""
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kvq  # noqa: E402

SPAN = 3 * 32768
OUT = Path(__file__).resolve().parent.parent / "results" / "ppl.json"


@torch.no_grad()
def window_nll(model, ids, chunk=4096):
    h = model.model(ids[None]).last_hidden_state[0]
    total = 0.0
    for a in range(0, len(ids) - 1, chunk):
        b = min(a + chunk, len(ids) - 1)
        logits = model.lm_head(h[a:b]).float()
        total += F.cross_entropy(logits, ids[a + 1 : b + 1], reduction="sum").item()
    return total, len(ids) - 1


def main():
    schemes = sys.argv[1].split(",") if len(sys.argv) > 1 else list(kvq.SCHEMES)
    lengths = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [4096, 16384, 32768]
    tok, model = kvq.load()
    hook = kvq.Hook()
    books = [kvq.book_tokens(tok, b)[:SPAN].cuda() for b in kvq.BOOKS]
    bos = torch.tensor([tok.bos_token_id], device="cuda")

    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    print(f"{'ctx':>6} " + " ".join(f"{s:>8}" for s in schemes))
    for L in lengths:
        row = {}
        for s in schemes:
            hook.scheme = s
            nll = n = 0
            for toks in books:
                for a in range(0, SPAN, L - 1):
                    w = toks[a : a + L - 1]
                    if len(w) < L - 1:
                        break
                    t, c = window_nll(model, torch.cat([bos, w]))
                    nll, n = nll + t, n + c
            row[s] = math.exp(nll / n)
        res.setdefault(str(L), {}).update(row)
        print(f"{L:6d} " + " ".join(f"{row[s]:8.3f}" for s in schemes), flush=True)
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
