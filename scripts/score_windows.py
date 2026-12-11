"""Perplexity of the last n tokens of each line of a prompts file, in PyTorch with the KV
cache fake-quantized, for comparison with the engine's teacher-forced scoring
(llama-cuda-inference, LLAMA_SCORE=n) on the same tokens.

    python scripts/score_windows.py <prompts.txt> [n=512] [schemes=fp16,int8,kivi4]

Lines are "N<TAB>text" as scripts/long_prompts.py writes them; BOS is prepended as the engine does.
"""
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kvq  # noqa: E402


@torch.no_grad()
def main():
    path = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 512
    schemes = sys.argv[3].split(",") if len(sys.argv) > 3 else ["fp16", "int8", "kivi4"]
    tok, model = kvq.load()
    hook = kvq.Hook()
    lines = [l.split("\t", 1)[1] for l in Path(path).read_text(encoding="utf-8").splitlines() if l]
    seqs = [tok(l, return_tensors="pt").input_ids[0].cuda() for l in lines]
    for s in schemes:
        hook.scheme = s
        nll = 0.0
        for ids in seqs:
            h = model.model(ids[None]).last_hidden_state[0, -n - 1 : -1]
            logits = model.lm_head(h).float()
            nll += F.cross_entropy(logits, ids[-n:], reduction="sum").item()
        print(f"{s:6s} nll {nll / (n * len(seqs)):.6f} per token, ppl {math.exp(nll / (n * len(seqs))):.4f} "
              f"over {n * len(seqs)} tokens ({len(seqs[0])} tokens per line)", flush=True)


if __name__ == "__main__":
    main()
