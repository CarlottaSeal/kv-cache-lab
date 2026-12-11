"""Compares append_kv's INT8 / FP8 / KIVI4 bytes and scales with a PyTorch reference, bit for bit.

    python scripts/check_quant.py data/quant_64.bin [data/quant_128.bin ...]

Reference: per token per head, scale = amax / qmax (FP32), y = clamp(x / scale, ±qmax),
INT8 = round half to even, FP8 = cast to float8_e4m3fn (round to nearest even).
KIVI4: s = (max - min) / 15 and m = min in FP32, both rounded to FP16; q = round((x - m) / s)
clamped to 0..15, with the FP16 s and m. K over each full 32-token page per channel (the
partial last page stays FP16 in the residual), V per token.
"""
import sys

import numpy as np
import torch

PAGE = 32


def reference(x, qmax, fp8):
    x = x.float()
    scale = x.abs().amax(-1, keepdim=True) / qmax
    y = torch.where(scale > 0, x / scale, torch.zeros_like(x)).clamp(-qmax, qmax)
    q = y.to(torch.float8_e4m3fn).view(torch.uint8) if fp8 else y.round().to(torch.int8).view(torch.uint8)
    return q, scale.squeeze(-1)


def check(path):
    raw = open(path, "rb").read()
    n, H, D = np.frombuffer(raw, np.int32, 3)
    off = 12
    def take(count, dtype):
        nonlocal off
        a = np.frombuffer(raw, dtype, count, off)
        off += a.nbytes
        return torch.from_numpy(a.copy())

    kn = take(n * H * D, np.float16).view(n, H, D)
    vn = take(n * H * D, np.float16).view(n, H, D)
    pages = (n + PAGE - 1) // PAGE
    slots = pages * H * PAGE
    # pool [pages, H, PAGE, D] with page p holding tokens p*PAGE.. -> [tokens, H, D]
    to_tok = lambda a, last: a.view(pages, H, PAGE, *last).transpose(1, 2).reshape(pages * PAGE, H, *last)[:n]

    ok = True
    for name, qmax, fp8 in (("int8", 127.0, False), ("fp8", 448.0, True)):
        kq, vq = take(slots * D, np.uint8), take(slots * D, np.uint8)
        ks, vs = take(slots, np.float32), take(slots, np.float32)
        for which, x, q, s in (("K", kn, kq, ks), ("V", vn, vq, vs)):
            rq, rs = reference(x, qmax, fp8)
            q, s = to_tok(q, (D,)), to_tok(s, ())
            bad_q = (q != rq).sum().item()
            bad_s = (s.view(torch.int32) != rs.view(torch.int32)).sum().item()
            ok &= bad_q == 0 and bad_s == 0
            print(f"  D={D:3d} {name:4s} {which}: {q.numel()} values, {bad_q} differ; {s.numel()} scales, {bad_s} differ")
    # KIVI4
    full = n // PAGE * PAGE
    nib = lambda a: torch.stack([a & 15, a >> 4], -1).flatten(-2)
    kq, vq = nib(take(slots * D // 2, np.uint8)), nib(take(slots * D // 2, np.uint8))
    ksm = take(pages * H * 2 * D, np.float16).view(pages, H, 2, D)
    vsm = take(slots * 2, np.float16)
    kres = take(H * PAGE * D, np.float16).view(H, PAGE, D)
    k = kn[:full].view(-1, PAGE, H, D)
    rq, rs, rm = kivi_reference(k, 1)
    q = kq.view(pages, H, PAGE, D)[: full // PAGE].transpose(1, 2)
    s, m = ksm[: full // PAGE, :, 0], ksm[: full // PAGE, :, 1]
    bad_q = (q != rq).sum().item()
    bad_s = (s.view(torch.int16) != rs.squeeze(1).view(torch.int16)).sum().item() +             (m.view(torch.int16) != rm.squeeze(1).view(torch.int16)).sum().item()
    bad_r = (kres[:, : n - full].transpose(0, 1).view(torch.int16) != kn[full:].view(torch.int16)).sum().item()
    ok &= bad_q == 0 and bad_s == 0 and bad_r == 0
    print(f"  D={D:3d} kivi4 K: {q.numel()} values, {bad_q} differ; {s.numel() * 2} scales, {bad_s} differ; "
          f"{(n - full) * H * D} residual values, {bad_r} differ")
    rq, rs, rm = kivi_reference(vn, -1)
    q = to_tok(vq.view(slots, D), (D,))
    sm = to_tok(vsm.view(slots, 2), (2,))
    bad_q = (q != rq).sum().item()
    bad_s = (sm[..., 0].view(torch.int16) != rs.squeeze(-1).view(torch.int16)).sum().item() +             (sm[..., 1].view(torch.int16) != rm.squeeze(-1).view(torch.int16)).sum().item()
    ok &= bad_q == 0 and bad_s == 0
    print(f"  D={D:3d} kivi4 V: {q.numel()} values, {bad_q} differ; {sm.numel()} scales, {bad_s} differ")
    return ok


def kivi_reference(x, dim):
    x = x.float()
    lo, hi = x.amin(dim, keepdim=True), x.amax(dim, keepdim=True)
    s, m = ((hi - lo) / 15).half(), lo.half()
    sf, mf = s.float(), m.float()
    q = torch.where(sf > 0, ((x - mf) / sf).round().clamp(0, 15), torch.zeros_like(x)).to(torch.uint8)
    return q, s, m


if __name__ == "__main__":
    results = [check(p) for p in sys.argv[1:]]
    print("bit-exact" if all(results) else "MISMATCH")
    sys.exit(0 if all(results) else 1)
