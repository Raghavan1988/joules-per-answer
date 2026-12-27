"""
Probe (not part of the repo): can the seed kernel and the rescore kernel round the SAME token's score to different BF16 values,
and can that make pruning change the answer?

Part 1, real states: how often the seed's rounded score differs from the rescored score of the same token, and how far above the
floor the upper bound of every block holding a token within one BF16 step of the winner is.
Part 2, attack: a head whose weights are exact in int4 (so the bound is far tighter than one BF16 step), with a rival one step
below the leader at a LOWER index in another block. head(x) vs head(x, prune=False), zero tolerance.
"""
import json
import sys
import time

import torch

from harness.gpu import gpu_lock
from kernel.head import CertifiedHead

BF = torch.bfloat16


def seed_score(floor):
    """The BF16 score the seed kernel rounded to, recovered from floor = r - |r| / 256 (exact for BF16 r)."""
    f = floor.double()
    return torch.where(f > 0, f * 256 / 255, f * 256 / 257).to(BF)


def step(v):
    """One BF16 step at v > 0."""
    return ((v.view(torch.int16) + 1).view(BF).float() - v.float())


def real(cache, out):
    d = torch.load(cache)
    h, w = d["h"].cuda(), d["w"].cuda()
    w32 = w.float()
    head = CertifiedHead(w, max_m=64)
    n = len(w)
    st = {"rows": 0, "winner_is_seed": 0, "seed_vs_rescore_differ": 0, "seed_higher": 0, "rows_with_rival_within_one_step": 0,
          "rival_blocks": 0, "min_margin_steps": None, "rival_blocks_below_floor": 0, "margins_p": None}
    margins = []
    for i in range(0, len(h), 64):
        x = h[i:i + 64]
        m = len(x)
        got = head(x).long().clone()
        floor, score = head.floor[:m].clone(), head.score[:m].clone()
        seed_tok = head.idx[:m].gather(1, head.top[:m].argmax(1, keepdim=True))[:, 0].long()
        rs, rr = seed_score(floor), score.to(BF)
        same = got == seed_tok
        st["rows"] += m
        st["winner_is_seed"] += int(same.sum())
        st["seed_vs_rescore_differ"] += int((same & (rs != rr)).sum())
        st["seed_higher"] += int((same & (rs.float() > rr.float())).sum())
        # rivals: tokens whose BF16 score (cuBLAS FP32, rounded) is within one BF16 step below the winner's
        r = (x.float() @ w32.t()).to(BF)
        ulp = step(rr)
        rival = (r.float() >= (rr.float() - ulp)[:, None])
        rival[torch.arange(m), got] = False
        rows, toks = rival.nonzero(as_tuple=True)
        if len(rows):
            st["rows_with_rival_within_one_step"] += int(rival.any(1).sum())
            ub = head.ub[:m][rows, toks // 16]
            mg = (ub - floor[rows]) / ulp[rows]
            margins.append(mg)
            st["rival_blocks"] += len(rows)
            st["rival_blocks_below_floor"] += int((mg < 0).sum())
    if margins:
        mg = torch.cat(margins)
        st["min_margin_steps"] = float(mg.min())
        st["margins_p"] = [float(v) for v in torch.quantile(mg, torch.tensor([0.0, 0.001, 0.01, 0.5], device="cuda"))]
    out["real states"] = st
    del head, h, w, w32
    torch.cuda.empty_cache()


def attack(out, rows_total, flips):
    gen = torch.Generator(device="cuda").manual_seed(7)
    k, n, s = 2560, 64, 2.0**-6
    sign = torch.where(torch.rand(k, generator=gen, device="cuda") < 0.5, -1.0, 1.0)
    q = torch.randint(3, 8, (k,), generator=gen, device="cuda").float()
    q.view(-1, 128)[:, 0] = 7                                        # every group keeps a 7: the scale is exactly s
    free = (torch.arange(k, device="cuda") % 128 != 0).nonzero()[:, 0]
    pick = free[torch.randperm(len(free), generator=gen, device="cuda")[:flips]]
    qi = q.clone()
    qi[pick] -= 1                                                    # the rival: `flips` weights one int4 step smaller
    w = torch.zeros(n, k, device="cuda")
    w[40], w[3] = q * sign * s, qi * sign * s                        # leader in block 2, rival in block 0 at a lower index
    w = w.to(BF)
    assert (w[40].float() == q * sign * s).all()
    head = CertifiedHead(w, max_m=64)
    assert float((torch.cat([head.h.e[40, :20], head.h.e[3, :20]]).float().min())) > 0
    st = {"rows": 0, "prune_errors": 0, "seed_vs_rescore_differ": 0, "seed_higher": 0, "pruned_picks": {}, "unpruned_picks": {},
          "rival_block_skipped_rows": 0, "flips": flips, "examples": []}
    t0 = time.time()
    while st["rows"] < rows_total:
        x = (torch.randn(64, k, device="cuda", generator=gen).abs() * sign).to(BF)
        got = head(x).long().clone()
        floor, score, cnt = head.floor[:64].clone(), head.score[:64].clone(), head.cnt[:64].sum(1).clone()
        skipped = head.ub[:64, 0] < floor
        full = head(x, prune=False).long().clone()
        full_score = head.score[:64].clone()
        rs = seed_score(floor)
        st["rows"] += 64
        st["seed_vs_rescore_differ"] += int(((got == 40) & (rs != score.to(BF))).sum())
        st["seed_higher"] += int(((got == 40) & (rs.float() > score)).sum())
        st["rival_block_skipped_rows"] += int(skipped.sum())
        bad = (got != full).nonzero()[:, 0].tolist()
        st["prune_errors"] += len(bad)
        for j in bad[:3]:
            if len(st["examples"]) < 6:
                st["examples"].append({"pruned": int(got[j]), "unpruned": int(full[j]), "seed_bf16": float(rs[j].float()),
                                       "pruned_score": float(score[j]), "unpruned_score": float(full_score[j]),
                                       "blocks_rescored": int(cnt[j])})
        for name, v in (("pruned_picks", got), ("unpruned_picks", full)):
            for tok, c in zip(*[t.tolist() for t in v.unique(return_counts=True)]):
                st[name][str(tok)] = st[name].get(str(tok), 0) + c
    st["seconds"] = round(time.time() - t0, 1)
    out[f"attack flips={flips}"] = st


def main():
    out = {}
    with gpu_lock(), torch.inference_mode():
        real(sys.argv[1], out)
        print(json.dumps(out["real states"]), flush=True)
        for flips in (40, 25):
            attack(out, int(sys.argv[2]), flips)
            print(json.dumps(out[f"attack flips={flips}"]), flush=True)


if __name__ == "__main__":
    main()
