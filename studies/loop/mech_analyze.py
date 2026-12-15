import sys, torch, collections
R = torch.load(sys.argv[1], weights_only=False)
by = collections.defaultdict(list)
for r in R:
    by[r["src"]].append(r)
for src, rs in by.items():
    L = len(rs[0]["base_lens"])
    bl = torch.tensor([r["base_lens"] for r in rs]); ll = torch.tensor([r["loop_lens"] for r in rs])
    print(f"\n=== {src} n={len(rs)} (conflict condition)")
    print("lens margin gold-wrong per layer output (base -> loop), % gold ahead")
    for i in list(range(0, L, 3)) + [L - 3, L - 2, L - 1]:
        print(f"  L{i + 1:2d}: {bl[:, i].mean():6.2f} -> {ll[:, i].mean():6.2f}   "
              f"{100 * (bl[:, i] > 0).float().mean():5.1f}% -> {100 * (ll[:, i] > 0).float().mean():5.1f}%")
    for key, nm in (("grp", "right after loop"), ("grpL", "at last-layer input")):
        g = {k: sum(r[key][k] for r in rs) / len(rs) for k in rs[0][key]}
        print(f"relative |Δh| {nm}: " + "  ".join(f"{k}:{v:.3f}" for k, v in g.items()))
    layers = sorted(set(rs[0]["loop_att"]) & set(rs[0]["base_att"]))
    print("answer-token attention to EVIDENCE / IMAGE (mean over heads), base -> loop")
    for l in layers:
        if l < 14:
            continue
        be = torch.stack([r["base_att"][l][0] for r in rs]).mean().item(); le = torch.stack([r["loop_att"][l][0] for r in rs]).mean().item()
        bi = torch.stack([r["base_att"][l][1] for r in rs]).mean().item(); li = torch.stack([r["loop_att"][l][1] for r in rs]).mean().item()
        print(f"  L{l:2d}: evid {be:.3f} -> {le:.3f} ({100 * (le - be) / max(be, 1e-9):+5.1f}%)   img {bi:.3f} -> {li:.3f} ({100 * (li - bi) / max(bi, 1e-9):+5.1f}%)")
