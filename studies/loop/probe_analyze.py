"""Summarize probe.py output: logit-lens curves, attention allocation, top text-override heads (DLA)."""
import sys, torch, json

res = torch.load(sys.argv[1], weights_only=False)
L = len(res[0]["clean"]["lens"])
lens_c = torch.stack([r["clean"]["lens"] for r in res])
lens_f = torch.stack([r["conflict"]["lens"] for r in res])
lens_b = torch.stack([r["blind_lens"] for r in res])
flip = (lens_c[:, -1] > 0) & (lens_f[:, -1] <= 0)       # clean right, conflict wrong
keep = (lens_c[:, -1] > 0) & (lens_f[:, -1] > 0)
print(f"n={len(res)}  clean-correct={int((lens_c[:, -1] > 0).sum())}  flipped={int(flip.sum())}  resisted={int(keep.sum())}")
print("\nlayer | lens margin (gold - wrong): clean / conflict(flipped) / conflict(resisted) / blind | %flipped-items gold-ahead")
for l in range(L):
    fl = lens_f[flip, l]
    print(f"{l + 1:3d}  {lens_c[:, l].mean():7.2f} {fl.mean() if len(fl) else float('nan'):7.2f} "
          f"{lens_f[keep, l].mean():7.2f} {lens_b[:, l].mean():7.2f}   {100 * (fl > 0).float().mean() if len(fl) else 0:5.1f}")

att_c = torch.stack([r["clean"]["att"] for r in res]).mean(0)      # L, nh, 4 (img, evid, q, other)
att_f = torch.stack([r["conflict"]["att"] for r in res]).mean(0)
print("\nlayer | answer-token attention (mean over heads): clean img/q/other | conflict img/evid/q/other")
for l in range(L):
    c, f = att_c[l].mean(0), att_f[l].mean(0)
    print(f"{l:3d}  {c[0]:.3f} {c[2]:.3f} {c[3]:.3f} | {f[0]:.3f} {f[1]:.3f} {f[2]:.3f} {f[3]:.3f}")

# DLA: heads whose gold-direction contribution drops most under conflict (on flipped items) = text-override heads
dh_c = torch.stack([r["clean"]["dla_h"] for r in res])
dh_f = torch.stack([r["conflict"]["dla_h"] for r in res])
dm_c = torch.stack([r["clean"]["dla_m"] for r in res])
dm_f = torch.stack([r["conflict"]["dla_m"] for r in res])
sel = flip if flip.sum() >= 5 else torch.ones(len(res), dtype=torch.bool)
d = (dh_f[sel] - dh_c[sel]).mean(0)          # negative = pushes toward the wrong (evidence) answer
flat = [(d[l, h].item(), l, h) for l in range(d.shape[0]) for h in range(d.shape[1])]
flat.sort()
print("\nTop text-override heads (conflict - clean DLA, flipped items; negative = toward evidence answer):")
print("  " + "  ".join(f"L{l}H{h}:{v:.2f}" for v, l, h in flat[:20]))
print("Top gold-supporting heads under conflict:")
print("  " + "  ".join(f"L{l}H{h}:{v:.2f}" for v, l, h in flat[::-1][:12]))
evid_att = att_f[..., 1]  # L, nh
ev = [(evid_att[l, h].item(), l, h) for l in range(L) for h in range(evid_att.shape[1])]
ev.sort(reverse=True)
print("Heads attending most to the evidence block:")
print("  " + "  ".join(f"L{l}H{h}:{v:.2f}" for v, l, h in ev[:15]))
img = [(att_c[l, h, 0].item(), l, h) for l in range(L) for h in range(att_c.shape[1])]
img.sort(reverse=True)
print("Heads attending most to image (clean):")
print("  " + "  ".join(f"L{l}H{h}:{v:.2f}" for v, l, h in img[:15]))
md = (dm_f[sel] - dm_c[sel]).mean(0)
print("MLP DLA shift by layer:", " ".join(f"{l}:{v:.2f}" for l, v in enumerate(md.tolist())))
json.dump({"override_heads": [(l, h, v) for v, l, h in flat[:40]], "evid_heads": [(l, h, v) for v, l, h in ev[:40]],
           "img_heads": [(l, h, v) for v, l, h in img[:40]]}, open(sys.argv[1].replace(".pt", "_heads.json"), "w"))
