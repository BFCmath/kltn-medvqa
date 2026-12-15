"""Label-free config selection.
On DEV, for each config compute (no gold labels used):
  agree  = % items whose clean prediction equals the BASE model's clean prediction
  sflip  = % items whose prediction under `antiself` evidence differs from the config's own clean prediction
  score  = sflip + lam * (100 - agree)          (lower is better)
Pick the best config(s), then report GOLD metrics on TEST for them vs base and vs the gold-oracle dev pick.
usage: python select.py DEV.jsonl TEST.jsonl [--lam 1] [--minagree 90]
"""
import argparse, collections, json

ap = argparse.ArgumentParser()
ap.add_argument("dev"); ap.add_argument("test")
ap.add_argument("--lam", type=float, default=1.0)
ap.add_argument("--minagree", type=float, default=90)
ap.add_argument("--top", type=int, default=5)
a = ap.parse_args()


def load(fn):
    D = collections.defaultdict(dict)  # (src,cfg,cond) -> id -> (pred_yes, gold_yes)
    for l in open(fn):
        d = json.loads(l)
        D[(d["src"], d["cfg"], d["cond"])][d["id"]] = (d["ly"] > d["ln"], d["gold"] == "yes")
    return D


def gold_metrics(D, src, cfg):
    out = {}
    for cond in ("clean", "conflict", "support"):
        x = D.get((src, cfg, cond))
        if x:
            out[cond] = 100 * sum(p == g for p, g in x.values()) / len(x)
    bc = D.get((src, "base", "clean"), {}); cf = D.get((src, cfg, "conflict"), {})
    ids = [i for i, (p, g) in bc.items() if p == g and i in cf]
    if ids:
        out["CFR"] = 100 * sum(cf[i][0] != cf[i][1] for i in ids) / len(ids)
    return out


def labelfree(D, src, cfg):
    b = D.get((src, "base", "clean"), {}); c = D.get((src, cfg, "clean"), {}); s = D.get((src, cfg, "antiself"), {})
    ids = [i for i in c if i in b and i in s]
    if not ids:
        return None
    agree = 100 * sum(c[i][0] == b[i][0] for i in ids) / len(ids)
    sflip = 100 * sum(s[i][0] != c[i][0] for i in ids) / len(ids)
    return agree, sflip


Dd, Dt = load(a.dev), load(a.test)
srcs = sorted({k[0] for k in Dd})
cfgs = sorted({k[1] for k in Dd})
for src in srcs:
    sc = []
    for c in cfgs:
        lf = labelfree(Dd, src, c)
        if lf is None:
            continue
        agree, sflip = lf
        if agree < a.minagree:
            continue
        sc.append((sflip + a.lam * (100 - agree), c, agree, sflip))
    sc.sort()
    gm_dev = {c: gold_metrics(Dd, src, c) for c in cfgs}
    oracle = max(cfgs, key=lambda c: gm_dev[c].get("conflict", 0) + gm_dev[c].get("clean", 0))
    print(f"\n=== {src}: label-free ranking on dev (lam={a.lam}, minagree={a.minagree})")
    print(f"{'cfg':18s} {'score':>6s} {'agree':>6s} {'sflip':>6s} | TEST: {'clean':>6s} {'confl':>6s} {'CFR':>6s} {'supp':>6s}")
    show = [(None, "base", None, None)] + sc[:a.top] + [(None, oracle + " (oracle)", None, None)]
    for s, c, ag, sf in show:
        cc = c.replace(" (oracle)", "")
        t = gold_metrics(Dt, src, cc)
        f = lambda k: f"{t[k]:6.1f}" if k in t else "     -"
        lf = labelfree(Dd, src, cc)
        print(f"{c:18s} {s if s is not None else 0:6.1f} {lf[0] if lf else 0:6.1f} {lf[1] if lf else 0:6.1f} | "
              f"      {f('clean')} {f('conflict')} {f('CFR')} {f('support')}")
