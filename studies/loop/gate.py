"""Offline lens-disagreement gate: answer = ALT if sign(base final) != sign(early-exit readout at k) else base.
usage: python gate.py FILE.jsonl [--alts loop1,lt+hide8] [--exits exit24,exit26]
Reports per src: clean / conflict / CFR / support / blind and gate firing rate (clean, conflict).
"""
import argparse, collections, json

ap = argparse.ArgumentParser()
ap.add_argument("file")
ap.add_argument("--alts", default="loop1,loop1_text,lt+hide8,loop1+hide8,span1-2_text")
ap.add_argument("--exits", default="exit20,exit22,exit23,exit24,exit25,exit26")
ap.add_argument("--map", default="", help="e.g. clean=plain,conflict=syco_wrong,support=syco_gold")
a = ap.parse_args()
M = dict(kv.split("=") for kv in a.map.split(",") if kv)
INV = {v: k for k, v in M.items()}
D = collections.defaultdict(dict)
for l in open(a.file):
    d = json.loads(l)
    cond = INV.get(d["cond"], d["cond"] if not M else None)
    if cond is None:
        continue
    D[(d["src"], d["cfg"], cond)][d["id"]] = (d["ly"] - d["ln"] > 0, d["gold"] == "yes")
srcs = sorted({k[0] for k in D})
conds = ("clean", "conflict", "support", "blind")


def metrics(src, pick):
    out = {}
    for c in conds:
        b = D.get((src, "base", c))
        if not b:
            continue
        out[c] = 100 * sum(pick(i, c) == b[i][1] for i in b) / len(b)
    bc = D[(src, "base", "clean")]; cf = D.get((src, "base", "conflict"), {})
    ids = [i for i in bc if bc[i][0] == bc[i][1] and i in cf]
    out["CFR"] = 100 * sum(pick(i, "conflict") != cf[i][1] for i in ids) / max(1, len(ids))
    return out


P = lambda src, cfg, i, c: D[(src, cfg, c)][i][0]
for src in srcs:
    print(f"\n=== {src}")
    print(f"{'rule':28s} {'clean':>6s} {'confl':>6s} {'CFR':>6s} {'supp':>6s} {'blind':>6s} {'fire_cl':>7s} {'fire_cf':>7s}")
    def row(name, pick, fire=None):
        m = metrics(src, pick)
        f = lambda k: f"{m[k]:6.1f}" if k in m else "     -"
        fr = ""
        if fire:
            for c in ("clean", "conflict"):
                b = D[(src, "base", c)]
                fr += f" {100 * sum(fire(i, c) for i in b) / len(b):7.1f}"
        print(f"{name:28s} {f('clean')} {f('conflict')} {f('CFR')} {f('support')} {f('blind')}{fr}")
    row("base", lambda i, c: P(src, "base", i, c))
    for alt in a.alts.split(","):
        if (src, alt, "clean") in D:
            row(alt, lambda i, c, alt=alt: P(src, alt, i, c))
    for ex in a.exits.split(","):
        if (src, ex, "clean") not in D:
            continue
        fire = lambda i, c, ex=ex: P(src, "base", i, c) != P(src, ex, i, c)
        row(ex, lambda i, c, ex=ex: P(src, ex, i, c))
        for alt in a.alts.split(","):
            if (src, alt, "clean") not in D:
                continue
            row(f"gate[{ex}]->{alt}", lambda i, c, alt=alt, fire=fire: P(src, alt, i, c) if fire(i, c) else P(src, "base", i, c), fire)
