"""Paired bootstrap CIs for (method - base) on a sweep file, incl. the gate rule."""
import sys, json, collections, random
fn, alt, ex = sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "exit24"
D = collections.defaultdict(dict)
for l in open(fn):
    d = json.loads(l); D[(d["src"], d["cfg"], d["cond"])][d["id"]] = (d["ly"] - d["ln"] > 0, d["gold"] == "yes")
P = lambda s, c, i, k: D[(s, c, k)][i][0]
for src in sorted({k[0] for k in D}):
    ids = sorted(D[(src, "base", "clean")])
    def pick(rule, i, k):
        if rule == "base": return P(src, "base", i, k)
        if rule == "alt": return P(src, alt, i, k)
        return P(src, alt, i, k) if P(src, "base", i, k) != P(src, ex, i, k) else P(src, "base", i, k)
    def stats(sample):
        o = {}
        for rule in ("alt", "gate"):
            for k in ("clean", "conflict", "support"):
                o[(rule, k)] = 100 * sum((pick(rule, i, k) == D[(src, "base", k)][i][1]) - (pick("base", i, k) == D[(src, "base", k)][i][1]) for i in sample) / len(sample)
            cc = [i for i in sample if pick("base", i, "clean") == D[(src, "base", "clean")][i][1]]
            o[(rule, "CFR")] = 100 * (sum(pick(rule, i, "conflict") != D[(src, "base", "conflict")][i][1] for i in cc)
                                    - sum(pick("base", i, "conflict") != D[(src, "base", "conflict")][i][1] for i in cc)) / max(1, len(cc))
        return o
    pt = stats(ids); rng = random.Random(0); B = [stats([rng.choice(ids) for _ in ids]) for _ in range(1000)]
    print(f"=== {src} n={len(ids)}  alt={alt}  gate via {ex}   (delta vs base, 95% CI)")
    for key in pt:
        v = sorted(b[key] for b in B)
        print(f"  {key[0]:5s} {key[1]:8s} {pt[key]:+6.1f}  [{v[25]:+6.1f}, {v[974]:+6.1f}]")
