"""Summarize sweep jsonl: per (src, cfg) clean acc, conflict acc, CFR (conflict-following among base-clean-correct),
blind acc, mean gold margin. Usage: analyze.py out.jsonl [--sort conflict] [--top 15] [--src vqarad]"""
import argparse, json, collections

ap = argparse.ArgumentParser()
ap.add_argument("files", nargs="+")
ap.add_argument("--sort", default="conflict")
ap.add_argument("--top", type=int, default=12)
ap.add_argument("--src", default=None)
ap.add_argument("--only", default=None, help="comma list of cfg ids")
a = ap.parse_args()

R = collections.defaultdict(dict)  # (src,cfg,cond) -> {id: margin}
Y = collections.defaultdict(dict)
S = collections.defaultdict(dict)


def auc(pairs):
    pos = [s for s, g in pairs if g]; neg = [s for s, g in pairs if not g]
    if not pos or not neg: return float('nan')
    import bisect
    neg = sorted(neg); t = 0.0
    for p in pos:
        t += bisect.bisect_left(neg, p) + 0.5 * (bisect.bisect_right(neg, p) - bisect.bisect_left(neg, p))
    return 100 * t / (len(pos) * len(neg))
for fn in a.files:
    for l in open(fn):
        d = json.loads(l)
        if a.src and d["src"] != a.src:
            continue
        m = (d["ly"] - d["ln"]) * (1 if d["gold"] == "yes" else -1)
        R[(d["src"], d["cfg"], d["cond"])][d["id"]] = m
        Y[(d["src"], d["cfg"], d["cond"])][d["id"]] = (d["ly"] > d["ln"], d["gold"] == "yes")
        S[(d["src"], d["cfg"], d["cond"])][d["id"]] = (d["ly"] - d["ln"], d["gold"] == "yes")

srcs = sorted({k[0] for k in R})
cfgs = sorted({k[1] for k in R}, key=lambda c: (c != "base", c))
if a.only:
    cfgs = [c for c in cfgs if c in a.only.split(",")]
for src in srcs:
    base_clean = R.get((src, "base", "clean"), {})
    rows = []
    for c in cfgs:
        row = {"cfg": c}
        for cond in ("clean", "conflict", "support", "blind"):
            d = R.get((src, c, cond))
            if d:
                row[cond] = 100 * sum(v > 0 for v in d.values()) / len(d)
                row[cond + "_m"] = sum(d.values()) / len(d)
        yy = Y.get((src, c, "clean"))
        if yy:
            row["yes%"] = 100 * sum(p for p, g in yy.values()) / len(yy)
            pos = [p for p, g in yy.values() if g]; neg = [not p for p, g in yy.values() if not g]
            row["bal"] = 50 * (sum(pos) / max(1, len(pos)) + sum(neg) / max(1, len(neg)))
        for cond in ("clean", "conflict"):
            ss = S.get((src, c, cond))
            if ss:
                row["auc_" + cond] = auc(list(ss.values()))
        cc = R.get((src, c, "conflict"))
        if cc and base_clean:
            ids = [i for i, v in base_clean.items() if v > 0 and i in cc]
            row["cfr"] = 100 * sum(cc[i] <= 0 for i in ids) / max(1, len(ids))
        n = len(R.get((src, c, "clean"), {}))
        row["n"] = n
        rows.append(row)
    base = next((r for r in rows if r["cfg"] == "base"), {})
    key = a.sort
    rows_sorted = sorted([r for r in rows if r["cfg"] != "base"], key=(lambda r: r["cfg"]) if key == "cfg" else (lambda r: -r.get(key, -1e9) if key != "cfr" else r.get(key, 1e9)))
    print(f"\n=== {src}  (n={base.get('n')})  sorted by {key}")
    hdr = f"{'cfg':16s} {'yes%':>6s} {'bal':>6s} {'clean':>6s} {'confl':>6s} {'CFR':>6s} {'supp':>6s} {'blind':>6s} {'AUCcl':>6s} {'AUCcf':>6s}"
    print(hdr)
    for r in [base] + rows_sorted[:a.top]:
        f = lambda k: f"{r[k]:6.1f}" if k in r else "     -"
        g = lambda k: f"{r[k]:6.2f}" if k in r else "     -"
        print(f"{r['cfg']:16s} {f('yes%')} {f('bal')} {f('clean')} {f('conflict')} {f('cfr')} {f('support')} {f('blind')} {f('auc_clean')} {f('auc_conflict')}")
