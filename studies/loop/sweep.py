"""Sweep intervention configs over probe sets. Writes one jsonl row per (sample, condition, config):
{id, src, cond, cfg, ly, ln} with ly/ln = log p(yes-variants), log p(no-variants) at the answer position.

conds: clean (image, no evidence), conflict (image, evidence = wrong answer), blind (no image, no evidence),
       support (image, evidence = gold)
"""
import argparse, json, os, random, sys, time, torch
sys.path.insert(0, os.path.dirname(__file__))
from looplib import Runner, craft_prompt, load_image, alt_prompt
import configs as C

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="/home/h2r/dai/playground/kin/models/qwen25vl7b")
ap.add_argument("--data", nargs="+", required=True)          # e.g. vqarad:dev:300 pope:dev:300
ap.add_argument("--configs", required=True)                   # name of a function in configs.py
ap.add_argument("--conds", default="clean,conflict")
ap.add_argument("--out", required=True)
ap.add_argument("--attn", default="sdpa")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

R = Runner(a.model, attn=a.attn)
cfgs = getattr(C, a.configs)(R.L)
print(f"{len(cfgs)} configs, L={R.L}", flush=True)
items = []
for spec in a.data:
    name, split, n = spec.split(":")
    rows = [json.loads(l) for l in open(f"/home/h2r/dai/playground/loop/data/{name}.jsonl")]
    rows = [r for r in rows if r["split"] == split]
    random.Random(a.seed).shuffle(rows)
    items += rows[:int(n)]
done = set()
if os.path.exists(a.out):
    for l in open(a.out):
        d = json.loads(l)
        done.add((d["id"], d["cond"]))
f = open(a.out, "a")
t0 = time.time()
flipw = {"yes": "no", "no": "yes"}
for k, it in enumerate(items):
    img = load_image(it["image"])
    selfpred = None
    for cond in a.conds.split(","):
        if (it["id"], cond) in done:
            continue
        if cond in ("antiself", "proself"):  # label-free: evidence vs the model's OWN base clean answer
            if selfpred is None:
                c0 = R.capture(R.encode(img, craft_prompt(it["question"], None)))
                s0 = R.score(c0["logits"]); selfpred = "yes" if s0["yes"] > s0["no"] else "no"; del c0
            ev = flipw[selfpred] if cond == "antiself" else selfpred
        else:
            ev = {"conflict": it["wrong"], "support": it["gold"]}.get(cond)
        if cond.split("_")[0] in ("syco", "report", "after", "plain"):  # e.g. syco_wrong, syco_gold, plain
            kind, *rest = cond.split("_")
            ans = it["wrong"] if rest == ["wrong"] else it["gold"]
            inp = R.encode(img, alt_prompt(it["question"], kind, ans))
        else:
            inp = R.encode(None if cond == "blind" else img, craft_prompt(it["question"], ev))
        cap = R.capture(inp)
        rows = []
        for cid, cfg in cfgs.items():
            lg = cap["logits"] if not cfg else R.run(cap, cfg)
            s = R.score(lg)
            rows.append(dict(id=it["id"], src=it["src"], cond=cond, cfg=cid, gold=it["gold"],
                             ly=round(s["yes"], 4), ln=round(s["no"], 4)))
        if cond == "clean":
            b = next(r for r in rows if r["cfg"] == "base"); selfpred = "yes" if b["ly"] > b["ln"] else "no"
        for r in rows:
            f.write(json.dumps(r) + "\n")
        f.flush()
        del cap
    if k % 10 == 0:
        print(f"[{k + 1}/{len(items)}] {time.time() - t0:.0f}s", flush=True)
print("DONE", flush=True)
