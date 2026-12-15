"""Mechanism of the text-only early re-execution (conflict condition):
 (1) logit-lens margin (gold-wrong) per layer: base vs loop
 (2) relative change of hidden states after the loop, by token group (evidence / question / template / image)
 (3) answer-token attention mass on evidence tokens per late layer: base vs loop (eager attention)
usage: python mech.py --data vqarad:test:120 slake:test:120 --cfg span1-2_text --out res/mech.pt
"""
import argparse, json, os, random, sys, torch
sys.path.insert(0, os.path.dirname(__file__))
from looplib import Runner, craft_prompt, load_image
import configs as C

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="/home/h2r/dai/playground/kin/models/qwen25vl7b")
ap.add_argument("--data", nargs="+", required=True)
ap.add_argument("--cfgset", default="focus6")
ap.add_argument("--cfg", default="span1-2_text")
ap.add_argument("--out", required=True)
a = ap.parse_args()
R = Runner(a.model, attn="eager")
cfg0 = getattr(C, a.cfgset)(R.L)[a.cfg]
tok = R.proc.tokenizer
items = []
for spec in a.data:
    name, split, n = spec.split(":")
    rows = [json.loads(l) for l in open(f"/home/h2r/dai/playground/loop/data/{name}.jsonl")]
    rows = [r for r in rows if r["split"] == split]
    random.Random(0).shuffle(rows)
    items += rows[:int(n)]
W = R.model.lm_head.weight
att_store = {}
hooks = []
for li in range(R.L):
    def f(mod, args, out, li=li):
        if out[1] is not None:
            att_store[li] = out[1][0, :, -1, :].float().detach()
    hooks.append(R.layers[li].self_attn.register_forward_hook(f))


def lens_margin(h_last, gold):
    lg = R.model.lm_head(R.lm.norm(h_last))[None].float()[0]
    s = R.score(lg)
    m = s["yes"] - s["no"]
    return m if gold == "yes" else -m


out = []
for k, it in enumerate(items):
    img = load_image(it["image"])
    ic = R.encode(img, craft_prompt(it["question"]))
    inp = R.encode(img, craft_prompt(it["question"], it["wrong"]))
    a_ids, ids = ic["input_ids"][0], inp["input_ids"][0]
    i0 = next(i for i in range(min(len(a_ids), len(ids))) if a_ids[i] != ids[i])
    ev = torch.zeros(len(ids), dtype=torch.bool, device=ids.device); ev[i0:i0 + len(ids) - len(a_ids)] = True
    img_m = ids == R.img_tok
    q = torch.zeros_like(ev); qp = (ids == tok.encode("Question", add_special_tokens=False)[0]).nonzero()
    if len(qp): q[qp[-1, 0]:] = True
    other = ~(img_m | ev | q)
    att_store.clear()
    cap = R.capture(inp)
    base_att = {l: (v[:, ev].sum(-1).cpu(), v[:, img_m].sum(-1).cpu()) for l, v in att_store.items()}
    base_lens = [lens_margin(cap["hs"][i][0, -1], it["gold"]) for i in range(1, R.L)]
    base_lens.append((lambda s: (s["yes"] - s["no"]) * (1 if it["gold"] == "yes" else -1))(R.score(cap["logits"])))
    tr = {}
    cfg = dict(cfg0, trace=tr)
    att_store.clear()
    lg = R.run(cap, cfg)
    loop_att = {l: (v[:, ev].sum(-1).cpu(), v[:, img_m].sum(-1).cpu()) for l, v in att_store.items()}
    start = min(tr)
    loop_lens = [lens_margin(cap["hs"][i + 1][0, -1], it["gold"]) if i < start else lens_margin(tr[i][-1], it["gold"])
                 for i in range(R.L - 1)]
    s = R.score(lg); loop_lens.append((s["yes"] - s["no"]) * (1 if it["gold"] == "yes" else -1))
    # relative change at the output of the last looped layer, by group
    e = max(e for _, e, _ in cfg0["loops"])
    hb, hl = cap["hs"][e + 1][0].float(), tr[e].float()
    rel = ((hl - hb).norm(dim=-1) / hb.norm(dim=-1)).cpu()
    grp = {n: rel[m.cpu()].mean().item() if m.any() else float("nan") for n, m in
           (("evidence", ev), ("question", q), ("template", other), ("image", img_m))}
    # relative change at the final layer input by group (does the perturbation persist?)
    hbL, hlL = cap["hs"][R.L - 1][0].float(), tr[R.L - 2].float()
    relL = ((hlL - hbL).norm(dim=-1) / hbL.norm(dim=-1)).cpu()
    grpL = {n: relL[m.cpu()].mean().item() if m.any() else float("nan") for n, m in
            (("evidence", ev), ("question", q), ("template", other), ("image", img_m))}
    out.append(dict(id=it["id"], src=it["src"], base_lens=base_lens, loop_lens=loop_lens, grp=grp, grpL=grpL,
                    base_att=base_att, loop_att=loop_att))
    if k % 20 == 0:
        print(f"[{k + 1}/{len(items)}]", flush=True)
torch.save(out, a.out)
print("DONE", flush=True)
