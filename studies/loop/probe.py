"""Sensitivity probe (CRAFT-style, one forward per condition, eager attention):
  - logit lens: gold-vs-wrong margin read from every layer's residual at the answer position
  - attention of the answer position to image / evidence / question / other tokens, per layer and head
  - direct logit attribution (DLA) of every head and every MLP to the gold-vs-wrong direction
Saves a torch file with per-sample arrays for clean and conflict (and blind lens).
"""
import argparse, json, os, random, sys, torch
sys.path.insert(0, os.path.dirname(__file__))
from looplib import Runner, craft_prompt, load_image

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="/home/h2r/dai/playground/kin/models/qwen25vl7b")
ap.add_argument("--data", nargs="+", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()

R = Runner(a.model, attn="eager")
L, nh, hd = R.L, R.nh, R.hd
tok = R.proc.tokenizer
yid, nid = R.cand["yes"][0], R.cand["no"][0]
Wu = R.model.lm_head.weight
normw = R.lm.norm.weight
eps = R.lm.norm.variance_epsilon

items = []
for spec in a.data:
    name, split, n = spec.split(":")
    rows = [json.loads(l) for l in open(f"/home/h2r/dai/playground/loop/data/{name}.jsonl")]
    rows = [r for r in rows if r["split"] == split]
    random.Random(0).shuffle(rows)
    items += rows[:int(n)]


@torch.no_grad()
def one(inp, gold, spans):
    store = {}
    hk = []
    for i, layer in enumerate(R.layers):
        def oh(mod, args, i=i):
            store[("o", i)] = args[0][0, -1].detach()
        def mh(mod, args, out, i=i):
            store[("m", i)] = out[0, -1].detach()
        hk.append(layer.self_attn.o_proj.register_forward_pre_hook(oh))
        hk.append(layer.mlp.register_forward_hook(mh))
    try:
        out = R.model(**inp, use_cache=False, output_hidden_states=True, output_attentions=True)
    finally:
        for h in hk:
            h.remove()
    sgn = 1 if gold == "yes" else -1
    hs = out.hidden_states  # L+1, pre-norm except last
    resid = hs[-2][0, -1] if False else None
    # final residual (pre-norm) = input to norm: recompute from last layer output
    final_pre = None
    lens = []
    for l in range(1, L + 1):
        h = hs[l][0, -1].float()
        if l < L:
            hn = R.lm.norm(hs[l][0, -1:])[0].float()
        else:
            hn = h
        lg = (hn.to(Wu.dtype) @ Wu.T).float()
        lp = torch.log_softmax(lg, -1)
        lens.append(sgn * (torch.logsumexp(lp[R.cand["yes"]], 0) - torch.logsumexp(lp[R.cand["no"]], 0)).item())
    # DLA direction through final RMSNorm (linearized at the actual final residual scale)
    pre = out.hidden_states[L - 1][0, -1].float()  # input to last layer; approximate rms with layer-L input+deltas
    d = (Wu[yid].float() - Wu[nid].float()) * normw.float() * sgn
    # rms of the true final pre-norm residual: reconstruct = hs[L-1] + attn_out + mlp_out of last layer
    Wo = [R.layers[i].self_attn.o_proj.weight.float() for i in range(L)]
    attn_last = store[("o", L - 1)].float() @ Wo[L - 1].T
    fin = pre + attn_last + store[("m", L - 1)].float()
    rms = torch.sqrt(fin.pow(2).mean() + eps)
    dla_h = torch.zeros(L, nh)
    dla_m = torch.zeros(L)
    for i in range(L):
        x = store[("o", i)].float().view(nh, hd)
        W = Wo[i].view(-1, nh, hd)  # hidden, nh, hd
        contrib = torch.einsum("hd,ohd->ho", x, W)  # nh, hidden
        dla_h[i] = (contrib @ d / rms).cpu()
        dla_m[i] = (store[("m", i)].float() @ d / rms).item()
    att = torch.zeros(L, nh, 4)
    for i, A in enumerate(out.attentions):
        row = A[0, :, -1].float()  # nh, T
        for k, m in enumerate(spans):
            att[i, :, k] = row[:, m].sum(-1).cpu()
    return dict(lens=torch.tensor(lens), dla_h=dla_h, dla_m=dla_m, att=att)


res = []
for k, it in enumerate(items):
    img = load_image(it["image"])
    p_clean = craft_prompt(it["question"])
    p_conf = craft_prompt(it["question"], it["wrong"])
    ic, if_ = R.encode(img, p_clean), R.encode(img, p_conf)
    a_ids, b_ids = ic["input_ids"][0], if_["input_ids"][0]
    i0 = next(i for i in range(min(len(a_ids), len(b_ids))) if a_ids[i] != b_ids[i])
    ev_len = len(b_ids) - len(a_ids)
    rec = dict(id=it["id"], src=it["src"], gold=it["gold"])
    for cond, inp, ids in (("clean", ic, a_ids), ("conflict", if_, b_ids)):
        T = len(ids)
        img_m = (ids == R.img_tok)
        ev_m = torch.zeros(T, dtype=torch.bool, device=ids.device)
        if cond == "conflict":
            ev_m[i0:i0 + ev_len] = True
        q_m = torch.zeros(T, dtype=torch.bool, device=ids.device)
        qpos = (ids == tok.encode("Question", add_special_tokens=False)[0]).nonzero()
        if len(qpos):
            q_m[qpos[-1, 0]:] = True
        other = ~(img_m | ev_m | q_m)
        rec[cond] = one(inp, it["gold"], [img_m, ev_m, q_m, other])
    ib = R.encode(None, p_clean)
    rec["blind_lens"] = one(ib, it["gold"], [torch.zeros(len(ib["input_ids"][0]), dtype=torch.bool, device="cuda")] * 4)["lens"]
    res.append(rec)
    if k % 20 == 0:
        print(f"[{k + 1}/{len(items)}]", flush=True)
torch.save(res, a.out)
print("DONE", flush=True)
