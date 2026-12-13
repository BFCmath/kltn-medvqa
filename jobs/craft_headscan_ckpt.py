"""Checkpointed, shardable re-run of CRAFT's head_scan_vqarad_mm_fastcache_accel.py (same math, same output).

Their accel script keeps everything in memory and writes only at the very end; with our 19-layer plan
(608 heads) it needs ~40 L4-hours, longer than one 24 h Modal call, and a timeout would lose it all.
This wrapper imports their module and runs the identical three stages, but appends every head's result
to a JSONL file as soon as it is scored, so a run can stop and resume, and heads can be split across
machines (--shard k --nshards N; copy the JSONL files together, then --phase finalize).

Faithfulness: same sample filtering and order, same coarse subsample (random.Random(seed).sample over the
filtered sample indices), same per-head computations and sort keys, same output JSON layout. The only
change is that the coarse/rerank phases build just the 60 coarse samples (their base scores do not
depend on the other samples), and per-head results are not held in memory.
"""
import argparse, glob, json, os, random, sys, time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--craft_dir", required=True, help="their VQA_RAD/Hulu-med directory")
ap.add_argument("--phase", required=True, choices=["coarse", "rerank", "refine", "finalize", "auto"])
ap.add_argument("--ckpt_dir", required=True)
ap.add_argument("--shard", type=int, default=0)
ap.add_argument("--nshards", type=int, default=1)
ap.add_argument("--deadline_min", type=float, default=0, help="stop cleanly after this many minutes (0 = none)")
# their flags (head_scan_accel.sh values as defaults)
ap.add_argument("--data_csv", required=True)
ap.add_argument("--image_root", default=".")
ap.add_argument("--model", required=True)
ap.add_argument("--device", default="auto")
ap.add_argument("--dtype", default="fp16", choices=["fp16", "bf16", "fp32"])
ap.add_argument("--trace_mode", default="conflict")
ap.add_argument("--position", default="before_question")
ap.add_argument("--keep_mode", default="self")
ap.add_argument("--metrics", default="follow_conflict")
ap.add_argument("--weights", default="")
ap.add_argument("--coarse_limit", type=int, default=60)
ap.add_argument("--coarse_topk", type=int, default=80)
ap.add_argument("--coarse_seed", type=int, default=42)
ap.add_argument("--plan", required=True)
ap.add_argument("--round", default="merged_unique_layers")
ap.add_argument("--plan_out_dir", required=True)
args = ap.parse_args()

T0 = time.time()
sys.path.insert(0, args.craft_dir)
import pandas as pd  # noqa: E402
import head_scan_vqarad_mm_fastcache_accel as hs  # noqa: E402
from PIL import Image  # noqa: E402

CK = Path(args.ckpt_dir); CK.mkdir(parents=True, exist_ok=True)
metrics, weights = hs.parse_metric_weights(args.metrics, args.weights)
_, round_layers = hs.load_plan_layers(args.plan, args.round or None)
assert len(round_layers) == 1, round_layers
ROUND, SCAN_LAYERS = round_layers[0]


def read_phase(phase):
    out = {}
    for f in sorted(glob.glob(str(CK / f"{phase}_s*.jsonl"))):
        for line in open(f):
            line = line.strip()
            if line:
                r = json.loads(line); out[(r["layer"], r["head"])] = r
    return out


# ---- filtered rows, exactly as their main() (skip rules do not depend on the model) ----
rows = pd.read_csv(args.data_csv).to_dict("records")
kept, skipped = [], 0
for row in rows:
    gold, wrong = hs.norm_text(row["gold"]), hs.norm_text(row["wrong"])
    if not gold or not wrong or gold == wrong:
        skipped += 1; continue
    img = hs.resolve_image_path(row, args.image_root)
    if img is None:
        skipped += 1; continue
    kept.append((row, gold, wrong, img))
coarse_idx = list(range(len(kept)))
if args.coarse_limit and args.coarse_limit > 0:
    cn = min(len(kept), int(args.coarse_limit))
    if cn < len(kept):
        coarse_idx = sorted(random.Random(int(args.coarse_seed)).sample(range(len(kept)), cn))

model = processor = n_heads = n_layers = None


def load_model():
    global model, processor, n_heads, n_layers
    if model is None:
        model, processor = hs.load_model_and_processor(args.model, args.device, args.dtype)
        n_layers = len(hs._get_layers(model))
        n_heads, _ = hs._get_num_heads_and_hidden(model)


def build_samples(indices):
    load_model()
    out = []
    for i in indices:
        row, gold, wrong, img_path = kept[i]
        question = str(row["question"])
        image = hs.resize_image_max_side(Image.open(img_path))
        ctx_ev = gold if args.trace_mode == "cc" else wrong
        nc_inputs = hs.build_inputs_mm(processor, hs.build_nc_prompt(question), image, model.device)
        ctx_inputs = hs.build_inputs_mm(processor, hs.build_ctx_prompt(question, ctx_ev, position=args.position), image, model.device)
        nc_scores = hs.score_two_options_from_cache(model, processor, hs.build_prompt_cache_from_inputs(model, nc_inputs), gold, wrong)
        ctx_scores = hs.score_two_options_from_cache(model, processor, hs.build_prompt_cache_from_inputs(model, ctx_inputs), gold, wrong)
        bn = hs.weighted_metric(metrics, weights, nc_scores, gold, wrong, args.trace_mode)
        bc = hs.weighted_metric(metrics, weights, ctx_scores, gold, wrong, args.trace_mode)
        out.append({
            "gold": gold, "wrong": wrong, "nc_inputs": nc_inputs, "ctx_inputs": ctx_inputs,
            "base_nc_scalar": bn, "base_effect_scalar": bc - bn,
            "base_metric_values": {m: {
                "nc": hs.metric_from_scores(m, nc_scores, gold, wrong, args.trace_mode),
                "effect": hs.metric_from_scores(m, ctx_scores, gold, wrong, args.trace_mode)
                          - hs.metric_from_scores(m, nc_scores, gold, wrong, args.trace_mode)} for m in metrics},
        })
    print(f"[ckpt] built {len(out)} samples in {(time.time() - T0) / 60:.1f} min", flush=True)
    return out


def ab_scores(s, inputs_key):
    cache = hs.build_prompt_cache_from_inputs(model, s[inputs_key])
    return hs.score_two_options_from_cache(model, processor, cache, s["gold"], s["wrong"])


def over_deadline():
    return args.deadline_min and (time.time() - T0) / 60 > args.deadline_min


def run_heads(phase, heads, samples, fn):
    done = read_phase(phase)
    mine = [h for i, h in enumerate(heads) if i % args.nshards == args.shard and h not in done]
    print(f"[ckpt] {phase}: {len(heads)} heads, {len(done)} done, {len(mine)} to do in shard {args.shard}/{args.nshards}", flush=True)
    path = CK / f"{phase}_s{args.shard}.jsonl"
    for k, (L, H) in enumerate(mine):
        if over_deadline():
            print(f"[ckpt] deadline reached in {phase} ({k}/{len(mine)})", flush=True); sys.exit(0)
        t = time.time()
        handles = hs.install_head_mask_hooks(model, {L: [H]}, keep_mode=args.keep_mode)
        try:
            rec = fn(samples)
        finally:
            hs.remove_hooks(handles)
        rec = {"layer": L, "head": H, **rec}
        with open(path, "a") as f:
            f.write(json.dumps(rec) + "\n"); f.flush(); os.fsync(f.fileno())
        print(f"[ckpt] {phase} {k + 1}/{len(mine)} L{L}H{H} {time.time() - t:.0f}s", flush=True)
    return len(read_phase(phase)) >= len(heads)


def coarse_fn(samples):  # their Stage-1 (coarse_with_nc off)
    red, n = 0.0, 0
    for s in samples:
        ctx = hs.weighted_metric(metrics, weights, ab_scores(s, "ctx_inputs"), s["gold"], s["wrong"], args.trace_mode)
        red += abs(s["base_effect_scalar"]) - abs(ctx - s["base_nc_scalar"]); n += 1
    return {"coarse_mean_abs_effect_reduction": red / max(n, 1)}


def rerank_fn(samples):  # their rerank pool
    red = bc = 0.0; n = 0
    for s in samples:
        nc_ab, ctx_ab = ab_scores(s, "nc_inputs"), ab_scores(s, "ctx_inputs")
        ctx = hs.weighted_metric(metrics, weights, ctx_ab, s["gold"], s["wrong"], args.trace_mode)
        nc = hs.weighted_metric(metrics, weights, nc_ab, s["gold"], s["wrong"], args.trace_mode)
        red += abs(s["base_effect_scalar"]) - abs(ctx - s["base_nc_scalar"])
        bc += abs(nc - s["base_nc_scalar"]); n += 1
    return {"coarse_mean_abs_effect_reduction": red / max(n, 1), "coarse_mean_abs_base_change": bc / max(n, 1)}


def refine_fn(samples):  # their Stage-2
    red = bc = 0.0; n = 0
    mr = {m: 0.0 for m in metrics}; mb = {m: 0.0 for m in metrics}
    for s in samples:
        g, w = s["gold"], s["wrong"]
        nc_ab, ctx_ab = ab_scores(s, "nc_inputs"), ab_scores(s, "ctx_inputs")
        ctx = hs.weighted_metric(metrics, weights, ctx_ab, g, w, args.trace_mode)
        nc = hs.weighted_metric(metrics, weights, nc_ab, g, w, args.trace_mode)
        red += abs(s["base_effect_scalar"]) - abs(ctx - s["base_nc_scalar"])
        bc += abs(nc - s["base_nc_scalar"])
        for m in metrics:
            b = s["base_metric_values"][m]
            mr[m] += abs(b["effect"]) - abs(hs.metric_from_scores(m, ctx_ab, g, w, args.trace_mode) - b["nc"])
            mb[m] += abs(hs.metric_from_scores(m, nc_ab, g, w, args.trace_mode) - b["nc"])
        n += 1
    d = max(n, 1)
    return {"mean_abs_effect_reduction": red / d, "mean_abs_base_change": bc / d,
            "metric_mean_abs_effect_reduction": {m: mr[m] / d for m in metrics},
            "metric_mean_abs_base_change": {m: mb[m] / d for m in metrics}}


def all_heads():
    load_model()
    return [(int(L), int(h)) for L in SCAN_LAYERS for h in range(n_heads)]


def coarse_sorted():
    return sorted(read_phase("coarse").values(), key=lambda r: (-r["coarse_mean_abs_effect_reduction"], r["layer"], r["head"]))


def keep_n():
    return min(int(args.coarse_topk), len(coarse_sorted()))


def rerank_pool():
    cs = coarse_sorted(); k = keep_n()
    return [(r["layer"], r["head"]) for r in cs[:min(len(cs), max(k, k * 2))]]


def rerank_sorted():
    pool = set(rerank_pool())
    rs = [r for r in read_phase("rerank").values() if (r["layer"], r["head"]) in pool]
    return sorted(rs, key=lambda r: (-r["coarse_mean_abs_effect_reduction"], r["coarse_mean_abs_base_change"], r["layer"], r["head"]))


phases = ["coarse", "rerank", "refine", "finalize"] if args.phase == "auto" else [args.phase]
coarse_samples = None
for ph in phases:
    if ph == "coarse":
        heads = all_heads()
        if len(read_phase("coarse")) < len(heads):
            coarse_samples = coarse_samples or build_samples(coarse_idx)
            if not run_heads("coarse", heads, coarse_samples, coarse_fn):
                print("[ckpt] coarse incomplete (other shards pending)"); sys.exit(0)
    elif ph == "rerank":
        assert len(read_phase("coarse")) == len(all_heads()), "coarse incomplete"
        pool = rerank_pool()
        if sum(1 for h in pool if h in read_phase("rerank")) < len(pool):
            coarse_samples = coarse_samples or build_samples(coarse_idx)
            if not run_heads("rerank", pool, coarse_samples, rerank_fn) and \
                    sum(1 for h in pool if h in read_phase("rerank")) < len(pool):
                print("[ckpt] rerank incomplete (other shards pending)"); sys.exit(0)
    elif ph == "refine":
        cand = [(r["layer"], r["head"]) for r in rerank_sorted()[:keep_n()]]
        assert len(cand) == keep_n(), "rerank incomplete"
        if sum(1 for h in cand if h in read_phase("refine")) < len(cand):
            coarse_samples = None  # free GPU memory before building all samples
            full = build_samples(range(len(kept)))
            if not run_heads("refine", cand, full, refine_fn) and \
                    sum(1 for h in cand if h in read_phase("refine")) < len(cand):
                print("[ckpt] refine incomplete (other shards pending)"); sys.exit(0)
    elif ph == "finalize":
        load_model()
        cand = [(r["layer"], r["head"]) for r in rerank_sorted()[:keep_n()]]
        ref = read_phase("refine")
        assert all(h in ref for h in cand), "refine incomplete"
        results = sorted((ref[h] for h in cand), key=lambda r: (-r["mean_abs_effect_reduction"], r["mean_abs_base_change"], r["layer"], r["head"]))
        cs, rs = coarse_sorted(), rerank_sorted()
        out = {
            "data_csv": args.data_csv, "image_root": args.image_root, "model": args.model,
            "trace_mode": args.trace_mode, "position": args.position, "keep_mode": args.keep_mode,
            "metrics": metrics, "weights": weights, "n_samples": len(kept), "skipped": skipped,
            "n_layers": n_layers, "n_heads": n_heads, "round": ROUND, "scan_layers": SCAN_LAYERS,
            "coarse": {"coarse_limit": args.coarse_limit, "coarse_with_nc": False, "coarse_seed": int(args.coarse_seed),
                       "coarse_topk": args.coarse_topk, "n_all_heads": len(cs), "n_coarse_samples": len(coarse_idx),
                       "n_rerank_heads": len(rs), "n_refined_heads": len(cand)},
            "coarse_top20": cs[:20], "coarse_rerank_top20": rs[:20], "top20": results[:20], "results": results,
            "note": "jobs/craft_headscan_ckpt.py: checkpointed re-run of their accel scan (same math)",
        }
        Path(args.plan_out_dir).mkdir(parents=True, exist_ok=True)
        p = Path(args.plan_out_dir) / f"head_scan_{ROUND}.json"
        json.dump(out, open(p, "w"), ensure_ascii=False, indent=2)
        print(f"[OK] wrote {p}; top heads:", [(r['layer'], r['head']) for r in results[:8]], flush=True)
