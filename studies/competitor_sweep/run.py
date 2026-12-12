"""Competitor sweep driver: one model, one benchmark, a list of methods.

    python -m studies.competitor_sweep.run --bench medvigil --data-root /kaggle/input/... \
        --model-dir /kaggle/input/... --methods vanilla,viper,craft,hdas,vcd,vcd_pccd,sprg \
        --out $OUT_DIR/medvigil --limit 200 --calib 80

Writes <out>/<method>.jsonl (one row per item, appended, resumable) and <out>/summary.json.
Calibration items for methods that need them (HD-AS, ...) come from a disjoint pool: the
benchmark's train split when it has one, otherwise a seeded hold-out removed from evaluation.
"""
from __future__ import annotations

import argparse
import importlib
import json
import random
import time
from dataclasses import asdict
from pathlib import Path

SEED = 0
LONG_OUTPUT = {"viper", "cot"}  # prompt methods whose instruction asks for intermediate text


def bench_module(name):
    return importlib.import_module(f"studies.competitor_sweep.benchmarks.{name}")


def split_items(bench, root, limit, calib_n):
    items = bench.load(root, split="test")
    calib = []
    try:
        calib = bench.load(root, split="train")
    except (ValueError, FileNotFoundError, KeyError):
        pass
    rng = random.Random(SEED)
    if calib:
        calib = rng.sample(calib, min(calib_n, len(calib)))
    elif calib_n:
        # Hold out whole cases (pair_id) so calibration never shares an image with evaluation.
        groups = sorted({it.pair_id or it.item_id for it in items})
        held = set(rng.sample(groups, min(calib_n, len(groups) // 5)))
        calib = [it for it in items if (it.pair_id or it.item_id) in held]
        items = [it for it in items if (it.pair_id or it.item_id) not in held]
    items.sort(key=lambda it: it.item_id)
    if limit:
        groups = sorted({it.pair_id or it.item_id for it in items})
        keep = set(random.Random(SEED).sample(groups, min(limit, len(groups))))
        items = [it for it in items if (it.pair_id or it.item_id) in keep]
    return items, calib


def baseline_rows(out, name):
    """Vanilla rows of the same run, needed for CRAFT-style C2W/W2C transitions."""
    path = out / "vanilla.jsonl"
    if name == "vanilla" or not path.exists():
        return None
    return [json.loads(line) for line in path.open()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--data-root", required=True, type=Path)
    ap.add_argument("--model-dir", required=True, type=Path)
    ap.add_argument("--methods", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--limit", type=int, default=0, help="number of cases (pair groups); 0 = all")
    ap.add_argument("--calib", type=int, default=80)
    ap.add_argument("--max-new-tokens", type=int, default=0, help="0 = 16 for Instruct, 4096 for Thinking")
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--deadline-min", type=float, default=0,
                    help="stop cleanly after this many minutes (0 = no limit); Kaggle kills a session at 12h "
                         "and the outputs of a killed run may be lost, so stop early and keep the partial results")
    args = ap.parse_args()
    deadline = time.time() + args.deadline_min * 60 if args.deadline_min > 0 else float("inf")

    from studies.competitor_sweep.methods.registry import create
    from studies.competitor_sweep.runtime import QwenVLRuntime

    bench = bench_module(args.bench)
    items, calib = split_items(bench, args.data_root, args.limit, args.calib)
    args.out.mkdir(parents=True, exist_ok=True)
    rt = QwenVLRuntime.from_pretrained(args.model_dir, is_thinking=args.thinking)
    m = getattr(rt, "model", None)
    print(f"[load] dtype={getattr(m, 'dtype', '?')} "
          f"devices={sorted({str(v) for v in (getattr(m, 'hf_device_map', None) or {}).values()})} "
          f"items={len(items)} calib={len(calib)}", flush=True)
    max_new = args.max_new_tokens or (4096 if args.thinking else 16)
    manifest = {"bench": args.bench, "model_dir": str(args.model_dir), "thinking": args.thinking,
                "n_items": len(items), "n_calib": len(calib), "max_new_tokens": max_new, "methods": {}}

    for name in args.methods.split(","):
        if time.time() > deadline:
            print(f"[deadline] not starting {name}", flush=True)
            manifest["methods"][name] = {"skipped": "deadline"}
            continue
        method = create(name)
        # Methods that make the model write intermediate text need room before the final answer.
        budget = max(max_new, 512) if name in LONG_OUTPUT else max_new
        started = time.time()
        meta = method.setup(rt, calib, bench.render) or {}
        path = args.out / f"{name}.jsonl"
        done = set()
        if path.exists():
            done = {json.loads(line)["item_id"] for line in path.open()}
        rows = []
        todo = [it for it in items if it.item_id not in done]
        print(f"[{name}] setup {time.time() - started:.0f}s; {len(todo)} items to run "
              f"({len(done)} already done)", flush=True)
        loop_start, n_empty, partial = time.time(), 0, False
        with path.open("a") as stream:
            for k, item in enumerate(todo, 1):
                if time.time() > deadline:
                    partial = True
                    print(f"[deadline] {name} stopped after {k - 1}/{len(todo)} items", flush=True)
                    break
                prompt = bench.render(item)
                raw = method.generate(rt, item, prompt, budget)
                n_empty += not str(raw).strip()
                if k <= 3 or k % 25 == 0 or k == len(todo):
                    rate = (time.time() - loop_start) / k
                    print(f"[{name}] {k}/{len(todo)}  {rate:.1f}s/item  "
                          f"eta {rate * (len(todo) - k) / 60:.0f}min  empty={n_empty}  "
                          f"last={str(raw)[:60]!r}", flush=True)
                row = {"item_id": item.item_id, "condition": item.condition, "pair_id": item.pair_id,
                       "gold": item.answer, "cue_target": item.cue_target, "raw": raw,
                       "trace": getattr(rt, "last_trace", None), **bench.score(item, raw)}
                stream.write(json.dumps(row) + "\n")
                stream.flush()
        rows = [json.loads(line) for line in path.open()]
        from studies.competitor_sweep.benchmarks.metrics import summarize
        manifest["methods"][name] = {"setup": meta, "minutes": round((time.time() - started) / 60, 1),
                                     "partial": partial, "n_rows": len(rows),
                                     "summary": summarize(args.bench, rows, baseline=baseline_rows(args.out, name))}
        (args.out / "summary.json").write_text(json.dumps(manifest, indent=2, default=str))
        print(json.dumps({name: manifest["methods"][name]["summary"]}, default=str), flush=True)


if __name__ == "__main__":
    main()
