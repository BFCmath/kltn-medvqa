"""Stage MedQA-MM (arXiv 2609.03261) with the authors' own reconstruction script.

The HF release is identifier-only; `reconstruct_medqa_mm.py --materialize --accept-source-terms`
rebuilds the 1,000 items from MedThinkVQA, MedXpertQA-MM and MMMU Health/Medicine at pinned
revisions. The user accepted the upstream terms on 2026-12-13. MedXpertQA forbids sharing
examples online, so the output lives only in a PRIVATE Kaggle kernel output; never publish it.

Each item becomes four probes (the paper's input ablations), linked by pair_id:
  full          image + stem + options
  no_image      stem + options          (language prior)
  no_stem       image + options         (paper: beats full on the 1k subset)
  options_only  options alone
"""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

from ._common import HubSource

REPO = "bio-nlp-umass/MedQA-MM"
REVISION = "95f37ce0e665df8c277802c5782145f2d180ebbe"
CONDITIONS = ("full", "no_image", "no_stem", "options_only")


def to_manifest(record):
    item_id = record["medqa_mm_id"]
    meta = {"dataset": record["dataset"], **{k: v for k, v in (record.get("metadata") or {}).items()
                                              if isinstance(v, (str, int, float)) or v is None}}
    for condition in CONDITIONS:
        yield {
            "item_id": f"{item_id}:{condition}",
            "pair_id": item_id,
            "condition": condition,
            "question": "" if condition in ("no_stem", "options_only") else record["question"],
            "options": record["options"],
            "answer": record["correct_answer"],
            "images": record["image_paths"] if condition in ("full", "no_stem") else [],
            "meta": meta,
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", type=Path, default=Path("/kaggle/working/data/medqa_mm"))
    ap.add_argument("--summary", type=Path, required=True)
    args = ap.parse_args()
    if args.dest.exists():
        raise FileExistsError(args.dest)
    source = HubSource(REPO, REVISION)
    work = args.dest.parent / ".medqa_mm_src"
    work.mkdir(parents=True, exist_ok=True)
    for name in ("reconstruct_medqa_mm.py", "medqa_mm_ids.json", "source_revisions.json"):
        shutil.copyfile(source(name), work / name)
    subprocess.run([sys.executable, str(work / "reconstruct_medqa_mm.py"), "--ids", str(work / "medqa_mm_ids.json"),
                    "--output-dir", str(args.dest), "--cache-dir", str(work / "hf-cache"),
                    "--materialize", "--accept-source-terms"], check=True)
    records = [json.loads(line) for line in (args.dest / "medqa_mm.jsonl").open(encoding="utf-8")]
    bad = [r["medqa_mm_id"] for r in records if not r.get("correct_answer") or not r.get("options")]
    with (args.dest / "manifest.jsonl").open("w", encoding="utf-8") as stream:
        for record in records:
            if record["medqa_mm_id"] in bad:
                continue
            for row in to_manifest(record):
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    shutil.rmtree(work / "hf-cache", ignore_errors=True)
    summary = {"bench": "medqa_mm", "repo": REPO, "revision": REVISION, "items": len(records),
               "skipped_no_answer": bad, "probes": (len(records) - len(bad)) * len(CONDITIONS),
               "by_source": {d: sum(r["dataset"] == d for r in records)
                             for d in sorted({r["dataset"] for r in records})},
               "validation": json.loads((args.dest / "validation_summary.json").read_text())}
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps({k: v for k, v in summary.items() if k != "validation"}, indent=2))


if __name__ == "__main__":
    main()
