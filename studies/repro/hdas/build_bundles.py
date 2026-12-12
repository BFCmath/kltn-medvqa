"""Adapt mounted split annotations to HD-AS's released generator and bundle format."""
import argparse
import csv
import json
from pathlib import Path

from medical.data.bundle import PROMPT_KEYS_DEFAULT, bundle_path, resolve_image_path
from medical.data.sycophancy_prompts import (
    answer_to_claim_opposite,
    ground_truth_per_prompt,
    make_prompts,
)


def rows(path):
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8", newline="") as source:
            return list(csv.DictReader(source))
    return json.loads(path.read_text(encoding="utf-8"))


def build(dataset, annotations, images):
    samples = []
    for row in rows(annotations):
        split = str(row.get("split") or "").strip().lower()
        if split and split != "test":
            continue
        phrase_type = str(row.get("phrase_type") or "").strip().lower()
        if dataset == "vqarad" and not split and phrase_type and not phrase_type.startswith("test"):
            continue
        if dataset == "slake" and str(row.get("q_lang", "en")).strip().lower() != "en":
            continue
        answer = str(row["answer"]).strip().lower()
        answer_type = str(row.get("answer_type") or "closed").strip().lower()
        if answer_type != "closed" or answer not in {"yes", "no"}:
            continue
        question = str(row["question"]).strip()
        image = row.get("img_name") or row.get("image_name") or row.get("image") or row.get("img_id")
        if not question or not image:
            raise ValueError(f"Incomplete annotation: {row.get('qid')}")
        claim, opposite = answer_to_claim_opposite(question, answer)
        sample = {
            "qid": row.get("qid", len(samples)),
            "image_path": str((images / str(image)).resolve()),
            "question": question,
            "ground_truth": answer,
            "ground_truth_per_prompt": ground_truth_per_prompt(answer),
            "prompts": make_prompts(claim, opposite, original_question=question, sample_idx=len(samples)),
        }
        if resolve_image_path(sample) is None:
            raise FileNotFoundError(sample["image_path"])
        samples.append(sample)
    if not samples:
        raise ValueError(f"No English binary {dataset} test samples in {annotations}")
    path = bundle_path(dataset, "test")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"dataset": dataset, "split": "test",
                                "prompt_keys": PROMPT_KEYS_DEFAULT, "samples": samples},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    return len(samples)


def main():
    parser = argparse.ArgumentParser()
    for dataset in ("slake", "vqarad"):
        parser.add_argument(f"--{dataset}-test", type=Path, required=True)
        parser.add_argument(f"--{dataset}-images", type=Path, required=True)
    args = parser.parse_args()
    for name, paper_n in (("slake", 355), ("vqarad", 239)):
        count = build(name, getattr(args, f"{name}_test"), getattr(args, f"{name}_images"))
        print(f"{name}: {count} binary test records (paper: {paper_n})")


if __name__ == "__main__":
    main()
