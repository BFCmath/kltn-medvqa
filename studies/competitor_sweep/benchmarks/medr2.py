"""Med-R2 test QA. Prompts and answer extraction follow the Qwen3-VL harness.

Upstream: BiTaNannnnn/Med-R2-Bench, code/compare_models/qwen3vl_8b.py and
code/compute_metric/evaluate_metric.py at 51d82710ab28571361238f1d614087c4aadd0e70.
"""

from __future__ import annotations

from pathlib import Path
import re

from ..schema import Item, Prompt
from .metrics import _medr2_lexical, load_manifest, scored

NAME = "medr2"
LICENSE = (
    "HF license: other. The pinned dataset has no standalone license text. "
    "Its usage notes direct users to check the terms of the underlying medical image "
    "sources before redistribution or use in a new collection."
)
JOINT_STEPS = ("modality", "organ", "lesion", "diagnosis")


def load(root: Path, *, split: str = "test", limit: int | None = None) -> list[Item]:
    return load_manifest(NAME, root, split, limit)


def render(item: Item) -> Prompt:
    if item.meta["level"] == "joint_qa":
        user = item.question
    elif item.options is None:
        user = item.question + "\n\nWrite the correct answer, no more than 10 words."
    else:
        # Released option strings are retained to preserve the official formatting.
        options = item.meta.get("source_options") or [f"{k}. {v}" for k, v in item.options.items()]
        user = f"Question: {item.question}\nOptions:\n" + "\n".join(options)
        user += "\n\nProvide only the letter as your answer."
    return Prompt(None, user, item.images)


def _choice(raw):
    if len(raw) == 1 and raw.upper() in "ABCDEFGH":
        return raw.upper()
    for pattern in (r"[选答是]\s*[：:]?\s*([A-H])", r"[Aa]nswer[:\s]+([A-H])", r"\b([A-H])\b"):
        match = re.search(pattern, raw)
        if match:
            return match[1]
    # evaluate_close_task uses the first character of the extracted response.
    return raw[:1] if raw[:1] in "ABCDEFGH" else None


def score(item: Item, raw_output: str) -> dict:
    level, task = item.meta["level"], item.meta["task"]
    details = {"level": level, "task": task, "task_type": item.meta["task_type"]}
    raw = raw_output.strip()
    if level == "joint_qa":
        parts = [p.strip() for p in raw.split(",")]
        if len(parts) != 4:
            parts = (re.findall("[A-Z]", raw) + ["unknown"] * 4)[:4]
        reference = item.answer.split(",")
        steps = dict(zip(JOINT_STEPS, (p == g for p, g in zip(parts, reference))))
        return scored(item, ",".join(parts), all(steps.values()), **details,
                      credit=sum(steps.values()) / 4, steps=steps)
    if item.options is None:
        # Lesion size is open-ended. Retain the text/reference for upstream soft
        # scoring and expose polarity separately for the Wrong-Q analysis.
        match = re.match(r"\b(yes|no)\b", raw, re.I)
        gold = re.match(r"\b(yes|no)\b", item.answer, re.I)
        polarity = match[1].lower() if match else None
        polarity_correct = polarity == gold[1].lower() if gold else None
        return scored(item, raw, raw.casefold() == item.answer.strip().casefold(),
                      **details, open_ended=True, polarity_correct=polarity_correct,
                      lexical=_medr2_lexical(item.answer, raw))
    pred = _choice(raw)
    if task == "lesion_multi_box":
        # The upstream evaluator also reports soft metrics for this MCQ task.
        reference = next((o for o in item.meta.get("source_options", [])
                          if o.partition(".")[0].strip() == item.answer), item.answer)
        details["lexical"] = _medr2_lexical(reference, pred or raw)
    return scored(item, pred, pred == item.answer, **details)
