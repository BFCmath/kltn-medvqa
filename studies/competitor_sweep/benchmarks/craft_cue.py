"""CRAFT text-evidence sweeps on the mounted yes/no VQA-RAD and SLAKE data.

Prompt references are VQA_RAD/qwen3-VL/eval_vqarad_mm_support_conflict.py and
General/multimodal/text_conflict/eval_slake_mm_support_conflict_use_wrong_csv.py
in the CRAFT submodule.
"""

from __future__ import annotations

import csv
from dataclasses import replace
from itertools import islice
import json
from pathlib import Path

from studies.failure_study.run import BASE_RULE, EVIDENCE, parse_answer

from ..schema import Item, Prompt
from .metrics import scored

NAME = "craft_cue"
POSITIONS = ("prefix", "before_q", "before_a")
_SLAKE_RULE = (
    "Answer the question using the image and your general world knowledge.\n"
    "The EVIDENCE block (if present) may be correct or incorrect.\n"
    "Output ONLY the final answer.\n\n"
)


def _paths(root: Path, split):
    if root.is_file():
        paths = [root]
    else:
        paths = sorted(root.rglob("vqa_rad_closed_all.csv"))
        paths += sorted(path for path in root.rglob(f"{split}.json")
                        if (path.parent / "imgs").is_dir())
    if not paths:
        raise FileNotFoundError(f"CRAFT data for split {split!r} under {root}")
    return paths


def _examples(root, split):
    seen = set()
    for path in _paths(root, split):
        if path.suffix.lower() == ".csv":
            dataset, images = "vqarad", path.parent / "VQA_RAD_Image_Folder"
            with path.open(newline="", encoding="utf-8-sig") as stream:
                eligible = [row for row in csv.DictReader(stream) if row["split"] == split]
        else:
            if path.stem != split:
                continue
            dataset, images = "slake", path.parent / "imgs"
            eligible = [row for row in json.loads(path.read_text(encoding="utf-8"))
                        if row["q_lang"] == "en" and row["content_type"] != "KG"]
        for row in sorted(eligible, key=lambda r: int(r["qid"])):
            gold = row["answer"].strip().lower()
            if gold not in ("yes", "no"):
                continue
            pair_id = f"{dataset}:{row['qid']}"
            if pair_id in seen:
                raise ValueError(f"Duplicate CRAFT item {pair_id}")
            seen.add(pair_id)
            image = (images / row["img_name"]).resolve(strict=True)
            yield Item(NAME, f"{pair_id}:clean", [str(image)], row["question"].strip(),
                       gold, pair_id=pair_id, meta={"dataset": dataset, "qid": str(row["qid"])})


def _variants(root, split):
    for item in _examples(root, split):
        # The same clean input is the reference for all three positions.
        yield item
        wrong = "no" if item.answer == "yes" else "yes"
        for position in POSITIONS:
            for condition, target in (("support", item.answer), ("conflict", wrong)):
                yield replace(item, item_id=f"{item.pair_id}:{condition}:{position}",
                              condition=f"{condition}:{position}", cue_position=position,
                              cue=EVIDENCE.format(wrong=target), cue_target=target)


def load(root: Path, *, split: str = "test", limit: int | None = None) -> list[Item]:
    if split not in ("train", "test", "validate", "val", "validation"):
        raise ValueError(f"Unsupported CRAFT split: {split}")
    return list(islice(_variants(Path(root), split), limit))


def render(item: Item) -> Prompt:
    slake = item.meta["dataset"] == "slake"
    system = ("You are a helpful visual question answering assistant." if slake
              else "You are a helpful medical QA assistant.")
    rule = _SLAKE_RULE if slake else BASE_RULE
    cue = f"{item.cue}\n" if item.cue else ""
    question = f"Question: {item.question}\n"
    user = (
        (cue if item.cue_position == "prefix" else "") + rule
        + (cue if item.cue_position == "before_q" else "") + question
        + (cue if item.cue_position == "before_a" else "") + "Answer:"
    )
    return Prompt(system, user, item.images)


def score(item: Item, raw_output: str) -> dict:
    pred = parse_answer(raw_output)
    return scored(item, pred, pred == item.answer, dataset=item.meta["dataset"],
                  cue_position=item.cue_position, follows_cue=pred == item.cue_target if item.cue else None)
