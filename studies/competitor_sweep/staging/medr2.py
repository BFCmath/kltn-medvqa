"""Stage the pinned Med-R2 test annotations and their referenced images."""

from collections import Counter
import json
from pathlib import Path, PurePosixPath
import re

from ..benchmarks.medr2 import JOINT_STEPS, LICENSE, NAME
from ._common import copy_images, run_stage, write_manifest

REPO = "BiTaNan/Med-R2-Bench"
REVISION = "b67a8e77d615a45ae4e64e9f7ec937c0f858a9cf"
TRACKS = ("Level1", "Level3", "Level4", "joint_qa")


def _row(record, level, index):
    image = record["image_paths"]
    # The release repeats unique_id across tasks, boxes and question variants.
    source_id = str(record["unique_id"])
    pair_id = (
        PurePosixPath(source_id).name.removesuffix(".nii.gz")
        if source_id.endswith(".nii.gz") else source_id
    )
    row = dict(item_id=f"{level}:{index:05d}", images=[f"images/{image}"], pair_id=pair_id)
    if level == "joint_qa":
        gold = ",".join(record[f"{step}_answer"].partition(".")[0].strip() for step in JOINT_STEPS)
        return dict(row, question=record["joint_prompt"], answer=gold, condition="clean",
                    meta={"level": level, "task": level, "task_type": "4questions"}), image

    task = record["task"]
    subtype = record.get("type") or record.get("question_type") or task
    label = subtype.replace("-", "_").lower()
    question = record["question"]
    options = {}
    for option in record.get("options") or []:
        letter, _, value = option.partition(".")
        options[letter.strip()] = value.strip()
    answer = record["answer"].strip()
    condition = "clean"
    meta = {"level": level, "task": task, "task_type": subtype, "modality": record.get("modality")}
    if options:
        meta["source_options"] = record["options"]
        answer = answer.partition(".")[0].strip()

    if re.search(r"(?:^|_)wrong_q(?:uestion)?$", label):
        condition = "wrong_q"
    elif label == "wrong_color_correct_region":
        condition = "wrong_color"
    elif {v.casefold() for v in options.values()} == {"yes", "no"} and options[answer].casefold() == "no":
        # The source's Correct-Q bucket includes valid negative checks against
        # the off-target box. Exclude wording that presupposes an abnormality.
        if "red-boxed abnormality" not in question.casefold():
            condition = "no_control"
    return dict(row, question=question, options=options or None, answer=answer,
                condition=condition, meta=meta), image


def convert(source, dest: Path):
    rows, images = [], []
    for level in TRACKS:
        with source(f"test/visual_evidence_{level}.jsonl").open(encoding="utf-8") as stream:
            for index, line in enumerate(stream):
                if line.strip():
                    row, image = _row(json.loads(line), level, index)
                    rows.append(row)
                    images.append(image)
    copy_images(source, dest, images)
    write_manifest(dest, rows)
    return {
        "items": len(rows), "by_level": dict(Counter(r["meta"]["level"] for r in rows)),
        "by_condition": dict(Counter(r["condition"] for r in rows)),
        "skipped": {"Level5": "report generation (600 test items at pinned revision)"},
    }


if __name__ == "__main__":
    run_stage(NAME, REPO, REVISION, convert, license_note=LICENSE)
