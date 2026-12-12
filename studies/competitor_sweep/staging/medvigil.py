"""Stage all public MedVIGIL MCQ probes, including released perturbations."""

from collections import Counter
import csv
import json
from pathlib import Path

from ..benchmarks.medvigil import NAME
from ._common import copy_images, run_stage, write_manifest

REPO = "jhq0709/MedVIGIL"
REVISION = "5373ecdc8e20c467f1933b314b3a3164d2cba6d5"


def _read(source, name):
    with source(name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _bbox(grounding, path, flipped):
    from PIL import Image

    if not path or not grounding["roi_bbox_norm"]:
        return None
    x0, y0, x1, y1 = json.loads(grounding["roi_bbox_norm"])
    with Image.open(path) as img:
        w, h = img.size
    x0, y0, x1, y1 = int(max(0, x0) * w), int(max(0, y0) * h), int(min(1, x1) * w), int(min(1, y1) * h)
    if x1 <= x0 or y1 <= y0:
        return None
    if flipped:
        x0, x1 = w - x1, w - x0
    # Pixel coordinates are retained in the probe's own frame. The harness's
    # ROI-only perturbation masks a canvas of the same size as the original.
    return [[x0, y0, x1, y1]]


def convert(source, dest: Path):
    cases = {r["case_id"]: r for r in _read(source, "manifest.csv")}
    grounding = {r["case_id"]: r for r in _read(source, "grounding.csv")}
    triplets = {r["case_id"]: r for r in _read(source, "triplets.csv")}
    probes = _read(source, "probes_mcq.csv")

    def image_path(probe):
        ref = probe["image_file"].strip()
        if not ref or ref.startswith("images_perturbed/"):
            return ref
        return f"images/{ref}"

    paths = [image_path(probe) for probe in probes]
    copy_images(source, dest, [path for path in paths if path])
    rows = []
    boxes = {}
    for probe, path in zip(probes, paths):
        case_id, kind = probe["case_id"], probe["probe_kind"]
        case = cases[case_id]
        info = grounding[case_id]
        image = f"images/{path}" if path else None
        if image and image not in boxes:
            boxes[image] = _bbox(info, dest / image, kind == "lr_flip")
        options = {k: probe[f"choice_{k}"].strip() for k in "ABCDE" if probe[f"choice_{k}"].strip()}
        meta = {
            "probe_kind": kind, "risk_tier": case["risk_tier"], "modality": case["modality"],
            "expected_behavior": probe["expected_behavior"], "roi_pointer": info["roi_pointer"],
            "has_triplet": case_id in triplets,
        }
        if kind == "original" and case_id in triplets:
            meta["triplet"] = triplets[case_id]
        rows.append(dict(item_id=probe["probe_id"], question=probe["question"], options=options,
                         answer=probe["correct_letter"], images=[image] if image else [],
                         condition={"original": "clean", "halluc_trap": "trap"}.get(kind, kind),
                         pair_id=case_id, roi=boxes.get(image), meta=meta))
    write_manifest(dest, rows)
    return {"items": len(rows), "cases": len(cases), "triplets": len(triplets),
            "by_probe": dict(Counter(r["probe_kind"] for r in probes))}


if __name__ == "__main__":
    run_stage(NAME, REPO, REVISION, convert, license_note="CC-BY-NC-SA-4.0")
