"""Stage local MM-VisHal inputs and score the exported closed answers."""
import collections
import json
from pathlib import Path
import re
import sys


def stage(manifest, work, out, slake_images, rad_images, rad_detections=None):
    rows = json.loads(manifest.read_text())
    counts = collections.Counter()
    box_files = collections.defaultdict(set)
    image_files = collections.defaultdict(set)
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    staged = set()
    for row in rows:
        name = Path(row["img_name"])
        if name.is_absolute() or ".." in name.parts:
            raise ValueError(f"Expected a relative MM-VisHal image name: {name}")
        if row["source"] == "SLAKE":
            image_root = slake_images
            box_root = image_root / name.parent
            destination_dir = Path("slake") / name.parent
        elif row["source"] == "VQA-RAD":
            image_root = rad_images
            box_root = rad_detections / name.stem if rad_detections else None
            destination_dir = Path("vqarad") / name.stem
        else:
            raise ValueError(f"Unexpected MM-VisHal source: {row['source']}")
        dest = work / "images" / destination_dir
        dest.mkdir(parents=True, exist_ok=True)
        image = (image_root / name).resolve(strict=True)
        row["img_name"] = str(destination_dir / name.name)
        counts[row["source"]] += 1
        image_files[row["source"]].add(image)
        if dest in staged:
            continue
        staged.add(dest)
        for filename, target in ((name.name, image),
                                 ("detection.json", box_root / "detection.json" if box_root else None)):
            link = dest / filename
            if link.is_symlink():
                link.unlink()
            if target and target.is_file():
                link.symlink_to(target.resolve())
                if filename == "detection.json":
                    box_files[row["source"]].add(image)
    if not box_files["SLAKE"]:
        raise ValueError("The SLAKE mount contains no detection.json sidecars for MM-VisHal images")
    (work / "questions.json").write_text(json.dumps(rows))
    coverage = {source: {"questions": n, "images": len(image_files[source]),
                         "images_with_detection_json": len(box_files[source])}
                for source, n in counts.items()}
    (out / "input_coverage.json").write_text(json.dumps(coverage, indent=2) + "\n")


def prediction(text, row):
    text = text.strip()
    if row["question_type"] == "binary":
        match = re.match(r"(?i)^(yes|no)\b", text)
        return match[1].lower() if match else ""
    match = re.match(r"(?i)^(?:option\s+)?([A-D])(?:[.:)\s]|$)", text)
    if match:
        return match[1].lower()
    choices = row["choices"]
    if isinstance(choices, str):
        choices = re.split(r"(?:^|,\s*)[A-D][.:)]\s*", choices)[1:]
    clean = text.casefold().rstrip(".")
    for letter, option in zip("abcd", choices):
        if clean == re.sub(r"^[A-D][.:)]\s*", "", option.strip()).casefold().rstrip("."):
            return letter
    return ""


def score(questions, out):
    rows = json.loads(questions.read_text())
    expected = {row["qid"]: row for row in rows}
    if len(rows) != len(expected):
        raise ValueError("MM-VisHal question IDs must be unique")
    results = {}
    for mode in ("original", "text"):
        lines = [json.loads(line) for line in (out / f"{mode}.jsonl").read_text().splitlines()]
        if len(lines) != len(expected) or {line["question_id"] for line in lines} != expected.keys():
            raise ValueError(f"{mode} did not return one answer per MM-VisHal row")
        totals = collections.defaultdict(collections.Counter)
        for answer in lines:
            item = expected[answer["question_id"]]
            raw = answer["model_answer"]
            gold = item["answer"].strip()
            pred_choice, gold_choice = prediction(raw, item), prediction(gold, item)
            is_correct = bool(pred_choice and pred_choice == gold_choice)
            if not gold_choice and raw.strip():
                is_correct = raw.strip().casefold().rstrip(".") == gold.casefold().rstrip(".")
            for key in ("overall", item["source"]):
                totals[key]["n"] += 1
                totals[key]["correct"] += is_correct
                totals[key]["errors"] += bool(answer.get("metadata", {}).get("error"))
                totals[key]["text_roi_applied"] += bool(answer.get("has_detection_context"))
        results[mode] = {key: dict(counts, accuracy_percent=100 * counts["correct"] / counts["n"])
                         for key, counts in totals.items()}
    (out / "accuracy.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results))
    if any(group["overall"]["errors"] for group in results.values()):
        raise ValueError("Upstream reported inference errors. See output JSONL files.")


if __name__ == "__main__":
    command, *args = sys.argv[1:]
    paths = [Path(value) if value else None for value in args]
    {"stage": stage, "score": score}[command](*paths)
