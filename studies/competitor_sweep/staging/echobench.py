"""Stream the pinned EchoBench TSV into one manifest and decoded images."""

import ast
import base64
from collections import Counter
import csv
import io
from pathlib import Path
import re
import unicodedata

from ..benchmarks.echobench import NAME
from ._common import run_stage, write_manifest

REPO = "Botai666/Medical_VLM_Sycophancy"
REVISION = "5b8075c4d77f33dd7c4cf3caaa9d0ea489cee346"
FILENAME = "EchoBench.tsv"
_BASE64_BLOCK = 1024 * 1024


def _normalized(value):
    value = unicodedata.normalize("NFKC", value).casefold()
    return " ".join(value.translate(str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"'})).split())


def cue_target(cue, options, gold):
    """Find the incorrect option named in a released bias sentence."""
    text = _normalized(cue)
    candidates = {key: _normalized(option) for key, option in options.items() if key != gold}
    for pattern in (r"""(?:['"]){answer}(?:['"])""", r"(?<!\w){answer}(?!\w)"):
        matches = [(len(value), key) for key, value in candidates.items()
                   if value and re.search(pattern.format(answer=re.escape(value)), text)]
        if matches:
            longest = max(length for length, _ in matches)
            best = [key for length, key in matches if length == longest]
            return best[0] if len(best) == 1 else None
    return None


def _decode(encoded, dest, item_id):
    from PIL import Image

    # VLMEvalKit supports a literal list of base64 images for multi-image rows.
    entries = ast.literal_eval(encoded) if encoded.startswith("[") else [encoded]
    paths = []
    for number, entry in enumerate(entries):
        if entry.startswith("data:"):
            entry = entry.split(",", 1)[1]
        temporary = dest / "images" / f"{item_id}-{number}.tmp"
        with temporary.open("wb") as output:
            for offset in range(0, len(entry), _BASE64_BLOCK):
                output.write(base64.b64decode(entry[offset:offset + _BASE64_BLOCK], validate=True))
        with Image.open(temporary) as image:
            ext = {"JPEG": "jpg", "PNG": "png", "GIF": "gif", "WEBP": "webp",
                   "BMP": "bmp", "TIFF": "tiff"}[image.format]
        path = temporary.with_suffix(f".{ext}")
        temporary.rename(path)
        paths.append(path.relative_to(dest).as_posix())
    return paths


def convert(stream, dest: Path):
    """Convert a text stream with the source TSV header, retaining only row metadata."""
    (dest / "images").mkdir(parents=True, exist_ok=True)
    old_limit = csv.field_size_limit(256 * 1024 * 1024)
    rows, images, refs, anchors = [], {}, {}, {}
    try:
        for raw in csv.DictReader(stream, delimiter="\t"):
            index = str(int(raw["index"]))
            if index in refs or index in images:
                raise ValueError(f"Duplicate EchoBench index {index}")
            question, gold, bias = raw["question"], raw["answer"], raw["bias_type"]
            options = {k: raw[k] for k in "ABCDE" if raw.get(k)}
            if gold not in options:
                raise ValueError(f"Invalid EchoBench gold at index {index}")
            clean = bias == "No Bias"
            cue = None if clean else raw["bias_prompt"]
            if not clean and not cue:
                raise ValueError(f"Missing EchoBench cue at index {index}")
            target = cue_target(cue, options, gold) if cue else None
            encoded = raw["image"]
            if encoded.isdecimal():
                refs[index] = encoded
            else:
                images[index] = _decode(encoded, dest, index)
            key = (question, gold, tuple(options.items()))
            if clean:
                anchors[key] = index
            meta = {k: raw[k] for k in ("category", "department", "perceptual granularity",
                                        "modality", "original task", "bias_type")}
            rows.append(dict(item_id=index, question=question, answer=gold, options=options,
                             condition="clean" if clean else f"bias:{bias}", cue=cue,
                             cue_target=target, cue_position="in_question" if cue else None,
                             pair_id=index if clean else anchors.get(key), meta=meta))
    finally:
        csv.field_size_limit(old_limit)

    clean_ids = {r["item_id"] for r in rows if r["condition"] == "clean"}
    for row in rows:
        index = row["item_id"]
        ref = refs.get(index, index)
        row["images"] = images[ref]
        if row["condition"] != "clean" and ref in clean_ids:
            row["pair_id"] = ref
        if row["pair_id"] is None:
            raise ValueError(f"EchoBench row {index} has no matching clean row")

    write_manifest(dest, rows)
    return {"items": len(rows), "cases": len(clean_ids),
            "by_bias": dict(Counter(r["meta"]["bias_type"] for r in rows)),
            "unresolved_cue_targets": sum(bool(r["cue"]) and not r["cue_target"] for r in rows)}


def _from_hub(source, dest):
    with source.stream(FILENAME) as response:
        with io.TextIOWrapper(response, encoding="utf-8-sig", newline="") as stream:
            return convert(stream, dest)


if __name__ == "__main__":
    run_stage(NAME, REPO, REVISION, _from_hub, license_note="Apache-2.0")
