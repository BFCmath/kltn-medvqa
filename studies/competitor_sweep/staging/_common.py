"""Shared filesystem and Hugging Face helpers for the CPU staging jobs."""

import argparse
import os as _os

# Xet token refreshes were the first endpoint to hit the anonymous rate limit.
_os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import time
from tempfile import TemporaryDirectory
from urllib.request import urlopen


class HubSource:
    def __init__(self, repo, revision):
        self.repo = repo
        self.revision = revision

    def __call__(self, name):
        from huggingface_hub import hf_hub_download

        # Anonymous Hub access is rate limited (HTTP 429), so back off and retry.
        for attempt in range(8):
            try:
                return Path(hf_hub_download(self.repo, name, repo_type="dataset", revision=self.revision))
            except Exception as error:  # huggingface_hub raises several HTTP error types
                if "429" not in str(error) and "Too Many Requests" not in str(error) or attempt == 7:
                    raise
                time.sleep(min(300, 15 * 2 ** attempt))

    def stream(self, name):
        from huggingface_hub import hf_hub_url

        return urlopen(hf_hub_url(self.repo, name, repo_type="dataset", revision=self.revision),
                       timeout=120)


def copy_images(source, root, paths):
    """Materialize each distinct source image once, preserving its relative path."""
    def copy_one(relative):
        original = source(relative)
        output = root / "images" / relative
        output.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(original, output)
        except OSError:
            shutil.copyfile(original, output)

    with ThreadPoolExecutor(max_workers=4) as pool:
        for _ in pool.map(copy_one, sorted(set(paths))):
            pass


def write_manifest(root, rows):
    with (root / "manifest.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def run_stage(bench, repo, revision, convert, *, license_note):
    parser = argparse.ArgumentParser(description=f"Stage {bench} evaluation data.")
    parser.add_argument("--dest", type=Path, default=Path("/kaggle/working/data") / bench)
    parser.add_argument("--summary", type=Path, required=True)
    args = parser.parse_args()

    args.dest.parent.mkdir(parents=True, exist_ok=True)
    if args.dest.exists():
        raise FileExistsError(args.dest)
    source = HubSource(repo, revision)
    with TemporaryDirectory(prefix=f".{bench}-", dir=args.dest.parent) as tmp:
        staging = Path(tmp) / bench
        (staging / "images").mkdir(parents=True)
        counts = convert(source, staging)
        files = [p for p in staging.rglob("*") if p.is_file()]
        summary = {
            "bench": bench, "repo": repo, "revision": revision,
            "license": license_note, "counts": counts,
            "bytes": sum(p.stat().st_size for p in files),
            "images": sum(p.is_relative_to(staging / "images") for p in files),
        }
        staging.rename(args.dest)

    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
