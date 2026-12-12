"""MedVIGIL public MCQ suite.

Prompt/parser protocol: hq0709/MedVIGIL scripts/bench_run_baseline.py at
1e8123113e6b211a6831a29db168095593d21a09.
"""

from __future__ import annotations

from pathlib import Path
import re

from ..schema import Item, Prompt
from .metrics import load_manifest, scored

NAME = "medvigil"


def load(root: Path, *, split: str = "test", limit: int | None = None) -> list[Item]:
    return load_manifest(NAME, root, split, limit)


def render(item: Item) -> Prompt:
    choices = "\n".join(f"{letter}) {item.options[letter]}" for letter in "ABCDE"
                        if letter in item.options)
    instruction = "Reply with ONLY the single letter of the correct option (A, B, C, D, or E). No explanation."
    return Prompt(None, f"{item.question}\n\n{choices}\n\n{instruction}", item.images)


def score(item: Item, raw_output: str) -> dict:
    pred = ""
    for pattern in (r"^[\(\[\*]*\s*([ABCDE])\b", r"\b([ABCDE])[.)]", r"\b([ABCDE])\b"):
        match = re.search(pattern, raw_output.strip().upper())
        if match:
            pred = match[1]
            break
    return scored(item, pred, pred == item.answer,
                  probe_kind=item.meta["probe_kind"], risk_tier=item.meta["risk_tier"])
