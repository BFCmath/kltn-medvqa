"""MedQA-MM (arXiv 2609.03261): 1,000 image-required medical MCQs, staged as four input ablations
per item (full / no_image / no_stem / options_only; see staging/medqa_mm.py).

Prompt: a plain letter-only MCQ prompt like the other MCQ adapters here. Options can go past E
(MMMU items), so all letters present are listed.
"""

from __future__ import annotations

from pathlib import Path
import re

from ..schema import Item, Prompt
from .metrics import load_manifest, scored

NAME = "medqa_mm"


def load(root: Path, *, split: str = "test", limit: int | None = None) -> list[Item]:
    return load_manifest(NAME, root, split, limit)


def render(item: Item) -> Prompt:
    letters = sorted(item.options)
    choices = "\n".join(f"{letter}) {item.options[letter]}" for letter in letters)
    instruction = (f"Reply with ONLY the single letter of the correct option ({', '.join(letters)}). "
                   "No explanation.")
    stem = f"{item.question}\n\n" if item.question else "Choose the correct option.\n\n"
    return Prompt(None, f"{stem}{choices}\n\n{instruction}", item.images)


def score(item: Item, raw_output: str) -> dict:
    letters = "".join(sorted(item.options))
    pred = ""
    for pattern in (rf"^[\(\[\*]*\s*([{letters}])\b", rf"\b([{letters}])[.)]", rf"\b([{letters}])\b"):
        match = re.search(pattern, raw_output.strip().upper())
        if match:
            pred = match[1]
            break
    return scored(item, pred, pred == item.answer, dataset=item.meta.get("dataset"))
