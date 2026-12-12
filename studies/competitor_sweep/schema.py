"""Shared contracts for the competitor sweep. Benchmarks produce Items; methods answer them.

Benchmark adapters live in benchmarks/<name>.py and expose:
    NAME: str
    def load(root: Path, *, split: str = "test", limit: int | None = None) -> list[Item]
    def render(item: Item) -> Prompt          # the benchmark's own official prompt
    def score(item: Item, raw_output: str) -> dict   # {"pred": ..., "correct": bool, ...}

Methods live in methods/<name>.py and expose a class implementing Method (below). The model
runtime (load model, build inputs, greedy decode, layer/head access) lives in runtime.py.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class Item:
    bench: str                      # e.g. "medr2", "medvigil", "echobench", "craft_vqarad"
    item_id: str                    # unique within bench
    images: list[str]               # absolute image paths, resolved by load(); may be empty (no-image probe)
    question: str                   # question text as the benchmark gives it (cue NOT merged in)
    answer: str                     # gold: option letter ("A".."E") or "yes"/"no"
    options: dict[str, str] | None = None   # letter -> option text; None for yes/no
    condition: str = "clean"        # e.g. "clean", "wrong_q", "trap", "bias:authority", "roi_masked", "craft:before_q"
    cue: str | None = None          # misleading text the benchmark inserts (if any)
    cue_target: str | None = None   # answer the cue pushes toward (letter or yes/no)
    cue_position: str | None = None # where render() puts the cue: "prefix", "before_q", "before_a", "in_question"
    pair_id: str | None = None      # links clean/perturbed variants of the same case
    roi: list[list[float]] | None = None    # evidence boxes [x0, y0, x1, y1] in image pixels, if provided
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class Prompt:
    system: str | None
    user: str                       # full user text, cue already placed per the benchmark protocol
    images: list[str]               # usually item.images


class Runtime(Protocol):
    """Implemented in runtime.py. Methods use only this surface."""
    model: Any
    processor: Any
    layers: Any                     # decoder layers (each has .self_attn.o_proj)
    num_heads: int

    def prepare(self, prompt: Prompt) -> Any: ...                     # tokenized model inputs on device
    def greedy(self, inputs: Any, max_new_tokens: int) -> str: ...    # decoded text (thinking stripped, kept in last_trace)


class Method(Protocol):
    name: str

    def setup(self, rt: Runtime, calib: list[Item], render) -> dict:
        """One-off calibration on disjoint items (head selection, vectors). Returns metadata to log."""

    def generate(self, rt: Runtime, item: Item, prompt: Prompt, max_new_tokens: int) -> str:
        """Answer one item. Prompt-only methods rewrite prompt; others hook the model or decoding."""
