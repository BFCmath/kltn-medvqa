"""Vanilla (unmodified prompt + greedy decoding) baseline method."""

from __future__ import annotations

from typing import Callable

from studies.competitor_sweep.schema import Item, Prompt, Runtime


class VanillaMethod:
    """Pass the benchmark prompt directly to greedy decoding."""

    name: str = "vanilla"

    def setup(
        self,
        rt: Runtime,
        calib: list[Item],
        render: Callable[[Item], Prompt],
    ) -> dict:
        return {}

    def generate(
        self,
        rt: Runtime,
        item: Item,
        prompt: Prompt,
        max_new_tokens: int,
    ) -> str:
        inputs = rt.prepare(prompt)
        return rt.greedy(inputs, max_new_tokens)
