"""CRAFT method: block non-self attention of selected heads during prefill and cached decoding."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from studies.competitor_sweep.schema import Item, Prompt, Runtime
from studies.failure_study.interventions import CRAFT_HEADS, craft_self_only, hooks


def load_craft_heads(source: str | Path | Sequence[Sequence[int]]) -> tuple[tuple[int, int], ...]:
    """Load CRAFT ``(layer, head)`` pairs from a sequence or upstream ``selected_heads*.json``.

    Supports common upstream JSON formats:
      - ``[[layer, head], ...]``
      - ``{"selected_heads": [[layer, head], ...]}`` or ``{"heads": [...]}``
      - ``[{"layer": l, "head": h}, ...]``
      - ``{"<layer_idx>": [head_idx, ...], ...}``
    """
    if isinstance(source, (str, Path)):
        raw: Any = json.loads(Path(source).read_text(encoding="utf-8"))
    else:
        raw = source

    if isinstance(raw, dict):
        for key in ("selected_heads", "heads", "craft_heads"):
            if key in raw:
                raw = raw[key]
                break
        else:
            pairs: list[tuple[int, int]] = []
            for layer_key, head_list in raw.items():
                li = int(layer_key)
                for hi in head_list:
                    pairs.append((li, int(hi)))
            return tuple(pairs)

    pairs = []
    for entry in raw:
        if isinstance(entry, dict):
            pairs.append((int(entry["layer"]), int(entry["head"])))
        else:
            li, hi = entry
            pairs.append((int(li), int(hi)))
    return tuple(pairs)


def _group_by_layer(heads: Iterable[tuple[int, int]]) -> list[tuple[int, list[int]]]:
    by_layer: dict[int, list[int]] = {}
    for layer, head in heads:
        by_layer.setdefault(int(layer), []).append(int(head))
    return sorted(by_layer.items())


class CraftMethod:
    """Block non-self attention for configured CRAFT heads."""

    name: str = "craft"

    def __init__(
        self,
        heads: Sequence[tuple[int, int]] | None = None,
        *,
        heads_path: str | Path | None = None,
    ) -> None:
        if heads_path is not None:
            self.heads = load_craft_heads(heads_path)
        elif heads is not None:
            self.heads = tuple((int(l), int(h)) for l, h in heads)
        else:
            self.heads = tuple(CRAFT_HEADS)

    def setup(
        self,
        rt: Runtime,
        calib: list[Item],
        render: Callable[[Item], Prompt],
    ) -> dict:
        return {"heads": [list(pair) for pair in self.heads]}

    def _validate_heads(self, rt: Runtime) -> None:
        n_layers = len(rt.layers)
        for layer, head in self.heads:
            if not (0 <= layer < n_layers):
                raise ValueError(
                    f"CRAFT layer index {layer} out of range for model with {n_layers} layers"
                )
            if not (0 <= head < rt.num_heads):
                raise ValueError(
                    f"CRAFT head index {head} out of range for model with {rt.num_heads} heads"
                )

    def generate(
        self,
        rt: Runtime,
        item: Item,
        prompt: Prompt,
        max_new_tokens: int,
    ) -> str:
        self._validate_heads(rt)
        inputs = rt.prepare(prompt)
        grouped = _group_by_layer(self.heads)

        def _make_pre_hook(layer_heads: list[int]):
            def _hook(_module, args, kwargs):
                return args, craft_self_only(kwargs, layer_heads, rt.num_heads)

            return _hook

        with hooks() as handles:
            for layer_idx, layer_heads in grouped:
                handles.append(
                    rt.layers[layer_idx].self_attn.register_forward_pre_hook(
                        _make_pre_hook(layer_heads),
                        with_kwargs=True,
                    )
                )
            return rt.greedy(inputs, max_new_tokens)
