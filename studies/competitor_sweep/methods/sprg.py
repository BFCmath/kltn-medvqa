"""SPRG for Qwen3-VL. Method and defaults from Henry991115/SPRG (MIT) and
https://arxiv.org/html/2607.00060. See studies/repro/sprg/README.md for port details.
"""
from __future__ import annotations

import re
from pathlib import Path
from contextlib import ExitStack
from dataclasses import replace
from typing import Protocol, Sequence

import torch
from PIL import Image

from ..schema import Item, Prompt, Runtime

Box = Sequence[float]


class BoxProvider(Protocol):
    def __call__(self, item: Item, image_path: str) -> Sequence[Box]:
        """Return question-relevant xyxy boxes in original image pixels."""


class MedSAMBoxProvider:
    """Refine proposals from a separate, question-aware box provider."""

    def __init__(self, model_dir: str, proposals: BoxProvider, device: str = "cpu"):
        from transformers import SamModel, SamProcessor

        if not (Path(model_dir) / "config.json").is_file():
            raise ValueError("MedSAM requires a local wanglab/medsam-vit-base snapshot")
        self.processor = SamProcessor.from_pretrained(model_dir, local_files_only=True)
        self.model = SamModel.from_pretrained(model_dir, local_files_only=True).to(device).eval()
        self.proposals = proposals
        self.device = device

    @torch.inference_mode()
    def __call__(self, item: Item, image_path: str) -> list[Box]:
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        boxes = _clip(self.proposals(item, image_path), image.size)
        if not boxes:
            return []
        inputs = self.processor(images=image, input_boxes=[boxes], return_tensors="pt")
        original = inputs.pop("original_sizes")
        resized = inputs.pop("reshaped_input_sizes")
        outputs = self.model(**inputs.to(self.device), multimask_output=False)
        masks = self.processor.image_processor.post_process_masks(
            outputs.pred_masks.cpu(), original, resized
        )[0][:, 0]
        refined = []
        for mask in masks:
            ys, xs = torch.where(mask)
            if xs.numel():
                refined.append([xs.min().item(), ys.min().item(), xs.max().item() + 1,
                                ys.max().item() + 1])
        return refined


_ROUTES = {
    "anatomy": (False, True),
    "measurement": (True, False),
    "symptom": (True, False),
    "radiology": (True, True),
}


def _route(item: Item) -> tuple[bool, bool]:
    raw = str(item.meta.get("question_type", "")).strip().lower()
    category = {"symptoms": "symptom", "radiology features": "radiology",
                "radiology_features": "radiology"}.get(raw, raw)
    if category not in _ROUTES:
        question = item.question.lower()
        if re.search(r"\b(size|measure\w*|diameter|length|width|volume|how (many|large|long))\b", question):
            category = "measurement"
        elif re.search(r"\b(symptoms?|pain|fever|cough|dyspnea)\b", question):
            category = "symptom"
        elif re.search(r"\b(where|what (organ|anatomical)|which (organ|side|anatomical))\b", question):
            category = "anatomy"
        else:
            category = "radiology"
    return _ROUTES[category]


def _clip(boxes: Sequence[Box], size: tuple[int, int]) -> list[Box]:
    width, height = size
    clipped = []
    for x0, y0, x1, y1 in boxes:
        x0, x1 = max(x0, 0), min(x1, width)
        y0, y1 = max(y0, 0), min(y1, height)
        if x0 < x1 and y0 < y1:
            clipped.append((x0, y0, x1, y1))
    return clipped


def _patch_weights(grid, size, boxes, merge_size, alpha, beta):
    frames, rows, cols = map(int, grid)
    if frames != 1 or rows % merge_size or cols % merge_size:
        raise ValueError(f"Unsupported Qwen3-VL image grid for SPRG: {list(grid)}")
    roi = torch.zeros((rows, cols), dtype=torch.bool)
    if boxes:
        width, height = size
        for x0, y0, x1, y1 in boxes:
            columns = torch.arange(cols) * (width / cols)
            lines = torch.arange(rows) * (height / rows)
            x_hit = (columns < x1) & (columns + width / cols > x0)
            y_hit = (lines < y1) & (lines + height / rows > y0)
            roi |= y_hit[:, None] & x_hit[None, :]
        weights = torch.where(roi, alpha, beta)
    else:
        weights = torch.ones_like(roi, dtype=torch.float32)
    return weights.reshape(rows // merge_size, merge_size, cols // merge_size, merge_size) \
        .transpose(1, 2).reshape(-1, merge_size ** 2)


def _projection_hook(weights):
    def scale(_module, args):
        features = args[0]
        groups, patches = weights.shape
        if features.ndim != 2 or features.shape[0] != groups or features.shape[1] % patches:
            raise ValueError(f"SPRG grid does not match visual projection input {tuple(features.shape)}")
        # Merge blocks pack adjacent patches along the channel axis. Apply after
        # LayerNorm (which would otherwise mostly cancel scaling), before the MLP.
        factors = weights.to(features).unsqueeze(-1)
        modified = features.reshape(groups, patches, -1) * factors
        return (modified.reshape_as(features), *args[1:])

    return scale


class SPRG:
    name = "sprg"

    def __init__(self, box_provider: BoxProvider | None = None, *, alpha: float = 1.0,
                 beta: float = 0.1):
        self.box_provider = box_provider
        self.alpha = alpha
        self.beta = beta

    def setup(self, rt: Runtime, calib: list[Item], render) -> dict:
        return {"alpha": self.alpha, "beta": self.beta,
                "router": "question_type metadata with keyword fallback",
                "box_provider": type(self.box_provider).__name__ if self.box_provider else None}

    def generate(self, rt: Runtime, item: Item, prompt: Prompt, max_new_tokens: int) -> str:
        text_side, vision_side = _route(item)
        regions = []
        for path in prompt.images:
            boxes = (item.roi if item.roi is not None and len(item.images) == 1
                     and path == item.images[0] else None)
            if boxes is None:
                boxes = self.box_provider(item, path) if self.box_provider else []
            if boxes:
                with Image.open(path) as image:
                    size = image.size
                regions.append((size, _clip(boxes, size)))
            else:
                regions.append(((0, 0), []))

        has_roi = any(boxes for _, boxes in regions)
        if text_side and has_roi:
            lines = ["Detection information:"]
            for index, (size, boxes) in enumerate(regions, 1):
                for x0, y0, x1, y1 in boxes:
                    width, height = x1 - x0, y1 - y0
                    area = 100 * width * height / (size[0] * size[1])
                    lines.append(f"- Image {index} region: bounding box at ({x0:.1f}, {y0:.1f}) "
                                 f"with size {width:.1f}x{height:.1f} ({area:.1f}% of image).")
            prompt = replace(prompt, user="\n".join(lines) + "\n\n" + prompt.user)

        inputs = rt.prepare(prompt)
        if not vision_side or not has_roi:
            return rt.greedy(inputs, max_new_tokens)

        visual = getattr(rt.model, "visual", None)
        if visual is None:
            visual = rt.model.model.visual
        grids = inputs["image_grid_thw"].tolist()
        if len(grids) != len(regions):
            raise ValueError("SPRG requires one Qwen3-VL patch grid per prompt image")
        weights = torch.cat([
            _patch_weights(grid, size, boxes, visual.spatial_merge_size, self.alpha, self.beta)
            for grid, (size, boxes) in zip(grids, regions)
        ])
        hook = _projection_hook(weights)
        with ExitStack() as hooks:
            for merger in (visual.merger, *visual.deepstack_merger_list):
                hooks.callback(merger.linear_fc1.register_forward_pre_hook(hook).remove)
            return rt.greedy(inputs, max_new_tokens)
