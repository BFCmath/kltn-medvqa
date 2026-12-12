"""Visual Contrastive Decoding (VCD) and PCCD proximity-gated VCD.

Noise schedule and contrastive logits formula adapted from DAMO-NLP-SG/VCD (Apache-2.0):
  - vcd_utils/vcd_add_noise.py (1000-step sigmoid beta schedule, default noise_step=500)
  - vcd_utils/vcd_sample.py (alpha=1.0, beta=0.1 adaptive plausibility cutoff)
Separate KV-cache + Qwen3-VL / Qwen2.5-VL M-RoPE handling adapted from
``studies/failure_study/interventions.py::contrastive_tokens_cached``.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from studies.competitor_sweep.schema import Item, Prompt, Runtime

logger = logging.getLogger(__name__)


def add_diffusion_noise_tensor(
    image_tensor: torch.Tensor,
    noise_step: int = 500,
    *,
    num_steps: int = 1000,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Apply VCD's forward diffusion noise schedule to an image tensor (Apache-2.0 VCD)."""
    if not (0 <= noise_step < num_steps):
        raise ValueError(f"noise_step must be in [0, {num_steps - 1}], got {noise_step}")
    betas = torch.sigmoid(torch.linspace(-6.0, 6.0, num_steps)) * (0.5e-2 - 1e-5) + 1e-5
    alphas = 1.0 - betas
    alphas_prod = torch.cumprod(alphas, dim=0)
    alphas_bar_sqrt = torch.sqrt(alphas_prod)
    one_minus_alphas_bar_sqrt = torch.sqrt(1.0 - alphas_prod)

    x0 = image_tensor.float()
    noise = torch.randn(x0.shape, dtype=x0.dtype, device=x0.device, generator=generator)
    return alphas_bar_sqrt[noise_step] * x0 + one_minus_alphas_bar_sqrt[noise_step] * noise


def distort_pil_image(
    image: str | Path | Image.Image,
    noise_step: int = 500,
    *,
    seed: int = 0,
) -> Image.Image:
    """Apply VCD diffusion noise to a PIL image (normalized to [-1, 1], then clamped back)."""
    if isinstance(image, Image.Image):
        rgb = image.convert("RGB")
    else:
        with Image.open(image) as im:
            rgb = im.convert("RGB")
    arr = np.asarray(rgb, dtype=np.float32) / 127.5 - 1.0
    tensor = torch.from_numpy(arr)
    gen = torch.Generator().manual_seed(seed)
    noisy = add_diffusion_noise_tensor(tensor, noise_step=noise_step, generator=gen)
    noisy_u8 = ((noisy.clamp(-1.0, 1.0) + 1.0) * 127.5).round().to(torch.uint8).numpy()
    return Image.fromarray(noisy_u8, mode="RGB")


def mask_image_to_rois(
    image: str | Path | Image.Image,
    rois: Sequence[Sequence[float]],
) -> Image.Image:
    """Keep only pixels inside ``rois`` ([x0, y0, x1, y1] in image pixels); zero everything else."""
    if isinstance(image, Image.Image):
        rgb = image.convert("RGB")
    else:
        with Image.open(image) as im:
            rgb = im.convert("RGB")
    arr = np.asarray(rgb, dtype=np.uint8)
    h, w = arr.shape[:2]
    mask = np.zeros((h, w), dtype=bool)
    for box in rois:
        x0, y0, x1, y1 = box
        ix0 = max(0, min(w, int(math.floor(x0))))
        iy0 = max(0, min(h, int(math.floor(y0))))
        ix1 = max(0, min(w, int(math.ceil(x1))))
        iy1 = max(0, min(h, int(math.ceil(y1))))
        if ix1 > ix0 and iy1 > iy0:
            mask[iy0:iy1, ix0:ix1] = True
    out = np.zeros_like(arr)
    out[mask] = arr[mask]
    return Image.fromarray(out, mode="RGB")


def _eos_token_ids(rt: Runtime) -> set[int]:
    eos = getattr(getattr(rt.model, "generation_config", None), "eos_token_id", None)
    if eos is None:
        eos = getattr(getattr(rt.processor, "tokenizer", None), "eos_token_id", None)
    if eos is None:
        return set()
    return set(eos) if isinstance(eos, (list, tuple, set)) else {int(eos)}


@torch.inference_mode()
def vcd_decode_cached(
    rt: Runtime,
    clean_inputs: Any,
    distorted_inputs: Any,
    *,
    max_new_tokens: int,
    alpha: float = 1.0,
    beta: float = 0.1,
) -> list[int]:
    """Greedy Visual Contrastive Decoding with separate KV caches and M-RoPE positions."""
    model = rt.model
    stops = _eos_token_ids(rt)

    good = model(**clean_inputs, use_cache=True, logits_to_keep=1)
    bad = model(**distorted_inputs, use_cache=True, logits_to_keep=1)
    good_delta = getattr(good, "rope_deltas", None)
    bad_delta = getattr(bad, "rope_deltas", None)
    clean_len = int(clean_inputs["input_ids"].size(1))
    dist_len = int(distorted_inputs["input_ids"].size(1))

    def _advance(previous: Any, delta: torch.Tensor | None, position: int, token: torch.Tensor):
        kwargs: dict[str, Any] = {
            "input_ids": token,
            "past_key_values": previous.past_key_values,
            "use_cache": True,
            "cache_position": token.new_tensor([position]),
            "logits_to_keep": 1,
        }
        if delta is not None:
            kwargs["position_ids"] = (delta + position).unsqueeze(0).expand(3, -1, -1)
        return model(**kwargs)

    log_beta = math.log(beta) if beta > 0.0 else -math.inf
    output: list[int] = []
    for step in range(max_new_tokens):
        clean_logits = good.logits[:, -1].float()
        dist_logits = bad.logits[:, -1].float()

        cutoff = clean_logits.amax(dim=-1, keepdim=True) + log_beta
        diffs = (1.0 + alpha) * clean_logits - alpha * dist_logits
        scores = diffs.masked_fill(clean_logits < cutoff, -torch.inf)
        if not torch.isfinite(scores).any():
            scores = clean_logits
        token = scores.argmax(dim=-1, keepdim=True)
        tok_id = int(token.item())
        output.append(tok_id)
        if tok_id in stops or step + 1 == max_new_tokens:
            break
        good = _advance(good, good_delta, clean_len + step, token)
        bad = _advance(bad, bad_delta, dist_len + step, token)
    return output


class VcdMethod:
    """Visual Contrastive Decoding (diffusion-noise distorted visual arm)."""

    name: str = "vcd"

    def __init__(
        self,
        *,
        alpha: float = 1.0,
        beta: float = 0.1,
        noise_step: int = 500,
        seed: int = 0,
    ) -> None:
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.noise_step = int(noise_step)
        self.seed = int(seed)

    def setup(
        self,
        rt: Runtime,
        calib: list[Item],
        render: Callable[[Item], Prompt],
    ) -> dict:
        return {
            "alpha": self.alpha,
            "beta": self.beta,
            "noise_step": self.noise_step,
            "seed": self.seed,
        }

    def _distort_images(self, images: Sequence[str | Path | Image.Image]) -> list[Image.Image]:
        return [
            distort_pil_image(img, noise_step=self.noise_step, seed=self.seed + idx)
            for idx, img in enumerate(images)
        ]

    def generate(
        self,
        rt: Runtime,
        item: Item,
        prompt: Prompt,
        max_new_tokens: int,
    ) -> str:
        clean_inputs = rt.prepare(prompt)
        if not prompt.images:
            return rt.greedy(clean_inputs, max_new_tokens)

        distorted_images = self._distort_images(prompt.images)
        distorted_inputs = rt.prepare_with_images(prompt, distorted_images)
        token_ids = vcd_decode_cached(
            rt,
            clean_inputs,
            distorted_inputs,
            max_new_tokens=max_new_tokens,
            alpha=self.alpha,
            beta=self.beta,
        )
        return rt.decode_tokens(token_ids)


class VcdPccdMethod(VcdMethod):
    """VCD with PCCD vision-encoder cosine proximity gate (global + optional ROI-masked gate)."""

    name: str = "vcd_pccd"

    def __init__(
        self,
        *,
        alpha: float = 1.0,
        beta: float = 0.1,
        noise_step: int = 500,
        seed: int = 0,
        cos_threshold: float = 0.995,
    ) -> None:
        super().__init__(alpha=alpha, beta=beta, noise_step=noise_step, seed=seed)
        self.cos_threshold = float(cos_threshold)
        self.last_gate_info: dict[str, Any] = {}

    def setup(
        self,
        rt: Runtime,
        calib: list[Item],
        render: Callable[[Item], Prompt],
    ) -> dict:
        meta = super().setup(rt, calib, render)
        meta["cos_threshold"] = self.cos_threshold
        return meta

    def _cosine(self, rt: Runtime, img_a: Any, img_b: Any) -> float:
        fa = rt.encode_image_pooled(img_a)
        fb = rt.encode_image_pooled(img_b)
        return float(F.cosine_similarity(fa.unsqueeze(0), fb.unsqueeze(0), dim=-1).item())

    def generate(
        self,
        rt: Runtime,
        item: Item,
        prompt: Prompt,
        max_new_tokens: int,
    ) -> str:
        clean_inputs = rt.prepare(prompt)
        if not prompt.images:
            self.last_gate_info = {
                "gate_mode": "no_image",
                "used_vcd": False,
                "reason": "no_images_in_prompt",
            }
            logger.info("vcd_pccd [%s]: %s", item.item_id, self.last_gate_info)
            return rt.greedy(clean_inputs, max_new_tokens)

        distorted_images = self._distort_images(prompt.images)
        global_cosines = [
            self._cosine(rt, orig, dist)
            for orig, dist in zip(prompt.images, distorted_images)
        ]
        min_global_cos = min(global_cosines)
        global_ok = min_global_cos >= self.cos_threshold

        has_roi = bool(item.roi)
        roi_ok = True
        min_roi_cos: float | None = None
        if has_roi:
            roi_cosines = [
                self._cosine(
                    rt,
                    mask_image_to_rois(orig, item.roi),
                    mask_image_to_rois(dist, item.roi),
                )
                for orig, dist in zip(prompt.images, distorted_images)
            ]
            min_roi_cos = min(roi_cosines)
            roi_ok = min_roi_cos >= self.cos_threshold

        use_vcd = global_ok and roi_ok
        gate_mode = "global+roi" if has_roi else "global_only"
        if not global_ok:
            reason = "global_gate_failed"
        elif has_roi and not roi_ok:
            reason = "roi_gate_failed"
        else:
            reason = "passed"

        self.last_gate_info = {
            "gate_mode": gate_mode,
            "threshold": self.cos_threshold,
            "cos_global": min_global_cos,
            "cos_roi": min_roi_cos,
            "used_vcd": use_vcd,
            "reason": reason,
        }
        logger.info("vcd_pccd [%s]: %s", item.item_id, self.last_gate_info)

        if not use_vcd:
            return rt.greedy(clean_inputs, max_new_tokens)

        distorted_inputs = rt.prepare_with_images(prompt, distorted_images)
        token_ids = vcd_decode_cached(
            rt,
            clean_inputs,
            distorted_inputs,
            max_new_tokens=max_new_tokens,
            alpha=self.alpha,
            beta=self.beta,
        )
        return rt.decode_tokens(token_ids)
