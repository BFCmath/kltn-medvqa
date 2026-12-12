"""Model runtime implementing the ``Runtime`` protocol for Qwen3-VL and Qwen2.5-VL."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Sequence

import torch
from PIL import Image

from studies.competitor_sweep.schema import Prompt

DEFAULT_MIN_PIXELS = 56 * 56
DEFAULT_MAX_PIXELS = 672 * 672


def _get_language_layers(model: Any) -> Any:
    """Return the decoder layer list for Qwen3-VL, Qwen2.5-VL, or Qwen2-VL."""
    inner = getattr(model, "model", model)
    if hasattr(inner, "language_model") and hasattr(inner.language_model, "layers"):
        return inner.language_model.layers
    if hasattr(inner, "layers"):
        return inner.layers
    if hasattr(model, "language_model") and hasattr(model.language_model, "layers"):
        return model.language_model.layers
    raise AttributeError(f"Cannot locate decoder layers on {type(model).__name__}")


def _get_text_config(model: Any) -> Any:
    cfg = model.config
    return getattr(cfg, "text_config", cfg)


def _get_input_device(model: Any) -> torch.device:
    """Return the device where input_ids should be placed (works with device_map='auto')."""
    if hasattr(model, "hf_device_map") and model.hf_device_map:
        for key in (
            "model.language_model.embed_tokens",
            "model.embed_tokens",
            "language_model.embed_tokens",
            "model.visual",
            "visual",
        ):
            dev = model.hf_device_map.get(key)
            if dev is not None and dev not in ("cpu", "disk"):
                return torch.device(f"cuda:{dev}" if isinstance(dev, int) else dev)
        for dev in model.hf_device_map.values():
            if dev not in ("cpu", "disk"):
                return torch.device(f"cuda:{dev}" if isinstance(dev, int) else dev)
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def _estimate_model_bytes(model_dir: Path, dtype: torch.dtype) -> int | None:
    """Roughly estimate weight footprint from safetensors files or index JSON."""
    index_file = model_dir / "model.safetensors.index.json"
    if index_file.is_file():
        try:
            meta = json.loads(index_file.read_text(encoding="utf-8")).get("metadata") or {}
            total = meta.get("total_size")
            if total:
                return int(total)
        except (OSError, ValueError, TypeError):
            pass
    shards = list(model_dir.glob("*.safetensors")) + list(model_dir.glob("*.bin"))
    if shards:
        return sum(p.stat().st_size for p in shards)
    return None


def _choose_dtype_and_attn(
    dtype: torch.dtype | str | None,
    attn_implementation: str | None,
) -> tuple[torch.dtype, str]:
    if dtype is None:
        if torch.cuda.is_available():
            chosen_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            chosen_dtype = torch.float32
    elif isinstance(dtype, str):
        chosen_dtype = getattr(torch, dtype)
    else:
        chosen_dtype = dtype

    if attn_implementation is None:
        # T4 (fp16) requires eager attention; keep eager as safe default when not specified.
        chosen_attn = "eager"
    else:
        chosen_attn = attn_implementation
    return chosen_dtype, chosen_attn


def _choose_device_map(
    model_dir: Path,
    dtype: torch.dtype,
    device_map: Any,
) -> Any:
    if device_map is not None:
        return device_map
    if not torch.cuda.is_available():
        return None
    n_gpus = torch.cuda.device_count()
    if n_gpus <= 1:
        return {"": 0}
    est_bytes = _estimate_model_bytes(model_dir, dtype)
    gpu0_bytes = torch.cuda.get_device_properties(0).total_memory
    # Leave headroom for KV cache and vision activations; shard across GPUs if weights > 70% of GPU 0.
    if est_bytes is not None and est_bytes > int(0.70 * gpu0_bytes):
        return "auto"
    return {"": 0}


def _select_model_class(model_dir: Path):
    """Pick the appropriate conditional-generation class from config.json."""
    from transformers import AutoModelForImageTextToText

    cfg_path = model_dir / "config.json"
    model_type = ""
    if cfg_path.is_file():
        try:
            model_type = json.loads(cfg_path.read_text(encoding="utf-8")).get("model_type", "")
        except (OSError, ValueError):
            pass
    if model_type == "qwen3_vl":
        from transformers import Qwen3VLForConditionalGeneration

        return Qwen3VLForConditionalGeneration
    if model_type == "qwen2_5_vl":
        from transformers import Qwen2_5_VLForConditionalGeneration

        return Qwen2_5_VLForConditionalGeneration
    if model_type == "qwen2_vl":
        from transformers import Qwen2VLForConditionalGeneration

        return Qwen2VLForConditionalGeneration
    return AutoModelForImageTextToText


def _load_pil_images(images: Sequence[str | Path | Image.Image] | None) -> list[Image.Image]:
    if not images:
        return []
    out: list[Image.Image] = []
    for item in images:
        if isinstance(item, Image.Image):
            out.append(item.convert("RGB"))
        else:
            with Image.open(item) as im:
                out.append(im.convert("RGB"))
    return out


def _eos_token_ids(model: Any, processor: Any) -> list[int]:
    eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if eos is None:
        eos = getattr(getattr(processor, "tokenizer", None), "eos_token_id", None)
    if eos is None:
        return []
    return list(eos) if isinstance(eos, (list, tuple, set)) else [int(eos)]


def split_thinking_output(
    raw_text: str,
    *,
    is_thinking: bool = False,
    special_tokens: Sequence[str] = (),
) -> tuple[str | None, str]:
    """Separate ``<think>...</think>`` trace from final answer text."""
    cleaned_raw = raw_text
    for tok in special_tokens:
        if tok and tok not in ("<think>", "</think>"):
            cleaned_raw = cleaned_raw.replace(tok, "")

    if "</think>" in cleaned_raw:
        trace, _, answer = cleaned_raw.rpartition("</think>")
        trace = trace.strip()
        if trace.startswith("<think>"):
            trace = trace[len("<think>") :].strip()
        return trace, answer.strip()
    if is_thinking or cleaned_raw.lstrip().startswith("<think>"):
        trace = cleaned_raw.strip()
        if trace.startswith("<think>"):
            trace = trace[len("<think>") :].strip()
        return trace, ""
    return None, cleaned_raw.strip()


class QwenVLRuntime:
    """Runtime wrapper for Qwen3-VL (Instruct/Thinking) and Qwen2.5-VL."""

    def __init__(
        self,
        model: Any,
        processor: Any,
        *,
        is_thinking: bool = False,
        min_pixels: int = DEFAULT_MIN_PIXELS,
        max_pixels: int = DEFAULT_MAX_PIXELS,
    ) -> None:
        self.model = model
        self.processor = processor
        self.is_thinking = is_thinking
        self.min_pixels = min_pixels
        self.max_pixels = max_pixels

        self.layers = _get_language_layers(model)
        text_cfg = _get_text_config(model)
        self.num_heads: int = int(text_cfg.num_attention_heads)
        self.head_dim: int = int(
            getattr(text_cfg, "head_dim", None) or (text_cfg.hidden_size // self.num_heads)
        )
        self.device: torch.device = _get_input_device(model)
        self.last_trace: str | None = None

    @classmethod
    def from_pretrained(
        cls,
        model_dir: str | Path,
        *,
        dtype: torch.dtype | str | None = None,
        attn_implementation: str | None = None,
        device_map: Any = None,
        min_pixels: int = DEFAULT_MIN_PIXELS,
        max_pixels: int = DEFAULT_MAX_PIXELS,
        is_thinking: bool | None = None,
        local_files_only: bool = True,
    ) -> "QwenVLRuntime":
        from transformers import AutoProcessor

        path = Path(model_dir)
        chosen_dtype, chosen_attn = _choose_dtype_and_attn(dtype, attn_implementation)
        chosen_map = _choose_device_map(path, chosen_dtype, device_map)

        processor = AutoProcessor.from_pretrained(
            path,
            local_files_only=local_files_only,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
        )
        model_cls = _select_model_class(path)
        load_kwargs: dict[str, Any] = {
            "local_files_only": local_files_only,
            "dtype": chosen_dtype,
            "attn_implementation": chosen_attn,
        }
        if chosen_map is not None:
            load_kwargs["device_map"] = chosen_map
        model = model_cls.from_pretrained(path, **load_kwargs).eval()

        if is_thinking is None:
            is_thinking = "thinking" in str(path).lower()
        return cls(
            model=model,
            processor=processor,
            is_thinking=is_thinking,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
        )

    def _move_inputs(self, inputs: Any) -> Any:
        dev = _get_input_device(self.model)
        self.device = dev
        if hasattr(inputs, "to"):
            return inputs.to(dev)
        return {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in inputs.items()}

    def prepare_with_images(
        self,
        prompt: Prompt,
        images: Sequence[str | Path | Image.Image] | None,
    ) -> Any:
        """Build chat-template model inputs for ``prompt`` using ``images`` (or none if empty/None)."""
        pil_images = _load_pil_images(images)
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt.user}]
        if pil_images:
            content = [{"type": "image", "image": img} for img in pil_images] + content

        messages: list[dict[str, Any]] = []
        if prompt.system is not None:
            messages.append(
                {"role": "system", "content": [{"type": "text", "text": prompt.system}]}
            )
        messages.append({"role": "user", "content": content})

        text = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
        )
        proc_kwargs: dict[str, Any] = {"text": text, "return_tensors": "pt"}
        if pil_images:
            proc_kwargs["images"] = pil_images
        inputs = self.processor(**proc_kwargs)
        return self._move_inputs(inputs)

    def prepare(self, prompt: Prompt) -> Any:
        """Tokenize ``prompt`` (system, images then text) and move tensors to model device."""
        return self.prepare_with_images(prompt, prompt.images)

    def decode_tokens(self, token_ids: Sequence[int]) -> str:
        """Decode generated token IDs, strip EOS and Thinking trace, and store ``last_trace``."""
        stops = set(_eos_token_ids(self.model, self.processor))
        tokens = list(token_ids)
        while tokens and tokens[-1] in stops:
            tokens.pop()

        tokenizer = getattr(self.processor, "tokenizer", self.processor)
        raw = tokenizer.decode(tokens, skip_special_tokens=False)
        specials = list(getattr(tokenizer, "all_special_tokens", ()) or ())
        trace, answer = split_thinking_output(
            raw,
            is_thinking=self.is_thinking,
            special_tokens=specials,
        )
        self.last_trace = trace
        return answer

    @torch.inference_mode()
    def greedy(self, inputs: Any, max_new_tokens: int) -> str:
        """Deterministic greedy generation; strips Thinking trace into ``self.last_trace``."""
        prompt_len = int(inputs["input_ids"].shape[-1])
        gen_out = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
        )
        new_ids = gen_out[0, prompt_len:].tolist()
        return self.decode_tokens(new_ids)

    @torch.inference_mode()
    def encode_image_pooled(self, image: str | Path | Image.Image) -> torch.Tensor:
        """Return a 1-D float32 pooled vision-encoder representation for ``image``."""
        pil_images = _load_pil_images([image])
        dummy = Prompt(system=None, user="", images=[])
        inputs = self.prepare_with_images(dummy, pil_images)
        pixel_values = inputs["pixel_values"]
        image_grid_thw = inputs.get("image_grid_thw")

        model = self.model
        inner = getattr(model, "model", model)
        if hasattr(model, "get_image_features"):
            feats = model.get_image_features(pixel_values, image_grid_thw)
        elif hasattr(inner, "get_image_features"):
            feats = inner.get_image_features(pixel_values, image_grid_thw)
        elif hasattr(inner, "visual"):
            visual = inner.visual
            param = next(visual.parameters())
            pv = pixel_values.to(device=param.device, dtype=param.dtype)
            grid = image_grid_thw.to(device=param.device) if image_grid_thw is not None else None
            out = visual(pv, grid_thw=grid) if grid is not None else visual(pv)
            feats = out[0] if isinstance(out, tuple) else out
        else:
            raise AttributeError(f"Cannot extract vision features from {type(model).__name__}")

        # Qwen3-VL get_image_features returns (image_embeds_tuple, deepstack_embeds_list).
        if isinstance(feats, (list, tuple)) and feats and isinstance(feats[0], (list, tuple)):
            feats = feats[0]
        if isinstance(feats, (list, tuple)):
            feats = torch.cat([f.reshape(-1, f.shape[-1]) for f in feats], dim=0)
        elif feats.ndim == 3:
            feats = feats.reshape(-1, feats.shape[-1])
        return feats.float().mean(dim=0).cpu()
