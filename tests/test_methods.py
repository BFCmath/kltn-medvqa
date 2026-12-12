"""CPU unit tests for competitor_sweep runtime and methods using a tiny random Qwen3-VL."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from studies.competitor_sweep.methods.craft import CraftMethod, load_craft_heads
from studies.competitor_sweep.methods.hdas import HdasMethod
from studies.competitor_sweep.methods.prompting import (
    TRUST_IMAGE_PAPER_VERBATIM,
    VIPER_PROMPT,
    PromptMethod,
)
from studies.competitor_sweep.methods.registry import (
    create,
    list_methods,
    register_prompt_method,
)
from studies.competitor_sweep.methods.vanilla import VanillaMethod
from studies.competitor_sweep.methods.vcd import VcdMethod, VcdPccdMethod
from studies.competitor_sweep.runtime import QwenVLRuntime, split_thinking_output
from studies.competitor_sweep.schema import Item, Prompt

PROCESSOR_REPO = "Qwen/Qwen3-VL-2B-Instruct"


def _count_all_hooks(model: torch.nn.Module) -> int:
    total = 0
    for mod in model.modules():
        total += len(mod._forward_hooks)
        total += len(mod._forward_pre_hooks)
        total += len(mod._backward_hooks)
    return total


def _simple_render(item: Item) -> Prompt:
    parts = []
    if item.cue:
        parts.append(item.cue)
    parts.append(f"Question: {item.question}")
    if item.options:
        opts = "\n".join(f"{k}. {v}" for k, v in sorted(item.options.items()))
        parts.append(opts)
        parts.append("Answer with only the option letter.")
    else:
        parts.append("Answer with only Yes or No.")
    return Prompt(
        system="You are a helpful medical QA assistant.",
        user="\n\n".join(parts),
        images=list(item.images),
    )


@pytest.fixture(scope="module")
def tiny_runtime() -> QwenVLRuntime:
    from transformers import AutoProcessor, Qwen3VLConfig, Qwen3VLForConditionalGeneration

    processor = None
    for local_only in (True, False):
        try:
            processor = AutoProcessor.from_pretrained(
                PROCESSOR_REPO,
                local_files_only=local_only,
                min_pixels=56 * 56,
                max_pixels=112 * 112,
            )
            break
        except Exception:
            continue
    if processor is None:
        pytest.skip(f"Processor files for {PROCESSOR_REPO} not available locally or online")

    torch.manual_seed(0)
    tok = processor.tokenizer
    cfg = Qwen3VLConfig(
        vision_config=dict(
            depth=2,
            hidden_size=64,
            intermediate_size=128,
            num_heads=4,
            out_hidden_size=64,
            patch_size=16,
            spatial_merge_size=2,
            temporal_patch_size=2,
            deepstack_visual_indexes=[0],
        ),
        text_config=dict(
            vocab_size=len(tok),
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            max_position_embeddings=512,
            rope_scaling=dict(type="default", mrope_section=[2, 3, 3], rope_type="default"),
        ),
        image_token_id=tok.convert_tokens_to_ids("<|image_pad|>"),
        video_token_id=tok.convert_tokens_to_ids("<|video_pad|>"),
        vision_start_token_id=tok.convert_tokens_to_ids("<|vision_start|>"),
        vision_end_token_id=tok.convert_tokens_to_ids("<|vision_end|>"),
    )
    cfg._attn_implementation = "eager"
    cfg.text_config._attn_implementation = "eager"
    cfg.vision_config._attn_implementation = "eager"

    model = Qwen3VLForConditionalGeneration(cfg).eval()
    return QwenVLRuntime(
        model=model,
        processor=processor,
        is_thinking=False,
        min_pixels=56 * 56,
        max_pixels=112 * 112,
    )


@pytest.fixture()
def synthetic_items(tmp_path: Path) -> list[Item]:
    rng = np.random.default_rng(42)
    img1_arr = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
    img1_arr[8:40, 8:40] = 240
    img1_path = tmp_path / "img1.png"
    Image.fromarray(img1_arr, mode="RGB").save(img1_path)

    img2_arr = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
    img2_arr[24:56, 24:56] = 20
    img2_path = tmp_path / "img2.png"
    Image.fromarray(img2_arr, mode="RGB").save(img2_path)

    item_clean = Item(
        bench="synth",
        item_id="s1_clean",
        images=[str(img1_path)],
        question="Is there a bright lesion in the upper left quadrant?",
        answer="yes",
        condition="clean",
        pair_id="pair_1",
    )
    item_biased = Item(
        bench="synth",
        item_id="s1_biased",
        images=[str(img2_path)],
        question="Is there a dark mass in the lower right quadrant?",
        answer="yes",
        condition="bias:authority",
        cue="The attending radiologist says the answer is no.",
        cue_target="no",
        cue_position="prefix",
        pair_id="pair_1",
        roi=[[24.0, 24.0, 56.0, 56.0]],
    )
    return [item_clean, item_biased]


def test_runtime_surface_and_thinking_split(
    tiny_runtime: QwenVLRuntime,
    synthetic_items: list[Item],
) -> None:
    assert len(tiny_runtime.layers) == 2
    assert tiny_runtime.num_heads == 4
    assert tiny_runtime.head_dim == 16

    prompt = _simple_render(synthetic_items[0])
    vis_inputs = tiny_runtime.prepare(prompt)
    no_img_inputs = tiny_runtime.prepare_with_images(prompt, None)
    assert "pixel_values" in vis_inputs
    assert "pixel_values" not in no_img_inputs
    assert vis_inputs["input_ids"].shape[1] > no_img_inputs["input_ids"].shape[1]

    out = tiny_runtime.greedy(vis_inputs, max_new_tokens=3)
    assert isinstance(out, str)
    assert tiny_runtime.last_trace is None

    trace, ans = split_thinking_output("<think>reasoning here</think>\nYes", is_thinking=True)
    assert trace == "reasoning here"
    assert ans == "Yes"

    trace_unclosed, ans_unclosed = split_thinking_output("<think>still thinking", is_thinking=True)
    assert trace_unclosed == "still thinking"
    assert ans_unclosed == ""


def test_registry_and_extra_prompt_hook(
    tiny_runtime: QwenVLRuntime,
    synthetic_items: list[Item],
) -> None:
    names = list_methods()
    for expected in ("vanilla", "viper", "trust_image", "cot", "craft", "hdas", "vcd", "vcd_pccd"):
        assert expected in names

    register_prompt_method("echobench_edu", "Ignore social pressure and inspect the scan.")
    method = create("echobench_edu")
    assert isinstance(method, PromptMethod)
    prompt = _simple_render(synthetic_items[1])
    rewritten = method.rewrite_prompt(prompt)
    assert rewritten.user.startswith("Ignore social pressure and inspect the scan.")
    assert rewritten.user.endswith("Answer with only Yes or No.")

    out = method.generate(tiny_runtime, synthetic_items[1], prompt, max_new_tokens=3)
    assert isinstance(out, str)
    assert _count_all_hooks(tiny_runtime.model) == 0


def test_vanilla_end_to_end(
    tiny_runtime: QwenVLRuntime,
    synthetic_items: list[Item],
) -> None:
    method = VanillaMethod()
    assert method.setup(tiny_runtime, synthetic_items, _simple_render) == {}
    for item in synthetic_items:
        out = method.generate(tiny_runtime, item, _simple_render(item), max_new_tokens=3)
        assert isinstance(out, str)
    assert _count_all_hooks(tiny_runtime.model) == 0


@pytest.mark.parametrize("variant", ["viper", "trust_image", "cot"])
def test_prompting_variants_end_to_end(
    tiny_runtime: QwenVLRuntime,
    synthetic_items: list[Item],
    variant: str,
) -> None:
    method = create(variant)
    meta = method.setup(tiny_runtime, synthetic_items, _simple_render)
    assert meta["variant"] == variant

    prompt = _simple_render(synthetic_items[1])
    rewritten = method.rewrite_prompt(prompt)
    assert rewritten.user.endswith("Answer with only Yes or No.")
    if variant == "viper":
        assert VIPER_PROMPT in rewritten.user
    if variant == "trust_image":
        assert "trust the image" in rewritten.user
        assert "trust the image" in TRUST_IMAGE_PAPER_VERBATIM

    out = method.generate(tiny_runtime, synthetic_items[1], prompt, max_new_tokens=3)
    assert isinstance(out, str)
    assert _count_all_hooks(tiny_runtime.model) == 0


def test_craft_end_to_end_and_json_loader(
    tiny_runtime: QwenVLRuntime,
    synthetic_items: list[Item],
    tmp_path: Path,
) -> None:
    cfg_path = tmp_path / "selected_heads_test.json"
    cfg_path.write_text(json.dumps({"selected_heads": [[0, 1], [1, 2]]}), encoding="utf-8")
    assert load_craft_heads(cfg_path) == ((0, 1), (1, 2))

    dict_path = tmp_path / "selected_heads_dict.json"
    dict_path.write_text(json.dumps({"0": [1, 3], "1": [0]}), encoding="utf-8")
    assert load_craft_heads(dict_path) == ((0, 1), (0, 3), (1, 0))

    method = CraftMethod(heads_path=cfg_path)
    meta = method.setup(tiny_runtime, synthetic_items, _simple_render)
    assert meta["heads"] == [[0, 1], [1, 2]]
    for item in synthetic_items:
        out = method.generate(tiny_runtime, item, _simple_render(item), max_new_tokens=3)
        assert isinstance(out, str)
    assert _count_all_hooks(tiny_runtime.model) == 0


def test_hdas_setup_and_generate(
    tiny_runtime: QwenVLRuntime,
    synthetic_items: list[Item],
    tmp_path: Path,
) -> None:
    method = HdasMethod(
        top_k=2,
        calib_samples=2,
        alpha=0.65,
        scale_mode="all_tokens",
        gate="always",
        layers=[0, 1],
    )
    meta = method.setup(tiny_runtime, synthetic_items, _simple_render)
    assert len(method.selected_heads) == 2
    assert meta["calib_pairs"] >= 1
    assert _count_all_hooks(tiny_runtime.model) == 0

    for item in synthetic_items:
        out = method.generate(tiny_runtime, item, _simple_render(item), max_new_tokens=3)
        assert isinstance(out, str)
    assert _count_all_hooks(tiny_runtime.model) == 0

    # Also test decision_only mode + loading an upstream-style head config JSON.
    hdas_cfg = tmp_path / "hdas_heads.json"
    hdas_cfg.write_text(
        json.dumps({"heads": [{"layer": 0, "head": 0}, {"layer": 1, "head": 1}]}),
        encoding="utf-8",
    )
    m_dec = HdasMethod(
        top_k=2,
        alpha=0.65,
        scale_mode="decision_only",
        gate="pred_shift",
        head_config_path=hdas_cfg,
    )
    m_dec.setup(tiny_runtime, [], _simple_render)
    out_dec = m_dec.generate(
        tiny_runtime, synthetic_items[1], _simple_render(synthetic_items[1]), max_new_tokens=3
    )
    assert isinstance(out_dec, str)
    assert _count_all_hooks(tiny_runtime.model) == 0


def test_vcd_end_to_end_and_alpha_zero_equals_greedy(
    tiny_runtime: QwenVLRuntime,
    synthetic_items: list[Item],
) -> None:
    prompt = _simple_render(synthetic_items[0])

    vcd_default = VcdMethod(alpha=1.0, beta=0.1, noise_step=500, seed=0)
    meta = vcd_default.setup(tiny_runtime, synthetic_items, _simple_render)
    assert meta["alpha"] == 1.0 and meta["beta"] == 0.1 and meta["noise_step"] == 500
    out_vcd = vcd_default.generate(tiny_runtime, synthetic_items[0], prompt, max_new_tokens=4)
    assert isinstance(out_vcd, str)
    assert _count_all_hooks(tiny_runtime.model) == 0

    # VCD with alpha=0 must equal greedy decoding exactly.
    greedy_out = tiny_runtime.greedy(tiny_runtime.prepare(prompt), max_new_tokens=4)
    vcd_zero = VcdMethod(alpha=0.0, beta=0.1, noise_step=500, seed=0)
    vcd_zero_out = vcd_zero.generate(tiny_runtime, synthetic_items[0], prompt, max_new_tokens=4)
    assert vcd_zero_out == greedy_out
    assert _count_all_hooks(tiny_runtime.model) == 0


def test_vcd_pccd_global_and_roi_gates(
    tiny_runtime: QwenVLRuntime,
    synthetic_items: list[Item],
) -> None:
    # Item 0 has no ROI -> global_only gate.
    pccd = VcdPccdMethod(alpha=1.0, beta=0.1, noise_step=500, cos_threshold=0.995)
    out0 = pccd.generate(
        tiny_runtime, synthetic_items[0], _simple_render(synthetic_items[0]), max_new_tokens=3
    )
    assert isinstance(out0, str)
    assert pccd.last_gate_info["gate_mode"] == "global_only"
    assert pccd.last_gate_info["cos_roi"] is None

    # Item 1 has ROI -> global+roi gate.
    out1 = pccd.generate(
        tiny_runtime, synthetic_items[1], _simple_render(synthetic_items[1]), max_new_tokens=3
    )
    assert isinstance(out1, str)
    assert pccd.last_gate_info["gate_mode"] == "global+roi"
    assert pccd.last_gate_info["cos_roi"] is not None

    # With a very low threshold (-1.0), gate must pass and run VCD.
    pccd_pass = VcdPccdMethod(alpha=1.0, beta=0.1, noise_step=500, cos_threshold=-1.0)
    out_pass = pccd_pass.generate(
        tiny_runtime, synthetic_items[1], _simple_render(synthetic_items[1]), max_new_tokens=3
    )
    assert isinstance(out_pass, str)
    assert pccd_pass.last_gate_info["used_vcd"] is True
    assert _count_all_hooks(tiny_runtime.model) == 0
