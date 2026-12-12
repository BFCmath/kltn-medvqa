"""Method registry for the competitor sweep."""

from __future__ import annotations

from typing import Any, Callable

from studies.competitor_sweep.methods.craft import CraftMethod
from studies.competitor_sweep.methods.hdas import HdasMethod
from studies.competitor_sweep.methods.prompting import PromptMethod, register_prompt
from studies.competitor_sweep.methods.sprg import SPRG
from studies.competitor_sweep.methods.vanilla import VanillaMethod
from studies.competitor_sweep.methods.vcd import VcdMethod, VcdPccdMethod
from studies.competitor_sweep.schema import Method

MethodFactory = Callable[..., Method]

REGISTRY: dict[str, MethodFactory] = {
    "vanilla": VanillaMethod,
    "viper": lambda **kw: PromptMethod(variant="viper", **kw),
    "trust_image": lambda **kw: PromptMethod(variant="trust_image", **kw),
    "cot": lambda **kw: PromptMethod(variant="cot", **kw),
    "craft": CraftMethod,
    "hdas": HdasMethod,
    "vcd": VcdMethod,
    "vcd_pccd": VcdPccdMethod,
    "sprg": SPRG,
}


def register(name: str, factory: MethodFactory) -> None:
    """Register a method class or factory under ``name``."""
    REGISTRY[name] = factory


def register_prompt_method(
    name: str,
    instruction: str,
    *,
    position: str = "prefix",
) -> None:
    """Register an extra named prompt-based method (e.g. EchoBench mitigation prompts)."""
    register_prompt(name, instruction)
    REGISTRY[name] = lambda _name=name, _pos=position, **kw: PromptMethod(
        variant=_name,
        position=kw.pop("position", _pos),
        **kw,
    )


def list_methods() -> list[str]:
    return sorted(REGISTRY.keys())


def create(name: str, **kwargs: Any) -> Method:
    """Instantiate a registered method by name."""
    if name not in REGISTRY:
        raise KeyError(f"Unknown method {name!r}. Available: {list_methods()}")
    return REGISTRY[name](**kwargs)


get_method = create


def _register_echobench_prompts() -> None:
    """EchoBench App. B.1 negative prompting (text only). The one/few-shot "education" prompts
    embed demonstration images, which the single-image Prompt contract cannot carry yet."""
    from studies.competitor_sweep.benchmarks.echobench import MITIGATION_PROMPTS

    register_prompt_method("echo_negative", MITIGATION_PROMPTS["negative_prompting"], position="system")


_register_echobench_prompts()
