from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
Image = pytest.importorskip("PIL.Image")

from studies.competitor_sweep.methods.sprg import SPRG
from studies.competitor_sweep.schema import Item, Prompt


class FakeRuntime:
    def __init__(self):
        self.projections = [torch.nn.Identity(), torch.nn.Identity()]
        main, deepstack = [SimpleNamespace(linear_fc1=module) for module in self.projections]
        self.model = SimpleNamespace(visual=SimpleNamespace(
            merger=main, deepstack_merger_list=[deepstack], spatial_merge_size=2,
        ))
        self.visual = torch.arange(1, 17, dtype=torch.float32).reshape(2, 8)
        self.text = torch.tensor([[12.0]])
        self.fail = False

    def prepare(self, prompt):
        self.prompt = prompt
        return {"image_grid_thw": torch.tensor([[1, 2, 4]])}

    def greedy(self, inputs, max_new_tokens):
        self.seen = [projection(self.visual) for projection in self.projections]
        self.seen_text = self.text.clone()
        if self.fail:
            raise RuntimeError("decode failed")
        return "yes"


@pytest.fixture
def case(tmp_path):
    path = str(tmp_path / "image.png")
    Image.new("RGB", (40, 20)).save(path)
    item = Item("fixture", "1", [path], "Is an opacity visible?", "yes",
                roi=[[10, 0, 20, 10]])
    return item, Prompt("system", "Question with its existing cue.", [path])


@pytest.mark.parametrize("fail", [False, True])
def test_joint_visual_scaling_text_and_cleanup(case, fail):
    item, prompt = case
    rt = FakeRuntime()
    rt.fail = fail
    if fail:
        with pytest.raises(RuntimeError, match="decode failed"):
            SPRG().generate(rt, item, prompt, 8)
    else:
        assert SPRG().generate(rt, item, prompt, 8) == "yes"

    expected = rt.visual * 0.1
    # Block-major packing: top-right patch in the first 2x2 merge block.
    expected[0, 2:4] = rt.visual[0, 2:4]
    for seen, projection in zip(rt.seen, rt.projections):
        torch.testing.assert_close(seen, expected)
        torch.testing.assert_close(projection(rt.visual), rt.visual)
    torch.testing.assert_close(rt.seen_text, rt.text)
    assert rt.prompt.user.startswith("Detection information:")
    assert "(10.0, 0.0)" in rt.prompt.user
    assert rt.prompt.user.endswith(prompt.user)
    assert rt.prompt.system == prompt.system


@pytest.mark.parametrize(("kind", "inject_text", "scale_vision"), [
    ("anatomy", False, True), ("measurement", True, False),
    ("symptom", True, False), ("radiology", True, True),
])
def test_router_and_box_provider(case, kind, inject_text, scale_vision):
    item, prompt = case
    boxes, item.roi = item.roi, None
    item.meta["question_type"] = kind
    rt = FakeRuntime()
    method = SPRG(lambda record, path: boxes if record is item and path in prompt.images else [])
    method.generate(rt, item, prompt, 8)
    assert ("Detection information:" in rt.prompt.user) == inject_text
    assert (not torch.equal(rt.seen[0], rt.visual)) == scale_vision


def test_missing_roi_passes_through(case):
    item, prompt = case
    item.roi = None
    rt = FakeRuntime()
    SPRG().generate(rt, item, prompt, 8)
    assert rt.prompt == prompt
    torch.testing.assert_close(rt.seen[0], rt.visual)
