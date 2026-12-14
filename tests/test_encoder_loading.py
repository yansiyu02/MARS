"""CPU-only checkpoint validation; no pretrained model or network access."""
from __future__ import annotations

import json
import sys
from importlib.machinery import ModuleSpec
from types import ModuleType

import pytest

torch = pytest.importorskip("torch")

from agentic_model_selection.embedding_memory import DualEncoderCaseMemory


@pytest.fixture
def encoder_loader(tmp_path, monkeypatch):
    calls = []

    class StubEncoder(torch.nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            calls.append(kwargs)
            self.projection = torch.nn.Parameter(torch.zeros(2, 3))
            self.gate = torch.nn.Parameter(torch.zeros(2))
            self.frozen_base = torch.nn.Parameter(torch.ones(1), requires_grad=False)

    # Replace the entire optional encoder hierarchy, not just its constructor:
    # these tests never import selection_embed.models or a real text model.
    for name in ("selection_embed", "selection_embed.models"):
        package = ModuleType(name)
        package.__path__ = []
        package.__spec__ = ModuleSpec(name, loader=None, is_package=True)
        monkeypatch.setitem(sys.modules, name, package)
    module = ModuleType("selection_embed.models.dual_encoder")
    module.DualChannelEncoder = StubEncoder
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.delenv("MARS_TEXT_MODEL_PATH", raising=False)

    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"text_model": "Qwen/user-selected"}))
    memory = object.__new__(DualEncoderCaseMemory)
    memory.experiments_repo = tmp_path / "nonexistent-old-repo"
    memory.checkpoint_path = tmp_path / "checkpoint_best.pt"
    memory.config_path = config_path
    memory.text_model_name = None
    memory.dtype = "float32"
    memory.device_name = "cpu"

    def load(checkpoint):
        torch.save(checkpoint, memory.checkpoint_path)
        return memory._load_encoder()

    return memory, load, calls


@pytest.mark.parametrize("checkpoint, message", [
    ([], "expected a dict"),
    (None, "expected a dict"),
    ({}, "nonempty dict"),
    ({"trainable_state_dict": {}}, "nonempty dict"),
    ({"trainable_state_dict": []}, "nonempty dict"),
    ({"trainable_state_dict": None}, "nonempty dict"),
])
def test_invalid_checkpoint_fails_before_model_construction(encoder_loader, checkpoint, message):
    _, load, calls = encoder_loader
    with pytest.raises(ValueError, match=message):
        load(checkpoint)
    assert not calls


@pytest.mark.parametrize("state, message", [
    ({"unknown": torch.zeros(1)}, "unexpected key 'unknown'"),
    ({"projection": torch.zeros(3, 2)}, "shape mismatch for 'projection'"),
    ({"projection": [[1, 2, 3], [4, 5, 6]]}, "non-tensor value for 'projection'"),
])
def test_incompatible_saved_tensors_fail_explicitly(encoder_loader, state, message):
    memory, load, _ = encoder_loader
    with pytest.raises(ValueError, match=message) as error:
        load({"trainable_state_dict": state})
    assert str(memory.checkpoint_path) in str(error.value)


def test_missing_trainable_weight_fails_instead_of_remaining_random(encoder_loader):
    _, load, _ = encoder_loader
    with pytest.raises(ValueError, match="missing trainable keys.*gate"):
        load({"trainable_state_dict": {"projection": torch.ones(2, 3)}})


def test_all_trainable_weights_restore_without_saved_frozen_base(encoder_loader):
    _, load, calls = encoder_loader
    weights = torch.full((2, 3), 7.0)
    gate = torch.full((2,), 4.0)
    model = load({"trainable_state_dict": {"projection": weights, "gate": gate}})
    assert torch.equal(model.projection, weights)
    assert torch.equal(model.gate, gate)
    assert torch.equal(model.frozen_base, torch.ones(1))
    assert not model.training
    assert model.projection.device.type == "cpu"
    assert calls[0]["text_model_name"] == "Qwen/user-selected"
    assert not torch.cuda.is_initialized()


def test_text_config_relative_path_and_explicit_override(encoder_loader, monkeypatch):
    memory, load, calls = encoder_loader
    local_model = memory.config_path.parent / "local_text"
    local_model.mkdir()
    memory.config_path.write_text(json.dumps({"text_model": "./local_text"}))
    checkpoint = {
        "trainable_state_dict": {"projection": torch.ones(2, 3), "gate": torch.ones(2)}
    }
    load(checkpoint)
    assert calls[-1]["text_model_name"] == str(local_model)
    monkeypatch.setenv("MARS_TEXT_MODEL_PATH", "/env/text")
    load(checkpoint)
    assert calls[-1]["text_model_name"] == "/env/text"
    memory.text_model_name = "/explicit/text"
    load(checkpoint)
    assert calls[-1]["text_model_name"] == "/explicit/text"
