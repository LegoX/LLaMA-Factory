# Copyright 2026 the LlamaFactory team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CPU regressions for MTP adapter patches; no CUDA/Megatron imports required."""

import __future__

import ast
import inspect
import os
import sys
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path
from types import MethodType, ModuleType, SimpleNamespace

import pytest
import torch


ROOT = Path(__file__).resolve().parents[2]
ADAPTER = ROOT / "src/mcore_adapter"
if not ADAPTER.is_dir():
    ADAPTER = (
        Path(os.environ.get("ADAPTER_PATH", "/jyx_data/src/roll-qwen35-512k")) / "mcore_adapter/src/mcore_adapter"
    )


def load_definition(path, name, namespace):
    node = next(n for n in ast.walk(ast.parse(path.read_text())) if getattr(n, "name", None) == name)
    exec(
        compile(
            ast.Module(body=[node], type_ignores=[]), str(path), "exec", flags=__future__.annotations.compiler_flag
        ),
        namespace,
    )
    return namespace[name]


@pytest.fixture
def modules(monkeypatch):
    if not ADAPTER.is_dir():
        pytest.skip("Set ADAPTER_PATH to the patched ROLL checkout")
    names = [
        "megatron",
        "megatron.core",
        "megatron.core.transformer",
        "megatron.core.models",
        "megatron.core.models.gpt",
        "megatron.core.models.gpt.gpt_model",
        "megatron.core.transformer.multi_token_prediction",
    ]
    registry = {}
    for name in names:
        module = ModuleType(name)
        registry[name] = module
        monkeypatch.setitem(sys.modules, name, module)
        if "." in name:
            parent, attr = name.rsplit(".", 1)
            monkeypatch.setattr(registry[parent], attr, module, raising=False)
    namespace = dict(megatron=registry["megatron"], inspect=inspect)
    patches = [
        load_definition(ADAPTER / "patcher.py", name, namespace)
        for name in ["patch_mtp_checkpointed_forward", "patch_mtp_chunked_loss"]
    ]
    return registry[names[-1]], registry[names[-2]], patches


@pytest.mark.parametrize("packing", [False, True])
@pytest.mark.parametrize("mtp", [0, 1])
def test_prepare_inputs_preserves_packed_positions(modules, packing, mtp):
    positions = torch.arange(12).reshape(3, 1, 4)
    unpacked_positions = torch.arange(4).reshape(1, 4)
    namespace = {"get_ltor_masks_and_position_ids": lambda *a, **kw: (None, unpacked_positions)}
    prepare = load_definition(ADAPTER / "trainer/trainer.py", "_prepare_train_inputs", namespace)
    trainer = SimpleNamespace(
        args=SimpleNamespace(sequence_packing=packing),
        model_impl="transformer_engine",
        model=SimpleNamespace(config=SimpleNamespace(mtp_num_layers=mtp, num_moe_experts=None)),
        _packing_sequence=lambda inputs: inputs,
        _get_batch_on_this_cp_rank=lambda inputs: inputs,
    )
    inputs = {"input_ids": torch.arange(4).reshape(1, 4), "position_ids": positions}
    actual = prepare(trainer, iter([inputs]))
    assert actual["position_ids"] is (unpacked_positions if mtp and not packing else positions)
    assert inputs["position_ids"] is positions


def test_checkpoint_patch_handles_dense_and_rejects_moe_mask(modules):
    mtp, _, (patch, _) = modules

    class Layer:
        def _checkpointed_forward(self, hidden_states, context=None):
            return hidden_states, context

    mtp.MultiTokenPredictionLayer = Layer
    patch()
    wrapped = Layer._checkpointed_forward
    patch()
    assert Layer._checkpointed_forward is wrapped
    layer = Layer()
    layer.config = SimpleNamespace(num_moe_experts=None)
    assert layer._checkpointed_forward(3, context=4, padding_mask=True) == (3, 4)
    layer.config.num_moe_experts = 8
    assert layer._checkpointed_forward(3, padding_mask=None) == (3, None)
    with pytest.raises(NotImplementedError, match="MoE routing"):
        layer._checkpointed_forward(3, padding_mask=True)


def test_checkpoint_patch_leaves_supported_signature_unchanged(modules):
    mtp, _, (patch, _) = modules

    class Layer:
        def _checkpointed_forward(self, padding_mask=None):
            return padding_mask

    mtp.MultiTokenPredictionLayer = Layer
    original = Layer._checkpointed_forward
    patch()
    assert Layer._checkpointed_forward is original


@pytest.mark.parametrize("sequence_parallel,has_processor", [(False, True), (True, False), (None, True)])
def test_chunked_patch_falls_back_without_requirements(modules, sequence_parallel, has_processor):
    mtp, gpt, (_, patch) = modules
    mtp.process_mtp_loss = gpt.process_mtp_loss = lambda **kwargs: kwargs
    patch()
    patched = gpt.process_mtp_loss
    patch()
    assert gpt.process_mtp_loss is patched
    model = SimpleNamespace()
    if has_processor:
        model.chunked_vocab_parallel_output_processor = lambda **kw: pytest.fail("unexpected chunking")
    loss = MethodType(lambda self, *a: None, model)
    output = SimpleNamespace()
    if sequence_parallel is not None:
        output.sequence_parallel = sequence_parallel
    scale = lambda x: x * 0.5
    actual = patched(
        output_layer=output,
        output_weight=17,
        runtime_gather_output=False,
        compute_language_model_loss=loss,
        scale_logits_fn=scale,
        labels=23,
    )
    assert actual == dict(
        output_layer=output,
        output_weight=17,
        runtime_gather_output=False,
        compute_language_model_loss=loss,
        scale_logits_fn=scale,
        labels=23,
    )


@pytest.mark.parametrize("per_token", [False, True])
@pytest.mark.parametrize("zero_mask", [False, True])
@pytest.mark.parametrize("mtp_layers", [1, 2])
def test_chunked_mtp_matches_original_loss_and_gradients(modules, per_token, zero_mask, mtp_layers):
    try:
        source = Path(distribution("megatron-core").locate_file("megatron/core/transformer/multi_token_prediction.py"))
    except PackageNotFoundError:
        pytest.skip("Install Megatron-Core to compare its actual MTP loss implementation")
    mtp, gpt, (_, patch) = modules
    logs = []
    boundaries = [0, 4096, 8196]

    def roll(tensor, shifts, dims, cp_group, packed_seq_params):
        # CPU reference for segment-local roll, including the masked end of each segment.
        assert packed_seq_params is boundaries and cp_group is None
        chunks = []
        for start, end in zip(boundaries[:-1], boundaries[1:]):
            chunk = torch.roll(tensor[:, start:end], shifts=shifts, dims=dims)
            chunk[:, -1] = 0
            chunks.append(chunk)
        result = torch.cat(chunks, dim=-1)
        return result, result.sum()

    namespace = dict(
        torch=torch,
        roll_tensor=roll,
        parallel_state=SimpleNamespace(get_data_parallel_group=lambda **kw: None),
        MTPLossLoggingHelper=SimpleNamespace(save_loss_to_tracker=lambda loss, *a, **kw: logs.append(loss.detach())),
    )
    load_definition(source, "MTPLossAutoScaler", namespace)
    original = load_definition(source, "process_mtp_loss", namespace)
    mtp.process_mtp_loss = gpt.process_mtp_loss = original
    patch()
    chunked = load_definition(
        ADAPTER / "models/model_factory.py", "chunked_vocab_parallel_output_processor", {"torch": torch}
    )
    config = SimpleNamespace(
        mtp_num_layers=mtp_layers,
        mtp_loss_scaling_factor=0.1,
        calculate_per_token_loss=per_token,
        tensor_model_parallel_size=1,
    )
    torch.manual_seed(9)
    hidden = torch.randn(8196 * (mtp_layers + 1), 1, 3)
    weight = torch.randn(7, 3)
    labels = torch.randint(0, 7, (1, 8196))
    labels[:, -1] = -100
    mask = torch.zeros_like(labels) if zero_mask else torch.ones_like(labels)
    mask[:, 5::7] = 0
    results = []
    for processor in [original, gpt.process_mtp_loss]:
        calls = []
        h = hidden.clone().requires_grad_()
        w = weight.clone().requires_grad_()

        def output(states, weight, runtime_gather_output):
            calls.append(states.shape[0])
            return torch.nn.functional.linear(states, weight), None

        output.sequence_parallel = True

        def ce(self, targets, logits):
            return (
                torch.nn.functional.cross_entropy(logits.flatten(0, 1), targets.T.flatten(), reduction="none")
                .view_as(targets.T)
                .T
            )

        model = SimpleNamespace(config=config)
        model.compute_language_model_loss = MethodType(ce, model)
        model.chunked_vocab_parallel_output_processor = MethodType(chunked, model)
        logs.clear()
        result = processor(
            hidden_states=h,
            labels=labels,
            loss_mask=mask,
            output_layer=output,
            output_weight=w,
            runtime_gather_output=False,
            is_training=True,
            compute_language_model_loss=model.compute_language_model_loss,
            config=config,
            packed_seq_params=boundaries,
            scale_logits_fn=lambda logits: logits * 0.7,
        )
        result.square().mean().backward()
        results.append((result.detach(), h.grad, w.grad, torch.stack(logs)))
        if processor is original:
            assert max(calls) == 8196
        else:
            assert max(calls) <= 8192 and 4 in calls  # actual adapter chunking + checkpoint backward
    for actual, expected in zip(results[1], results[0]):
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
    if zero_mask:
        assert torch.count_nonzero(results[1][2]) == 0
    else:
        assert torch.count_nonzero(results[1][2]) > 0


def test_trainer_installs_patches_before_initialization():
    tree = ast.parse((ADAPTER / "trainer/trainer.py").read_text())
    init = next(
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef)
        and n.name == "__init__"
        and any(
            isinstance(c, ast.Call) and isinstance(c.func, ast.Name) and c.func.id == "initialize_megatron"
            for c in ast.walk(n)
        )
    )
    calls = {n.func.id: n.lineno for n in ast.walk(init) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    for name in ["patch_mtp_checkpointed_forward", "patch_mtp_chunked_loss"]:
        assert calls[name] < calls["initialize_megatron"]
