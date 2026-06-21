# Copyright 2024 Bytedance Ltd. and/or its affiliates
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
"""CPU unit tests for the actor-critic engine value unpacking helper.

Run with: pytest tests/workers/test_fsdp_actor_critic_engine_on_cpu.py -q
"""

from __future__ import annotations

import torch
from tensordict import TensorDict

from verl.utils.dataset.dataset_utils import DatasetPadMode
from verl.workers.engine.fsdp.transformer_impl import (
    FSDPEngineActorCritic,
    unpack_actor_critic_values,
)


def _make_micro_batch(
    cu_seqlens: torch.Tensor,
    use_remove_padding: bool = True,
    pad_mode: str = DatasetPadMode.NO_PADDING,
) -> TensorDict:
    """Build a TensorDict whose ``input_ids`` is a jagged nested tensor with
    the given cu_seqlens, since ``unpack_actor_critic_values`` only needs
    ``input_ids.offsets()``.
    """
    total_nnz = int(cu_seqlens[-1].item())
    flat_ids = torch.zeros(total_nnz, dtype=torch.long)
    nested_ids = torch.nested.nested_tensor_from_jagged(flat_ids, cu_seqlens)
    td = TensorDict({"input_ids": nested_ids}, batch_size=[])
    td.set_non_tensor("use_remove_padding", use_remove_padding)
    td.set_non_tensor("pad_mode", pad_mode)
    return td


def test_unpack_values_remove_padding_no_sp():
    """Under remove_padding=True with no Ulysses SP, the wrapper outputs
    values shaped (1, total_nnz); the engine helper should jagged-pack them
    using ``micro_batch['input_ids'].offsets()``."""
    cu = torch.tensor([0, 3, 7], dtype=torch.int64)
    micro_batch = _make_micro_batch(cu, use_remove_padding=True)
    values_raw = torch.arange(7, dtype=torch.float32).unsqueeze(0)  # (1, 7)
    out = unpack_actor_critic_values(
        values_raw=values_raw, micro_batch=micro_batch, output_args={}, use_ulysses_sp=False
    )
    # Jagged nested tensor with the same offsets and a (2, j1) logical shape.
    assert out.offsets().tolist() == cu.tolist()
    torch.testing.assert_close(out.values(), values_raw.squeeze(0))


def test_unpack_values_padded_no_sp():
    """Under remove_padding=False, the wrapper outputs (bsz, max_len); only
    the prefix [0, seq_lengths[i]) per row is kept and jagged-packed."""
    cu = torch.tensor([0, 3, 7], dtype=torch.int64)
    micro_batch = _make_micro_batch(cu, use_remove_padding=False)
    # Two rows, max len = 4. Row 0 keeps first 3, row 1 keeps first 4.
    values_raw = torch.tensor(
        [
            [1.0, 2.0, 3.0, 99.0],
            [10.0, 20.0, 30.0, 40.0],
        ]
    )
    out = unpack_actor_critic_values(
        values_raw=values_raw, micro_batch=micro_batch, output_args={}, use_ulysses_sp=False
    )
    assert out.offsets().tolist() == cu.tolist()
    expected = torch.tensor([1.0, 2.0, 3.0, 10.0, 20.0, 30.0, 40.0])
    torch.testing.assert_close(out.values(), expected)


def test_engine_registered_under_actor_critic(monkeypatch):
    """The actor_critic model_type is registered for both fsdp and fsdp2 backends."""
    from verl.workers.engine.base import EngineRegistry

    # The registry resolves device via env / get_device_name(); force cuda for the lookup.
    monkeypatch.setenv("VERL_ENGINE_DEVICE", "cuda")
    monkeypatch.setenv("VERL_ENGINE_VENDOR", "nvidia")

    cls_fsdp = EngineRegistry.get_engine_cls(model_type="actor_critic", backend="fsdp")
    cls_fsdp2 = EngineRegistry.get_engine_cls(model_type="actor_critic", backend="fsdp2")
    assert cls_fsdp is FSDPEngineActorCritic
    assert cls_fsdp2 is FSDPEngineActorCritic


def test_engine_prepare_model_outputs_dispatches_lm_and_values(monkeypatch):
    """The engine ``prepare_model_outputs`` must (a) hand the lm_output through
    to the parent LM-head path verbatim, (b) attach unpacked values to the
    resulting dict, and (c) preserve any other keys the parent emits."""
    cu = torch.tensor([0, 3, 7], dtype=torch.int64)
    micro_batch = _make_micro_batch(cu, use_remove_padding=True)
    values_raw = torch.arange(7, dtype=torch.float32).unsqueeze(0)
    sentinel_lm = object()

    # Bypass __init__ (FSDP / distributed runtime needed); inject attribute.
    engine = FSDPEngineActorCritic.__new__(FSDPEngineActorCritic)
    engine.use_ulysses_sp = False

    captured: dict = {}

    def fake_super_prepare(self, output, output_args, micro_batch, logits_processor_func):
        captured["lm_output"] = output
        return {"log_probs": torch.tensor([0.1, 0.2]), "entropy": torch.tensor([0.3, 0.4])}

    monkeypatch.setattr(
        "verl.workers.engine.fsdp.transformer_impl.FSDPEngineWithLMHead.prepare_model_outputs",
        fake_super_prepare,
    )

    result = engine.prepare_model_outputs(
        output=(sentinel_lm, values_raw),
        output_args={},
        micro_batch=micro_batch,
        logits_processor_func=None,
    )
    assert captured["lm_output"] is sentinel_lm
    assert "log_probs" in result and "entropy" in result
    assert "values" in result and result["values"].offsets().tolist() == cu.tolist()


def test_engine_rejects_non_tuple_output():
    engine = FSDPEngineActorCritic.__new__(FSDPEngineActorCritic)
    engine.use_ulysses_sp = False
    try:
        engine.prepare_model_outputs(
            output=object(),  # not a tuple
            output_args={},
            micro_batch=_make_micro_batch(torch.tensor([0, 2], dtype=torch.int64)),
            logits_processor_func=None,
        )
    except RuntimeError as e:
        assert "expected the wrapped module to return" in str(e)
    else:
        raise AssertionError("expected RuntimeError for non-tuple output")


def test_engine_set_value_grad_scale_unwraps_fsdp_layer():
    """set_value_grad_scale must reach the CausalLMWithValueHead even when
    self.module is an FSDP-style wrapper that holds the real model at .module."""
    from verl.models.shared_actor_critic import CausalLMWithValueHead

    class _DummyBase(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Module()
            self.lm_head = torch.nn.Linear(4, 8)

            class _Cfg:
                hidden_size = 4

            self.config = _Cfg()

    base = _DummyBase()
    wrapper = CausalLMWithValueHead(base, value_grad_scale=1.0)

    # Case 1: self.module is the wrapper directly (FSDP2 / no-FSDP).
    engine = FSDPEngineActorCritic.__new__(FSDPEngineActorCritic)
    engine.module = wrapper
    engine.set_value_grad_scale(0.25)
    assert wrapper.get_value_grad_scale() == 0.25

    # Case 2: self.module is an FSDP1-style holder whose .module is the wrapper.
    class _FSDPHolder(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.module = inner

    holder = _FSDPHolder(wrapper)
    engine2 = FSDPEngineActorCritic.__new__(FSDPEngineActorCritic)
    engine2.module = holder
    engine2.set_value_grad_scale(0.7)
    assert wrapper.get_value_grad_scale() == 0.7
