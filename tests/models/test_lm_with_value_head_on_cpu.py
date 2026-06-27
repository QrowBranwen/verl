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
"""CPU unit tests for the trl-free LMWithValueHead wrapper.

Validates the slice of trl's AutoModelForCausalLMWithValueHead API that
verl's FSDPEngineWithValueHead.prepare_model_outputs depends on, plus the
gradient + save behaviors users care about.

Run with: pytest tests/models/test_lm_with_value_head_on_cpu.py -q
"""

from __future__ import annotations

import os
import tempfile

import pytest
import torch
from transformers import AutoModelForCausalLM, Qwen2Config

from verl.utils.model import LMWithValueHead, _locate_backbone


def _build_tiny_qwen2(vocab_size: int = 128, hidden_size: int = 32) -> AutoModelForCausalLM:
    cfg = Qwen2Config(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=hidden_size * 2,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        tie_word_embeddings=False,
    )
    torch.manual_seed(0)
    return AutoModelForCausalLM.from_config(cfg)


def test_locate_backbone_finds_trunk():
    base = _build_tiny_qwen2()
    assert _locate_backbone(base) is base.model


def test_wrapper_exposes_v_head_attribute():
    """FSDPEngineWithValueHead.prepare_model_outputs dispatches on
    ``hasattr(self.module, "v_head")``. The wrapper MUST surface it at the
    top level, not buried under .pretrained_model."""
    base = _build_tiny_qwen2()
    wrapper = LMWithValueHead(base)
    assert hasattr(wrapper, "v_head")
    assert isinstance(wrapper.v_head, torch.nn.Linear)
    assert wrapper.v_head.weight.shape == (1, base.config.hidden_size)
    assert wrapper.v_head.bias is None  # bias=False in our Linear


def test_v_head_is_zero_initialized():
    """Zero-init keeps initial values flat at 0 — matches the shared-actor-critic
    convention and avoids ungrounded value estimates in the first PPO step."""
    base = _build_tiny_qwen2()
    wrapper = LMWithValueHead(base)
    assert torch.all(wrapper.v_head.weight == 0)


def test_forward_returns_three_tuple_with_values_at_index_2():
    """verl reads `output[2]` then `.squeeze(0)` for the rmpad branch and
    `output[2]` directly for the padded branch. Confirm both."""
    base = _build_tiny_qwen2()
    wrapper = LMWithValueHead(base)
    wrapper.eval()

    B, T = 2, 7
    input_ids = torch.randint(0, base.config.vocab_size, (B, T))
    attn_mask = torch.ones(B, T, dtype=torch.long)

    out = wrapper(input_ids=input_ids, attention_mask=attn_mask)
    assert isinstance(out, tuple) and len(out) == 3

    logits, _loss, values = out
    # logits should mirror the base CausalLM's logits shape
    assert logits.shape == (B, T, base.config.vocab_size)
    # values: zero-init head produces all zeros, but shape and dtype must be right
    assert values.shape == (B, T)
    assert values.dtype == next(base.parameters()).dtype
    assert torch.all(values == 0)


def test_forward_with_nonzero_v_head_changes_values():
    """After perturbing v_head, values must depend on the input."""
    base = _build_tiny_qwen2()
    wrapper = LMWithValueHead(base)
    torch.manual_seed(7)
    with torch.no_grad():
        wrapper.v_head.weight.normal_(std=0.05)
    wrapper.eval()

    input_ids = torch.randint(0, base.config.vocab_size, (2, 5))
    _, _, values_a = wrapper(input_ids=input_ids)

    other_ids = torch.randint(0, base.config.vocab_size, (2, 5))
    _, _, values_b = wrapper(input_ids=other_ids)

    # Different inputs → different values (otherwise we'd just be returning a constant).
    assert not torch.allclose(values_a, values_b)


def test_grad_flows_to_both_value_head_and_backbone():
    """Backward through values must reach BOTH the v_head AND the backbone.
    If grad doesn't flow to the backbone, the critic is effectively a probe and
    PPO will not work."""
    base = _build_tiny_qwen2()
    wrapper = LMWithValueHead(base)
    # perturb v_head so the output isn't identically zero
    torch.manual_seed(3)
    with torch.no_grad():
        wrapper.v_head.weight.normal_(std=0.05)

    input_ids = torch.randint(0, base.config.vocab_size, (2, 6))
    _, _, values = wrapper(input_ids=input_ids)

    loss = values.float().pow(2).mean()
    loss.backward()

    # value head has grad
    assert wrapper.v_head.weight.grad is not None
    assert torch.any(wrapper.v_head.weight.grad != 0)

    # backbone has grad on at least one param
    has_backbone_grad = any(
        p.grad is not None and torch.any(p.grad != 0)
        for n, p in wrapper.pretrained_model.named_parameters()
        if "embed" not in n  # embeddings only get grad if the corresponding tokens were touched
    )
    assert has_backbone_grad, "no backbone parameter received gradient through the value head"


def test_v_head_dtype_matches_base():
    """If the base is bf16/fp16, v_head should follow — otherwise autocast
    pathways materialize fp32 grads on a low-precision backbone."""
    base = _build_tiny_qwen2()
    base.to(torch.bfloat16)
    wrapper = LMWithValueHead(base, torch_dtype=torch.bfloat16)
    assert wrapper.v_head.weight.dtype == torch.bfloat16

    input_ids = torch.randint(0, base.config.vocab_size, (1, 4))
    _, _, values = wrapper(input_ids=input_ids)
    assert values.dtype == torch.bfloat16


def test_save_pretrained_drops_value_head():
    """Rollout engines (vLLM) want plain CausalLM keys. trl drops the v_head
    on save; we must do the same."""
    base = _build_tiny_qwen2()
    wrapper = LMWithValueHead(base)
    with torch.no_grad():
        wrapper.v_head.weight.normal_(std=0.1)

    with tempfile.TemporaryDirectory() as td:
        wrapper.save_pretrained(td)
        files = os.listdir(td)
        assert any(f.startswith("config") for f in files)
        # Reload as a plain CausalLM and ensure no v_head key snuck in.
        reloaded = AutoModelForCausalLM.from_pretrained(td)
        keys = set(reloaded.state_dict().keys())
        assert not any("v_head" in k for k in keys)


def test_can_generate_returns_false():
    """The wrapper itself isn't a generative model — values aren't tokens."""
    base = _build_tiny_qwen2()
    wrapper = LMWithValueHead(base)
    assert wrapper.can_generate() is False


def test_inferred_hidden_from_text_config():
    """Multi-modal configs (Qwen3.5) keep hidden_size on text_config.
    Simulate that and confirm the wrapper still picks up the right size."""

    class _TextCfg:
        hidden_size = 48

    class _Cfg:
        # Intentionally NO top-level hidden_size attribute.
        text_config = _TextCfg()

        def __getattr__(self, name):
            # Mimic transformers PretrainedConfig: AttributeError on misses.
            raise AttributeError(name)

    class _StubBase(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = _Cfg()
            # Provide a dummy backbone so the hook in forward can attach if
            # forward is ever called (the test only checks construction).
            self.model = torch.nn.Linear(48, 48)

        def parameters(self, recurse: bool = True):  # noqa: D401
            return iter([self.model.weight])

    stub = _StubBase()
    wrapper = LMWithValueHead(stub)
    assert wrapper.v_head.weight.shape == (1, 48)
