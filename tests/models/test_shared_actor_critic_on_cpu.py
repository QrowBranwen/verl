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
"""CPU unit tests for the shared actor-critic wrapper.

Run with: pytest tests/models/test_shared_actor_critic_on_cpu.py -q
"""

from __future__ import annotations

import pytest
import torch
from transformers import AutoModelForCausalLM, Qwen2Config

from verl.models.shared_actor_critic import (
    CausalLMWithValueHead,
    _GradScale,
    get_backbone,
    grad_scale,
)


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


def test_get_backbone_locates_trunk():
    base = _build_tiny_qwen2()
    assert get_backbone(base) is base.model


def test_grad_scale_identity_forward():
    x = torch.randn(4, 8, requires_grad=True)
    y = grad_scale(x, 0.3)
    assert torch.equal(x, y)


@pytest.mark.parametrize("lam", [0.0, 0.5, 1.0])
def test_grad_scale_backward_multiplies_by_lambda(lam: float):
    x = torch.randn(4, 8, requires_grad=True)
    y = _GradScale.apply(x, lam)
    y.sum().backward()
    expected = torch.full_like(x.grad, lam)
    torch.testing.assert_close(x.grad, expected)


def test_forward_shapes():
    base = _build_tiny_qwen2(vocab_size=128, hidden_size=32)
    model = CausalLMWithValueHead(base)
    input_ids = torch.randint(0, 128, (2, 7))
    lm_out, values = model(input_ids=input_ids)
    assert lm_out.logits.shape == (2, 7, 128)
    assert values.shape == (2, 7)


@pytest.mark.parametrize("lam,expect_backbone_grad", [(0.0, False), (1.0, True)])
def test_value_head_gradient_routing(lam: float, expect_backbone_grad: bool):
    """Backbone receives value-head gradient iff lam > 0; value_head always learns."""
    base = _build_tiny_qwen2()
    model = CausalLMWithValueHead(base, value_grad_scale=lam, value_head_init_std=0.02)
    input_ids = torch.randint(0, 128, (2, 5))
    _, values = model(input_ids=input_ids)
    # Pretend value_loss = mean(values**2).
    loss = (values**2).mean()
    loss.backward()

    value_head_grad = model.value_head.weight.grad
    assert value_head_grad is not None
    assert value_head_grad.abs().sum().item() > 0, "value_head should always receive gradient"

    backbone_param = next(get_backbone(model.base).parameters())
    if expect_backbone_grad:
        assert backbone_param.grad is not None
        assert backbone_param.grad.abs().sum().item() > 0
    else:
        # Either grad is None (no graph touched it) or numerically zero.
        if backbone_param.grad is not None:
            assert backbone_param.grad.abs().sum().item() == pytest.approx(0.0)


def test_set_value_grad_scale_takes_effect_on_next_forward():
    base = _build_tiny_qwen2()
    model = CausalLMWithValueHead(base, value_grad_scale=1.0, value_head_init_std=0.02)
    input_ids = torch.randint(0, 128, (1, 4))

    # lambda = 0 → backbone grad zero
    model.set_value_grad_scale(0.0)
    _, values = model(input_ids=input_ids)
    (values**2).mean().backward()
    backbone_param = next(get_backbone(model.base).parameters())
    g0 = None if backbone_param.grad is None else backbone_param.grad.clone()
    model.zero_grad(set_to_none=True)

    # lambda = 1 → backbone grad nonzero
    model.set_value_grad_scale(1.0)
    _, values = model(input_ids=input_ids)
    (values**2).mean().backward()
    g1 = backbone_param.grad
    assert g1 is not None and g1.abs().sum().item() > 0
    if g0 is not None:
        assert g0.abs().sum().item() == pytest.approx(0.0)


def test_state_dict_keys_match_hf_when_stripped():
    """`base.<HF-key>` must strip to the original HF CausalLM key set,
    and the only extra key beyond that is ``value_head.weight``."""
    base = _build_tiny_qwen2()
    reference_keys = set(base.state_dict().keys())

    model = CausalLMWithValueHead(base)
    wrapped_keys = set(model.state_dict().keys())

    stripped = {k[len("base.") :] for k in wrapped_keys if k.startswith("base.")}
    extra = wrapped_keys - {f"base.{k}" for k in reference_keys}

    assert stripped == reference_keys
    assert extra == {"value_head.weight"}


def test_value_head_zero_init_yields_zero_initial_values():
    base = _build_tiny_qwen2()
    model = CausalLMWithValueHead(base, value_head_init_std=0.0)
    input_ids = torch.randint(0, 128, (2, 5))
    with torch.no_grad():
        _, values = model(input_ids=input_ids)
    assert values.abs().max().item() == 0.0


def test_state_dict_roundtrip_preserves_value_head():
    """Save the wrapper's state_dict, load it into a fresh wrapper, and confirm
    both backbone and value_head weights survive. This is the checkpoint
    invariant for resume-from-FSDP-checkpoint."""
    torch.manual_seed(0)
    base_a = _build_tiny_qwen2()
    model_a = CausalLMWithValueHead(base_a, value_head_init_std=0.05)
    # mutate value_head so it's not all-zeros
    with torch.no_grad():
        model_a.value_head.weight.add_(1.0)
    sd = model_a.state_dict()

    torch.manual_seed(1)  # different seed → params differ before load
    base_b = _build_tiny_qwen2()
    model_b = CausalLMWithValueHead(base_b, value_head_init_std=0.0)
    p_a = next(iter(model_a.value_head.parameters())).clone()
    p_b = next(iter(model_b.value_head.parameters())).clone()
    assert not torch.allclose(p_a, p_b)
    missing, unexpected = model_b.load_state_dict(sd, strict=True)
    assert missing == [] and unexpected == []
    torch.testing.assert_close(model_b.value_head.weight, model_a.value_head.weight)
    bbk_a = next(get_backbone(model_a.base).parameters())
    bbk_b = next(get_backbone(model_b.base).parameters())
    torch.testing.assert_close(bbk_a, bbk_b)


def test_loading_hf_base_keys_into_wrapper_uses_zero_init_value_head():
    """Resume-from-HF-base scenario: when the only checkpoint available is
    the plain CausalLM (no value_head), loading with strict=False should
    populate the backbone and leave value_head at its (zero-init) prior."""
    torch.manual_seed(0)
    base_for_ckpt = _build_tiny_qwen2()
    hf_sd = base_for_ckpt.state_dict()  # original HF keys: no 'base.' prefix, no value_head

    torch.manual_seed(1)  # different seed for the wrapper's backbone
    base_for_load = _build_tiny_qwen2()
    model = CausalLMWithValueHead(base_for_load, value_head_init_std=0.0)

    # The wrapper's keys are ``base.<HF-key>``; the HF checkpoint is missing
    # ``value_head.weight``. Caller is expected to remap the prefix and use
    # strict=False — emulate that here.
    remapped = {f"base.{k}": v for k, v in hf_sd.items()}
    missing, unexpected = model.load_state_dict(remapped, strict=False)
    assert "value_head.weight" in missing
    assert unexpected == []
    assert model.value_head.weight.abs().max().item() == 0.0
    torch.testing.assert_close(
        next(get_backbone(model.base).parameters()),
        next(base_for_ckpt.model.parameters()),
    )


def test_forward_under_fused_kernel_patch_returns_log_probs_and_values():
    """When the base CausalLM's class-level forward is the fused-kernel forward
    (which returns CausalLMOutputForPPO with log_probs/entropy and no logits),
    the wrapper must still:
      - pass through whatever the patched forward returns (log_probs visible to
        the engine via output.log_probs);
      - produce values from a forward-hook on the backbone trunk.

    We don't exercise the real fused Triton kernel here (CPU-only test); we
    install a stand-in forward that mimics the *signature* of the patched
    fused forward — it calls the trunk normally (so our hook fires) and
    returns a CausalLMOutputForPPO with synthetic log_probs/entropy.
    """
    from verl.models.transformers.dense_common import CausalLMOutputForPPO

    base = _build_tiny_qwen2()
    original_forward = type(base).forward

    def fake_fused_forward(self, input_ids=None, **kwargs):
        outputs = self.model(input_ids=input_ids)
        hidden = outputs.last_hidden_state
        # Stand-in for the fused log_probs/entropy: any tensor with the right shape.
        log_probs = hidden.sum(dim=-1) * 0.0
        entropy = hidden.sum(dim=-1) * 0.0
        return CausalLMOutputForPPO(
            log_probs=log_probs,
            entropy=entropy,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    type(base).forward = fake_fused_forward
    try:
        model = CausalLMWithValueHead(base, value_head_init_std=0.02)
        input_ids = torch.randint(0, 128, (2, 6))
        out, values = model(input_ids=input_ids)
        assert isinstance(out, CausalLMOutputForPPO)
        # Under fused path the wrapper exposes log_probs/entropy, not logits.
        assert out.log_probs is not None and out.entropy is not None
        assert out.log_probs.shape == (2, 6)
        assert values.shape == (2, 6)
        # Backbone grad routes through value_head via the hook.
        (values**2).mean().backward()
        backbone_param = next(get_backbone(model.base).parameters())
        assert backbone_param.grad is not None and backbone_param.grad.abs().sum().item() > 0
    finally:
        type(base).forward = original_forward


def test_multimodal_config_uses_text_config_hidden_size():
    """Qwen3.5 ConditionalGeneration carries hidden_size on text_config, not at
    the top level. The wrapper must pick that up — otherwise PPO_shared blows up
    on Qwen3.5 with AttributeError before the first forward."""
    HIDDEN = 48

    class _TextCfg:
        hidden_size = HIDDEN

    class _Cfg:
        # NO top-level hidden_size — multi-modal pattern.
        text_config = _TextCfg()

    class _LangModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(HIDDEN, HIDDEN)

        def forward(self, x):
            return self.proj(x)

    class _Composite(torch.nn.Module):
        """Mimics Qwen3_5Model: holds both a vision tower (here just a Linear)
        and a language_model trunk. The composite's forward calls the LM only."""

        def __init__(self):
            super().__init__()
            self.visual = torch.nn.Linear(HIDDEN, HIDDEN)
            self.language_model = _LangModel()

        def forward(self, x):
            return self.language_model(x)

    class _Stub(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = _Cfg()
            self.model = _Composite()
            self.lm_head = torch.nn.Linear(HIDDEN, 32)

        def forward(self, *, input_ids=None, inputs_embeds=None, **_):
            x = inputs_embeds if inputs_embeds is not None else torch.zeros(
                input_ids.shape[0], input_ids.shape[1], HIDDEN
            )
            hidden = self.model(x)
            logits = self.lm_head(hidden)

            class _Out:
                pass

            o = _Out()
            o.logits = logits
            return o

    stub = _Stub()
    wrapper = CausalLMWithValueHead(stub, value_head_init_std=0.02)
    # value_head dim must come from text_config, not from a missing top-level field.
    assert wrapper.value_head.weight.shape == (1, HIDDEN)

    # get_backbone must dive into language_model so the hook fires on the LM
    # trunk — not on the composite (which would mix vision in).
    bb = get_backbone(stub)
    assert bb is stub.model.language_model

    inputs_embeds = torch.randn(2, 5, HIDDEN, requires_grad=True)
    out, values = wrapper(inputs_embeds=inputs_embeds)
    assert values.shape == (2, 5)

    # Grad must reach the language_model trunk; vision tower must NOT receive
    # grad (forward never touched it).
    (values**2).mean().backward()
    assert stub.model.language_model.proj.weight.grad is not None
    assert stub.model.language_model.proj.weight.grad.abs().sum().item() > 0
    # vision tower stayed off-graph
    assert stub.model.visual.weight.grad is None or stub.model.visual.weight.grad.abs().sum().item() == 0
