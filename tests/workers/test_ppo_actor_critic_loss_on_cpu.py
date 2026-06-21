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
"""CPU tests for ppo_actor_critic_loss combination logic.

We stub out ``ppo_loss`` and ``value_loss`` since they pull in heavy machinery
(policy_loss_fn / compute_value_loss / padding helpers); the test here verifies
that the *combined* loss applies pg_coef and vf_coef correctly across phases
and that schedule metrics land in the returned dict.

Run with: pytest tests/workers/test_ppo_actor_critic_loss_on_cpu.py -q
"""

from __future__ import annotations

import pytest
import torch
from tensordict import TensorDict

from verl.trainer.ppo.shared_value_schedule import SharedValueConfig
from verl.workers.utils import losses as losses_mod


class _StubActorConfig:
    """Minimal stand-in for ActorConfig with only the fields ppo_actor_critic_loss reads."""

    def __init__(self, shared_value: SharedValueConfig, loss_agg_mode: str = "token-mean"):
        self.shared_value = shared_value
        self.loss_agg_mode = loss_agg_mode


def _make_data(global_step: int) -> TensorDict:
    data = TensorDict({}, batch_size=[])
    data.set_non_tensor("global_step", global_step)
    return data


def _stub_losses(monkeypatch):
    """Replace ppo_loss and value_loss with deterministic stubs that record their
    inputs and return distinct sentinel tensors."""
    pg_value = torch.tensor(3.0, requires_grad=True)
    vf_value = torch.tensor(7.0, requires_grad=True)
    calls: dict = {"ppo_loss_called": 0, "value_loss_called": 0, "vf_view_cliprange": None}

    def fake_ppo_loss(config, model_output, data, dp_group=None):
        calls["ppo_loss_called"] += 1
        return pg_value, {"actor/pg_loss": 3.0}

    def fake_value_loss(config, model_output, data, dp_group=None):
        calls["value_loss_called"] += 1
        calls["vf_view_cliprange"] = getattr(config, "cliprange_value", None)
        calls["vf_view_agg_mode"] = getattr(config, "loss_agg_mode", None)
        return vf_value, {"critic/vf_loss": 7.0}

    monkeypatch.setattr(losses_mod, "ppo_loss", fake_ppo_loss)
    monkeypatch.setattr(losses_mod, "value_loss", fake_value_loss)
    return pg_value, vf_value, calls


def test_phase0_loss_drops_pg_term_keeps_value(monkeypatch):
    pg_value, vf_value, calls = _stub_losses(monkeypatch)
    cfg = _StubActorConfig(SharedValueConfig(enable=True, vf_coef=0.1, value_only_steps=10, value_warmup_steps=20))
    loss, metrics = losses_mod.ppo_actor_critic_loss(cfg, model_output={}, data=_make_data(0))
    # Phase 0: pg_coef=0, vf_coef=0.1
    assert loss.item() == pytest.approx(0.1 * vf_value.item())
    assert metrics["ac/phase"] == 0
    assert metrics["ac/pg_coef"] == 0.0
    assert metrics["ac/vf_coef"] == pytest.approx(0.1)
    assert metrics["ac/lambda"] == 0.0
    assert "actor/pg_loss" in metrics and "critic/vf_loss" in metrics
    assert calls["ppo_loss_called"] == 1 and calls["value_loss_called"] == 1


def test_phase1_loss_ramps_vf_keeps_full_pg(monkeypatch):
    pg_value, vf_value, _ = _stub_losses(monkeypatch)
    cfg = _StubActorConfig(SharedValueConfig(enable=True, vf_coef=0.1, value_only_steps=10, value_warmup_steps=20))
    loss, metrics = losses_mod.ppo_actor_critic_loss(cfg, model_output={}, data=_make_data(20))
    # ramp = (20 - 10) / 20 = 0.5
    expected = 1.0 * pg_value.item() + 0.5 * 0.1 * vf_value.item()
    assert loss.item() == pytest.approx(expected)
    assert metrics["ac/phase"] == 1
    assert metrics["ac/pg_coef"] == 1.0
    assert metrics["ac/vf_coef"] == pytest.approx(0.05)


def test_phase2_loss_uses_full_targets(monkeypatch):
    pg_value, vf_value, _ = _stub_losses(monkeypatch)
    cfg = _StubActorConfig(SharedValueConfig(enable=True, vf_coef=0.2, value_only_steps=10, value_warmup_steps=20))
    loss, metrics = losses_mod.ppo_actor_critic_loss(cfg, model_output={}, data=_make_data(31))
    expected = 1.0 * pg_value.item() + 0.2 * vf_value.item()
    assert loss.item() == pytest.approx(expected)
    assert metrics["ac/phase"] == 2


def test_disabled_shared_value_raises(monkeypatch):
    _stub_losses(monkeypatch)
    cfg = _StubActorConfig(SharedValueConfig(enable=False))
    with pytest.raises(RuntimeError, match="shared_value.enable=False"):
        losses_mod.ppo_actor_critic_loss(cfg, model_output={}, data=_make_data(0))


def test_value_view_inherits_actor_agg_mode_by_default(monkeypatch):
    _pg, _vf, calls = _stub_losses(monkeypatch)
    cfg = _StubActorConfig(
        SharedValueConfig(enable=True, vf_coef=0.1, cliprange_value=0.7), loss_agg_mode="seq-mean-token-mean"
    )
    losses_mod.ppo_actor_critic_loss(cfg, model_output={}, data=_make_data(0))
    # value_loss should have seen the cliprange_value from shared_value and the
    # actor's loss_agg_mode (since shared_value.loss_agg_mode was left None).
    assert calls["vf_view_cliprange"] == pytest.approx(0.7)
    assert calls["vf_view_agg_mode"] == "seq-mean-token-mean"


def test_value_view_override_agg_mode(monkeypatch):
    _pg, _vf, calls = _stub_losses(monkeypatch)
    cfg = _StubActorConfig(
        SharedValueConfig(enable=True, vf_coef=0.1, loss_agg_mode="token-mean"),
        loss_agg_mode="seq-mean-token-mean",
    )
    losses_mod.ppo_actor_critic_loss(cfg, model_output={}, data=_make_data(0))
    assert calls["vf_view_agg_mode"] == "token-mean"


def test_loss_is_differentiable(monkeypatch):
    """The combined loss should preserve autograd graph through both stubs."""
    pg_value, vf_value, _ = _stub_losses(monkeypatch)
    cfg = _StubActorConfig(SharedValueConfig(enable=True, vf_coef=0.1, value_only_steps=0, value_warmup_steps=0))
    loss, _ = losses_mod.ppo_actor_critic_loss(cfg, model_output={}, data=_make_data(100))
    loss.backward()
    assert pg_value.grad is not None and pg_value.grad.item() == pytest.approx(1.0)
    assert vf_value.grad is not None and vf_value.grad.item() == pytest.approx(0.1)
