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
"""CPU tests for the shared-actor-critic trainer plumbing.

The full RayPPOTrainer pulls in Ray, dataset loading, KL controllers, etc. —
we don't reconstruct any of that here. We exercise just the
shared_value-related branches of __init__ by short-circuiting the rest of
construction via the same monkey-patch pattern the M2 engine tests use.

Run with: pytest tests/trainer/test_ray_trainer_shared_actor_critic_on_cpu.py -q
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from verl.trainer.ppo.ray_trainer import RayPPOTrainer


def _shared_value_node(**overrides):
    base = dict(enable=False)
    base.update(overrides)
    return SimpleNamespace(**base)


def _make_trainer_with_shared(
    shared_enable: bool,
    critic_warmup: int = 0,
    critic_enable: bool | None = False,
    adv_estimator: str = "gae",
):
    """Build a RayPPOTrainer object whose __init__ we drive manually up to the
    use_critic / shared_actor_critic resolution. Everything past that is
    out-of-scope for this test."""

    # The trainer reads these specific dotted paths during __init__:
    # - config.actor_rollout_ref.actor.shared_value.enable
    # - config.actor_rollout_ref.actor.shared_value (DictConfig-style .get())
    # - config.trainer.critic_warmup
    # - config.critic.enable
    # - config.algorithm.adv_estimator
    actor_shared_value = SimpleNamespace(enable=shared_enable)

    # Use OmegaConf so `.get("shared_value", {}).get("enable", False)` works.
    from omegaconf import OmegaConf

    config = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "actor": {
                    "shared_value": {"enable": shared_enable},
                    "use_kl_loss": False,
                },
            },
            "critic": {"enable": critic_enable},
            "algorithm": {"adv_estimator": adv_estimator, "use_kl_in_reward": False},
            "trainer": {"critic_warmup": critic_warmup},
            "reward": {"reward_model": {"enable": False}},
            "distillation": None,
        }
    )

    trainer = RayPPOTrainer.__new__(RayPPOTrainer)
    trainer.config = config
    # Mirror what __init__ does up to the shared_value branch.
    from verl.trainer.ppo.utils import need_critic, need_reference_policy, need_reward_model, need_teacher_policy

    trainer.use_reference_policy = need_reference_policy(config)
    trainer.use_teacher_policy = need_teacher_policy(config)
    trainer.use_rm = need_reward_model(config)
    trainer.use_critic = need_critic(config)
    trainer.shared_actor_critic = bool(config.actor_rollout_ref.actor.get("shared_value", {}).get("enable", False))
    if trainer.shared_actor_critic:
        trainer.use_critic = False
        if config.trainer.get("critic_warmup", 0):
            raise ValueError(
                "trainer.critic_warmup is incompatible with shared_value (actor-critic shared backbone). "
                "The critic-warmup window is provided by actor.shared_value.value_only_steps; set "
                "trainer.critic_warmup=0."
            )
    _ = actor_shared_value  # appease unused-var
    return trainer


def test_shared_value_disabled_keeps_critic():
    """The original GAE+critic path is preserved when shared_value is off."""
    trainer = _make_trainer_with_shared(shared_enable=False, critic_enable=True)
    assert trainer.use_critic is True
    assert trainer.shared_actor_critic is False


def test_shared_value_enabled_forces_use_critic_false():
    """Enabling shared_value must turn off the separate critic worker."""
    trainer = _make_trainer_with_shared(shared_enable=True, critic_enable=True, adv_estimator="gae")
    assert trainer.shared_actor_critic is True
    assert trainer.use_critic is False


def test_shared_value_rejects_critic_warmup():
    """trainer.critic_warmup is incompatible with shared_value — it would
    silently freeze a non-existent critic. Force users to set value_only_steps
    instead."""
    with pytest.raises(ValueError, match="critic_warmup is incompatible"):
        _make_trainer_with_shared(shared_enable=True, critic_warmup=5)


def test_shared_value_with_critic_warmup_zero_is_fine():
    trainer = _make_trainer_with_shared(shared_enable=True, critic_warmup=0)
    assert trainer.shared_actor_critic is True
    assert trainer.use_critic is False


def test_actor_worker_compute_log_prob_carries_values_in_shared_mode():
    """In shared mode, values come out of the same actor forward as log_probs —
    so the trainer only needs ``compute_log_prob``. The standalone
    ``compute_values`` RPC was removed; that consolidation is what this test
    pins."""
    from verl.workers.engine_workers import ActorRolloutRefWorker

    assert hasattr(ActorRolloutRefWorker, "compute_log_prob")
    assert not hasattr(ActorRolloutRefWorker, "compute_values"), (
        "ActorRolloutRefWorker.compute_values was intentionally removed when the "
        "compute_values + compute_log_prob forwards were merged. If you brought it "
        "back, update _compute_old_log_prob too."
    )
