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
"""CPU unit tests for the shared-actor-critic three-phase schedule.

Run with: pytest tests/trainer/test_shared_value_schedule_on_cpu.py -q
"""

from __future__ import annotations

import pytest

from verl.trainer.ppo.shared_value_schedule import SharedValueConfig, phase_coeffs


def _make_cfg(**overrides) -> SharedValueConfig:
    defaults = dict(
        enable=True,
        vf_coef=0.1,
        value_grad_scale=1.0,
        value_only_steps=10,
        value_warmup_steps=20,
    )
    defaults.update(overrides)
    return SharedValueConfig(**defaults)


def test_phase0_value_only_freezes_actor_keeps_value_head():
    cfg = _make_cfg()
    for step in [0, 1, 5, 9]:
        c = phase_coeffs(step, cfg)
        assert c.phase == 0
        assert c.pg_coef == 0.0  # actor frozen
        assert c.vf_coef == cfg.vf_coef  # value head learns at full rate
        assert c.lam == 0.0  # no backbone gradient from value head


def test_phase1_warmup_ramps_vf_and_lambda_linearly():
    cfg = _make_cfg(value_only_steps=10, value_warmup_steps=20, vf_coef=0.1, value_grad_scale=1.0)
    # step == value_only_steps is the first step of phase 1 with ramp=0
    c = phase_coeffs(10, cfg)
    assert c.phase == 1
    assert c.pg_coef == 1.0
    assert c.vf_coef == pytest.approx(0.0)
    assert c.lam == pytest.approx(0.0)

    # halfway through warmup -> ~50% of target
    c = phase_coeffs(20, cfg)
    assert c.phase == 1
    assert c.vf_coef == pytest.approx(0.5 * 0.1)
    assert c.lam == pytest.approx(0.5)

    # last warmup step -> approaches target (but still in phase 1)
    c = phase_coeffs(29, cfg)
    assert c.phase == 1
    assert c.vf_coef == pytest.approx(0.95 * 0.1)
    assert c.lam == pytest.approx(0.95)


def test_phase2_joint_pins_target_coeffs():
    cfg = _make_cfg(value_only_steps=10, value_warmup_steps=20)
    for step in [30, 31, 100, 100_000]:
        c = phase_coeffs(step, cfg)
        assert c.phase == 2
        assert c.pg_coef == 1.0
        assert c.vf_coef == cfg.vf_coef
        assert c.lam == cfg.value_grad_scale


def test_zero_warmup_collapses_to_two_phase():
    """value_warmup_steps == 0 should skip phase 1 entirely."""
    cfg = _make_cfg(value_only_steps=5, value_warmup_steps=0)
    assert phase_coeffs(4, cfg).phase == 0
    assert phase_coeffs(5, cfg).phase == 2
    assert phase_coeffs(100, cfg).phase == 2


def test_zero_value_only_starts_in_warmup():
    cfg = _make_cfg(value_only_steps=0, value_warmup_steps=10, vf_coef=0.2, value_grad_scale=0.5)
    c = phase_coeffs(0, cfg)
    assert c.phase == 1
    assert c.pg_coef == 1.0
    assert c.vf_coef == 0.0
    assert c.lam == 0.0


def test_lambda_target_other_than_one():
    """Scheme A (lambda_target = 0) and soft sharing (e.g. 0.3) are both valid."""
    cfg = _make_cfg(value_only_steps=0, value_warmup_steps=10, value_grad_scale=0.3)
    c = phase_coeffs(5, cfg)
    assert c.lam == pytest.approx(0.5 * 0.3)
    cfg_a = _make_cfg(value_only_steps=0, value_warmup_steps=0, value_grad_scale=0.0)
    c = phase_coeffs(100, cfg_a)
    assert c.lam == 0.0  # scheme A: soft detach


def test_negative_values_rejected():
    with pytest.raises(ValueError):
        SharedValueConfig(value_only_steps=-1)
    with pytest.raises(ValueError):
        SharedValueConfig(value_warmup_steps=-3)
    with pytest.raises(ValueError):
        SharedValueConfig(value_grad_scale=-0.1)


def test_disabled_default():
    """Constructing with no overrides yields the inert default state."""
    cfg = SharedValueConfig()
    assert cfg.enable is False
    assert cfg.value_only_steps == 0
    assert cfg.value_warmup_steps == 0
    # phase_coeffs on a disabled cfg still returns sensible numbers — disabled
    # is enforced by the worker / trainer, not by the schedule.
    c = phase_coeffs(0, cfg)
    assert c.phase == 2
