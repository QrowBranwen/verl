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
"""Schedule for the shared-backbone actor-critic training mode.

Three-phase schedule keyed on the trainer's ``global_step``:

* **Phase 0 — value-only** (``step < value_only_steps``):
  ``pg_coef = 0``, ``vf_coef = vf_coef_target``, ``lambda = 0``.
  PPO loop still runs (rollout, old_log_prob, GAE) but the actor backbone is
  frozen — only ``value_head`` learns. This is the critic-warmup window.

* **Phase 1 — warmup ramp** (``value_only_steps <= step < value_only_steps + value_warmup_steps``):
  ``pg_coef = 1``, ``vf_coef`` ramps linearly ``0 -> vf_coef_target``,
  ``lambda`` ramps linearly ``0 -> lambda_target``. Protects the pretrained
  backbone while value gradient is gradually introduced.

* **Phase 2 — joint** (``step >= value_only_steps + value_warmup_steps``):
  ``pg_coef = 1``, ``vf_coef = vf_coef_target``, ``lambda = lambda_target``.

``lambda`` is the value-head -> backbone gradient scale (scheme A at 0,
scheme B at 1, soft sharing in between). It must be applied **before forward**
via ``CausalLMWithValueHead.set_value_grad_scale``, since it's part of the
autograd graph; ``pg_coef`` / ``vf_coef`` are applied at loss assembly time.

The config dataclass is also reused as a *construction-time view* on the
``HFModelConfig`` side — only the ``value_grad_scale`` (initial lambda) and
``value_head_init_std`` fields are read there.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from verl.base_config import BaseConfig


@dataclass
class SharedValueConfig(BaseConfig):
    """Shared-backbone actor-critic configuration.

    Args:
        enable: When False, the entire shared-actor-critic path is inert; the
            trainer keeps using the separate-worker PPO setup.
        vf_coef: Target value-loss coefficient (vf_coef_target). Lower than
            the separate-critic default (0.5) is recommended for shared
            training to protect the pretrained backbone — start at 0.1.
        cliprange_value: PPO value-clip range, forwarded to value_loss.
        value_grad_scale: Target lambda — value-head -> backbone gradient scale
            after the warmup ramp. 1.0 = full scheme B, 0.0 = scheme A (soft
            detach; value_head still learns).
        value_only_steps: Number of value-only warmup steps (phase 0).
        value_warmup_steps: Number of ramp steps (phase 1).
        value_head_lr: Optional separate learning rate for the value head's
            param group. None means "follow the backbone lr".
        value_head_init_std: Stddev for value-head weight init. 0.0 (the
            default) means zero-init -> initial values ~= 0, which keeps the
            early returns-scale gradient gentle on the backbone.
        loss_agg_mode: Loss aggregation mode passed to value_loss. None
            inherits from the actor config; set explicitly to override.
    """

    enable: bool = False
    vf_coef: float = 0.1
    cliprange_value: float = 0.5
    value_grad_scale: float = 1.0
    value_only_steps: int = 0
    value_warmup_steps: int = 0
    value_head_lr: Optional[float] = None
    value_head_init_std: float = 0.0
    loss_agg_mode: Optional[str] = None

    def __post_init__(self):
        if self.value_only_steps < 0:
            raise ValueError(f"value_only_steps must be >= 0, got {self.value_only_steps}")
        if self.value_warmup_steps < 0:
            raise ValueError(f"value_warmup_steps must be >= 0, got {self.value_warmup_steps}")
        if not 0.0 <= self.value_grad_scale:
            raise ValueError(f"value_grad_scale must be >= 0, got {self.value_grad_scale}")


@dataclass(frozen=True)
class PhaseCoeffs:
    pg_coef: float
    vf_coef: float
    lam: float
    phase: int  # 0 / 1 / 2


def phase_coeffs(step: int, cfg: SharedValueConfig) -> PhaseCoeffs:
    """Return per-step coefficients for the three-phase schedule.

    ``step`` is the trainer's global step (1-indexed in verl). The schedule
    treats it as 0-indexed for the boundary comparisons, so ``step == N0``
    is the first step of phase 1.
    """
    n0 = cfg.value_only_steps
    n1 = cfg.value_warmup_steps
    if step < n0:
        return PhaseCoeffs(pg_coef=0.0, vf_coef=cfg.vf_coef, lam=0.0, phase=0)
    if step < n0 + n1:
        ramp = (step - n0) / max(n1, 1)
        return PhaseCoeffs(
            pg_coef=1.0,
            vf_coef=cfg.vf_coef * ramp,
            lam=cfg.value_grad_scale * ramp,
            phase=1,
        )
    return PhaseCoeffs(pg_coef=1.0, vf_coef=cfg.vf_coef, lam=cfg.value_grad_scale, phase=2)
