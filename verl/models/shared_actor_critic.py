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
"""Shared-backbone actor-critic wrapper.

Wraps an ``AutoModelForCausalLM`` so a single forward produces both the policy
logits and per-token values from a shared transformer backbone.

The wrapper keeps the base model's parameter keys intact (``base.*`` strips to
the original HF keys when exporting weights to rollout engines such as vLLM /
sglang). A ``value_head`` is a thin ``nn.Linear(hidden, 1)`` head on top of the
last hidden state. A custom autograd ``Function`` (``_GradScale``) gates the
backbone gradient that flows through the value head by a runtime-tunable
factor ``lambda`` (``0`` = soft-detach / scheme A, ``1`` = fully joint /
scheme B).
"""

from __future__ import annotations

import torch
import torch.nn as nn


class _GradScale(torch.autograd.Function):
    """Identity forward; backward multiplies the upstream gradient by ``lam``.

    ``lam`` is captured at forward time. To change it, set
    ``CausalLMWithValueHead._value_grad_scale`` between forward calls — the
    very next forward will pick it up.
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, lam: float) -> torch.Tensor:  # type: ignore[override]
        ctx.lam = float(lam)
        return x

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):  # type: ignore[override]
        return grad_output * ctx.lam, None


def grad_scale(x: torch.Tensor, lam: float) -> torch.Tensor:
    return _GradScale.apply(x, lam)


def get_backbone(base: nn.Module) -> nn.Module:
    """Return the transformer trunk of an ``AutoModelForCausalLM``.

    Most decoder-only HF models expose the trunk as ``.model`` (Qwen, Llama,
    Mistral, Gemma, ...). GPT-2 and a few legacy archs use ``.transformer``.

    Multi-modal HF models (e.g. ``Qwen3_5ForConditionalGeneration``) place a
    composite ``Qwen3_5Model`` at ``.model`` that owns BOTH a text trunk
    (``language_model``) and a vision tower (``visual``); the LM head is
    fed by the text trunk only. We dive one extra step into ``language_model``
    so the value head reads the same hidden states the LM head consumes.
    """
    if hasattr(base, "model"):
        backbone = base.model
        # Multi-modal arch: prefer the text trunk that the LM head actually
        # consumes; the composite ``base.model`` mixes vision in.
        if hasattr(backbone, "language_model") and not hasattr(backbone, "layers"):
            backbone = backbone.language_model
        return backbone
    if hasattr(base, "transformer"):
        return base.transformer
    raise AttributeError(
        f"Could not locate the transformer backbone on {type(base).__name__}; "
        "expected attribute `.model` or `.transformer`."
    )


class CausalLMWithValueHead(nn.Module):
    """Shared-backbone actor-critic wrapper.

    Produces ``(CausalLMOutputWithPast(logits=...), values_tensor)`` so the
    actor-critic engine can keep the LM-head output path identical to the
    plain language-model path while pulling values out of the second slot.

    Notes
    -----
    * Parameter keys are ``base.<original-HF-key>`` and
      ``value_head.weight``. ``base.`` must be stripped (and ``value_head``
      filtered) when exporting weights for inference engines that expect the
      original HF ``CausalLM`` key set.
    * Value-head weight is zero-initialised by default so initial values are
      ~0; this keeps early returns-scale gradients gentle on the pretrained
      backbone (combined with the ``value_only`` / ramp schedule).
    """

    def __init__(
        self,
        base: nn.Module,
        value_grad_scale: float = 1.0,
        value_head_init_std: float = 0.0,
    ) -> None:
        super().__init__()
        self.base = base
        self.config = base.config
        # Surface attributes that FSDP wrap policies / transformers code paths
        # discover via getattr on the top-level module (so FSDP can locate the
        # transformer layer classes without unwrapping).
        no_split = getattr(base, "_no_split_modules", None)
        if no_split is not None:
            self._no_split_modules = no_split
        for attr in ("supports_gradient_checkpointing", "main_input_name"):
            if hasattr(base, attr):
                setattr(self, attr, getattr(base, attr))
        # Multi-modal HF configs (e.g. Qwen3.5 ConditionalGeneration) keep the
        # LM hidden size on ``text_config``; fall back to that path so the
        # value head matches the text trunk's hidden dimension.
        hidden_size = getattr(base.config, "hidden_size", None)
        if hidden_size is None and hasattr(base.config, "text_config"):
            hidden_size = base.config.text_config.hidden_size
        if hidden_size is None:
            raise AttributeError(
                f"CausalLMWithValueHead could not infer hidden_size from "
                f"{type(base.config).__name__}; expected `config.hidden_size` "
                "or `config.text_config.hidden_size`."
            )
        self.value_head = nn.Linear(hidden_size, 1, bias=False)
        if value_head_init_std == 0.0:
            nn.init.zeros_(self.value_head.weight)
        else:
            nn.init.normal_(self.value_head.weight, std=value_head_init_std)
        self.value_head.to(dtype=next(base.parameters()).dtype)
        self._value_grad_scale = float(value_grad_scale)

    def set_value_grad_scale(self, lam: float) -> None:
        self._value_grad_scale = float(lam)

    def get_value_grad_scale(self) -> float:
        return self._value_grad_scale

    def gradient_checkpointing_enable(self, **kwargs) -> None:
        self.base.gradient_checkpointing_enable(**kwargs)

    def gradient_checkpointing_disable(self) -> None:
        self.base.gradient_checkpointing_disable()

    def enable_input_require_grads(self) -> None:
        if hasattr(self.base, "enable_input_require_grads"):
            self.base.enable_input_require_grads()

    def get_input_embeddings(self):
        return self.base.get_input_embeddings()

    def get_output_embeddings(self):
        return self.base.get_output_embeddings()

    def tie_weights(self) -> None:
        if hasattr(self.base, "tie_weights"):
            self.base.tie_weights()

    def can_generate(self) -> bool:
        # HF utilities probe this when deciding whether to write a
        # generation_config alongside the model. The wrapper exposes the same
        # answer as the underlying CausalLM.
        if hasattr(self.base, "can_generate"):
            return bool(self.base.can_generate())
        return False

    @property
    def generation_config(self):
        return getattr(self.base, "generation_config", None)

    @generation_config.setter
    def generation_config(self, value):
        self.base.generation_config = value

    def save_pretrained(self, *args, **kwargs):
        # Delegating save_pretrained to the underlying base CausalLM strips
        # the value head — that's intentional for hf_model checkpoint export
        # (rollout / downstream SFT only want the original CausalLM keys).
        return self.base.save_pretrained(*args, **kwargs)

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs,
    ):
        """Run ``self.base(...)`` (so any class-level fused-kernel patch on the
        base ``CausalLM`` stays in effect) and capture ``last_hidden_state`` via
        a forward hook on the backbone for the value head.

        Returns ``(lm_output, values)``:
        * ``lm_output`` is whatever ``self.base`` returned — verbatim. Under the
          plain path it is ``CausalLMOutputWithPast(logits=...)``; under the
          fused-kernel path it is ``CausalLMOutputForPPO(log_probs=..., entropy=...)``.
          The engine's ``prepare_model_outputs`` already branches on which is
          present.
        * ``values`` has shape ``(batch, seqlen)`` (or ``(1, total_nnz)`` under
          remove-padding), dtype matched to the value head, and is then cast to
          the base model's compute dtype for downstream consistency.
        """
        backbone = get_backbone(self.base)
        captured: dict[str, torch.Tensor] = {}

        def _hook(_module, _inputs, output):
            if isinstance(output, torch.Tensor):
                captured["hidden"] = output
            elif isinstance(output, tuple):
                captured["hidden"] = output[0]
            else:
                # BaseModelOutputWithPast / -CrossAttentions etc.
                captured["hidden"] = output.last_hidden_state

        handle = backbone.register_forward_hook(_hook)
        try:
            base_out = self.base(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                inputs_embeds=inputs_embeds,
                **kwargs,
            )
        finally:
            handle.remove()

        hidden = captured.get("hidden")
        if hidden is None:
            raise RuntimeError(
                "CausalLMWithValueHead could not capture backbone last_hidden_state. "
                "This usually means base.forward bypassed the trunk module."
            )

        scaled = grad_scale(hidden, self._value_grad_scale)
        values = self.value_head(scaled).squeeze(-1)
        # Match the value tensor dtype to the base model's compute dtype.
        compute_dtype = next(self.base.parameters()).dtype
        if values.dtype != compute_dtype:
            values = values.to(compute_dtype)
        return base_out, values
