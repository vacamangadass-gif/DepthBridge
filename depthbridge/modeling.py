"""Qwen3 integration for DeepCrossAttention."""

# Qwen3 attention and model wiring adapted from Hugging Face Transformers 4.57.1.
# Copyright 2025 The Qwen team, Alibaba Group and the HuggingFace Inc. team.
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoConfig, Qwen3Config
from transformers.cache_utils import Cache, DynamicCache
from transformers.masking_utils import (
    create_causal_mask,
    create_sliding_window_causal_mask,
)
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3Attention,
    Qwen3ForCausalLM,
    Qwen3MLP,
    Qwen3Model,
    Qwen3PreTrainedModel,
    Qwen3RMSNorm,
    Qwen3RotaryEmbedding,
    apply_rotary_pos_emb,
    eager_attention_forward,
)
from transformers.utils.generic import check_model_inputs


class DCAQwen3Config(Qwen3Config):
    model_type = "dca_qwen3"

    def __init__(self, dca_window: int = 2, **kwargs):
        if (
            isinstance(dca_window, bool)
            or not isinstance(dca_window, int)
            or dca_window < 1
        ):
            raise ValueError("dca_window must be a positive integer")
        super().__init__(**kwargs)
        self.dca_window = dca_window


class DepthRouter(nn.Module):
    """Independent dynamic Q/K/V combinations of the same residual components."""

    def __init__(self, hidden_size: int, slots: int, eps: float):
        super().__init__()
        self.dynamic_weight = nn.Parameter(torch.empty(3, hidden_size))
        self.bias = nn.Parameter(torch.empty(3, slots, hidden_size))
        self.eps = eps

    def reset_parameters(self):
        nn.init.zeros_(self.dynamic_weight)
        nn.init.ones_(self.bias)

    def forward(
        self, residual: torch.Tensor, history: tuple[torch.Tensor, ...]
    ) -> tuple[torch.Tensor, ...]:
        components = torch.stack(history)
        normalized = F.rms_norm(components, (components.shape[-1],), eps=self.eps)
        scores = F.linear(normalized, self.dynamic_weight)
        routed = []
        for branch, bias in enumerate(self.bias):
            # Figure 3 puts bias inside ReLU. Centering at one keeps small BF16 deviations.
            shift = (bias - 1)[:, None, None, :] + scores[..., branch, None]
            gate_delta = F.threshold(shift, -1.0, -1.0)
            # Start with the already accumulated residual to preserve Qwen3's summation order.
            routed.append(residual + (gate_delta * components).sum(dim=0))
        return tuple(routed)


class DCAQwen3Attention(Qwen3Attention):
    def forward(
        self,
        hidden_states: torch.Tensor,
        key_input: torch.Tensor,
        value_input: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        past_key_values: Cache | None = None,
        cache_position: torch.LongTensor | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        input_shape = hidden_states.shape[:-1]
        head_shape = (*input_shape, -1, self.head_dim)
        query = self.q_norm(self.q_proj(hidden_states).view(head_shape)).transpose(1, 2)
        key = self.k_norm(self.k_proj(key_input).view(head_shape)).transpose(1, 2)
        value = self.v_proj(value_input).view(head_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query, key = apply_rotary_pos_emb(query, key, cos, sin)
        if past_key_values is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key, value = past_key_values.update(
                key, value, self.layer_idx, cache_kwargs
            )

        backend = self.config._attn_implementation
        attention = (
            eager_attention_forward
            if backend == "eager"
            else ALL_ATTENTION_FUNCTIONS[backend]
        )
        output, weights = attention(
            self,
            query,
            key,
            value,
            attention_mask,
            dropout=self.attention_dropout if self.training else 0.0,
            scaling=self.scaling,
            sliding_window=self.sliding_window,
            **kwargs,
        )
        return self.o_proj(output.reshape(*input_shape, -1).contiguous()), weights


class DCAQwen3DecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: DCAQwen3Config, layer_idx: int):
        super().__init__()
        self.self_attn = DCAQwen3Attention(config, layer_idx)
        self.mlp = Qwen3MLP(config)
        self.input_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.attention_type = config.layer_types[layer_idx]
        slots = (
            1 + min(config.dca_window, layer_idx) + int(layer_idx > config.dca_window)
        )
        self.router = DepthRouter(config.hidden_size, slots, config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        *history: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_values: Cache | None = None,
        cache_position: torch.LongTensor | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        use_cache: bool = False,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        query, key, value = self.router(hidden_states, history)
        attention, _ = self.self_attn(
            self.input_layernorm(query),
            self.input_layernorm(key),
            self.input_layernorm(value),
            attention_mask=attention_mask,
            position_embeddings=position_embeddings,
            past_key_values=past_key_values,
            cache_position=cache_position,
            use_cache=use_cache,
            **kwargs,
        )
        # The pre-normalized query also supplies the MLP residual in Figure 4.
        mlp = self.mlp(self.post_attention_layernorm(query + attention))
        return (hidden_states + attention) + mlp, attention + mlp


class DCAQwen3Model(Qwen3Model):
    config_class = DCAQwen3Config
    _no_split_modules = ["DCAQwen3DecoderLayer"]
    _can_record_outputs = {
        "hidden_states": DCAQwen3DecoderLayer,
        "attentions": DCAQwen3Attention,
    }

    def __init__(self, config: DCAQwen3Config):
        Qwen3PreTrainedModel.__init__(self, config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.embed_tokens = nn.Embedding(
            config.vocab_size, config.hidden_size, self.padding_idx
        )
        self.layers = nn.ModuleList(
            DCAQwen3DecoderLayer(config, index)
            for index in range(config.num_hidden_layers)
        )
        self.norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen3RotaryEmbedding(config)
        self.gradient_checkpointing = False
        self.has_sliding_layers = "sliding_attention" in config.layer_types
        self.post_init()

    def _init_weights(self, module):
        if isinstance(module, DepthRouter):
            module.reset_parameters()
        else:
            super()._init_weights(module)

    @check_model_inputs
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | dict | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool | None = None,
        cache_position: torch.LongTensor | None = None,
        **kwargs,
    ) -> BaseModelOutputWithPast:
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError(
                "You must specify exactly one of input_ids or inputs_embeds"
            )
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        if use_cache and past_key_values is None:
            past_key_values = DynamicCache(config=self.config)
        if cache_position is None:
            past_length = (
                0 if past_key_values is None else past_key_values.get_seq_length()
            )
            cache_position = torch.arange(
                past_length,
                past_length + inputs_embeds.shape[1],
                device=inputs_embeds.device,
            )
        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)

        masks = attention_mask
        if not isinstance(masks, dict):
            mask_kwargs = {
                "config": self.config,
                "input_embeds": inputs_embeds,
                "attention_mask": attention_mask,
                "cache_position": cache_position,
                "past_key_values": past_key_values,
                "position_ids": position_ids,
            }
            masks = {"full_attention": create_causal_mask(**mask_kwargs)}
            if self.has_sliding_layers:
                masks["sliding_attention"] = create_sliding_window_causal_mask(
                    **mask_kwargs
                )

        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        older = None
        recent = ()
        for layer in self.layers:
            history = (inputs_embeds,) if older is None else (inputs_embeds, older)
            # Pass each tensor positionally so reentrant checkpointing tracks its gradients.
            hidden_states, increment = layer(
                hidden_states,
                *history,
                *recent,
                attention_mask=masks[layer.attention_type],
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                **kwargs,
            )
            recent = (*recent, increment)
            if len(recent) > self.config.dca_window:
                older = recent[0] if older is None else older + recent[0]
                recent = recent[1:]

        return BaseModelOutputWithPast(
            last_hidden_state=self.norm(hidden_states),
            past_key_values=past_key_values if use_cache else None,
        )


class DCAQwen3ForCausalLM(Qwen3ForCausalLM):
    config_class = DCAQwen3Config
    _no_split_modules = ["DCAQwen3DecoderLayer"]

    def __init__(self, config: DCAQwen3Config):
        Qwen3PreTrainedModel.__init__(self, config)
        self.model = DCAQwen3Model(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def _init_weights(self, module):
        if isinstance(module, DepthRouter):
            module.reset_parameters()
        else:
            super()._init_weights(module)

    @classmethod
    def from_base_pretrained(
        cls, pretrained_model_name_or_path, *, dca_window: int = 2, **kwargs
    ):
        """Load a Qwen3 checkpoint directly into an equivalent DCA model."""
        hub_keys = (
            "cache_dir",
            "force_download",
            "local_files_only",
            "revision",
            "subfolder",
            "token",
        )
        hub_kwargs = {key: kwargs[key] for key in hub_keys if key in kwargs}
        base_config = AutoConfig.from_pretrained(
            pretrained_model_name_or_path, **hub_kwargs
        )
        if type(base_config) is not Qwen3Config:
            raise ValueError(
                f"Expected a Qwen3 checkpoint, received {base_config.model_type}"
            )
        config_fields = base_config.to_dict()
        config_fields["dca_window"] = dca_window
        config_fields["architectures"] = [cls.__name__]
        config = DCAQwen3Config.from_dict(config_fields)
        config._commit_hash = base_config._commit_hash
        return cls.from_pretrained(
            pretrained_model_name_or_path, config=config, **kwargs
        )
