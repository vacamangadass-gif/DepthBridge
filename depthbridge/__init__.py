"""DeepCrossAttention for Hugging Face Qwen3."""

from transformers import AutoConfig, AutoModel, AutoModelForCausalLM

from .modeling import DCAQwen3Config, DCAQwen3ForCausalLM, DCAQwen3Model

AutoConfig.register(DCAQwen3Config.model_type, DCAQwen3Config)
AutoModel.register(DCAQwen3Config, DCAQwen3Model)
AutoModelForCausalLM.register(DCAQwen3Config, DCAQwen3ForCausalLM)

__all__ = ["DCAQwen3Config", "DCAQwen3ForCausalLM", "DCAQwen3Model"]
