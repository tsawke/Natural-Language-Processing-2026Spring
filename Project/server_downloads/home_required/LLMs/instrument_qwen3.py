"""Add transformer_lens HookPoints to a loaded Qwen3ForCausalLM (Llama-style hook layout)."""
import types

import torch
from torch import nn
from transformer_lens.hook_points import HookedRootModule, HookPoint


def _hooked_decoder_forward(
    self,
    hidden_states: torch.Tensor,
    attention_mask=None,
    position_ids=None,
    past_key_value=None,
    output_attentions: bool = False,
    use_cache: bool = False,
    cache_position=None,
    position_embeddings=None,
    **kwargs,
):
    residual = hidden_states
    self.hook_initial_hs(hidden_states)

    hidden_states = self.input_layernorm(hidden_states)
    self.hook_after_attn_normalization(hidden_states)

    attn_outputs = self.self_attn(
        hidden_states=hidden_states,
        attention_mask=attention_mask,
        position_ids=position_ids,
        past_key_value=past_key_value,
        output_attentions=output_attentions,
        use_cache=use_cache,
        cache_position=cache_position,
        position_embeddings=position_embeddings,
        **kwargs,
    )
    hidden_states = attn_outputs[0]
    self_attn_weights = attn_outputs[1] if len(attn_outputs) > 1 else None
    present_key_value = attn_outputs[2] if len(attn_outputs) > 2 else None
    self.hook_after_attn(hidden_states)

    hidden_states = residual + hidden_states
    self.hook_after_attn_hs(hidden_states)

    residual = hidden_states
    hidden_states = self.post_attention_layernorm(hidden_states)
    self.hook_after_mlp_normalization(hidden_states)

    hidden_states = self.mlp(hidden_states)
    self.hook_after_mlp(hidden_states)

    hidden_states = residual + hidden_states
    self.hook_after_mlp_hs(hidden_states)

    outputs = (hidden_states,)
    if output_attentions:
        outputs += (self_attn_weights,)
    if use_cache:
        outputs += (present_key_value,)
    return outputs


def _instrument_decoder_layer(layer: nn.Module) -> None:
    layer.hook_initial_hs = HookPoint()
    layer.hook_after_attn_normalization = HookPoint()
    layer.hook_after_attn = HookPoint()
    layer.hook_after_attn_hs = HookPoint()
    layer.hook_after_mlp_normalization = HookPoint()
    layer.hook_after_mlp = HookPoint()
    layer.hook_after_mlp_hs = HookPoint()
    layer.forward = types.MethodType(_hooked_decoder_forward, layer)


def _patch_qwen3_model_forward(qwen_model: nn.Module) -> None:
    original_forward = qwen_model.forward

    def forward(self, *args, **kwargs):
        output = original_forward(*args, **kwargs)
        if isinstance(output, tuple):
            hidden_states = output[0]
        else:
            hidden_states = output.last_hidden_state
        self.final_hook(hidden_states)
        return output

    qwen_model.forward = types.MethodType(forward, qwen_model)


def _bind_hooked_api(model: nn.Module) -> None:
    if not hasattr(model, "is_caching"):
        model.is_caching = False
        model.context_level = 0

    skip = {"forward", "__init__", "__new__", "__class__"}
    for name in dir(HookedRootModule):
        if name in skip or name.startswith("__"):
            continue
        attr = getattr(HookedRootModule, name)
        if callable(attr):
            setattr(model, name, types.MethodType(attr, model))

    HookedRootModule.setup(model)


def make_hooked_qwen3(model: nn.Module) -> nn.Module:
    """Turn Qwen2/Qwen3 ForCausalLM into a model compatible with utils.extract_hidden_states."""
    inner = model.model
    inner.final_hook = HookPoint()
    for layer in inner.layers:
        _instrument_decoder_layer(layer)
    _patch_qwen3_model_forward(inner)
    _bind_hooked_api(model)
    return model


make_hooked_qwen2 = make_hooked_qwen3
