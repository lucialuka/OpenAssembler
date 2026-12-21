"""Expand PyTorch transformer encoders into their existing child modules during FX capture."""
from __future__ import annotations


def _check_capture(module):
    from .graph import ModelGraphError

    if ("forward" in vars(module) or module._forward_hooks or module._forward_pre_hooks
            or module._backward_hooks or module._backward_pre_hooks):
        raise ModelGraphError("transformer capture requires the standard forward without module hooks")


def encoder_forward(module, src, mask=None, src_key_padding_mask=None, is_causal=None):
    from .graph import ModelGraphError

    _check_capture(module)
    if is_causal is not None and type(is_causal) is not bool:
        raise ModelGraphError("TransformerEncoder requires a fixed causal hint")
    if (src_key_padding_mask is not None and mask is None and module.use_nested_tensor
            and not module.layers[0].training):
        raise ModelGraphError("TransformerEncoder padding masks require dense execution (enable_nested_tensor=False)")
    # Keep an explicit mask. Detecting a causal mask only selects an equivalent attention path.
    value = src
    for layer in module.layers:
        value = layer(value, src_mask=mask, src_key_padding_mask=src_key_padding_mask,
                      is_causal=is_causal is True)
    return module.norm(value) if module.norm is not None else value


def encoder_layer_forward(module, src, src_mask=None, src_key_padding_mask=None, is_causal=False):
    _check_capture(module)
    attn_input = module.norm1(src) if module.norm_first else src
    attention, _ = module.self_attn(attn_input, attn_input, attn_input, attn_mask=src_mask,
                                    key_padding_mask=src_key_padding_mask, need_weights=False,
                                    is_causal=is_causal)
    hidden = src + module.dropout1(attention)
    if not module.norm_first:
        hidden = module.norm1(hidden)
    ff_input = module.norm2(hidden) if module.norm_first else hidden
    feedforward = module.linear2(module.dropout(module.activation(module.linear1(ff_input))))
    result = hidden + module.dropout2(feedforward)
    return result if module.norm_first else module.norm2(result)
