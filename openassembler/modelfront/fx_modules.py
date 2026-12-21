"""Expand standard PyTorch modules into supported operations during FX capture."""
from __future__ import annotations


def _check_capture(module):
    from .graph import ModelGraphError

    if ("forward" in vars(module) or module._forward_hooks or module._forward_pre_hooks
            or module._backward_hooks or module._backward_pre_hooks):
        raise ModelGraphError(f"{type(module).__name__} capture requires the standard forward without module hooks")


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


def gru_cell_forward(module, input, hx=None):
    import torch
    from torch.nn.functional import linear
    from .graph import ModelGraphError

    _check_capture(module)
    if input.ndim not in (1, 2) or input.shape[-1] != module.input_size or input.dtype != torch.float32:
        raise ModelGraphError("GRUCell needs a fixed FP32 input vector or batch with input_size features")
    shape = (*input.shape[:-1], module.hidden_size)
    if hx is None:
        hx = torch.zeros(shape, dtype=input.dtype, device=input.device)
    elif hx.shape != shape or hx.dtype != input.dtype:
        raise ModelGraphError("GRUCell hidden state must match the input batch shape and dtype")
    # Use a batch dimension for the linear projections, then restore the ABI.
    unbatched = input.ndim == 1
    if unbatched:
        input = input.unsqueeze(0)
        hx = hx.unsqueeze(0)
    x_reset, x_keep, x_new = linear(input, module.weight_ih, module.bias_ih).chunk(3, dim=-1)
    h_reset, h_keep, h_new = linear(hx, module.weight_hh, module.bias_hh).chunk(3, dim=-1)
    reset = (x_reset + h_reset).sigmoid()
    keep = (x_keep + h_keep).sigmoid()
    candidate = (x_new + reset * h_new).tanh()
    result = candidate + keep * (hx - candidate)
    return result.squeeze(0) if unbatched else result
