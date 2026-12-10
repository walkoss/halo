"""Instance-local PEFT output fusion for single-device LoRA training."""

from types import MethodType

import torch
from peft.tuners.lora.layer import Linear
from torch import nn
from torch.nn.modules import module

from halo.kernels.lora_projection import LoraProjection


def _is_dense_bf16(t):
    return (
        type(t) in (torch.Tensor, nn.Parameter)
        and t.is_cuda
        and t.dtype == torch.bfloat16
        and t.is_contiguous()
        and not t.is_neg()
        and t.storage_offset() % 8 == 0
    )


def _supports_projection(b):
    return (
        type(b) is nn.Linear
        and b.bias is None
        and _is_dense_bf16(b.weight)
        and b.weight.shape == (b.out_features, 64)
        and 0 < b.out_features < 128 * 65536
        and b.out_features % 128 == 0
        and "forward" not in vars(b)
        and not (b._forward_hooks or b._forward_pre_hooks or b._backward_hooks or b._backward_pre_hooks)
    )


def _forward(self, x, *args, **kwargs):
    adapters = self.active_adapters
    if (
        not self.training
        or args
        or kwargs
        or self.disable_adapters
        or self.merged
        or len(adapters) != 1
        or adapters[0] not in self.lora_A
        or adapters[0] in self.lora_variant
    ):
        return Linear.forward(self, x, *args, **kwargs)
    name = adapters[0]
    a, b, scale = self.lora_A[name], self.lora_B[name], self.scaling[name]
    if not _supports_projection(b) or type(scale) is not float:
        return Linear.forward(self, x)
    base = self.base_layer(x)
    hidden = a(self.lora_dropout[name](self._cast_input_dtype(x, a.weight.dtype)))
    if (
        not (module._global_forward_hooks or module._global_forward_pre_hooks)
        and not (module._global_backward_hooks or module._global_backward_pre_hooks)
        and _is_dense_bf16(base)
        and _is_dense_bf16(hidden)
        and base.device == hidden.device == b.weight.device
        and hidden.shape[-1] == 64
        and base.shape == (*hidden.shape[:-1], b.out_features)
        and 0 < hidden.numel() < 2**31
        and hidden.numel() % (64 * 64) == 0
    ):
        return LoraProjection.apply(base, hidden, b.weight, scale)
    return (base + b(hidden) * scale).to(base.dtype)


def install_lora_projection(model: nn.Module) -> None:
    """Warm one shape-independent kernel before binding eligible PEFT linears."""
    warmed = False
    for linear in model.modules():
        if type(linear) is not Linear or "forward" in vars(linear):
            continue
        for b in linear.lora_B.values():
            if _supports_projection(b):
                if not warmed:
                    with torch.no_grad():
                        h = b.weight.new_zeros((64, 64))
                        LoraProjection.apply(h.new_zeros((64, 128)), h, b.weight[:128], 2.0)
                    warmed = True
                linear.forward = MethodType(_forward, linear)
                break
