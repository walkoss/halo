"""Instance-local fusion of Muse Glimmer's frozen text norms."""

from types import MethodType

import torch
from torch import nn
from transformers.models.muse_glimmer.modeling_muse_glimmer import (
    MuseGlimmerRMSNorm,
    MuseGlimmerTextAttention,
    MuseGlimmerTextCenteredRMSNorm,
)

from halo.kernels.centered_rms_norm import centered_rms_norm


def _supports_fusion(tensor: torch.Tensor) -> bool:
    return (
        type(tensor) in (torch.Tensor, nn.Parameter)
        and tensor.is_cuda
        and tensor.dtype == torch.bfloat16
        and not tensor.is_neg()
        and tensor.is_contiguous()
        and tensor.storage_offset() % 8 == 0
    )


def _forward(self, x):
    weight = self.weight
    if (
        not weight.requires_grad
        and _supports_fusion(x)
        and _supports_fusion(weight)
        and x.device == weight.device
        and x.numel()
        and x.shape[-1:] == weight.shape
    ):
        return centered_rms_norm(x, weight, self.eps)
    return MuseGlimmerTextCenteredRMSNorm.forward(self, x)


def _qk_forward(self, hidden_states):
    x = hidden_states
    if not self.with_scale and type(x) is torch.Tensor and x.ndim == 4 and x.size(-1) == 128 and x.numel():
        # Stock attention swaps heads and sequence; CP presents the projection order directly.
        swapped = not x.is_contiguous()
        rows = x.transpose(1, 2) if swapped else x
        if _supports_fusion(rows):
            out = centered_rms_norm(rows, None, self.eps)
            return out.transpose(1, 2) if swapped else out
    return MuseGlimmerRMSNorm.forward(self, hidden_states)


def apply_centered_rms_norm(model: nn.Module) -> None:
    """Warm and install both directions before PEFT freezes the weights; trainable norms stay eager."""
    warmed = set()
    for module in model.modules():
        if type(module) is MuseGlimmerTextCenteredRMSNorm:
            weight, width, forward = module.weight, module.weight.numel(), _forward
        elif type(module) is MuseGlimmerTextAttention and module.head_dim == 128:
            weight, width, forward = module.q_proj.weight, module.head_dim, _qk_forward
            module = module.qk_norm
            if type(module) is not MuseGlimmerRMSNorm or module.with_scale:
                continue
        else:
            continue
        if "forward" in vars(module) or not _supports_fusion(weight) or not 0 < width <= 8192 or width % 8:
            continue
        key = (weight.device, width, forward)
        if key not in warmed:
            with torch.inference_mode(False), torch.enable_grad():
                x = weight.new_zeros((width,), requires_grad=True)
                scale = None if forward is _qk_forward else torch.zeros_like(x)
                centered_rms_norm(x, scale, module.eps).backward(x.detach())
            warmed.add(key)
        module.forward = MethodType(forward, module)
