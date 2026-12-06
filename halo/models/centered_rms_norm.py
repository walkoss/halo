"""Instance-local fusion of Muse Glimmer's frozen text norms."""

from types import MethodType

import torch
from torch import nn
from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerTextCenteredRMSNorm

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


def apply_centered_rms_norm(model: nn.Module) -> None:
    """Warm and install both directions before PEFT freezes the weights; trainable norms stay eager."""
    warmed = set()
    for module in model.modules():
        if type(module) is not MuseGlimmerTextCenteredRMSNorm or "forward" in vars(module):
            continue
        weight = module.weight
        width = weight.numel()
        if not _supports_fusion(weight) or not 0 < width <= 8192 or width % 8:
            continue
        key = (weight.device, width)
        if key not in warmed:
            with torch.inference_mode(False), torch.enable_grad():
                x = torch.zeros_like(weight, requires_grad=True)
                centered_rms_norm(x, torch.zeros_like(x), module.eps).backward(x.detach())
            warmed.add(key)
        module.forward = MethodType(_forward, module)
