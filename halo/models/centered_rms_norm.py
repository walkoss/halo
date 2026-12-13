"""Fusion of Muse Glimmer's frozen text norms, their residual sums and split-half rotary embeddings."""

import inspect
from types import MethodType

import torch
from torch import nn
from torch.nn.modules import module as module_hooks
from transformers.models.muse_glimmer import modeling_muse_glimmer
from transformers.models.muse_glimmer.modeling_muse_glimmer import (
    MuseGlimmerRMSNorm,
    MuseGlimmerTextAttention,
    MuseGlimmerTextCenteredRMSNorm,
    MuseGlimmerTextDecoderLayer,
    apply_rotary_pos_emb,
)

from halo.kernels.centered_rms_norm import centered_rms_norm
from halo.kernels.rotary import Rotary
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters

_LAYER_FORWARD = MuseGlimmerTextDecoderLayer.forward
_HOOKS = ("_forward_hooks", "_forward_pre_hooks", "_backward_hooks", "_backward_pre_hooks")

_warmed_rotations = set()


def _supports_fusion(tensor: torch.Tensor) -> bool:
    return (
        type(tensor) in (torch.Tensor, nn.Parameter)
        and tensor.is_cuda
        and tensor.dtype == torch.bfloat16
        and not tensor.is_neg()
        and tensor.is_contiguous()
        and tensor.storage_offset() % 8 == 0
    )


def _rotary(q, k, cos, sin, unsqueeze_dim=1):
    if (
        unsqueeze_dim == 1
        and type(q) is type(k) is torch.Tensor
        and q.ndim == k.ndim == 4
        and q.numel()
        and q.shape[0] == k.shape[0]
        and q.shape[2:] == k.shape[2:]
        and q.size(-1) == 128
        and q.device == k.device == cos.device == sin.device
        and cos.shape == sin.shape
        and cos.shape[1:] == q.shape[2:]
        and cos.size(0) in (1, q.size(0))
        and not (cos.requires_grad or sin.requires_grad)
        and q.requires_grad == k.requires_grad
        and (q.device, q.size(1), k.size(1)) in _warmed_rotations
    ):
        rows = q.transpose(1, 2), k.transpose(1, 2)
        if all(_supports_fusion(t) for t in (*rows, cos, sin)):
            return tuple(x.transpose(1, 2) for x in Rotary.apply(*rows, cos, sin))
    return apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim)


def _patch_rotary(attention):
    weight = attention.q_proj.weight
    if not _supports_fusion(weight) or modeling_muse_glimmer.apply_rotary_pos_emb not in (
        apply_rotary_pos_emb,
        _rotary,
    ):
        return
    heads = attention.config.num_attention_heads, attention.config.num_key_value_heads
    if any(h not in (1, 2, 4, 8, 16, 32) for h in heads):
        return
    key = weight.device, *heads
    if key not in _warmed_rotations:
        with torch.inference_mode(False), torch.enable_grad():
            q, k = (weight.new_zeros((1, 2, h, 128), requires_grad=True) for h in heads)
            table = weight.new_zeros((1, 2, 128))
            torch.autograd.backward(Rotary.apply(q, k, table, table), (q.detach(), k.detach()))
        _warmed_rotations.add(key)
    modeling_muse_glimmer.apply_rotary_pos_emb = _rotary


def _supports_norm(self, x):
    weight = self.weight
    return (
        not weight.requires_grad
        and _supports_fusion(x)
        and _supports_fusion(weight)
        and x.device == weight.device
        and x.numel()
        and x.shape[-1:] == weight.shape
        # Wider rows use more than 32 reduction lanes in ATen at small row counts.
        and (weight.numel() == 128 or x.numel() >= 16 * weight.numel())
    )


def _forward(self, x):
    if _supports_norm(self, x):
        return centered_rms_norm(x, self.weight, self.eps)
    return MuseGlimmerTextCenteredRMSNorm.forward(self, x)


def _add_norm(residual, norm, x):
    if (
        getattr(vars(norm).get("forward"), "__func__", None) is _forward
        and norm._compiled_call_impl is None
        and not any(getattr(norm, key) or getattr(module_hooks, f"_global{key}") for key in _HOOKS)
        and _supports_norm(norm, x)
        and _supports_fusion(residual)
        and residual.device == x.device
        and residual.shape == x.shape
    ):
        return centered_rms_norm(x, norm.weight, norm.eps, residual)
    return residual + norm(x)


@takes_legacy_cache_names
def _layer_forward(
    self,
    hidden_states,
    position_embeddings=None,
    attention_mask=None,
    position_ids=None,
    cache=None,
    **kwargs,
):
    """``MuseGlimmerTextDecoderLayer.forward`` (transformers ~5.24) with each residual sum on its norm's kernel."""
    block, _ = self.self_attn(
        hidden_states=self.input_layernorm(hidden_states),
        position_embeddings=position_embeddings,
        attention_mask=attention_mask,
        position_ids=position_ids,
        cache=cache,
        **kwargs,
    )
    hidden_states = _add_norm(hidden_states, self.post_attention_layernorm, block)
    block = self.mlp(self.pre_feedforward_layernorm(hidden_states))
    return _add_norm(hidden_states, self.post_feedforward_layernorm, block)


def fuses_residuals(forward) -> bool:
    """Whether ``forward`` is the checkpoint wrapper around Halo's layer forward, with nothing wrapped over it."""
    return getattr(forward, "__wrapped__", None) is _layer_forward


def fuse_residual_norms(model: nn.Module) -> None:
    """Warm the fused sum for installed text norms, then replace the layer forward process-wide.

    Idempotent. A layer forward replaced since import stays in place.
    """
    norms = [m for m in model.modules() if getattr(vars(m).get("forward"), "__func__", None) is _forward]
    with torch.inference_mode(False), torch.enable_grad():
        for weight, eps in {(m.weight.device, m.weight.numel()): (m.weight, m.eps) for m in norms}.values():
            x = weight.new_zeros((weight.numel(),), requires_grad=True)
            centered_rms_norm(x, torch.zeros_like(x), eps, x).backward(x.detach())
    if norms and MuseGlimmerTextDecoderLayer.forward is _LAYER_FORWARD:
        names = tuple(inspect.signature(_layer_forward).parameters)
        verify_upstream_parameters(_LAYER_FORWARD, names, "fuse_residual_norms")
        patch_layer_forward(MuseGlimmerTextDecoderLayer, _layer_forward)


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
            _patch_rotary(module)
            weight, width, forward = module.q_proj.weight, module.head_dim, _qk_forward
            module = module.qk_norm
            if type(module) is not MuseGlimmerRMSNorm or module.with_scale:
                continue
        else:
            continue
        if "forward" in vars(module) or not _supports_fusion(weight) or not 0 < width < 8192 or width % 128:
            continue
        key = (weight.device, width, forward)
        if key not in warmed:
            with torch.inference_mode(False), torch.enable_grad():
                x = weight.new_zeros((width,), requires_grad=True)
                scale = None if forward is _qk_forward else torch.zeros_like(x)
                centered_rms_norm(x, scale, module.eps).backward(x.detach())
            warmed.add(key)
        module.forward = MethodType(forward, module)
