"""Instance-local PEFT output fusion for single-device LoRA training."""

from contextlib import contextmanager
from contextvars import ContextVar
from types import MethodType
from typing import NamedTuple

import torch
from peft.tuners.lora.layer import Linear
from torch import nn
from torch.nn.modules import module

from halo.kernels.lora_projection import (
    DropoutProjection,
    LoraProjection,
    lora_dropout,
    share_input,
    shared_dropout_projection,
    warm_packed_dropout,
)
from halo.kernels.native_dropout import supports_fused_dropout

_LINEAR_FORWARD, _DROPOUT_FORWARD = nn.Linear.forward, nn.Dropout.forward


class ProjectionScope:
    """Context-local state shared by a checkpoint boundary and its projection calls."""

    replay = ContextVar("projection_pass", default=None)
    shared = ContextVar("shared_inputs", default=())
    down = ContextVar("down_input", default=None)
    joined = ContextVar("joined_inputs", default=None)


class CachedProjection(NamedTuple):
    out: torch.Tensor | None
    version: int
    weight: nn.Parameter
    weight_version: int
    adapter: tuple | None = None


def _adapter_stamp(layer, a, b, dropout, scale):
    if (
        type(a) is not nn.Linear
        or a.bias is not None
        or not _is_dense_bf16(a.weight)
        or type(dropout) not in (nn.Dropout, nn.Identity)
        or getattr(dropout, "inplace", False)
        or "forward" in vars(a)
        or "forward" in vars(dropout)
        or module._global_forward_hooks
        or module._global_forward_pre_hooks
        or module._global_backward_hooks
        or module._global_backward_pre_hooks
        or any(
            m._forward_hooks or m._forward_pre_hooks or m._backward_hooks or m._backward_pre_hooks
            for m in (layer, layer.base_layer, a, dropout)
        )
        or any(
            type(w) is not nn.Parameter or not w.requires_grad or torch.is_inference(w) for w in (a.weight, b.weight)
        )
    ):
        return None
    # Keep parameters alive; compare identity before versions without tensor equality.
    weights = tuple((id(w), w._version, w) for w in (a.weight, b.weight))
    return layer, weights, scale, dropout, dropout.training, getattr(dropout, "p", 0)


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


def _adapter(layer):
    adapters = layer.active_adapters
    if (
        not layer.training
        or layer.disable_adapters
        or layer.merged
        or len(adapters) != 1
        or adapters[0] not in layer.lora_A
        or adapters[0] in layer.lora_variant
    ):
        return None
    name = adapters[0]
    a, b, scale = layer.lora_A[name], layer.lora_B[name], layer.scaling[name]
    if not _supports_projection(b) or type(scale) is not float:
        return None
    return a, b, layer.lora_dropout[name], scale


def _supports_dropout(layer, x, a, b, dropout, scale):
    return (
        _is_dense_bf16(x)
        and x.ndim == 3
        and x.requires_grad
        and torch.is_grad_enabled()
        and type(dropout) is nn.Dropout
        and dropout.training
        and type(dropout.p) is float
        and 0 < dropout.p < 1
        and _adapter_stamp(layer, a, b, dropout, scale) is not None
        and a.weight.shape == (64, x.size(-1))
        and 0 < x.numel() < 2**31
        and x.numel() % 1024 == 0
        and nn.Linear.forward is _LINEAR_FORWARD
        and nn.Dropout.forward is _DROPOUT_FORWARD
        and a._compiled_call_impl is None
        and dropout._compiled_call_impl is None
        and (not torch.is_autocast_enabled() or torch.get_autocast_dtype("cuda") == torch.bfloat16)
    )


def _join_readers(x, layers):
    if not layers or x.size(-1) % 128 or x.shape[:-1].numel() % 64:
        return None
    adapters = []
    for layer in layers:
        if type(layer) is not Linear or getattr(layer.forward, "__func__", None) is not _forward:
            return None
        adapter = _adapter(layer)
        if adapter is None or layer.base_layer.weight.requires_grad or not _supports_dropout(layer, x, *adapter):
            return None
        adapters.append((adapter[0].weight, adapter[2].p))
    shared = ProjectionScope.shared.get()
    head, edges = share_input(x, adapters, rebuild=all(layer in shared for layer in layers))
    return head, {layer: (head, *edge) for layer, edge in zip(layers, edges, strict=True)}


@contextmanager
def joined_input(x, layers):
    """Yield x for a forward that calls ``layers`` in this order before anything else reads it.

    Eligible adapters get separate gradient edges, so one kernel adds their gradients.
    Otherwise x is yielded unchanged and autograd accumulates as usual.
    """
    joined = _join_readers(x, layers)
    if joined is None:
        yield x
        return
    head, edges = joined
    token = ProjectionScope.joined.set(edges)
    try:
        yield head
    finally:
        ProjectionScope.joined.reset(token)
    if edges:
        raise RuntimeError("A joined LoRA projection did not read its shared input")


def _forward(self, x, *args, **kwargs):
    adapter = None if args or kwargs else _adapter(self)
    if adapter is None:
        return Linear.forward(self, x, *args, **kwargs)
    a, b, dropout, scale = adapter
    edges = ProjectionScope.joined.get()
    joined = edges.pop(self, None) if edges else None
    if joined is not None:
        head, base_input, *joined = joined
        if x is not head:
            raise RuntimeError("LoRA input changed after its gradient edges were joined")
        x = base_input
    state = ProjectionScope.replay.get()
    queue = state[0].get(self.base_layer) if state else None
    entry = queue[0] if queue and state[1] else None
    stamped = entry is not None and entry.adapter is not None
    replay = stamped and entry.out is not None  # A released output recomputes, under the same stamps.
    if stamped:
        if _adapter_stamp(self, a, b, dropout, scale) != entry.adapter:
            raise RuntimeError("LoRA adapter mutated before checkpoint replay")
        base = self.base_layer(x, tuned=True)
    else:
        base = self.base_layer(x)
    inputs = self._cast_input_dtype(x, a.weight.dtype)
    down = ProjectionScope.down.get()
    remat = down is not None and down[0] is self and down[1] is x and x._version == 0
    if joined is not None:
        hidden = DropoutProjection.apply(*joined)
    elif inputs is not x or not _supports_dropout(self, x, a, b, dropout, scale):
        hidden = a(dropout(inputs))
    elif state is None and (remat or self in ProjectionScope.shared.get()):
        hidden = shared_dropout_projection(x, a.weight, dropout.p, *(down[2:] if remat else ()))
    elif supports_fused_dropout(x, dropout.p):
        hidden = a(lora_dropout(x, dropout.p))
    else:
        hidden = a(dropout(inputs))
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
        out = LoraProjection.apply(base, hidden, b.weight, scale, replay)
        if queue and not state[1] and queue[-1] is not None:
            stamp = _adapter_stamp(self, a, b, dropout, scale)
            if stamp is not None:
                queue[-1] = queue[-1]._replace(out=out.detach(), version=out._version, adapter=stamp)
        return out
    if replay:
        raise RuntimeError("LoRA projection layout changed before checkpoint replay")
    return (base + b(hidden) * scale).to(base.dtype)


def install_lora_projection(model: nn.Module) -> None:
    """Warm the shape-independent kernels before binding eligible PEFT linears."""
    warmed = False
    for linear in model.modules():
        if type(linear) is not Linear or "forward" in vars(linear):
            continue
        for b in linear.lora_B.values():
            if _supports_projection(b):
                if not warmed:
                    with torch.no_grad():
                        h = b.weight.new_zeros((64, 64))
                        warm_packed_dropout(h)
                        LoraProjection.apply(h.new_zeros((64, 128)), h, b.weight[:128], 2.0)
                    warmed = True
                linear.forward = MethodType(_forward, linear)
                break
