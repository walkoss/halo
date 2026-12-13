"""Rank-64 bf16 LoRA output projection with PEFT's two intermediate roundings."""

from ctypes import c_float

import torch
import triton
import triton.language as tl
from torch.utils import checkpoint

from halo.kernels.layout import aligned_rows
from halo.kernels.native_dropout import fused_dropout, supports_fused_dropout
from halo.kernels.rounded_swiglu import rounded_silu, supports_rounded_swiglu

_FIRST_PASS_HOOK = "_checkpoint_hook.__init__.<locals>.pack_hook"


@triton.jit
def _project(H, B, Base, Out, N, scale):
    m = tl.program_id(0) * 64 + tl.arange(0, 64)
    n = tl.program_id(1) * 128 + tl.arange(0, 128)
    k = tl.arange(0, 64)
    h = tl.load(H + m[:, None] * 64 + k[None, :])
    b = tl.load(B + n[:, None] * 64 + k[None, :])
    delta = tl.dot(h, tl.trans(b)).to(tl.bfloat16)
    scaled = (delta.to(tl.float32) * scale).to(tl.bfloat16)
    offsets = m.to(tl.int64)[:, None] * N + n[None, :]
    tl.store(Out + offsets, tl.load(Base + offsets) + scaled)


@triton.jit(do_not_specialize=["words"])
def _pack(Mask, Packed, words):
    words = tl.multiple_of(words, 128)
    i = tl.program_id(0) * 512 + tl.arange(0, 512)
    # Gather eight consecutive CUDA bool bytes into the high byte of a word.
    word = tl.load(Mask.to(tl.pointer_type(tl.uint64)) + i, i < words, other=0)
    bits = (word * tl.full((), 0x0102040810204080, tl.uint64)) >> 56
    tl.store(Packed + i, bits.to(tl.uint8), i < words)


@triton.jit
def _masked_scale(X, Packed, Out, scale, Up):
    i = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    bits = tl.load(Packed + i // 8).to(tl.int32)
    keep = ((bits >> (i % 8)) & 1).to(tl.float32)
    x = tl.load(X + i).to(tl.float32)
    if Up is not None:
        activated, _ = rounded_silu(x)
        x = (activated * tl.load(Up + i)).to(tl.bfloat16).to(tl.float32)
    # Multiply before scaling: preserve signed zero and avoid overflow on dropped lanes.
    tl.store(Out + i, (x * keep * scale).to(tl.bfloat16))


@triton.jit
def _adapter_grad(G, A, Packed, m, n, D, scale):
    k = tl.arange(0, 64)
    g = tl.load(G + m[:, None] * 64 + k[None, :])
    a = tl.load(A + k[:, None] * D + n[None, :])
    # Read the tile's mask as four words per row rather than one byte per element.
    word = tl.program_id(1) * 4 + tl.arange(0, 4)
    bits = tl.load(Packed.to(tl.pointer_type(tl.uint32)) + m[:, None] * (D // 32) + word[None, :])
    keep = ((bits[:, :, None] >> tl.arange(0, 32)[None, None, :]) & 1).reshape(64, 128).to(tl.float32)
    return (tl.dot(g, a).to(tl.bfloat16).to(tl.float32) * keep * scale).to(tl.bfloat16)


@triton.jit
def _join(Head, G0, A0, Mask0, Base0, s0, G1, A1, Mask1, Base1, s1, G2, A2, Mask2, Base2, s2, Out, D):
    m = tl.program_id(0) * 64 + tl.arange(0, 64)
    n = tl.program_id(1) * 128 + tl.arange(0, 128)
    i = m[:, None] * D + n[None, :]
    # Every bf16 addition rounds, so the sum follows autograd: the latest reader first.
    total = _adapter_grad(G0, A0, Mask0, m, n, D, s0)
    if Head is not None:
        total = tl.load(Head + i) + total
    total = total + tl.load(Base0 + i)
    if G1 is not None:
        total = total + _adapter_grad(G1, A1, Mask1, m, n, D, s1)
        total = total + tl.load(Base1 + i)
    if G2 is not None:
        total = total + _adapter_grad(G2, A2, Mask2, m, n, D, s2)
        total = total + tl.load(Base2 + i)
    tl.store(Out + i, total)


def _pack_mask(mask):
    if mask.numel() % 1024:
        raise ValueError("Dropout packing requires full 1024-element mask tiles.")
    packed = torch.empty(mask.numel() // 8, dtype=torch.uint8, device=mask.device)
    with torch.cuda.device(mask.device):
        _pack[(triton.cdiv(packed.numel(), 512),)](mask, packed, packed.numel())
    return packed


def _apply_mask(x, packed, scale, up=None):
    if up is not None and not supports_rounded_swiglu(x, up):
        raise RuntimeError("Saved SwiGLU layout changed before dropout reconstruction")
    out = torch.empty_like(x)
    with torch.cuda.device(x.device):
        _masked_scale[(x.numel() // 1024,)](
            x, packed, out, scale, up, enable_fp_fusion=False, enable_reflect_ftz=False
        )
    return out


def warm_packed_dropout(x):
    # All launches are shape-independent. Do not advance the training RNG.
    packed = _pack_mask(torch.ones_like(x, dtype=torch.bool))
    _apply_mask(x, packed, 2.0)
    _apply_mask(x, packed, 2.0, x)
    a = x.new_zeros((64, 128))
    adapter = (x, a, packed.new_zeros(1024), a, 2.0)
    _join_gradients(a, [adapter] * 3)
    _join_gradients(None, [adapter] * 2)
    _join_gradients(None, [adapter])


def _join_gradients(head, adapters):
    """Sum an optional later reader and one to three ``(rank, A, packed, base, scale)`` in execution order."""
    tensors = [[aligned_rows(t) for t in adapter[:4]] for adapter in adapters]
    base = tensors[0][3]
    width = base.size(-1)
    args = [v for ts, adapter in zip(tensors, adapters, strict=True) for v in (*ts, adapter[4])]
    args += [None] * (15 - len(args))
    out = torch.empty_like(base)
    with torch.cuda.device(base.device):
        _join[(base.numel() // (64 * width), width // 128)](
            None if head is None else aligned_rows(head),
            *args,
            out,
            width,
            enable_fp_fusion=False,
            enable_reflect_ftz=False,
        )
    return out


def _require_saved(t, shape, device, dtype=torch.bfloat16):
    # Unpack hooks may preserve values without preserving the flat, aligned kernel layout.
    if t.shape != shape or t.device != device or t.dtype != dtype or t.layout != torch.strided:
        raise RuntimeError(
            f"LoRA saved tensor hooks must restore a strided {dtype} tensor of shape {shape} on {device}"
        )
    if t.stride() == (0,):
        raise RuntimeError("LoRA dropout discarded its mask, but no checkpoint replay restored it")
    if torch.is_grad_enabled() and t.requires_grad:
        # Use the same autograd edge even if an unpack hook changed strides.
        # A conditional clone can reorder bf16 additions in the second backward.
        return t.clone(memory_format=torch.contiguous_format)
    return aligned_rows(t)


class _PackedDropout(torch.autograd.Function):
    """Keep the gradient edge to x but return other storage: the dropped x, or the gate for down projections."""

    @staticmethod
    def forward(ctx, x, packed, p, value):
        ctx.save_for_backward(packed)
        ctx.scale = 1 / (1 - p)
        ctx.set_materialize_grads(False)
        return (x if value is None else value).detach()

    @staticmethod
    def backward(ctx, grad):
        if grad is None:  # The rank edge carries this adapter's gradient.
            return None, None, None, None
        (packed,) = ctx.saved_tensors
        packed = _require_saved(packed, (grad.numel() // 8,), grad.device, torch.uint8)
        if torch.is_grad_enabled():
            # PyTorch's differentiable dropout backward rounds the scaled mask first.
            shifts = torch.arange(8, dtype=torch.uint8, device=grad.device)
            mask = ((packed[:, None] >> shifts) & 1).view_as(grad)
            dx = grad * (mask.to(grad.dtype) * ctx.scale)
        else:
            dx = _apply_mask(aligned_rows(grad), packed, ctx.scale)
        return dx, None, None, None


class _Revalue(torch.autograd.Function):
    """Restore the dropped value without changing its gradient edge."""

    @staticmethod
    def forward(ctx, edge, storage):
        return storage.detach()

    @staticmethod
    def backward(ctx, grad):
        return grad, None


def _restore_dropout(x, mask, p, up=None):
    # CUDA native_dropout casts the keep probability to float before inversion.
    return _apply_mask(x, mask, 1 / c_float(1 - p).value, up)


def _checkpoint_discards():
    # Only the innermost hooks see a save. On its first pass a checkpoint keeps metadata, not the tensor.
    hooks = torch._C._autograd._top_saved_tensors_default_hooks(False)
    return (
        hooks is not None and hooks[0].__qualname__ == _FIRST_PASS_HOOK and hooks[0].__module__ == checkpoint.__name__
    )


def _draw_dropout(x, p):
    """Native dropout's output, and its mask at one bit per element."""
    discard = _checkpoint_discards()
    with torch.no_grad():
        if supports_fused_dropout(x, p):
            dropped, packed = fused_dropout(x, p, pack=not discard)
        else:
            dropped, mask = torch.native_dropout(x, p, True)
            packed = None if discard else _pack_mask(mask)
    if discard:
        # Replay is matched by shape, dtype and device. The zero stride marks a mask that was never kept.
        packed = torch.empty(1, dtype=torch.uint8, device=x.device).expand(x.numel() // 8)
    return dropped, packed


def lora_dropout(x, p):
    """Native dropout's output and gradient without keeping a byte mask."""
    dropped, packed = _draw_dropout(x, p)
    return _PackedDropout.apply(x, packed, p, dropped)


def shared_dropout_projection(x, weight, p, gate=None, up=None):
    dropped, packed = _draw_dropout(x, p)
    if gate is not None:
        # Share version counters without adding a second path to the expansions.
        gate, up = gate.detach(), up.detach()
    saved = _PackedDropout.apply(x, packed, p, gate)
    return DropoutProjection.apply(dropped, saved, packed, weight, p, up)


class DropoutProjection(torch.autograd.Function):
    """Apply LoRA A to a dropped input.

    With a mask, x holds the undropped input and backward rebuilds the dropped one. Without, x holds it already.
    A rank edge takes the rank gradient in place of x's full-width product.
    """

    @staticmethod
    def forward(ctx, dropped, x, mask, weight, p, up, rank=None):
        ctx.save_for_backward(x, mask, weight, up)
        ctx.width = dropped.size(-1)
        ctx.p = p
        ctx.native = rank is None
        return torch.nn.functional.linear(dropped, weight)

    @staticmethod
    def backward(ctx, grad):
        edge, mask, weight, up = ctx.saved_tensors
        x = _require_saved(edge, (*grad.shape[:-1], ctx.width), grad.device)
        if mask is not None:
            mask = _require_saved(mask, (x.numel() // 8,), grad.device, torch.uint8)
        weight = _require_saved(weight, (grad.size(-1), ctx.width), grad.device)
        if up is not None:
            up = _require_saved(up, x.shape, grad.device)
        # A higher-order graph adds gradients at the dropout output, before the mask. A later
        # backward through this node then needs x's edge too, even with grad mode off.
        ctx.native = ctx.native or torch.is_grad_enabled()
        dx = dw = None
        with torch.autocast("cuda", enabled=False):
            g = grad.reshape(-1, weight.size(0))
            if ctx.needs_input_grad[3]:
                dropped = x if mask is None else _restore_dropout(x, mask, ctx.p, up)
                if mask is not None and torch.is_grad_enabled():
                    # Join dInput before masking, scaling and bf16 rounding.
                    dropped = _Revalue.apply(edge, dropped)
                dw = g.T @ dropped.view(-1, weight.size(1))
                del dropped
            if ctx.native:
                dx = (g @ weight).view_as(x)
        return None, dx, None, dw, None, None, None if ctx.native else grad


class _SharedInput(torch.autograd.Function):
    """Give every reader of x its own gradient edge and add the gradients once in native order.

    The edges are one for reads after the adapters, then a base, a dropout and a rank edge per adapter.
    """

    @staticmethod
    def forward(ctx, x, scales, *saved):
        ctx.save_for_backward(*saved)
        ctx.scales, ctx.shape = scales, x.shape
        ctx.set_materialize_grads(False)
        n = len(scales)
        return *(x.detach() for _ in range(1 + 2 * n)), *(x[..., :64].detach() for _ in range(n))

    @staticmethod
    def backward(ctx, total, *grads):
        n = len(ctx.scales)
        saved = ctx.saved_tensors
        adapters, dropouts = [], []
        # The engine runs later forward nodes first, and an adapter reads x after its base does.
        for i in reversed(range(n)):
            base, dropped, rank = grads[i::n]
            packed = weight = None
            if rank is not None:
                if dropped is not None:
                    raise RuntimeError("LoRA input received both a rank and a full-width adapter gradient")
                packed = _require_saved(saved[i], (ctx.shape.numel() // 8,), rank.device, torch.uint8)
                weight = _require_saved(saved[n + i], (64, ctx.shape[-1]), rank.device)
            adapters.append((rank, weight, packed, base, ctx.scales[i]))
            dropouts.append(dropped)
        with torch.autocast("cuda", enabled=False):
            if all(rank is not None and base is not None for rank, _, _, base, _ in adapters):
                total = _join_gradients(total, adapters)
            else:
                for (rank, weight, packed, base, scale), dropped in zip(adapters, dropouts, strict=True):
                    if rank is not None:
                        dropped = _apply_mask((rank.reshape(-1, 64) @ weight).view(ctx.shape), packed, scale)
                    for grad in (dropped, base):
                        if grad is not None:
                            total = grad if total is None else total + grad
        return total, None, *(None for _ in saved)


def share_input(x, adapters, rebuild):
    """Split x into one gradient edge per reader, drawing each ``(A, p)`` dropout in reader order.

    Return the trailing edge and, per adapter, its base edge and ``DropoutProjection`` inputs.
    ``rebuild`` keeps x and the masks for backward instead of the dropped inputs.
    """
    n = len(adapters)
    draws = [_draw_dropout(x, p) for _, p in adapters]
    saved = (*(packed for _, packed in draws), *(weight.detach() for weight, _ in adapters))
    head, *edges = _SharedInput.apply(x, tuple(1 / (1 - p) for _, p in adapters), *saved)
    joined = []
    for i, ((weight, p), (dropped, packed)) in enumerate(zip(adapters, draws, strict=True)):
        base, edge, rank = edges[i::n]
        edge = _PackedDropout.apply(edge, packed, p, None if rebuild else dropped)
        joined.append((base, dropped, edge, packed if rebuild else None, weight, p, None, rank))
    return head, joined


class LoraProjection(torch.autograd.Function):
    """Add the scaled B projection on full, contiguous 64 × 128 output tiles."""

    @staticmethod
    def forward(ctx, base, hidden, weight, scale, replay=False):
        ctx.save_for_backward(hidden, weight)
        ctx.scale = scale
        if replay:
            # The intercepted base mm already carries the tuned output. Neither
            # backward needs the base value, only the original graph and saves.
            return base.detach()
        out = torch.empty_like(base)
        grid = (hidden.numel() // (64 * 64), weight.size(0) // 128)
        _project[grid](hidden, weight, base, out, weight.size(0), scale, enable_fp_fusion=False)
        return out

    @staticmethod
    def backward(ctx, grad):
        hidden, weight = ctx.saved_tensors
        hidden = _require_saved(hidden, (*grad.shape[:-1], 64), grad.device)
        weight = _require_saved(weight, (grad.size(-1), 64), grad.device)
        with torch.autocast("cuda", enabled=False):
            scaled = (grad * ctx.scale).reshape(-1, weight.size(0))
            dh = (scaled @ weight).view_as(hidden) if ctx.needs_input_grad[1] else None
            dw = scaled.T @ hidden.view(-1, 64) if ctx.needs_input_grad[2] else None
        return grad, dh, dw, None, None
