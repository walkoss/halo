"""Rounded CUDA softcap with independently releasable tanh tiles."""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from halo.kernels import selected_logprobs
from halo.kernels.layout import aligned_rows

_ROWS = 2048
_BLOCK = 1024
_warmed = set()


@triton.jit
def _scale(x, factor: tl.constexpr):
    return (x.to(tl.float32) * factor).to(tl.bfloat16)


@triton.jit(do_not_specialize=["n"])
def _cap(X, G, Out, n, SCALE: tl.constexpr, CAP: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B)
    x = tl.load(X + i, i < n, 0)
    if G is None:
        u = _scale(_scale(x, SCALE), 1.0 / CAP)
        t = libdevice.tanh(u.to(tl.float32)).to(tl.bfloat16)
        # The head projection becomes the public logits. Out keeps tanh for backward.
        tl.store(X + i, _scale(t, CAP), i < n)
        out = t
    else:
        dy = _scale(tl.load(G + i, i < n, 0), CAP)
        slope = tl.full((B,), 1, tl.bfloat16) - (x * x).to(tl.bfloat16)
        dt = (dy * slope.to(tl.bfloat16)).to(tl.bfloat16)
        out = _scale(_scale(dt, 1.0 / CAP), SCALE)
    tl.store(Out + i, out, i < n)


def _launch(x, dy, out, scale, cap):
    with torch.cuda.device(x.device):
        _cap[(triton.cdiv(x.numel(), _BLOCK),)](
            x, dy, out, x.numel(), scale, float(cap), _BLOCK, enable_fp_fusion=False, enable_reflect_ftz=False
        )


class _TiledSoftcap(torch.autograd.Function):
    @staticmethod
    def forward(ctx, raw, scale, cap, *edges):
        # ``edges`` view ``raw`` and carry one gradient per tile. Returning tanh preserves its edge for double backward.
        ctx.set_materialize_grads(False)
        tiles = [torch.empty_like(x) for x in edges]
        ctx.save_for_backward(*tiles)
        ctx.scale, ctx.cap = scale, cap
        for x, t in zip(edges, tiles, strict=True):
            _launch(x, None, t, scale, cap)
        return raw.detach(), *tiles

    @staticmethod
    def backward(ctx, dy, *dt):
        tiles = list(reversed(ctx.saved_tensors))
        # Only clears when retain_graph=False. Release each tile before allocating the next gradient.
        ctx.maybe_clear_saved_tensors()
        gradients = []
        parts = dy.reshape(-1, dy.size(-1)).split(_ROWS) if dy is not None else (None,) * len(tiles)
        for g, extra in zip(parts, dt, strict=True):
            t = tiles.pop()
            if g is None and extra is None:
                dx = None
            elif torch.is_grad_enabled() or extra is not None:
                v = g * ctx.cap if g is not None else extra
                if g is not None and extra is not None:
                    v = v + extra
                dx = torch.ops.aten.tanh_backward(v, t) / ctx.cap * ctx.scale
            else:
                if t.shape != g.shape or t.device != g.device or t.dtype != g.dtype:
                    raise RuntimeError("Saved softcap tile changed layout before backward.")
                dx = t.new_empty(t.shape)
                _launch(aligned_rows(t), aligned_rows(g), dx, ctx.scale, ctx.cap)
            gradients.append(dx)
            del t
        return None, None, None, *gradients


def tiled_softcap(raw, scale, cap):
    """Cap a fresh head projection in place, as nothing saves its value; keep the full native GEMM and split backward's
    contiguous gradient."""
    if type(raw) is not torch.Tensor or not raw.is_cuda or raw.dtype != torch.bfloat16 or not raw.is_contiguous():
        raise RuntimeError("Expected a contiguous CUDA bf16 head projection; unset HALO_MUSE_REPLAY.")
    edges = raw.view(-1, raw.size(-1)).split(_ROWS)
    logits, *tiles = _TiledSoftcap.apply(raw.detach(), scale, cap, *edges)
    return logits, tuple(tiles)


def uses_multiple_tiles(rows):
    """Only multiple tiles allow backward to release storage incrementally."""
    return rows > _ROWS


def tile_bytes(vocab):
    return 2 * _ROWS * vocab


def warmed_for(device, vocab, scale, cap):
    return (device, vocab, scale, cap) in _warmed


def warm_tiled_softcap(device, vocab, scale, cap):
    if not selected_logprobs.warmed_for(device, vocab) or warmed_for(device, vocab, scale, cap):
        return
    if type(scale) is not float or type(cap) not in (int, float) or cap <= 0 or vocab % 16 or vocab * _ROWS >= 2**31:
        return
    with torch.inference_mode(False), torch.enable_grad():
        # Every finite bf16 input, without advancing training RNG.
        x = torch.arange(-32768, 32768, device=device).short().view(torch.bfloat16).view(1, -1)
        x.masked_fill_(~x.isfinite(), 0).requires_grad_()
        expected = torch.tanh(x * scale / cap) * cap
        actual, _ = tiled_softcap(x.clone(), scale, cap)
        dy = torch.linspace(-3, 3, x.numel(), device=device).bfloat16().view_as(x)
        (dx,) = torch.autograd.grad(actual, x, dy)
        (native,) = torch.autograd.grad(expected, x, dy)
        if not torch.equal(actual.view(torch.int16), expected.view(torch.int16)) or not torch.equal(
            dx.view(torch.int16), native.view(torch.int16)
        ):
            raise RuntimeError("Rounded softcap differs from native CUDA; unset HALO_MUSE_REPLAY.")
        t = x.new_zeros((1, vocab))
        selected_logprobs.tiled_logprobs_backward((t,), t[:, :1].long(), t[:, :2].float(), t[:, :1].float(), cap)
    _warmed.add((device, vocab, scale, cap))
