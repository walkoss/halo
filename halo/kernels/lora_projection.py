"""Rank-64 bf16 LoRA output projection with PEFT's two intermediate roundings."""

import torch
import triton
import triton.language as tl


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
        with torch.autocast("cuda", enabled=False):
            scaled = (grad * ctx.scale).reshape(-1, weight.size(0))
            dh = (scaled @ weight).view_as(hidden) if ctx.needs_input_grad[1] else None
            dw = scaled.T @ hidden.view(-1, 64) if ctx.needs_input_grad[2] else None
        return grad, dh, dw, None, None
