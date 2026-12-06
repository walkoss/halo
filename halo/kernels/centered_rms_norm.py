"""Row-wise RMS normalization with an optional frozen centered scale and fp32 intermediates."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _norm(X, W, DY, Out, eps, N: tl.constexpr, BLOCK: tl.constexpr):
    col = tl.arange(0, BLOCK)
    idx = tl.program_id(0).to(tl.int64) * N + col
    x = tl.load(X + idx, col < N, other=0).to(tl.float32)
    scale = 1.0 if W is None else 1.0 + tl.load(W + col, col < N, other=0).to(tl.float32)
    mean = tl.sum(x * x, 0) * (1.0 / N) + eps
    inv = tl.rsqrt(mean)
    if DY is None:
        out = (x * inv) * scale
    else:
        grad = tl.load(DY + idx, col < N, other=0).to(tl.float32) * scale
        dot = tl.sum(grad * x, 0)
        # CUDA pow(-0.5) dispatches to rsqrt, but its derivative uses pow(-1.5), not inv cubed.
        dmean = dot * (-0.5 * libdevice.pow(mean, -1.5)) if W is None else -0.5 * dot * (inv * inv * inv)
        out = grad * inv + (dmean * (1.0 / N)) * (2.0 * x)
    tl.store(Out + idx, out, col < N)


def _launch(x, weight, eps, dy=None):
    n = x.shape[-1]
    out = torch.empty_like(x)
    with torch.cuda.device(x.device):
        _norm[(x.numel() // n,)](
            x,
            weight,
            dy,
            out,
            eps,
            n,
            triton.next_power_of_2(n),
            num_warps=1 if weight is None else 4,
            enable_fp_fusion=False,
        )
    return out


class _CenteredRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps):
        ctx.save_for_backward(x, weight)
        ctx.eps = eps
        return _launch(x, weight, eps)

    @staticmethod
    def backward(ctx, dy):
        x, weight = ctx.saved_tensors
        dy = dy.resolve_neg().contiguous()
        if dy.storage_offset() % 8:
            dy = dy.clone()
        return _launch(x, weight, ctx.eps, dy), None, None


def centered_rms_norm(x: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    """Normalize aligned, contiguous bf16 CUDA rows; only the input receives a gradient."""
    if weight is not None and weight.requires_grad:
        raise ValueError("centered_rms_norm requires a frozen weight; use the stock norm for trainable weights.")
    return _CenteredRMSNorm.apply(x, weight, eps)
