"""Row-wise centered RMS normalization with a frozen scale and fp32 intermediates."""

import torch
import triton
import triton.language as tl


@triton.jit
def _norm(X, W, DY, Out, eps, N: tl.constexpr, BLOCK: tl.constexpr):
    col = tl.arange(0, BLOCK)
    idx = tl.program_id(0).to(tl.int64) * N + col
    x = tl.load(X + idx, col < N, other=0).to(tl.float32)
    scale = 1.0 + tl.load(W + col, col < N, other=0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, 0) * (1.0 / N) + eps)
    if DY is None:
        out = (x * inv) * scale
    else:
        grad = tl.load(DY + idx, col < N, other=0).to(tl.float32) * scale
        # Keep the order of autograd's rsqrt, mean and square derivatives.
        dmean = (-0.5 * tl.sum(grad * x, 0)) * (inv * inv * inv)
        out = grad * inv + (dmean * (1.0 / N)) * (2.0 * x)
    tl.store(Out + idx, out, col < N)


def _launch(x, weight, eps, dy=None):
    n = weight.numel()
    out = torch.empty_like(x)
    with torch.cuda.device(x.device):
        _norm[(x.numel() // n,)](x, weight, dy, out, eps, n, triton.next_power_of_2(n), enable_fp_fusion=False)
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


def centered_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Normalize aligned, contiguous bf16 CUDA rows; only the input receives a gradient."""
    if weight.requires_grad:
        raise ValueError("centered_rms_norm requires a frozen weight; use the stock norm for trainable weights.")
    return _CenteredRMSNorm.apply(x, weight, eps)
