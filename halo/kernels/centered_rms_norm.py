"""Row-wise RMS normalization with an optional frozen centered scale and fp32 intermediates."""

import torch
import triton
import triton.language as tl


@triton.jit
def _row_sum(v, BLOCK: tl.constexpr):
    # ATen's vectorized fp32 reduction assigns four consecutive values per lane.
    # Keep its 128 accumulators independent until every strip has been added.
    acc = tl.sum(tl.reshape(v, (BLOCK // 128, 128)), 0)
    even, odd = tl.split(tl.reshape(acc, (64, 2)))
    a, c = tl.split(tl.reshape(even, (32, 2)))
    b, d = tl.split(tl.reshape(odd, (32, 2)))
    return tl.sum(((a + b) + c) + d, 0)


@triton.jit
def _norm(X, W, DY, Out, Moment, eps, N: tl.constexpr, BLOCK: tl.constexpr):
    col = tl.arange(0, BLOCK)
    if N > 128:
        # One accumulator per thread, so the strip reduction is local and sequential.
        col = tl.max_contiguous(col, 1)
    idx = tl.program_id(0).to(tl.int64) * N + col
    x = tl.load(X + idx, col < N, other=0).to(tl.float32)
    scale = 1.0 if W is None else 1.0 + tl.load(W + col, col < N, other=0).to(tl.float32)
    mean = _row_sum(x * x, BLOCK) * (1.0 / N) + eps
    inv = tl.rsqrt(mean)
    if DY is None:
        if W is None:
            tl.store(Moment + tl.program_id(0), mean)
        out = (x * inv) * scale
    else:
        grad = tl.load(DY + idx, col < N, other=0).to(tl.float32) * scale
        dot = _row_sum(grad * x, BLOCK)
        # CUDA pow(-0.5) dispatches to rsqrt, but its derivative uses pow(-1.5), not inv cubed.
        dmean = dot * (-0.5 * tl.load(Moment + tl.program_id(0))) if W is None else -0.5 * dot * (inv * inv * inv)
        out = grad * inv + (dmean * (1.0 / N)) * (2.0 * x)
    tl.store(Out + idx, out, col < N)


def _launch(x, weight, eps, moment, dy=None):
    n = x.shape[-1]
    out = torch.empty_like(x, memory_format=torch.contiguous_format)
    with torch.cuda.device(x.device):
        _norm[(x.numel() // n,)](
            x,
            weight,
            dy,
            out,
            moment,
            eps,
            n,
            triton.next_power_of_2(n),
            num_warps=1 if n == 128 else 4,
            enable_fp_fusion=False,
        )
    return out


class _CenteredRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps):
        mean = x.new_empty(x.shape[:-1], dtype=torch.float32) if weight is None else None
        ctx.save_for_backward(x, weight, mean)
        ctx.eps = eps
        return _launch(x, weight, eps, mean)

    @staticmethod
    def backward(ctx, dy):
        x, weight, mean = ctx.saved_tensors
        dy = dy.resolve_neg().contiguous()
        if dy.storage_offset() % 8:
            dy = dy.clone()
        power = None if mean is None else mean.pow(-1.5)
        return _launch(x, weight, ctx.eps, power, dy), None, None


def centered_rms_norm(x: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    """Normalize aligned, contiguous bf16 CUDA rows; only the input receives a gradient."""
    if weight is not None and weight.requires_grad:
        raise ValueError("centered_rms_norm requires a frozen weight; use the stock norm for trainable weights.")
    return _CenteredRMSNorm.apply(x, weight, eps)
