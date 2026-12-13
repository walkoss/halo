"""Row-wise RMS normalization with an optional frozen centered scale and fp32 intermediates."""

import torch
import triton
import triton.language as tl

from halo.kernels.layout import aligned_rows


@triton.jit
def _row_sum(v, BLOCK: tl.constexpr, ROWS: tl.constexpr):
    # ATen's vectorized fp32 reduction assigns four consecutive values per lane.
    # Keep its 128 accumulators independent until every strip has been added.
    axis: tl.constexpr = 0 if ROWS == 1 else 1
    strips: tl.constexpr = (BLOCK // 128, 128) if ROWS == 1 else (ROWS, BLOCK // 128, 128)
    pairs: tl.constexpr = (64, 2) if ROWS == 1 else (ROWS, 64, 2)
    lanes: tl.constexpr = (32, 2) if ROWS == 1 else (ROWS, 32, 2)
    acc = tl.sum(tl.reshape(v, strips), axis)
    even, odd = tl.split(tl.reshape(acc, pairs))
    a, c = tl.split(tl.reshape(even, lanes))
    b, d = tl.split(tl.reshape(odd, lanes))
    return tl.sum(((a + b) + c) + d, axis)


@triton.jit(do_not_specialize=["n_rows"])
def _norm(X, W, DY, Residual, Out, Moment, eps, n_rows, N: tl.constexpr, BLOCK: tl.constexpr, ROWS: tl.constexpr):
    col = tl.arange(0, BLOCK)
    if ROWS == 1:
        # 128 accumulators either way, so strip sums stay local and sequential. Two lanes per thread
        # on two warps pair the loads of wide rows and fit more rows per SM.
        col = tl.max_contiguous(col, 2 if BLOCK > 4096 else 1)
        row = tl.program_id(0)
        idx = row.to(tl.int64) * N + col
        mask = col < N
        valid = None
    else:
        row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
        idx = row[:, None].to(tl.int64) * N + col[None, :]
        valid = row < n_rows
        mask = valid[:, None]
    x = tl.load(X + idx, mask, other=0).to(tl.float32)
    mean = _row_sum(x * x, BLOCK, ROWS) * (1.0 / N) + eps
    inv = tl.rsqrt(mean)
    factor = inv if ROWS == 1 else inv[:, None]
    scale = 1.0 if W is None else 1.0 + tl.load(W + col, col < N, other=0).to(tl.float32)
    if DY is None:
        if W is None:
            tl.store(Moment + row, mean, valid)
        out = (x * factor) * scale
        if Residual is not None:
            # The eager sum reads the norm's bf16 output.
            out = out.to(tl.bfloat16) + tl.load(Residual + idx, mask, other=0)
    else:
        grad = tl.load(DY + idx, mask, other=0).to(tl.float32) * scale
        dot = _row_sum(grad * x, BLOCK, ROWS)
        # CUDA pow(-0.5) dispatches to rsqrt, but its derivative uses pow(-1.5), not inv cubed.
        if W is None:
            dmean = dot * (-0.5 * tl.load(Moment + row, valid, other=None if ROWS == 1 else 0))
        else:
            dmean = -0.5 * dot * (inv * inv * inv)
        if ROWS != 1:
            dmean = dmean[:, None]
        out = grad * factor + (dmean * (1.0 / N)) * (2.0 * x)
    tl.store(Out + idx, out, mask)


def _launch(x, weight, eps, moment, dy=None, residual=None):
    n = x.shape[-1]
    n_rows = x.numel() // n
    rows = 4 if n == 128 else 1  # One warp per head, four contiguous values per lane.
    out = torch.empty_like(x, memory_format=torch.contiguous_format)
    with torch.cuda.device(x.device):
        _norm[(triton.cdiv(n_rows, rows),)](
            x,
            weight,
            dy,
            residual,
            out,
            moment,
            eps,
            None if rows == 1 else n_rows,
            n,
            triton.next_power_of_2(n),
            rows,
            num_warps=2 if n > 4096 else 4,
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
        if torch.is_grad_enabled():
            source = x.view_as(x)
            rows = source.float()
            moment = rows.square().mean(-1, keepdim=True) + ctx.eps
            value = rows * (moment.pow(-0.5) if weight is None else moment.rsqrt())
            if weight is not None:
                value = value * (1.0 + weight.float())
            return torch.autograd.grad(value.to(x.dtype), source, dy, create_graph=True)[0], None, None
        scale = None if weight is None else aligned_rows(weight)
        power = None if mean is None else aligned_rows(mean).pow(-1.5)
        return _launch(aligned_rows(x), scale, ctx.eps, power, aligned_rows(dy)), None, None


class _DeferredNorm(_CenteredRMSNorm):
    """Own the norm's gradient and leave its value to the sum. Checkpoint replay can stop at this save, before a launch."""

    @staticmethod
    def forward(ctx, x, weight, eps):
        ctx.save_for_backward(x, weight, None)
        ctx.eps = eps
        return x.detach()


class _ResidualSum(torch.autograd.Function):
    @staticmethod
    def forward(ctx, residual, x, weight, eps):
        return _launch(x, weight, eps, None, residual=residual)

    @staticmethod
    def backward(ctx, dy):
        return dy, dy, None, None


def centered_rms_norm(
    x: torch.Tensor, weight: torch.Tensor | None, eps: float, residual: torch.Tensor | None = None
) -> torch.Tensor:
    """Normalize aligned, contiguous bf16 CUDA rows and add an optional residual of the same layout to the rounded
    result. The weight receives no gradient."""
    if weight is not None and weight.requires_grad:
        raise ValueError("centered_rms_norm requires a frozen weight; use the stock norm for trainable weights.")
    if residual is None:
        return _CenteredRMSNorm.apply(x, weight, eps)
    return _ResidualSum.apply(residual, _DeferredNorm.apply(x, weight, eps), weight, eps)
