"""Split-half rotation of bf16 heads with frozen, full-width position tables."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["positions"])
def _rotate(X, C, S, Y, positions, HEADS: tl.constexpr, BACKWARD: tl.constexpr):
    token = tl.program_id(0)
    col = tl.arange(0, 64)
    pos = (token % positions).to(tl.int64) * 128 + col
    idx = (token.to(tl.int64) * HEADS + tl.arange(0, HEADS)[:, None]) * 128 + col[None, :]
    a = tl.load(X + idx)
    b = tl.load(X + idx + 64)
    c0, c1 = tl.load(C + pos), tl.load(C + pos + 64)
    s0, s1 = tl.load(S + pos), tl.load(S + pos + 64)
    # Transpose the rotation even when the two halves of the tables differ.
    if BACKWARD:
        s0, s1 = -s1, -s0
    tl.store(Y + idx, a * c0[None, :] - b * s0[None, :])
    tl.store(Y + idx + 64, b * c1[None, :] + a * s1[None, :])


def _launch(x, cos, sin, backward):
    batch, seq, heads, _ = x.shape
    out = torch.empty_like(x)
    with torch.cuda.device(x.device):
        _rotate[(batch * seq,)](
            x,
            cos,
            sin,
            out,
            cos.size(0) * seq,
            heads,
            backward,
            num_warps=4 if heads > 4 else 1,
            enable_fp_fusion=False,
        )
    return out


class Rotary(torch.autograd.Function):
    """Rotate contiguous [batch, sequence, heads, 128] rows, rounding each product to bf16."""

    @staticmethod
    def forward(ctx, x, cos, sin):
        ctx.save_for_backward(cos, sin)
        return _launch(x, cos, sin, False)

    @staticmethod
    def backward(ctx, dy):
        dy = dy.resolve_neg().contiguous()
        if dy.storage_offset() % 8:
            dy = dy.clone()
        return _launch(dy, *ctx.saved_tensors, True), None, None
