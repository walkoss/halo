"""Split-half rotation of bf16 heads with frozen, full-width position tables."""

import torch
import triton
import triton.language as tl


@triton.jit
def _rotate_heads(X, Y, token, col, c0, c1, s0, s1, HEADS: tl.constexpr):
    idx = (token.to(tl.int64) * HEADS + tl.arange(0, HEADS)[:, None]) * 128 + col[None, :]
    a = tl.load(X + idx)
    b = tl.load(X + idx + 64)
    tl.store(Y + idx, a * c0[None, :] - b * s0[None, :])
    tl.store(Y + idx + 64, b * c1[None, :] + a * s1[None, :])


@triton.jit(do_not_specialize=["positions"])
def _rotate(Q, K, C, S, YQ, YK, positions, QH: tl.constexpr, KH: tl.constexpr, BACKWARD: tl.constexpr):
    token = tl.program_id(0)
    col = tl.arange(0, 64)
    pos = (token % positions).to(tl.int64) * 128 + col
    c0, c1 = tl.load(C + pos), tl.load(C + pos + 64)
    s0, s1 = tl.load(S + pos), tl.load(S + pos + 64)
    # Transpose the rotation even when the two halves of the tables differ.
    if BACKWARD:
        s0, s1 = -s1, -s0
    _rotate_heads(Q, YQ, token, col, c0, c1, s0, s1, QH)
    _rotate_heads(K, YK, token, col, c0, c1, s0, s1, KH)


def _launch(q, k, cos, sin, backward):
    out = torch.empty_like(q), torch.empty_like(k)
    with torch.cuda.device(q.device):
        _rotate[(q.size(0) * q.size(1),)](
            q, k, cos, sin, *out, cos.numel() // 128, q.size(2), k.size(2), backward, enable_fp_fusion=False
        )
    return out


def _transpose_rotation(dy, cos, sin):
    if dy is None:
        return None
    a, b = (dy * sin.unsqueeze(2)).chunk(2, dim=-1)
    return dy * cos.unsqueeze(2) + torch.cat((b, -a), dim=-1)


class Rotary(torch.autograd.Function):
    """Rotate contiguous [batch, sequence, heads, 128] Q/K rows, rounding each product to bf16."""

    @staticmethod
    def forward(ctx, q, k, cos, sin):
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(cos, sin)
        return _launch(q, k, cos, sin, False)

    @staticmethod
    def backward(ctx, dq, dk):
        cos, sin = ctx.saved_tensors
        if dq is None or dk is None or torch.is_grad_enabled():
            return _transpose_rotation(dq, cos, sin), _transpose_rotation(dk, cos, sin), None, None
        grads = (
            g.clone(memory_format=torch.contiguous_format) if g.is_neg() or g.storage_offset() % 8 else g.contiguous()
            for g in (dq, dk)
        )
        return *_launch(*grads, cos, sin, True), None, None
