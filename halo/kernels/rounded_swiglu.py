"""Checkpoint a dense bf16 SwiGLU by rematerializing SiLU in its backward tile."""

import torch
import triton
import triton.language as tl
from triton.language.extra.libdevice import exp

_BLOCK = 512


@triton.jit
def _rounded_silu(x):
    denom = 1.0 + exp(-x)
    return tl.div_rn(x, denom).to(tl.bfloat16), denom


@triton.jit
def _swiglu(Gate, Up, Dy, Out, Dup, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(Gate + i).to(tl.float32)
    up = tl.load(Up + i)
    activated, denom = _rounded_silu(x)
    if Dy is None:
        out = activated * up
    else:
        dy = tl.load(Dy + i)
        tl.store(Dup + i, dy * activated)
        # CUDA silu_backward takes the bf16-rounded multiply gradient and contracts the inner add.
        grad = (dy * up).to(tl.bfloat16).to(tl.float32)
        one = tl.full((BLOCK,), 1.0, tl.float32)
        s = tl.div_rn(one, denom)
        out = grad * s * tl.fma(x, one - s, one)
    tl.store(Out + i, out)


class RoundedSwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate, up):
        ctx.save_for_backward(gate, up)
        out = torch.empty_like(gate)
        with torch.cuda.device(gate.device):
            _swiglu[(gate.numel() // _BLOCK,)](gate, up, None, out, None, _BLOCK)
        return out

    @staticmethod
    def backward(ctx, dy):
        gate, up = ctx.saved_tensors
        # Saved-tensor hooks may unpack a different layout. Higher derivatives need an autograd graph.
        if torch.is_grad_enabled():
            # Native SiLU has a separate differentiable backward. aten.silu_backward has no derivative.
            x = gate.view_as(gate)
            activated = torch.nn.functional.silu(x)
            dg = torch.autograd.grad(activated, x, dy * up, create_graph=True)[0] if x.requires_grad else None
            return dg, dy * activated
        if not supports_rounded_swiglu(gate, up):
            return torch.ops.aten.silu_backward(dy * up, gate), dy * torch.nn.functional.silu(gate)
        dy = dy.resolve_neg().contiguous()
        if dy.storage_offset() % 8:
            dy = dy.clone()
        dg, du = torch.empty_like(gate), torch.empty_like(up)
        with torch.cuda.device(gate.device):
            _swiglu[(gate.numel() // _BLOCK,)](gate, up, dy, dg, du, _BLOCK)
        return dg, du


def supports_rounded_swiglu(gate, up):
    return (
        type(gate) is type(up) is torch.Tensor
        and gate.is_cuda
        and gate.device == up.device
        and gate.shape == up.shape
        and gate.numel() > 0
        and gate.numel() % _BLOCK == 0
        and all(
            t.dtype == torch.bfloat16 and t.is_contiguous() and not t.is_neg() and t.storage_offset() % 8 == 0
            for t in (gate, up)
        )
    )


def warm_rounded_swiglu(device: torch.device) -> None:
    """Compile both directions independently of the batch and intermediate width."""
    with torch.inference_mode(False), torch.enable_grad():
        x = torch.zeros(_BLOCK, device=device, dtype=torch.bfloat16, requires_grad=True)
        RoundedSwiGLU.apply(x, x.detach()).backward(x.detach())
