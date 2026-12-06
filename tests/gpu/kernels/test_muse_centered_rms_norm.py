"""Muse Glimmer's frozen centered RMSNorm and eager fallbacks against Transformers autograd."""

from functools import partial

import torch
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerTextConfig
from transformers.models.muse_glimmer.modeling_muse_glimmer import (
    MuseGlimmerTextAttention,
    MuseGlimmerTextCenteredRMSNorm,
)

from halo.models.centered_rms_norm import apply_centered_rms_norm
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err


def _compare(norm, stock, x, *, fused, dy=None):
    x.requires_grad_()
    inputs = (x, *(p for p in norm.parameters() if p.requires_grad))
    if dy is None:
        dy = (
            torch.randn_like(x) if x.size(1) == 1 else torch.randn(*x.shape, 2, device=x.device, dtype=x.dtype)[..., 0]
        )
        if x.size(1) == 1:
            dy = torch._neg_view(dy)
    tensors = (x, *norm.parameters(), dy)
    saved = [t.detach().clone() for t in tensors]
    expected = stock(x)
    reference = torch.autograd.grad(expected, inputs, dy)
    actual = norm(x)
    assert (type(actual.grad_fn) is not type(expected.grad_fn)) == fused
    grads = torch.autograd.grad(actual, inputs, dy)
    for got, want in zip((actual, *grads), (expected, *reference), strict=True):
        if fused:
            # FP32 reduction order can straddle a bf16 midpoint, but not systematically round early.
            torch.testing.assert_close(got, want, rtol=torch.finfo(torch.bfloat16).eps, atol=2e-5)
            assert fro_rel_err(got.detach(), want.detach()) < 5e-4
        else:
            torch.testing.assert_close(got, want, rtol=0, atol=0)
    if fused:
        assert actual.stride() == expected.stride()
    for tensor, original in zip(tensors, saved, strict=True):
        torch.testing.assert_close(tensor, original, rtol=0, atol=0)


@gpu_test_main(exact_world_size=1, partial_state=False, prefix="muse_centered_rms_norm")
def run(ctx):
    torch.manual_seed(42)
    checks = {}
    for width in (128, 6656):
        norm = MuseGlimmerTextCenteredRMSNorm(width, eps=1e-4).to(ctx.device, torch.bfloat16)
        with torch.no_grad():
            norm.weight.uniform_(-1.5, 1.5)
        stock = norm.forward
        apply_centered_rms_norm(norm)
        compare = partial(_compare, norm, stock)
        x = torch.randn(2, 17, width, device=ctx.device, dtype=torch.bfloat16)
        record_check(checks, f"{width}_trainable", partial(compare, x, fused=False))
        norm.requires_grad_(False)
        record_check(checks, f"{width}_frozen", partial(compare, x, fused=True))
        # At small magnitudes the configured epsilon materially affects both passes.
        short = x.detach()[:1, :1] * 0.01
        record_check(checks, f"{width}_one_row", partial(compare, short, fused=True))
        record_check(checks, f"{width}_neg_view", partial(compare, torch._neg_view(x.detach()), fused=False))
        record_check(checks, f"{width}_strided", partial(compare, x.detach().transpose(0, 1), fused=False))
        record_check(checks, f"{width}_fp32_input", partial(compare, x.detach().float(), fused=False))
        norm.float()
        record_check(checks, f"{width}_fp32_weight", partial(compare, x, fused=False))
    config = MuseGlimmerTextConfig(hidden_size=128, head_dim=128, num_attention_heads=32, num_key_value_heads=2)
    attn = MuseGlimmerTextAttention(config, layer_idx=0).to(ctx.device, torch.bfloat16)
    norm = attn.qk_norm
    compare = partial(_compare, norm, norm.forward)
    apply_centered_rms_norm(attn)
    for heads in (32, 2):
        rows = torch.randn(2, 17, heads, 128, device=ctx.device, dtype=torch.bfloat16)
        x = rows.transpose(1, 2)
        dy = torch.randn_like(x)
        record_check(checks, f"{heads}_heads", partial(compare, x, fused=True, dy=dy))
        record_check(checks, f"{heads}_heads_dense_grad", partial(compare, x, fused=True, dy=dy.contiguous()))
        record_check(checks, f"{heads}_heads_cp", partial(compare, rows, fused=True))
        record_check(checks, f"{heads}_heads_sliced", partial(compare, x.detach()[:, :, ::2], fused=False))
    return {"checks": checks}


if __name__ == "__main__":
    run()
