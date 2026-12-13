"""Muse Glimmer's frozen text norms, residual sums and rotary embeddings against Transformers autograd."""

from functools import partial
from unittest.mock import patch

import torch
from torch.utils.checkpoint import checkpoint
from transformers.models.muse_glimmer import modeling_muse_glimmer
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerTextConfig
from transformers.models.muse_glimmer.modeling_muse_glimmer import (
    MuseGlimmerTextAttention,
    MuseGlimmerTextCenteredRMSNorm,
    MuseGlimmerTextDecoderLayer,
)

from halo.kernels import centered_rms_norm
from halo.kernels.rotary import Rotary
from halo.models.centered_rms_norm import (
    _add_norm,
    apply_centered_rms_norm,
    fuse_residual_norms,
    fuses_residuals,
)
from tests.common.harness import gpu_test_main, record_check


def _strided(t):
    return torch.stack((t, t), dim=-1)[..., 1]


def _saved_norm(norm, stock, x):
    x.requires_grad_()
    dy = torch.randn_like(x)
    with torch.autograd.graph.saved_tensors_hooks(torch.Tensor.detach, _strided):
        out = norm(x)
    torch.testing.assert_close(torch.autograd.grad(out, x, dy), torch.autograd.grad(stock(x), x, dy), rtol=0, atol=0)

    def curvature(fn):
        (dx,) = torch.autograd.grad(fn(x), x, dy, create_graph=True)
        return torch.autograd.grad(dx, x, dy)

    torch.testing.assert_close(curvature(norm), curvature(stock), rtol=0, atol=0)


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
        torch.testing.assert_close(got, want, rtol=0, atol=0)
        if fused:
            assert torch.equal(got.view(torch.int16), want.view(torch.int16))
    if fused:
        assert actual.stride() == expected.stride()
    for tensor, original in zip(tensors, saved, strict=True):
        torch.testing.assert_close(tensor, original, rtol=0, atol=0)


def _compare_rotary(device, stock, batches, trainable):
    q, k = [torch.randn(2, 17, h, 128, device=device, dtype=torch.bfloat16).transpose(1, 2) for h in (32, 2)]
    cos, sin = torch.randn(2, batches, 17, 128, device=device, dtype=q.dtype).unbind()
    inputs = (q, k, cos, sin) if trainable else (q, k)
    for x in inputs:
        x.requires_grad_()
    dq = torch.randn_like(q)
    if batches == 1:
        sliced = dq.new_empty(dq.numel() + 1)[1:].view(2, 17, 32, 128).transpose(1, 2)
        dq = torch._neg_view(sliced.copy_(dq))
    dy = dq, torch.randn_like(k).contiguous()
    expected = stock(q, k, cos, sin)
    reference = torch.autograd.grad(expected, inputs, dy)
    actual = modeling_muse_glimmer.apply_rotary_pos_emb(q, k, cos, sin)
    for got, want in zip(actual, expected, strict=True):
        assert (type(got.grad_fn) is type(want.grad_fn)) == trainable
        torch.testing.assert_close(got, want, rtol=0, atol=0, check_stride=True)
    if not trainable:
        with torch.autograd.graph.saved_tensors_hooks(torch.Tensor.detach, _strided):
            restored = modeling_muse_glimmer.apply_rotary_pos_emb(q, k, cos, sin)
        torch.testing.assert_close(torch.autograd.grad(restored, inputs, dy), reference, rtol=0, atol=0)
        for i in range(2):
            grads = torch.autograd.grad(actual[i], inputs, dy[i], retain_graph=True, allow_unused=True)
            assert grads[1 - i] is None
            torch.testing.assert_close(grads[i], reference[i], rtol=0, atol=0)
        vectors = tuple(t.detach().requires_grad_() for t in dy)
        first = torch.autograd.grad(actual, inputs, vectors, create_graph=True)
        torch.testing.assert_close(torch.autograd.grad(first, vectors, inputs), expected, rtol=0, atol=0)
        frozen, live = modeling_muse_glimmer.apply_rotary_pos_emb(q.detach(), k, cos, sin)
        assert not frozen.requires_grad and live.requires_grad
    torch.testing.assert_close(torch.autograd.grad(actual, inputs, dy), reference, rtol=0, atol=0)


def _assert_bits(actual, expected):
    for got, want in zip(actual, expected, strict=True):
        assert torch.equal(got.view(torch.int16), want.view(torch.int16))


def _residual(norm, stock, rows):
    width = norm.weight.numel()
    residual, x = torch.randn(2, 1, rows, width, device=norm.weight.device, dtype=torch.bfloat16).unbind()
    dy = torch.randn_like(x)
    # Large strips that cancel, and a gradient parallel to its row, expose a changed reduction order.
    x[:, ::4, ::3] *= 256
    dy[:, ::4] = x[:, ::4]
    dy[:, ::4, 1::2].neg_()
    residual[:, 1::4] *= 2**-9
    inputs = residual.requires_grad_(), x.requires_grad_()

    def fused():
        return _add_norm(residual, norm, x)

    def native():
        return residual + stock(x)

    expected = native()
    grads = torch.autograd.grad(expected, inputs, dy)
    with patch.object(centered_rms_norm._norm, "run", wraps=centered_rms_norm._norm.run) as launch:
        actual = fused()
        assert launch.call_count == 1
        first = torch.autograd.grad(actual, inputs, dy, retain_graph=True)
        assert launch.call_count == 2
    _assert_bits((actual, *first, *torch.autograd.grad(actual, inputs, dy)), (expected, *grads, *grads))
    for i, t in enumerate(inputs):
        _assert_bits(torch.autograd.grad(fused(), t, dy), grads[i : i + 1])
    with torch.autograd.graph.saved_tensors_hooks(torch.Tensor.detach, _strided):
        restored = fused()
    _assert_bits(torch.autograd.grad(restored, inputs, dy), grads)

    def curvature(fn):
        first = torch.autograd.grad(fn(), inputs, dy, create_graph=True)
        return torch.autograd.grad(first[1], x, dy)

    with torch.autograd.set_multithreading_enabled(False):
        torch.testing.assert_close(curvature(fused), curvature(native), rtol=0, atol=0)
    # A residual the kernel cannot read keeps the eager sum.
    strided = _strided(residual.detach())
    _assert_bits((_add_norm(strided, norm, x),), (strided + stock(x),))


def _layer(device, stock):
    config = MuseGlimmerTextConfig(
        hidden_size=384, intermediate_size=512, head_dim=64, num_attention_heads=2, num_key_value_heads=1
    )
    config._attn_implementation = "eager"
    layer = MuseGlimmerTextDecoderLayer(config, layer_idx=0).to(device, torch.bfloat16).train()
    apply_centered_rms_norm(layer)
    assert MuseGlimmerTextDecoderLayer.forward is stock  # Norms alone leave the layer forward in place.
    fuse_residual_norms(layer)
    assert fuses_residuals(MuseGlimmerTextDecoderLayer.forward)
    norms = [m for m in layer.modules() if type(m) is MuseGlimmerTextCenteredRMSNorm]
    for norm in norms:
        norm.weight.requires_grad_(False).uniform_(-0.5, 0.5)
    layer.gradient_checkpointing = True
    layer._gradient_checkpointing_func = partial(checkpoint, use_reentrant=False)
    x = torch.randn(2, 17, 384, device=device, dtype=torch.bfloat16, requires_grad=True)
    table = torch.randn(1, 17, 64, device=device, dtype=torch.bfloat16)
    dy = torch.randn_like(x)
    params = (x, *(p for p in layer.parameters() if p.requires_grad))

    def evaluate(launches):
        with patch.object(centered_rms_norm._norm, "run", wraps=centered_rms_norm._norm.run) as launch:
            out = layer(x, position_embeddings=(table.cos(), table.sin()))
            grads = torch.autograd.grad(out, params, dy)
        forwards = sum(call.args[2] is None for call in launch.call_args_list)
        assert (forwards, launch.call_count - forwards) == (launches, 4)
        return out, *grads

    with patch.object(MuseGlimmerTextDecoderLayer, "forward", stock):
        expected = evaluate(8)
    # Replay stops at the last norm's save, so its kernel runs once.
    _assert_bits(evaluate(7), expected)
    # Hooks and custom forwards still see the norm's own output. A hook also sees it on replay.
    for norm in (layer.post_attention_layernorm, layer.post_feedforward_layernorm):
        with norm.register_forward_hook(lambda _, args, out: out * 2):
            actual = evaluate(8 if norm is norms[-1] else 7)
            with patch.object(MuseGlimmerTextDecoderLayer, "forward", stock):
                _assert_bits(actual, evaluate(8))
        forward = norm.forward
        with patch.object(norm, "forward", lambda y, forward=forward: forward(y) * 2):
            actual = evaluate(8 if norm is norms[-1] else 7)
            with patch.object(MuseGlimmerTextDecoderLayer, "forward", stock):
                _assert_bits(actual, evaluate(8))


@gpu_test_main(exact_world_size=1, partial_state=False, prefix="muse_centered_rms_norm")
def run(ctx):
    torch.manual_seed(42)
    checks = {}
    stock_layer = MuseGlimmerTextDecoderLayer.forward
    for width in (128, 384, 6656):
        norm = MuseGlimmerTextCenteredRMSNorm(width, eps=1e-4).to(ctx.device, torch.bfloat16)
        with torch.no_grad():
            norm.weight.uniform_(-1.5, 1.5)
        stock = norm.forward
        apply_centered_rms_norm(norm)
        compare = partial(_compare, norm, stock)
        x = torch.randn(2, 17, width, device=ctx.device, dtype=torch.bfloat16)
        record_check(checks, f"{width}_trainable", partial(compare, x, fused=False))
        norm.requires_grad_(False)
        record_check(checks, f"{width}_saved", partial(_saved_norm, norm, stock, x.detach()))
        record_check(checks, f"{width}_frozen", partial(compare, x, fused=True))
        # At small magnitudes the configured epsilon materially affects both passes.
        short = x.detach()[:1, :16] * 0.01
        record_check(checks, f"{width}_small", partial(compare, short, fused=True))
        record_check(checks, f"{width}_one_row", partial(compare, short[:, :1], fused=width == 128))
        record_check(checks, f"{width}_neg_view", partial(compare, torch._neg_view(x.detach()), fused=False))
        record_check(checks, f"{width}_strided", partial(compare, x.detach().transpose(0, 1), fused=False))
        record_check(checks, f"{width}_fp32_input", partial(compare, x.detach().float(), fused=False))
        norm.float()
        record_check(checks, f"{width}_fp32_weight", partial(compare, x, fused=False))
    config = MuseGlimmerTextConfig(hidden_size=128, head_dim=128, num_attention_heads=32, num_key_value_heads=2)
    attn = MuseGlimmerTextAttention(config, layer_idx=0).to(ctx.device, torch.bfloat16)
    norm = attn.qk_norm
    compare = partial(_compare, norm, norm.forward)
    rotary = partial(_compare_rotary, ctx.device, modeling_muse_glimmer.apply_rotary_pos_emb)
    apply_centered_rms_norm(attn)
    record_check(checks, "rotary_broadcast", partial(rotary, 1, False))
    record_check(checks, "rotary_batched", partial(rotary, 2, False))
    record_check(checks, "rotary_trainable", partial(rotary, 2, True))
    config._attn_implementation = "eager"
    x = torch.randn(2, 17, 128, device=ctx.device, dtype=torch.bfloat16)
    with patch.object(Rotary, "apply", wraps=Rotary.apply) as rotate:
        attn(x, position_embeddings=(x.cos(), x.sin()))
        rotate.assert_called_once()
    for heads in (32, 2):
        rows = torch.randn(2, 257, heads, 128, device=ctx.device, dtype=torch.bfloat16)
        x = rows.transpose(1, 2)
        dy = torch.randn_like(x)
        record_check(checks, f"{heads}_heads", partial(compare, x, fused=True, dy=dy))
        record_check(checks, f"{heads}_heads_dense_grad", partial(compare, x, fused=True, dy=dy.contiguous()))
        record_check(checks, f"{heads}_heads_cp", partial(compare, rows, fused=True))
        record_check(checks, f"{heads}_heads_sliced", partial(compare, x.detach()[:, :, ::2], fused=False))
    # A partial head tile and near-cancelling gradients expose fp32 reduction-order differences.
    x = torch.randn(1, 65535, 1, 128, device=ctx.device, dtype=torch.bfloat16)
    dy = torch.randn_like(x)
    dy[:, ::2] = x[:, ::2]
    record_check(checks, "odd_heads", partial(compare, x, fused=True, dy=dy))
    # 4096 and 4224 sit on both sides of the two-warp layout.
    for width in (128, 384, 4096, 4224, 6656):
        norm = MuseGlimmerTextCenteredRMSNorm(width, eps=1e-4).to(ctx.device, torch.bfloat16).requires_grad_(False)
        norm.weight.uniform_(-1.5, 1.5)
        stock = norm.forward
        apply_centered_rms_norm(norm)
        for rows in (17, 1025):
            record_check(checks, f"{width}_residual_{rows}", partial(_residual, norm, stock, rows))
    record_check(checks, "decoder_layer", partial(_layer, ctx.device, stock_layer))
    return {"checks": checks}


if __name__ == "__main__":
    run()
