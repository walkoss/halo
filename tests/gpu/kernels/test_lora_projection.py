"""Compare rank-64 LoRA fusion with PEFT, including dropout RNG and checkpoint replay."""

from functools import partial
from types import MethodType
from unittest.mock import patch

import torch
from peft import LoraConfig, get_peft_model
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.checkpoint import checkpoint

from halo.kernels import native_dropout
from halo.kernels.lora_projection import (
    LoraProjection,
    _apply_mask,
    _pack_mask,
    _restore_dropout,
    lora_dropout,
    shared_dropout_projection,
)
from halo.models import mlp_checkpoint
from halo.models.lora_projection import install_lora_projection
from tests.common.harness import gpu_test_main, record_check


def _compare(layer, stock, x, fused):
    params = (x, *(p for p in layer.parameters() if p.requires_grad))
    dy = torch.randn(*x.shape[:-1], layer.out_features, device=x.device, dtype=x.dtype)
    initial = torch.cuda.get_rng_state()
    expected = checkpoint(stock, x, use_reentrant=False)
    reference = torch.autograd.grad(expected, params, dy)
    final = torch.cuda.get_rng_state()
    torch.cuda.set_rng_state(initial)
    actual = checkpoint(layer, x, use_reentrant=False)
    assert (type(actual.grad_fn) is not type(expected.grad_fn)) == fused
    grads = torch.autograd.grad(actual, params, dy)
    assert torch.equal(final, torch.cuda.get_rng_state())
    for got, want in zip((actual, *grads), (expected, *reference), strict=True):
        torch.testing.assert_close(got, want, atol=0, rtol=0)


def _mask_gradients(x, weight):
    patterns = torch.arange(256, device=x.device)
    lanes = (patterns[:, None] >> torch.arange(8, device=x.device)) & 1
    mask = lanes.bool().flatten()
    assert torch.equal(_pack_mask(mask), patterns.byte())
    assert torch.equal(_pack_mask(mask.repeat(3)), patterns.byte().repeat(3))
    bits = torch.arange(65536, device=x.device).short().view(torch.bfloat16)
    bits = torch.where(bits.isfinite(), bits, 0.0)
    # The second probability puts the CUDA forward scale on a bf16 rounding tie,
    # whereas the native gradient scale lies just below it.
    for p in (0.05, 0.011582952964919402, 0.37, 0.91):
        dropped, mask = torch.native_dropout(bits, p, True)
        packed = _pack_mask(mask)
        assert packed.dtype == torch.uint8 and packed.numel() * 8 == mask.numel()
        restored = _restore_dropout(bits, packed, p)
        assert torch.equal(dropped.view(torch.int16), restored.view(torch.int16))
        up = torch.full_like(bits, -0.7734375)
        gated = mlp_checkpoint.RoundedSwiGLU.apply(bits, up)
        dropped_gate, gate_mask = torch.native_dropout(gated, p, True)
        restored_gate = _restore_dropout(bits, _pack_mask(gate_mask), p, up)
        assert torch.equal(dropped_gate.view(torch.int16), restored_gate.view(torch.int16))
        scale = 1 / (1 - p)
        dx = torch.ops.aten.native_dropout_backward(bits, mask, scale)
        assert torch.equal(dx.view(torch.int16), _apply_mask(bits, packed, scale).view(torch.int16))
        initial = torch.cuda.get_rng_state()

        def derivatives(y):
            first = torch.autograd.grad(y.square().sum(), (x, weight), create_graph=True)
            second = torch.autograd.grad(sum(t.sum() for t in first), (x, weight))
            return y, *first, *second

        expected = derivatives(nn.functional.linear(nn.functional.dropout(x, p), weight))
        final = torch.cuda.get_rng_state()
        torch.cuda.set_rng_state(initial)
        out = shared_dropout_projection(x, weight, p)
        saved, packed, _, up = out.grad_fn.saved_tensors
        assert up is None
        assert saved.data_ptr() == x.data_ptr() and packed.numel() * 8 == x.numel()
        assert saved.grad_fn.saved_tensors[0].data_ptr() == packed.data_ptr()
        actual = derivatives(out)
        assert torch.equal(final, torch.cuda.get_rng_state())
        for got, want in zip(actual, expected, strict=True):
            assert torch.equal(got.view(torch.int16), want.view(torch.int16))


def _saved_layouts(layer, gate):
    up = torch.randn_like(gate, requires_grad=True)
    a, b = layer.lora_A["default"].weight, layer.lora_B["default"].weight
    initial = torch.cuda.get_rng_state()

    def strided(t):
        if t.ndim == 1:
            return torch.stack((t, t), dim=-1)[:, 0]
        return t.transpose(0, 1).contiguous().transpose(0, 1)

    def offset(t):
        return t.new_empty(t.numel() + 1)[1:].view_as(t).copy_(t)

    def negative(t):
        return torch._neg_view(-t) if t.is_floating_point() else t

    def evaluate(remat, unpack):
        torch.cuda.set_rng_state(initial)
        params = (gate, a, b, up) if remat else (gate, a, b)
        x = mlp_checkpoint.RoundedSwiGLU.apply(gate, up) if remat else gate
        with torch.autograd.graph.saved_tensors_hooks(torch.Tensor.detach, unpack):
            h = shared_dropout_projection(x, a, 0.05, *((gate, up) if remat else ()))
            y = LoraProjection.apply(torch.zeros_like(x), h, b, 2.0)
        loss = y.square().sum()
        ordinary = torch.autograd.grad(loss, params, retain_graph=True)
        first = torch.autograd.grad(loss, params, create_graph=True)
        second = torch.autograd.grad(sum(t.sum() for t in first), params)
        return [t.view(torch.int16) for t in (*ordinary, *first, *second)]

    for remat in (False, True):
        expected = evaluate(remat, lambda t: t)
        for unpack in (strided, offset, negative):
            torch.testing.assert_close(
                evaluate(remat, unpack), expected, atol=0, rtol=0, msg=lambda m: f"{remat=}, {unpack.__name__}: {m}"
            )


def _shared_dropout(layer, x):
    run = mlp_checkpoint._selective_checkpoint(checkpoint, [], activation=layer, shared=(layer,))
    params = (x, layer.lora_A["default"].weight, layer.lora_B["default"].weight)
    initial = torch.cuda.get_rng_state()

    def evaluate(forward):
        outputs = [forward(x) for _ in range(2)]
        grads = [torch.autograd.grad(y.square().sum(), params) for y in reversed(outputs)]
        return [t.view(torch.int16) for t in (*outputs, *grads[0], *grads[1])]

    expected = evaluate(layer)
    final = torch.cuda.get_rng_state()
    torch.cuda.set_rng_state(initial)
    with patch("halo.models.lora_projection.shared_dropout_projection", wraps=shared_dropout_projection) as replay:
        actual = evaluate(partial(run, layer))
        assert replay.call_count == 2
        assert torch.equal(final, torch.cuda.get_rng_state())
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        with layer.lora_dropout["default"].register_forward_hook(lambda *_: None):
            run(layer, x)
        with patch.object(layer.lora_A["default"], "forward", wraps=layer.lora_A["default"].forward) as custom:
            run(layer, x)
            custom.assert_called_once()
        layer(x)
        assert replay.call_count == 2
    _mask_gradients(x, params[1])
    _down_dropout(layer, x, params)


def _down_dropout(layer, gate, params):
    up = torch.randn_like(gate, requires_grad=True)
    params = (*params, up)
    initial = torch.cuda.get_rng_state()

    def evaluate(remat):
        outputs = [mlp_checkpoint._rounded_down(layer, gate, up, remat) for _ in range(2)]
        first = torch.autograd.grad(outputs[1].square().sum(), params, create_graph=True)
        second = torch.autograd.grad(sum(t.sum() for t in first), params)
        ordinary = torch.autograd.grad(outputs[0].square().sum(), params)
        return [t.view(torch.int16) for t in (*outputs, *first, *second, *ordinary)]

    def inspect(x, weight, p, g, u):
        out = shared_dropout_projection(x, weight, p, g, u)
        saved, packed, _, other = out.grad_fn.saved_tensors
        assert saved.data_ptr() == gate.data_ptr() != x.data_ptr()
        assert other.data_ptr() == up.data_ptr() and packed.numel() * 8 == x.numel()
        return out

    expected = evaluate(False)
    final = torch.cuda.get_rng_state()
    torch.cuda.set_rng_state(initial)
    with patch("halo.models.lora_projection.shared_dropout_projection", side_effect=inspect) as fused:
        torch.testing.assert_close(evaluate(True), expected, atol=0, rtol=0)
        assert torch.equal(final, torch.cuda.get_rng_state())
        with layer.register_forward_pre_hook(lambda _, args: (args[0].neg(),)):
            mlp_checkpoint._rounded_down(layer, gate, up, True)
        assert fused.call_count == 2 and mlp_checkpoint.ProjectionScope.down.get() is None
    out = mlp_checkpoint._rounded_down(layer, gate, up, True)
    with torch.no_grad():
        up.add_(1)
    try:
        torch.autograd.grad(out.sum(), params[1])
    except RuntimeError as exc:
        assert "modified by an inplace operation" in str(exc)
    else:
        raise AssertionError("Down adapter accepted a mutated expansion")


def _selective_replay(layer, stock, x):
    base = layer.base_layer
    params = (x, layer.lora_A["default"].weight, layer.lora_B["default"].weight)
    initial = torch.cuda.get_rng_state()
    expected = stock(x)
    reference = torch.autograd.grad(expected.square().sum(), params)
    final = torch.cuda.get_rng_state()
    assert not torch.equal(initial, final) and reference[1].count_nonzero() > 0

    class CountBase(TorchDispatchMode):
        calls = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func == torch.ops.aten.mm.default and args[1].shape == (base.in_features, base.out_features):
                self.calls += 1
            return func(*args, **(kwargs or {}))

    def forward(x):
        y = layer(x)
        assert type(y.grad_fn) is not type(expected.grad_fn)
        # Saving y forces replay through the fused addition, not just the adapter input.
        return y, y.square()

    base.forward = MethodType(mlp_checkpoint._linear, base)
    run = mlp_checkpoint._selective_checkpoint(partial(checkpoint, use_reentrant=False), [base])
    torch.cuda.set_rng_state(initial)
    with CountBase() as counter:
        actual, squared = run(forward, x)
        assert counter.calls == 1
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        loss = squared.sum()
        for calls in (1, 2):
            grads = torch.autograd.grad(loss, params, retain_graph=calls == 1)
            assert counter.calls == calls  # Only the first replay has a cached base result.
            assert torch.equal(final, torch.cuda.get_rng_state())
            torch.testing.assert_close(grads, reference, atol=0, rtol=0)


def _fused_dropout(layer, stock, x):
    device, index = x.device, x.device.index
    assert index in native_dropout._verified
    generator = torch.cuda.default_generators[index]
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    grid = sms * 8 * 256 * 8
    for numel in (2048, 37 * 2048, grid, grid + 2048, 5 * grid - 2048, 2048 * 6656):
        bits = torch.arange(numel, device=device).short().view(torch.bfloat16)
        bits = torch.where(bits.isfinite(), bits, 0.0)
        for p, seed, offset in ((0.05, 42, 0), (0.011582952964919402, 2**64 - 1, 400), (0.91, 7, 4 * (2**32 - 2))):
            generator.manual_seed(seed)
            assert native_dropout._matches_native(bits, p, seed, offset), (numel, p, seed, offset)
    # Unsupported layouts, sizes and captured streams keep ATen's kernel.
    supports = native_dropout.supports_fused_dropout
    flat = x.detach().flatten()
    assert supports(flat, 0.05) and not supports(flat[8:], 0.05) and not supports(flat[1:2049], 0.05)
    assert not supports(flat.float(), 0.05) and not supports(flat, 1.0) and not supports(flat, 0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        assert not supports(flat, 0.05)
    # A mismatch leaves the device unverified, and the check leaves the training stream alone.
    state = torch.cuda.get_rng_state()
    with patch.object(native_dropout, "_verified", set()) as verified:
        with patch.object(native_dropout, "_matches_native", return_value=False):
            native_dropout.warm_fused_dropout(device)
        assert not verified and not supports(flat, 0.05)
        native_dropout.warm_fused_dropout(device)
        assert verified == {index}
    assert torch.equal(state, torch.cuda.get_rng_state())
    # One mask-free first pass and one packed replay, with both calls and their gradients exact.
    with patch("halo.kernels.lora_projection.fused_dropout", wraps=native_dropout.fused_dropout) as kernel:
        _compare(layer, stock, x, True)
        assert [call.kwargs["pack"] for call in kernel.call_args_list] == [False, True]
    # An unverified device draws natively and packs the byte mask on replay only.
    with (
        patch.object(native_dropout, "_verified", set()),
        patch("halo.kernels.lora_projection._pack_mask", wraps=_pack_mask) as pack,
    ):
        _compare(layer, stock, x, True)
        assert pack.call_count == 1
    # A discarded mask that replay never restored must fail, not read uninitialized bits.
    with patch("halo.kernels.lora_projection._checkpoint_discards", return_value=True):
        out = lora_dropout(x, 0.05)
    try:
        torch.autograd.grad(out.sum(), x)
    except RuntimeError as exc:
        assert "discarded its mask" in str(exc)
    else:
        raise AssertionError("Dropout backward accepted a discarded mask")


@gpu_test_main(exact_world_size=1, partial_state=False, prefix="lora_projection")
def run(ctx):
    torch.manual_seed(42)
    checks = {}
    for width in (256, 4096, 6656, 19968):
        # 257 / 64 is halfway between adjacent bf16 values.
        config = LoraConfig(target_modules=["0"], r=64, lora_alpha=257, lora_dropout=0.05, init_lora_weights=False)
        base = nn.Sequential(nn.Linear(256, width, bias=False))
        model = get_peft_model(base, config).to(ctx.device, torch.bfloat16)
        layer = base[0]
        stock = layer.forward
        install_lora_projection(model)
        x = torch.randn(2, 512, 256, device=ctx.device, dtype=torch.bfloat16, requires_grad=True)
        compare = partial(_compare, layer, stock)
        record_check(checks, f"width_{width}", partial(compare, x, True))
        if width == 4096:
            record_check(checks, "selective_replay", partial(_selective_replay, layer, stock, x[:, :64].contiguous()))
        if width == 256:
            record_check(checks, "shared_dropout", partial(_shared_dropout, layer, x))
            # Only the opt-in checkpoint plan admits the redrawn dropout; the projection alone keeps the native one.
            assert not native_dropout._verified
            native_dropout.warm_fused_dropout(ctx.device)
            record_check(checks, "fused_dropout", partial(_fused_dropout, layer, stock, x))
            # Nodes created in backward carry the engine thread's sequence numbers. With two threads, the order of
            # second-derivative sums depends on how many nodes earlier checks created.
            with torch.autograd.set_multithreading_enabled(False):
                record_check(checks, "saved_layouts", partial(_saved_layouts, layer, x))
            with nn.modules.module.register_module_forward_hook(
                lambda m, _, y: -y if m is layer.lora_B["default"] else None
            ):
                record_check(checks, "global_hook", partial(compare, x, False))
            record_check(checks, "partial_tile", partial(compare, x[:, :13], False))
            with model.disable_adapter():
                record_check(checks, "disabled", partial(compare, x, False))
            model.add_adapter("second", config)
            model.bfloat16()
            layer.set_adapter(["default", "second"])
            record_check(checks, "multiple", partial(compare, x, False))
    return {"checks": checks}


if __name__ == "__main__":
    run()
