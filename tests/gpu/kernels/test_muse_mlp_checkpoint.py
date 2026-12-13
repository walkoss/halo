"""CUDA loss and selective checkpoint replay against native dense LoRA autograd."""

import os
import subprocess
import sys
from copy import deepcopy
from functools import partial
from tempfile import TemporaryDirectory
from types import MethodType
from unittest.mock import patch
from weakref import ref

import pytest
import torch
from liger_kernel.transformers import swiglu
from peft import LoraConfig, PeftModel, get_peft_model
from peft.tuners.lora.layer import Linear
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils._python_dispatch import TorchDispatchMode
from transformers.loss.loss_utils import ForCausalLMLoss
from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerTextAttention, MuseGlimmerTextMLP

from halo.kernels import (
    logprobs,
    lora_projection,
    native_dropout,
    rounded_swiglu,
    selected_logprobs,
    tiled_softcap,
)
from halo.kernels.rounded_swiglu import RoundedSwiGLU, supports_rounded_swiglu
from halo.models import mlp_checkpoint
from halo.models.lora_projection import install_lora_projection
from tests.common.harness import gpu_test_main, record_check
from tests.common.repo import REPO_ROOT
from tests.common.tiny_models import TINY_DENSE_FAMILY, TINY_MUSE_GLIMMER_FAMILY, tiny_family_model


def _row_backward(device):
    vocab = 202048
    selected_logprobs.warm_selected_logprobs(device, vocab)
    x = torch.randn(67, vocab, device=device, dtype=torch.bfloat16) * 5
    i = torch.randint(vocab, (67, 1), device=device)
    g = torch.randn(67, 2, device=device)[:, 1:]
    x[:4] = -90
    x[:4, 0] = 0
    x[:4, 1] = -16
    i[:4] = 0
    g[:4, 0] = torch.tensor([-370.0, 0.37, 0.0, 1e-40], device=device)
    x[4:8] = 0  # Tied maxima.
    x[8:16] *= 8
    # Put a non-target gradient at a bf16 rounding boundary to expose expf drift.
    i[16:32] = 1
    g[16:32, 0] = (1 + 2**-8) / x[16:32].float().log_softmax(-1)[:, 0].exp()
    x.requires_grad_()
    expected = x.float().log_softmax(-1).gather(1, i)
    actual = mlp_checkpoint._SelectedLogprobs.apply(x, i, 11)
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
    native_first = torch.autograd.grad(expected, x, g, retain_graph=True)[0]
    native = torch.autograd.grad(expected, x, g, create_graph=True)[0]
    with patch.object(
        selected_logprobs, "selected_logprobs_backward", wraps=selected_logprobs.selected_logprobs_backward
    ) as fused:
        first = torch.autograd.grad(actual, x, g, retain_graph=True)[0]
        assert torch.equal(first.view(torch.int16), native_first.view(torch.int16)), "gather gradient"
        higher = torch.autograd.grad(actual, x, g, create_graph=True)[0]
        assert torch.equal(higher.view(torch.int16), native.view(torch.int16)), "differentiable gather gradient"
        assert fused.call_count == 1
    direction = torch.zeros_like(x).scatter_(1, i, 1.0)
    torch.testing.assert_close(
        torch.autograd.grad(higher, x, direction), torch.autograd.grad(native, x, direction), rtol=0, atol=0
    )

    def strided(t):
        return t.new_empty((t.numel() * 2,))[::2].view_as(t).copy_(t)

    def misaligned(t):
        return t.new_empty((t.numel() + 1,))[1:].view_as(t).copy_(t)

    def negative_view(t):
        return torch._neg_view(-t)

    rows = x[:11].detach().requires_grad_()
    for unpack in (strided, misaligned, negative_view):
        with torch.autograd.graph.saved_tensors_hooks(torch.Tensor.detach, unpack):
            got = mlp_checkpoint._SelectedLogprobs.apply(rows, i[:11], 11)
        with patch.object(selected_logprobs, "_launch_backward", wraps=selected_logprobs._launch_backward) as launch:
            dx = torch.autograd.grad(got, rows, g[:11])[0]
        launch.assert_called_once()
        assert all(t.data_ptr() % 16 == 0 for t in launch.call_args.args)
        assert torch.equal(dx.view(torch.int16), native_first[:11].view(torch.int16)), unpack.__name__

    # Deterministic scatter-add can use indexed accumulation instead of CUDA atomics.
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        for mode in (False, True):
            torch.use_deterministic_algorithms(mode)
            rows = x[:4].detach().requires_grad_()
            targets = torch.ones_like(i[:4])
            weights = g.new_tensor([[1e-40], [-1e-40], [0.0], [-0.0]])
            ref = rows.float().log_softmax(-1).gather(1, targets)
            got = mlp_checkpoint._SelectedLogprobs.apply(rows, targets, 3)
            dx = torch.autograd.grad(got, rows, weights)[0]
            expected_dx = torch.autograd.grad(ref, rows, weights)[0]
            assert torch.equal(dx.view(torch.int16), expected_dx.view(torch.int16)), f"gather deterministic={mode}"
    finally:
        torch.use_deterministic_algorithms(deterministic, warn_only=warn)


def _row_reduction(device):
    rng = torch.cuda.get_rng_state(device)
    # Main tiles alone, then each tail shape: one partial pass, two passes, and four values short of a full tile.
    for vocab in (16384, 100004, 202048, 262140):
        selected_logprobs.warm_selected_logprobs(device, vocab)
        assert torch.equal(rng, torch.cuda.get_rng_state(device))
        gen = torch.Generator(device).manual_seed(vocab)
        x = torch.randn((257, vocab), generator=gen, device=device)
        # From one dominant class to a nearly uniform row, plus ties and the extremes of the softcap.
        x = x * torch.linspace(0.01, 6, 257, device=device)[:, None]
        x[::2, 7] += 12
        x = (20 * torch.tanh(x / 20)).bfloat16()
        x[0], x[1] = 0, -20
        x[1, -1] = 20
        x[2, 0] = -0.0
        i = torch.randint(vocab, (257, 1), generator=gen, device=device)
        i[1] = vocab - 1
        logps = x.float().log_softmax(-1)
        expected = logps.gather(1, i), selected_logprobs.logprob_peaks(x, logps)
        del logps
        # Row chunks no longer bound the reduction, so no fp32 vocabulary plane may appear.
        torch.cuda.reset_peak_memory_stats(device)
        before = torch.cuda.memory_allocated(device)
        actual = selected_logprobs.selected_logprobs(x, i, 11)
        assert torch.cuda.max_memory_allocated(device) - before < 4 * vocab
        for name, got, want in zip(("values", "peaks"), actual, expected, strict=True):
            assert torch.equal(got.view(torch.int32), want.view(torch.int32)), f"{name} at {vocab}"
    # Neither row layout follows the streaming kernel's addition order.
    with patch.object(selected_logprobs, "_launch_forward", side_effect=AssertionError("Unsupported row layout")):
        for vocab in (4096, 20001):
            selected_logprobs.warm_selected_logprobs(device, vocab)
            x = torch.randn((8, vocab), device=device, dtype=torch.bfloat16)
            assert selected_logprobs.selected_logprobs(x, i[:8] % vocab, 3)[1] is not None


_INVALID_TARGET = """
import os, sys, torch
from halo.kernels import selected_logprobs
device = torch.device("cuda", 0)
selected_logprobs.warm_selected_logprobs(device, 16384)
x = torch.zeros((8, 16384), device=device, dtype=torch.bfloat16)
index = torch.zeros((8, 1), device=device, dtype=torch.long)
index[3] = int(sys.argv[1])
try:
    selected_logprobs.selected_logprobs(x, index, 8)
    torch.cuda.synchronize()
    print("TARGET:accepted")
except RuntimeError as exc:
    print("TARGET:" + ("rejected" if "device-side assert" in str(exc) else str(exc)))
sys.stdout.flush()
os._exit(0)  # The failed assertion leaves CUDA unusable in this process.
"""


def _invalid_targets(device):
    # Like native cross-entropy, classes outside the vocabulary stop the run. Only a fresh process survives the check.
    for index, expected in ((16383, "accepted"), (16384, "rejected"), (-1, "rejected"), (1 << 40, "rejected")):
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", str(device.index))}
        command = [sys.executable, "-c", _INVALID_TARGET, str(index)]
        done = subprocess.run(command, capture_output=True, text=True, env=env, cwd=REPO_ROOT, timeout=300)
        assert f"TARGET:{expected}" in done.stdout, (index, done.stdout[-500:], done.stderr[-1500:])


def _compact_loss(device):
    vocab = 202048
    selected_logprobs.warm_selected_logprobs(device, vocab)
    logits = torch.randn(2, 19, vocab, device=device, dtype=torch.bfloat16, requires_grad=True)
    labels = torch.randint(vocab, (2, 38), device=device)[:, 1::2]
    labels[0] = -100
    labels[1, 8:10] = -100
    labels[1, -1] = vocab - 1
    expected = ForCausalLMLoss(logits, labels, vocab)
    token = mlp_checkpoint._loss_plan.set(mlp_checkpoint._LossPlan(None, labels, compact=True))
    try:
        with patch.object(logprobs, "LOGIT_CHUNK_ELEMENTS", 8 * vocab), torch.autocast("cuda", torch.bfloat16):
            actual = mlp_checkpoint._causal_loss(logits, labels, vocab)
    finally:
        mlp_checkpoint._loss_plan.reset(token)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for scale in (-0.37, -2e-39, 2e-39):
        actual_grad = torch.autograd.grad(scale * actual, logits, retain_graph=True)[0]
        native_grad = torch.autograd.grad(scale * expected, logits, retain_graph=True)[0]
        assert native_grad.any()
        assert torch.equal(actual_grad.view(torch.int16), native_grad.view(torch.int16)), f"NLL scale={scale}"
    ignored = labels[:1]
    token = mlp_checkpoint._loss_plan.set(mlp_checkpoint._LossPlan(None, ignored, compact=True))
    try:
        empty = mlp_checkpoint._causal_loss(logits[:1], ignored, vocab)
    finally:
        mlp_checkpoint._loss_plan.reset(token)
    assert empty.isnan() and not torch.autograd.grad(empty, logits)[0].any()


@patch.object(tiled_softcap, "_ROWS", 16)
def _tiled_loss(device):
    vocab, scale, cap = 4096, 0.19611613513818404, 20
    selected_logprobs.warm_selected_logprobs(device, vocab)
    tiled_softcap.warm_tiled_softcap(device, vocab, scale, cap)
    x = torch.randn(2, 19, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(vocab, 128, device=device, dtype=x.dtype)
    labels = torch.randint(vocab, x.shape[:2], device=device)
    labels[:, 1:4] = -100

    def forward(tiled, ids, spare=0):
        raw = x @ w.T
        if not tiled:
            z = (raw * scale / cap).tanh() * cap
            return z, ForCausalLMLoss(z, ids, vocab)
        storage = raw.data_ptr()
        z, tiles = tiled_softcap.tiled_softcap(raw, scale, cap)
        assert z.data_ptr() == storage, "Softcap copied the head projection"
        token = mlp_checkpoint._loss_plan.set(mlp_checkpoint._LossPlan(None, ids, compact=True))
        try:
            return z, mlp_checkpoint._causal_loss(z, ids, vocab, _replay=(z, tiles, cap, [], spare))
        finally:
            mlp_checkpoint._loss_plan.reset(token)

    pending = [(forward(True, ids), forward(False, ids)) for ids in (labels, labels.flip(1))]
    for actual, native in reversed(pending):
        torch.testing.assert_close(actual, native, rtol=0, atol=0)
        results = []
        for logits, loss in (actual, native):
            logits.register_hook(lambda g: g * 0.5)
            aux = logits[..., :64].float().square().mean() + logits[..., 8:72].float().mean()
            results.append([torch.autograd.grad(f, (logits, x), retain_graph=True) for f in (loss, aux, loss + aux)])
        torch.testing.assert_close(*results, rtol=0, atol=0)

    for keep in (True, False):
        results = []
        for tiled in (False, True):
            z, loss = forward(tiled, labels)
            inputs = (x, z) if keep else (x,)
            del z
            (dx,) = torch.autograd.grad(loss, x, create_graph=True)
            results.append((dx, torch.autograd.grad(dx.sum(), inputs)))
        torch.testing.assert_close(*results, rtol=0, atol=0)

    def unpack(t):
        return t.new_empty(t.numel() + 1)[1:].view_as(t).copy_(t)

    with torch.autograd.graph.saved_tensors_hooks(torch.Tensor.detach, unpack):
        z, loss = forward(True, labels)
    public = ref(z)
    del z
    assert public() is None, "Loss retained the public logits"
    with patch.object(
        selected_logprobs, "tiled_logprobs_backward", wraps=selected_logprobs.tiled_logprobs_backward
    ) as run:
        torch.autograd.grad(loss, x)
        run.assert_called_once()

    for held, retain in ((False, False), (False, True), (True, False)):
        z, loss = forward(True, labels, spare=7)
        if not held:
            del z
        with patch.object(mlp_checkpoint, "_release_caches") as release:
            torch.autograd.grad(loss, x, retain_graph=retain)
        planes = 3 if held or retain else 1
        assert release.call_args.args[2] == 2 * planes * labels.numel() * vocab + tiled_softcap.tile_bytes(vocab) + 7


class _ProjectionCalls(TorchDispatchMode):
    def __init__(self, weight):
        super().__init__()
        self.weight = weight.T
        self.rows = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func == torch.ops.aten.mm.default and args[1].is_set_to(self.weight):
            self.rows.append(args[0].size(0))
        return func(*args, **(kwargs or {}))


def _replay(device):
    base = tiny_family_model(TINY_MUSE_GLIMMER_FAMILY).to(device, torch.bfloat16)
    config = LoraConfig(r=4, target_modules=r".*language_model\.layers\.\d+\.mlp\..*_proj", init_lora_weights=False)
    model = get_peft_model(base, config).train()
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    decoder = base.model.language_model
    params = {name: p for name, p in model.named_parameters() if p.requires_grad}
    batches = [torch.randint(decoder.config.vocab_size, (1, n), device=device) for n in (11, 71)]

    def evaluate():
        results = []
        with (
            sdpa_kernel(SDPBackend.MATH),
            _ProjectionCalls(decoder.layers[0].mlp.gate_proj.base_layer.weight) as calls,
        ):
            outputs = [model(input_ids=ids, labels=ids, use_cache=False) for ids in batches]
            for out in outputs:
                grads = torch.autograd.grad(-0.37 * out.loss, tuple(params.values()))
                results.append((out.logits.detach(), out.loss.detach(), dict(zip(params, grads, strict=True))))
        return results, calls.rows

    expected, stock_calls = evaluate()
    mlp_checkpoint.install_mlp_checkpoint(base)
    # Fixed headroom fits all short-row projections, but only contractions with compact CE on the long row.
    with (
        patch.object(torch.cuda, "mem_get_info", return_value=(1 << 20, 1 << 20)),
        patch.object(torch.cuda, "memory_reserved", torch.cuda.memory_allocated),
        patch.object(logprobs, "LOGIT_CHUNK_ELEMENTS", 4 * decoder.config.vocab_size),
        patch.object(mlp_checkpoint, "next_token_targets", wraps=logprobs.next_token_targets) as compact,
    ):
        actual, cached_calls = evaluate()
        assert compact.call_count == 1 and compact.call_args.args[0] is batches[1]
    assert stock_calls == [11, 71, 11, 71]
    assert cached_calls == [11, 71, 71]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def upcast_head(module, inputs, output):
        return output.float() if module is base.lm_head else None

    with (
        torch.nn.modules.module.register_module_forward_hook(upcast_head),
        patch.object(mlp_checkpoint, "_budget") as budget,
    ):
        out = model(input_ids=batches[-1], labels=batches[-1], use_cache=False)
        assert out.logits.dtype == torch.float32
        budget.assert_not_called()
        assert all(layer._gradient_checkpointing_func.func is mlp_checkpoint.checkpoint for layer in decoder.layers)


def _tuned_replay(device):
    base = torch.nn.Linear(128, 128, bias=False, device=device, dtype=torch.bfloat16).requires_grad_(False)
    config = LoraConfig(r=64, lora_dropout=0.25, init_lora_weights=False)
    layer = Linear(base, "default", config, r=64).train()
    install_lora_projection(layer)
    base.forward = MethodType(mlp_checkpoint._linear, base)
    original = partial(mlp_checkpoint.checkpoint, use_reentrant=False)
    cached = mlp_checkpoint._selective_checkpoint(original, [base])
    x = torch.randn(64, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
    params = (x, layer.lora_A["default"].weight, layer.lora_B["default"].weight)
    rng = torch.cuda.get_rng_state(device)

    def evaluate(run, launches):
        torch.cuda.set_rng_state(rng, device)
        with patch.object(lora_projection._project, "run", wraps=lora_projection._project.run) as kernel:
            # One full tile and one base-only cache entry for the same projection.
            out = run(lambda t: (layer(t) + layer(t[:1])).sin(), x)
            grads = torch.autograd.grad(out.sum(), params, retain_graph=True)
            assert kernel.call_count == launches
            torch.testing.assert_close(torch.autograd.grad(out.sum(), params), grads, rtol=0, atol=0)
            assert kernel.call_count == launches + 1
        return out.detach(), grads, torch.cuda.get_rng_state(device)

    def released(function, t):
        plan = mlp_checkpoint._LossPlan(None, None)
        token = mlp_checkpoint._loss_plan.set(plan)
        try:
            return cached(function, t)
        finally:
            mlp_checkpoint._loss_plan.reset(token)
            mlp_checkpoint._release_caches(plan.caches, device, 1 << 60)

    native = evaluate(original, 2)
    for actual in (evaluate(cached, 1), evaluate(released, 2)):
        for got, want in zip((actual[0], *actual[1]), (native[0], *native[1]), strict=True):
            assert torch.equal(got.view(torch.int16), want.view(torch.int16))
        assert torch.equal(actual[2], native[2])
    for weight in (*params[1:], base.weight, None):
        out = cached(layer, x)
        with torch.no_grad():
            (out if weight is None else weight).add_(0.01)
        with pytest.raises(RuntimeError, match="mutated before checkpoint replay"):
            torch.autograd.grad(out.sum(), params)


def _rounded_gate(device):
    # Exercise every finite bf16 gate, including the derivative's zero crossing and signed zeros.
    gate = torch.arange(-32768, 32768, device=device).short().view(torch.bfloat16)
    gate.masked_fill_(~gate.isfinite(), 0).requires_grad_()
    up = torch.randn_like(gate, requires_grad=True)
    dy = torch.randn(gate.numel(), 2, device=device, dtype=gate.dtype)[:, 1]
    assert supports_rounded_swiglu(gate, up)
    assert not supports_rounded_swiglu(gate, dy)
    assert not supports_rounded_swiglu(gate[1:513], up[:512])
    assert not supports_rounded_swiglu(gate[:511], up[:511])
    out = RoundedSwiGLU.apply(gate, up)
    saved_gate, saved_up = out.grad_fn.saved_tensors
    assert saved_gate is gate and saved_up is up
    eager = torch.nn.functional.silu(gate) * up
    assert torch.equal(out.view(torch.int16), eager.view(torch.int16))
    expected = torch.autograd.grad(eager, (gate, up), dy)
    for _ in range(2):
        actual = torch.autograd.grad(out, (gate, up), dy, retain_graph=True)
        for a, b in zip(actual, expected, strict=True):
            assert torch.equal(a.view(torch.int16), b.view(torch.int16))
    higher = torch.autograd.grad(out, (gate, up), dy, create_graph=True)
    assert all(g.requires_grad for g in higher)
    reference = torch.autograd.grad(torch.nn.functional.silu(gate) * up, (gate, up), dy, create_graph=True)
    torch.testing.assert_close(higher, reference, rtol=0, atol=0)
    x, y = (torch.randn_like(up, requires_grad=True) for _ in range(2))

    def curvature(output):
        first = torch.autograd.grad(output, (x, y), dy, create_graph=True)
        return torch.autograd.grad(sum(t.sum() for t in first), (x, y))

    torch.testing.assert_close(
        curvature(RoundedSwiGLU.apply(x, y)), curvature(torch.nn.functional.silu(x) * y), rtol=0, atol=0
    )
    for projection in (gate, up):
        out = RoundedSwiGLU.apply(gate, up)
        with torch.no_grad():
            projection.zero_()
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            torch.autograd.grad(out, (gate, up), dy)


def _join_kernel(device):
    """One kernel against the native GEMM, dropout backward and one bf16 addition per gradient, at release width."""

    def draw(*size, scale=1.0):
        return torch.randn(size, device=device, dtype=torch.bfloat16).mul_(scale)

    for p in (0.05, 0.011582952964919402, 0.37):
        scale = 1 / (1 - p)
        for count, width in ((1, 19968), (2, 6656), (3, 6656)):
            shape = (2, 256, width)
            # Ordinary gradients, mixed magnitudes, subnormal results and exact cancellation.
            for case, size in (("plain", 1e-3), ("mixed", 1e-3), ("tiny", 1e-20), ("cancel", 1e-3)):
                total = head = draw(*shape, scale=size * size) if count == 3 else None
                adapters = []
                for _ in range(count):
                    rank, weight = draw(*shape[:-1], 64, scale=size), draw(64, shape[-1], scale=size)
                    if case == "mixed":
                        rank[..., ::3] *= 2**-12
                        rank[..., 1::3] *= 16
                    mask = torch.empty(shape, device=device, dtype=torch.bool).bernoulli_(1 - p)
                    dx = (rank.view(-1, 64) @ weight).view(shape)
                    dx = torch.ops.aten.native_dropout_backward(dx, mask, scale)
                    total = dx if total is None else total + dx
                    base = -total if case == "cancel" else draw(*shape, scale=size * size)
                    total = total + base
                    adapters.append((rank, weight, lora_projection._pack_mask(mask), base, scale))
                actual = lora_projection._join_gradients(head, adapters)
                assert torch.equal(actual.view(torch.int16), total.view(torch.int16)), (p, count, case)


def _joined_inputs(device, kind, plan, fused):
    """Shared Q/K/V/gate and gate/up inputs at release widths, against stock PEFT and the same replay without a join."""
    cfg = deepcopy(tiny_family_model(TINY_MUSE_GLIMMER_FAMILY).config.text_config)
    cfg.hidden_size, cfg.intermediate_size = 6656, 19968
    cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim = 32, 2, 128
    cfg._attn_implementation = "eager"  # FlashAttention has no second derivative.
    attention = kind == "attention"
    block = MuseGlimmerTextAttention(cfg, layer_idx=0) if attention else MuseGlimmerTextMLP(cfg)
    block.to(device, torch.bfloat16).requires_grad_(False).train()
    names = ("q_proj", "k_proj", "v_proj") if attention else ("gate_proj", "up_proj")
    config = LoraConfig(r=64, lora_alpha=64, lora_dropout=0.05, init_lora_weights=False)
    for name in (*names, "o_proj" if attention else "down_proj"):
        adapter = Linear(getattr(block, name), "default", config, r=64, lora_alpha=64)
        setattr(block, name, adapter.to(device, torch.bfloat16).train())
    x = torch.randn(2, 64, cfg.hidden_size, device=device, dtype=torch.bfloat16, requires_grad=True)
    params = (x, *(p for p in block.parameters() if p.requires_grad))
    rng = torch.cuda.get_rng_state(device)

    def forward(x):
        return block(x, position_embeddings=None, attention_mask=None)[0] if attention else block(x)

    def evaluate(run):
        torch.cuda.set_rng_state(rng, device)
        out = run(forward, x)
        state = torch.cuda.get_rng_state(device)
        loss = out.square().sum()
        grads = [g for _ in range(2) for g in torch.autograd.grad(loss, params, retain_graph=True)]
        # Nodes created on the engine thread would order second-derivative sums by that thread's history.
        with torch.autograd.set_multithreading_enabled(False):
            higher = torch.autograd.grad(loss, params, create_graph=True)
            second = torch.autograd.grad(sum(g.square().sum() for g in higher), params)
        bits = [t.view(torch.int16) for t in (out, *grads, *higher)]
        return bits, state, [t.view(torch.int16) for t in second]

    original = partial(mlp_checkpoint.checkpoint, use_reentrant=False)
    *expected, curvature = evaluate(original)
    native_dropout.warm_fused_dropout(device)
    install_lora_projection(block)
    block.forward = MethodType(mlp_checkpoint._attention_forward if attention else mlp_checkpoint._mlp_forward, block)
    mlp = torch.nn.Module() if attention else block
    if plan == "cached":
        bases = [getattr(block, name).base_layer for name in names]
        for base in bases:
            base.forward = MethodType(mlp_checkpoint._linear, base)
        run = mlp_checkpoint._selective_checkpoint(original, bases, replay_mlp=mlp)
    else:
        shared = tuple(getattr(block, name) for name in names) if plan == "rebuilt" else ()
        run = mlp_checkpoint._selective_checkpoint(original, [], activation=mlp, shared=shared)
    with (
        patch.object(native_dropout, "_verified", native_dropout._verified if fused else set()),
        patch.object(lora_projection, "fused_dropout", wraps=native_dropout.fused_dropout) as draw,
        patch.object(lora_projection, "_pack_mask", wraps=lora_projection._pack_mask) as pack,
        patch.object(lora_projection._join, "run", wraps=lora_projection._join.run) as kernel,
    ):
        *actual, second = evaluate(run)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        # Both first-order backwards join. The differentiable ones keep every native node.
        # The down projection joins on its own, unless it rebuilds its input.
        joins = 2 if attention or plan == "rebuilt" else 4
        assert kernel.call_count == joins
        first = len(names) + 1
        if fused:
            # Only a checkpoint's first pass draws without a mask.
            packs = [call.kwargs["pack"] for call in draw.call_args_list]
            assert packs[:first] == [plan != "cached"] * first and all(packs[first:])
            assert not pack.called
        else:
            assert pack.called and not draw.called
        # The same replay without the join gives every order the same bits.
        with patch.object(mlp_checkpoint, "_single_readers", return_value=()):
            separate = evaluate(run)
        assert kernel.call_count == joins
        torch.testing.assert_close((*actual, second), separate, rtol=0, atol=0)
    if attention:
        # RoundedSwiGLU already rounds the MLP's second derivative differently from stock: it applies SiLU's
        # derivative to each gradient path and then adds, where stock adds the paths first.
        torch.testing.assert_close(second, curvature, rtol=0, atol=0)


def _activation(device):
    base = tiny_family_model(TINY_MUSE_GLIMMER_FAMILY).to(device, torch.bfloat16)
    targets = r".*language_model\.layers\.\d+\.(self_attn\.[qkvo]_proj|mlp\..*_proj)"
    config = LoraConfig(r=64, lora_dropout=0.25, target_modules=targets, init_lora_weights=False)
    model = get_peft_model(base, config, autocast_adapter_dtype=False).train()
    install_lora_projection(model)
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    decoder = base.model.language_model
    decoder.config._attn_implementation = "flash_attention_2"
    params = tuple(p for p in model.parameters() if p.requires_grad)
    ids = torch.randint(decoder.config.vocab_size, (2, 32), device=device)
    rng = torch.cuda.get_rng_state(device)

    def evaluate():
        torch.cuda.set_rng_state(rng, device)
        # Switch all-activation -> mixed -> all-projection with all three graphs live.
        outputs = []
        for i in range(3):
            outputs.append(model(input_ids=ids, labels=ids, use_cache=False))
            if i == 1 and hasattr(decoder.layers[0]._gradient_checkpointing_func, "admit"):
                for j, layer in enumerate(decoder.layers):
                    run = layer._gradient_checkpointing_func
                    assert run.admit is None and (run.activation is layer.mlp) == (j == 0)
                    assert len(run.projections) == (0 if j == 0 else len(mlp_checkpoint._CACHE_ORDER))
        results = [(o.logits.detach(), o.loss.detach(), torch.autograd.grad(o.loss, params)) for o in outputs]
        return results, torch.cuda.get_rng_state(device)

    expected = evaluate()
    mlp_checkpoint.install_mlp_checkpoint(base)
    tokens = ids.numel()
    contractions = 2 * tokens * decoder.config.hidden_size * len(decoder.layers)
    caches = mlp_checkpoint._plan(decoder.layers[:-1], tokens, 1 << 30, ids.device)
    mixed = 2 * tokens * (sum(p.out_features for ps in caches.values() for p in ps) + 7 * config.r)
    mixed += 2 * mlp_checkpoint._activation_bytes(decoder.config, tokens)
    rounded_down = mlp_checkpoint._rounded_down
    scopes = []

    def inspect(down, gate, up, remat):
        shared = mlp_checkpoint.ProjectionScope.shared.get()
        assert remat == bool(shared)
        scopes.append(shared)
        return rounded_down(down, gate, up, remat)

    with (
        patch.object(mlp_checkpoint, "_rounded_down", inspect),
        patch.object(mlp_checkpoint, "_budget", side_effect=[1 << 30, mixed, contractions]),
        # Exactly one live promotion regardless of the tiny model's allocator rounding.
        patch.object(torch.cuda, "memory_allocated", side_effect=[0, 0] + [mixed] * (len(decoder.layers) - 1)),
        patch.object(rounded_swiglu._swiglu, "run", wraps=rounded_swiglu._swiglu.run) as kernel,
    ):
        actual = evaluate()
        layers = len(decoder.layers)
        # All three graphs launch once per layer; only whole-layer checkpoints replay.
        forwards = sum(call.args[2] is None for call in kernel.call_args_list)
        assert forwards == 3 * layers + (layers - 1) + layers
        assert kernel.call_count - forwards == 3 * layers
        # At just 64 tokens, only the first mixed layer may pack, never the
        # preceding all-activation graph, cached layers or their replays.
        attn, mlp = decoder.layers[0].self_attn, decoder.layers[0].mlp
        assert [i for i, scope in enumerate(scopes) if scope] == [layers]
        assert scopes[layers] == (attn.q_proj, attn.k_proj, attn.v_proj, mlp.gate_proj, mlp.up_proj)
        assert not mlp_checkpoint.ProjectionScope.shared.get() and mlp_checkpoint.ProjectionScope.down.get() is None
        assert mlp_checkpoint._activation_pass.get() is None
    for layer in decoder.layers:
        assert layer.gradient_checkpointing and layer._gradient_checkpointing_func.activation is None
        assert layer._gradient_checkpointing_func.projections == [layer.mlp.down_proj.base_layer]
    assert not torch.equal(rng, actual[-1])
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    layer = decoder.layers[0]
    mlp = layer.mlp
    x = torch.randn(*ids.shape, decoder.config.hidden_size, device=device, dtype=torch.bfloat16, requires_grad=True)

    def hooked(run):
        torch.cuda.set_rng_state(rng, device)
        out = run(mlp, x)
        return out, torch.autograd.grad(out.sum(), x), torch.cuda.get_rng_state(device)

    # A hook installed after planning consumes RNG before up-projection dropout on both passes.
    with (
        mlp.act_fn.register_forward_hook(lambda _, args, out: torch.nn.functional.dropout(out, p=0.25)),
        patch.object(RoundedSwiGLU, "apply", side_effect=AssertionError("Skipped activation hook")),
    ):
        run = layer._gradient_checkpointing_func
        torch.testing.assert_close(hooked(run), hooked(run.projection_checkpoint), rtol=0, atol=0)
    with (
        patch.object(mlp, "forward", wraps=mlp.forward) as custom,
        patch.object(mlp_checkpoint, "_budget", return_value=contractions),
        patch.object(RoundedSwiGLU, "apply", side_effect=AssertionError("Skipped custom MLP")),
    ):
        mlp_checkpoint._prepare(decoder, (ids,), {})
        hooked(layer._gradient_checkpointing_func)
        assert custom.call_count == 2
    with layer.mlp.act_fn.register_forward_hook(lambda *args: None), patch.object(mlp_checkpoint, "_budget") as budget:
        mlp_checkpoint._prepare(decoder, (ids,), {})
        budget.assert_not_called()
        assert all(m._gradient_checkpointing_func.func is mlp_checkpoint.checkpoint for m in decoder.layers)
    for cls in (type(decoder), type(layer), type(layer.self_attn), type(layer.mlp)):
        with patch.object(cls, "forward"), patch.object(mlp_checkpoint, "_budget") as budget:
            mlp_checkpoint._prepare(decoder, (ids,), {})
            budget.assert_not_called()
            assert all(
                layer._gradient_checkpointing_func.func is mlp_checkpoint.checkpoint for layer in decoder.layers
            )


def _qwen_activation(device):
    base = tiny_family_model(TINY_DENSE_FAMILY)
    layers = base.model.layers
    # Exercise both upstream Liger installation forms alongside unpatched SiLU.
    layers[0].mlp = swiglu.LigerSwiGLUMLP(base.config)
    layers[1].mlp.forward = MethodType(swiglu.LigerSwiGLUMLP.forward, layers[1].mlp)
    fresh = deepcopy(base)
    config = LoraConfig(task_type="CAUSAL_LM", target_modules="all-linear", r=4, init_lora_weights=False)
    model = get_peft_model(base, config).to(device, torch.bfloat16).train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.config._attn_implementation = "flash_attention_2"
    ids = torch.arange(32, device=device)[None]
    params = tuple(p for p in model.parameters() if p.requires_grad)

    def evaluate(*, twice=False):
        out = model(input_ids=ids, labels=ids, use_cache=False)
        grads = torch.autograd.grad(out.loss, params, retain_graph=twice)
        if twice:
            torch.testing.assert_close(torch.autograd.grad(out.loss, params), grads, rtol=0, atol=0)
        return out.logits.detach(), out.loss.detach(), grads

    expected = evaluate()
    assert all(g.count_nonzero() for g in expected[-1])
    forward, loss = base.forward, base.loss_function
    mlp_checkpoint.install_mlp_checkpoint(model)
    assert base.forward == forward and base.loss_function is loss
    with (
        patch.object(mlp_checkpoint, "_budget", side_effect=[1 << 30, 0]),
        patch.object(mlp_checkpoint, "_liger_activation", wraps=mlp_checkpoint._liger_activation) as fused,
        patch.object(mlp_checkpoint, "_gated_activation", wraps=mlp_checkpoint._gated_activation) as native,
    ):
        torch.testing.assert_close(evaluate(twice=True), expected, rtol=0, atol=0)
        assert fused.call_count == 6 and native.call_count == 3 * (len(layers) - 2)
        with TemporaryDirectory() as directory:
            model.save_pretrained(directory, save_embedding_layers=False)
            restored = PeftModel.from_pretrained(fresh, directory, is_trainable=True)
            restored.to(device, torch.bfloat16)
            torch.testing.assert_close(restored.state_dict(), model.state_dict(), rtol=0, atol=0)
        torch.testing.assert_close(evaluate(), expected, rtol=0, atol=0)
        assert all(layer._gradient_checkpointing_func.func is mlp_checkpoint.checkpoint for layer in layers)


@gpu_test_main(exact_world_size=1, partial_state=False, prefix="muse_mlp_checkpoint")
def run(ctx):
    torch.manual_seed(47)
    checks = {}
    record_check(checks, "row_reduction", partial(_row_reduction, ctx.device))
    record_check(checks, "invalid_targets", partial(_invalid_targets, ctx.device))
    record_check(checks, "compact_loss", partial(_compact_loss, ctx.device))
    record_check(checks, "tiled_loss", partial(_tiled_loss, ctx.device))
    record_check(checks, "row_backward", partial(_row_backward, ctx.device))
    record_check(checks, "peft_replay", partial(_replay, ctx.device))
    record_check(checks, "tuned_replay", partial(_tuned_replay, ctx.device))
    record_check(checks, "rounded_gate", partial(_rounded_gate, ctx.device))
    record_check(checks, "join_kernel", partial(_join_kernel, ctx.device))
    for kind in ("attention", "mlp"):
        for plan, fused in (("activation", True), ("rebuilt", True), ("cached", True), ("cached", False)):
            name = f"joined_{kind}_{plan}_{'fused' if fused else 'native'}_draw"
            record_check(checks, name, partial(_joined_inputs, ctx.device, kind, plan, fused))
    record_check(checks, "activation_boundary", partial(_activation, ctx.device))
    record_check(checks, "qwen_activation", partial(_qwen_activation, ctx.device))
    return {"checks": checks}


if __name__ == "__main__":
    run()
