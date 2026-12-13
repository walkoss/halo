"""Shared LoRA inputs keep autograd's bf16 accumulation order when one function joins their gradients."""

from contextlib import nullcontext
from functools import partial
from types import MethodType

import pytest
import torch
from peft import LoraConfig
from peft.tuners.lora.layer import Linear
from torch import nn
from torch.utils.checkpoint import checkpoint
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerTextConfig
from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerTextAttention, MuseGlimmerTextMLP

from halo.kernels import lora_projection as kernels
from halo.kernels import rounded_swiglu
from halo.models import lora_projection, mlp_checkpoint

_CHECKPOINT = partial(checkpoint, use_reentrant=False)


def _adapt(module, names):
    # CPU dropout rounds its scale to bf16 and CUDA does not. 1 / 0.8 is exact in both.
    config = LoraConfig(r=64, lora_alpha=64, lora_dropout=0.2, init_lora_weights=False)
    for name in names:
        base = getattr(module, name).requires_grad_(False)
        setattr(module, name, Linear(base, "default", config, r=64, lora_alpha=64))
    return module.to(torch.bfloat16).train()


def _block(kind):
    torch.manual_seed(47)
    config = MuseGlimmerTextConfig(
        hidden_size=128, intermediate_size=256, num_attention_heads=2, num_key_value_heads=1, head_dim=128
    )
    config._attn_implementation = "eager"
    if kind == "mlp":
        return _adapt(MuseGlimmerTextMLP(config), ("gate_proj", "up_proj", "down_proj")), ("gate_proj", "up_proj")
    attn = MuseGlimmerTextAttention(config, layer_idx=0)
    attn.gate_proj.requires_grad_(False)
    return _adapt(attn, ("q_proj", "k_proj", "v_proj", "o_proj")), ("q_proj", "k_proj", "v_proj")


def _run(block, x):
    if isinstance(block, MuseGlimmerTextMLP):
        return block(x)
    return block(x, position_embeddings=None, attention_mask=None)[0]


def _bits(tensors):
    return [t.view(torch.int16) for t in tensors]


@pytest.fixture
def native_dropout(monkeypatch):
    # CUDA dropout is native_dropout. The CPU default rounds a scaled mask instead.
    monkeypatch.setattr(nn.functional, "dropout", lambda x, p, training, *_: torch.native_dropout(x, p, training)[0])


class _Kernel:
    """Stand in for a Triton kernel: ``kernel[grid](*args)`` calls its definition."""

    def __init__(self, run):
        self.run = run

    def __getitem__(self, grid):
        return lambda *args, **options: self.run(grid, *args)


def _project(grid, hidden, weight, base, out, width, scale):
    assert grid == (hidden.numel() // 4096, width // 128)
    out.copy_(base + nn.functional.linear(hidden, weight) * scale)


def _unpack(packed, like):
    return (packed[:, None] >> torch.arange(8, dtype=torch.uint8) & 1).view_as(like)


def _pack(grid, mask, packed, words):
    packed.copy_((mask.view(-1, 8) * 2 ** torch.arange(8)).sum(-1))


def _masked_scale(grid, x, packed, out, scale, up):
    x = x if up is None else nn.functional.silu(x) * up
    out.copy_(x.float() * _unpack(packed, x) * scale)


def _swiglu(grid, gate, up, dy, out, dup, block):
    assert dy is None and dup is None and grid == (gate.numel() // block,)
    out.copy_(nn.functional.silu(gate) * up)


@pytest.fixture
def joined(monkeypatch, native_dropout):
    """Run the CUDA path on CPU, with each kernel replaced by its definition."""
    calls = []

    def join(grid, head, *args):
        *adapters, out, width = args
        assert grid == (out.numel() // width // 64, width // 128)
        count = sum(a is not None for a in adapters) // 5
        calls.append((head is not None, count))
        total = head
        for i in range(count):
            rank, weight, mask, base, scale = adapters[5 * i : 5 * i + 5]
            dx = (rank.reshape(-1, 64) @ weight).view_as(base)
            dx = torch.ops.aten.native_dropout_backward(dx, _unpack(mask, dx).bool(), scale)
            total = dx if total is None else total + dx
            total = total + base
        out.copy_(total)

    monkeypatch.setattr(kernels, "_join", _Kernel(join))
    for kernel in (_project, _pack, _masked_scale):
        monkeypatch.setattr(kernels, kernel.__name__, _Kernel(kernel))
    # Take the MLP's CUDA activation. Its backward falls back to the same ATen ops off CUDA.
    monkeypatch.setattr(rounded_swiglu, "_swiglu", _Kernel(_swiglu))
    for module in (mlp_checkpoint, kernels):
        monkeypatch.setattr(module, "supports_rounded_swiglu", lambda gate, up: True)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(
        lora_projection, "_is_dense_bf16", lambda t: t.dtype == torch.bfloat16 and t.is_contiguous() and not t.is_neg()
    )
    return calls


@pytest.fixture
def fused(monkeypatch):
    """Admit fused dropout on CPU, and record which draws wrote a mask."""
    packs = []

    def draw(x, p, pack):
        packs.append(pack)
        out, mask = torch.native_dropout(x, p, True)
        return out, kernels._pack_mask(mask) if pack else None

    for module in (kernels, lora_projection):
        monkeypatch.setattr(module, "supports_fused_dropout", lambda x, p: True)
    monkeypatch.setattr(kernels, "fused_dropout", draw)
    return packs


def _install(block):
    for module in block.modules():
        if type(module) is Linear:
            module.forward = MethodType(lora_projection._forward, module)
    forward = (
        mlp_checkpoint._mlp_forward if isinstance(block, MuseGlimmerTextMLP) else mlp_checkpoint._attention_forward
    )
    block.forward = MethodType(forward, block)


@pytest.mark.parametrize("replay", [False, True])
@pytest.mark.parametrize("kind", ["attention", "mlp"])
def test_autograd_adds_shared_input_gradients_from_last_reader_to_first(native_dropout, kind, replay):
    block, names = _block(kind)
    leaf = torch.randn(2, 32, 128, dtype=torch.bfloat16, requires_grad=True)
    x = leaf.clone()
    out = _CHECKPOINT(_run, block, x) if replay else _run(block, x)
    readers, pending, seen = [], [out.grad_fn], set()
    while pending:
        node = pending.pop()
        if node is None or node in seen:
            continue
        seen.add(node)
        edges = [parent for parent, _ in node.next_functions]
        if x.grad_fn in edges:
            readers.append(node)
        pending.extend(edges)
    # Each adapter reads x in its base first, then in dropout. The attention gate reads it last.
    readers.sort(key=lambda node: node._sequence_nr())
    kinds = ["ViewBackward0", "NativeDropoutBackward0"] * len(names) + ["ViewBackward0"] * (kind == "attention")
    assert [node.name() for node in readers] == kinds
    ran = []
    for i, node in enumerate(readers):
        node.register_hook(lambda grads, _, i=i: ran.append((i, grads[0].clone())))
    grad = torch.autograd.grad(out, leaf, torch.randn_like(out))[0]
    assert [i for i, _ in ran] == list(reversed(range(len(readers))))

    def total(terms):
        value = terms[0]
        for term in terms[1:]:
            value = value + term
        return value

    terms = [g for _, g in ran]
    assert torch.equal(total(terms).view(torch.int16), grad.view(torch.int16))
    # The check has teeth only if bf16 rounding makes the order visible.
    assert not torch.equal(total(terms[::-1]).view(torch.int16), grad.view(torch.int16))


@pytest.mark.parametrize("draw", ["fused", "native"])
@pytest.mark.parametrize("plan", ["activation", "rebuilt", "cached"])
@pytest.mark.parametrize("kind", ["attention", "mlp"])
def test_joined_gradients_match_native_bits_and_higher_orders(request, monkeypatch, joined, kind, plan, draw):
    packs = request.getfixturevalue("fused") if draw == "fused" else None
    block, names = _block(kind)
    x = torch.randn(2, 32, 128, dtype=torch.bfloat16, requires_grad=True)
    params = (x, *(p for p in block.parameters() if p.requires_grad))
    rng = torch.get_rng_state()

    def evaluate(run):
        torch.set_rng_state(rng)
        out = run(_run, block, x)
        state = torch.get_rng_state()
        loss = out.square().sum()
        # The first backward of a cached plan replays retained projections, the second recomputes them.
        first = torch.autograd.grad(loss, params, retain_graph=True)
        again = torch.autograd.grad(loss, params, retain_graph=True)
        higher = torch.autograd.grad(loss, params, create_graph=True)
        second = torch.autograd.grad(sum(g.square().sum() for g in higher), params)
        return _bits((out, *first, *again, *higher)), _bits(second), state

    expected, curvature, state = evaluate(_CHECKPOINT)
    _install(block)
    mlp = block if kind == "mlp" else nn.Module()
    if plan == "cached":
        bases = [getattr(block, name).base_layer for name in names]
        for base in bases:
            base.forward = MethodType(mlp_checkpoint._linear, base)
        run = mlp_checkpoint._selective_checkpoint(_CHECKPOINT, bases, replay_mlp=mlp)
    else:
        shared = tuple(getattr(block, name) for name in names) if plan == "rebuilt" else ()
        run = mlp_checkpoint._selective_checkpoint(_CHECKPOINT, [], activation=mlp, shared=shared)
    actual, second, final = evaluate(run)
    assert torch.equal(state, final)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    # Only the two first-order backwards join. The differentiable ones keep every native node.
    # The down projection joins on its own, unless it rebuilds its input.
    down = [(False, 1)] if kind == "mlp" and plan != "rebuilt" else []
    assert joined == [*down, (kind == "attention", len(names))] * 2
    if packs is not None:
        # Only a checkpoint's first pass draws without a mask.
        first = len(names) + 1
        assert packs[:first] == [plan != "cached"] * first and all(packs[first:])
        assert len(packs) > first or plan != "cached"
    assert not lora_projection.ProjectionScope.joined.get()
    # The same replay without the join gives every order the same bits.
    monkeypatch.setattr(mlp_checkpoint, "_single_readers", lambda *layers: ())
    separate, separate_second, final = evaluate(run)
    assert len(joined) == 2 * (1 + len(down)) and torch.equal(state, final)
    torch.testing.assert_close((actual, second), (separate, separate_second), rtol=0, atol=0)
    if kind == "attention":
        # RoundedSwiGLU already rounds the MLP's second derivative differently from stock: it applies SiLU's
        # derivative to each gradient path and then adds, where stock adds the paths first.
        torch.testing.assert_close(second, curvature, rtol=0, atol=0)


@pytest.mark.parametrize("kind", ["attention", "mlp"])
def test_join_replays_projections_dropped_before_loss_backward(monkeypatch, joined, fused, kind):
    block, names = _block(kind)
    x = torch.randn(2, 32, 128, dtype=torch.bfloat16, requires_grad=True)
    params = (x, *(p for p in block.parameters() if p.requires_grad))
    rng = torch.get_rng_state()
    out = _CHECKPOINT(_run, block, x)
    expected = _bits((out, *torch.autograd.grad(out.square().sum(), params)))
    _install(block)
    bases = [getattr(block, name).base_layer for name in names]
    for base in bases:
        base.forward = MethodType(mlp_checkpoint._linear, base)
    mlp = block if kind == "mlp" else nn.Module()
    run = mlp_checkpoint._selective_checkpoint(_CHECKPOINT, bases, replay_mlp=mlp)
    plan = mlp_checkpoint._LossPlan(None, None)
    token = mlp_checkpoint._loss_plan.set(plan)
    torch.set_rng_state(rng)
    try:
        out = run(_run, block, x)
    finally:
        mlp_checkpoint._loss_plan.reset(token)
    (queues,) = plan.caches
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (sum(q[0].out is None for q in queues.values()), 0))
    for name in ("memory_reserved", "memory_allocated"):
        monkeypatch.setattr(torch.cuda, name, lambda device: 0)
    # One byte short drops only the last projection. The others still replay their tuned output.
    mlp_checkpoint._release_caches(plan.caches, x.device, 1)
    assert [queues[base][0].out is None for base in bases] == [False] * (len(bases) - 1) + [True]
    actual = _bits((out, *torch.autograd.grad(out.square().sum(), params)))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert joined == [(False, 1)] * (kind == "mlp") + [(kind == "attention", len(names))]


def test_hooks_custom_bases_and_partial_tiles_keep_native_edges(joined):
    block, _ = _block("attention")
    _install(block)

    def grad(x):
        token = mlp_checkpoint._activation_pass.set((nn.Module(), None))
        try:
            return torch.autograd.grad(_run(block, x).sum(), x)
        finally:
            mlp_checkpoint._activation_pass.reset(token)

    x = torch.randn(2, 32, 128, dtype=torch.bfloat16, requires_grad=True)
    k = block.k_proj
    with k.lora_A["default"].register_forward_hook(lambda *_: None):
        grad(x)
    with k.lora_dropout["default"].register_full_backward_hook(lambda *_: None):
        grad(x)
    k.base_layer.forward = partial(nn.Linear.forward, k.base_layer)
    grad(x)
    del k.base_layer.forward
    grad(x[:, :31].detach().contiguous().requires_grad_())
    with torch.no_grad():
        _run(block, x)
    assert not joined
    grad(x)
    assert joined == [(True, 3)]


def test_joined_input_rejects_a_skipped_or_substituted_reader(joined):
    block, _ = _block("mlp")
    _install(block)
    x = torch.randn(2, 32, 128, dtype=torch.bfloat16, requires_grad=True)
    with pytest.raises(RuntimeError, match="did not read"), lora_projection.joined_input(x, (block.gate_proj,)):
        pass
    with pytest.raises(RuntimeError, match="changed after"), lora_projection.joined_input(x, (block.gate_proj,)):
        block.gate_proj(x)


def test_join_rejects_a_mask_that_no_replay_restored(monkeypatch, joined):
    block, _ = _block("mlp")
    _install(block)
    x = torch.randn(2, 32, 128, dtype=torch.bfloat16, requires_grad=True)
    monkeypatch.setattr(kernels, "_checkpoint_discards", lambda: True)
    with lora_projection.joined_input(x, (block.gate_proj, block.up_proj)) as edge:
        out = block.gate_proj(edge) + block.up_proj(edge)
    with pytest.raises(RuntimeError, match="discarded its mask"):
        torch.autograd.grad(out.sum(), x)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
