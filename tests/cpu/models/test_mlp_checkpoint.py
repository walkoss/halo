#!/usr/bin/env python
"""Frozen projections replay while adapter gradients and checkpoint boundaries stay intact."""

import runpy
import sys
from functools import partial, wraps
from types import MethodType, SimpleNamespace
from weakref import ref

import pytest
import torch
from peft import LoraConfig, get_peft_model
from peft.tuners.lora.layer import Linear
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.checkpoint import checkpoint

from halo.kernels import logprobs
from halo.models import decoder_graph, mlp_checkpoint
from scripts.training import sft
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model


def _graph_model():
    model = nn.Module()
    model.config = SimpleNamespace(
        _attn_implementation="flash_attention_4", layer_types=[], layer_rope_theta=[], num_hidden_layers=3
    )
    a, b = nn.Linear(4, 4), nn.Linear(4, 4)
    model.layers = nn.ModuleList([a, b, a])
    model.norm = nn.LayerNorm(4)
    model.rotary_emb = nn.Module()
    model.rotary_emb.rope_type = "default"
    model.rotary_emb.register_buffer("freq", torch.ones(4))
    a.mlp = nn.Linear(4, 4)
    return model, a, b


def test_graph_train_respects_live_modes_topology_and_custom_methods(monkeypatch):
    model, a, b = _graph_model()
    surface = decoder_graph._Surface(model)
    surface.install_training_mode()
    assert surface._is_training() and model.layers.train() is model.layers
    a.mlp.eval()
    model.train()
    assert a.mlp.training
    model.eval()
    assert not any(m.training for m in model.modules())
    model.train()
    with pytest.raises(ValueError, match="boolean"):
        model.layers.train(1)
    calls = []
    with monkeypatch.context() as patch:
        patch.setitem(vars(b), "train", calls.append)
        model.train()
    assert calls == [True]
    with monkeypatch.context() as patch:
        patch.setattr(nn.Linear, "train", lambda self, mode: calls.append(self))
        model.train()
    assert calls[1:] == [a, b]
    model.layers[2] = nn.Dropout().eval()
    model.train()
    assert model.layers[2].training


def test_graph_surface_checks_aliases_and_named_tensor_slots(monkeypatch):
    model, a, b = _graph_model()
    original = partial(checkpoint, use_reentrant=False)
    a._gradient_checkpointing_func = mlp_checkpoint._activation_checkpoint(a, original)
    surface = decoder_graph._Surface(model)
    a._gradient_checkpointing_func = mlp_checkpoint._activation_checkpoint(a, original)
    assert surface.unchanged(model)
    with monkeypatch.context() as patch:
        patch.setattr(a.mlp, "forward", MethodType(nn.Linear.forward, a.mlp))
        assert not surface.unchanged(model)
    model.layers[2] = b  # Same deduplicated traversal, different alias.
    assert not surface.unchanged(model)
    model.layers[2] = a
    for slots in (a._parameters, model.rotary_emb._buffers):
        name = next(reversed(slots))
        slots["other"] = slots.pop(name)
        assert not surface.unchanged(model)
        slots[name] = slots.pop("other")
    with monkeypatch.context() as patch:
        patch.setattr(a, "weight", nn.Parameter(a.weight.detach()))
        assert not surface.unchanged(model)
    with b.register_full_backward_pre_hook(lambda *_: None):
        assert not surface.unchanged(model)
    assert surface.unchanged(model)
    model.norm.eps *= 2
    assert not surface.unchanged(model)


class CustomLinear(nn.Linear):
    pass


class _Count(TorchDispatchMode):
    def __init__(self, shape=(32, 8)):
        super().__init__()
        self.shape = shape
        self.calls = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func == torch.ops.aten.mm.default and args[1].shape == self.shape:
            self.calls += 1
        return func(*args, **(kwargs or {}))


@pytest.mark.parametrize("cast", [False, True])
def test_projection_replay_with_two_live_checkpoints(cast):
    torch.manual_seed(47)
    base = nn.Linear(32, 8, bias=False).requires_grad_(False)
    adapter = nn.Sequential(nn.Linear(32, 2, bias=False), nn.Linear(2, 8, bias=False))
    x = torch.randn(2, 5, 32, requires_grad=True)
    original = partial(checkpoint, use_reentrant=False)

    def layer(x):
        return (base(x) + adapter(x)).square()

    def evaluate(run):
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=cast):
            out = run(layer, x) + run(layer, -x)
        return (out, *torch.autograd.grad(out.sum(), (x, *adapter.parameters())))

    with _Count() as eager:
        expected = evaluate(original)
    base.forward = MethodType(mlp_checkpoint._linear, base)
    with _Count() as cached:
        actual = evaluate(mlp_checkpoint._selective_checkpoint(original, [base]))
    assert (eager.calls, cached.calls) == (4, 4 if cast else 2)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_repeated_projection_with_fallback_and_retained_graph():
    base = nn.Linear(32, 8, bias=False).requires_grad_(False)
    x = torch.randn(5, 32, requires_grad=True)

    def layer(x):
        strided = x.T.contiguous().T
        return (base(x) * base(strided) + base(-x).sin()).square()

    expected = layer(x)
    grad = torch.autograd.grad(expected.sum(), x)[0]
    base.forward = MethodType(mlp_checkpoint._linear, base)
    run = mlp_checkpoint._selective_checkpoint(partial(checkpoint, use_reentrant=False), [base])
    with _Count() as count:
        actual = run(layer, x)
        first = torch.autograd.grad(actual.sum(), x, retain_graph=True)[0]
        assert count.calls == 4  # Three forwards, then only the strided input recomputes.
        second = torch.autograd.grad(actual.sum(), x)[0]
        assert count.calls == 7
    torch.testing.assert_close((actual, first, second), (expected, grad, grad), rtol=0, atol=0)


def test_inference_weight_without_a_version_counter_recomputes():
    with torch.inference_mode():
        base = nn.Linear(32, 8, bias=False).requires_grad_(False)
    assert torch.is_inference(base.weight)
    x = torch.randn(5, 32)
    adapter = nn.Linear(32, 8, bias=False)

    def layer(x):
        return (base(x) + adapter(x)).square()

    expected = torch.autograd.grad(layer(x).sum(), adapter.weight)
    base.forward = MethodType(mlp_checkpoint._linear, base)
    run = mlp_checkpoint._selective_checkpoint(partial(checkpoint, use_reentrant=False), [base])
    actual = torch.autograd.grad(run(layer, x).sum(), adapter.weight)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("mutate_weight", [False, True])
def test_replay_rejects_mutation(mutate_weight):
    base = nn.Linear(32, 8, bias=False).requires_grad_(False)
    base.forward = MethodType(mlp_checkpoint._linear, base)
    run = mlp_checkpoint._selective_checkpoint(partial(checkpoint, use_reentrant=False), [base])
    out = run(base, torch.randn(5, 32, requires_grad=True))
    with torch.no_grad():
        (base.weight if mutate_weight else out).add_(1)
    with pytest.raises(RuntimeError, match="mutated before checkpoint replay"):
        out.sum().backward()


def _adapted():
    base = nn.Linear(8, 8, bias=False, dtype=torch.bfloat16).requires_grad_(False)
    config = LoraConfig(r=2, lora_dropout=0.25, init_lora_weights=False)
    return Linear(base, "default", config, r=2)


def test_attention_replay_preserves_dropout_and_adapter_gradients():
    torch.manual_seed(47)
    layer = nn.Module()
    attn = layer.self_attn = nn.Module()
    attn.q_proj, attn.o_proj = _adapted(), _adapted()
    attn.gate_proj = nn.Linear(8, 8, bias=False, dtype=torch.bfloat16).requires_grad_(False)
    x = torch.randn(2, 5, 8, dtype=torch.bfloat16, requires_grad=True)
    adapters = [p for p in attn.parameters() if p.requires_grad]
    original = partial(checkpoint, use_reentrant=False)
    rng = torch.get_rng_state()

    def forward(x):
        return attn.o_proj(attn.q_proj(x) * attn.gate_proj(x).sigmoid()).square()

    def evaluate(run):
        torch.set_rng_state(rng)
        out = run(forward, x)
        grads = torch.autograd.grad(out.sum(), (x, *adapters))
        return out, grads, torch.get_rng_state()

    with _Count((8, 8)) as eager:
        expected = evaluate(original)
    assert len(adapters) == 4 and all(g.any() for g in expected[1])
    assert not torch.equal(expected[-1], rng)
    projections = mlp_checkpoint._plan([layer], 10, 3 * 10 * 8 * 2, x.device)[layer]
    assert projections == [attn.q_proj.base_layer, attn.gate_proj, attn.o_proj.base_layer]
    for base in projections:
        base.forward = MethodType(mlp_checkpoint._linear, base)
    with _Count((8, 8)) as cached:
        actual = evaluate(mlp_checkpoint._selective_checkpoint(original, projections))
    # Each square base still runs its forward and input-gradient GEMMs, but not a second forward.
    assert (eager.calls, cached.calls) == (9, 6)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("family,flag", [("muse_glimmer", "HALO_MUSE_REPLAY"), ("qwen3", "HALO_QWEN3_REPLAY")])
def test_sft_replay_requires_explicit_opt_in(monkeypatch, family, flag):
    model = tiny_family_model(TINY_DENSE_FAMILIES[family])
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    decoder = model.model if family == "qwen3" else model.model.language_model
    original = [layer._gradient_checkpointing_func for layer in decoder.layers]
    trainer = SimpleNamespace(model=model)
    config = SimpleNamespace(activation_checkpointing=True, activation_checkpointing_kwargs=None)
    calls = []
    monkeypatch.setattr(sft, "install_mlp_checkpoint", lambda model, trainer: calls.append(model))
    monkeypatch.setenv("HALO_MUSE_REPLAY" if family == "qwen3" else "HALO_QWEN3_REPLAY", "1")
    monkeypatch.delenv(flag, raising=False)
    sft._install_dense_replay(trainer, config, "off")
    monkeypatch.setenv(flag, "0")
    sft._install_dense_replay(trainer, config, "off")
    assert not calls and model.loss_function is mlp_checkpoint.ForCausalLMLoss
    assert [layer._gradient_checkpointing_func for layer in decoder.layers] == original
    monkeypatch.setenv(flag, "1")
    sft._install_dense_replay(trainer, config, "auto")
    config.activation_checkpointing_kwargs = {"use_reentrant": True}
    sft._install_dense_replay(trainer, config, "off")
    assert not calls
    config.activation_checkpointing_kwargs = {"use_reentrant": False}
    sft._install_dense_replay(trainer, config, "off")
    assert calls == [model]


def test_qwen3_budget_selects_only_eligible_activation_boundaries(monkeypatch):
    base = tiny_family_model(TINY_DENSE_FAMILIES["qwen3"]).bfloat16()
    model = get_peft_model(base, LoraConfig(r=4, target_modules="all-linear"), autocast_adapter_dtype=False)
    layers = list(base.model.layers)
    tokens = 7
    first = 2 * mlp_checkpoint._activation_bytes(base.config, tokens) + 2 * tokens * 7 * 4
    plan = partial(mlp_checkpoint._checkpoint_plan, base.config, layers, tokens, device=base.device)
    monkeypatch.setattr(base.config, "_attn_implementation", "flash_attention_2")
    assert plan(first - 1) == ([], {})
    assert plan(first) == ([layers[-1]], {})
    with model.disable_adapter():
        assert plan(first) == ([], {})
    monkeypatch.setattr(layers[0].mlp, "forward", lambda x: x)
    assert plan(first) == ([], {})


@pytest.mark.parametrize("cls", [mlp_checkpoint.MuseGlimmerTextMLP, mlp_checkpoint.SiLUActivation])
def test_preimport_forward_with_copied_metadata_is_not_stock(monkeypatch, cls):
    @wraps(cls.forward)
    def custom(self, x):
        return x + 1

    del custom.__wrapped__  # Metadata alone must not authorize replacing the forward.
    stand_in = type(cls.__name__, (nn.Module,), {"__module__": cls.__module__, "forward": custom})
    with monkeypatch.context() as patch:
        patch.setattr(sys.modules[cls.__module__], cls.__name__, stand_in)
        loaded = SimpleNamespace(**runpy.run_path(mlp_checkpoint.__file__))

    module = stand_in()
    if cls is mlp_checkpoint.SiLUActivation:
        assert not loaded._has_plain_silu(module)
    else:
        run = loaded._selective_checkpoint(checkpoint, [], activation=module)
        assert run(loaded._mlp_forward, module, 2) == 3


def test_activation_boundary_recomputes_silu_but_not_dropout(monkeypatch):
    base = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"]).bfloat16()
    targets = r".*language_model\.layers\.\d+\.(self_attn\.[qkvo]_proj|mlp\..*_proj)"
    config = LoraConfig(r=4, lora_dropout=0.25, target_modules=targets, init_lora_weights=False)
    get_peft_model(base, config, autocast_adapter_dtype=False).train()
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    layer = base.model.language_model.layers[0]
    mlp = layer.mlp
    tokens = 7
    layers = list(base.model.language_model.layers[:3])
    reserve = mlp_checkpoint._activation_bytes(layer.config, tokens)
    activation = reserve + 2 * tokens * 7 * config.r
    full = reserve + len(layers) * activation
    device = torch.device("cpu")
    caches = mlp_checkpoint._plan(layers, tokens, full, device)
    cache = 2 * tokens * sum(p.out_features for p in caches[layer])
    first = reserve + activation + 2 * cache
    plan = partial(mlp_checkpoint._checkpoint_plan, layer.config, layers, tokens, device=device)
    with monkeypatch.context() as patch:
        patch.setattr(layer.config, "_attn_implementation", "sdpa")
        assert plan(full) == ([], caches)
        patch.setattr(layer.config, "_attn_implementation", "flash_attention_3")
        assert plan(full) == (layers, {})
        assert plan(full - 1) == (layers[:0:-1], {layer: caches[layer]})
        assert plan(first) == ([layers[-1]], {m: caches[m] for m in layers[:-1]})
        assert plan(first - 1) == ([], caches)
        decoder = base.model.language_model
        assert not mlp_checkpoint._has_replay_hooks(decoder)
        with mlp.act_fn.register_forward_hook(lambda *args: None):
            assert mlp_checkpoint._has_replay_hooks(decoder)

    x = torch.randn(1, tokens, layer.config.hidden_size, dtype=torch.bfloat16, requires_grad=True)
    params = [p for p in layer.parameters() if p.requires_grad]
    rng = torch.get_rng_state()

    def evaluate():
        torch.set_rng_state(rng)
        out = layer(x)
        grads = torch.autograd.grad(out.sum(), (x, *params))
        return out, grads, torch.get_rng_state()

    expected = evaluate()
    mlp.forward = MethodType(mlp_checkpoint._mlp_forward, mlp)
    layer._gradient_checkpointing_func = mlp_checkpoint._selective_checkpoint(
        layer._gradient_checkpointing_func, [], activation=mlp
    )
    calls = []
    with (
        mlp.act_fn.register_forward_pre_hook(lambda *args: calls.append("silu")),
        mlp.gate_proj.lora_dropout["default"].register_forward_pre_hook(lambda *args: calls.append("dropout")),
    ):
        actual = evaluate()
    assert layer.gradient_checkpointing and calls == ["dropout", "silu", "silu"]
    assert not torch.equal(rng, actual[-1])
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_attention_plan_spends_only_remaining_budget_and_skips_unsafe_bases():
    layer = nn.Module()
    layer.mlp = nn.Module()
    layer.mlp.up_proj = _adapted()
    attn = layer.self_attn = nn.Module()
    for name in ("q_proj", "k_proj", "v_proj", "gate_proj", "o_proj"):
        setattr(attn, name, _adapted())
    plan = partial(mlp_checkpoint._plan, [layer], 1, device=torch.device("cpu"))
    mlp, q, gate, o = (p.base_layer for p in (layer.mlp.up_proj, attn.q_proj, attn.gate_proj, attn.o_proj))
    assert plan(2 * 8 * 2) == {layer: [mlp, q]}
    assert plan(6 * 8 * 2) == {layer: [mlp, q, gate, o]}
    attn.q_proj, attn.o_proj = q, o
    assert plan(6 * 8 * 2) == {layer: [mlp, gate]}
    gate.register_forward_hook(lambda *args: None)
    assert plan(6 * 8 * 2) == {layer: [mlp]}
    attn.gate_proj = nn.Linear(8, 8, dtype=torch.bfloat16).requires_grad_(False)
    assert plan(6 * 8 * 2) == {layer: [mlp]}
    attn.gate_proj = CustomLinear(8, 8, bias=False, dtype=torch.bfloat16).requires_grad_(False)
    assert plan(6 * 8 * 2) == {layer: [mlp]}


def test_live_admission_charges_growth_but_never_credits_frees(monkeypatch):
    layers = range(4)
    samples = iter((100, 101, 116, 127, 80))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: next(samples))
    # Each switch needs 20 beyond its prepaid 10-byte cache. After the
    # first switch only 5 extra bytes were retained, so a second fits exactly.
    admit = mlp_checkpoint._live_admissions(layers, [10] * 4, [30] * 4, 26, 0)
    with pytest.raises(RuntimeError, match="decoder order"):
        admit[1]()
    assert [admit[i]() for i in layers] == [True, True, False, False]


def test_prepare_preserves_a_wrapper_that_copied_checkpoint_attributes():
    original = partial(checkpoint, use_reentrant=False)
    installed = mlp_checkpoint._selective_checkpoint(original, [nn.Linear(8, 8)], admit=lambda: True)

    @wraps(installed)
    def outer(*args, **kwargs):
        return installed(*args, **kwargs)

    layer = SimpleNamespace(gradient_checkpointing=True, _gradient_checkpointing_func=outer)
    model = SimpleNamespace(training=True, layers=[layer])
    mlp_checkpoint._prepare(model, (), {})
    assert layer._gradient_checkpointing_func is outer
    assert not installed.projections and installed.admit is None
    layer._gradient_checkpointing_func = installed
    mlp_checkpoint._prepare(model, (), {})
    assert layer._gradient_checkpointing_func is original


def test_graph_pool_counts_only_verified_private_slack(monkeypatch):
    pool, device = (1, 0), torch.device("cuda:0")
    segment = {"segment_pool_id": pool, "device": 0, "total_size": 4096, "allocated_size": 2048}
    segments = [segment, dict(segment, allocated_size=1024)]

    def snapshot(pool_id, *, include_traces):
        assert pool_id == pool and not include_traces
        return segments

    monkeypatch.setattr(torch.cuda.memory, "get_allocator_backend", lambda: "native")
    monkeypatch.setattr(torch.cuda, "memory_snapshot", snapshot)
    assert decoder_graph._private_unused_bytes(pool, device) == 5120
    for invalid in ({"allocated_size": 4097}, {"device": 1}, {"segment_pool_id": (0, 0)}):
        segments[1] = segment | invalid
        assert decoder_graph._private_unused_bytes(pool, device) is None
    segments.clear()
    assert decoder_graph._private_unused_bytes(pool, device) is None


def test_budget_accounts_for_free_allocator_blocks_and_growth_of_loss_buffers(monkeypatch):
    config = SimpleNamespace(hidden_size=8, intermediate_size=32, num_hidden_layers=2, vocab_size=128)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (1000, 10000))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 8000)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 4000)
    workspace_per_token = 2 * 8 * 2 + 16 * 128
    margin = 1 - mlp_checkpoint.DENSE_BUDGET_FRACTION
    assert mlp_checkpoint._budget(config, 1, 0) == 5000 - workspace_per_token - int(10000 * margin)
    assert mlp_checkpoint._budget(config, 2, 0) < 0
    for unused, available in ((1500, 3500), (5000, 1000), (None, 1000)):
        graph = SimpleNamespace(private_unused=unused)
        expected = available - workspace_per_token - int(10000 * margin)
        assert mlp_checkpoint._budget(config, 1, 0, graph=graph) == expected
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (90000, 100000))
    plan = mlp_checkpoint._LossPlan(None, torch.zeros(1, 16))
    assert mlp_checkpoint._budget(config, 16, 0, plan) == 94000 - 16 * workspace_per_token - int(100000 * margin)
    assert not plan.compact


def test_loss_switch_tracks_activation_size_not_weight_size(monkeypatch):
    config = SimpleNamespace(hidden_size=8, intermediate_size=32, num_hidden_layers=2, vocab_size=128)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (42000, 45000))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 0)
    monkeypatch.setattr(logprobs, "LOGIT_CHUNK_ELEMENTS", 128)
    monkeypatch.setattr(mlp_checkpoint, "_activation_bytes", lambda config, tokens: 1000)
    for tokens in (8, 16):
        plan = mlp_checkpoint._LossPlan(None, torch.zeros(1, tokens))
        native = mlp_checkpoint._budget(config, tokens, 0)
        assert native > 2 * 8 * 32 * 2  # Both fit more than the contraction weights.
        budget = mlp_checkpoint._budget(config, tokens, 0, plan)
        assert plan.compact == (tokens == 16)
        assert (budget > native) == plan.compact

    monkeypatch.setattr(mlp_checkpoint.selected_logprobs, "warmed_for", lambda device, vocab: True)
    for tokens in (1, 8):
        plan = mlp_checkpoint._LossPlan(None, torch.zeros(1, tokens))
        mlp_checkpoint._budget(config, tokens, 0, plan)
        assert plan.compact == (tokens == 8)  # Single-row scratch exceeds the savings.


def test_budget_prioritizes_contractions_and_reprices_longer_rows():
    layers = [nn.Module(), nn.Module()]
    for layer in layers:
        layer.mlp = nn.Module()
        for name, shape in (("down_proj", (32, 8)), ("gate_proj", (8, 32)), ("up_proj", (8, 32))):
            base = nn.Linear(*shape, bias=False, dtype=torch.bfloat16).requires_grad_(False)
            setattr(layer.mlp, name, Linear(base, "default", LoraConfig(r=2), r=2))
    a, b = layers
    plan = partial(mlp_checkpoint._plan, layers, budget=2 * (8 + 8 + 32), device=torch.device("cpu"))
    assert not plan(1, device=torch.device("meta"))
    assert plan(1) == {
        a: [a.mlp.down_proj.base_layer],
        b: [b.mlp.down_proj.base_layer, b.mlp.gate_proj.base_layer],
    }
    assert plan(4) == {b: [b.mlp.down_proj.base_layer]}
    b.mlp.down_proj.base_layer.requires_grad_(True)
    assert plan(4) == {a: [a.mlp.down_proj.base_layer]}
    assert not plan(7)
    del b.mlp
    del a.mlp.gate_proj
    a.mlp.up_proj.base_layer._hf_hook = object()
    assert plan(1) == {a: [a.mlp.down_proj.base_layer]}

    a.mlp.down_proj.base_layer = CustomLinear(32, 8, bias=False, dtype=torch.bfloat16).requires_grad_(False)
    assert not plan(1)


@pytest.mark.parametrize("empty", [False, True])
def test_compact_loss_preserves_native_mean_and_scaled_gradient(monkeypatch, empty):
    torch.manual_seed(19)
    logits = torch.randn(2, 7, 41, dtype=torch.bfloat16, requires_grad=True)
    labels = torch.randint(41, (2, 7))
    labels[:, :4] = -100
    if empty:
        labels.fill_(-100)
    monkeypatch.setattr(logprobs, "LOGIT_CHUNK_ELEMENTS", 3 * 41)
    expected = mlp_checkpoint.ForCausalLMLoss(logits, labels, 41)
    token = mlp_checkpoint._loss_plan.set(mlp_checkpoint._LossPlan(None, labels, compact=True))
    try:
        actual = mlp_checkpoint._causal_loss(logits, labels, 41)
    finally:
        mlp_checkpoint._loss_plan.reset(token)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
    tiles = []

    class TraceBackward(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            assert func not in (torch.ops.aten.cat.default, torch.ops.aten.stack.default)
            if func == torch.ops.aten._log_softmax_backward_data.default:
                tiles.append(args[0])
            return func(*args, **(kwargs or {}))

    with TraceBackward():
        (grad,) = torch.autograd.grad(-0.37 * actual, logits, retain_graph=True)
    assert [x.size(0) for x in tiles] == [3, 3, 3, 3, 2]
    assert len({x.data_ptr() for x in tiles}) == 1
    torch.testing.assert_close(
        grad, torch.autograd.grad(-0.37 * expected, logits, retain_graph=True)[0], rtol=0, atol=0
    )
    if not empty:
        direction = torch.randn_like(logits)

        def hessian_product(loss):
            (first,) = torch.autograd.grad(loss, logits, create_graph=True)
            return torch.autograd.grad(first, logits, direction)

        torch.testing.assert_close(hessian_product(actual), hessian_product(expected), rtol=0, atol=0)


def test_loss_budget_reserves_shifted_metrics_copy_and_checkpoint_workspace(monkeypatch):
    config = SimpleNamespace(hidden_size=8, intermediate_size=256, num_hidden_layers=2, vocab_size=128)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (16000, 20000))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 0)
    monkeypatch.setattr(logprobs, "LOGIT_CHUNK_ELEMENTS", 128)
    native = mlp_checkpoint._budget(config, 8, 0)
    monkeypatch.setattr(mlp_checkpoint, "_activation_bytes", lambda config, tokens: 4000)
    # One seven-row bf16 tile outweighs the single fp32 loss row.
    monkeypatch.setattr(mlp_checkpoint.tiled_softcap, "_ROWS", 7)
    cases = [(1, False, False, 8), (1, True, False, 8), (2, False, False, 4), (2, True, False, 8)]
    cases += [(1, False, True, 10), (2, True, True, 10)]
    for batch, bf16, tiled, saved in cases:
        plan = mlp_checkpoint._LossPlan(None, torch.zeros(batch, 8 // batch), bf16_metrics=bf16, stock_tiles=tiled)
        scratch = 14 if tiled else 12
        assert mlp_checkpoint._budget(config, 8, 0, plan) == native + (8 * saved - scratch) * 128
        assert plan.compact
    plan.stock_tiles = False

    # A smaller transient layer lets the reserve scale with the uncommitted pool.
    remaining = 16000 - 8 * (2 * 8 * 2 + 8 * 128) - 12 * 128
    for layer_bytes in (100, 2000):
        monkeypatch.setattr(mlp_checkpoint, "_activation_bytes", lambda config, tokens, size=layer_bytes: size)
        reserve = max(layer_bytes, int(remaining * (1 - mlp_checkpoint.DENSE_BUDGET_FRACTION)))
        assert mlp_checkpoint._budget(config, 8, 0, plan) == remaining - reserve


@pytest.mark.parametrize("capacity", [80, 141, 180, 268])
@pytest.mark.parametrize("batch,length", [(64, 128), (4, 1024), (32, 1024), (7, 8192), (1, 16384), (2, 32768)])
def test_tiled_budget_keeps_a_spare_plane_and_decoder_layer(monkeypatch, capacity, batch, length):
    config = SimpleNamespace(
        hidden_size=6656,
        intermediate_size=19968,
        num_hidden_layers=52,
        num_attention_heads=32,
        num_key_value_heads=2,
        head_dim=128,
        vocab_size=202048,
    )
    capacity, model, tokens = capacity << 30, 58 << 30, batch * length
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (capacity - model, capacity))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: model)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: model)
    monkeypatch.setattr(mlp_checkpoint.selected_logprobs, "warmed_for", lambda device, vocab: True)
    plan = mlp_checkpoint._LossPlan(None, torch.empty(batch, length, device="meta"), bf16_metrics=True)
    assert mlp_checkpoint._activation_bytes(config, tokens) >= 2 * tokens * config.vocab_size
    untiled = mlp_checkpoint._budget(config, tokens, 0, plan)
    plan.stock_tiles = True
    budget = mlp_checkpoint._budget(config, tokens, 0, plan)
    plane = 2 * tokens * config.vocab_size
    assert untiled <= budget <= untiled + plane
    retained = model + max(budget, 0) + 2 * tokens * config.hidden_size * config.num_hidden_layers
    # Tanh, its gradient, one tile in flight, and logits the caller still holds.
    peak = retained + 3 * plane + mlp_checkpoint.tiled_softcap.tile_bytes(config.vocab_size)
    assert budget <= 0 or peak + mlp_checkpoint._activation_bytes(config, tokens) <= capacity

    plan.phased = True
    phased = mlp_checkpoint._budget(config, tokens, 0, plan)
    assert phased >= budget and bool(plan.spare) == (phased > budget)
    if plan.spare:
        # Layer inputs, the final norm's fp32 input and its output outlive the decoder.
        retained = model + phased + 2 * tokens * config.hidden_size * (config.num_hidden_layers + 3)
        chunk = 12 * min(length, logprobs.logit_chunk_rows(config.vocab_size)) * config.vocab_size
        loss = retained + 2 * plane + max(chunk, mlp_checkpoint.tiled_softcap.tile_bytes(config.vocab_size))
        replay = retained + mlp_checkpoint._activation_bytes(config, tokens)
        assert max(loss, replay) <= capacity - 2 * plan.spare
        assert 2 * plan.spare >= 0.07 * capacity
        # Undisturbed, both run-time checks pass with half the slack to spare.
        assert capacity - retained >= plan.head_bytes + 2 * plan.spare


def test_expandable_pool_requires_every_segment_to_shrink(monkeypatch):
    device = torch.device("cuda:0")
    segments = [{"device": 0, "is_expandable": True}, {"device": 1, "is_expandable": False}]
    monkeypatch.setattr(torch.cuda.memory, "get_allocator_backend", lambda: "native")
    monkeypatch.setattr(torch.cuda, "memory_snapshot", lambda *, include_traces: segments)
    assert mlp_checkpoint._has_expandable_pool(device)
    assert not mlp_checkpoint._has_expandable_pool(torch.device("cpu"))
    assert not mlp_checkpoint._has_expandable_pool(torch.device("cuda:2"))
    segments.append({"device": 0, "is_expandable": False})
    assert not mlp_checkpoint._has_expandable_pool(device)


def test_loss_backward_detects_a_retained_graph():
    kept = []

    class Probe(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            ctx.save_for_backward(x)
            return x.clone()

        @staticmethod
        def backward(ctx, grad):
            ctx.maybe_clear_saved_tensors()
            kept.append(mlp_checkpoint._keeps_graph(ctx))
            return grad

    out = Probe.apply(torch.ones(2, requires_grad=True)).sum()
    out.backward(retain_graph=True)
    out.backward()
    assert kept == [True, False]


def test_released_caches_replay_exactly_and_stop_at_the_shortfall(monkeypatch):
    torch.manual_seed(47)
    bases = [nn.Linear(32, 8, bias=False).requires_grad_(False) for _ in range(3)]
    x = torch.randn(5, 32, requires_grad=True)

    def layer(x):
        return sum(base(x).square() for base in bases)

    expected = torch.autograd.grad(layer(x).sum(), x)[0]
    for base in bases:
        base.forward = MethodType(mlp_checkpoint._linear, base)
    run = mlp_checkpoint._selective_checkpoint(partial(checkpoint, use_reentrant=False), bases)
    size = 5 * 8 * 4
    live = []
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (size, 10 * size))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 3 * size)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: size * (sum(r() is not None for r in live) - 1))

    def forward():
        plan = mlp_checkpoint._LossPlan(None, None)
        token = mlp_checkpoint._loss_plan.set(plan)
        try:
            out = run(layer, x)
        finally:
            mlp_checkpoint._loss_plan.reset(token)
        entries = [queue[0] for queues in plan.caches for queue in queues.values()]
        live[:] = [ref(entry.out) for entry in entries]
        return out, plan, entries[-1]

    for needed, dropped in ((2 * size, 0), (2 * size + 1, 1), (4 * size, 2), (9 * size, 3)):
        out, plan = forward()[:2]
        mlp_checkpoint._release_caches(plan.caches, x.device, needed)
        with _Count() as count:
            actual = torch.autograd.grad(out.sum(), x)[0]
        assert count.calls == dropped
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    # The first output dropped is still held here, so it frees nothing and a second one must go.
    out, plan, held = forward()
    mlp_checkpoint._release_caches(plan.caches, x.device, 2 * size + 1)
    assert [queue[0].out is None for queue in plan.caches[0].values()] == [False, True, True]
    del held
    # A released output still guards its frozen weight.
    with torch.no_grad():
        bases[-1].weight.add_(1)
    with pytest.raises(RuntimeError, match="mutated before checkpoint replay"):
        out.sum().backward()


def test_tiled_credit_requires_library_loss_methods():
    stock = sft.DistributedSFTTrainer
    trainer = stock.__new__(stock)
    trainer.compute_loss_func = None
    assert mlp_checkpoint._has_stock_loss(trainer)
    # A wrapper around the step receives the loss, not the logits.
    trainer.training_step = lambda *args: None
    assert mlp_checkpoint._has_stock_loss(trainer)
    trainer.compute_loss = lambda *args: None
    assert not mlp_checkpoint._has_stock_loss(trainer)
    del trainer.compute_loss
    trainer.compute_loss_func = lambda *args: None
    assert not mlp_checkpoint._has_stock_loss(trainer)

    class Custom(stock):
        @wraps(stock.compute_loss)
        def compute_loss(self, *args, **kwargs):
            return super().compute_loss(*args, **kwargs)

    trainer = Custom.__new__(Custom)
    trainer.compute_loss_func = None
    assert not mlp_checkpoint._has_stock_loss(trainer)


def test_phased_budget_requires_metrics_that_do_not_copy_logits(monkeypatch):
    monkeypatch.setattr(mlp_checkpoint.trl_utils, "_fused_logprob_entropy", object())
    stock = sft.DistributedSFTTrainer
    assert mlp_checkpoint._has_inplace_metrics(stock.__new__(stock))
    other = type("Other", (stock,), {"compute_loss": stock.compute_loss})
    assert not mlp_checkpoint._has_inplace_metrics(other.__new__(other))
    monkeypatch.setattr(mlp_checkpoint.trl_utils, "_fused_logprob_entropy", None)
    assert not mlp_checkpoint._has_inplace_metrics(stock.__new__(stock))


def test_batched_metrics_require_live_unwrapped_trainer_without_amp():
    model = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"]).bfloat16().train()
    outer = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", target_modules=["down_proj"]))

    class Trainer:
        args = SimpleNamespace(fp16=False)
        accelerator = SimpleNamespace(native_amp=False)
        model = model_wrapped = outer

    trainer = Trainer()
    mlp_checkpoint._install_compact_loss(model, trainer)
    known = partial(mlp_checkpoint._has_bf16_metrics, model)
    plans = []
    model.model.language_model.register_forward_pre_hook(lambda *_: plans.append(mlp_checkpoint._loss_plan.get()))
    ids = torch.arange(8).view(2, 4)
    assert outer(input_ids=ids, labels=ids, use_cache=False).logits.dtype == torch.bfloat16
    assert plans[-1].bf16_metrics
    for owner, flag in [(trainer.args, "fp16"), (trainer.accelerator, "native_amp")]:
        setattr(owner, flag, True)
        assert not known()
        setattr(owner, flag, False)
    trainer.model_wrapped = nn.Sequential(outer)
    assert not known()
    trainer.model_wrapped = outer
    outer.forward = partial(outer.forward)
    assert not known()
    del outer.forward
    assert known()
    del trainer
    assert not known()


def test_softcap_requires_more_than_one_tile():
    softcap = mlp_checkpoint.tiled_softcap
    assert not softcap.uses_multiple_tiles(softcap._ROWS - 1)
    assert not softcap.uses_multiple_tiles(softcap._ROWS)
    assert softcap.uses_multiple_tiles(softcap._ROWS + 1)


@pytest.mark.parametrize("batch", [1, 2])
def test_text_forward_keeps_varlen_metadata_and_respects_head_hooks(monkeypatch, batch):
    model = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"]).bfloat16().train()
    model.lm_head.requires_grad_(False)
    ids = torch.arange(8).repeat(batch, 1)
    options = {"input_ids": ids, "labels": ids, "use_cache": False, "output_hidden_states": True}
    native = model(**options)
    mlp_checkpoint._install_compact_loss(model)
    monkeypatch.setattr(mlp_checkpoint.tiled_softcap, "warmed_for", lambda *_: True)
    calls = []
    offsets = torch.arange(batch + 1, dtype=torch.int32) * 8
    metadata = {"cu_seq_lens_q": offsets, "cu_seq_lens_k": offsets, "max_length_q": 8, "max_length_k": 8}
    decoder = model.model.language_model
    forward = decoder.forward
    custom = object()

    def capture(*args, **kwargs):
        for name, value in metadata.items():
            assert kwargs.pop(name) is value
        if "custom_flag" in kwargs:
            assert kwargs.pop("custom_flag") is custom and mlp_checkpoint._loss_plan.get() is None
            kwargs["output_hidden_states"] = False
        return forward(*args, **kwargs)

    def cap(raw, scale, limit):
        calls.append(True)
        return (raw * scale / limit).tanh() * limit, ()

    def authorize(*_):
        plan = mlp_checkpoint._loss_plan.get()
        if plan is not None:
            assert not plan.stock_tiles  # No trainer vouches for what happens to the logits.
            plan.compact, plan.head_bytes, plan.spare = True, 5, 2

    released = []
    monkeypatch.setattr(mlp_checkpoint, "_release_caches", lambda caches, device, needed: released.append(needed))
    monkeypatch.setattr(decoder, "forward", capture)
    monkeypatch.setattr(mlp_checkpoint.tiled_softcap, "tiled_softcap", cap)
    with model.model.language_model.register_forward_pre_hook(authorize):
        monkeypatch.setattr(mlp_checkpoint.tiled_softcap, "_ROWS", ids.numel())
        single = model(**options, **metadata)
        torch.testing.assert_close(single.to_tuple(), native.to_tuple(), rtol=0, atol=0)
        assert not calls
        monkeypatch.setattr(mlp_checkpoint.tiled_softcap, "_ROWS", ids.numel() - 1)
        actual = model(**options, **metadata)
        torch.testing.assert_close(actual.to_tuple(), native.to_tuple(), rtol=0, atol=0)
        other = model(**options, **metadata, custom_flag=custom)
        assert other.hidden_states is None
        torch.testing.assert_close(other.logits, native.logits, rtol=0, atol=0)
        with model.lm_head.register_forward_hook(lambda *_: None):
            model(**options, **metadata)
        bias = nn.Parameter(torch.zeros_like(model.lm_head.weight[:, 0]))
        model.lm_head.bias = bias
        model(**options, **metadata).loss.backward()
        assert bias.grad is not None
    assert calls == [True] and released == [7]  # Checked once, before the tiled head.


def test_compact_loss_leaves_muse_logits_and_custom_loss_untouched():
    model = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"]).bfloat16().train()
    model.lm_head.requires_grad_(False)
    ids = torch.arange(8).view(1, -1)
    expected = model(ids, labels=ids, use_cache=False)
    mlp_checkpoint.install_mlp_checkpoint(model)
    assert model.loss_function is mlp_checkpoint.ForCausalLMLoss
    mlp_checkpoint._install_compact_loss(model)
    plans = []

    def authorize(decoder, args):
        plan = mlp_checkpoint._loss_plan.get()
        plans.append(plan)
        if plan is not None:
            plan.compact = True

    model.model.language_model.register_forward_pre_hook(authorize)
    actual = model(ids, labels=ids, use_cache=False)
    assert plans[-1].compact
    torch.testing.assert_close((actual.logits, actual.loss), (expected.logits, expected.loss), rtol=0, atol=0)
    scaled = model(ids, labels=ids, use_cache=False, num_items_in_batch=14)
    assert plans[-1] is None
    torch.testing.assert_close(scaled.loss, expected.loss / 2)
    model.loss_function = lambda *args, **kwargs: ids.sum()
    assert model(ids, labels=ids, use_cache=False).loss == ids.sum()
    assert plans[-1] is None
    assert mlp_checkpoint._loss_plan.get() is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
