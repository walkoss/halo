#!/usr/bin/env python
"""Frozen projections replay while adapter gradients and checkpoint boundaries stay intact."""

from functools import partial, wraps
from types import MethodType, SimpleNamespace

import pytest
import torch
from peft import LoraConfig, get_peft_model
from peft.tuners.lora.layer import Linear
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.checkpoint import checkpoint

from halo.kernels import logprobs
from halo.models import mlp_checkpoint
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model

pytestmark = pytest.mark.cpu


class _Count(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func == torch.ops.aten.mm.default and args[1].shape == (32, 8):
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


def test_prepare_preserves_a_wrapper_that_copied_checkpoint_attributes():
    original = partial(checkpoint, use_reentrant=False)
    installed = mlp_checkpoint._selective_checkpoint(original, [nn.Linear(8, 8)])

    @wraps(installed)
    def outer(*args, **kwargs):
        return installed(*args, **kwargs)

    layer = SimpleNamespace(gradient_checkpointing=True, _gradient_checkpointing_func=outer)
    model = SimpleNamespace(training=True, layers=[layer])
    mlp_checkpoint._prepare(model, (), {})
    assert layer._gradient_checkpointing_func is outer
    assert not installed.projections
    layer._gradient_checkpointing_func = installed
    mlp_checkpoint._prepare(model, (), {})
    assert layer._gradient_checkpointing_func is original


def test_budget_accounts_for_free_allocator_blocks_and_growth_of_loss_buffers(monkeypatch):
    config = SimpleNamespace(hidden_size=8, intermediate_size=32, num_hidden_layers=2, vocab_size=128)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (1000, 10000))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 8000)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 4000)
    assert mlp_checkpoint._budget(config, 1, 0) == 2 * (2 * 32 + 8) * 2
    assert mlp_checkpoint._budget(config, 2, 0) < 0
    # With ample headroom the planner can save more activations than there are contraction weights.
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (90000, 100000))
    plan = mlp_checkpoint._LossPlan(None, torch.zeros(1, 16))
    assert mlp_checkpoint._budget(config, 16, 0, plan) == 2 * 16 * (2 * 32 + 8) * 2
    assert not plan.compact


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

    class CustomLinear(nn.Linear):
        pass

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
    torch.testing.assert_close(
        torch.autograd.grad(-0.37 * actual, logits), torch.autograd.grad(-0.37 * expected, logits), rtol=0, atol=0
    )


def test_loss_budget_reserves_shifted_metrics_copy_and_checkpoint_workspace(monkeypatch):
    config = SimpleNamespace(hidden_size=8, intermediate_size=256, num_hidden_layers=2, vocab_size=128)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (16000, 20000))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 0)
    monkeypatch.setattr(logprobs, "LOGIT_CHUNK_ELEMENTS", 128)
    native = mlp_checkpoint._budget(config, 8, 0)
    for batch, bf16, saved in [(1, False, 8), (1, True, 8), (2, False, 4), (2, True, 8)]:
        plan = mlp_checkpoint._LossPlan(None, torch.zeros(batch, 8 // batch), bf16_metrics=bf16)
        assert mlp_checkpoint._budget(config, 8, 0, plan) == native + (8 * saved - 12) * 128
        assert plan.compact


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
    raise SystemExit(pytest.main([__file__]))
