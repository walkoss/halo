#!/usr/bin/env python
"""Frozen projections replay while adapter gradients and checkpoint boundaries stay intact."""

from functools import partial, wraps
from types import MethodType, SimpleNamespace

import pytest
import torch
from peft import LoraConfig
from peft.tuners.lora.layer import Linear
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.checkpoint import checkpoint

from halo.models import mlp_checkpoint

pytestmark = pytest.mark.cpu


class _Count(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func == torch.ops.aten.mm.default and args[1].shape == (32, 8):
            self.calls += 1
        return func(*args, **(kwargs or {}))


def test_projection_replay_with_two_live_checkpoints():
    torch.manual_seed(47)
    base = nn.Linear(32, 8, bias=False).requires_grad_(False)
    adapter = nn.Sequential(nn.Linear(32, 2, bias=False), nn.Linear(2, 8, bias=False))
    x = torch.randn(2, 5, 32, requires_grad=True)
    original = partial(checkpoint, use_reentrant=False)

    def layer(x):
        return (base(x) + adapter(x)).square()

    def evaluate(run):
        out = run(layer, x) + run(layer, -x)
        return (out, *torch.autograd.grad(out.sum(), (x, *adapter.parameters())))

    with _Count() as eager:
        expected = evaluate(original)
    base.forward = MethodType(mlp_checkpoint._linear, base)
    with _Count() as cached:
        actual = evaluate(mlp_checkpoint._selective_checkpoint(original, [base]))
    assert (eager.calls, cached.calls) == (4, 2)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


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
    assert mlp_checkpoint._budget(config, 1, 0) == 2 * 8 * 32 * 2
    assert mlp_checkpoint._budget(config, 2, 0) < 0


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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
