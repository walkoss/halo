#!/usr/bin/env python
"""Frozen projections replay while adapter gradients and checkpoint boundaries stay intact."""

from functools import partial
from types import MethodType, SimpleNamespace

import pytest
import torch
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
            proj = nn.Module()
            proj.base_layer = nn.Linear(*shape, bias=False, dtype=torch.bfloat16).requires_grad_(False)
            setattr(layer.mlp, name, proj)
    a, b = layers
    budget = 2 * (8 + 8 + 32)
    assert mlp_checkpoint._plan(layers, 1, budget) == {
        a: [a.mlp.down_proj.base_layer],
        b: [b.mlp.down_proj.base_layer, b.mlp.gate_proj.base_layer],
    }
    assert mlp_checkpoint._plan(layers, 4, budget) == {b: [b.mlp.down_proj.base_layer]}
    b.mlp.down_proj.base_layer.requires_grad_(True)
    assert mlp_checkpoint._plan(layers, 4, budget) == {a: [a.mlp.down_proj.base_layer]}
    assert not mlp_checkpoint._plan(layers, 7, budget)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
