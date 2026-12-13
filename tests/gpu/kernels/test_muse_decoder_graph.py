"""Whole-decoder replay, native dropout and gradient ownership across consecutive updates."""

import warnings
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from peft import LoraConfig, get_peft_model

from halo.models import mlp_checkpoint
from halo.models.centered_rms_norm import apply_centered_rms_norm, fuses_residuals
from halo.models.decoder_graph import DecoderGraph, capture_decoder
from halo.models.lora_projection import install_lora_projection
from tests.common.harness import gpu_test_main
from tests.common.tiny_models import TINY_MUSE_GLIMMER_FAMILY, tiny_family_model


@gpu_test_main(exact_world_size=1, partial_state=False, prefix="muse_decoder_graph")
def run(ctx):
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="The AccumulateGrad node's stream does not match")
        return _check(ctx)


def _check(ctx):
    torch.manual_seed(71)
    tiny = tiny_family_model(TINY_MUSE_GLIMMER_FAMILY)
    cfg = tiny.config.text_config
    cfg.head_dim = 128
    cfg.sliding_window = 128
    base = type(tiny)(tiny.config).to(ctx.device, torch.bfloat16)
    apply_centered_rms_norm(base)
    assert fuses_residuals(type(base.model.language_model.layers[0]).forward)
    targets = r".*language_model\.layers\.\d+\.(self_attn\.[qkvo]_proj|mlp\..*_proj)"
    model = get_peft_model(
        base,
        LoraConfig(r=64, lora_dropout=0.05, target_modules=targets, init_lora_weights=False),
        autocast_adapter_dtype=False,
    ).train()
    decoder = base.model.language_model
    cfg = decoder.config
    native = decoder.forward
    install_lora_projection(model)
    mlp_checkpoint.install_mlp_checkpoint(model)
    rng = torch.cuda.get_rng_state()
    if torch.cuda.get_device_capability()[0] >= 10:
        cfg._attn_implementation = "flash_attention_4"
        trainer = SimpleNamespace(
            args=SimpleNamespace(
                max_length=64, per_device_train_batch_size=1, gradient_accumulation_steps=1, fp16=False
            ),
            accelerator=SimpleNamespace(native_amp=False),
        )
        mlp_checkpoint._warm_decoder_graph(decoder, trainer)
    else:
        cfg._attn_implementation = "flash_attention_2"
        capture_decoder(decoder, 64, mlp_checkpoint._activation_checkpoint, mlp_checkpoint._has_decoder_hooks)
    assert torch.equal(rng, torch.cuda.get_rng_state())
    graph = decoder.forward.__self__
    assert isinstance(graph, DecoderGraph)
    if torch.cuda.memory.get_allocator_backend() == "native":
        assert graph.private_unused is not None and graph.private_unused > 0
    assert all(
        not t.requires_grad and t.grad_fn is None for t in (graph.input, graph.output, graph.grad_output, *graph.grads)
    )
    assert all(p.grad is None for p in graph.weights)
    assert graph.surface._is_training() and model.train() is model
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    bounds = torch.tensor([0, 64], device=ctx.device, dtype=torch.int32)
    opts = {
        "cu_seq_lens_q": bounds,
        "cu_seq_lens_k": bounds,
        "max_length_q": 64,
        "max_length_k": 64,
        "use_cache": False,
    }
    labels = torch.randint(cfg.vocab_size, (1, 64), device=ctx.device)
    x = torch.randn((1, 64, cfg.hidden_size), device=ctx.device, dtype=torch.bfloat16, requires_grad=True)

    def forward():
        return model(inputs_embeds=x, labels=labels, **opts)

    params = (x, *graph.weights)
    saved = []
    for i in range(2):
        rng = torch.cuda.get_rng_state()
        with patch.object(decoder, "forward", native):
            reference = forward()
            expected = torch.autograd.grad(reference.loss, params)
        after = torch.cuda.get_rng_state()
        torch.cuda.set_rng_state(rng)
        actual = forward()
        actual.loss.backward()
        grads = tuple(p.grad for p in params)
        for p in params:
            p.grad = None
        assert graph.replays == i + 1 and torch.equal(after, torch.cuda.get_rng_state())
        torch.testing.assert_close((actual.logits, grads), (reference.logits, expected), rtol=0, atol=0)
        saved.extend((g, g.clone()) for g in grads)
        with torch.no_grad():
            for param, grad in zip(params, grads, strict=True):
                param.add_(grad, alpha=-0.1)
    assert all(torch.equal(g, copy) for g, copy in saved)
    wrappers = tuple(layer._gradient_checkpointing_func for layer in decoder.layers)
    first = forward()
    if cfg._attn_implementation == "flash_attention_4":
        assert wrappers == tuple(layer._gradient_checkpointing_func for layer in decoder.layers)
    second = forward()
    assert graph.replays == 3
    torch.autograd.grad(second.loss, params)
    torch.autograd.grad(first.loss, params, retain_graph=True)
    with pytest.raises(RuntimeError, match="one first-order backward"):
        torch.autograd.grad(first.loss, params)
    with patch.object(mlp_checkpoint, "_budget", return_value=0):
        forward()
        assert graph.replays == 3
        assert all(not hasattr(layer._gradient_checkpointing_func, "activation") for layer in decoder.layers)
    adapter = decoder.layers[0].mlp.down_proj
    with adapter.register_forward_hook(lambda *_: None):
        forward()
    with patch.dict(adapter.scaling, default=adapter.scaling["default"] * 2):
        forward()
    a = adapter.lora_A["default"]
    # patch.object deletes and reinserts registered parameters, changing slot order.
    original = a.weight
    try:
        a.weight = torch.nn.Parameter(original.detach().clone())
        forward()
        assert graph.replays == 3
    finally:
        a.weight = original
    packed = torch.tensor([0, 32, 64], device=ctx.device, dtype=torch.int32)
    with patch.dict(
        opts,
        cu_seq_lens_q=packed,
        cu_seq_lens_k=packed,
        max_length_q=32,
        max_length_k=32,
        position_ids=torch.arange(32, device=ctx.device).repeat(2)[None],
    ):
        forward()
    assert graph.replays == 3
    with patch.dict(opts, position_ids=graph.positions + 1):
        forward()
        assert graph.replays == 3

    first = forward()
    assert graph.replays == 4
    unlabeled = model(inputs_embeds=x, **opts)
    assert graph.replays == 4 and graph.unchanged()
    assert all(mlp_checkpoint._plain_checkpoint(layer._gradient_checkpointing_func) for layer in decoder.layers)
    torch.autograd.grad(unlabeled.logits.sum(), params)
    torch.autograd.grad(first.loss, params)
    torch.autograd.grad(forward().loss, params)
    assert graph.replays == 5

    # Enough for a frozen down projection, but not the all-activation plan.
    with patch.object(mlp_checkpoint, "_budget", return_value=2 * 64 * cfg.hidden_size):
        partial = forward()
        assert graph.replays == 5 and graph.unchanged()
        assert all(mlp_checkpoint._plain_checkpoint(layer._gradient_checkpointing_func) for layer in decoder.layers)
        torch.autograd.grad(partial.loss, params)
    bad = forward()
    assert graph.replays == 6
    with torch.no_grad():
        graph.weights[0].add_(1)
    with pytest.raises(RuntimeError, match="changed before graph backward"):
        torch.autograd.grad(bad.loss, params)
    return {"checks": {"dropout_parity": True, "gradient_ownership": True, "lifetime": True, "adapter_guards": True}}


if __name__ == "__main__":
    run()
