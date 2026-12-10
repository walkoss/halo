"""CUDA loss and selective checkpoint replay against native dense LoRA autograd."""

from copy import deepcopy
from functools import partial
from tempfile import TemporaryDirectory
from types import MethodType
from unittest.mock import patch

import pytest
import torch
from liger_kernel.transformers import swiglu
from peft import LoraConfig, PeftModel, get_peft_model
from peft.tuners.lora.layer import Linear
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils._python_dispatch import TorchDispatchMode
from transformers.loss.loss_utils import ForCausalLMLoss

from halo.kernels import logprobs, lora_projection, rounded_swiglu
from halo.kernels.rounded_swiglu import RoundedSwiGLU, supports_rounded_swiglu
from halo.models import mlp_checkpoint
from halo.models.lora_projection import install_lora_projection
from tests.common.harness import gpu_test_main, record_check
from tests.common.tiny_models import TINY_DENSE_FAMILY, TINY_MUSE_GLIMMER_FAMILY, tiny_family_model


def _compact_loss(device):
    vocab = 202048
    logits = torch.randn(2, 19, vocab, device=device, dtype=torch.bfloat16, requires_grad=True)
    labels = torch.randint(vocab, (2, 38), device=device)[:, 1::2]
    labels[0] = -100
    labels[1, 8:10] = -100
    labels[1, -1] = vocab - 1
    expected = ForCausalLMLoss(logits, labels, vocab)
    token = mlp_checkpoint._loss_plan.set(mlp_checkpoint._LossPlan(None, labels, compact=True))
    try:
        with patch.object(logprobs, "LOGIT_CHUNK_ELEMENTS", 8 * vocab):
            actual = mlp_checkpoint._causal_loss(logits, labels, vocab)
    finally:
        mlp_checkpoint._loss_plan.reset(token)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(
        torch.autograd.grad(-0.37 * actual, logits), torch.autograd.grad(-0.37 * expected, logits), rtol=0, atol=0
    )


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
        patch.object(mlp_checkpoint, "next_token_logprobs", wraps=logprobs.next_token_logprobs) as compact,
    ):
        actual, cached_calls = evaluate()
        assert compact.call_count == 1 and compact.call_args.args[1] is batches[1]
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

    torch.testing.assert_close(evaluate(cached, 1), evaluate(original, 2), rtol=0, atol=0)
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
    torch.testing.assert_close(higher, expected, rtol=0, atol=0)
    for projection in (gate, up):
        out = RoundedSwiGLU.apply(gate, up)
        with torch.no_grad():
            projection.zero_()
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            torch.autograd.grad(out, (gate, up), dy)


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
        outputs = [model(input_ids=ids, labels=ids, use_cache=False) for _ in range(3)]
        results = [(o.logits.detach(), o.loss.detach(), torch.autograd.grad(o.loss, params)) for o in outputs]
        return results, torch.cuda.get_rng_state(device)

    expected = evaluate()
    mlp_checkpoint.install_mlp_checkpoint(base)
    tokens = ids.numel()
    contractions = 2 * tokens * decoder.config.hidden_size * len(decoder.layers)
    caches = mlp_checkpoint._plan(decoder.layers[:-1], tokens, 1 << 30, ids.device)
    mixed = 2 * tokens * (sum(p.out_features for ps in caches.values() for p in ps) + 7 * config.r)
    mixed += 2 * mlp_checkpoint._activation_bytes(decoder.config, tokens)
    with (
        patch.object(mlp_checkpoint, "_budget", side_effect=[1 << 30, mixed, contractions]),
        patch.object(rounded_swiglu._swiglu, "run", wraps=rounded_swiglu._swiglu.run) as kernel,
    ):
        actual = evaluate()
        layers = len(decoder.layers)
        # All three graphs launch once per layer; only whole-layer checkpoints replay.
        forwards = sum(call.args[2] is None for call in kernel.call_args_list)
        assert forwards == 3 * layers + (layers - 1) + layers
        assert kernel.call_count - forwards == 3 * layers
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
    record_check(checks, "compact_loss", partial(_compact_loss, ctx.device))
    record_check(checks, "peft_replay", partial(_replay, ctx.device))
    record_check(checks, "tuned_replay", partial(_tuned_replay, ctx.device))
    record_check(checks, "rounded_gate", partial(_rounded_gate, ctx.device))
    record_check(checks, "activation_boundary", partial(_activation, ctx.device))
    record_check(checks, "qwen_activation", partial(_qwen_activation, ctx.device))
    return {"checks": checks}


if __name__ == "__main__":
    run()
