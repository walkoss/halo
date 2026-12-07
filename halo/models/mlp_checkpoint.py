"""Selective checkpointing of frozen Muse Glimmer MLP projections on one device."""

from contextvars import ContextVar
from functools import partial, wraps
from types import MethodType
from weakref import ref

import torch
from peft.tuners.lora.layer import Linear
from torch import nn
from torch.utils.checkpoint import checkpoint, create_selective_checkpoint_contexts
from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerTextModel

from halo.models.gradient_checkpointing_plan import DENSE_BUDGET_FRACTION

_projection_modes = ContextVar("projection_modes", default=None)


def _linear(self, input):
    modes = _projection_modes.get()
    if modes is None or self not in modes:
        return nn.Linear.forward(self, input)
    # Restrict dispatch to the base projection, not the adapter or the rest of the decoder.
    with modes[self]:
        return nn.Linear.forward(self, input)


def _selective_checkpoint(original, projections):
    @wraps(original)
    def run(function, *args, **kwargs):
        save, replay = {}, {}
        for projection in projections:
            save[projection], replay[projection] = create_selective_checkpoint_contexts([torch.ops.aten.mm.default])
        passes = iter((save, replay))

        def forward(*inputs, **options):
            # A second backward on a retained graph has already consumed the cache.
            token = _projection_modes.set(next(passes, None))
            try:
                return function(*inputs, **options)
            finally:
                _projection_modes.reset(token)

        return original(forward, *args, **kwargs)

    run.projection_checkpoint = original
    run.projection_owner = ref(run)
    run.projections = projections
    return run


def _budget(config, tokens, device):
    free, capacity = torch.cuda.mem_get_info(device)
    available = free + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    # Reserve all decoder inputs and the unchunked loss (logits, log-softmax, and both gradients in fp32).
    working = tokens * (2 * config.hidden_size * config.num_hidden_layers + 4 * 4 * config.vocab_size)
    contraction_weights = 2 * config.hidden_size * config.intermediate_size * config.num_hidden_layers
    return min(contraction_weights, available - working - int(capacity * (1 - DENSE_BUDGET_FRACTION)))


def _plan(layers, tokens, budget, device):
    selected = {}
    # Equal GEMM work, but the contraction's result is narrower. Latest layers release their caches first.
    for name in ("down_proj", "gate_proj", "up_proj"):
        for layer in reversed(layers):
            adapter = getattr(getattr(layer, "mlp", None), name, None)
            if type(adapter) is not Linear or adapter.merged or adapter.disable_adapters or adapter.lora_variant:
                continue
            projection = getattr(adapter, "base_layer", None)
            if type(projection) is not nn.Linear or projection.bias is not None:
                continue
            weight = getattr(projection, "weight", None)
            if (
                type(weight) is not nn.Parameter
                or weight.requires_grad
                or weight.dtype != torch.bfloat16
                or weight.device != device
                or weight.shape != (projection.out_features, projection.in_features)
                or not weight.is_contiguous()
                or hasattr(projection, "_hf_hook")
                or projection._forward_hooks
                or projection._forward_pre_hooks
                or ("forward" in vars(projection) and getattr(projection.forward, "__func__", None) is not _linear)
            ):
                continue
            cost = tokens * projection.out_features * projection.weight.element_size()
            if cost <= budget:
                budget -= cost
                selected.setdefault(layer, []).append(projection)
    return selected


def _prepare(model, args, kwargs):
    if not model.training or not torch.is_grad_enabled():
        return
    layers = []
    for layer in model.layers:
        current = getattr(layer, "_gradient_checkpointing_func", None)
        owner = getattr(current, "projection_owner", None)
        if isinstance(owner, ref) and (installed := owner()) is not None:
            # functools.wraps copies attributes. Retire the old plan without removing someone else's wrapper.
            installed.projections.clear()
            if current is installed:
                current = layer._gradient_checkpointing_func = installed.projection_checkpoint
        if (
            getattr(layer, "gradient_checkpointing", False)
            and type(current) is partial
            and current.func is checkpoint
            and not current.args
            and current.keywords == {"use_reentrant": False}
        ):
            layers.append(layer)
    if not layers or len(layers) != len(model.layers) or torch.compiler.is_compiling():
        return
    inputs = kwargs.get("inputs_embeds")
    if inputs is None:
        inputs = args[0] if args else kwargs.get("input_ids")
    if type(inputs) is not torch.Tensor or not inputs.is_cuda or inputs.device != model.device:
        return
    if torch.distributed.is_initialized() and torch.distributed.get_world_size() != 1:
        return
    tokens = inputs.size(0) * inputs.size(1)
    budget = _budget(model.config, tokens, inputs.device)
    if budget <= 0:
        return
    for layer, projections in _plan(layers, tokens, budget, inputs.device).items():
        for projection in projections:
            projection.forward = MethodType(_linear, projection)
        layer._gradient_checkpointing_func = _selective_checkpoint(layer._gradient_checkpointing_func, projections)


def install_mlp_checkpoint(model: nn.Module) -> None:
    """Plan at decoder entry, after adapter injection and checkpoint enable, for each microbatch independently."""
    device = getattr(model, "device", None)
    if device is None or device.type != "cuda":
        return
    if any(type(p) is not nn.Parameter or p.device != device for p in model.parameters()):
        return
    if any(hasattr(m, "_hf_hook") for m in model.modules()):
        return
    for module in model.modules():
        if type(module) is MuseGlimmerTextModel and _prepare not in module._forward_pre_hooks.values():
            module.register_forward_pre_hook(_prepare, with_kwargs=True)
