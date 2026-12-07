"""Selective checkpointing of frozen Muse Glimmer decoder projections on one device."""

from collections import deque
from contextvars import ContextVar
from dataclasses import dataclass
from functools import partial, wraps
from types import MethodType
from weakref import ref

import torch
from peft import PeftModel, PeftModelForCausalLM
from peft.tuners.lora import LoraModel
from peft.tuners.lora.layer import Linear
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.checkpoint import checkpoint
from transformers.loss.loss_utils import ForCausalLMLoss
from transformers.models.muse_glimmer.modeling_muse_glimmer import (
    MuseGlimmerForConditionalGeneration,
    MuseGlimmerTextModel,
)

from halo.kernels.logprobs import LABEL_IGNORE_INDEX, logit_chunk_rows, next_token_logprobs
from halo.models.gradient_checkpointing_plan import DENSE_BUDGET_FRACTION

_LOSS_OVERRIDES = frozenset(("num_items_in_batch", "ignore_index", "shift_labels"))

_projection_pass = ContextVar("projection_pass", default=None)
_loss_plan = ContextVar("loss_plan", default=None)


@dataclass
class _LossPlan:
    decoder: nn.Module
    labels: torch.Tensor
    compact: bool = False
    bf16_metrics: bool = False


def _has_bf16_metrics(model):
    # Accelerate prepares the outer PEFT forward after installation. Check the live stack.
    trainer_ref = getattr(model, "_checkpoint_trainer", None)
    trainer = trainer_ref() if trainer_ref is not None else None
    if (
        trainer is None
        or trainer.args.fp16 is not False
        or getattr(trainer.accelerator, "native_amp", None) is not False
    ):
        return False
    outer = trainer.model_wrapped
    return (
        outer is trainer.model
        and type(outer) in (PeftModel, PeftModelForCausalLM)
        and type(outer.base_model) is LoraModel
        and outer.base_model.model is model
        and "forward" not in vars(outer)
        and "forward" not in vars(outer.base_model)
        and getattr(model.forward, "__func__", None) is _sft_forward
        and not nn.modules.module._global_forward_hooks
        and not any(m._forward_hooks for m in (outer, outer.base_model, model))
    )


def _causal_loss(logits, labels, vocab_size, *args, **kwargs):
    plan = _loss_plan.get()
    if plan is None or not plan.compact or labels is not plan.labels:
        return ForCausalLMLoss(logits, labels, vocab_size, *args, **kwargs)
    if (
        type(logits) is not torch.Tensor
        or logits.dtype != torch.bfloat16
        or logits.device != labels.device
        or logits.shape != (*labels.shape, vocab_size)
        or not logits.is_contiguous()
        or args
        or not _LOSS_OVERRIDES.isdisjoint(kwargs)
    ):
        raise RuntimeError(
            "Muse logits or loss options changed after budgeting for compact CE; "
            "use gradient_checkpointing_plan: auto to keep the native loss."
        )
    logps, mask = next_token_logprobs(logits, labels)
    # One class per row keeps the native NLL reduction and its backward scaling, even for an empty mask.
    targets = torch.where(mask, 0, LABEL_IGNORE_INDEX)
    return nn.functional.nll_loss(logps.reshape(-1, 1), targets.flatten(), ignore_index=LABEL_IGNORE_INDEX)


@wraps(MuseGlimmerForConditionalGeneration.forward)
def _sft_forward(self, *args, **kwargs):
    labels = kwargs.get("labels")
    head = self.lm_head
    plan = None
    if (
        self.training
        and torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
        and self.loss_function is _causal_loss
        and len(args) <= 1
        and "logits_to_keep" not in kwargs
        and _LOSS_OVERRIDES.isdisjoint(kwargs)
        and type(labels) is torch.Tensor
        and labels.ndim == 2
        and labels.dtype == torch.long
        and type(head) is nn.Linear
        and "forward" not in vars(head)
        and not head._forward_hooks
        and not head._forward_pre_hooks
        and type(head.weight) is nn.Parameter
        and head.weight.is_contiguous()
        and head.weight.dtype == torch.bfloat16
        and not head.weight.requires_grad
        and head.weight.device == labels.device
        and (not torch.is_autocast_enabled() or torch.get_autocast_dtype("cuda") == torch.bfloat16)
    ):
        plan = _LossPlan(
            self.model.language_model, labels, bf16_metrics=labels.size(0) > 1 and _has_bf16_metrics(self)
        )
    token = _loss_plan.set(plan)
    try:
        return MuseGlimmerForConditionalGeneration.forward(self, *args, **kwargs)
    finally:
        _loss_plan.reset(token)


def _install_compact_loss(model, trainer=None):
    model._checkpoint_trainer = ref(trainer) if trainer is not None else None
    if "forward" not in vars(model) and model.loss_function is ForCausalLMLoss:
        model.loss_function = _causal_loss
        model.forward = MethodType(_sft_forward, model)


class _ProjectionReplay(TorchDispatchMode):
    def __init__(self, matrix):
        super().__init__()
        self.matrix = matrix

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is torch.ops.aten.mm.default:
            return self.matrix
        return func(*args, **(kwargs or {}))


def _linear(self, input):
    state = _projection_pass.get()
    if state is None or (queue := state[0].get(self)) is None:
        return nn.Linear.forward(self, input)
    weight = self.weight
    device_type = weight.device.type
    supported = (
        type(input) is torch.Tensor
        and input.ndim in (2, 3)
        and input.is_contiguous()
        and input.dtype == weight.dtype
        and input.device == weight.device
        and self.bias is None
        and not weight.requires_grad
        and not torch.is_inference(weight)
        and torch.is_grad_enabled()
        and (not torch.is_autocast_enabled(device_type) or torch.get_autocast_dtype(device_type) == input.dtype)
    )
    if not state[1]:
        out = nn.Linear.forward(self, input)
        queue.append((out.detach(), out._version, weight, weight._version) if supported else None)
        return out
    if not queue:
        raise RuntimeError("Unexpected extra projection during checkpoint replay")
    entry = queue.popleft()
    if entry is None:
        return nn.Linear.forward(self, input)
    out, version, saved_weight, weight_version = entry
    if out._version != version or weight is not saved_weight or weight._version != weight_version:
        raise RuntimeError("Cached projection or frozen weight mutated before checkpoint replay")
    if (
        not supported
        or input.shape != (*out.shape[:-1], weight.size(1))
        or input.dtype != out.dtype
        or input.device != out.device
    ):
        raise RuntimeError("Projection input changed before checkpoint replay")
    # Intercept below autograd so mm still saves the transposed weight for the original backward.
    rows, wt = input.flatten(0, -2), weight.T
    with _ProjectionReplay(out.flatten(0, -2)):
        result = torch.mm(rows, wt)
    return result.view_as(out)


def _selective_checkpoint(original, projections):
    @wraps(original)
    def run(function, *args, **kwargs):
        queues = {projection: deque() for projection in projections}
        passes = iter(((queues, False), (queues, True)))

        def forward(*inputs, **options):
            # A second backward on a retained graph has already consumed the cache.
            token = _projection_pass.set(next(passes, None))
            try:
                return function(*inputs, **options)
            finally:
                _projection_pass.reset(token)

        return original(forward, *args, **kwargs)

    run.projection_checkpoint = original
    run.projection_owner = ref(run)
    run.projections = projections
    return run


def _budget(config, tokens, device, plan=None):
    free, capacity = torch.cuda.mem_get_info(device)
    available = free + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    # Reserve all decoder inputs and the unchunked loss (logits, log-softmax, and both gradients in fp32).
    working = tokens * (2 * config.hidden_size * config.num_hidden_layers + 4 * 4 * config.vocab_size)
    budget = available - working - int(capacity * (1 - DENSE_BUDGET_FRACTION))
    # Trade a second log-softmax for fewer MLP replays only when the native workspace
    # crowds out projection outputs. Their size, unlike the weight size, scales with tokens.
    mlp_bytes = 2 * tokens * config.num_hidden_layers * (config.hidden_size + 2 * config.intermediate_size)
    if plan is not None and budget < mlp_bytes:
        # bf16 logits + tanh and two bf16 gradient planes, or an fp32 metrics upcast.
        # A batched shifted copy fits within the backward reserve unless metrics upcast.
        plane_bytes = 8 if plan.labels.size(0) == 1 or plan.bf16_metrics else 12
        chunk = min(plan.labels.size(1), logit_chunk_rows(config.vocab_size))
        saved = config.vocab_size * ((16 - plane_bytes) * tokens - 12 * chunk)
        if saved > 0:
            plan.compact = True
            budget += saved
    return budget


def _plan(layers, tokens, budget, device):
    selected = {}
    # MLP contractions save the most GEMM work per byte. Spend leftover headroom on the larger
    # attention projections, not the narrow grouped-query K/V heads. Later layers release caches first.
    for block, name in (
        ("mlp", "down_proj"),
        ("mlp", "gate_proj"),
        ("mlp", "up_proj"),
        ("self_attn", "q_proj"),
        ("self_attn", "gate_proj"),
        ("self_attn", "o_proj"),
    ):
        for layer in reversed(layers):
            adapter = getattr(getattr(layer, block, None), name, None)
            if type(adapter) is Linear and not (adapter.merged or adapter.disable_adapters or adapter.lora_variant):
                projection = adapter.base_layer
            elif block == "self_attn" and name == "gate_proj":
                projection = adapter  # Glimmer's output gate need not carry an adapter.
            else:
                continue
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
    plan = _loss_plan.get()
    if plan is not None and not (
        plan.decoder is model
        and plan.labels.device == inputs.device
        and plan.labels.shape == inputs.shape[:2]
        and type(adapter := getattr(getattr(layers[0], "mlp", None), "down_proj", None)) is Linear
        and not (adapter.merged or adapter.disable_adapters or adapter.lora_variant)
    ):
        plan = None
    budget = _budget(model.config, tokens, inputs.device, plan)
    if budget <= 0:
        return
    for layer, projections in _plan(layers, tokens, budget, inputs.device).items():
        for projection in projections:
            if "forward" not in vars(projection):
                projection.forward = MethodType(_linear, projection)
        layer._gradient_checkpointing_func = _selective_checkpoint(layer._gradient_checkpointing_func, projections)


def install_mlp_checkpoint(model: nn.Module, *, trainer=None) -> None:
    """Plan at decoder entry, after adapter injection and checkpoint enable, for each microbatch independently."""
    device = getattr(model, "device", None)
    if device is None or device.type != "cuda":
        return
    if any(type(p) is not nn.Parameter or p.device != device for p in model.parameters()):
        return
    if any(hasattr(m, "_hf_hook") for m in model.modules()):
        return
    for module in model.modules():
        if type(module) is MuseGlimmerForConditionalGeneration:
            _install_compact_loss(module, trainer)
        if type(module) is MuseGlimmerTextModel and _prepare not in module._forward_pre_hooks.values():
            module.register_forward_pre_hook(_prepare, with_kwargs=True)
