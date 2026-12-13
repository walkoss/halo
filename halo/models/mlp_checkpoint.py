"""Memory-budgeted decoder checkpoints for dense LoRA on one device."""

import sys
from collections import deque
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import partial, wraps
from types import FunctionType, MethodType
from weakref import ref

import torch
from liger_kernel.transformers import swiglu
from peft import PeftModel, PeftModelForCausalLM
from peft.tuners.lora import LoraModel
from peft.tuners.lora.layer import Linear
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.checkpoint import checkpoint
from transformers.activations import SiLUActivation
from transformers.loss.loss_utils import ForCausalLMLoss
from transformers.modeling_utils import slice_logits_to_keep
from transformers.models.muse_glimmer.modeling_muse_glimmer import (
    MuseGlimmerCausalLMOutputWithPast,
    MuseGlimmerForConditionalGeneration,
    MuseGlimmerModel,
    MuseGlimmerTextAttention,
    MuseGlimmerTextDecoderLayer,
    MuseGlimmerTextMLP,
    MuseGlimmerTextModel,
)
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3Attention,
    Qwen3DecoderLayer,
    Qwen3ForCausalLM,
    Qwen3MLP,
    Qwen3Model,
)
from trl.trainer import utils as trl_utils

from halo.kernels import selected_logprobs, tiled_softcap
from halo.kernels.logprobs import LABEL_IGNORE_INDEX, logit_chunk_rows, next_token_targets
from halo.kernels.native_dropout import warm_fused_dropout
from halo.kernels.rounded_swiglu import RoundedSwiGLU, supports_rounded_swiglu, warm_rounded_swiglu
from halo.models.centered_rms_norm import fuse_residual_norms, fuses_residuals
from halo.models.decoder_graph import DecoderGraph, capture_decoder
from halo.models.gradient_checkpointing_plan import DENSE_BUDGET_FRACTION
from halo.models.head_transform import MuseHeadTransform
from halo.models.lora_projection import CachedProjection, ProjectionScope, joined_input


def _stock_forward(cls, *, transformers_decorators=False):
    # A pre-import wrapper can copy the method's metadata, but not its code origin via wraps.
    original = forward = vars(cls).get("forward")
    while transformers_decorators and isinstance(forward, FunctionType) and hasattr(forward, "__wrapped__"):
        if not forward.__globals__.get("__name__", "").startswith("transformers."):
            return None
        forward = forward.__wrapped__
    if (
        isinstance(forward, FunctionType)
        and not hasattr(forward, "__wrapped__")
        and forward.__module__ == cls.__module__
        and forward.__qualname__ == forward.__code__.co_qualname == f"{cls.__qualname__}.forward"
        and forward.__code__.co_filename == getattr(sys.modules.get(cls.__module__), "__file__", None)
    ):
        return original
    return None


_DECODER_FORWARDS = tuple(
    (cls, cls.forward)
    for cls in (MuseGlimmerTextModel, MuseGlimmerTextDecoderLayer, MuseGlimmerTextAttention, MuseGlimmerTextMLP)
)
_QWEN_FORWARDS = tuple(
    (cls, cls.forward) for cls in (Qwen3Model, Qwen3DecoderLayer, Qwen3Attention, Qwen3MLP, swiglu.LigerSwiGLUMLP)
)
_MUSE_FORWARD = _stock_forward(MuseGlimmerForConditionalGeneration, transformers_decorators=True)
_MUSE_BACKBONE_FORWARD = _stock_forward(MuseGlimmerModel, transformers_decorators=True)
_LINEAR_FORWARD = _stock_forward(nn.Linear)
_TEXT_OPTIONS = frozenset(
    (
        "output_attentions",
        "output_hidden_states",
        "cu_seq_lens_q",
        "cu_seq_lens_k",
        "max_length_q",
        "max_length_k",
        "seq_idx",
    )
)
_TEXT_KWARGS = _TEXT_OPTIONS.union(
    ("input_ids", "labels", "attention_mask", "position_ids", "use_cache", "inputs_embeds", "return_dict")
)
_MUSE_ATTENTION_FORWARD = MuseGlimmerTextAttention.forward
_MUSE_MLP_FORWARD = _stock_forward(MuseGlimmerTextMLP)
_SILU_FORWARD = _stock_forward(SiLUActivation)
_LOSS_OVERRIDES = frozenset(("num_items_in_batch", "ignore_index", "shift_labels"))
_CACHE_ORDER = (
    ("mlp", "down_proj"),
    ("mlp", "gate_proj"),
    ("mlp", "up_proj"),
    ("self_attn", "q_proj"),
    ("self_attn", "gate_proj"),
    ("self_attn", "o_proj"),
)

# Device share left unplanned once each phase of a tiled step is charged in full. Half covers allocator fragmentation
# and is checked again at run time; half absorbs drift in estimates, other processes and later allocations.
_PHASED_SLACK = 0.075

_activation_pass = ContextVar("activation_pass", default=None)
_loss_plan = ContextVar("loss_plan", default=None)


@dataclass
class _LossPlan:
    decoder: nn.Module
    labels: torch.Tensor
    compact: bool = False
    bf16_metrics: bool = False
    stock_tiles: bool = False
    phased: bool = False
    head_bytes: int = 0
    spare: int = 0
    caches: list = field(default_factory=list)


def _has_stock_loss(trainer):
    # Library compute_loss methods return only the loss to training_step, so a wrapper there never holds the logits.
    owners = [vars(cls)["compute_loss"] for cls in type(trainer).__mro__ if "compute_loss" in vars(cls)]
    return (
        trainer.compute_loss_func is None
        and "compute_loss" not in vars(trainer)
        and all(
            getattr(f, "__globals__", {}).get("__name__", "").partition(".")[0] in ("halo", "trl", "transformers")
            for f in owners
        )
    )


def _has_inplace_metrics(trainer):
    # SFT metrics read a shifted view of the logits. Only the fused entropy kernel takes its strides without a copy.
    owner = next(cls for cls in type(trainer).__mro__ if "compute_loss" in vars(cls))
    return (
        owner.__module__ in ("halo.trainers.sft", "trl.trainer.sft_trainer")
        and getattr(trl_utils, "_fused_logprob_entropy", None) is not None
    )


def _has_expandable_pool(device):
    """Only expandable segments let the allocator unmap free pages inside a segment when the device runs short."""
    if device.type != "cuda" or torch.cuda.memory.get_allocator_backend() != "native":
        return False
    segments = [s for s in torch.cuda.memory_snapshot(include_traces=False) if s.get("device") == device.index]
    return bool(segments) and all(s.get("is_expandable") is True for s in segments)


def _release_caches(caches, device, needed):
    """Drop projection outputs, which replay recomputes exactly, until ``needed`` bytes are available."""

    def available():
        free, _ = torch.cuda.mem_get_info(device)
        return free + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)

    # Backward reaches the first layers last, so their caches would stay live longest.
    for queue in (q for queues in caches for q in reversed(queues.values())):
        for i in range(len(queue)):
            # Measure after every drop: an output that something else still holds frees nothing.
            if available() >= needed:
                return
            if queue[i] is not None:
                # Keep the weight and adapter stamps, so that replay still rejects a mutation.
                queue[i] = queue[i]._replace(out=None)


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


def _keeps_graph(ctx):
    # maybe_clear_saved_tensors clears them only in a backward that will not retain the graph.
    try:
        return bool(ctx.saved_tensors)
    except RuntimeError:
        return False


class _SelectedLogprobs(torch.autograd.Function):
    """Replay native fp32 log-softmax directly into one contiguous bf16 logits gradient."""

    @staticmethod
    def forward(ctx, logits, indices, rows, direct_nll=False, replay=None):
        ctx.rows = rows
        ctx.direct_nll = direct_nll
        values, peaks = selected_logprobs.selected_logprobs(logits, indices, rows)
        tiles = ()
        if replay is not None and peaks is not None:
            public, tiles, ctx.cap, ctx.caches, ctx.spare = replay
            ctx.public, ctx.version = ref(public), public._version
            logits = None
        ctx.save_for_backward(logits, indices, peaks, *tiles)
        return values

    @staticmethod
    def backward(ctx, grad):
        logits, indices, peaks, *tiles = ctx.saved_tensors
        if tiles:
            public = ctx.public()
            if public is not None and public._version != ctx.version:
                raise RuntimeError("Muse logits were modified in place before loss backward.")
            # Logits still held already count as allocated. From here backward adds at most three bf16 planes and a
            # tile, even if the caller keeps the logits gradient or the graph: both gradients, and their concatenation.
            # A phased plan knows the library loss dropped the logits, so a single-use graph adds only the first gradient.
            planes = 3
            if ctx.spare and public is None:
                ctx.maybe_clear_saved_tensors()
                planes = 3 if _keeps_graph(ctx) else 1
            vocab = tiles[0].size(1)
            needed = 2 * planes * len(grad) * vocab + tiled_softcap.tile_bytes(vocab) + ctx.spare
            _release_caches(ctx.caches, grad.device, needed)
            if not torch.is_grad_enabled():
                dx = selected_logprobs.tiled_logprobs_backward(tiles, indices, peaks, grad, ctx.cap)
                return dx, None, None, None, None
            # Keep the public edge for Hessians w.r.t. logits. If it expired, the same tanh
            # outputs still connect the reconstructed logits to the original projection.
            logits = public.flatten(0, -2) if public is not None else torch.cat(tiles) * ctx.cap
        if not ctx.direct_nll:
            # Gather adds into zero (CUDA atomics can flush subnormals); NLL assigns directly.
            # One class per row preserves native scatter_add_ dispatch without a vocabulary plane.
            grad = torch.zeros_like(grad).scatter_add_(1, torch.zeros_like(indices), grad)
        if peaks is not None and not torch.is_grad_enabled():
            return selected_logprobs.selected_logprobs_backward(logits, indices, peaks, grad), None, None, None, None
        out = torch.empty_like(logits)
        # Only the selected column changes. A higher-order graph needs each upstream tile intact.
        scratch = None if torch.is_grad_enabled() else grad.new_zeros((ctx.rows, logits.size(1)))
        for start in range(0, logits.size(0), ctx.rows):
            tile = slice(start, start + ctx.rows)
            logps = logits[tile].float().log_softmax(-1)
            upstream = torch.zeros_like(logps) if scratch is None else scratch[: logps.size(0)]
            upstream.scatter_(1, indices[tile], grad[tile])
            out[tile].copy_(torch.ops.aten._log_softmax_backward_data(upstream, logps, -1, torch.float32))
            if scratch is not None:
                upstream.scatter_(1, indices[tile], 0.0)
            del logps, upstream
        return out, None, None, None, None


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
            "unset HALO_MUSE_REPLAY before launching SFT to keep the native loss."
        )
    shifted = next_token_targets(labels).reshape(-1, 1)
    ignored = shifted == LABEL_IGNORE_INDEX
    rows = min(labels.size(1), logit_chunk_rows(vocab_size))
    logps = _SelectedLogprobs.apply(
        logits.view(-1, vocab_size), shifted.masked_fill(ignored, 0), rows, True, kwargs.get("_replay")
    )
    # One class per row keeps the native NLL reduction and its backward scaling, even for an empty mask.
    targets = torch.where(ignored, LABEL_IGNORE_INDEX, 0)
    return nn.functional.nll_loss(logps, targets.flatten(), ignore_index=LABEL_IGNORE_INDEX)


def _has_frozen_head(model, labels):
    head = model.lm_head
    return (
        type(head) is nn.Linear
        and nn.Linear.forward is _LINEAR_FORWARD
        and "forward" not in vars(head)
        and head.bias is None
        and not head._compiled_call_impl
        and not hasattr(head, "_hf_hook")
        and not (head._forward_hooks or head._forward_pre_hooks or head._backward_hooks or head._backward_pre_hooks)
        and type(head.weight) is nn.Parameter
        and head.out_features == model.config.text_config.vocab_size
        and head.weight.shape == (head.out_features, head.in_features)
        and head.weight.is_contiguous()
        and head.weight.dtype == torch.bfloat16
        and not head.weight.requires_grad
        and head.weight.device == labels.device
    )


def _text_forward(model, plan, transform, input_ids, labels, return_dict=None, **kwargs):
    trainer_ref = getattr(model, "_checkpoint_trainer", None)
    plan.stock_tiles = (
        tiled_softcap.uses_multiple_tiles(labels.numel())
        and _has_bf16_metrics(model)
        and _has_stock_loss(trainer := trainer_ref())
    )
    plan.phased = plan.stock_tiles and model._expandable_pool and _has_inplace_metrics(trainer)
    outputs = model.model(input_ids=input_ids, **kwargs)
    hidden = slice_logits_to_keep(outputs.last_hidden_state, 0)
    options = {k: v for k, v in kwargs.items() if k in _TEXT_OPTIONS}
    if plan.compact and (model.loss_function is not _causal_loss or not _has_frozen_head(model, labels)):
        raise RuntimeError("Muse head or loss changed after budgeting for compact CE; unset HALO_MUSE_REPLAY.")
    if plan.compact and tiled_softcap.uses_multiple_tiles(labels.numel()):
        if plan.spare:
            _release_caches(plan.caches, labels.device, plan.head_bytes + plan.spare)
        logits, tiles = tiled_softcap.tiled_softcap(model.lm_head(hidden), transform.logit_scale, transform.softcap)
        options["_replay"] = logits, tiles, transform.softcap, plan.caches, plan.spare
    else:
        logits = transform.scale_logits(model.lm_head(hidden))
    return MuseGlimmerCausalLMOutputWithPast(
        loss=model.loss_function(logits, labels, model.config.text_config.vocab_size, **options),
        logits=logits,
        cache=outputs.cache,
        hidden_states=outputs.hidden_states,
        attentions=outputs.attentions,
        image_outputs=outputs.image_outputs,
        video_outputs=outputs.video_outputs,
    )


@wraps(MuseGlimmerForConditionalGeneration.forward)
def _sft_forward(self, *args, **kwargs):
    labels = kwargs.get("labels")
    backbone = self.model
    plan = None
    if (
        self.training
        and torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
        and self.loss_function is _causal_loss
        and len(args) <= 1
        and kwargs.keys() <= _TEXT_KWARGS
        and MuseGlimmerForConditionalGeneration.forward is _MUSE_FORWARD
        and type(backbone) is MuseGlimmerModel
        and MuseGlimmerModel.forward is _MUSE_BACKBONE_FORWARD
        and "forward" not in vars(backbone)
        and not (
            backbone._forward_hooks
            or backbone._forward_pre_hooks
            or backbone._backward_hooks
            or backbone._backward_pre_hooks
        )
        and not _has_global_hooks()
        and type(labels) is torch.Tensor
        and labels.ndim == 2
        and labels.dtype == torch.long
        and _has_frozen_head(self, labels)
        and (not torch.is_autocast_enabled() or torch.get_autocast_dtype("cuda") == torch.bfloat16)
    ):
        plan = _LossPlan(
            self.model.language_model, labels, bf16_metrics=labels.size(0) > 1 and _has_bf16_metrics(self)
        )
    token = _loss_plan.set(plan)
    try:
        if (
            plan is not None
            and not args
            and type(kwargs.get("input_ids")) is torch.Tensor
            and kwargs.get("inputs_embeds") is None
            and self.config.return_dict
            and (kwargs.get("return_dict") is None or kwargs["return_dict"] is True)
        ):
            transform = MuseHeadTransform.transform(self.config)
            if tiled_softcap.warmed_for(
                labels.device, self.lm_head.out_features, transform.logit_scale, transform.softcap
            ):
                return _text_forward(self, plan, transform, **kwargs)
        return MuseGlimmerForConditionalGeneration.forward(self, *args, **kwargs)
    finally:
        _loss_plan.reset(token)


def _install_compact_loss(model, trainer=None):
    model._checkpoint_trainer = ref(trainer) if trainer is not None else None
    if "forward" not in vars(model) and model.loss_function is ForCausalLMLoss:
        vocab = model.model.language_model.config.vocab_size
        model._expandable_pool = _has_expandable_pool(model.device)
        selected_logprobs.warm_selected_logprobs(model.device, vocab)
        transform = MuseHeadTransform.transform(model.config)
        tiled_softcap.warm_tiled_softcap(model.device, vocab, transform.logit_scale, transform.softcap)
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


def _linear(self, input, *, tuned=False):
    state = ProjectionScope.replay.get()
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
        queue.append(CachedProjection(out.detach(), out._version, weight, weight._version) if supported else None)
        return out
    if not queue:
        raise RuntimeError("Unexpected extra projection during checkpoint replay")
    entry = queue.popleft()
    if entry is None:
        return nn.Linear.forward(self, input)
    out, version, saved_weight, weight_version, adapter = entry
    if tuned != (adapter is not None):
        raise RuntimeError("LoRA adapter changed before checkpoint replay")
    released = out is None
    if weight is not saved_weight or weight._version != weight_version or not (released or out._version == version):
        raise RuntimeError("Cached projection or frozen weight mutated before checkpoint replay")
    if released:
        return nn.Linear.forward(self, input)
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


def _gated_activation(act, gate, up):
    return act(gate) * up


def _liger_activation(gate, up):
    # Liger overwrites both inputs during backward. Keep checkpoint inputs intact for a retained graph.
    if _activation_pass.get() is None:
        gate, up = gate.clone(), up.clone()
    return swiglu._swiglu_dispatch(gate, up)


def _has_global_hooks():
    hooks = nn.modules.module
    return bool(
        hooks._global_forward_hooks
        or hooks._global_forward_pre_hooks
        or hooks._global_backward_hooks
        or hooks._global_backward_pre_hooks
    )


def _has_plain_silu(act):
    return (
        type(act) is SiLUActivation
        and SiLUActivation.forward is _SILU_FORWARD
        and "forward" not in vars(act)
        and SiLUActivation.__call__ is nn.Module.__call__
        and getattr(act._call_impl, "__func__", None) is nn.Module._call_impl
        and act._compiled_call_impl is None
        and not (act._forward_hooks or act._forward_pre_hooks or act._backward_hooks or act._backward_pre_hooks)
        and not _has_global_hooks()
    )


def _rounded_down(down, gate, up, remat):
    gated = RoundedSwiGLU.apply(gate, up)
    if not remat:
        with joined_input(gated, _single_readers(down)) as gated:
            return down(gated)
    scope = ProjectionScope.down.set((down, gated, gate, up))
    try:
        return down(gated)
    finally:
        ProjectionScope.down.reset(scope)


def _single_readers(*layers):
    """Return the layers if each frozen base reads its input exactly once, else none."""
    for layer in layers:
        base = getattr(layer, "base_layer", None)
        if type(base) is not nn.Linear or (
            "forward" in vars(base) and getattr(base.forward, "__func__", None) is not _linear
        ):
            return ()
    return layers


def _attention_forward(self, hidden_states, *args, **kwargs):
    native = type(self).forward
    planned = _activation_pass.get() is not None and native is _MUSE_ATTENTION_FORWARD
    # The stock forward reads its input for Q, K and V in this order, then for the output gate.
    layers = _single_readers(self.q_proj, self.k_proj, self.v_proj) if planned else ()
    with joined_input(hidden_states, layers) as x:
        return native(self, x, *args, **kwargs)


def _bind_attention(layer):
    module = getattr(layer, "self_attn", None)
    if type(module) is MuseGlimmerTextAttention and "forward" not in vars(module):
        module.forward = MethodType(_attention_forward, module)


def _mlp_forward(self, x):
    state = _activation_pass.get()
    native = getattr(self, "_checkpoint_mlp_forward", type(self).forward)
    if state is None or state[0] is not self or not self.training:
        return native(self, x)
    boundary = state[1]
    muse = type(self) is MuseGlimmerTextMLP
    if muse and native is not _MUSE_MLP_FORWARD:
        return native(self, x)
    act = self.act_fn if muse else None
    if muse and not _has_plain_silu(act):
        # A late hook or custom activation must run before up-projection dropout.
        gate = self.gate_proj(x)
        activated = act(gate) if boundary is None else boundary(act, gate)
        return self.down_proj(activated * self.up_proj(x))
    with joined_input(x, _single_readers(self.gate_proj, self.up_proj) if muse else ()) as x:
        gate, up = self.gate_proj(x), self.up_proj(x)
    if boundary is not None and not (gate.requires_grad and up.requires_grad):
        raise RuntimeError("MLP expansions stopped training after planning activation checkpointing")
    if native is swiglu.LigerSwiGLUMLP.forward:
        return self.down_proj(boundary(_liger_activation, gate, up))
    if muse and supports_rounded_swiglu(gate, up):
        return _rounded_down(self.down_proj, gate, up, boundary is not None and bool(ProjectionScope.shared.get()))
    if boundary is None:
        return self.down_proj(_gated_activation(self.act_fn, gate, up))
    return self.down_proj(boundary(_gated_activation, self.act_fn, gate, up))


def _selective_checkpoint(original, projections, *, activation=None, replay_mlp=None, admit=None, shared=()):
    @wraps(original)
    def run(function, *args, **kwargs):
        current = owner()
        if current.admit is not None:
            promote = current.admit()
            current.admit = None
            if promote and replay_mlp is not None:
                current.activation = replay_mlp
                projections.clear()
        if (mlp := current.activation) is not None:
            token = _activation_pass.set((mlp, original))
            scope = ProjectionScope.shared.set(shared)
            try:
                return function(*args, **kwargs)
            finally:
                ProjectionScope.shared.reset(scope)
                _activation_pass.reset(token)
        queues = {projection: deque() for projection in projections}
        if queues and (plan := _loss_plan.get()) is not None:
            plan.caches.append(queues)
        passes = iter(((queues, False), (queues, True)))
        # Capture this graph's boundary before another microbatch retires the plan.
        whole = (replay_mlp, None) if queues and replay_mlp is not None else None

        def forward(*inputs, **options):
            # A second backward on a retained graph has already consumed the cache.
            token = ProjectionScope.replay.set(next(passes, None))
            scope = _activation_pass.set(whole)
            try:
                return function(*inputs, **options)
            finally:
                _activation_pass.reset(scope)
                ProjectionScope.replay.reset(token)

        return original(forward, *args, **kwargs)

    run.projection_checkpoint = original
    run.projection_owner = owner = ref(run)
    run.activation = activation
    run.admit = admit
    run.projections = projections
    return run


def _budget(config, tokens, device, plan=None, graph=None):
    free, capacity = torch.cuda.mem_get_info(device)
    available = free + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    if graph is not None:
        available = free if graph.private_unused is None else max(free, available - graph.private_unused)
    # Reserve all decoder inputs and the unchunked loss (logits, log-softmax, and both gradients in fp32).
    working = tokens * (2 * config.hidden_size * config.num_hidden_layers + 4 * 4 * config.vocab_size)
    budget = available - working - int(capacity * (1 - DENSE_BUDGET_FRACTION))
    # A warmed row-peak backward avoids a second log-softmax. Without it, pay for
    # replay only when the native workspace crowds out MLP projection outputs.
    mlp_bytes = 2 * tokens * config.num_hidden_layers * (config.hidden_size + 2 * config.intermediate_size)
    if plan is not None and (budget < mlp_bytes or selected_logprobs.warmed_for(device, config.vocab_size)):
        # bf16 logits + tanh and two bf16 gradient planes, or an fp32 metrics upcast.
        # A batched shifted copy fits within the backward reserve unless metrics upcast.
        plane_bytes = 8 if plan.labels.size(0) == 1 or plan.bf16_metrics else 12
        chunk = min(plan.labels.size(1), logit_chunk_rows(config.vocab_size))
        scratch = 12 * chunk * config.vocab_size
        if plan.stock_tiles and _activation_bytes(config, tokens) >= 2 * tokens * config.vocab_size:
            # Tiled softcap backward frees each tanh tile as it writes the second gradient, so that plane is never extra.
            # Logits and a shifted metrics copy stay charged. If a caller defeats the trade, loss backward drops caches
            # and the decoder-layer reserve still covers the plane.
            plane_bytes, scratch = 6, max(scratch, tiled_softcap.tile_bytes(config.vocab_size))
        saved = config.vocab_size * (16 - plane_bytes) * tokens - scratch
        if saved > 0:
            plan.compact = True
            # Model storage and the compact loss workspace are already accounted for.
            # Reserve slack on the remaining pool, with room for one transient decoder layer.
            remaining = available - working + saved
            reserve = max(int(remaining * (1 - DENSE_BUDGET_FRACTION)), _activation_bytes(config, tokens))
            budget = max(budget + saved, remaining - reserve)
            if plan.phased and plane_bytes == 6:
                # Replay starts after both vocabulary planes are freed, so charge the larger phase, not their sum.
                # The final norm also keeps its fp32 input and its output live through the loss.
                plan.head_bytes = 4 * tokens * config.vocab_size + scratch
                inputs = 2 * tokens * config.hidden_size * (config.num_hidden_layers + 3)
                peak = max(plan.head_bytes, _activation_bytes(config, tokens))
                slack = int(capacity * _PHASED_SLACK)
                if (phased := available - inputs - peak - slack) > budget:
                    budget, plan.spare = phased, slack // 2
    return budget


def _plan(layers, tokens, budget, device):
    selected = {}
    # MLP contractions save the most GEMM work per byte. Spend leftover headroom on the larger
    # attention projections, not the narrow grouped-query K/V heads. Later layers release caches first.
    for block, name in _CACHE_ORDER:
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


def _activation_bytes(config, tokens):
    """Retained bytes per layer beyond its input, before adapter rank buffers."""
    h, i = config.hidden_size, config.intermediate_size
    heads, kv = config.num_attention_heads, config.num_key_value_heads
    q, k = config.head_dim * heads, config.head_dim * kv
    # Four residual norms and Q/K norms, including eager fp32 inputs and inverse RMS.
    norms = 4 * (4 * h + q + k + 4 + heads + kv)
    # Q/K/V, attention output and sigmoid gate, layout/rotary copies, fp32 log-sum-exp.
    attention = 2 * (6 * q + 4 * k) + 4 * heads
    # Both expansions, residual stream, and seven independent A inputs with dropout masks.
    mlp = 2 * (2 * i + h)
    adapters = 3 * (5 * h + q + i)
    return tokens * (norms + attention + mlp + adapters)


def _activation_costs(config, layers, tokens, retained):
    if config._attn_implementation not in ("flash_attention_2", "flash_attention_3", "flash_attention_4") or (
        torch.is_autocast_enabled() and torch.get_autocast_dtype("cuda") != torch.bfloat16
    ):
        return None
    qwen = config.model_type == "qwen3"
    if not qwen and MuseGlimmerTextMLP.forward is not _MUSE_MLP_FORWARD:
        return None
    costs = dict.fromkeys(layers, retained)
    for layer in layers:
        if type(layer) is not (Qwen3DecoderLayer if qwen else MuseGlimmerTextDecoderLayer) or "forward" in vars(layer):
            return None
        attn, mlp = layer.self_attn, layer.mlp
        if (
            type(attn) is not (Qwen3Attention if qwen else MuseGlimmerTextAttention)
            or attn.config is not config
            or attn.attention_dropout
            or ("forward" in vars(attn) and getattr(attn.forward, "__func__", None) is not _attention_forward)
            or (not qwen and (type(attn.gate_proj) is not nn.Linear or attn.gate_proj.weight.requires_grad))
            or type(mlp) not in ((Qwen3MLP, swiglu.LigerSwiGLUMLP) if qwen else (MuseGlimmerTextMLP,))
            or getattr(mlp.forward, "__self__", None) is not mlp
            or (not qwen and not _has_plain_silu(mlp.act_fn))
        ):
            return None
        native = mlp.forward.__func__
        if native is _mlp_forward:
            native = getattr(mlp, "_checkpoint_mlp_forward", type(mlp).forward)
        if not (qwen and native is swiglu.LigerSwiGLUMLP.forward) and (
            native is not type(mlp).forward or type(mlp.act_fn) is not SiLUActivation or "forward" in vars(mlp.act_fn)
        ):
            return None
        for proj in (attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj, mlp.gate_proj, mlp.up_proj, mlp.down_proj):
            if (
                type(proj) is not Linear
                or proj.merged
                or proj.disable_adapters
                or proj.lora_variant
                or proj.active_adapters != ["default"]
                or "default" not in proj.lora_A
                or type(proj.base_layer) is not nn.Linear
                or proj.weight.requires_grad
                or proj.weight.dtype != torch.bfloat16
            ):
                return None
            a, b = proj.lora_A["default"], proj.lora_B["default"]
            if not all(
                type(p) is nn.Linear and p.weight.requires_grad and p.weight.dtype == torch.bfloat16 for p in (a, b)
            ):
                return None
            costs[layer] += 2 * tokens * a.out_features
    return costs


def _live_admissions(layers, cached, costs, surplus, device):
    # All caches and the full transient layer have already been charged.
    previous = torch.cuda.memory_allocated(device)
    prior_cache = next_layer = 0

    def admit(index, cache, extra):
        nonlocal previous, prior_cache, next_layer, surplus
        if index != next_layer:
            raise RuntimeError("Muse live checkpoint planning requires decoder order")
        now = torch.cuda.memory_allocated(device)
        # Charge at least the prior cache, even on a free. Never reclaim the
        # separate input reserve; growth before the first layer counts too.
        surplus -= max(0, now - previous - prior_cache)
        previous, prior_cache, next_layer = now, cache, index + 1
        return extra <= surplus

    return {m: partial(admit, i, cached[m], costs[m] - cached[m]) for i, m in enumerate(layers)}


def _checkpoint_plan(config, layers, tokens, budget, device, live=None):
    retained = _activation_bytes(config, tokens)
    # Full caches: down/O, gate/up and attention Q/gate. Reserve an extra layer for backward.
    cache = 4 * tokens * (config.hidden_size + config.intermediate_size + config.head_dim * config.num_attention_heads)
    qwen = config.model_type == "qwen3"
    if budget < 2 * retained + (0 if qwen else (len(layers) - 1) * cache):
        return [], {} if qwen else _plan(layers, tokens, budget, device)
    costs = _activation_costs(config, layers, tokens, retained)
    if costs and retained + sum(costs.values()) <= budget:
        return layers, {}

    # Qwen keeps whole-layer checkpoints where the activation boundary does not fit.
    selected = {} if qwen else _plan(layers, tokens, budget, device)
    if not costs or (not qwen and any(len(selected.get(layer, ())) != len(_CACHE_ORDER) for layer in layers)):
        return [], selected
    cached = {layer: 2 * tokens * sum(p.out_features for p in projections) for layer, projections in selected.items()}
    surplus = initial = budget - retained - sum(cached.values())
    activations = []
    for layer in reversed(layers):
        extra = costs[layer] - cached.get(layer, 0)
        if extra <= surplus:
            surplus -= extra
            activations.append(layer)
    if live is not None and not qwen and 0 < len(activations) < len(layers):
        with torch.cuda.device(device):
            if not torch.cuda.is_current_stream_capturing():
                live.update(_live_admissions(layers, cached, costs, initial, device))
                return [], selected
    for layer in activations:
        selected.pop(layer, None)
    return activations, selected


def _has_decoder_hooks(model):
    return bool(
        _has_global_hooks()
        or model._forward_hooks
        or model._backward_hooks
        or model._backward_pre_hooks
        or any(hook is not _prepare for hook in model._forward_pre_hooks.values())
    )


def _has_replay_hooks(model):
    return _has_decoder_hooks(model) or any(
        m._forward_hooks or m._forward_pre_hooks or m._backward_hooks or m._backward_pre_hooks
        for m in model.layers.modules()
    )


def _activation_checkpoint(layer, original):
    """Bind the all-activation path for both eager planning and pre-training capture."""
    module = layer.mlp
    if module.forward.__func__ is not _mlp_forward:
        if "forward" in vars(module):
            module._checkpoint_mlp_forward = module.forward.__func__
        module.forward = MethodType(_mlp_forward, module)
    _bind_attention(layer)
    return _selective_checkpoint(original, [], activation=module)


def _plain_checkpoint(current):
    return (
        type(current) is partial
        and current.func is checkpoint
        and not current.args
        and current.keywords == {"use_reentrant": False}
    )


def _has_custom_forwards(forwards):
    return any(cls.forward is not forward and not fuses_residuals(cls.forward) for cls, forward in forwards)


def _prepare_eager(model, args, kwargs):
    layers = []
    for layer in model.layers:
        current = getattr(layer, "_gradient_checkpointing_func", None)
        owner = getattr(current, "projection_owner", None)
        if isinstance(owner, ref) and (installed := owner()) is not None:
            # functools.wraps copies attributes. Retire the old plan without removing someone else's wrapper.
            installed.projections.clear()
            installed.activation = None
            installed.admit = None
            if current is installed:
                current = layer._gradient_checkpointing_func = installed.projection_checkpoint
        if getattr(layer, "gradient_checkpointing", False) and _plain_checkpoint(current):
            layers.append(layer)
    if not model.training or not torch.is_grad_enabled() or torch.compiler.is_compiling():
        return
    if not layers or len(layers) != len(model.layers):
        return
    qwen = type(model) is Qwen3Model
    if qwen and ("forward" in vars(model) or model.config.model_type != "qwen3"):
        return
    if _has_custom_forwards(_QWEN_FORWARDS if qwen else _DECODER_FORWARDS):
        return
    inputs = kwargs.get("inputs_embeds")
    if inputs is None:
        inputs = args[0] if args else kwargs.get("input_ids")
    if type(inputs) is not torch.Tensor or not inputs.is_cuda or inputs.device != model.device:
        return
    if torch.distributed.is_initialized() and torch.distributed.get_world_size() != 1:
        return
    # Budgeting can authorize compact CE even if no projection or activation fits.
    if _has_replay_hooks(model):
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
    graph_ref = vars(model).get("_decoder_graph")
    graph = graph_ref() if graph_ref is not None else None
    if graph is not None and plan is None:
        return
    budget = _budget(model.config, tokens, inputs.device, plan, graph)
    if budget <= 0:
        return
    live = {}
    if plan is None and not qwen:
        selected = _plan(layers, tokens, budget, inputs.device)
    else:
        activations, selected = _checkpoint_plan(model.config, layers, tokens, budget, inputs.device, live)
        # Projection wrappers mutate pinned forwards, even across outstanding backwards.
        if graph is not None and (selected or len(activations) != len(layers)):
            return
        for layer in activations:
            layer._gradient_checkpointing_func = _activation_checkpoint(layer, layer._gradient_checkpointing_func)
    for layer, projections in selected.items():
        for linear in projections:
            if "forward" not in vars(linear):
                linear.forward = MethodType(_linear, linear)
        mlp = None
        if (
            type(layer) is MuseGlimmerTextDecoderLayer
            and "forward" not in vars(layer)
            and type(layer.mlp) is MuseGlimmerTextMLP
            and MuseGlimmerTextMLP.forward is _MUSE_MLP_FORWARD
        ):
            module = layer.mlp
            if "forward" not in vars(module):
                module.forward = MethodType(_mlp_forward, module)
            if getattr(module.forward, "__func__", None) is _mlp_forward:
                mlp = module
                _bind_attention(layer)
        shared = ()
        if layer in live and mlp is not None:
            attn = layer.self_attn
            shared = (attn.q_proj, attn.k_proj, attn.v_proj, mlp.gate_proj, mlp.up_proj)
        layer._gradient_checkpointing_func = _selective_checkpoint(
            layer._gradient_checkpointing_func, projections, replay_mlp=mlp, admit=live.get(layer), shared=shared
        )


def _prepare(model, args, kwargs):
    forward = vars(model).get("forward")
    if (
        getattr(forward, "__func__", None) is DecoderGraph.forward
        and forward.__self__.prepare is not None
        and not _has_decoder_hooks(model)
    ):
        return  # Validate and plan together at dispatch, after all pre-hooks.
    _prepare_eager(model, args, kwargs)


def _prepare_graph(retained, required, ranks, graph, args, kwargs, ready):
    model = graph.model()
    if _prepare not in model._forward_pre_hooks.values() or _has_decoder_hooks(model):
        return False
    plan = _loss_plan.get()
    cfg = model.config
    # The live surface pins the module edges, adapter state and tensor layouts.
    # Check the remaining planner inputs before reusing the all-activation wrappers.
    if (
        ready
        and plan is not None
        and plan.decoder is model
        and plan.labels.shape == graph.shape[:2]
        and plan.labels.device == model.device == graph.positions.device
        and not (torch.distributed.is_initialized() and torch.distributed.get_world_size() != 1)
        and cfg.model_type != "qwen3"
        and _activation_bytes(cfg, graph.shape[1]) == retained
        and all(a.out_features == rank for a, rank in ranks)
        and all(
            layer.self_attn.config is cfg
            and _has_plain_silu(layer.mlp.act_fn)
            and _plain_checkpoint(layer._gradient_checkpointing_func.projection_checkpoint)
            for layer in model.layers
        )
    ):
        tokens = graph.shape[1]
        compact = plan.compact
        if _budget(cfg, tokens, model.device, plan, graph) >= required:
            return True
        plan.compact = compact
    _prepare_eager(model, args, kwargs)
    return False


def _warm_decoder_graph(model, trainer):
    cfg = model.config
    length = trainer.args.max_length
    if (
        trainer.args.per_device_train_batch_size != 1
        or trainer.args.gradient_accumulation_steps != 1
        or trainer.accelerator.native_amp
        or trainer.args.fp16
        or torch.is_autocast_enabled()
        or torch.is_inference_mode_enabled()
        or not cfg.return_dict
        or cfg.output_attentions
        or cfg.output_hidden_states
        or type(length) is not int
        or not 0 < length <= (cfg.sliding_window or 0)
        or length % 64
        or length * cfg.intermediate_size % 512
        or cfg._attn_implementation != "flash_attention_4"
        or _has_custom_forwards(_DECODER_FORWARDS)
        or any(p.requires_grad and ".lora_" not in name for name, p in model.named_parameters())
    ):
        return
    retained = _activation_bytes(cfg, length)
    costs = _activation_costs(cfg, model.layers, length, retained)
    # Leave room for an eager forward beside the graph pool, gradients and optimizer state.
    weights = [p for p in model.parameters() if p.requires_grad]
    if not costs or len(weights) != 2 * 7 * len(model.layers):
        return
    adapters = sum(p.numel() for p in weights)
    required = retained + sum(costs.values())
    if 2 * required + 16 * adapters <= _budget(cfg, length, model.device):
        graph = capture_decoder(model, length, _activation_checkpoint, _has_decoder_hooks)
        if graph is not None:
            ranks = [(a, a.out_features) for m, _ in graph.surface.adapters for a in m.lora_A.values()]
            graph.prepare = partial(_prepare_graph, retained, required, ranks)


def install_mlp_checkpoint(model: nn.Module, *, trainer=None) -> None:
    """Plan at decoder entry, after adapter injection and checkpoint enable, for each microbatch independently."""
    device = getattr(model, "device", None)
    if device is None or device.type != "cuda":
        return
    if any(type(p) is not nn.Parameter or p.device != device for p in model.parameters()):
        return
    if any(hasattr(m, "_hf_hook") for m in model.modules()):
        return
    if model.config.model_type == "qwen3":
        if (
            type(model) in (PeftModel, PeftModelForCausalLM)
            and type(model.base_model) is LoraModel
            and type(base := model.base_model.model) is Qwen3ForCausalLM
            and type(base.model) is Qwen3Model
            and all(p.dtype == torch.bfloat16 for p in model.parameters())
            and _prepare not in base.model._forward_pre_hooks.values()
        ):
            base.model.register_forward_pre_hook(_prepare, with_kwargs=True)
        return
    for module in model.modules():
        if type(module) is MuseGlimmerForConditionalGeneration:
            _install_compact_loss(module, trainer)
        if type(module) is MuseGlimmerTextModel and _prepare not in module._forward_pre_hooks.values():
            warm_rounded_swiglu(device)
            warm_fused_dropout(device)
            fuse_residual_norms(module)
            module.register_forward_pre_hook(_prepare, with_kwargs=True)
            if trainer is not None:
                _warm_decoder_graph(module, trainer)
