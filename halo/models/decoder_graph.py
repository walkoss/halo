"""Fixed single-document CUDA graphs for Muse text LoRA's all-activation plan."""

from contextlib import ExitStack
from functools import partial, wraps
from weakref import ref

import torch
from peft.tuners.lora.layer import Linear
from torch import nn
from torch.utils.checkpoint import checkpoint
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerTextModel


class _Replay(torch.autograd.Function):
    @staticmethod
    def forward(ctx, graph, x, *weights):
        graph.pending = ref(ctx)
        ctx.graph = graph
        ctx.versions = tuple(t._version for t in graph.tensors)
        ctx.input_version = x._version
        ctx.input = x.detach().requires_grad_()
        # Isolate the public callable's static gradients from the outer AccumulateGrad nodes.
        with torch.enable_grad():
            ctx.output = graph.call(ctx.input, *weights)
        return ctx.output.detach().clone()

    @staticmethod
    def backward(ctx, dy):
        graph = ctx.graph
        if graph.pending is None or graph.pending() is not ctx or torch.is_grad_enabled():
            raise RuntimeError("Decoder graph supports one first-order backward; unset HALO_MUSE_REPLAY.")
        if (
            not graph.unchanged()
            or ctx.input_version != ctx.input._version
            or ctx.versions != tuple(t._version for t in graph.tensors)
        ):
            raise RuntimeError("Decoder changed before graph backward; finish backward before modifying the model.")
        grads = torch.autograd.grad(ctx.output, (ctx.input, *graph.weights), dy)
        owned = tuple(g.clone() for g in grads)
        graph.pending = ctx.input = ctx.output = None
        return (None, *owned)


def _surface(model, hooks):
    if hooks(model):
        return None
    modules, tensors = [], []
    # Embeddings are called eagerly by the composite, including PEFT's input-gradient hook.
    for root in (model.layers, model.rotary_emb, model.norm):
        for m in root.modules():
            if (
                not m.training
                or m._forward_hooks
                or m._forward_pre_hooks
                or m._backward_hooks
                or m._backward_pre_hooks
                or m._compiled_call_impl
                or hasattr(m, "_hf_hook")
            ):
                return None
            modules.append((id(m), type(m).forward, vars(m).get("forward"), tuple(m._modules)))
            tensors.extend(t for t in (*m._parameters.values(), *m._buffers.values()) if t is not None)
            if isinstance(m, Linear):
                if (
                    m.active_adapters != ["default"]
                    or m.disable_adapters
                    or m.merged
                    or m.lora_variant
                    or type(m.scaling.get("default")) is not float
                ):
                    return None
                modules.append((m.scaling["default"],))
            if isinstance(m, nn.Dropout):
                modules.append((m.p, m.inplace))
            for key in (
                "eps",
                "variance_epsilon",
                "sliding_window",
                "scaling",
                "attention_dropout",
                "qk_scale_factor",
                "attention_scaling",
            ):
                value = vars(m).get(key)
                if isinstance(value, (int, float)):
                    modules.append((key, value))
    if any(
        type(t) not in (torch.Tensor, nn.Parameter)
        or t._backward_hooks
        or t._post_accumulate_grad_hooks
        or t.is_neg()
        or t.is_inference()
        for t in tensors
    ):
        return None
    cfg = model.config
    stamp = (
        type(model).forward,
        cfg._attn_implementation,
        tuple(cfg.layer_types),
        tuple(cfg.layer_rope_theta),
        cfg.num_hidden_layers,
        modules,
        [(id(t), t.data_ptr(), t.dtype, t.device, t.shape, t.stride(), t.requires_grad) for t in tensors],
    )
    return stamp, tensors


class DecoderGraph:
    """Own one static graph pair. A second outstanding forward takes the eager path."""

    def __init__(self, model, length, hooks, surface):
        self.model = ref(model)
        self.hooks = hooks
        self.stamp, self.tensors = surface
        self.weights = tuple(p for p in model.layers.parameters() if p.requires_grad)
        self.pending = None
        self.replays = 0
        self.stream = torch.cuda.current_stream(model.device)
        self.positions = torch.arange(length, device=model.device)[None]
        self.bounds = torch.tensor([0, length], device=model.device, dtype=torch.int32)
        self.shape = (1, length, model.config.hidden_size)
        self.options = {
            "input_ids": None,
            "attention_mask": {"full_attention": None, "sliding_attention": None},
            "position_ids": self.positions,
            "cache": None,
            "use_cache": False,
            "output_attentions": None,
            "output_hidden_states": None,
            "cu_seq_lens_q": self.bounds,
            "cu_seq_lens_k": self.bounds,
            "max_length_q": length,
            "max_length_k": length,
        }
        sample = torch.zeros(self.shape, device=model.device, dtype=torch.bfloat16, requires_grad=True)

        # Parameters are explicit autograd inputs, not copies. The native forward reads those same objects.
        def run(x, *_weights):
            return model.forward(inputs_embeds=x, **self.options).last_hidden_state

        with torch.cuda.device(model.device), torch.random.fork_rng(devices=[model.device.index]), torch.enable_grad():
            self.call = torch.cuda.make_graphed_callables(run, (sample, *self.weights), num_warmup_iters=2)

    def unchanged(self):
        model = self.model()
        if model is None or not model.training or torch.cuda.current_stream(self.positions.device) != self.stream:
            return False
        surface = _surface(model, self.hooks)
        return surface is not None and surface[0] == self.stamp

    @wraps(MuseGlimmerTextModel.forward)
    def forward(self, *args, **kwargs):
        model = self.model()
        x = kwargs.get("inputs_embeds")
        if args or not self._matches(x, kwargs) or not self.unchanged():
            return type(model).forward(model, *args, **kwargs)
        out = _Replay.apply(self, x, *self.weights)
        self.replays += 1
        return BaseModelOutputWithPast(last_hidden_state=out)

    def _matches(self, x, kwargs):
        model = self.model()
        if (
            not torch.is_grad_enabled()
            or torch.is_autocast_enabled()
            or torch.compiler.is_compiling()
            or self.pending is not None
            and self.pending() is not None
            or type(x) is not torch.Tensor
            or x.shape != self.shape
            or not x.requires_grad
            or x.device != self.positions.device
            or x.dtype != torch.bfloat16
            or not x.is_contiguous()
            or x.is_neg()
            or kwargs.keys() - self.options.keys() - {"inputs_embeds"}
            or kwargs.get("input_ids") is not None
            or kwargs.get("use_cache") is not False
            or kwargs.get("cache") is not None
            or not model.config.return_dict
            or model.config.output_hidden_states
            or model.config.output_attentions
            or kwargs.get("output_attentions") is not None
            or kwargs.get("output_hidden_states") is not None
        ):
            return False
        for layer in model.layers:
            plan = getattr(layer, "_gradient_checkpointing_func", None)
            owner = getattr(plan, "projection_owner", None)
            if (
                not layer.gradient_checkpointing
                or not isinstance(owner, ref)
                or owner() is not plan
                or plan.activation is not layer.mlp
                or plan.admit is not None
                or plan.projections
            ):
                return False
        mask = kwargs.get("attention_mask")
        if type(mask) is dict:
            if mask.keys() != self.options["attention_mask"].keys() or any(v is not None for v in mask.values()):
                return False
        elif mask is not None and not (
            type(mask) is torch.Tensor
            and mask.shape == self.shape[:2]
            and mask.device == x.device
            and mask.dtype in (torch.long, torch.bool)
            and bool(mask.all())
        ):
            return False
        for key in ("max_length_q", "max_length_k"):
            if type(kwargs.get(key)) is not int or kwargs[key] != self.shape[1]:
                return False
        for key in ("position_ids", "cu_seq_lens_q", "cu_seq_lens_k"):
            value = kwargs.get(key)
            if key == "position_ids" and value is None:
                continue
            expected = self.options[key]
            if (
                type(value) is not torch.Tensor
                or value.device != expected.device
                or value.dtype != expected.dtype
                or not torch.equal(value, expected)
            ):
                return False
        return True


def capture_decoder(model, length, activate, hooks):
    """Capture before Trainer enables checkpoints; restore its flags and the previous train/eval modes."""
    if "forward" in vars(model) or model.rotary_emb.rope_type != "default":
        return
    with ExitStack() as restore:
        for m in model.modules():
            if not m.training:
                restore.callback(setattr, m, "training", False)
                m.training = True
        if _surface(model, hooks) is None:
            return
        for layer in model.layers:
            for key in ("gradient_checkpointing", "_gradient_checkpointing_func"):
                if key in vars(layer):
                    restore.callback(setattr, layer, key, getattr(layer, key))
                else:
                    restore.callback(vars(layer).pop, key, None)
            layer.gradient_checkpointing = True
            layer._gradient_checkpointing_func = activate(layer, partial(checkpoint, use_reentrant=False))
        graph = DecoderGraph(model, length, hooks, _surface(model, hooks))
    model.forward = graph.forward
