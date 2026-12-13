"""Fixed single-document CUDA graphs for Muse text LoRA's all-activation plan."""

from contextlib import ExitStack
from functools import partial, wraps
from inspect import getattr_static
from types import MethodType
from weakref import ref

import torch
from peft.tuners.lora.layer import Linear
from torch import nn
from torch.utils.checkpoint import checkpoint
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerTextModel

_TRAIN_METHODS = tuple(
    (key, getattr_static(nn.Module, key))
    for key in ("train", "children", "named_children", "__setattr__", "__getattribute__", "__hash__", "__eq__")
)
_ABSENT = object()
_SETTINGS = (
    "eps",
    "variance_epsilon",
    "sliding_window",
    "scaling",
    "attention_dropout",
    "qk_scale_factor",
    "attention_scaling",
)


class _Replay(torch.autograd.Function):
    @staticmethod
    def forward(ctx, graph, x, *_weights):
        graph.pending = ref(ctx)
        ctx.graph = graph
        ctx.versions = tuple(t._version for t in graph.tensors)
        ctx.input_version = x._version
        ctx.input = x.detach()
        graph.input.copy_(ctx.input)
        graph.forward_graph.replay()
        return graph.output.clone()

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
        graph.grad_output.copy_(dy)
        graph.backward_graph.replay()
        owned = tuple(g.clone() for g in graph.grads)
        graph.pending = ctx.input = None
        return (None, *owned)


def _same_entries(current, expected):
    if len(current) != len(expected):
        return False
    if expected:
        for (key, obj), (name, original) in zip(current.items(), expected, strict=True):
            if key != name or obj is not original:
                return False
    return True


def _settings(m):
    attrs = vars(m)
    if attrs.keys().isdisjoint(_SETTINGS):
        return ()
    return tuple((key, v) for key in _SETTINGS if isinstance(v := attrs.get(key), (int, float)))


def _layout(t):
    if (
        type(t) not in (torch.Tensor, nn.Parameter)
        or t._backward_hooks
        or t._post_accumulate_grad_hooks
        or t.is_neg()
        or t.is_inference()
    ):
        return None
    return t.data_ptr(), t.dtype, t.device, t.shape, t.stride(), t.requires_grad


def _config(model):
    cfg = model.config
    return cfg._attn_implementation, tuple(cfg.layer_types), tuple(cfg.layer_rope_theta), cfg.num_hidden_layers


class _Surface:
    """Pin every named edge, including aliases, so live checks need no recursive traversal."""

    def __init__(self, model):
        # The composite calls embeddings eagerly, including PEFT's input-gradient hook.
        self.roots = model.layers, model.rotary_emb, model.norm
        self.native_forward = type(model).forward
        self.config = _config(model)
        self.pre_hooks = tuple(model._forward_pre_hooks.items())
        layers, rotary, norm = self.roots
        tree = tuple(layers.modules())
        modules = (*tree, *rotary.modules(), *norm.modules())
        self.modules = tuple(
            (
                (m, type(m), tuple(m._modules.items())),
                type(m).forward,
                vars(m).get("forward", _ABSENT),
                vars(m).get("_checkpoint_mlp_forward", _ABSENT),
                tuple(m._parameters.items()),
                tuple(m._buffers.items()),
                _settings(m),
            )
            for m in modules
        )
        self.tree = tuple(row[0] for row in self.modules[: len(tree)])
        self.adapters = tuple((m, m.scaling.get("default")) for m in modules if isinstance(m, Linear))
        self.dropouts = tuple((m, m.p, m.inplace) for m in modules if isinstance(m, nn.Dropout))
        self.tensors = tuple(
            t for m in modules for t in (*m._parameters.values(), *m._buffers.values()) if t is not None
        )
        self.layouts = tuple(map(_layout, self.tensors))

    def install_training_mode(self):
        """Skip idempotent stock train calls only on the captured layer list."""
        root = self.roots[0]
        if type(root) is not nn.ModuleList or "train" in vars(root) or type(root).train is not nn.Module.train:
            return
        tree = self.tree
        # A custom modules() can omit children, but train() still visits them.
        ids = {id(m) for m, _, _ in tree}
        if id(root) not in ids or any(id(c) not in ids for _, _, edges in tree for _, c in edges if c is not None):
            return
        self.classes = tuple(dict.fromkeys(cls for _, cls, _ in tree))
        owner = ref(self)

        @wraps(nn.Module.train)
        def train(layers, mode=True):
            surface = owner()
            if mode is True and surface is not None and layers is surface.roots[0] and surface._is_training():
                return layers
            return type(layers).train(layers, mode)

        root.train = MethodType(train, root)

    def _is_training(self):
        for cls in self.classes:
            if any(getattr_static(cls, key, None) is not stock for key, stock in _TRAIN_METHODS):
                return False
            if any("training" in vars(base) or "_modules" in vars(base) for base in cls.__mro__):
                return False
        for m, cls, children in self.tree:
            state = vars(m)
            if (
                type(m) is not cls
                or state.get("training") is not True
                or ("train" in state and m is not self.roots[0])
                or "children" in state
                or "named_children" in state
                or type(state.get("_modules")) is not dict
                or not _same_entries(state["_modules"], children)
            ):
                return False
        return True

    def unchanged(self, model):
        layers, rotary, norm = self.roots
        if (
            model.layers is not layers
            or model.rotary_emb is not rotary
            or model.norm is not norm
            or type(model).forward is not self.native_forward
            or not _same_entries(model._forward_pre_hooks, self.pre_hooks)
            or model._compiled_call_impl
            or hasattr(model, "_hf_hook")
            or _config(model) != self.config
            or rotary.rope_type != "default"
        ):
            return False
        for (m, cls, children), native, forward, mlp, params, buffers, settings in self.modules:
            if (
                type(m) is not cls
                or cls.forward is not native
                or vars(m).get("forward", _ABSENT) is not forward
                or vars(m).get("_checkpoint_mlp_forward", _ABSENT) is not mlp
                or not m.training
                or m._forward_hooks
                or m._forward_pre_hooks
                or m._backward_hooks
                or m._backward_pre_hooks
                or m._compiled_call_impl
                or hasattr(m, "_hf_hook")
                or not _same_entries(m._modules, children)
                or not _same_entries(m._parameters, params)
                or not _same_entries(m._buffers, buffers)
                or _settings(m) != settings
            ):
                return False
        for m, scale in self.adapters:
            if (
                m.active_adapters != ["default"]
                or m.disable_adapters
                or m.merged
                or m.lora_variant
                or type(m.scaling.get("default")) is not float
                or m.scaling["default"] != scale
            ):
                return False
        if any(m.p != p or m.inplace != inplace for m, p, inplace in self.dropouts):
            return False
        return all(
            layout is not None and _layout(t) == layout for t, layout in zip(self.tensors, self.layouts, strict=True)
        )


def _private_unused_bytes(pool, device):
    """Replay keeps this pool fixed. None means no allocator slack can safely be counted."""
    if torch.cuda.memory.get_allocator_backend() != "native" or pool == (0, 0):
        return None
    segments = torch.cuda.memory_snapshot(pool, include_traces=False)
    if not segments:
        return None
    unused = 0
    for segment in segments:
        total, allocated = segment.get("total_size"), segment.get("allocated_size")
        if (
            segment.get("segment_pool_id") != pool
            or segment.get("device") != device.index
            or type(total) is not int
            or type(allocated) is not int
            or not 0 <= allocated <= total
        ):
            return None
        unused += total - allocated
    return unused


class DecoderGraph:
    """Own one static graph pair. A second outstanding forward takes the eager path."""

    def __init__(self, model, length, hooks, surface):
        self.model = ref(model)
        self.hooks = hooks
        self.surface = surface
        self.tensors = surface.tensors
        self.weights = tuple(p for p in model.layers.parameters() if p.requires_grad)
        self.pending = None
        self.replays = 0
        self.prepare = None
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

        self.input = sample.detach()
        self.grad_output = torch.zeros_like(sample)
        inputs = (sample, *self.weights)
        with torch.cuda.device(model.device), torch.random.fork_rng(devices=[model.device.index]), torch.enable_grad():
            self.forward_graph = torch.cuda.CUDAGraph()
            self.backward_graph = torch.cuda.CUDAGraph()
            stream = torch.cuda.Stream()
            stream.wait_stream(self.stream)
            # Build every setup-time autograd edge on one stream. Do not pin its leaf
            # accumulators through a saved output when training resumes on self.stream.
            with torch.cuda.stream(stream):
                for _ in range(2):
                    output = model.forward(inputs_embeds=sample, **self.options).last_hidden_state
                    torch.autograd.grad(output, inputs, self.grad_output)
                    del output
            with torch.cuda.graph(self.forward_graph, stream=stream):
                output = model.forward(inputs_embeds=sample, **self.options).last_hidden_state
            with torch.cuda.graph(self.backward_graph, pool=self.forward_graph.pool(), stream=stream):
                grads = torch.autograd.grad(output, inputs, self.grad_output)
            self.output = output.detach()
            self.grads = tuple(g.detach() for g in grads)
            del output, grads
            self.stream.wait_stream(stream)
            self.private_unused = _private_unused_bytes(self.forward_graph.pool(), model.device)

    def unchanged(self):
        model = self.model()
        if model is None or not model.training or torch.cuda.current_stream(self.positions.device) != self.stream:
            return False
        return (
            getattr(model.forward, "__self__", None) is self
            and not self.hooks(model)
            and self.surface.unchanged(model)
            and all(layer.gradient_checkpointing for layer in model.layers)
        )

    @wraps(MuseGlimmerTextModel.forward)
    def forward(self, *args, **kwargs):
        model = self.model()
        x = kwargs.get("inputs_embeds")
        ready = not args and self._matches(x, kwargs) and self.unchanged()
        if self.prepare is not None and not self.prepare(self, args, kwargs, ready):
            # Eager planning may have installed the first matching set of checkpoints.
            ready = not args and self._matches(x, kwargs) and self.unchanged()
        if not ready:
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
        if hooks(model) or not _Surface(model).unchanged(model):
            return
        for layer in model.layers:
            for key in ("gradient_checkpointing", "_gradient_checkpointing_func"):
                if key in vars(layer):
                    restore.callback(setattr, layer, key, getattr(layer, key))
                else:
                    restore.callback(vars(layer).pop, key, None)
            layer.gradient_checkpointing = True
            layer._gradient_checkpointing_func = activate(layer, partial(checkpoint, use_reentrant=False))
        # Pin the MLP forward here and check the live checkpoint policy in _matches.
        graph = DecoderGraph(model, length, hooks, _Surface(model))
    model.forward = graph.forward
    model._decoder_graph = ref(graph)
    graph.surface.install_training_mode()
    return graph
