"""Wide-row CUDA log-softmax backward with one selected class per row."""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

_BLOCK = 1024

_warmed = set()


@triton.jit
def _backward(X, Index, Peaks, G, Out, V: tl.constexpr, BLOCK: tl.constexpr):
    tiles: tl.constexpr = (V + BLOCK - 1) // BLOCK
    row = tl.program_id(0) // tiles
    col = tl.program_id(0) % tiles * BLOCK + tl.arange(0, BLOCK)
    offset = row.to(tl.int64) * V + col
    x = tl.load(X + offset, col < V, 0).to(tl.float32)
    maximum = tl.load(Peaks + 2 * row)
    peak_logp = tl.load(Peaks + 2 * row + 1)
    target = tl.load(Index + row).to(tl.int32)
    g = tl.load(G + row)
    # Match both roundings in ATen's LogSoftMaxForwardEpilogue and its fused backward.
    p = libdevice.exp((x - maximum) + peak_logp)
    total = tl.broadcast_to(tl.where(g == 0, 0.0, g), (BLOCK,))
    dx = tl.fma(-p, total, tl.where(col == target, g, 0.0))
    tl.store(Out + offset, dx.to(tl.bfloat16), col < V)


def selected_logprobs_backward(logits, indices, peaks, grad):
    out = torch.empty_like(logits)
    grad = grad.resolve_neg().contiguous()
    if grad.data_ptr() % 16:
        grad = grad.clone()
    rows, vocab = logits.shape
    with torch.cuda.device(logits.device):
        _backward[(rows * triton.cdiv(vocab, _BLOCK),)](
            logits, indices, peaks, grad, out, vocab, _BLOCK, enable_reflect_ftz=False, enable_fp_fusion=True
        )
    return out


def logprob_peaks(logits, logps):
    # At the maximum the first subtraction is exactly zero, leaving native -logsum.
    maximum, index = logits.max(-1, keepdim=True)
    return torch.cat((maximum.float(), logps.gather(1, index)), dim=1)


def warmed_for(device, vocab):
    return (device, vocab) in _warmed


def has_warmed_logprobs(logits, indices):
    return (
        warmed_for(logits.device, logits.size(1))
        and logits.dtype == torch.bfloat16
        and indices.dtype == torch.long
        and all(x.is_contiguous() and not x.is_neg() and x.data_ptr() % 16 == 0 for x in (logits, indices))
    )


def warm_selected_logprobs(device, vocab):
    """Warm and verify the wide-row CUDA epilogue without consuming training RNG."""
    if device.type != "cuda" or vocab <= 2048 or (device, vocab) in _warmed:
        return
    # A nearly certain target exposes FMA rounding; the tail tests subnormal expf.
    x = torch.full((2, vocab), -90, device=device, dtype=torch.bfloat16)
    x[:, 0], x[:, 1] = 0, -16
    x[1] = torch.linspace(-20, 20, vocab, device=device, dtype=torch.float32)
    index = torch.zeros((2, 1), device=device, dtype=torch.long)
    g = torch.tensor([[-370.0], [0.37]], device=device, dtype=torch.float32)
    logps = x.float().log_softmax(-1)
    upstream = torch.zeros_like(logps).scatter_(1, index, g)
    expected = torch.ops.aten._log_softmax_backward_data(upstream, logps, -1, torch.float32).bfloat16()
    actual = selected_logprobs_backward(x, index, logprob_peaks(x, logps), g)
    if not torch.equal(actual.view(torch.int16), expected.view(torch.int16)):
        raise RuntimeError("Selected log-softmax backward differs from native CUDA; unset HALO_MUSE_REPLAY.")
    _warmed.add((x.device, vocab))
