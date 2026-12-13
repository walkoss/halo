"""Wide-row CUDA log-softmax with one selected class per row, without an fp32 vocabulary plane."""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from halo.kernels.layout import aligned_rows, has_row_layout

_BLOCK = 1024

_warmed = set()


@triton.jit
def _backward(X, Index, Peaks, G, Out, V: tl.constexpr, BLOCK: tl.constexpr, CAP: tl.constexpr = None):
    tiles: tl.constexpr = (V + BLOCK - 1) // BLOCK
    row = tl.program_id(0) // tiles
    col = tl.program_id(0) % tiles * BLOCK + tl.arange(0, BLOCK)
    offset = row.to(tl.int64) * V + col
    x = tl.load(X + offset, col < V, 0).to(tl.float32)
    if CAP is not None:
        x = (x * CAP).to(tl.bfloat16).to(tl.float32)
    maximum = tl.load(Peaks + 2 * row)
    peak_logp = tl.load(Peaks + 2 * row + 1)
    target = tl.load(Index + row).to(tl.int32)
    g = tl.load(G + row)
    # Match both roundings in ATen's LogSoftMaxForwardEpilogue and its fused backward.
    p = libdevice.exp((x - maximum) + peak_logp)
    total = tl.broadcast_to(tl.where(g == 0, 0.0, g), (BLOCK,))
    dx = tl.fma(-p, total, tl.where(col == target, g, 0.0))
    tl.store(Out + offset, dx.to(tl.bfloat16), col < V)


@triton.jit
def _halve(v, ROWS: tl.constexpr, N: tl.constexpr):
    return tl.sum(tl.reshape(v, (ROWS, 2, N)), 1)


@triton.jit
def _forward(X, Target, Values, Peaks, V: tl.constexpr):
    row = tl.program_id(0)
    X += row.to(tl.int64) * V
    i = tl.arange(0, 4096)
    maximum = -float("inf")
    for start in range(0, V, 4096):
        x = tl.load(X + start + i, start + i < V, -float("inf")).to(tl.float32)
        maximum = tl.maximum(maximum, tl.max(x, 0))
    # ATen gives each of 1,024 threads four consecutive values at a time, then single values from the tail.
    acc = tl.zeros((1024,), tl.float32)
    for start in range(0, V // 4096 * 4096, 4096):
        p = libdevice.exp(tl.load(X + start + i).to(tl.float32) - maximum)
        even, odd = tl.split(tl.reshape(p, (1024, 2, 2)))
        a, c = tl.split(even)
        b, d = tl.split(odd)
        acc = (((acc + a) + b) + c) + d
    for start in range(V // 4096 * 4096, V, 1024):
        col = start + tl.arange(0, 1024)
        acc += libdevice.exp(tl.load(X + col, col < V, -float("inf")).to(tl.float32) - maximum)
    # It reduces 32 lanes per warp, then 32 warps, always adding the upper half to the lower.
    acc = _halve(_halve(_halve(_halve(_halve(acc, 32, 16), 32, 8), 32, 4), 32, 2), 32, 1)
    acc = _halve(_halve(_halve(_halve(_halve(acc, 1, 16), 1, 8), 1, 4), 1, 2), 1, 1)
    logsum = libdevice.log(tl.sum(tl.reshape(acc, (1,)), 0))
    target = tl.load(Target + row).to(tl.float32)
    tl.store(Values + row, (target - maximum) - logsum)
    tl.store(Peaks + 2 * row, maximum)
    tl.store(Peaks + 2 * row + 1, 0.0 - logsum)


def _row_input(x, name, shape, dtype, device):
    if x.shape != shape or x.dtype != dtype or x.device != device or x.layout != torch.strided:
        raise ValueError(f"Selected log-softmax backward requires strided {name}: {shape}, {dtype} on {device}.")
    return aligned_rows(x)


def _launch_backward(logits, indices, peaks, grad, out=None, cap=None):
    if out is None:
        out = torch.empty_like(logits)
    rows, vocab = logits.shape
    with torch.cuda.device(logits.device):
        _backward[(rows * triton.cdiv(vocab, _BLOCK),)](
            logits, indices, peaks, grad, out, vocab, _BLOCK, cap, enable_reflect_ftz=False, enable_fp_fusion=True
        )
    return out


def _launch_forward(logits, indices):
    rows, vocab = logits.shape
    values, peaks = (torch.empty((rows, n), dtype=torch.float32, device=logits.device) for n in (1, 2))
    # Native gather asserts that every class is in range. The kernel alone would read past its row.
    targets = logits.gather(1, indices)
    with torch.cuda.device(logits.device):
        _forward[(rows,)](logits, targets, values, peaks, vocab, enable_reflect_ftz=False)
    return values, peaks


def _supports_row_reduction(vocab):
    # ATen sums narrower fp32 rows from registers or shared memory, and misaligned rows, in another order.
    return vocab >= 16384 and vocab % 4 == 0


def selected_logprobs(logits, indices, rows):
    """``(logps, peaks)`` of native fp32 log-softmax. ``peaks`` is ``None`` without the warmed backward kernel."""
    fused = has_warmed_logprobs(logits, indices)
    if fused and _supports_row_reduction(logits.size(1)):
        return _launch_forward(logits, indices)
    values, peaks = [], []
    for x, i in zip(logits.split(rows), indices.split(rows), strict=True):
        logps = x.float().log_softmax(-1)
        values.append(logps.gather(1, i))
        if fused:
            peaks.append(logprob_peaks(x, logps))
        del logps
    return torch.cat(values), torch.cat(peaks) if fused else None


def logprob_peaks(logits, logps):
    # At the maximum the first subtraction is exactly zero, leaving native -logsum.
    maximum, index = logits.max(-1, keepdim=True)
    return torch.cat((maximum.float(), logps.gather(1, index)), dim=1)


def warmed_for(device, vocab):
    return (device, vocab) in _warmed


def selected_logprobs_backward(logits, indices, peaks, grad):
    device = grad.device
    if logits.ndim != 2 or not warmed_for(device, logits.size(1)):
        raise ValueError("Selected log-softmax backward requires a logits matrix with a warmed CUDA vocabulary.")
    rows, vocab = logits.shape
    return _launch_backward(
        _row_input(logits, "logits", (rows, vocab), torch.bfloat16, device),
        _row_input(indices, "indices", (rows, 1), torch.long, device),
        _row_input(peaks, "peaks", (rows, 2), torch.float32, device),
        _row_input(grad, "grad", (rows, 1), torch.float32, device),
    )


def tiled_logprobs_backward(tiles, indices, peaks, grad, cap):
    """Reconstruct each bf16 logit from saved tanh while writing the public logits gradient."""
    rows, vocab, device = len(grad), tiles[0].size(1), grad.device
    indices = _row_input(indices, "indices", (rows, 1), torch.long, device)
    peaks = _row_input(peaks, "peaks", (rows, 2), torch.float32, device)
    grad = _row_input(grad, "grad", (rows, 1), torch.float32, device)
    out = torch.empty((rows, vocab), dtype=torch.bfloat16, device=device)
    start = 0
    for t in tiles:
        end = start + len(t)
        if start % 8 or end > rows:
            raise ValueError("Invalid saved softcap tile boundary.")
        t = _row_input(t, "tanh", (len(t), vocab), torch.bfloat16, device)
        s = slice(start, end)
        _launch_backward(t, indices[s], peaks[s], grad[s], out[s], float(cap))
        start = end
    if start != rows:
        raise ValueError("Missing saved softcap rows.")
    return out


def has_warmed_logprobs(logits, indices):
    return (
        warmed_for(logits.device, logits.size(1))
        and logits.dtype == torch.bfloat16
        and indices.dtype == torch.long
        and has_row_layout(logits)
        and has_row_layout(indices)
    )


def warm_selected_logprobs(device, vocab):
    """Warm and verify the wide-row CUDA reduction and epilogue without consuming training RNG."""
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
    actual = _launch_backward(x, index, logprob_peaks(x, logps), g)
    if not torch.equal(actual.view(torch.int16), expected.view(torch.int16)):
        raise RuntimeError("Selected log-softmax backward differs from native CUDA; unset HALO_MUSE_REPLAY.")
    if _supports_row_reduction(vocab):
        # At 202,048 classes the terms below each peak sum to between 0.04 and 15, so the logarithm still shows the
        # last bits of the sum. A changed addition order alters about half of these rows.
        gen = torch.Generator(device).manual_seed(0)
        x = (
            torch.randn((64, vocab), generator=gen, device=device)
            + torch.linspace(-16, -10, 64, device=device)[:, None]
        )
        index = torch.arange(64, device=device)[:, None] * (vocab // 64)
        x = x.bfloat16().scatter_(1, index, 0.0)
        logps = x.float().log_softmax(-1)
        index = index.flip(0)
        expected = logps.gather(1, index), logprob_peaks(x, logps)
        for got, want in zip(_launch_forward(x, index), expected, strict=True):
            if not torch.equal(got.view(torch.int32), want.view(torch.int32)):
                raise RuntimeError("Selected log-softmax differs from native CUDA; unset HALO_MUSE_REPLAY.")
    _warmed.add((x.device, vocab))
