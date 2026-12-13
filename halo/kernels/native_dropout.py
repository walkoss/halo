"""CUDA's native bf16 dropout with the same Philox draws, without its byte mask."""

import logging
from ctypes import c_float
from functools import lru_cache
from threading import Lock

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_BLOCK = 2048
# ATen launches 256 threads per block and fills each SM's 2,048 thread slots before it wraps.
_ATEN_BLOCK, _ATEN_BLOCKS_PER_SM = 256, 8
# Devices whose kernel reproduced native_dropout bit for bit at load.
_verified: set[int] = set()
_reservation = Lock()


@triton.jit
def _philox(seed, low, high, stream):
    """Ten Philox-4x32 rounds. One wide product per multiply, where tl.random.philox issues a high and a low one."""
    k0, k1 = seed.to(tl.uint32), (seed >> 32).to(tl.uint32)
    c0, c1, c2, c3 = low, high, stream, stream * 0
    for _ in tl.static_range(10):
        a = c0.to(tl.uint64) * tl.full((), 0xD2511F53, tl.uint64)
        b = c2.to(tl.uint64) * tl.full((), 0xCD9E8D57, tl.uint64)
        c0, c1 = (b >> 32).to(tl.uint32) ^ c1 ^ k0, b.to(tl.uint32)
        c2, c3 = (a >> 32).to(tl.uint32) ^ c3 ^ k1, a.to(tl.uint32)
        k0 += tl.full((), 0x9E3779B9, tl.uint32)
        k1 += tl.full((), 0xBB67AE85, tl.uint32)
    return c0, c1, c2, c3


# Specializing on a seed, counter or size would compile in the middle of a run.
@triton.jit(do_not_specialize=["seed", "counter", "below", "programs"])
def _dropout(
    X,
    Out,
    Packed,
    seed: tl.uint64,
    counter: tl.uint64,
    below: tl.uint32,
    scale,
    programs: tl.int32,
    BLOCK: tl.constexpr,
):
    # A native thread owns one Philox stream and eight elements per pass over its grid: two draws of four.
    # Grid axis 0 walks the streams and axis 1 the passes.
    pid = tl.program_id(1) * tl.num_programs(0) + tl.program_id(0)
    if pid >= programs:
        return
    LANES: tl.constexpr = BLOCK // 8
    lane = tl.arange(0, LANES)
    stream = (tl.program_id(0) * LANES + lane).to(tl.uint32)
    first = counter + tl.program_id(1).to(tl.uint64) * 2
    second = first + 1
    zero = stream * 0
    r0, r1, r2, r3 = _philox(seed, zero + first.to(tl.uint32), zero + (first >> 32).to(tl.uint32), stream)
    r4, r5, r6, r7 = _philox(seed, zero + second.to(tl.uint32), zero + (second >> 32).to(tl.uint32), stream)
    # The innermost join varies slowest: element 8 * lane + k takes draw k, all in one thread.
    even = tl.join(tl.join(r0, r4), tl.join(r2, r6))
    odd = tl.join(tl.join(r1, r5), tl.join(r3, r7))
    # Multiply dropped elements by zero, as ATen does, to preserve the sign of zero.
    factor = tl.where(tl.join(even, odd).reshape(BLOCK) < below, scale, 0.0)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    tl.store(Out + i, (tl.load(X + i).to(tl.float32) * factor).to(tl.bfloat16))
    if Packed is not None:
        low = (r0 < below) | ((r1 < below) * 2) | ((r2 < below) * 4) | ((r3 < below) * 8)
        high = (r4 < below) | ((r5 < below) * 2) | ((r6 < below) * 4) | ((r7 < below) * 8)
        tl.store(Packed + pid * LANES + lane, (low | (high * 16)).to(tl.uint8))


@lru_cache
def _keep_below(p):
    """Count the uint32 draws that cuRAND's fp32 uniform places below the keep probability."""
    keep = c_float(1 - p).value
    low, high = 0, 2**32
    while low < high:
        draw = (low + high) // 2
        if c_float(c_float(draw).value * 2.0**-32 + 2.0**-33).value < keep:
            low = draw + 1
        else:
            high = draw
    return low


def _grid_blocks(numel, device):
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    return min(sms * _ATEN_BLOCKS_PER_SM, triton.cdiv(numel, _ATEN_BLOCK))


def supports_fused_dropout(x, p):
    return (
        type(x) is torch.Tensor
        and x.is_cuda
        and x.device.index in _verified
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and not x.is_neg()
        and x.data_ptr() % 16 == 0
        and 0 < x.numel() < 2**31
        and x.numel() % _BLOCK == 0
        and type(p) is float
        and 0 < p < 1
        # A captured graph keeps its own generator offsets.
        and not torch.cuda.is_current_stream_capturing()
    )


def fused_dropout(x, p, pack):
    """Return native_dropout's output and, if ``pack``, its mask at one bit per element. Advances the CUDA RNG.

    ATen reserves draws under the generator's own lock, which Python cannot take. No other thread may draw from the
    device's default generator during this call. Saving and restoring the RNG around a checkpoint has the same limit.
    """
    generator = torch.cuda.default_generators[x.device.index]
    blocks = _grid_blocks(x.numel(), x.device)
    # Four draws per native thread and unroll step, as ATen reserves them. Reserve before launching anything.
    with _reservation:
        offset = generator.get_offset()
        generator.set_offset(offset + 4 * triton.cdiv(x.numel(), 4 * _ATEN_BLOCK * blocks))
    programs, tiles = x.numel() // _BLOCK, 8 * _ATEN_BLOCK * blocks // _BLOCK
    out = torch.empty_like(x)
    packed = torch.empty(x.numel() // 8, dtype=torch.uint8, device=x.device) if pack else None
    with torch.cuda.device(x.device):
        _dropout[(tiles, triton.cdiv(programs, tiles))](
            x,
            out,
            packed,
            generator.initial_seed(),
            offset // 4,
            _keep_below(p),
            1 / c_float(1 - p).value,
            programs,
            _BLOCK,
            enable_fp_fusion=False,
            enable_reflect_ftz=False,
        )
    return out, packed


def _matches_native(x, p, seed, offset):
    generator = torch.cuda.default_generators[x.device.index]
    generator.manual_seed(seed)
    generator.set_offset(offset)
    want, mask = torch.native_dropout(x, p, True)
    end = generator.get_offset()
    for pack in (False, True):
        generator.set_offset(offset)
        out, packed = fused_dropout(x, p, pack)
        if generator.get_offset() != end or not torch.equal(out.view(torch.int16), want.view(torch.int16)):
            return False
    shifts = torch.arange(8, dtype=torch.uint8, device=x.device)
    return torch.equal((packed[:, None] >> shifts & 1).bool().flatten(), mask.flatten())


def warm_fused_dropout(device):
    """Compile both variants and admit the device only if they match ATen's grid-dependent streams bit for bit."""
    index = device.index
    if index in _verified:
        return
    generator = torch.cuda.default_generators[index]
    state = generator.get_state()
    # One partial grid, then three whole passes over the full grid and a tail.
    full = torch.cuda.get_device_properties(device).multi_processor_count * _ATEN_BLOCKS_PER_SM * _ATEN_BLOCK * 8
    try:
        for numel, p, seed, offset in (
            (_BLOCK, 0.05, 42, 0),
            (65 * _BLOCK, 0.37, 2**63 + 5, 4),
            # The draw counter carries into its high word within the launch.
            (3 * full + _BLOCK, 0.05, 2**40 + 7, 4 * (2**32 - 3)),
        ):
            bits = torch.arange(numel, device=device).short().view(torch.bfloat16)
            if not _matches_native(torch.where(bits.isfinite(), bits, 0.0), p, seed, offset):
                logger.warning(
                    "Fused dropout does not reproduce torch.native_dropout on cuda:%d (torch %s, %d elements, p=%s). "
                    "LoRA dropout stays on the native kernel.",
                    index,
                    torch.__version__,
                    numel,
                    p,
                )
                return
    finally:
        generator.set_state(state)
    _verified.add(index)
