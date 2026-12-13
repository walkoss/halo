"""ATen's CUDA dropout mask in numpy: cuRAND's Philox-4x32-10 streams over the launch grid, eight bf16 elements at a
time. Run the kernel against it on CPU with ``TRITON_INTERPRET=1`` set before Triton is imported."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from halo.kernels import native_dropout

# (SMs, elements, p, seed, generator offset): partial and repeated grids, a wide seed, a counter carry, a rounding p.
CASES = (
    (148, 9 * 2048, 0.91, 0, 8),
    (1, 5 * 2048, 0.37, 2**63 + 5, 4),
    (2, 65 * 2048, 0.05, 2**40 + 7, 4 * (2**32 - 3)),
    (3, 50 * 2048, 0.011582952964919402, 42, 4096),
)
_LOW = np.uint64(0xFFFFFFFF)


def philox(counter, stream, seed):
    c0, c1 = counter & _LOW, counter >> np.uint64(32)
    c2, c3 = stream, np.zeros_like(stream)
    k0, k1 = seed & 0xFFFFFFFF, seed >> 32
    for _ in range(10):
        a, b = c0 * np.uint64(0xD2511F53), c2 * np.uint64(0xCD9E8D57)
        c0, c1 = (b >> np.uint64(32)) ^ c1 ^ np.uint64(k0), b & _LOW
        c2, c3 = (a >> np.uint64(32)) ^ c3 ^ np.uint64(k1), a & _LOW
        k0, k1 = (k0 + 0x9E3779B9) & 0xFFFFFFFF, (k1 + 0xBB67AE85) & 0xFFFFFFFF
    return np.stack((c0, c1, c2, c3), -1).astype(np.uint32)


def native_mask(sms, numel, p, seed, offset):
    grid = min(8 * sms, -(-numel // 256))
    group = np.arange(numel // 8, dtype=np.uint64)
    stream, visit = group % np.uint64(256 * grid), group // np.uint64(256 * grid)
    first = np.uint64(offset // 4) + np.uint64(2) * visit
    draws = np.concatenate([philox(first + np.uint64(k), stream, seed) for k in (0, 1)], -1).reshape(-1)
    uniform = draws.astype(np.float32) * np.float32(2**-32) + np.float32(2**-33)
    return uniform < np.float32(1 - p), offset + 4 * ((numel - 1) // (1024 * grid) + 1)


def dropout_findings():
    known = philox(np.zeros(1, np.uint64), np.zeros(1, np.uint64), 0)
    assert known.tolist() == [[0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8]]
    findings = []
    for case in CASES:
        sms, numel, p, seed, offset = case
        want, end = native_mask(*case)
        state = [offset]
        generator = SimpleNamespace(
            get_offset=lambda s=state: s[0], initial_seed=lambda s=seed: s, set_offset=state.append
        )
        with (
            patch.object(torch.cuda, "default_generators", {None: generator}),
            patch.object(torch.cuda, "get_device_properties", return_value=SimpleNamespace(multi_processor_count=sms)),
            patch.object(torch.cuda, "device", return_value=nullcontext()),
        ):
            out, packed = native_dropout.fused_dropout(torch.ones(numel, dtype=torch.bfloat16), p, True)
        bits = np.unpackbits(packed.numpy(), bitorder="little").astype(bool)
        if not (bits == want).all() or not ((out != 0).numpy() == want).all() or state[-1] != end:
            findings.append(str(case))
    return findings
