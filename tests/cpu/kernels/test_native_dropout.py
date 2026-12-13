#!/usr/bin/env python
"""Fused dropout draws ATen's CUDA mask, and drops it only where a checkpoint would discard it."""

import numpy as np
import pytest
import torch
from torch.utils.checkpoint import checkpoint

from halo.kernels.lora_projection import _checkpoint_discards
from halo.kernels.native_dropout import _keep_below
from tests.common.repo import probe_findings

_MARKER = "NATIVE_DROPOUT_FINDINGS:"
_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.common.native_dropout_reference import dropout_findings
print({_MARKER!r} + "|".join(dropout_findings()))
"""


def test_the_kernel_draws_the_native_mask_and_advances_the_generator():
    findings = probe_findings(_PROBE, _MARKER)
    assert not findings, "\n".join(findings)


@pytest.mark.parametrize("p", [1e-9, 0.011582952964919402, 0.05, 0.37, 0.5, 0.91, 0.999999])
def test_the_integer_threshold_matches_the_fp32_uniform(p):
    below = _keep_below(p)
    draws = np.clip(np.arange(below - 600, below + 600), 0, 2**32 - 1).astype(np.uint32)
    uniform = draws.astype(np.float32) * np.float32(2**-32) + np.float32(2**-33)
    assert ((uniform < np.float32(1 - p)) == (draws < below)).all()


def test_only_the_first_checkpoint_pass_discards_the_mask():
    seen = []

    def layer(x):
        seen.append(_checkpoint_discards())
        with torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t):
            seen.append(_checkpoint_discards())
        return x.sin()

    x = torch.ones(2, requires_grad=True)
    checkpoint(layer, x, use_reentrant=False).sum().backward()
    layer(x)
    assert seen == [True, False, False, False, False, False]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
