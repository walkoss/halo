"""Input layouts for flattened CUDA kernels."""

import torch


def has_row_layout(x):
    return x.is_contiguous() and not x.is_neg() and x.data_ptr() % 16 == 0


def aligned_rows(x):
    """Restore dense, 16-byte aligned storage after autograd unpacks a saved tensor."""
    return x if has_row_layout(x) else x.clone(memory_format=torch.contiguous_format)
