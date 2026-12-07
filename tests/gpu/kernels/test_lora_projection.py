"""Compare rank-64 LoRA fusion with PEFT, including dropout RNG and checkpoint replay."""

from functools import partial

import torch
from peft import LoraConfig, get_peft_model
from torch import nn
from torch.utils.checkpoint import checkpoint

from halo.models.lora_projection import install_lora_projection
from tests.common.harness import gpu_test_main, record_check


def _compare(layer, stock, x, fused):
    params = (x, *(p for p in layer.parameters() if p.requires_grad))
    dy = torch.randn(*x.shape[:-1], layer.out_features, device=x.device, dtype=x.dtype)
    initial = torch.cuda.get_rng_state()
    expected = checkpoint(stock, x, use_reentrant=False)
    reference = torch.autograd.grad(expected, params, dy)
    final = torch.cuda.get_rng_state()
    torch.cuda.set_rng_state(initial)
    actual = checkpoint(layer, x, use_reentrant=False)
    assert (type(actual.grad_fn) is not type(expected.grad_fn)) == fused
    grads = torch.autograd.grad(actual, params, dy)
    assert torch.equal(final, torch.cuda.get_rng_state())
    for got, want in zip((actual, *grads), (expected, *reference), strict=True):
        torch.testing.assert_close(got, want, atol=0, rtol=0)


@gpu_test_main(exact_world_size=1, partial_state=False, prefix="lora_projection")
def run(ctx):
    torch.manual_seed(42)
    checks = {}
    for width in (256, 4096, 6656, 19968):
        config = LoraConfig(target_modules=["0"], r=64, lora_alpha=93, lora_dropout=0.05, init_lora_weights=False)
        base = nn.Sequential(nn.Linear(256, width, bias=False))
        model = get_peft_model(base, config).to(ctx.device, torch.bfloat16)
        layer = base[0]
        stock = layer.forward
        install_lora_projection(model)
        x = torch.randn(2, 512, 256, device=ctx.device, dtype=torch.bfloat16, requires_grad=True)
        compare = partial(_compare, layer, stock)
        record_check(checks, f"width_{width}", partial(compare, x, True))
        if width == 256:
            record_check(checks, "partial_tile", partial(compare, x[:, :13], False))
            with model.disable_adapter():
                record_check(checks, "disabled", partial(compare, x, False))
            model.add_adapter("second", config)
            model.bfloat16()
            layer.set_adapter(["default", "second"])
            record_check(checks, "multiple", partial(compare, x, False))
    return {"checks": checks}


if __name__ == "__main__":
    run()
