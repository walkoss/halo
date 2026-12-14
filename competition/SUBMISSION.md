# Faster Muse Glimmer LoRA with CUDA graphs and selective projection caching

Team lead: @walkoss · `opt-meta` · `sft-step-time` · `meta-models/Muse-Glimmer-30B`

Measured commit `2fe3eac1` against `70cd62be`. Public fork branch: [`submission/opt-meta`](https://github.com/walkoss/halo/tree/submission/opt-meta).

With `HALO_MUSE_REPLAY=1`, CUDA graphs reduce CPU launches on short inputs. At larger batches, Halo keeps selected projection outputs so backward can skip repeated multiplications. It saves MLP down outputs first: they take one-third the space of either expansion. Fused kernels reduce memory traffic, and tiled loss frees temporary workspace while returning the full logits.

## Full row: 4035.8 → 8223.3 tokens/s/GPU (2.0376×)

One B300, UltraChat `train_sft`, seed 42, 25 steps, three interleaved repeats per side after warm-up. All seven checks passed. The geometric mean counts 32k once because batch 1 is also the maximum. Rates are stock → candidate.

| Tokens | Batch 1 | Max batch | At max batch |
|---:|---:|---:|---:|
| 1024 | 1873.2 → 7334.1 | 32 | 4668.2 → 8711.5 |
| 2048 | 3358.9 → 8394.1 | 16 | 4638.6 → 8668.1 |
| 4096 | 4220.7 → 9053.2 | 12 | 4572.6 → 7857.1 |
| 8192 | 4400.5 → 9004.3 | 7 | 4525.8 → 7503.5 |
| 16384 | 4479.6 → 8954.6 | 3 | 4492.6 → 7516.7 |
| 32768 | 4389.6 → 7732.9 | 1 | 4389.6 → 7732.9 |

## Reproduce the 4k check

Run on each clean checkout in Blackwell 1.3.0 with separate scratch directories and empty caches. Cold elapsed time was 379.92 s stock and 292.17 s candidate, including downloads and startup. This check is unscored. The manifest notes give the full comparison and report commands.

```bash
env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HALO_MUSE_REPLAY=1 python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1 --root "${TMPDIR:-/tmp}/halo-data" --out "${TMPDIR:-/tmp}/halo-measure"
```

Separate deterministic audits matched stock for six updates each at 1k × 1 and 8k × 7, including clipped gradients and optimizer state. The timed loss checks allow numerical differences.

**Limits and reuse.** Single-device text LoRA and first-order gradients only. Avoid concurrent CUDA random draws. Peak reserved memory reached 250.52 GiB. Capture costs startup time, and the planner cannot guarantee fit. Long-run convergence was not tested. Model and dataset revisions are in the manifest. See the [benchmark report](artifacts/2fe3eac1/full/kit-report.txt) and [interactive writeup](https://huggingface.co/spaces/walkoss/halo-opt-meta).

## Acknowledgment

- Rules read and accepted by: @walkoss, 2026-12-06
