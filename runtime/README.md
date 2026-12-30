# Runtime — DGX Spark (GB10, SM121)

These are the exact settings used for every measurement in this repo.

## Serving stack

- Image: `nemochonk-spark:nvfp4` (built from `sojufx/Mistral5-NemoChonk-Nano-NVFP4-DGX-Spark` @ `6da1891`,
  which is Mistral's vLLM fork at `16916ca8` + SM121 patches, on `lmsysorg/sglang` arm64 base).
- Start: `./start.sh` from the sojufx recipe with `MODEL_DIR` pointing at this checkpoint.
  Defaults: NVFP4 trunk, FP8 output head + 2-bit head screen, MTP depth 1 with a 32K-vocab drafter head,
  sparse 4-bit expert kernel + overlap, fused GDP kernels, adaptive top-k, 1M context, 4 sequences.
- Port: `127.0.0.1:8000` (model id `nemochonk`). On our box it was `127.0.0.1:8010`, behind a tailnet proxy on `:8081`.

## Notes

- Weights load in ~75 s; the first start takes ~15 min (JIT + FlashInfer autotune + CUDA graph capture). Later starts
  reuse `state/autotune` and the 2-bit head screen.
- The server takes ~98–119 GiB of the 121 GiB unified memory. Stop other GPU workers first.
- `reasoning_effort`: `low` / `high` / `max`. Reasoning cannot be switched off.
- Sampling as upstream: temperature 1.0, top_p 1.0, min_p 0.005.

## Benchmark used

`evaluation/checks.py bench` — 512 output tokens, temperature 0, MTP 1, code + prose prompts, 1 user and 4 users
(see `evaluation/bench-base.jsonl`, `bench-ablit.jsonl`, `bench-ablit-2.jsonl`).
