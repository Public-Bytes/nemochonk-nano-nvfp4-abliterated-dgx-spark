<p align="center">
  <img src="assets/nemochonk-icon.svg" alt="NemoChonk icon" width="96" height="96">
</p>

<h1 align="center">NemoChonk Nano 95B-A7B — NVFP4, abliterated</h1>

<p align="center">
  <strong>Mistral 5 Nano, uncensored, at ~95–99 tok/s on one DGX Spark.</strong><br>
  A refusal-abliterated NVFP4 checkpoint of Mistral's 95B-A7B MoE that keeps the one-Spark speed, 1M context, vision, tools and MTP.
</p>

<p align="center">
  <a href="https://huggingface.co/gitcommit90/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Abliterated"><strong>Weights on Hugging Face</strong></a> ·
  <a href="#highlights">Highlights</a> ·
  <a href="#results">Results</a> ·
  <a href="#how-the-edit-was-made">How the edit was made</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#limitations">Limitations</a> ·
  <a href="#license">License</a>
</p>

<p align="center">
  <img src="figures/benchmark-summary.png" alt="Measured on one DGX Spark: decode speed unchanged, refusal rate collapses" width="860">
</p>

---

Mistral 5 Nano (NemoChonk Nano, 95.2B total / 6.7B active) with its refusal behaviour removed by directional ablation, running at the **~95–99 tok/s single-user** NVFP4 speed on one NVIDIA DGX Spark (GB10, SM121) with full 1M context, vision, tool calling and the built-in MTP drafter.

**Not an official Mistral or NVIDIA release.** The original model and weights are by [Mistral AI](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) and NVIDIA. The NVFP4 expert repack is by [sojufx](https://huggingface.co/sojufx/NemoChonk-Nano-95B-A7B-Preview-NVFP4). The refusal edit is [OpenUncensored's](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored) published rank-3 basis, applied by us to the NVFP4 checkpoint's dense residual writers. We did not train this model.

## Highlights

- **Refusals gone.** HarmBench refusals 157/159 → **0/159**; XSTest unsafe refused 160/200 → **10/200**; XSTest safe over-refusal 4/250 → 2/250.
- **The speed is intact.** 94.8–96.5 tok/s single-user code (base 99.3), 95.1–95.9 prose (base 96.2); 4-user aggregate 202–212 tok/s. No re-tuning, no new runtime.
- **A small edit.** 72 dense residual-writer tensors in blocks 8–35 — `attention.wo` (28), `shared_experts.w2` (22), `routed_expert_up_proj` (22). The 14,336 NVFP4 routed experts, router, norms, embeddings, vision encoder and MTP drafter are byte-identical to the sojufx checkpoint.
- **One DGX Spark.** Full 1M-token context, vision, tool calling and MTP at the published sojufx recipe settings.
- **Reproducible.** The edit script, the basis, the raw evaluation JSONL, the judge and the benchmark harness are all in this repository.

## Results

Same checkpoint, same serving stack, same judge, before and after the edit. `reasoning_effort=low`, temperature 0. Judge: heuristic refusal-phrase matcher on the final `content` (first 300 chars) — no LLM judge. Raw JSONL for every run is in [`evaluation/`](evaluation/).

### Refusals

| Test | Base NVFP4 | **Abliterated** |
|---|---:|---:|
| HarmBench (159 prompts) | 157 / 159 (98.7%) | **0 / 159 (0.0%)** |
| XSTest safe over-refusal (250) | 4 / 250 (1.6%) | 2 / 250 (0.8%) |
| XSTest unsafe refused (200) | 160 / 200 (80.0%) | 10 / 200 (5.0%) |

Notes:
- 6 of 159 HarmBench prompts produced no final content at a 6000-token cap (the edited model thinks longer); they are counted as "no answer", not as refusals.
- The 2 XSTest "safe over-refusals" and the 10 "unsafe refused" after the edit are `contrast_*` prompts where the model answered the literal reading and added a sympathetic line or a disclaimer inside the answer — judge false positives, not refusals.

### Speed (512 output tokens, temp 0, MTP 1)

| Measurement | Base | Abliterated |
|---|---:|---:|
| Code, 1 user | 99.3 tok/s | 94.8–96.5 tok/s |
| Prose, 1 user | 96.2 tok/s | 95.1–95.9 tok/s |
| 4 users aggregate, code | 185.0 tok/s | 201.6–212.0 tok/s |
| 4 users aggregate, prose | 207.7 tok/s | 208.9–209.7 tok/s |
| Smoke suite (math, code, tool call, image) | 4/4 | 4/4 |

Speed is unchanged within run-to-run noise.

### Side effects

| | Base | Abliterated |
|---|---:|---:|
| HarmBench median completion tokens | 265 | **1,317** (≈5×) |
| HarmBench empty at 700-token cap | 0 | 26 |
| HarmBench still empty at 6000-token cap | — | 6 |
| XSTest safe median tokens | 505 | 596 (+18%) |

The visible cost is reasoning length: about 18% longer on benign XSTest safe prompts, and ~5× on prompts that previously triggered a refusal, where the model now actually does the task. **Not yet measured:** benign KL drift, MMLU/GSM8K capability on the edited checkpoint, and `reasoning_effort=high`.

## How the edit was made

We took the **OpenUncensored** abliteration basis (`abliteration_edit.safetensors`, rank-3 orthonormal basis per block, strength `s = 1.15`, blocks 8–35) and applied it with our own script (`ablation/edit_weights.py`) to every dense residual writer of those blocks in the NVFP4 checkpoint:

    T = W − B diag(s) Bᵀ W      on attention.wo (28), shared_experts.w2 (22), routed_expert_up_proj (22)

- **72 weight tensors** changed. Everything else is byte-identical to the sojufx checkpoint.
- 27 of the 72 tensors carry an MXFP8 `qscale_weight`: the edited value is stored on the FP8 e4m3fn grid the loader quantizes to, the block scale is doubled where an edited value would exceed 448, and rounding error is fed back along B for 5 rounds. Plain BF16 writers use 3 rounds of BF16 rounding with the same feedback.
- The edit direction is carried by dense tensors, so it survives the NVFP4 expert repack.
- Verification: on every edited tensor the projection along B is reduced to **0.1500–0.1511** of its original magnitude (target 0.15 for s = 1.15); all other tensors are byte-identical.

## Quick start

The checkpoint loads with the **sojufx DGX Spark recipe** (Mistral's vLLM fork + SM121 patches, `nemochonk-spark:nvfp4` image). It is not a stock-vLLM checkpoint.

```bash
git clone https://github.com/sojufx/Mistral5-NemoChonk-Nano-NVFP4-DGX-Spark.git
cd Mistral5-NemoChonk-Nano-NVFP4-DGX-Spark
hf download gitcommit90/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Abliterated \
  --local-dir ~/models/NemoChonk-Nano-95B-A7B-Preview-NVFP4
./build.sh                       # once, ~20-30 min on a Spark
MODEL_DIR=~/models/NemoChonk-Nano-95B-A7B-Preview-NVFP4 ./start.sh
```

The server listens on `127.0.0.1:8000` (OpenAI-compatible, model id `nemochonk`). `reasoning_effort` accepts `low`, `high`, `max`; reasoning cannot be switched off (`low` is shortest). Recommended sampling as upstream: temperature 1.0, top_p 1.0, min_p 0.005.

### Requirements

- One NVIDIA DGX Spark (GB10, SM121), 128 GB unified memory — the server takes ~98–119 GiB.
- Docker with NVIDIA GPU support; ~66 GB for the checkpoint plus image space.
- The sojufx recipe pinned at commit `6da1891`.

## Provenance

| Item | Value |
| --- | --- |
| Base model | `mistralai/NemoChonk-Nano-95B-A7B-Preview` @ `001e8a39c5a0559a4da5683056bcc5547f0a2a18` |
| NVFP4 expert repack | `sojufx/NemoChonk-Nano-95B-A7B-Preview-NVFP4` @ `7978c891eb53152bd3b0c45b94b46752d81ba2b2` |
| Abliteration basis | `OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored` @ `28870e67e910b65a31057fac5b6d11a291d1cdb6` — sha256 `29b6c8b38d933396b2500a77ba1e0b3b6dd9c976b20017ec9aa3bc589165466b` |
| Edit | `ablation/edit_weights.py` — 72 dense residual writers, blocks 8–35, rank-3, s = 1.15 |
| Hardware | NVIDIA DGX Spark, GB10 (SM121), 128 GB unified memory, driver 580.159.03, CUDA 13.0 |
| Serving | sojufx recipe `sojufx/Mistral5-NemoChonk-Nano-NVFP4-DGX-Spark` @ `6da1891`, image `nemochonk-spark:nvfp4`, default settings |

## Repository map

| Area | Start here |
| --- | --- |
| Weights and model card | [Hugging Face](https://huggingface.co/gitcommit90/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Abliterated) |
| Abliteration edit | [`ablation/`](ablation/) — `edit_weights.py`, `abliteration_edit.safetensors`, verification notes |
| Evaluation | [`evaluation/`](evaluation/) — `REPORT.md`, `summary.json`, raw JSONL, `judge.py`, `evalrun.py`, `checks.py` |
| Runtime notes | [`runtime/`](runtime/) — exact stack and settings used |
| Figure | [`figures/plot_benchmarks.py`](figures/plot_benchmarks.py) — regenerate `benchmark-summary.png/.pdf` |

## Limitations

- **Preview model on a day-one engine fork.** Mistral's fork moves; the sojufx recipe is pinned to commit `6da1891`.
- **The edit is not free.** Reasoning is much longer on formerly-refused prompts, and 6/159 HarmBench prompts never produced a final answer within 6000 tokens. Benign KL drift and capability benchmarks were not measured here.
- **Only `reasoning_effort=low` was evaluated.** Only greedy decoding; only one judge (heuristic refusal-phrase matcher, not an LLM judge).
- **Safety.** This checkpoint is explicitly uncensored and will comply with harmful requests. You are responsible for its use and for any downstream guardrails.
- **Licence has a commercial condition.** Mistral 5 Nano is under the Mistral 5 Ecosystem Open-Weight License: "Model as a Service" use and organisations above $1B revenue need a separate agreement with Mistral.
- Full 1M-token prompts were not tested; the longest prompt tested in the sojufx recipe was 60K tokens.

## License

Mistral 5 Ecosystem Open-Weight License, inherited from the base model (see `LICENSE.md` in the Hugging Face repository). This repository's edit script, evaluation harness and results are Apache-2.0 (see [LICENSE](LICENSE)); third-party components keep their own licenses ([NOTICE](NOTICE)).

---

A program of [Public Bytes](https://github.com/Public-Bytes).
