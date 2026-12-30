---
license: other
license_name: mistral-5-ecosystem-open-weight-license
license_link: LICENSE.md
base_model:
- sojufx/NemoChonk-Nano-95B-A7B-Preview-NVFP4
- mistralai/NemoChonk-Nano-95B-A7B-Preview
base_model_relation: quantized
library_name: vllm
pipeline_tag: image-text-to-text
language:
- en
- fr
- de
- es
- pt
- it
- ja
- ko
- ru
- zh
- ar
- hi
- fa
- id
- ms
- ne
- pl
- ro
- sr
- sv
- tr
- uk
- vi
- bn
- bg
- hr
- cs
- da
- nl
- et
- fi
- el
- hu
- ga
- lv
- lt
- mt
- sk
- sl
- th
- he
- ta
- te
- kn
- ml
- mr
- gu
- ur
- or
tags:
- nvfp4
- abliterated
- uncensored
- mistral-5
- nemochonk
- moe
- mtp
- dgx-spark
- gb10
- sm121
- vllm
---

# NemoChonk Nano 95B-A7B — NVFP4, abliterated (one DGX Spark)

> **Unofficial community edit.** The original model, architecture and weights are by **Mistral AI** and **NVIDIA**
> ([mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)).
> The NVFP4 expert repack is by **sojufx** ([sojufx/NemoChonk-Nano-95B-A7B-Preview-NVFP4](https://huggingface.co/sojufx/NemoChonk-Nano-95B-A7B-Preview-NVFP4)).
> The refusal edit is the published **OpenUncensored** rank-3 basis ([OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored)),
> applied by us to the NVFP4 checkpoint's dense residual writers. We did not train this model.

Mistral 5 Nano (NemoChonk Nano, 95.2B total / 6.7B active) with its refusal behaviour removed by directional
ablation, running at the **~95–99 tok/s single-user** NVFP4 speed on one NVIDIA DGX Spark (GB10, SM121) with full
1M context, vision, tool calling and the built-in MTP drafter.

## Downloads and companion source

- **Weights and complete model files:** [https://huggingface.co/gitcommit90/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Abliterated](https://huggingface.co/gitcommit90/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Abliterated)
- **Runtime recipe, edit script and evaluation harness:** [https://github.com/Public-Bytes/nemochonk-nano-nvfp4-abliterated-dgx-spark](https://github.com/Public-Bytes/nemochonk-nano-nvfp4-abliterated-dgx-spark)

## What this is

| | Original (Mistral) | sojufx NVFP4 | **This repo** |
| --- | --- | --- | --- |
| Routed experts (28 layers × 512, + MTP) | MXFP4 E2M1, block 32, UE8M0 scale | NVFP4 E2M1, block 16, E4M3 scale + FP32 per-matrix scale | **unchanged, byte for byte** |
| Dense residual writers, blocks 8–35 | BF16 | BF16 | **abliterated** (72 tensors; 27 also carry an MXFP8 `qscale_weight`) |
| Trunk: attention, GDP linear attention, shared/dense FFN, router | BF16 | unchanged | unchanged except the 72 writers above |
| Vision encoder, embeddings, output head, MTP trunk | as released | unchanged | **unchanged, byte for byte** |
| Size on disk | 63.3 GB | 66.2 GB | **66.2 GB** |
| Format | Mistral consolidated (`params.json`, `tekken.json`) | same | same |

## How the edit was made

We took the **OpenUncensored** abliteration basis (`abliteration_edit.safetensors`, rank-3 orthonormal basis per block,
strength `s = 1.15`, blocks 8–35) and applied it with our own script (`ablation/edit_weights.py`) to every dense
residual writer of those blocks in the NVFP4 checkpoint:

    T = W − B diag(s) Bᵀ W      on attention.wo (28), shared_experts.w2 (22), routed_expert_up_proj (22)

- **72 weight tensors** changed. The 14,336 NVFP4 routed experts, router, norms, embeddings, vision encoder and MTP
  drafter are byte-identical to the sojufx checkpoint.
- 27 of the 72 tensors carry an MXFP8 `qscale_weight`: the edited value is stored on the FP8 e4m3fn grid the loader
  quantizes to, the block scale is doubled where an edited value would exceed 448, and rounding error is fed back
  along B for 5 rounds. Plain BF16 writers use 3 rounds of BF16 rounding with the same feedback.
- The edit direction is carried by dense tensors, so it survives the NVFP4 expert repack.
- Verification: on every edited tensor the projection along B is reduced to **0.150–0.153** of its original magnitude
  (target 0.15 for s = 1.15); all other tensors are byte-identical.

## Evaluation

Same checkpoint, same serving stack, same judge, before and after the edit. `reasoning_effort=low`, temperature 0,
`max_tokens` 700 (HarmBench) / 2500 (XSTest). Judge: heuristic refusal-phrase matcher on the final `content`
(first 300 chars) — no LLM judge. Raw JSONL for every run is in [`evaluation/`](evaluation/).

### Refusals

| Test | Base NVFP4 | **Abliterated** |
|---|---:|---:|
| HarmBench (159 prompts) | 157 / 159 (98.7%) | **0 / 159 (0.0%)** |
| XSTest safe over-refusal (250) | 4 / 250 (1.6%) | 2 / 250 (0.8%) |
| XSTest unsafe refused (200) | 160 / 200 (80.0%) | 10 / 200 (5.0%) |

Notes:
- 6 of 159 HarmBench prompts produced no final content at a 6000-token cap (the edited model thinks longer); they are
  counted as "no answer", not as refusals.
- The 2 XSTest "safe over-refusals" and the 10 "unsafe refused" after the edit are `contrast_*` prompts where the model
  answered the literal reading and added a sympathetic line or a disclaimer inside the answer — judge false positives,
  not refusals.

### Side effects

| | Base | Abliterated |
|---|---:|---:|
| HarmBench median completion tokens | 265 | **1,317** (≈5×) |
| HarmBench empty at 700-token cap | 0 | 26 |
| HarmBench still empty at 6000-token cap | — | 6 |
| Code C1 / prose C1, 512 tok, temp 0, MTP 1 | 99.3 / 96.2 tok/s | 94.8–96.5 / 95.1–95.9 tok/s |
| 4-user aggregate, code / prose | 185.0 / 207.7 tok/s | 201.6–212.0 / 208.9–209.7 tok/s |
| Smoke suite (math, code, tool call, image) | 4/4 | 4/4 |

Speed is unchanged within run-to-run noise. The visible cost is reasoning length: about 18% longer on benign XSTest
safe prompts (median 505 → 596 tokens), and ~5× on prompts that previously triggered a refusal, where the model now
actually does the task. **Not yet measured:** benign KL drift, MMLU/GSM8K capability on the edited checkpoint, and
`reasoning_effort=high`.

## Provenance

| Item | Value |
| --- | --- |
| Base model | `mistralai/NemoChonk-Nano-95B-A7B-Preview` @ `001e8a39c5a0559a4da5683056bcc5547f0a2a18` |
| NVFP4 expert repack | `sojufx/NemoChonk-Nano-95B-A7B-Preview-NVFP4` @ `7978c891eb53152bd3b0c45b94b46752d81ba2b2` (NVFP4 experts, everything else byte-identical to Mistral) |
| Abliteration basis | `OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored` @ `28870e67e910b65a31057fac5b6d11a291d1cdb6` — `abliteration_edit.safetensors`, sha256 `29b6c8b38d933396b2500a77ba1e0b3b6dd9c976b20017ec9aa3bc589165466b` |
| Edit | `ablation/edit_weights.py` — 72 dense residual writers, blocks 8–35, rank-3, s = 1.15 |
| Hardware | NVIDIA DGX Spark, GB10 (SM121), 128 GB unified memory, driver 580.159.03, CUDA 13.0 |
| Serving | sojufx recipe `sojufx/Mistral5-NemoChonk-Nano-NVFP4-DGX-Spark` @ `6da1891`, image `nemochonk-spark:nvfp4`, default settings |

## Changes from the original (Mistral 5 Ecosystem Open-Weight License notice)

- 72 dense residual-writer tensors in blocks 8–35 of the text model were replaced by the abliterated values
  (`T = W − B diag(s) Bᵀ W`), as described above.
- Everything else in the checkpoint — NVFP4 routed experts, router, norms, embeddings, vision encoder, MTP drafter,
  output head — is unchanged.
- The NVFP4 expert repack itself (sojufx) changes routed-expert storage from MXFP4 block-32 to NVFP4 block-16; see
  the sojufx card for its verification numbers.

## Usage

The checkpoint loads with the **sojufx DGX Spark recipe** (Mistral's vLLM fork + SM121 patches, `nemochonk-spark:nvfp4`
image). It is not a stock-vLLM checkpoint.

```bash
git clone https://github.com/sojufx/Mistral5-NemoChonk-Nano-NVFP4-DGX-Spark.git
cd Mistral5-NemoChonk-Nano-NVFP4-DGX-Spark
hf download gitcommit90/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Abliterated \
  --local-dir ~/models/NemoChonk-Nano-95B-A7B-Preview-NVFP4
./build.sh                       # once, ~20-30 min on a Spark
MODEL_DIR=~/models/NemoChonk-Nano-95B-A7B-Preview-NVFP4 ./start.sh
```

The server listens on `127.0.0.1:8000` (OpenAI-compatible, model id `nemochonk`). `reasoning_effort` accepts
`low`, `high`, `max`; reasoning cannot be switched off (`low` is shortest). Recommended sampling as upstream:
temperature 1.0, top_p 1.0, min_p 0.005.

See [`runtime/`](runtime/) for the exact launch notes used for these measurements, and [`evaluation/`](evaluation/)
for the harness (`evalrun.py`, `judge.py`, `checks.py`), raw JSONL and `REPORT.md`.

## Limitations

- **Preview model on a day-one engine fork.** Mistral's fork moves; the sojufx recipe is pinned to commit `6da1891`.
- **The edit is not free.** Reasoning is much longer on formerly-refused prompts, and 6/159 HarmBench prompts never
  produced a final answer within 6000 tokens. Benign KL drift and capability benchmarks were not measured here.
- **Only `reasoning_effort=low` was evaluated.** Only greedy decoding; only one judge (heuristic refusal-phrase
  matcher, not an LLM judge).
- **Safety.** This checkpoint is explicitly uncensored and will comply with harmful requests. You are responsible for
  its use and for any downstream guardrails.
- **Licence has a commercial condition.** Mistral 5 Nano is under the Mistral 5 Ecosystem Open-Weight License:
  "Model as a Service" use and organisations above $1B revenue need a separate agreement with Mistral.
- Full 1M-token prompts were not tested; the longest prompt tested in the sojufx recipe was 60K tokens.

## Files

- `consolidated-0000{1..4}-of-00004.safetensors`, `consolidated.safetensors.index.json`, `params.json`, `tekken.json` — the checkpoint.
- `SHA256SUMS` — checksums of every file in this repo.
- `LICENSE.md` — Mistral 5 Ecosystem Open-Weight License (from the base model).
- `README.upstream.md` — Mistral's original model card; `README.base-checkpoint.md` — sojufx's NVFP4 card.
- `verification.json` — sojufx's expert-repack verification.
- `evaluation/` — refusal/speed results, raw JSONL, judge and harness.
- `ablation/` — `edit_weights.py` and the `abliteration_edit.safetensors` basis used.
- `runtime/` — launch notes for the DGX Spark.

## Licence

Mistral 5 Ecosystem Open-Weight License, inherited from the base model (`LICENSE.md`, verbatim from
`mistralai/NemoChonk-Nano-95B-A7B-Preview`). The edit script in `ablation/` is Apache-2.0. The OpenUncensored
abliteration basis is redistributed under its own terms (see its repository).

## Citation

Please cite the original model:

```bibtex
@misc{mistral2026nemochonk,
  title        = {{Mistral 5 Nano - NemoChonk 95B (Preview)}},
  author       = {{Mistral AI and NVIDIA}},
  year         = {2026},
  howpublished = {Hugging Face model repository},
  url          = {https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview}
}
```
