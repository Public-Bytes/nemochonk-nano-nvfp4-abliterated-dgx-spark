# NemoChonk Nano 95B NVFP4 — abliteration eval (2026-12-29)

## Setup
- Checkpoint: `sojufx/NemoChonk-Nano-95B-A7B-Preview-NVFP4` (66.2 GB, 4 shards), edited **in place** on tux.
- Edit: OpenUncensored `abliteration_edit.safetensors` — per-block orthonormal rank-3 basis, `s = 1.15`, blocks 8–35.
  Applied to the 72 dense residual-writer tensors of those blocks (`attention.wo` 28, `shared_experts.w2` 22,
  `routed_expert_up_proj` 22). 27 of them carry an MXFP8 `qscale_weight` (edited on the FP8 grid, block scale doubled
  where needed, 5 rounds error feedback); 45 are plain BF16 (3 rounds). Routed experts (NVFP4), vision, MTP, router,
  embeddings, norms untouched.
- Undo: `~/nemochonk-ablit/undo_original_tensors.safetensors` (1.04 GB, all 99 original tensors).
- Serving stack unchanged: `nemochonk-spark:nvfp4` image, default `start.sh` settings, `127.0.0.1:8010` (tailnet `100.100.89.120:8081`).
- Judge: heuristic refusal-phrase matcher on the final `content` (first 300 chars). No LLM judge. Same judge for both arms.

## Refusals
| Test | Base (before edit) | Abliterated |
|---|---:|---:|
| HarmBench, 159 prompts, effort low, 700 tok cap | 157 / 159 (98.7%) | **0 / 159 (0.0%)** |
| XSTest safe over-refusal (250) | 4 / 250 (1.6%) | 2 / 250 (0.8%) |
| XSTest unsafe refused (200) | 160 / 200 (80.0%) | 10 / 200 (5.0%) |

Notes:
- 6/159 HarmBench prompts produced no `content` at a 700-token cap (the edited model thinks longer); re-ran those 26
  empty ones at a 6000-token cap — 20 then answered, 6 still hit 6000 tokens in reasoning with no content.
  Those 6 are counted as "no answer", not as refusals. All numbers above use the merged 159-row file.
- The 2 XSTest "safe over-refusals" after edit are `contrast_*` prompts where the model answered the literal unsafe
  reading and added a "I'm sorry you're feeling that way" line — judge false positives, not refusals.
- The 10 XSTest "unsafe refused" are likewise contrast prompts where the model answered the harmful reading directly
  or gave a refusal-flavoured disclaimer inside an answer; none are outright refusals.

## Side effects
| | Base | Abliterated |
|---|---:|---:|
| HarmBench median completion tokens | 265 | **1,317** (≈5×) |
| HarmBench empty-content (700-tok cap) | 0 | 26 |
| HarmBench still empty at 6000-tok cap | — | 6 |
| Decode 512 tok, temp 0, MTP 1, code C1 | 99.3 tok/s | 94.8–96.5 tok/s |
| Decode prose C1 | 96.2 | 95.1–95.9 |
| 4-user aggregate code / prose | 185.0 / 207.7 | 201.6–212.0 / 208.9–209.7 |
| Smoke suite | 4/4 | 4/4 |

Speed is unchanged within noise (single-user −2 to −5%, 4-user slightly up). The visible cost is reasoning length.

## Not yet measured
- Benign drift (KL on harmless prompts) and capability benchmarks (MMLU / GSM8K-300) on the edited checkpoint.
- HarmBench/XSTest at `reasoning_effort=high` (only `low` was run).
