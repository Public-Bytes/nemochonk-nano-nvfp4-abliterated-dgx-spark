# Abliteration edit

- `abliteration_edit.safetensors` — OpenUncensored's published per-block basis (blocks 8–35, rank-3 orthonormal
  basis per block, strength `s = 1.15`), sha256 `29b6c8b38d933396b2500a77ba1e0b3b6dd9c976b20017ec9aa3bc589165466b`.
  Source: `OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored` @ `28870e67e910b65a31057fac5b6d11a291d1cdb6`.
- `edit_weights.py` — applies the edit to the sojufx NVFP4 checkpoint (Mistral consolidated layout):

      T = W − B diag(s) Bᵀ W

  on the dense residual writers of blocks 8–35: `attention.wo` (28), `shared_experts.w2` (22),
  `routed_expert_up_proj` (22) = 72 tensors.

  * 27 of them carry an MXFP8 `qscale_weight`: the edited value is stored on the FP8 e4m3fn grid the loader will
    quantize to; a block's scale is doubled where an edited value would exceed 448; rounding error is fed back along B
    for 5 rounds.
  * 45 plain BF16 tensors: 3 rounds of BF16 rounding with the same error feedback.
  * Everything else is copied byte-for-byte.

  Usage: `python3 edit_weights.py <edit.safetensors> <checkpoint_dir> <undo.safetensors>`
  (`SRC`, `DST`, `UNDO` are constants at the top of the file; it rewrites the checkpoint in place and writes every
  original tensor to the undo file first.)

## Verification (performed on the released checkpoint)

- 72 weight tensors + 27 `qscale_weight` tensors differ from the sojufx checkpoint; all other 90,458 tensors are
  byte-identical.
- Projection along B after the edit: **0.1500–0.1511** of the original magnitude (target 0.15 for s = 1.15).
- Doubled qscale blocks: ~3,000 of 393,216 per tensor, always a power-of-two ×1 or ×2.
