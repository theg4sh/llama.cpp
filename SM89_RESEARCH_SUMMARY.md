# SM89 (RTX 4070 Ti Super) Qwen3.6 / Qwen4 CUDA Optimization Summary

Hardware: NVIDIA GeForce RTX 4070 Ti Super 16 GB GDDR6X (SM 8.9 Ada Lovelace, +1000 MHz MEM / +60 MHz CORE / 285 W), CUDA 13.5, PCIe 4.0 x16, Ryzen 9 7900X (CCD0 cores 0-5 pinned via `-Cr 0-5 --cpu-strict 1`).

## Included CUDA Kernels (`ggml/src/ggml-cuda/mmvq.cu`)

1. **Q6_K `K=256` `N=3` 16-lane half-warp specialization (`mul_mat_vec_q6_k_half_warp`):**
   - Eliminates 87.5% idle threads across the 80 Qwen4 Hyper-Connection (`[256, 8192]`) Q6_K projections.
   - Kernel latency: `10.95 us` (stock 4-warp) -> `5.85 us` (1-warp) -> **`4.75 us`** (16-lane half-warp, **2.30x** speedup).
   - SASS (`cuobjdump`, CUDA 13.5): `40` regs/thread, `0 B` SMEM, `0` local/stack spills, `0 / 122,880` FP32 differences.

2. **Grouped-token fused-SwiGLU MoE (`group_moe_ids` + `grouped_moe<IQ2_S, true>` + `grouped_moe<IQ4_XS, false>`):**
   - Targets SM 8.9, `N=5` (MTP 4 verification), top-8 routing, 256 experts (measured **37.59%** duplicate expert visits on `Qwen3.6-35B-A3B`).
   - 100% CUDA Graph compatible (zero host sync, fixed grid, `ctx.pool()` scratch, handles negative skipped IDs and fused shared experts).
   - Capping groups at 5 (`RUN_GROUP(1, 2, 3, 5)`) halves `grouped_moe<IQ2_S, true>` register pressure from `125 -> 64` regs/thread (`0` local/stack spills, doubling register-limited occupancy `16 -> 32 warps/SM`, `0 / 752,640` FP32 diffs, `+2.50 tok/s` strict ABBA on Qwen3.6).

3. **Runtime Lossless Draft-Only Shortlist LM Head (`--spec-draft-lm-head-vocab`, `--spec-draft-lm-head-type`):**
   - Builds a compact runtime MTP draft head (`q6_k` or parallel-quantized `q4_0`) from `model.output` at load time (~175-200 ms) with zero duplicate GGUF files, retaining 100% of special tokens and Cyrillic vocabulary plus highest-frequency ASCII/code/Latin tokens.
   - Runs backend top-k directly on compact draft logits and remaps only candidate IDs via `ggml_get_rows` inside the CUDA Graph (zero full-vocab `-inf` scatter). Target verification stays 100% full 248,320 `Q6_K`.

## Measured End-to-End Results (384 tok, seed 42, ABBA)

| Model | Configuration | Baseline (tok/s) | Patched (tok/s) | Peak | Parity | Graph Reallocs |
|---|---|---:|---:|---:|---|---|
| Qwen3.6-35B-A3B (`UD-IQ3_S`, 3p) | 100% VRAM, `f8_e4m3` KV, MTP 4, `-ub 2048` | 277.84 | **282.87** (+1.8%) | 317.4 | 6/6 exact | 0 / 0 |
| Qwen3.6-35B-A3B (`UD-IQ3_S`, 4p+RU) | + `--backend-sampling` + `grouped_moe` 64 regs | 293.82 | **296.32** (+0.9%) | 337.2 | 8/8 exact | 0 / 0 |
| Qwen3.6-35B-A3B (`UD-IQ3_S`, 4p+RU) | + `--spec-draft-lm-head-vocab 98304 --spec-draft-lm-head-type q6_k` (greedy / chat) | 293.79 / 269.04 | **332.88 / 302.65** (+13.3% / +12.5%) | **384.9** | 8/8 exact | 0 / 0 |
| Qwen3.6-35B-A3B (`UD-IQ3_S`, 4p+RU) | + `--spec-draft-lm-head-vocab 98304 --spec-draft-lm-head-type q4_0` (greedy / chat) | 293.79 / 269.04 | **336.09 / 310.79** (+14.4% / +15.5%) | **381.1** | 8/8 chat | 0 / 0 |
| Qwen4-35B-A3B (`UD-IQ4_XS`, 32K, 3p) | `blk.16..39` MoE cache, `q8_0` KV, MTP 2, `-ub 1024` + `--backend-sampling` | 164.11 | **182.26** (+11.1%) | **197.0** | 3/3 exact | 0 / 0 |
| Qwen4-35B-A3B (`UD-IQ4_XS`, 128K, 4p+RU) | `-c 131072` + `--spec-draft-lm-head-vocab 98304 --spec-draft-lm-head-type q4_0` (greedy / chat) | 164.96 / 155.95 | **174.31 / 165.24** (+5.7% / +6.0%) | **184.6** | 8/8 exact | 0 / 0 |

## Key Profiling Findings & Rejected Experiments (CUPTI 13.5)

- **Qwen4 MoE cache (`cache_fill`):** already runs at **22.45-22.77 GB/s** (~95% of PCIe 4.0 x16 link ceiling, `95.1%` hit rate across `blk.16..39`). Changing `CUDA_CACHE_FILL_BLOCKS` (1/2/4/8) or splitting down-weight readiness did not improve end-to-end throughput; `cache_book` exclusive stall is only `1.77 ms` (99.5% hidden).
- **Qwen4 layer cutoff sweep (`-ub 1024`):** `blk.16..39` (`175.60`) beat `blk.0..39` (`144.75`) and `MTP n-max=3` (`164.31`).
- **MMQ-few threshold overrides (`Q6_K`/`Q5_K`):** broke token parity (0/3) and slightly regressed end-to-end decode (`276.1 -> 273.6 tok/s`).
- **Q6_K packed centering (`vecdotq.cuh`):** bitwise exact, negligible gain (`+0.01..0.20%`) because `output.weight` is bandwidth-bound at `661 GB/s`.
- **Grouped MoE on Qwen4 (`N=3`, 2-pass cache):** regressed (`172.7 -> 168.2 tok/s`), intentionally restricted to `N=5` winning shapes.
