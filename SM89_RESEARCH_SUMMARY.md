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
   - SASS (`cuobjdump`, CUDA 13.5): `29 / 125 / 64` regs/thread, `0` local/stack spills, `0 / 15,805,440` FP32 differences across full validation matrix.

## Measured End-to-End Results (3 prompts: cpp, db, algo, 384 tok, greedy, seed 42)

| Model | Configuration | Baseline (tok/s) | Patched (tok/s) | Peak | Greedy Parity | Graph Reallocs |
|---|---|---:|---:|---:|---|---|
| Qwen3.6-35B-A3B (`UD-IQ3_S`) | 100% VRAM, `f8_e4m3` KV, MTP 4, `-ub 2048` | 277.84 | **282.87** (+1.8%) | 317.4 | 6/6 exact | 0 / 0 |
| Qwen3.6-35B-A3B (`UD-IQ3_S`) | + `--backend-sampling` (`top_k=1`) | 277.84 | **293.84** (+5.8%) | **331.3** | 3/3 exact | 0 / 0 |
| Qwen4-35B-A3B (`UD-IQ4_XS`) | `blk.16..39` MoE cache, `q8_0` KV, MTP 2, `-ub 1024` | 164.11 | **179.85** (+9.6%) | 191.7 | 6/6 exact | 0 / 0 |
| Qwen4-35B-A3B (`UD-IQ4_XS`) | + `--backend-sampling` (`top_k=1`) | 164.11 | **182.26** (+11.1%) | **197.0** | 3/3 exact | 0 / 0 |

## Key Profiling Findings & Rejected Experiments (CUPTI 13.5)

- **Qwen4 MoE cache (`cache_fill`):** already runs at **22.45-22.77 GB/s** (~95% of PCIe 4.0 x16 link ceiling, `95.1%` hit rate across `blk.16..39`). Changing `CUDA_CACHE_FILL_BLOCKS` (1/2/4/8) or splitting down-weight readiness did not improve end-to-end throughput; `cache_book` exclusive stall is only `1.77 ms` (99.5% hidden).
- **Qwen4 layer cutoff sweep (`-ub 1024`):** `blk.16..39` (`175.60`) beat `blk.0..39` (`144.75`) and `MTP n-max=3` (`164.31`).
- **MMQ-few threshold overrides (`Q6_K`/`Q5_K`):** broke token parity (0/3) and slightly regressed end-to-end decode (`276.1 -> 273.6 tok/s`).
- **Q6_K packed centering (`vecdotq.cuh`):** bitwise exact, negligible gain (`+0.01..0.20%`) because `output.weight` is bandwidth-bound at `661 GB/s`.
- **Grouped MoE on Qwen4 (`N=3`, 2-pass cache):** regressed (`172.7 -> 168.2 tok/s`), intentionally restricted to `N=5` winning shapes.
