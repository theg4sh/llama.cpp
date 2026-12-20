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

4. **Shared Expert Overlap with MoE `cache_fill` (`src/models/qwen4exp.cpp`, `src/llama-graph.{h,cpp}`):**
   - When `cache.slots_miss` is active, expands VRAM-resident `ffn_shexp` (`Q8_0`, 3.34 MB/layer) ahead of routed expert miss execution so it hides behind asynchronous `cache_fill` PCIe transfers.
   - CUPTI exclusive `cache_fill` stall drops **-17.55% (-511 ms)** at 128K (`2912 -> 2401 ms`) and **-27.63% (-296 ms)** at 32K (`1070 -> 774 ms`).

5. **Ada SM 8.9 2-Stage `Q6_K` `mmq-few` (`ggml/src/ggml-cuda/mmq-few.cu`):**
   - Specializes `Q6_K K=2048 N=5` (`ncg=1, nmt=1, has_ids=false`) on Ada SM 8.9 to drop the unused 3rd SMEM ring stage (`166 regs`, `0` spills, `0 / 1,282,560` FP32 diffs).

6. **CUDA 13+ Batched Prefill Expert Uploads (`src/llama-context.cpp`, `ggml/src/ggml-cuda/ggml-cuda.cu`):**
   - Batches host-to-device expert uploads inside `sched_copy_experts()` using `cudaMemcpyBatchAsync` (with graceful `cudaErrorNotSupported` fallback), packing `61,254` ranges into `864` batches (`+9.58%..+11.73%` warm `pp2048` prefill).

## Measured End-to-End Results (384 tok, seed 42, ABBA, 0 reallocs, 0 Xid)

| Model | Configuration | Baseline (tok/s) | Patched (tok/s) | Prefill `pp2048` | Parity |
|---|---|---:|---:|---:|---|
| Qwen3.6-35B-A3B (`UD-IQ3_S`, 3p) | Stock -> v1/v2 SM89 kernels (`f8_e4m3` KV, MTP 4) | 277.84 | **282.87** (+1.8%) | - | 6/6 exact |
| Qwen3.6-35B-A3B (`UD-IQ3_S`, 4p+RU) | v3 (`96K Q6_K` shortlist + 64-reg `grouped_moe` + `--backend-sampling`) | 293.79 / 269.04 | **332.88 / 302.65** (peak **384.9**) | - | 8/8 exact |
| Qwen3.6-35B-A3B (`UD-IQ3_S`, 4p+RU) | v3 (`96K Q4_0`) -> **v4 (+2-stage `Q6_K mmq-few`)** (greedy / chat) | 343.13 / 313.37 | **345.07 / 315.17** (+0.6% vs v3, **+24.2% vs stock**) | **3842.5** (+0.6%) | 16/16 exact |
| Qwen4-35B-A3B (`UD-IQ4_XS`, 32K) | Stock -> **v4 (`96K Q4_0` + `shexp` overlap + batched DMA)** (greedy / chat) | 164.11 (stock) / 196.54 (v3) | **199.31 / 184.10** (+1.4% vs v3, **+21.5% vs stock**) | **3871.3** (+11.7%) | 16/16 exact |
| Qwen4-35B-A3B (`UD-IQ4_XS`, 128K) | v3 (`-c 131072`, `96K Q4_0`) -> **v4 (`shexp` overlap + batched DMA)** (greedy / chat) | 175.39 / 165.55 | **179.49 / 169.11** (+2.3% / +2.1% vs v3) | **3611.5** (+9.6%) | 16/16 exact |

## Key Profiling Findings & Rejected Experiments (CUPTI 13.5, 80 ABBA runs)

- **Qwen4 MoE cache (`cache_fill`):** runs at **23.40 GB/s** on PCIe 4.0 x16 (`95%+` hit rate across `blk.16..39`).
  - Staggering `up+gate -> down` cut PCIe throughput (`23.40 -> 20.95 GB/s`) and regressed `-0.57%..-1.51%`.
  - PTX `ld.cs`/`st.cg` and register-pipelined `cache_fill` were flat/negative (`-0.1%..-0.8%`).
  - User-registered 2 MiB THP (`mmap` + `MADV_HUGEPAGE` + `cudaHostRegister`) successfully mapped `7.8-9.85 GiB` `AnonHugePages`, yet PCIe throughput stayed identical (`23.405 vs 23.395 GB/s`) and decode regressed `-0.97%..-1.16%`.
- **Qwen4 layer cutoff sweep (`-ub 1024`):** `blk.16..39` beat `blk.0..39` and `MTP n-max=3`.
- **MMQ-few `Q5_K` `nunits_stage=1` / threshold overrides:** broke FP32 parity (`19,584/36,864` diffs on `Q5_K`) and regressed decode.
- **MMVQ intra-kernel double-buffering (`IQ4_XS`, `Q8_0`, `Q6_K` `ld.cs`, `grouped_moe` `IQ2_S` prefetch):** all measured flat or negative (`-0.1%..-1.2%`) on Ada SM 8.9 due to bandwidth saturation and higher register pressure.
