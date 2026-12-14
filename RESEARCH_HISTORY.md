# RESEARCH_HISTORY - mz32-devel

Target: token performance on AMD EPYC 7D12 (Zen+, 32 physical cores, AVX2, no GPU).
Models: Qwen2.5-1.5B-Instruct Q4_K_M (bench), qwen4exp 35B.A3B Q4_K MoE (user).
Helper: /tmp/research.sh {build|bench|tg|pp|hist|git}.

## Checkpoint 1: branchless gemv q4_K 8x8 AVX2 kernel

- Rewrote ggml_gemv_q4_K_8x8_q8_K in ggml/src/ggml-cpu/arch/x86/repack.cpp.
- Sub-dot is now a straight-line static inline helper (no branches); 4 sub-blocks unrolled
  with _mm256_bsrli_epi128 rotations instead of a rotating q8s variable.
- b-loop processes 2 blocks per iteration: half the loop branches, two independent chains.
- Removed dead signextendlut.
- Result: greedy outputs identical; tg128 55.48 vs 55.60 (t=32), 57.78 vs 57.87 (t=16):
  flat within noise, decode is memory-bandwidth bound (~52 GB/s). Win is structural.
- ctest: 73/78 pass; 5 fails environmental (missing jinja2, sandbox network/loopback).
- Status: committed on mz32-devel.

## Checkpoint 2 research: branchless de/tokenization (2026-12-14T10:57:07Z)

Microbench (/tmp/bench_tok, 200KB corpus, Qwen2.5-1.5B vocab): tokenize 35.9 ms/pass (5.6 MB/s), detokenize 0.69 ms, token_to_piece 33 ns/token. Chrono-instrumented BPE session over 100 passes: merge loop 66% (2.61 s), regex split 16%, final list 6%, symbol->id map 5%. Merge loop is heap+hash bound, not branch bound; regex split is a per-pretype scanner. Findings: (1) text_to_token took std::string and every BPE symbol allocated one -> transparent sv_hash/sv_eq map + string_view overload; (2) per-byte std::string allocation in byte fallback -> string_view; (3) pair_hash h1^(h2<<1) is a weak mix -> boost-style combine. Measured (interleaved A/B vs master, 3 rounds): tokenize 35.26/35.54/45.61 vs master 36.05/35.86/78.75 ms/pass - small but consistent win, fewer allocations. Note: chrono instrumentation itself cost ~4 ms/pass (per-word clock calls), removed before commit.


## Checkpoint 3 research: other imperfect code places (2026-12-14T11:04:42Z)

Decode budget (1.5B Q4_K): ~900 MB weights/token at ~52 GB/s = ~17 ms, measured 18 ms/token -> ~95% of tg time is weight-read bandwidth in ggml_gemv_q4_K_8x8_q8_K. Checkpoint 1 targeted the only dominant cost. (a) MoE 35B decode: forward_mul_mat_id (ggml/src/ggml-cpu/repack.cpp) groups expert rows per token - branchy but per-token setup, dots go through the same repacked GEMV kernels; no action. (b) Sampling (src/llama-sampler.cpp): histogram bucket sort + partial_sort for top-k/top-p, already cheap; no action. (c) q4_0 GEMV (gemv_q4_b32_8x8_q8_0_lut_avx) still has the old sb-loop shape but current setup is Q4_K-only; follow-up candidate if q4_0 models matter. (d) q4_K GEMM (pp path) keeps nested loops; per-b branch is well predicted and the body is large, 2x unroll would double register pressure; left as-is.
