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


## Checkpoint 3: q4_0 GEMV rewrite + MoE path research (2026-12-14T21:25:44Z)

q4_0 GEMV (gemv_q4_b32_8x8_q8_0_lut_avx, covers q4_0/iq4_nl/mxfp4): body was already straight-line (no inner sb loop), only the b-loop branched. Extracted the block body into gemv_q4_b32_8x8_block_avx2 and made the b-loop 2-blocks-per-iteration with tail, same shape as the q4_K rewrite. Bench: Q4_0 synthetic tg32 213.67 vs 212.68 baseline (flat, bandwidth-bound); real-model Q4_0 requant greedy correct ('Paris.'), tg128 61.03 t/s (~61 GB/s). Q4_K main model unchanged (55.75). MoE research: synthetic 8-expert top-2 model (/tmp/gen_bench_moe.py, /tmp/bench-moe.gguf) decodes at 33.6 GB/s effective vs dense 67.8 GB/s; thread sweep peaks at t=16 (127.35) ~= t=32 (125.23), t=64 drops (109.6). Cause: forward_mul_mat_id runs one nr=1 gemv per expert row with nc split across threads -> tiny per-call work (n_ffn/nth outputs), overhead-bound not bandwidth-bound. Matches the user's 35B log (29 vs 52 GB/s). No kernel change; thread guidance: -t 16-32 for MoE. Also noted: q4_0 GEMM has no AVX2 path (AVX512-only, generic fallback here) - larger follow-up candidate.


## Checkpoint 4: q4_K AVX2 GEMM sb unroll - reverted (2026-12-14T22:08:58Z)

Extracted the AVX2 GEMM q4_K sb body into gemm_q4_K_8x8_sub_avx2<SB, NG> (4 template calls replace the sb loop in both the 16-row and 4-row paths). Result: pp512 382.02 vs 431.81 HEAD, tg128 55.03 vs 55.24 - a real regression, A/B confirmed (not machine drift). Cause: the sb body is ~150 instructions; 4x inlined copies blow the I-cache working set, while the loop branch was free (well predicted). Lesson: the GEMV sb body was small enough to unroll profitably; the GEMM body is not. Reverted; tree kept at HEAD.


## Correction: q4_0 GEMM has an AVX2 path (2026-12-14T22:11:49Z)

Checkpoint 3 claimed gemm_q4_b32_8x8_q8_0_lut_avx lacks an AVX2 path. Wrong: the AVX2 16-row/4-row GEMM code follows the AVX512 section (the AVX512 path returns before it). Q4_0 pp512 = 2522 t/s on the synthetic model already uses it. No missing kernel here.


## Checkpoint 5: real 35B MoE validation (Qwen4-35B-A3B-Uncensored-Q4_K_M) (2026-12-14T22:33:36Z)

Update on 2026-12-19. The [operation trace](#qwen4-bandwidth-correction) replaces the 1.7 GB estimate below with 2.73 GB per token.

Ran the sweep on the real 35B (models/Qwen4-35B-A3B, 33.52 GiB Q4_K_M) with the current build (q4_K + q4_0 GEMV rewrites, vocab changes). vs user baseline 06e5baa: t=8 pp512 46.04/52.06 (noisy first run), tg128 14.99/15.02; t=16 pp512 85.20/85.39, tg128 16.42/16.41; t=32 pp512 113.04/114.48, tg128 16.80/16.87. All within noise: the GEMV rewrites are neutral on the MoE path, as expected (bandwidth-bound). t=32 remains the peak. MoE bandwidth gap persists: 16.8 t/s x ~1.7 GB active = ~28.5 GB/s vs dense ~48-52 GB/s (~60%). Candidate causes: scattered expert rows (TLB/DRAM page pressure), per-op thread sync (~64 layers x barrier), small per-thread nc slices in forward_mul_mat_id. Not resolved - needs op-level profiling to attribute.


## Checkpoint 6: op-level attribution of 35B tg (2026-12-15T08:23:27Z)

Instrumented ggml_compute_forward with clock_gettime, bucketed by op (MUL_MAT_ID / MUL_MAT / FLASH_ATTN_EXT / other). 35B tg128 t=32 = 16.5-16.7 t/s (60.4 ms/token wall).

Thread-time split (384 tokens): mm=404s (69%), mmid=124s (21%), other=51s (9%), attn=2.1s (0.4%).
Wall budget per token: mm ~33 ms, mmid ~10 ms, other ~4 ms, attn ~0.2 ms, unexplained ~13 ms (barriers, wakeups, fused nodes).
Nodes per token: mm 516, mmid 120, other 2263, attn 10 -> ~2900 barriers/token vs ~850 for dense 1.5B.

Dense 1.5B comparison (54.98 t/s, 18.2 ms/token): mm = 81% of tg time, bandwidth-bound.

Findings:
- MUL_MAT_ID runs near bandwidth peak (~59 GB/s implied): experts are fine.
- MUL_MAT (attention + shared + recurrent projections) implied only ~16 GB/s, 3.7x worse than mmid: the dense projection path is the top tg target.
- Fusion A/B (GGML_CPU_DISABLE_FUSION=1): 16.47 vs 16.53 t/s - rms_norm+mul fusion saves ~nothing here.
- ~13 ms/token unexplained = per-node barrier + thread wakeup overhead; 35B has 3.4x more nodes than dense.

Next targets: (1) why q4_K GEMV for these shapes runs at 16 GB/s (small ops: kv 256 rows, per-op overhead); (2) barrier/node overhead reduction.


## Checkpoint 7: byte-accurate bandwidth attribution (2026-12-15T08:42:11Z)

Re-ran the op instrumentation with per-op byte counters (weights bytes read per token). Corrects checkpoint 6.

35B (16.47 t/s, 60.7 ms/token): MUL_MAT reads 2.12 GB/token at ~64 GB/s, MUL_MAT_ID 0.61 GB/token at ~60 GB/s. Both bandwidth-bound, near machine peak. The checkpoint-6 claim of "mm at 16 GB/s" was wrong: the model has many more dense matrices than estimated (ssm_out, hc_* hyper-connection, indexer, output head 248320 vocab = 0.30 GB/token alone).

Dense 1.5B (54.98 t/s): mm reads 0.98 GB/token at ~53 GB/s. Also bandwidth-bound.

Conclusion: tg on this machine is bandwidth-bound for both models. Wall budget 35B: mm 32.9 + mmid 10.2 + other 4.1 + attn 0.2 = 47.4 ms accounted, ~13 ms unexplained (barriers ~2900/token, wakeups, fused nodes). If the overhead were removed, tg would approach ~21-22 t/s vs 16.5 now.

Remaining levers, in order:
1. Per-node barrier + dispatch overhead (~13 ms/token): fuse element-wise chains or reduce node count.
2. Bytes/token: fixed by quant choice (Q4_K_M given).
3. Bandwidth itself: already at ~60-64 GB/s, little headroom.

Note: fusion A/B (GGML_CPU_DISABLE_FUSION) changes tg by <1%, so element-wise compute is cheap; the overhead is in barriers/dispatch, not compute.


## cp8: barrier skipping between row-local ops (2026-12-15T23:30:02Z)

Skip the thread barrier between two consecutive ops when both split rows the same way, have equal row counts, and have no row-broadcast second input. Op classification table ggml_row_split_of(): CONTIG for flat contiguous-row ops (ADD/MUL/SUB/DIV/SCALE/FILL/OUT_PROD/SILU_BACK/SIGMOID_BACK/UNARY/ROPE/ACC/ADD_ID), STRIDED_ROW for i01-strided ops (NORM/RMS_NORM/SOFT_MAX/...), STRIDED_FLAT for flat-strided (CLAMP/ARGSORT/TOP_K/TOP_K_MASK). Excluded: single-thread, block-split (DUP/CPY/CONT), scatter (GET_ROWS/SET_ROWS), ne01-basis (SSM_CONV), GROUP_NORM. Forced barrier after fused ops. A/B under host load ~34: 35B tg128 16.22 (no skip) vs 16.50/16.51 (skip, -r 10) = +1.8%; dense tg flat at 55.5. An extra shortcut rule (single-slice cross-family pairs) gave ~+3.5% under lighter load but flaked test-llama-context 2/12, so it was dropped; sa==sb-only rule is 0/12 clean. Correctness: Paris check OK, ctest 5/5 known env fails only.


## cp8b: barrier-skip shortcut race fixed (offset views) (2026-12-16T01:11:50Z)

The cross-family barrier-skip shortcut raced in test-llama-context. Two causes found: (1) the rule must compare against the real params.nth, not a constant - test-llama-context runs 8 threads/model, so nra<=32 admitted pairs whose contig (dr*ith) and strided (ith+k*nth) splits map rows to different threads; (2) even with the right nth, offset views raced: b->src[0] can be a view into a->data with a row offset, so b reads rows owned by other threads. Fix: require b's src0 data pointer to equal a->data (direct consumption, no offset view) for both rule paths, and use nth in the shortcut. Bisect method: per-pair-class variants under --models -j4 (race only appears under parallel-worker pressure); data-ptr check gave 0/15. 35B tg128 reaches 17.05 +/- 0.05 on a quiet host (matches the earlier full-rule 17.0); dense flat. Paris check OK, ctest 5/5 known env fails.


## cp9: state-copy A/B, NUMA, thread sweep (2026-12-16T03:36:32Z)

Op re-attribution (35B, under host load ~30): GET_ROWS 9.3 ms/token, 126 nodes; the big ones read cache_s_lN (SSM state, 2 MB rows) via build_rs gather. Forced get_rs_in_place()=true emptied the gathers (240 us -> 40 ns/node) but tg was flat (16.95/16.83 vs 16.88/16.86): the 2 MB state copies are absorbed by write-combining, not a lever. --numa distribute worse (14.22 +/- 3.46), isolate flat (16.80): no pinning win. Thread sweep: dense 1.5B peaks at t=16 (57.38 +/- 0.03, +4% over t=32 = 55.2; t=20 56.74, t=28 55.77, t=64 47.4); 35B MoE peaks at t=32 (16.80; t=16 16.31, t=40 15.35). Setup guidance: small bandwidth-cheap models want physical cores only; big cache-missing models want all vCPUs. Note: a 5-arg fprintf in get_rs_in_place segfaulted while simpler prints did not - cause not chased. All debug prints removed, tree at cp8b.


## cp10: barrier attribution and view lookahead (2026-12-16T04:39:37Z)

Per-thread instrumentation (GGML_BENCH_OPS): 35B token = 64ms wall, 50ms op, 13.4ms barrier spin over 2589 barriers (466 skipped) - the cp7 'unexplained' time is barrier spin, dominated by host-load preemption (spin ~5.2us/barrier). Dense t=16 vs t=32: op identical (15.1ms), barrier spin 1.9 vs 2.4ms - the t=16 win is less spin. Barrier pair census (35B, per token): top pairs are X->VIEW (SCALE->VIEW 140), MUL_MAT->RESHAPE/VIEW (221), RMS_NORM->RESHAPE (92), CPY->VIEW (91) - view nodes carry no COMPUTE flag, so the barrier between a real op and a view is wasted (the view reads nothing) and no barrier is checked after views at all. Fix: look ahead past empty/non-compute nodes and decide the pair at the first real consumer. Result: bars 2589->2446, skips 466->609. tg flat under host load 30+ (35B 16.87/16.97 vs 16.88/16.86; dense 55.0 vs 55.2) - spin is load-dominated, not count-dominated; kept as structural improvement. Also: forced in_place A/B flat (cp9), NUMA flat, thread sweep dense t=16 +4% / 35B t=32 peak.


## cp11: graph-build and sampling phase attribution (2026-12-16T08:41:57Z)

Env-gated (GGML_TIME_PHASES) timers around build_graph/sched_alloc_graph/set_inputs/graph_compute in process_ubatch, 35B tg32 t=32 -r 3: total 60.13 ms/token, compute 59.85, build 0.11, alloc 0.10, inputs 0.05. Graph reuse works (llama-completion: graphs reused 38/39; build 1.5-1.8 ms once, then 0). llama-completion attribution: unaccounted time (incl. all sampler work) = 2.36 ms / 52 tokens = 0.05 ms/token. Conclusion: decode overhead outside compute is negligible on both paths; the only lever is compute (op work + barrier spin). Scaffolding removed.


## cp12: UNARY+MUL fusion, op census and time attribution (2026-12-16T09:56:52Z)

Census (GGML_CENSUS) of the 35B decode graph: 515 MUL_MAT + 120 MUL_MAT_ID = 43.9 ms/token at the bandwidth peak (~62 GB/s); all elementwise ops together are only ~5 ms (MUL 0.86, UNARY 0.68, ADD 0.44, RMS_NORM-fused 0.60, GET_ROWS 0.59, DSV4_HC 0.73, rest < 0.4 each). UNARY census: SIGMOID 288/graph, SILU 168, SOFTPLUS 45; 56 UNARY->MUL chains/graph. Implemented UNARY->MUL fusion for SILU/SIGMOID/SOFTPLUS (ggml_compute_forward_unary_mul_fused in unary-ops.cpp, dispatch in ggml_cpu_try_fuse_ops; f32-only like the rms_norm fusion). Gotcha: row stride nb1 can exceed ne00*4 for view/padded dst rows - index by strides, do not assert equality (test-llama-context aborted on the strict assert). A/B under load ~32 (tg128 t=32 -r 5, 3 runs each): 35B no-fusion 15.86/16.98/17.02 vs fused 17.08/17.09/17.01; dense 55.38/55.42/45.79 vs 52.28/55.62/55.59 - flat to +0.4%, never worse. Paris OK, test-llama-context 0/15, ctest 73/78 known env fails.


## cp12 sweep: final state under load ~32 (2026-12-16T10:11:33Z)

Post-cp12 sweep (load 32): 35B t=32 tg128 16.93 +/- 0.57, pp512 103.69 +/- 20; dense t=32 tg 56.06 +/- 0.05, pp 439.74; dense t=16 tg 57.83 +/- 0.04 (peak confirmed, +3.2% over t=32, pp much worse at t=16: 318 vs 440). Full compute budget 35B/token: matmul 43.9 ms at bandwidth peak, elementwise ~4 ms (now partly fused), custom hybrid ops (DSV4_HC/GATED_DELTA_NET/SSM_CONV) ~1 ms, barrier spin ~13 ms under load. Custom ops split flat element ranges (not rows) so the row-split barrier skip does not apply to them. GATED_DELTA_NET does dynamic chunking + internal barrier. Remaining levers all < 1.5 ms; quiet-host A/B of barrier work still pending (load never dropped below ~30 this session).


## cp12b: vectorize the fused UNARY*MUL kernel (AVX2) (2026-12-16T10:31:29Z)

The cp12 fused kernel was scalar expf while the unfused silu path uses AVX2 intrinsics. Added an AVX2 specialization inside apply_unary_mul_op for SILU (ggml_v_silu) and SIGMOID (ggml_v_expf), scalar fallback for the rest and non-AVX2 builds. A/B under load ~32 (tg128 t=32 -r 5, 3 runs): 35B scalar-fused 17.08/17.09/17.01 vs vec-fused 17.13/17.13 (+1 noisy 15.81); dense 55.62/55.59 vs 55.76/55.71/55.41. Small consistent gain ~0.3-0.7%. Paris OK, test-llama-context 0/15.


## Pending / incomplete tasks (as of 2026-12-17)

Update on 2026-12-19. The test environment in item 3 now passes [80 of 80 checks](#software-checks). For item 4, checkpoint 7 and the [current measurement](#qwen4-bandwidth-correction) both count 2.73 GB per token. The Q6_K scheduling change reduced one source of overhead.

1. ~~Quiet-host A/B of barrier work~~ DONE in cp14: skip confirmed +0.9% on 35B on a quiet host; toggle GGML_CPU_DISABLE_BARRIER_SKIP added.
2. ~~UNARY->SCALE fusion~~ DONE in cp15: implemented + A/B flat within noise as estimated; kept as structural improvement, toggle GGML_CPU_DISABLE_UNARY_SCALE_FUSION.
3. ctest 73/78: 5 known env fails (test-jinja-py needs jinja2, test-conversion-fp8, test-kv-cache-scales, test-arg-parser, test-model-resolution need network/loopback). Not a code issue.
4. MoE 35B bandwidth gap (~28.5 GB/s vs dense ~52): attributed to per-op thread sync (2900 nodes/token) and small per-thread slices in forward_mul_mat_id; barrier spin is load-dominated so kernel-side fixes did not help. Open.
5. q4_K GEMM 2x unroll: tried (cp4), reverted - I-cache pressure. Leave as-is unless a future shape makes the sb body dominant.
6. llama-cli broken in this sandbox (free port): use llama-completion/llama-bench.

## cp13: rebase mz32-devel onto the graph-hyperwords PoC series (2026-12-17T00:40:09Z)

Created branch research/graph-hyperwords above master and applied the 28 patches from llama-patches/patches with git am: all applied clean, no conflicts (patch base db1abdd is not in this history, so the resulting tree hash 553b312 differs from the README expectation - expected). Rebased the 16 mz32-devel commits onto it: also fully clean, no conflicts - the file sets are disjoint (patches touch pocs/hyperwords/*, common/speculative.cpp, CMakeLists, tests, docs; mz32 touches ggml-cpu repack/ggml-cpu.c/unary-ops and src/llama-vocab). Post-rebase validation: build 0 errors (test-hyperword target builds), greedy Paris OK, test-llama-context 15/15 runs x 156/156 models passed, ctest 73/78 (5 known env fails), ctest -R hyperword 2/2 passed. Benches under load ~26: dense tg128 t=32 55.62 +/- 0.02, 35B tg128 t=32 17.07 +/- 0.05 - identical to pre-rebase. Branch layout: master -> 28 PoC patches -> 16 mz32-devel commits (mz32-devel now contains everything).


## cp14: quiet-host A/B of barrier skip + GGML_CPU_DISABLE_BARRIER_SKIP toggle (2026-12-17T08:22:41Z)

Quiet window (load 0.2-3) A/B: added env toggle GGML_CPU_DISABLE_BARRIER_SKIP (same pattern as GGML_CPU_DISABLE_FUSION) in ggml-cpu.c so the cp8/cp10 barrier-skip can be A/B'd at runtime. 3 rounds alternating skip/noskip. 35B tg128 t=32 -r 5: skip 17.10/17.11 vs noskip 16.93/16.95/16.97 = consistent +0.9% for the skip on MoE. Dense t=32: 55.55-55.65 both ways = flat. Dense t=16: 57.88 vs 57.61 (+0.5%, round 1), 57.79 vs 57.73 (flat, round 3); round 2 noisy both (load spike to 31). Conclusion: barrier skip confirmed a real +0.9% on 35B even on a quiet host (not just under load), flat on dense; kept. Correctness: Paris OK, test-llama-context 156/156.


## cp15: UNARY->SCALE fusion for silu/sigmoid/softplus (2026-12-17T08:56:57Z)

Implemented the last micro-lever: ggml_compute_forward_unary_scale_fused (unary-ops.cpp) computes op(x)*s+b in one pass from op_params, dispatch in ggml_cpu_try_fuse_ops for the 80 UNARY->SCALE chains per 35B graph, gated by GGML_CPU_DISABLE_UNARY_SCALE_FUSION. A/B under load ~30 (tg128 t=32 -r 5, 3 rounds): 35B fused 17.18/17.09 vs unfused 17.12/17.17 (round 1 noisy both) = flat within noise, matching the ~0.05 ms/token estimate; dense t=32 55.92/55.71 vs 55.37/55.78 = flat. Kept as structural improvement (one less temp row per chain, never worse). Correctness: Paris OK, test-llama-context 156/156. Note: user reported n_gen 11 -> 13 t/s on the server after the rebase build - consistent with barrier skip + fusions now default-on in this tree.


## cp16: spin/pair instrumentation, ADD-chain fusion (2026-12-17T10:21:44Z)

Added two env-gated instruments in ggml-cpu.c: GGML_BENCH_SPIN=1 prints per-thread op/barrier time per graph; GGML_CENSUS_PAIRS=1 prints the compute-node pair sequence of each graph once. Measurements under load ~30: 35B t=32 = op 48.0 ms + barrier spin 10.3 ms per token; dense t=32 = op 14.9 + spin 2.1, dense t=16 = op 15.0 + spin 2.5 (same op work, less spin - confirms the t=16 dense win). Pair census 35B: top pairs VIEW->VIEW 564, ADD->ADD 241, RMS_NORM->MUL 154, UNARY(SIGMOID)->MUL 82 (fused), UNARY(SILU)->MUL_MAT 81, MUL_MAT->SCALE 81, MUL_MAT->MUL_MAT 80. ADD-run lengths: 40 chains of 7 consecutive ADDs (hyper-connections), 1 chain of 2, 103 singletons. Implemented ADD-chain fusion: ggml_compute_forward_add_chain_fused (ops.cpp) computes a+b+c+... in one AVX2 pass, dispatch walks linked ADD chains (f32, same-shape, non-broadcast operands), toggle GGML_CPU_DISABLE_ADD_FUSION. First version fused chains >=2: 35B +0.2% but dense -0.3% (fused ops force a barrier after, while ADD->ADD pairs had barrier skip). Restriction n_chain >= 3 fixes dense (55.66/55.77 = baseline restored); 35B A/B then flat (17.11-17.16 both ways - the earlier +0.2% was load noise). Kept as structural improvement: run-7 chains cost 6 fewer passes + 6 fewer dispatches each. 35B thread sweep re-confirmed t=32 peak (t=24 16.44, t=28 16.19, t=32 17.11, t=40 15.32). Correctness: Paris OK, test-llama-context 156/156 x3, ctest 75/79 (4 env fails).


## cp17: quiet spin measurement + barrier skip after fused ops (2026-12-17T11:27:58Z)

Quiet window (load 1.25): 35B t=32 = op 47.8 ms + bar 10.0 ms - spin stays ~10 ms even quiet, so it is NOT load-dominated (corrects cp10): it is rendezvous + work-imbalance latency, ~4 us/barrier at 32 threads (t=16: 7.6 ms, 3.1 us/barrier - scales with thread count). Dense quiet: t=16 57.7 vs t=32 55.5 (peak confirmed). 35B bench is noisy when external load returns (runs 10.2-14.8 until load drops). Implemented barrier skip after fused ops: all four fused kernels (RMS_NORM+MUL, UNARY+MUL, UNARY+SCALE, ADD-chain) write contiguous rows, so ggml_cpu_try_fuse_ops now reports the produced tensor + its split (GGML_ROW_SPLIT_CONTIG) and the pair check runs on it instead of forcing a barrier. Effect: 35B bars/token 2446 -> 2395 (only ~51 pairs pass - most fused outputs feed MUL_MAT which needs a barrier anyway); spin unchanged (10.7 ms, noise band) = 51 x 4 us is below noise. Kept as structural. Correctness: Paris OK, test-llama-context 156/156 x3. NOTE: dense 'regression' to 34 t/s during this checkpoint was an external load spike to 42; reruns 55.35/55.60 = baseline.


## cp18: per-thread row mapping in forward_mul_mat_id (+0.5% 35B) (2026-12-17T11:57:44Z)

Per-thread op-time spread measured (GGML_BENCH_SPIN): thread 0 slowest (51.9 ms op - it also does the MUL_MAT_ID row grouping while 31 threads wait at the internal barrier), threads 29-31 fastest (42.7 ms); wall = slowest thread. Attempt 1: redundant grouping on all threads with the shared wdata buffer - REGRESSION to 16.11-16.20 (32 threads fight over the same counts/rows cache lines, worse than the barrier + straggler). Attempt 2: per-thread slices of the row mapping (plan allocates counts+rows x n_threads; op indexes wdata_src1_end + ith*(counts_size+rows_size)), grouping on every thread, internal barrier removed. Result 17.21/17.20/17.27 vs baseline 17.11-17.16 = +0.5%, spin unchanged (10.2 ms - the 120 removed barriers are noise vs the ~2300 remaining). pp512 35B 111.62 (fine; prefill mapping slices ~16 MB work buffer). Dense unaffected (no MUL_MAT_ID). Correctness: Paris OK, test-llama-context 156/156 x3. Also: dense 35.8 +/- 3.5 run during this checkpoint was another external load spike.


## cp18b: convergence note - per-thread spread is host-level (2026-12-17T12:01:07Z)

After cp18, the per-thread op-time spread persists with a shifted pattern: threads 0/8/16 slowest (49.7-51.0 ms), threads 24/29/30/31 fastest (40.4-42.4 ms) - the slow/fast set moved between runs, so it is host placement/contention (3 other users, 64 vCPUs), not a code straggler. Wall = slowest thread (~58 ms); a perfectly balanced thread would give ~44 ms op -> ~19-20 t/s ceiling. No kernel lever left for it: MUL_MAT dynamic chunking already balances the dominant work; the residual is preemption/frequency placement outside our control. Convergence state: 35B tg 17.2-17.3 (load ~32), dense 55.5 t=32 / 57.8 t=16; all fusions in (RMS_NORM+MUL, UNARY+MUL, UNARY+SCALE, ADD-chain>=3), barrier skips in (row-local pairs, post-fusion, MUL_MAT_ID internal barrier gone), instruments GGML_BENCH_SPIN / GGML_CENSUS_PAIRS kept for future attribution.


## cp18c: BUG - dropped mul_mat_id barrier raced src1; restored (2026-12-17T15:51:17Z)

User report: server output garbage / stuck after cp18. Reproduced: 35B llama-server and llama-completion produced mixed-script garbage (non-deterministic), dense was fine. Cause: the internal ggml_barrier in forward_mul_mat_id did two jobs - it published thread-0's row grouping AND the shared src1 conversion (all threads quantize their own i11 slice of src1 into SHARED wdata, then every thread's gemv reads ALL i11 rows). cp18 removed the barrier for the grouping straggler, but the src1 reads then raced: gemv consumed rows not yet converted (stale wdata from a previous node) -> garbage tokens. Attempt-1 numbers (16.1) and cp18's +0.5% (17.20-17.27) were both measured in the racy build - bench never checks text. Fix: restore the barrier, keep per-thread mapping slices. After fix: coherent server output, test-llama-context 156/156 x3, 35B tg 17.08-17.11 = pre-cp18 baseline (17.11-17.16). Lesson: bench-only validation misses correctness; check greedy text on the MoE model too. Next: try per-thread src1 conversion to drop the barrier legally (decode cost trivial; watch pp512).


## cp18d: per-thread src1 conversion variant - flat, reverted (2026-12-17T16:12:16Z)

Tried dropping the mul_mat_id barrier legally: every thread converts ALL of src1 into its own wdata slice (no shared writes, no barrier). Build clean, outputs coherent, test-llama-context 156/156 x3. Result: 35B tg 17.13/17.05/17.14, pp512 109.84, dense 55.41 - all flat vs the barrier-restored baseline (17.08-17.11). So cp18's +0.5% (17.20-17.27) was a load window, not the missing barrier. The variant does 32x conversion work and nth x memory for nothing measurable - reverted to the simpler committed barrier version (5d770ad). Lesson: the mul_mat_id internal barrier costs ~nothing on this machine; the per-thread-spread straggler theory did not translate into wall time.

## cp19-cp23: verified CPU fixes and speed measurements (2026-12-18)

The review found that ADD fusion omitted an operand and ignored observable intermediates and element strides. Fused row ownership and reshape checks could skip required barriers. These paths made the earlier benchmark results insufficient evidence of correct execution.

- cp19 (`8a8d972`): include both initial ADD operands, preserve intermediate outputs and external uses, and require supported input strides. Expanded ADD coverage passes 27/27; 14 cases failed before the fix.
- cp20 (`efca648`): split RMS normalization and fused activations into contiguous flat row ranges. Check shape, strides and row ownership before skipping barriers; preserve abort synchronization and the reference path. Keep sigmoid's scalar expf calculation inside fusion: the vector approximation changed Qwen logits despite matching greedy text.
- cp21 (`7696df6`): build one compact expert mapping and publish it with the existing conversion barrier. Zero skipped rows once. The repack workspace now agrees with its indexing and supports repeated expert IDs. Mapping storage is 2*experts + selected_routes int64-sized entries (36 KiB for 256 experts, eight routes and 512 tokens). The generic planner also stops multiplying its sparse mapping reservation by thread count.
- cp22 (`401463d`): use portable ggml_time_us() for optional instrumentation and report its units correctly. Removed an unused fused-scale dimension. Native MSVC was not available for a Windows build.
- cp23 (`aca563e`): protect input storage reused by later outputs across all pending operations, including upcoming fused destinations. Cache the upcoming fusion decision and bound alias checks on long chains. New allocator-reuse regressions fail against the previous library and pass after the fix; all 156 generated-model context tests pass, including SmallThinker-MoE fragmented state restoration.

Hardware: AMD EPYC 7D12 32-Core Processor, one socket, 64 logical CPUs, Linux x86_64, native AVX2 CPU backend, Release build, 32 inference threads. Model: QWEN_MODEL="OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF:Q4_K_M", local snapshot 81a0b3d826fcfb27cdc3a04ee91df94218a451d7. The GGUF blob is 15de1f950864ffa55ab2dcfe1da06addb69cff87e83538afed2165024d329e05.

A/B/B/A, three repetitions per invocation: pp512 averages 110.77 -> 116.96 tokens/s (+5.6%); tg128 averages 16.72 -> 16.94 tokens/s (+1.3%). These are averages of the two reported means per variant on this host. The reference CPU library was saved after cp19 with fusion and barrier skipping disabled; the optimized library includes cp20-cp23. The benchmark executable's shared build-info label remained 7696df6 during measurement; its CPU library contained the cp23 changes. A focused RMS_NORM [256,4,33] test at 32 threads measured 26.36 -> 12.19 us per graph. These measurements do not establish gains on other hardware or models.

Validation: 514/514 focused backend cases, 24 repacked Q4_0/Q4_K routing cases, and 9/9 selected CTest tests pass. Qwen's complete logits and greedy output match the reference byte for byte for 48 steps with F16 KV and Q8_0 KV; a 512-token prefix plus eight steps also matches exactly. Qwen2.5-1.5B-Instruct Q4_K_M matches byte for byte over 48 steps. llama-server, llama-bench and llama-completion build on the current branch. Backend comparisons here use CPU reference/optimized paths and packed/unpacked weights; no second hardware backend was available.

Q4_0's 144-byte repacked blocks still use unaligned loads. This is a performance candidate, not an incorrect access; padding would increase streamed weight bytes. Qwen Q4_K_M uses the Q4_K packing, whose 1152-byte blocks and 128-byte quant-data offset preserve cache-line alignment. No speculative packing change was included without measurements.

<details>
<summary>Reproduction commands and complete A/B/B/A benchmark output</summary>

Build the reference CPU library from 8a8d972 in build-reference and the optimized tree in build, using Release and GGML_NATIVE=ON. Set QWEN_MODEL_PATH to the downloaded GGUF from the snapshot above. The reference command uses the reference shared CPU library; both commands use the same benchmark executable and model.

```sh
export QWEN_MODEL="OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF:Q4_K_M"
GGML_CPU_DISABLE_FUSION=1 GGML_CPU_DISABLE_BARRIER_SKIP=1 LD_LIBRARY_PATH=build-reference/bin build/bin/llama-bench -m "$QWEN_MODEL_PATH" -ngl 0 -p 512 -n 128 -t 32 -r 3
build/bin/llama-bench -m "$QWEN_MODEL_PATH" -ngl 0 -p 512 -n 128 -t 32 -r 3
build/bin/llama-bench -m "$QWEN_MODEL_PATH" -ngl 0 -p 512 -n 128 -t 32 -r 3
GGML_CPU_DISABLE_FUSION=1 GGML_CPU_DISABLE_BARRIER_SKIP=1 LD_LIBRARY_PATH=build-reference/bin build/bin/llama-bench -m "$QWEN_MODEL_PATH" -ngl 0 -p 512 -n 128 -t 32 -r 3

TEST_ARG_HARDWARE_CONCURRENCY=8 build/bin/test-backend-ops test -b CPU -o 'RMS_NORM,RMS_NORM_MUL_ADD,NORM,UNARY_SCALE_FUSION,SILU_MUL,SIGMOID_MUL,SOFTPLUS_MUL,ADD_ADD'
build/bin/test-tiled-mulmat
build/bin/test-barrier 4 1
ctest --test-dir build --output-on-failure -j 4 -R '^test-(tiled-mulmat|llama-context|hyperword|barrier|backend-sched|backend-tensor|quantize-fns)$'
```

control-1

```text
| model                          |       size |     params | backend    | threads |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | ------: | --------------: | -------------------: |
| qwen4exp 35B.A3B Q4_K - Medium |  33.52 GiB |    55.52 B | CPU        |      32 |           pp512 |        110.66 +/- 0.15 |
| qwen4exp 35B.A3B Q4_K - Medium |  33.52 GiB |    55.52 B | CPU        |      32 |           tg128 |         16.71 +/- 0.02 |

build: 7696df6 (58)
```

final-1

```text
| model                          |       size |     params | backend    | threads |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | ------: | --------------: | -------------------: |
| qwen4exp 35B.A3B Q4_K - Medium |  33.52 GiB |    55.52 B | CPU        |      32 |           pp512 |        116.73 +/- 0.50 |
| qwen4exp 35B.A3B Q4_K - Medium |  33.52 GiB |    55.52 B | CPU        |      32 |           tg128 |         16.90 +/- 0.02 |

build: 7696df6 (58)
```

final-2

```text
| model                          |       size |     params | backend    | threads |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | ------: | --------------: | -------------------: |
| qwen4exp 35B.A3B Q4_K - Medium |  33.52 GiB |    55.52 B | CPU        |      32 |           pp512 |        117.19 +/- 0.47 |
| qwen4exp 35B.A3B Q4_K - Medium |  33.52 GiB |    55.52 B | CPU        |      32 |           tg128 |         16.97 +/- 0.01 |

build: 7696df6 (58)
```

control-2

```text
| model                          |       size |     params | backend    | threads |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | ------: | --------------: | -------------------: |
| qwen4exp 35B.A3B Q4_K - Medium |  33.52 GiB |    55.52 B | CPU        |      32 |           pp512 |        110.87 +/- 0.20 |
| qwen4exp 35B.A3B Q4_K - Medium |  33.52 GiB |    55.52 B | CPU        |      32 |           tg128 |         16.73 +/- 0.01 |

build: 7696df6 (58)
```

</details>

## CPU decoding and token selection, 2026-12-18

### Results

AMD EPYC 7D12, 32 threads, native AVX2, CPU only. Compared with dd29dfe using saved shared libraries. A concurrent DeepSeek download was active. The Qwen run used the sampler and CPU changes before commit. Build strings below reflect the last commit at build time.

| Model | pp512 tokens/s | tg128 tokens/s |
| --- | ---: | ---: |
| Qwen4 Q4_K_M baseline, one run | 114.92 | 16.86 |
| Qwen4 Q4_K_M modified, one run | 115.73 | 16.90 |

### Token selection and verification

- AVX argmax skips blocks strictly below the current best. Ties and unordered comparisons retain scalar behavior. A single-row 248320-logit CPU graph took 178.1 vs 15.7 us (median of three runs of 2000 evaluations). All 12 ARGMAX backend cases passed.
- [Min-p](https://arxiv.org/abs/2407.01082) compacts candidates in place after checking min_keep. The unsorted 131072-candidate test-sampling benchmark at p=0.2 took 2054 vs 481 us including input copy. Default top-k chains usually present far fewer candidates.
- [Speculative rejection sampling](https://arxiv.org/abs/2211.17192) indexes draft probabilities by token ID when repeated scans cost more than building the index. On full Qwen4 logits with a forced rejection of a uniform draft over the 4096 lowest-ranked tokens, verification averaged 383 vs 26 ms over five trials. A singleton took 26.4 vs 26.5 ms. The generated fixture produced identical token counts across 50000 seeded mixed dense/sparse trials. These are isolated costs outside llama-bench.

The existing ngram-map-k drafter can verify several tokens together when output repeats the prompt. A single copy test gave 16.7 vs 41.7 tokens/s for Qwen4 with matching output. This workload favors lookup and does not predict open-ended generation. It does not use the new rejection index.

<details>
<summary>Reproduction and full llama-bench runs</summary>

```bash
export QWEN_MODEL="OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF:Q4_K_M"
# Use the downloaded files with each build.
for model in "$QWEN_GGUF"; do
    build/bin/llama-bench -m "$model" -ngl 0 -p 512 -n 128 -t 32 -r 3
    for spec in none ngram-map-k; do
        build/bin/llama-cli -m "$model" -ngl 0 -c 2048 -t 32 --no-mmproj -st --simple-io --reasoning off --temp 0 -n 128 --spec-type "$spec" --spec-ngram-map-k-size-n 4 --spec-ngram-map-k-size-m 8 --spec-ngram-map-k-min-hits 1 -p "Copy the following passage verbatim, without a preface or quotes. A CPU cache stores recently used memory close to the processor. When a program reads an array in order, successive elements often share a cache line. This reduces the number of transfers from main memory. In contrast, following a list of pointers can require a separate transfer for each element. The most useful measurements are those taken with representative data, fixed thread counts, and a repeatable workload. Compare the results across several runs before deciding whether the change is worth keeping."
    done
done
```

```text
| model                          |       size |     params | backend    | threads |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | ------: | --------------: | -------------------: |
| qwen4exp 35B.A3B Q4_K - Medium |  33.52 GiB |    55.52 B | CPU        |      32 |           pp512 |        114.92 +/- 0.31 |
| qwen4exp 35B.A3B Q4_K - Medium |  33.52 GiB |    55.52 B | CPU        |      32 |           tg128 |         16.86 +/- 0.01 |

build: dd29dfe (61)
```

```text
| model                          |       size |     params | backend    | threads |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | ------: | --------------: | -------------------: |
| qwen4exp 35B.A3B Q4_K - Medium |  33.52 GiB |    55.52 B | CPU        |      32 |           pp512 |        115.73 +/- 0.20 |
| qwen4exp 35B.A3B Q4_K - Medium |  33.52 GiB |    55.52 B | CPU        |      32 |           tg128 |         16.90 +/- 0.00 |

build: dd29dfe (61)
```

</details>

## CPU n-gram lookup and draft feedback

On AMD EPYC 7D12, the old lookup scanned 88-byte records. The new lookup probes four 8-byte key slots in one 32-byte aligned bucket. A bucket fits within one 64-byte cache line. Full key comparisons still read the token history, and a full bucket can skip a new key.

### Replay time in microseconds

These medians compare the n-gram code at a270dfd and a988c8f. The timed loop includes lookup, history updates and acceptance feedback. It excludes model inference and the initial call to common_ngram_map_begin.

| Workload | 2048 before / after | 8192 before / after | 32768 before / after |
| --- | ---: | ---: | ---: |
| Copy code | 114.31 / 94.70 | 1353.33 / 376.21 | 17230.91 / 1634.53 |
| Continue code | 194.94 / 153.74 | 1265.88 / 640.26 | 16237.57 / 2669.33 |
| Copy random tokens | 84.80 / 91.41 | 771.90 / 382.71 | 9996.14 / 1704.65 |

Use ngram-map-k with N=4, M=8 and one hit. Compile the replay with g++ -O3 -march=native and pin it with taskset -c 4. Run one warmup and seven timed trials per size.
Tokenize the concatenated baseline files common/{ngram-map,speculative,sampling,arg}.cpp with the local Qwen4 tokenizer. Use the first S tokens as the prompt and replay either the same S tokens or the next S tokens. For random copies, draw tokens from std::mt19937 seeded with 123 modulo 100000 in ascending size order.
At each step, pass the next target token as the sampled token, append it and the matching draft prefix to history, then report the accepted length for each nonempty draft. The 32768-token copy took 5905 calls after the change, down from 6169.

### CPU generation in tokens per second

Single runs with the local run-fastest.sh CLI presets, greedy sampling, reasoning off and a 128-token cap. Both columns use the updated build. The copy prompt asked for an exact copy of the first 40 lines of common/ngram-map.cpp at a270dfd. The fresh prompt asked for a C++ longest repeated substring function using a suffix array and an explanation of its complexity.

| Model and task | Speculation off | ngram-map-k 4/8, one hit |
| --- | ---: | ---: |
| Qwen2.5 copy | 50.9 | 150.4 |
| Qwen4 copy | 16.6 | 39.9 |
| Qwen2.5 fresh | 53.5 | 52.9 |

Copy outputs matched with speculation on and off. Qwen2.5 fresh outputs differed even on the earlier build. Setting -ub 1 on both runs gave matching text in this test, with prompt throughput dropping from about 320 to 70 tokens per second. The precise source of the difference remains unconfirmed.

## Gemma 4 12B CPU decoding on EPYC 7D12, 2026-12-19

I tested the Google Gemma 4 12B IT QAT Q4_0 GGUF at revision `29d097773436b69ff9feafd636ab4cf873786537` with the local Release build b86-6e489ea. The host has 32 physical cores, 64 hardware threads and 251 GiB of RAM. These are single-request CPU results with AVX2, weight repacking and a 2048-token server context.

### Memory and threads

| Threads | Prompt 64 tokens/s | Generation 24 tokens/s |
| ---: | ---: | ---: |
| 8 | 20.95 | 8.90 |
| 12 | 30.01 | 9.12 |
| 16 | 36.00 | 9.32 |
| 20 | 40.85 | 9.18 |
| 24 | 45.15 | 9.25 |
| 28 | 47.40 | 9.00 |
| 32 | 50.61 | 9.05 |
| 40 | 49.85 | 8.82 |

Each cell is the mean of two llama-bench runs. Disabling repacking reduced 32-thread prompt processing to 38.19 tokens/s. Binding 16 threads to CPUs 0-15 reduced generation to 7.74 tokens/s. Spreading them across the eight L3 caches with mask `0x55555555` reached 9.41 tokens/s, but pinning did not consistently help chat. The preset leaves scheduling to Linux.

At 9.32 tokens/s, one pass over 6.96 GB of weights per token would require 64.9 GB/s. A separate AVX2 read loop over the warm mapped GGUF reached a median 73.8 GB/s with 16 threads. This is a bandwidth estimate. The loop used four XOR accumulators per worker and a static OpenMP schedule over 128-byte chunks. Barrier time per worker per decode graph averaged 8.48 ms at 16 threads and 12.16 ms at 32 in a separate `GGML_BENCH_SPIN=1` run. I kept 32 threads for batches and used 16 for single-token decoding.

### Choosing a draft

I tested the [ggml-org Gemma assistants](https://huggingface.co/ggml-org/gemma-4-12B-it-GGUF/tree/main) with the [matching QAT base](https://gemma.ai/get-started/qat/). Both assistants passed SHA256 verification against the download manifest at revision `501d13dba70e3c02b1b12c78fd9e6b08ad413960`. The target weights stayed unchanged.

| Assistant | Maximum draft | Accepted / proposed | Mean generation tokens/s |
| --- | ---: | ---: | ---: |
| Q4_0 | 2 | 80 / 120 | 14.53 |
| Q4_0 | 3 | 90 / 145 | 16.57 |
| Q4_0 | 7 | 99 / 279 | 12.08 |
| Q8_0 | 3 | 79 / 179 | 13.03 |
| Q8_0 | 7 | 84 / 365 | 8.41 |

This sweep used MTP alone, eight draft threads and the first 48 tokens of a CPU explanation, Python function and story. Three proposals plus the current token fill one group of four rows in `ggml/src/ggml-cpu/repack.cpp`. The CPU path uses GEMM for complete groups and GEMV for leftover rows. A seven-token draft generated many more rejected tokens for only nine extra accepted tokens with Q4_0.

Copying reached 21.84 tokens/s with the three-token assistant alone. Using a six-token n-gram match before MTP raised that to 27.23, 27.82 and 32.75 tokens/s for lookup drafts of 8, 11 and 15 tokens. The preset uses 15. When the pinned 253,708,960-byte Q4_0 assistant is missing or incomplete, the launcher keeps the original four-token lookup and eight-token draft. Use `--spec-type none` to disable both.

### End-to-end comparison

Each row is a single uncached chat request to the old launcher at `99c2db1` and the tuned launcher at `be73925`. The table shows server-reported decode rates and client wall time including prompt processing. Both runs generated 477 tokens in total. The five 64-token requests averaged 8.66 and 15.73 tokens/s respectively, using the arithmetic mean of the per-request rates. Their combined wall time fell from 41.64 to 25.61 seconds.

| Prompt | Output tokens | Old tokens/s | Tuned tokens/s | Old seconds | Tuned seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU locality | 64 | 8.83 | 13.98 | 8.06 | 5.44 |
| Group words by length in Python | 64 | 8.45 | 18.73 | 8.69 | 4.60 |
| Train station story | 64 | 8.81 | 14.35 | 8.30 | 5.60 |
| Copy a paragraph | 58 | 27.16 | 33.12 | 3.90 | 3.52 |
| Vegetable storage tips | 64 | 8.85 | 14.43 | 7.99 | 5.26 |
| Binary search in Python | 64 | 8.34 | 17.15 | 8.59 | 4.70 |
| Describe 45 rows, 621 input tokens | 48 | 8.46 | 10.72 | 19.18 | 16.46 |
| JSON arithmetic | 27 | 8.83 | 22.05 | 4.07 | 2.29 |
| Sort with duplicates | 24 | 10.23 | 14.38 | 3.55 | 2.93 |
| Total | 477 | | | 72.34 | 50.82 |

Eight greedy outputs matched byte for byte. The table description differed at token 36. With lookup alone at 16 threads, the target assigned 46.81% to " and" and 46.03% to ".". With MTP at 32 threads it assigned 45.78% and 46.60% respectively. Each reproduced the corresponding prefix from the opposite thread count. The longer MTP completion gave all five requested row counts correctly. A near tie can change the greedy answer during batched verification. Both arithmetic answers used Markdown fences. Several outputs reached the token cap, so these checks cover only the measured prefixes.

A second tuned run in reverse order reached 32.41 tokens/s on copying, 13.97 on the story, 18.59 on grouping words and 13.76 on CPU locality. With temperature 0.8 and seed 1234, the CPU, grouping and story requests averaged 8.67 and 15.38 tokens/s and all three texts matched across presets. A separate Python output check with thinking on returned `84` in 383 tokens at 18.65 tokens/s. The earlier preset took the same number of tokens at 9.89 tokens/s.

### Reproduction

Set `model` to the Google GGUF path. Run one server at a time, wait for `/health` and send the same request to each. The old command uses the original n-gram settings. Check the tuned dry run for `draft-mtp`.

```bash
build/bin/llama-bench -m "$model" --offline -ngl 0 -t 32,16,24,28,12,40,20,8 -p 64 -n 24 -r 2 -o jsonl
build/bin/llama serve --offline --no-mmproj -ngl 0 -t 32 -tb 32 -c 2048 -m "$model" --host 127.0.0.1 --port 18284 -np 1 --spec-type ngram-map-k --spec-ngram-map-k-size-n 4 --spec-ngram-map-k-size-m 8 --spec-ngram-map-k-min-hits 1
./run-fastest.sh --dry-run gemma serve
./run-fastest.sh gemma serve
```

```bash
curl -fsS http://127.0.0.1:18284/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role":"user","content":"Write a Python function called group_by_length that accepts a list of words and returns a dictionary mapping each length to all the words of that length in input order. Include two examples and explain the time complexity."}],
  "temperature":0, "seed":1234, "stream":false, "cache_prompt":false, "max_tokens":64, "reasoning_effort":"none"
}'
```

## GLM-5.3 Flash Q4_K startup on local NVMe, 2026-12-19

The two files at revision `93ae818df1f051c6ae901ca798baf5e13be654b3` hold 181.37 GB. I started one CPU server at a time on the same EPYC host with 32 threads, repacking enabled and one slot. To compare the modes, run `./run-fastest.sh glm serve --load-mode auto` and `./run-fastest.sh glm serve --load-mode dio` separately. Startup ends when the server starts listening. Disk reads cover the life of each process. Peak resident memory includes mapped file pages.

| Loading | Startup seconds | Disk reads GB | Peak RSS GiB | Generation tokens/s |
| --- | ---: | ---: | ---: | ---: |
| Automatic | 383.23 | 271.92 | 237.95 | 3.88 |
| Direct I/O | 105.29 | 181.37 | 170.42 | 3.96 |

Both servers produced the same token IDs for two uncached greedy completions of 64 tokens from a 128-token prompt. Both also returned the same arithmetic and Python answers with a zero reasoning budget. The main gain was in startup. The automatic load filled system swap while the loader held mapped weights and repacked copies. The direct I/O run started with more free memory after clean file pages were released. These are single starts with different cache pressure. Direct I/O keeps the weights in RAM on this host. The GLM preset uses it by default and respects `--load-mode` and `LLAMA_ARG_LOAD_MODE`.

## CPU decode, packed weights and request controls, 2026-12-19

I compared the CPU library from `2aee09a` with the changes through `1eeab25` on an AMD EPYC 7D12 (32 cores, 64 hardware threads, 251 GiB RAM). Both builds used GCC 16.2.1, Release, native AVX2, OpenMP and CPU repacking. I used the same GGUF files and benchmark executable and selected each CPU library with `LD_LIBRARY_PATH`. The build identifier printed by the executable can stay the same.

### Gemma 4 12B QAT Q4_0

The AVX2 path with F16C and without AVX-512 groups four 144-byte blocks into 576 bytes. Each group starts with 64 bytes of scales. Each 32-byte weight load then covers four consecutive quant bytes from each of eight rows. A 32-byte-aligned base keeps those loads within one 64-byte cache line. There is no padding or GGUF format change. The grouped layout requires input widths divisible by 128 and row counts divisible by eight. Other shapes retain their existing paths.

The one-row and four-row products have separate compiled loops. Two independent, consecutive products with the same input can share one Q8_0 conversion. Pairing requires disjoint outputs, compatible shapes and repacked weights. The compute barrier after the pair protects both results. With `GGML_BENCH_SPIN=1`, pairing reduced the barrier count per decode graph from 862 to 814. Median worker time at barriers went from 8.82 to 7.64 ms over 1,936 observations per build at 16 threads. Those two measurements compare grouped weights with and without pairing.

Each cell below gives mean tokens/s over three runs. Prompt processing used 128 tokens and generation used 40. These measurements used no speculative decoding.

| Threads | Prompt before | Prompt after | Decode before | Decode after |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 36.565 | 40.964 | 9.306 | 9.388 |
| 32 | 52.152 | 58.038 | 8.986 | 9.123 |

A second 16-thread run measured 40.616 and 9.345 tokens/s. The four uncached chat requests from the Gemma section above (CPU locality, Python grouping, train station and copying) used `./run-fastest.sh gemma serve`, temperature zero, seed 1234, MTP and a 64-token limit. Each run generated identical text and 250 tokens. The table gives total request time, excluding server startup. I reversed the build order after package installation finished and kept the prompt order fixed.

| Run | Baseline seconds | Optimized seconds | Time saved |
| --- | ---: | ---: | ---: |
| Baseline first, package installation active | 19.78 | 18.62 | 5.84% |
| Optimized first, quiet host | 19.44 | 17.21 | 11.47% |

### Sparse experts and thread counts

The single-token path publishes a compact list of active slots alongside the converted inputs. Workers take cache-line-sized groups of 16 float outputs. Workers rotate the extra groups after each active slot. This retains repeated expert IDs, handles skipped slots and avoids an expert-count scan in the decode loop. The per-worker difference is at most one group over any number of active slots.

- Q4_K GEMV uses one ordered block loop. The previous pair loop and tail compiled to 15,244 bytes with 10 conditional jumps. The new function is 5,104 bytes with 7 conditional jumps. These are static counts from `objdump`. They do not measure branch misses. Qwen4 35B-A3B at 32 threads measured 16.759 tokens/s before and 16.869 with the routing change. A second comparison including the shorter loop measured 16.874 versus 16.795 for routing alone. This is too close to establish a repeatable gain. The earlier Q4_K GEMM unroll that increased instruction-cache pressure remains excluded.
- DeepSeek V4.1 Flash Q2_K_S uses the existing AVX2 dot product directly across a range of rows. A pinned synthetic test with 32 experts, eight selected slots and one token gave median times of 196 and 199 us before, 193 and 192 us after for 5120 inputs and 2304 outputs. The reverse projection gave 211 and 211 us before, 205 and 205 us after. The test used `OMP_PLACES='{0}:32:1'` and `OMP_PROC_BIND=close`. End-to-end results varied with placement, so the launcher leaves affinity unchanged.
- The DeepSeek thread sweep with rotating groups measured 22.391 prompt and 5.037 generation tokens/s at 32 threads. At 16 threads it measured 17.558 and 5.258. A two-row experiment reduced 16-thread generation to 4.935 and was dropped. With the direct row kernel, two 64-token server completions measured 5.15 and 5.05 tokens/s with 16 decode threads, 4.90 and 4.96 with 32. Both used 32 prompt threads. The DeepSeek preset now sets `-t 16 -tb 32`. Thread count can change the greedy token sequence.

### Correctness and proof scope

ASan and UBSan exposed misaligned word loads in IQ1_S and tiled IQ3_XXS, plus overflowing signed shifts in IQ3_S. The affected code and similar Q1_0, Q3_K and IQ fields now use fixed-size byte copies into native words. The compiler inlined those copies in the inspected x86 dot products. The tiled test passed with both sanitizers on native AVX2 and on AVX without AVX2. A separate release build with AVX and AVX2 disabled passed too.

All 80 CTest cases passed, including the tokenizer fixtures, Python conversion tests and context tests. The dedicated backend run passed 22/22 cases. The extended tiled test passed 89 cases plus the repacking comparisons. The Qwen2.5 CLI completed a local single-turn request.

Full float logits matched byte for byte for 24 greedy steps per model on Gemma, Qwen4 and Qwen2.5. The comparison used 32 threads, a 512-token context and FP16 KV. The prompt asked for the capital of France and an explanation of contiguous memory access. Two 64-token completions matched the baseline on GLM and on DeepSeek at each fixed thread count. DeepSeek gave 20 for a Python sum of even squares whose answer was 84 on both CPU versions with reasoning disabled. The earlier run with a 128-token thinking budget gave 84.

For templates that still open a thinking block after a request disables reasoning, the server now sets the inherited budget to zero and uses a supported low effort level when needed. Explicit budgets take precedence. GLM-5.3 Flash returned 84 with both `reasoning_effort=none` and `off`, with no reasoning text. It also passed JSON arithmetic and sorting with duplicates.

`tests/CpuKernels.v` covers the routing and rotation arithmetic, block order, byte layout, sign decoding, integer dot bounds, row strides, shared conversion and queue ownership. `tests/ReasoningBudget.v` covers budget precedence and fallback selection. Rocq 9.3 checked both modules without added axioms. The decoded-row theorem connects the physical worker rotation to one output per row and to the value expected for skipped slots. The proofs model the algorithms with explicit preconditions such as valid sizes, a suitably aligned buffer and deterministic dot products. Compiler lowering, C/C++ pointer validity, actual thread synchronization, floating-point implementation and performance still require independent checks.

### Reproduction

For the full suite, install the conversion dependencies from `requirements/requirements-convert_hf_to_gguf.txt` and Jinja2 for the Python interpreter used by CTest. Include the local `gguf-py` in `PYTHONPATH`. The external tokenizer fixtures require Git LFS. The successful run used Python 3.14, CPU PyTorch 2.11.0, Transformers 4.57.6 and Jinja2 3.1.6.

Set `gemma` and `qwen4` to the GGUF paths printed by the corresponding `./run-fastest.sh --dry-run MODEL` command. Run the benchmarks one at a time for each library. The historical DeepSeek preset was retired after `344c6a7`.

```bash
build/bin/llama-bench -m "$gemma" --offline -ngl 0 -t 16,32 -p 128 -n 40 -r 3 -o jsonl
GGML_BENCH_SPIN=1 build/bin/llama-bench -m "$gemma" --offline -ngl 0 -t 16 -p 0 -n 40 -r 3 -o jsonl
build/bin/llama-bench -m "$qwen4" --offline -ngl 0 -t 32 -p 0 -n 64 -r 4 -o jsonl
objdump -d --disassemble=ggml_gemv_q4_K_8x8_q8_K build/bin/libggml-cpu.so
build/bin/test-backend-ops test -b CPU -o MUL_MAT_ID -p 'n_mats=13'
build/bin/test-tiled-mulmat --fuzz
ctest --test-dir build --output-on-failure -j 4
```

With Rocq and Stdlib on the load path, compile and independently check the modules in a temporary directory.

```bash
proof_dir=$(mktemp -d)
cp tests/CpuKernels.v tests/ReasoningBudget.v tests/DecodeKernels.v "$proof_dir/"
(
    cd "$proof_dir" &&
    rocq compile -q CpuKernels.v &&
    rocq compile -q ReasoningBudget.v &&
    rocq compile -q DecodeKernels.v &&
    rocq check -silent -o CpuKernels ReasoningBudget DecodeKernels
)
```

## Single-token CPU projections on four local presets, 2026-12-19

I compared the CPU library from `344c6a7` with `bda710b` on an AMD EPYC 7D12 (32 cores, 64 hardware threads). Both used the same Release configuration, GCC 16.2.1, native AVX2, FMA, F16C, OpenMP and CPU repacking. I selected the library with `LD_LIBRARY_PATH` and kept the executable fixed. The executable's build ID alone does not identify the CPU library for these comparisons.

Each kernel is selected by weight format, layout and shape. A model can call several kernels per layer. Qwen2.5 uses Q4_K and Q6_K. Qwen4 uses repacked Q4_K experts, Q6_K, BF16 and F32. Gemma uses grouped Q4_0 and Q6_K. GLM uses Q4_K experts, Q8_0, BF16 and F32.

The direct row kernels keep the original SIMD reduction order. Full blocks avoid the scalar tail for BF16 and F32. The repacked Q4_K GEMV accepts a single activation row. Its general wrapper now advances by the output stride. With 512 inputs, 24 outputs, three rows and a stride of 32 floats, the old wrapper overwrote element 3 of the first row. The revised wrapper matched three separate calls and preserved all 24 padding floats.

Independent dense projections can share one conversion. Q4_K expert pairs also share the active slots for a single broadcast row. A repeated ID still writes each requested slot, and a skipped ID zeros both results. A 32-thread Qwen4 trace went from 2,485 to 2,405 graph barriers per decode step. The single-row repack scheduler rounds whole groups once per worker. The fallback handles other layouts, unsupported CPUs and reference execution.

### Branches and arithmetic

Static counts from `nm -S` and `objdump -d` on the optimized library include bounds checks, loop back edges and compiler guards. None of these six functions contained an indirect call or an integer division. These counts do not measure branch mispredictions.

| Row kernel | Code bytes | Conditional jumps |
| --- | ---: | ---: |
| Q4_K single activation | 5005 | 5 |
| Q4_0 grouped | 706 | 6 |
| Q6_K | 917 | 5 |
| Q8_0 | 263 | 4 |
| BF16 | 278 | 4 |
| F32 | 251 | 4 |

The earlier general Q4_K kernel occupied 5104 bytes and had seven conditional jumps. The grouped Q4_0 arithmetic stayed the same. Routing and shape checks still guard the specialized loops.

### Verification

The full CTest suite passed 80/80. The focused backend runs passed 15 single-vector and 42 routed cases. The tiled fuzz run passed 91 cases. Projection tests passed with fusion on and off, with ASan and UBSan on AVX2 and AVX, and in a Release build with AVX disabled. For multi-row Q8_0 on AVX, two GEMM reduction orders differed by at most 0.000031. The pair test compares independent calls byte for byte, and the numerical tests use the existing 0.001 tolerance.

At 32 threads, a 512-token context and FP16 KV, all vocabulary logits matched byte for byte at each of 24 greedy steps for Qwen2.5, Gemma and Qwen4. GLM used the local server with direct I/O. Two uncached requests with 128 prompt tokens each produced identical sequences of 64 tokens across libraries. The arithmetic, sorting and two Python output requests matched as well.

Rocq 9.3 compiled and independently checked `CpuKernels.v`, `ReasoningBudget.v` and `DecodeKernels.v` with no axioms or unsafe fixpoints. The new proofs cover row ownership, workspace bounds, padding, group and lane offsets, shared conversion, static inputs, tail elimination and integer accumulator bounds. The Q8_0 sign proof assumes activations in [-127,127]. The proofs model a deterministic SIMD step and an already published graph input. They do not verify the C/C++ compiler, hardware synchronization, floating-point instructions or speed. The proof commands appear in the preceding section.

### Preset comparison

I ran the optimized library on Qwen2.5, Gemma and Qwen4 in that order, then ran the original library in reverse order. Each benchmark used one CPU model at a time, no speculative decoding and a 64-token prompt test. The generation tests used 64 tokens and four repetitions for Qwen2.5, 40 tokens and three repetitions for Gemma, and 48 tokens and three repetitions for Qwen4. Speeds are tokens/s. Generation shows the reported mean and standard deviation. Percent changes use unrounded means.

| Preset | Threads | Prompt before | Prompt after | Decode before | Decode after | Decode change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5 1.5B | 16 | 302.626 | 306.125 | 59.185 +/- 0.127 | 60.819 +/- 0.201 | +2.76% |
| Gemma 4 12B | 16 | 40.634 | 40.930 | 9.398 +/- 0.004 | 9.402 +/- 0.007 | +0.05% |
| Qwen4 35B-A3B | 32 | 96.301 | 97.589 | 16.881 +/- 0.080 | 17.226 +/- 0.032 | +2.04% |

Qwen2.5 and Qwen4 improved in this comparison. Gemma decode changes were smaller than the variation between repetitions. I saw considerable contention when running other CPU jobs alongside these models. In one earlier Qwen4 run the tile change appeared to reduce decode from 17.19 to 16.46 tokens/s. An isolated comparison with and without that change measured 17.09 and 17.08 tokens/s.

GLM-5.3-Flash Q4_K used 32 threads and the default `./run-fastest.sh glm serve` settings. The two completions measured 3.973 and 3.817 tokens/s before, then 3.972 and 3.977 after. Two samples are too few to establish a GLM speedup. Startup took 107 and 112 seconds respectively. The second load overlapped the test suite.

### Speculative decoding checks

I compared the default `serve` settings at temperature 0, seed 1234 and `cache_prompt=false`. Gemma combined n-gram lookup with MTP. It returned the same text and accepted 167 of 270 draft tokens in both runs. Four requests took 17.147 seconds before and 17.031 after, excluding startup. The copy and arithmetic requests matched on each n-gram-only preset. Qwen2.5 accepted 50 of 53 draft tokens and Qwen4 accepted 48 of 52.

The initial Qwen4 server checks overlapped proof verification. The two requests took 5.180 seconds before and 5.688 after on Qwen4. With verification finished, I ran the baseline first and repeated the same two requests. Qwen4 measured 4.971 and 4.903 seconds. These are individual wall times for the pair of requests, excluding model loading.

### Repeating the six-preset checks

For each revision, keep a separate copy of the CPU shared library, including the versioned symlinks. Set `cpu_dir` to that directory. Set `qwen25`, `gemma` and `qwen4` to the GGUF paths from `./run-fastest.sh --dry-run MODEL`. Run each benchmark separately. For the proof commands above, set `ROCQPATH` to the directory containing `Stdlib` if it is installed outside Rocq's default search path. Keep the temporary proof directory outside that path.

```bash
export LD_LIBRARY_PATH="$cpu_dir:$PWD/build/bin"
build/bin/llama-bench -m "$qwen25" --offline -ngl 0 -t 16 -p 64 -n 64 -r 4 -o jsonl
build/bin/llama-bench -m "$gemma" --offline -ngl 0 -t 16 -p 64 -n 40 -r 3 -o jsonl
build/bin/llama-bench -m "$qwen4" --offline -ngl 0 -t 32 -p 64 -n 48 -r 3 -o jsonl
build/bin/test-backend-ops test -b CPU -o MUL_MAT -p 'm=(19|273|16401),n=1,'
build/bin/test-backend-ops test -b CPU -o MUL_MAT_ID -p 'n_mats=13'
GGML_CPU_DISABLE_FUSION=1 build/bin/test-tiled-mulmat
GGML_CPU_DISABLE_FUSION=0 build/bin/test-tiled-mulmat --fuzz
nm -S --size-sort "$cpu_dir/libggml-cpu.so" | grep ggml_gemv
objdump -d -C "$cpu_dir/libggml-cpu.so"
```

## EPYC 7D12 memory channels and expert placement, 2026-12-19

I tested the native CPU build from `bda710b` on a single-socket GIGABYTE MZ32-AR1 with an AMD EPYC 7D12. No firmware settings, memory policies for other processes or launcher defaults changed.

### What can be placed manually

Linux reports one memory-bearing NUMA node. Node 0 includes CPUs 0-63. The 32 physical cores occupy logical CPUs 0-31, and their SMT siblings occupy 32-63. Each 16 MiB L3 cache serves four physical cores. The groups start at CPU 0, 4, 8, 12, 16, 20, 24 and 28. EDAC reports four 16 GiB ranks on each of controller channels 2, 3, 4 and 5, totalling 256 GiB. EDAC channel numbers do not identify a particular motherboard slot or DRAM bank.

The cores reach memory through the socket's I/O die. The [AMD SP3 NUMA topology specification, pages 7-9](https://www.amd.com/content/dam/amd/en/documents/processor-tech-docs/specifications/56338-socket-sp3-platform-numa-topology-family-17h-models-30h-3fh.pdf#page=7) lists this channel population as the preferred four-channel arrangement under NPS1. The observed single node is consistent with that arrangement. Linux node counts alone do not prove the active hardware interleave. The [MZ32-AR1 manual, Memory Addressing](https://download.gigabyte.com/FileList/Manual/server_manual_MZ32-AR1_3001.pdf#page=73) lists NPS choices. AMD's public model table omits the OEM 7D12, so support for NPS2 or NPS4 on this specific processor remains unverified.

Linux can assign threads to CPUs and bind anonymous pages to an existing node. It cannot pick a physical channel for an expert here. The running kernel has `CONFIG_NUMA=y` and `CONFIG_NUMA_EMU` disabled. [NUMA emulation](https://docs.kernel.org/6.2/x86/x86_64/boot-options.html) would split memory logically without reprogramming the controller. [L3-as-NUMA](https://www.amd.com/content/dam/amd/en/documents/epyc-technical-docs/tuning-guides/2020-amd-epyc-7002-tg-rdbms-56949_1_0.pdf#page=8) changes how caches appear to the OS while NPS still controls channel grouping.

### First-touch experiment

A temporary local probe first wrote eight separate 512 MiB regions, one per L3 group. It queried one page per 2 MiB via `move_pages` with a null destinations array. All 2,048 samples were on node 0 in each run. I tested all 64 writer/reader group pairs in random order five times. Each pair used a randomized dependent pointer chain with 131,072 measured hops on one core and a sequential 512 MiB read across four cores in the reader group. For each reader I compared the median for its own writer with the median of the seven other writer medians. The table shows medians across readers.

| Page advice | Same group ns/hop | Other groups ns/hop | Same group GB/s | Other groups GB/s |
| --- | ---: | ---: | ---: | ---: |
| MADV_HUGEPAGE | 127.74 | 127.82 | 33.52 | 33.55 |
| MADV_NOHUGEPAGE | 154.62 | 154.63 | 33.30 | 33.34 |

Changing the first writer produced no consistent locality advantage. The page size comparison concerns the synthetic access pattern. It does not establish a model speedup from huge pages.

### CPU placement on Qwen4 35B-A3B Q4_K_M

I ran each case once in the order shown and once in reverse, with three 40-token decode repetitions per invocation. I checked the worker masks via `/proc/PID/task/*/status`. The table shows the mean and sample standard deviation over six repetitions. The results combine cache sharing, worker placement and memory traffic. They do not measure throughput per DRAM channel.

| Workers | CPU placement | Mask | Tokens/s |
| ---: | --- | --- | ---: |
| 32 | Scheduler default | unset | 16.81 +/- 0.16 |
| 32 | One per physical core | 0xffffffff | 17.59 +/- 0.12 |
| 16 | Two per L3 | 0x33333333 | 16.53 +/- 0.09 |
| 16 | Four per L3 on four groups | 0xffff | 15.25 +/- 0.08 |
| 8 | One per L3 | 0x11111111 | 15.26 +/- 0.10 |
| 8 | Four per L3 on two groups | 0xff | 9.90 +/- 0.03 |

Strict placement on physical cores improved 32-thread decode by 4.67%. I also ran four uncached requests through the Qwen4 server with the default n-gram settings, in both orders. Outputs, finish reasons and draft counts matched for 209 generated tokens per run. Total request time excluding startup went from 14.186 to 13.450 seconds in the first comparison and from 13.889 to 13.441 seconds in the reverse comparison.

Use the CPU mask only on a host with this CPU numbering and the corresponding allowed CPU set. Set `model` to the GGUF path from `./run-fastest.sh --dry-run qwen4`. For the other rows, change the worker count and mask together.

```bash
numactl --hardware
lscpu -e=CPU,NODE,SOCKET,CORE,CACHE
grep -H . /sys/devices/system/edac/mc/mc0/rank*/{dimm_location,size}
build/bin/llama-bench -m "$model" --offline -ngl 0 -t 32 -p 0 -n 40 -r 3 -o jsonl
build/bin/llama-bench -m "$model" --offline -ngl 0 -t 32 -p 0 -n 40 -r 3 -o jsonl -C 0xffffffff --cpu-strict 1
./run-fastest.sh qwen4 serve --cpu-mask 0xffffffff --cpu-strict 1
```

### Expert allocation and a two-node design to test

The Qwen4 process had about 17.2 GiB of resident mapped GGUF data and 14.8 GiB of anonymous memory on node 0 during a sampled run. These figures include other weights and runtime buffers. In `src/llama-mmap.cpp`, the file mapping is read-only and shared. [Linux NUMA policy](https://docs.kernel.org/admin-guide/mm/numa_memory_policy.html) ignores a VMA binding on those shared regular-file pages. In `ggml/src/ggml-cpu/repack.cpp`, `ggml_backend_cpu_repack_buffer_type_alloc_buffer` uses the ordinary CPU allocator and the Q4_K repacker writes the destination sequentially. The CPU allocator normally requests 64-byte alignment. The decode scheduler in `ggml-cpu-impl.h` divides each selected expert into 16-output groups. Pinning workers alone leaves page ownership unchanged.

I would keep the present firmware configuration as the baseline. If the installed firmware offers NPS2 for this CPU, test it as a separate maintenance experiment with memory interleaving on Auto. First confirm two nodes with both CPUs and usable RAM, then measure local versus cross-node access. A firmware menu option or two software node IDs alone do not establish physical locality. Avoid assuming that NPS4 gives four useful memory domains with this population.

If two real memory domains show a local advantage, split each selected projection by output rows across both domains. The current scheduler uses all workers on every active expert. Placing whole experts round-robin while keeping this scheduler would send one worker group across the fabric for every selected expert. With row splitting, each node reads its own weights and writes its part of the output. Both nodes can reuse the small activation vector. Preserve the active ID list, repeated IDs and skipped outputs. Keep load balancing within each node.

| Local projection | Weight size per expert | Output rows per half | 4 KiB pages per half |
| --- | ---: | ---: | ---: |
| Qwen4 gate or up Q4_K | 576 KiB | 256 | 72 |
| Qwen4 down Q4_K | 576 KiB | 1,024 | 72 |
| Qwen4 down Q6_K | 840 KiB | 1,024 | 105 |
| GLM gate or up Q4_K | 4,608 KiB | 1,024 | 576 |
| GLM down Q4_K | 4,608 KiB | 2,048 | 576 |

Each half ends on a 16-row boundary. Its byte size is a multiple of 4 KiB, assuming full quantization blocks. A separate local Rocq check verified these identities and non-overlap for page-aligned ranges. Use one page-aligned anonymous arena per node and a single-node `mbind(MPOL_BIND)` before any writes. Place each half at a node-local offset. Separate arenas avoid mixing node owners within a 2 MiB transparent huge page. Verify residency with `move_pages`, compare logits and benchmark before enabling this path. GLM's routed weights alone total 159.47 GiB, so duplicating the full set would exceed this host's memory.

This initial experiment covered one node. The [follow-up placement tests](#epyc-cpu-pinning-and-two-node-expert-placement-2026-12-19) cover the opt-in CPU_REPACK implementation. [Upstream PR 32461](https://github.com/ggml-org/llama.cpp/pull/32461) explores node-local tensor parallelism.

## Arch Linux kernel comparison for CPU inference in KVM, 2026-12-19

I would keep the installed Arch kernel for generation throughput. [PREEMPT_RT](https://docs.kernel.org/core-api/real-time/theory.html) improves the scheduler's ability to interrupt kernel work by changing locking and interrupt handling. That helps applications with deadlines. [Red Hat's guidance](https://docs.redhat.com/en/documentation/red_hat_enterprise_linux_for_real_time/8/html/installing_rhel_8_for_real_time/assembly_installing-rhel-for-real-time_installing-rhel8-for-real-time) discusses the potential cost in throughput. On this board the firmware and memory controller still determine the physical channel mapping.

I booted the installed kernel and verified Arch packages for [RT](https://archlinux.org/packages/extra/x86_64/linux-rt/), [Zen](https://archlinux.org/packages/extra/x86_64/linux-zen/), [LTS](https://archlinux.org/packages/core/x86_64/linux-lts/) and [RT-LTS](https://archlinux.org/packages/extra/x86_64/linux-rt-lts/) in disposable KVM guests. The installed kernel, boot configuration and BIOS stayed unchanged. Each guest used 4 GiB, two four-core virtual nodes, the host CPU model and the same CPU build from `bda710b`. I copied the read-only Qwen2.5 1.5B Q4_K_M image into guest RAM before each run. I pinned vCPUs 0-7 individually to host CPUs 0-7 before starting the guest, with QEMU management on CPU 8. Early runs that allowed vCPU migration varied widely and are excluded.

The table reports mean tokens/s with sample standard deviation in parentheses. Each kernel ran four repetitions per boot across two boots. I reversed the order on the second pass. I tested lazy preemption separately in two further boots.

| Guest kernel | Active preemption | Prompt 128 | Generate 64 |
| --- | --- | ---: | ---: |
| 7.3.8-arch1-1 | full | 189.82 (3.28) | 31.71 (0.10) |
| 7.3.10-rt2-arch1-1-rt | RT, lazy | 193.20 (0.97) | 31.28 (0.11) |
| 7.3.9-zen1-1-zen | full | 188.87 (4.07) | 31.75 (0.13) |
| 6.18.68-2-lts | voluntary | 192.16 (3.69) | 32.01 (0.08) |
| 6.18.69-rt10-arch1-1-rt-lts | RT, lazy | 192.51 (0.98) | 31.39 (0.08) |
| 7.3.8-arch1-1 with `preempt=lazy` | lazy | 190.77 (3.81) | 31.68 (0.10) |

```sh
llama-bench -m /model.gguf --offline -ngl 0 -t 8 -C 0xff --cpu-strict 1 -p 128 -n 64 -r 4 -o jsonl
```

The [kernel parameter documentation](https://docs.kernel.org/admin-guide/kernel-parameters.html) describes dynamic preemption. The 7.3.8 guest exposed only full and lazy in `/sys/kernel/debug/sched/preempt`. Its boot log rejected `preempt=none` and `preempt=voluntary` and retained full preemption. I excluded those attempts from the table.

RT processed prompts about 1.8% faster and generated about 1.3% slower than the installed kernel in this test. LTS had the highest generation rate, about 1% ahead. These small differences are specific to this guest, workload and kernel builds. The host scheduler still controls vCPU execution. The test does not isolate preemption from other build differences or measure tail latency under interrupt load. A bare-metal comparison with a representative MoE workload would be needed before switching kernels.

## EPYC CPU pinning and two-node expert placement, 2026-12-19

### Single-node presets

On the 7D12 host, `run-fastest.sh` now passes `--cpu-mask 0xffffffff --cpu-strict 1` for Qwen4 and GLM-5.3 Flash. It checks the CPU model, node count, allowed CPUs, SMT pairs and all eight L3 groups. It leaves placement to the caller for custom thread counts, CPU masks, NUMA policies, restricted CPU sets and model overrides. Pass `--cpu-strict 0` to opt out. On one NUMA node Linux cannot direct an expert to an individual physical memory channel.

I compared worker placement on the EPYC with `llama-bench` using one generation stream and 40 generated tokens. These are native CPU results with no GPU offload. I kept speculation off for these backend measurements. The initial comparison ran each Qwen4 configuration in a separate process with three repetitions. The 16-thread trials used `0x33333333` to spread workers across all L3 groups. They kept their previous defaults because the measured differences were small.

| Model | Threads | Scheduler tokens/s | Pinned tokens/s |
| --- | ---: | ---: | ---: |
| Qwen4 35B-A3B Q4_K_M | 32 | 16.89 | 17.58 |
| GLM-5.3 Flash Q4_K | 32 | 3.96 | 4.02 |
| Qwen2.5 1.5B Q4_K_M | 16 | 61.19 | 61.81 |
| Gemma 4 12B Q4_0 | 16 | 9.40 | 9.46 |

I excluded an initial GLM run that overlapped the guest tests. I repeated GLM with direct I/O and four samples per mask in the same process, starting with the empty mask. Its unpinned samples were 3.960, 3.957, 3.954 and 3.963 tokens/s. Pinned samples were 4.015, 4.026, 4.022 and 4.019. These results cover a short generation benchmark on this CPU. The full launcher can use different thread counts for prompt processing.

```sh
./build/bin/llama-bench --offline -ngl 0 -m "$model" -t 32 -p 0 -n 40 -r 3 -o jsonl
./build/bin/llama-bench --offline -ngl 0 -m "$model" -t 32 -p 0 -n 40 -r 3 -o jsonl -C 0xffffffff --cpu-strict 1
./build/bin/llama-bench --offline -ngl 0 -m "$glm_first_shard" --load-mode dio -t 32 -p 0 -n 40 -r 4 -o jsonl -C 0x0,0xffffffff --cpu-strict 1
```

### Warm-cache recheck after the backend change

After the large GLM guest exited, the first Qwen4 run had a strong warm-up effect. Its four scheduler samples climbed from 10.52 to 15.42 tokens/s. I excluded those runs from the affinity comparison. I read each model into the file cache first, then ran four repetitions with each mask in the same process, in the order shown.

| Model | Scheduler tokens/s | Pinned tokens/s | Difference |
| --- | ---: | ---: | ---: |
| Qwen4 Q4_K_M | 17.06 | 17.88 | +4.80% |

```sh
cat "$model" >/dev/null
./build/bin/llama-bench --offline -ngl 0 -m "$model" -t 32 -p 0 -n 40 -r 4 -o jsonl -C 0x0,0xffffffff --cpu-strict 1
```

### Two-node experiment

Use the following commands on a Linux system with two memory-bearing nodes. Check the physical topology and available memory first. The launcher can detect the two node IDs. Measure local and remote bandwidth on the physical machine before using the split for production. Leave enough free memory on each node for its half of the expert weights and other allocations.

```sh
numactl --hardware
GGML_CPU_NUMA_EXPERTS=1 ./run-fastest.sh --dry-run qwen4
GGML_CPU_NUMA_EXPERTS=1 ./run-fastest.sh qwen4
GGML_CPU_NUMA_EXPERTS=1 ./run-fastest.sh glm
```

The backend requires both `GGML_CPU_NUMA_EXPERTS=1` and `--numa distribute`. The launcher adds the flag for the three MoE presets when it sees memory nodes 0 and 1 and no manual override. For custom thread counts pass the NUMA flag explicitly. Unset the variable to restore ordinary placement. Use the same explicit NUMA policy in both benchmark runs. The following commands assume the environment variable starts unset.

```sh
./build/bin/test-tiled-mulmat --numa
./build/bin/llama-bench --offline -ngl 0 -m "$model" --numa distribute -t 32 -p 128 -n 64 -r 5
GGML_CPU_NUMA_EXPERTS=1 ./build/bin/llama-bench --offline -ngl 0 -m "$model" --numa distribute -t 32 -p 128 -n 64 -r 5
```

The implementation in `6860509` targets the Linux x86-64 AVX2/F16C CPU_REPACK build used here, with AVX-512 disabled and 4 KiB pages. It checks the allowed CPUs on both nodes, tests [page binding](https://man7.org/linux/man-pages/man2/mbind.2.html) and verifies two probe pages with [move_pages](https://man7.org/linux/man-pages/man2/move_pages.2.html). If the probe fails it keeps default placement. Later binding failures produce a warning, and the affected pages can be remote.

The loader stores the lower output rows of all experts together on node 0 and their upper rows together on node 1. Eligible tensors are contiguous 3D Q4_K or Q6_K projections with complete quantization blocks, 16-row groups and page-aligned halves. Q4_K keeps the existing 8-row packing. Q6_K retains its raw rows inside each half. Both formats use private memory. A neighboring allocation can fault a huge page before the loader calls `mbind`. The loader applies both policies, then uses [MADV_DONTNEED](https://man7.org/linux/man-pages/man2/madvise.2.html) on the private destination before overwriting it. This preserves the original GGUF and avoids binding shared file pages.

Even workers run on node 0 and odd workers run on node 1, each on one of the CPUs allowed at initialization. The existing scheduler rotates extra output groups within each node. A single worker handles both halves. Repeated and skipped IDs keep their original meanings. The Q6_K prefill path uses the existing tiled kernel when enough prompt rows select the same expert. Substituting individual matrix-vector products changed the reduction order and caused Qwen4 to diverge during an initial 128-token prompt test.

### Validation

Linux exposes one memory-bearing node on this host. I used disposable KVM guests for the two-node checks. This validates the Linux page policy and numerical output. It does not measure a hardware NUMA speedup.

* The placement test used one, three and eight workers with Q4_K and Q6_K, batches of one and nine, four routing patterns and paired projections. It queried every page in each test tensor and compared the results with the ordinary CPU backend. The test detected pages faulted before binding and now passes with the private destination reset.
* With two virtual nodes, Qwen4 had 240 bound ranges. Each node held 2,380,800 pages of expert weights (9,300 MiB), with zero pages on the wrong node in `/proc/self/numa_maps`. Q6_K placement added 4,200 MiB to the CPU_REPACK allocation, bringing that buffer to 19,161.38 MiB. Account for this extra private memory when using mmap.
* Eight guest workers processed a 128-token prompt and 24 greedy steps per Qwen4 preset. Every vocabulary logit matched byte for byte with the ordinary `--numa distribute` run. A separate diagnostic reproduced the original mismatch with Q6_K alone and matched with Q4_K alone. With tiled multiplication disabled on both sides, the original discrepancy disappeared.
* The full GLM-5.3 Flash comparison used 16 guest workers, a 32-token input and eight greedy steps. Every vocabulary logit matched byte for byte. Across 252 bound ranges each node held 20,901,888 pages (81,648 MiB) with no remote pages. The guest read the 9 MiB metadata shard from RAM and the large shard from a read-only virtual disk using direct I/O. For this test only, the file reader obtained the raw block device size with `lseek(SEEK_END)` because `fstat` returns zero for that device. The guest CPU backend was byte-identical to the native build.
* The native build passed all 80 CTest cases, the tiled matrix fuzz test, 57 targeted CPU matrix cases, a portable build and the two-node AddressSanitizer and UndefinedBehaviorSanitizer test with leak detection disabled in the guest. The Rocq checks in `tests/DecodeKernels.v` cover the observed page sizes, disjoint half ranges, worker ranks and the expert index calculation.

## Automatic MoE worker placement on Linux x86-64, 2026-12-19

Commit `e7f2c79` moves placement from the EPYC-specific mask in `run-fastest.sh` into the ggml CPU thread pool. On a single node the backend checks for an active `MUL_MAT_ID` in the graph. The workers share the selected experts' output rows. Each participating worker uses one physical core for the graph and restores its previous mask at the end. Dense graphs keep their existing placement. Binding a thread permanently to a particular expert would leave it idle whenever routing skips that expert.

The submitting thread reads its [allowed CPUs](https://man7.org/linux/man-pages/man2/sched_setaffinity.2.html) and caches [sibling groups](https://docs.kernel.org/admin-guide/cputopology.html) and shared cache groups from sysfs. It picks one allowed sibling per core, taking cores from different L3 groups in rounds. Each worker checks its own allowed mask before binding. Missing topology, multiple nodes, too few physical cores, an explicit CPU mask, an active NUMA strategy or an OpenMP placement setting leave scheduling to the existing policy. Use separate CPU sets for simultaneous inference processes to keep them from picking the same cores. The two-node `GGML_CPU_NUMA_EXPERTS=1` path remains separate.

Use `GGML_CPU_MOE_AFFINITY=0` to disable automatic placement. The launcher also honors its previous `--cpu-strict 0` opt-out. These settings do not move weight pages or choose a physical DRAM channel.

I used the 32-core EPYC 7D12 with 64 logical CPUs, eight L3 groups and one Linux memory node. The Qwen4 35B-A3B Q4_K_M measurements below use CPU generation only. I ran each command in its own process and repeated the sequence in reverse order. Each mean and sample standard deviation covers eight samples. The worker masks observed during automatic placement covered CPUs 0-31 individually.

| Placement | Tokens/s, mean (sample SD) | First process | Second process |
| --- | ---: | ---: | ---: |
| Scheduler | 17.063 (0.120) | 17.068 | 17.058 |
| Automatic | 17.748 (0.117) | 17.754 | 17.741 |
| Previous explicit mask | 17.766 (0.125) | 17.757 | 17.776 |

The automatic policy gained 4.0% over the scheduler and came within 0.11% of the previous preset. The GLM-5.3 Flash Q4_K direct I/O check also gave similar rates with both policies. Three 24-token samples in one process averaged 4.006 tokens/s with automatic binding, followed by 4.005 tokens/s with the explicit mask. The automatic run used all 32 physical cores individually.

Pinning does not reserve a CPU. During a separate correctness check I saw long waits when other test processes shared the same logical CPUs as the pinned workers. Giving them separate CPU sets restored progress. Disable automatic binding on a busy machine if the workers cannot get dedicated CPU time.

```sh
bench=(build/bin/llama-bench -m "$model" --offline -ngl 0 -t 32 -p 0 -n 48 -r 4 -o jsonl)
GGML_CPU_MOE_AFFINITY=0 "${bench[@]}"
"${bench[@]}"
"${bench[@]}" -C 0xffffffff --cpu-strict 1
taskset -c 2-17 build/bin/test-tiled-mulmat --affinity
build/bin/llama-bench -m "$glm" --offline --load-mode dio -ngl 0 -t 32 -p 0 -n 24 -r 3 -C 0x0,0xffffffff --cpu-strict 1 -o jsonl
```

## Page sizes for repacked CPU weights, 2026-12-19

Keep `GGML_CPU_REPACK_PAGES=auto` on this EPYC host. Linux already uses transparent huge pages for most of the repacked Qwen4 weights. Explicit 2 MiB advice produced a similar result. Reserving 1 GiB pages would consume additional memory for very little measured benefit in the guest.

Commit `3ed924f` adds per-buffer controls on Linux x86-64. The policy covers CPU_REPACK allocations of at least 2 MiB. It leaves the original GGUF, file-backed weights, KV cache, activations and system settings alone.

| Value | Behavior |
| --- | --- |
| `auto` or unset | Use the existing allocator and kernel policy. The two-node split retains its private anonymous mapping. |
| `4K` | Use a private anonymous mapping with `MADV_NOHUGEPAGE`. |
| `2M` | Request [transparent huge pages](https://docs.kernel.org/admin-guide/mm/transhuge.html) with `MADV_HUGEPAGE` before first touch. Linux can use smaller pages. |
| `1G` | Request [HugeTLB](https://docs.kernel.org/admin-guide/mm/hugetlbpage.html) for buffers of at least 1 GiB. Allocation rounds up to whole GiB. An unavailable pool, insufficient privileges, a smaller buffer or split NUMA placement triggers a warning and a THP request. |

I used the same Qwen4 model and native benchmark as in the placement comparison with automatic binding enabled. The native run order was 4K, 2M, auto, auto, 2M, 4K. The host had THP set to `always`, defragmentation set to `madvise` and no reserved HugeTLB pages. The guest used the same CPU backend, 88 GiB RAM, 16 reserved 1 GiB pages, one virtual node, eight pinned workers and a separate housekeeping CPU. I copied the model into a guest tmpfs with `huge=never`. I ran 4K, 2M, 1G, 1G, 2M, 4K with `-t 8 -C 0x1fe --cpu-strict 1 -n 40` and four samples per process.

| CPU_REPACK policy | Host tokens/s, mean (sample SD) | KVM tokens/s, mean (sample SD) |
| --- | ---: | ---: |
| 4K | 17.674 (0.118) | 9.942 (0.035) |
| 2M | 17.758 (0.122) | 10.013 (0.017) |
| 1G | No host pool | 10.018 (0.012) |
| auto | 17.773 (0.117) | Unmeasured |

Compare page policies within a column. The VM measures guest mappings on top of the host's own memory translation. Host build work on a separate core overlapped part of the last guest 4K test. The two 4K processes averaged 9.973 and 9.911 tokens/s. The difference between 2M and 1G was about 0.05%, smaller than the variation between runs.

I checked the repacked mapping in `/proc/PID/smaps`. Both 4K runs on each system had the `nh` flag and zero anonymous huge pages in that mapping. The 2M runs had the `hg` flag and at least 15,316,992 KiB of the 15,320,448 KiB mapping in `AnonHugePages`. In the guest both 1G runs used 15,728,640 KiB of `Private_Hugetlb` with `KernelPageSize` of 1,048,576 KiB. That rounded the 14,961.38 MiB buffer up to 15,360 MiB. The free 1 GiB page count went from 16 to 1 and returned to 16 after each process.

```sh
GGML_CPU_REPACK_PAGES=2M ./run-fastest.sh qwen4
GGML_CPU_REPACK_PAGES=4K build/bin/llama-bench -m "$model" --offline -ngl 0 -t 32 -p 0 -n 48 -r 4 -o jsonl
GGML_CPU_REPACK_PAGES=2M build/bin/llama-bench -m "$model" --offline -ngl 0 -t 32 -p 0 -n 48 -r 4 -o jsonl
build/bin/test-tiled-mulmat --pages
```

### Validation on the EPYC and in KVM

* For Qwen4 Q4_K_M I compared an unbound default allocation with automatic binding plus 4K or 2M. The model saw a 128-token prompt and 24 greedy steps using 32 workers. All 248,320 logits at every step matched byte for byte.
* The affinity check ran routed, dense and routed graphs in sequence. It verified eight distinct CPUs in the allowed set, the restored caller mask and unpinned dense workers. On this host the eight selected CPUs were 0, 4, 8, 12, 16, 20, 24 and 28. Restricted CPU sets, second siblings only, fewer than eight physical cores, the opt-out and OpenMP overrides were checked separately. Both OpenMP and pthread builds passed.
* The two-node guest passed the Q4_K and Q6_K placement and numerical checks for all four page policies. The 1G option fell back to THP for split weights. A separate single-node guest with three available 1 GiB pages passed the allocation and teardown test with the real pool. The host passed the same test with an empty pool.
* All 80 CTest cases passed, as did the tiled matrix fuzz test, 57 targeted matrix cases, a portable CPU build, AddressSanitizer and UndefinedBehaviorSanitizer checks and the existing Rocq proofs. The proofs cover the existing kernel arithmetic. The runtime checks cover the new OS placement behavior.

## Arch stock and LTS generation difference, 2026-12-19

On the EPYC 7D12, the strongest explanation for the earlier KVM result is the frequency of local timer interrupts on the workers. The stock 7.3.8-arch1-1 image uses `CONFIG_HZ=1000` and full preemption. The 6.18.68-2-lts image uses `CONFIG_HZ=300` and voluntary preemption. Both support dynamic preemption, full tick suppression and transparent huge pages. The stock configuration also enables `CONFIG_SCHED_CACHE` and has different tmpfs and shared memory THP options. The kernel versions differ in other ways.

I checked the active preemption mode in debugfs and compared the running guests' `/proc/config.gz`. The two images booted with the same CPU backend, KVM clock, CPU model and read-only Qwen2.5 1.5B Q4_K_M image copied to RAM. The first experiment used eight individually pinned vCPUs on two four-core virtual nodes. I ran each configuration twice in reverse order, with four samples per boot. Each number is the mean generation rate in tokens/s.

| Guest | Active preemption | Generation tokens/s |
| --- | --- | ---: |
| Stock | Full (default) | 31.552 |
| LTS | Voluntary (default) | 31.858 |
| LTS | Full | 31.822 |
| Stock | Lazy | 31.630 |
| LTS | Lazy | 31.883 |

Matching preemption left the gap in both comparisons. I next gave the guest a separate housekeeping CPU and one virtual node, so compare only within the next table. Worker vCPUs 1-8 ran on host CPUs 0-7, guest CPU 0 ran on host CPU 8 and QEMU management ran on CPU 9. Both kernels used `preempt=full rcu_nocbs=1-8 irqaffinity=0 kthread_cpus=0`. I varied only `nohz_full=1-8` within each kernel. Each combination ran on three interleaved boots with four samples each. I summed the changes in the worker columns of the `LOC` line in `/proc/interrupts` over each benchmark process.

| Guest | Worker ticks | Local timer interrupts per boot during benchmark | Generation tokens/s, mean (sample SD) |
| --- | --- | ---: | ---: |
| Stock | Default | 65,048-65,470 | 31.899 (0.097) |
| LTS | Default | 19,434-19,508 | 32.065 (0.052) |
| Stock | Full tick suppression | 104-188 | 32.310 (0.039) |
| LTS | Full tick suppression | 36-37 | 32.250 (0.033) |

```sh
# First experiment. Use the same binary and guest model for each boot.
llama-bench -m /model.gguf --offline -ngl 0 -t 8 -C 0xff --cpu-strict 1 -p 0 -n 64 -r 4 -o jsonl
# Second experiment. CPU 0 handles housekeeping.
grep LOC /proc/interrupts
llama-bench -m /model.gguf --offline -ngl 0 -t 8 -C 0x1fe --cpu-strict 1 -p 0 -n 64 -r 4 -o jsonl
grep LOC /proc/interrupts
```

Suppressing worker ticks increased stock throughput by 1.29% and LTS throughput by 0.58%. The stock deficit of 0.52% disappeared. An interrupted worker can delay the rest of the team at graph barriers. Linux documents the [conditions for tick suppression](https://docs.kernel.org/timers/no_hz.html) and the [costs of CPU isolation](https://docs.kernel.org/admin-guide/cpu-isolation.html). A worker needs a CPU with no other runnable tasks for effective tick suppression.

These results isolate a runtime effect in KVM. Interrupt delivery overhead can differ on bare metal, and this experiment did not rebuild the same kernel with two different HZ settings. Keep the current host kernel and boot settings unless the same benefit is demonstrated on the host's actual workload.

## Active MoE weights and worker scheduling, 2026-12-19

### Qwen4 bandwidth correction

The 1.7 GB per token estimate in checkpoint 5 missed part of the active matrix payload. A one-token graph trace of Qwen4 35B-A3B Q4_K_M on the EPYC 7D12 contained 635 matrix operations. I counted both projections of each fused pair, each ordinary matrix once and eight selected expert slots for each routed projection. The record for a fused second projection has zero separate elapsed time but still contributes weights. The totals confirm the earlier checkpoint 7 breakdown of 2.12 GB dense and 0.61 GB routed.

| Format | Active weights | Packed bytes |
| --- | ---: | ---: |
| Q4_K | 1,885,339,648 | 1,060,503,552 |
| Q6_K | 1,055,916,032 | 866,181,120 |
| BF16 | 359,399,424 | 718,798,848 |
| F32 | 21,053,440 | 84,213,760 |
| Total | 3,321,708,544 | 2,729,697,280 |

The matrix payload times the original 16.8 tokens/s gives 45.9 GB/s. At the new 18.04 tokens/s it gives 49.2 GB/s. These are logical bytes. They exclude KV, activations, cache hits, read amplification and page walks. The earlier comparison to a 52 GB/s dense run overstated the gap. Direct DRAM traffic would require memory controller counters.

I timed worker zero before each operation, after computation and after the graph barrier. The entries below sum the 20 or 40 matching operations per token and average 15 decode steps after warmup. Wait time includes imbalance and runtime overhead. The profiler ran in a separate build.

| Selected projection | Bytes per token | Before compute + wait (ms) | After compute + wait (ms) | Before / after logical GB/s |
| --- | ---: | ---: | ---: | ---: |
| Q4_K gate and up | 377,487,360 | 5.430 + 0.335 | 5.448 + 0.295 | 65.5 / 65.7 |
| Q4_K down | 94,371,840 | 1.362 + 0.104 | 1.365 + 0.091 | 64.4 / 64.9 |
| Q6_K down | 137,625,600 | 3.186 + 0.969 | 2.086 + 0.581 | 33.1 / 51.6 |

In the compact single-token Q6_K path, four consecutive workers now share one active slot on this 32-worker, eight-slot workload. Each worker reads 512 consecutive rows of 420 bytes instead of eight separate 64-row slices. The 16-row scheduling unit spans 6,720 weight bytes and 64 output bytes. Both strides preserve 64-byte alignment when the base is aligned. Other worker counts retain the original schedule when the slots do not divide the workers evenly. Repeated expert IDs retain their separate output slots. Applying the same strategy to the paired Q4_K path increased the time there, so it was left unchanged.

For uninstrumented timing, I used two fresh processes per build in old, new, new, old order. The four means were 17.7949, 18.0369, 18.0475 and 17.8275 tokens/s. Across eight samples per version the means and sample deviations were 17.8112 (0.0757) and 18.0422 (0.0173), a 1.30% difference. Qwen4 produced byte-identical logits across the two builds for a 128-token prompt and 24 generation steps.

Use the Qwen4 model path from [the host setup](#set-up-the-same-benchmark-after-each-boot) and the same release flags on revisions `eb001f7` and `acf0207`. Leave affinity variables unset.

```bash
build/bin/llama-bench -m "$model" --offline -ngl 0 -t 32 -p 0 -n 64 -r 4 -o jsonl
build/bin/test-backend-ops test -b CPU -o MUL_MAT_ID -p 'n_mats=13'
```

### Sharing cores with other processes

The automatic policy samples [per-thread resource usage](https://man7.org/linux/man-pages/man2/getrusage.2.html) on eligible Linux x86-64 MoE graphs. It backs off if a pinned worker experienced involuntary preemption and missed more than both 2 ms and one quarter of the graph duration. Subsequent graphs on that submitting thread use the scheduler for five seconds before retrying. The retry deadline survives temporary worker pools. Explicit masks, OpenMP placement and NUMA policy still take precedence. Set `GGML_CPU_MOE_AFFINITY=1` for fixed automatic placement or `0` for the scheduler.

I restricted Qwen4 to CPUs 0-15 with eight workers so the scheduler had spare physical cores. The competing process ran `yes` with output redirected to /dev/null on CPU 0 from worker startup until that benchmark exited. Each cell covers two fresh processes in opposite order, three 16-token samples each. A graph callback saw eight one-CPU masks, then eight 16-CPU masks, then one-CPU masks again after 5.2 seconds. With fixed binding it observed one-CPU masks throughout.

| Workload | Fixed tokens/s | Automatic tokens/s | Scheduler tokens/s |
| --- | ---: | ---: | ---: |
| Quiet | 14.6264 | 14.5773 | Unmeasured |
| One competing task | 7.7337 | 14.3377 | 14.5567 |

The first automatic run includes the cost of detecting contention. The test only covers competition on a pinned CPU with spare cores available. A fully saturated machine or a busy SMT sibling can behave differently.

I also ran a correctness check with 32 workers restricted to CPUs 32-63, a competitor on CPU 32 and a separate inference job on 0-31. The sampled masks showed workers releasing and retrying affinity. The logits over 24 generation steps matched the original Qwen4 backend byte for byte.

On GLM-5.3 Flash Q4_K I repeated the 32-thread direct I/O command from the earlier affinity section. The three 24-token samples averaged 3.983 tokens/s with automatic binding and 4.001 with an explicit 0xffffffff mask. Worker masks covered CPUs 0-31. The first 32-thread snapshot showed 177,468,884 kB resident and 156,499,968 kB in anonymous huge pages.

```bash
taskset -c 0-15 build/bin/llama-bench --offline -m "$model" -ngl 0 -t 8 -p 0 -n 16 -r 3 -o jsonl
taskset -c 0-15 build/bin/test-tiled-mulmat --affinity
```

### Grouped Q4_0 on AVX2

The grouped AVX2 vector kernel can accumulate eight pairs per 16-bit lane before widening once. With the full Q4_0 range the magnitude is at most 16 * 8 * 128 = 16,384. The `q4_0_pair_step` proof in `tests/DecodeKernels.v` covers the signed product and intermediate integer bounds. Scale application and floating-point reduction order stay the same.

On Gemma 4 12B QAT, the logits for 24 steps after a 128-token prompt were byte-identical to the previous backend on the same weights.

Gemma's end-to-end process means in old, new, new, old order were 9.176, 9.205, 9.204 and 9.022 tokens/s. The last baseline included an 8.852 sample. The six-sample means were 9.099 and 9.205 tokens/s with sample deviations 0.126 and 0.007. The variation in the baseline limits the precision of the whole-model comparison.

At the 16-thread launcher setting I repeated the test in new, old, old, new order with 32 generated tokens per sample. Six samples per version gave 9.476 (0.015) before and 9.485 (0.023) after. The isolated speedup did not translate into a clear whole-model gain at this setting. Both comparisons used plain CPU generation with speculation disabled.

```bash
gem=$(./run-fastest.sh --dry-run gemma | python3 -c 'import shlex,sys; a=shlex.split(sys.stdin.read()); print(a[a.index("-m")+1])')
build/bin/test-tiled-mulmat
build/bin/llama-bench -m "$gem" --offline -ngl 0 -t 32 -p 0 -n 48 -r 3 -o jsonl
build/bin/llama-bench -m "$gem" --offline -ngl 0 -t 16 -p 0 -n 32 -r 3 -o jsonl
```

### Software checks

The release build passed all 80 CTest cases, 15 targeted MUL_MAT and 46 targeted MUL_MAT_ID cases, and the tiled matrix fuzz test. The additional builds covered native AddressSanitizer and UndefinedBehaviorSanitizer, portable CPU without AVX, and pthread affinity without OpenMP. Rocq 9.3 compiled and checked `CpuKernels.v`, `ReasoningBudget.v` and `DecodeKernels.v` without additional axioms. The proofs cover the integer bounds and team partition, with implementation and floating-point behavior checked separately by the tests above.

The host still had one memory node, an empty `nohz_full` worker list and no reserved 1 GiB pages. The [administrator summary](USER_ACTIONS.md) lists the boot settings and how to undo them. The earlier guest results do not establish physical NUMA, tick suppression or 1 GiB page gains on the host.

## Dividing MoE activation conversion across workers, 2026-12-19

On the standard CPU path for MUL_MAT_ID, every worker used to visit every input row. For the Qwen4 Q6_K down projection, a row of 512 floats becomes two 292-byte Q8_K blocks. With 32 workers, only workers 15 and 31 had a nonempty range in any row. Eight input slots gave 16 calls on real data and 240 empty calls. Two workers wrote adjacent 292-byte ranges. Their boundary can share a cache line.

The new loop distributes consecutive whole rows when there are at least as many rows as workers, or more rows than blocks per row. It otherwise keeps block partitioning. With eight slots, eight workers now convert one complete 584-byte row each. Adjacent rows can still share a line. With 512 prompt tokens, each worker gets 128 complete rows. The 74,752-byte output stride preserves 64-byte alignment for aligned base addresses. Input addressing observes the source slot and token strides. The packed CPU backend has its own conversion loop and was left untouched.

In separate instrumented trials, computing the 20 Q6_K down operations and waiting at their barriers took 2.683 ms per generated token before the change. Skipping empty calls alone gave 2.686 ms. Assigning rows cyclically within each token gave 2.552 ms. Splitting all blocks within each token gave 2.537 ms. Those small trials motivated testing contiguous row ranges across the whole batch. They do not measure end-to-end throughput.

I ran Qwen4 35B-A3B Q4_K_M on the EPYC 7D12 in four independent processes, old, new, new, old, with three samples each. I compared `c68dbea` with `99094f0`. The two builds used the same llama-bench executable and CPU backend build flags. I kept automatic affinity enabled.

| Build | Prompt 512 process means | Generation 64 process means | Mean prompt tokens/s | Mean generation tokens/s |
| --- | --- | --- | ---: | ---: |
| Before | 121.926, 121.695 | 18.047, 18.015 | 121.811 | 18.031 |
| After | 123.774, 123.415 | 18.023, 17.983 | 123.595 | 18.003 |

```bash
build/bin/llama-bench -m "$model" --offline -ngl 0 -t 32 -p 512 -n 64 -r 3 -o jsonl
build/bin/llama-bench -m "$model" --offline -ngl 0 -t 32 -p 0 -n 128 -r 4 -o jsonl
build/bin/test-backend-ops test -b CPU -o MUL_MAT_ID -p 'n_mats=13'
```

For the second benchmark I reversed the order and increased generation to 128 tokens. New, old, old and new processes averaged 18.097, 18.053, 18.054 and 18.105 tokens/s. Across eight samples per version the averages and sample deviations were 18.054 (0.011) before and 18.101 (0.007) after. Prompt processing improved by 1.46% in the 512-token comparison. The generation differences changed direction between tests, from -0.15% at 64 tokens to +0.26% at 128 tokens. These results do not establish a consistent generation gain.

The release suite passed 80/80 tests. Targeted runs passed 15/15 MUL_MAT and 50/50 MUL_MAT_ID cases, including F32 and BF16 input with irregular strides, skipped slots and broadcasting. The tiled matrix fuzz test, sanitizer build, portable build and pthread affinity test passed. Rocq checked the new `activation_owner` theorem in `tests/DecodeKernels.v` for the slot and token index calculation and unique ownership of each block. On the original Qwen4, the logits after a 512-token prompt and 12 generation steps matched the previous backend byte for byte.

## Per-worker Q6_K conversion experiment

For single-token Qwen4 generation I also tested removing the input barrier from the Q6_K down projection. In a separate build each of the four workers on a slot read its own expert ID and converted the same 512 floats to a private 584-byte buffer. This replaced eight conversions per projection with 32. The experiment passed the 50 targeted MUL_MAT_ID cases and matched the original Qwen4 logits byte for byte after a 512-token prompt and 12 steps.

With 32 threads, no prompt and 64 generated tokens, three samples in each of four processes gave 18.046, 18.038, 18.065 and 18.112 tokens/s in experimental, current, current and experimental order. The six-sample means and sample deviations were 18.051 (0.021) for the current backend and 18.079 (0.040) for the experimental build. The 0.15% difference was smaller than the variation between the two experimental runs. I kept the shared activation conversion in `99094f0`.

## Qwen4 with 32 workers and one competing task, 2026-12-19

I repeated the [eight-worker contention experiment](#sharing-cores-with-other-processes) on Qwen4 35B-A3B Q4_K_M with the production worker count. Linux allowed CPUs 0-63. The backend initially chose 0-31, one worker per physical core. The two competing placements share a physical core. CPU 0 competes directly with a pinned worker, while CPU 32 shares the core's resources.

| Competing CPU | Fixed binding | Automatic binding | Linux scheduler |
| --- | ---: | ---: | ---: |
| 0 | 9.448 (0.049) | 16.959 (0.554) | 16.761 (0.092) |
| 32 | 17.243 (0.020) | 17.228 (0.049) | 16.663 (0.154) |

Entries are mean tokens/s and sample deviation for six 16-token samples each. Each condition ran in two fresh processes, with the second sweep in reverse order. On CPU 0 the automatic runs began with 32 single-CPU masks. Within 0.26 seconds of the first observation the workers returned to the scheduler and remained unpinned for the rest of each short run. On CPU 32 the automatic runs retained binding during computation. The first automatic CPU 0 run included a 15.864 tokens/s sample during the transition. These observations cover one CPU-bound competitor.

To repeat, use the [host setup](#set-up-the-same-benchmark-after-each-boot) and the command below. For fixed binding set `GGML_CPU_MOE_AFFINITY=1`, for automatic binding unset it, and for scheduler placement set it to `0`. Use fixed, automatic and scheduler order with the competitor on CPU 0, then scheduler, automatic and fixed on CPU 32. Repeat in reverse. The harness sampled thread affinity every 25 ms. When the benchmark first had 32 threads, it started `timeout 60 taskset -c "$cpu" yes >/dev/null` and stopped that process as soon as the benchmark exited.

```bash
build/bin/llama-bench --offline -m "$model" -ngl 0 -t 32 -p 0 -n 16 -r 3 -o jsonl
```

## GGUF alignment control

I copied the Qwen2.5 source to tmpfs, then rewrote the header with the Python GGUF writer to make a control. It dropped the file type and old importance matrix metadata. I verified the 338 tensor payloads against the source. The tensor data started 288 bytes earlier, at byte 5,950,944 instead of 5,951,232. Both satisfy the declared 32-byte alignment. Their positions within a 64-byte cache line differ by 32 bytes. The backend repacked 596.53 MiB for each file.

I ran each file on the same tmpfs in forward and reverse order. Each process used four samples of 96 tokens at 16 threads.

| GGUF | First process | Second process | Mean tokens/s (sample deviation) |
| --- | ---: | ---: | ---: |
| Source copy | 59.750 | 59.785 | 59.768 (0.349) |
| Rewritten control | 60.112 | 60.170 | 60.141 (0.098) |
To isolate header length I extended only the control's `general.name` string with trailing spaces. All five files kept identical tensor bytes. Their logits matched across all 24 steps. I varied the length in ascending order, then reversed it with the same benchmark settings.

| Added bytes | Payload offset modulo 64 | First process | Second process | Mean tokens/s (sample deviation) |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 32 | 59.968 | 60.183 | 60.075 (0.142) |
| 32 | 0 | 59.761 | 59.730 | 59.745 (0.058) |
| 64 | 32 | 59.966 | 60.080 | 60.023 (0.108) |
| 96 | 0 | 60.154 | 60.100 | 60.127 (0.043) |
| 288 | 0 | 60.239 | 60.077 | 60.158 (0.137) |

The fastest and slowest of these five copies both had a 64-byte-aligned payload. Even placing the payload at the original file offset by adding 288 bytes gave a different mean from the earlier source copy. A simple 64-byte padding rule is unsupported by these measurements. The experiment leaves physical page placement and CPU scheduling uncontrolled. I kept the original GGUF layout and Qwen2.5 launcher settings.

## EPYC hardware benchmark procedure

The [administrator summary](USER_ACTIONS.md) lists the privileged changes. The [bare-metal results](#epyc-bare-metal-results-2026-12-19) below use one combined boot. To isolate the effect of each boot setting, use separate boots for the three experiments below and restore the normal configuration between them. Raw logs on tmpfs disappear on reboot.

This host has a GIGABYTE MZ32-AR1-00, firmware R50, 32 physical cores, 64 logical CPUs and about 251 GiB usable RAM. On the original boot, CPU `i` and `i+32` share a core for `i=0..31`. Linux sees one memory node. Recheck CPU numbering and available RAM after each firmware change.

The `7.3.8-arch1-1` kernel has `CONFIG_HZ=1000` and enables `CONFIG_NO_HZ_FULL`, `CONFIG_RCU_NOCB_CPU`, `CONFIG_NUMA` and `CONFIG_HUGETLBFS`. All 64 logical CPUs advertise `pdpe1gb`. On the original boot, `nohz_full` was empty and the 1 GiB pool contained zero pages. Check those runtime values after each change.

On the normal boot with CPU revision `99094f0`, I measured the original Qwen4 Q4_K_M model with ten samples for automatic placement and five for pinned workers. The largest mapping used 15,431,680 kB of anonymous huge pages in each snapshot. The scheduler experiment still needs its own control boot with the housekeeping parameters below.

| Placement | Prompt, 128 tokens (tokens/s) | Generation, 64 tokens (tokens/s) |
| --- | ---: | ---: |
| 32 automatic workers | 116.07 | 18.06 |
| 28 pinned workers on CPUs 4-31 | 108.09 | 17.48 |

### Set up the same benchmark after each boot

Build once before collecting any results. Use the same binary and Qwen4 Q4_K_M file for the whole comparison. Use Bash in this checkout as the ordinary user.

```bash
cd /home/devel/llama.cpp
cmake --build build -j 12 --target llama-bench test-tiled-mulmat
```

Repeat this block after each boot in a dedicated Bash session. It checks the filesystem before creating a private temporary directory. If /tmp is not tmpfs, it stops the session. Use an existing verified tmpfs mount instead.

```bash
cd /home/devel/llama.cpp
unset GGML_CPU_MOE_AFFINITY GGML_CPU_NUMA_EXPERTS GGML_CPU_REPACK_PAGES
unset OMP_PLACES OMP_PROC_BIND GOMP_CPU_AFFINITY
model=$(./run-fastest.sh --dry-run qwen4 | python3 -c 'import shlex,sys; a=shlex.split(sys.stdin.read()); print(a[a.index("-m")+1])')
test -r "$model" && printf '%s\n' "$model"
if [[ $(stat -f -c %T /tmp) != tmpfs ]]; then
    echo "A tmpfs mount is required for benchmark files" >&2
    exit 1
fi
export TMPDIR=/tmp TEMP=/tmp TMP=/tmp
out=$(mktemp -d "$TMPDIR/llama-hardware-XXXXXXXX") || exit 1
echo "$out"
{
    git rev-parse HEAD
    sha256sum build/bin/llama-bench build/bin/libggml-cpu.so.1
    stat -L "$model"
    uname -r
    cat /proc/cmdline /sys/devices/system/cpu/nohz_full
    cat /proc/sys/kernel/numa_balancing
    cat /sys/kernel/mm/transparent_hugepage/{enabled,defrag}
    cat /sys/kernel/mm/hugepages/hugepages-1048576kB/{nr,free}_hugepages
    lscpu -e=CPU,CORE,NODE,ONLINE
    numactl --hardware
    free -h
} | tee "$out/host.txt"

run_epyc_case() {
    local label=$1 pid rc
    shift
    grep 'LOC:' /proc/interrupts >"$out/$label.before"
    build/bin/llama-bench -m "$model" --offline -ngl 0 -p 128 -n 64 -r 5 -o jsonl --verbose "$@" >"$out/$label.jsonl" 2>"$out/$label.log" &
    pid=$!
    while [[ -r /proc/$pid/status ]]; do
        if grep -Eq '^Threads:[[:space:]]+(28|32)$' "/proc/$pid/status"; then
            sleep 2
            cat "/proc/$pid/smaps" >"$out/$label.smaps"
            cat "/proc/$pid/numa_maps" >"$out/$label.numa"
            grep -h Cpus_allowed_list "/proc/$pid/task/"*/status >"$out/$label.cpus"
            break
        fi
        sleep 1
    done
    wait "$pid"
    rc=$?
    grep 'LOC:' /proc/interrupts >"$out/$label.after"
    cat "$out/$label.jsonl"
    return "$rc"
}
```

Stop if the model path or topology is unexpected. The files include prompt and generation samples. Compare `samples_ts` for `n_gen=64` separately from the prompt rows. Review each log for warnings. Use a unique label for each run.

```bash
run_epyc_case normal -t 32
run_epyc_case pinned -t 28 -C 0xfffffff0 --cpu-strict 1
```

### Shared host tuning without a reboot

Leave `GGML_CPU_MOE_AFFINITY` unset for everyday use. On a single memory node, if a pinned worker loses substantial CPU time to another task, the backend releases automatic placement for five seconds and then retries. Explicit CPU masks and NUMA placement still take precedence.

In the [32-worker contention test](#qwen4-with-32-workers-and-one-competing-task-2026-12-19), a competing task on CPU 0 reduced fixed binding to 9.45 tokens/s. Automatic placement sustained 16.96 tokens/s. With the competing task on CPU 32, the SMT sibling, both modes delivered about 17.23 tokens/s.

To check the effect during your normal workload, use the same setup block and repeat the following commands in reverse order with new labels. Compare the generation samples and check whether other jobs slow down. A continually busy host may benefit from `GGML_CPU_MOE_AFFINITY=0 ./run-fastest.sh qwen4`. The value `1` keeps eligible workers pinned even under contention.

```bash
run_epyc_case shared_auto -t 32
GGML_CPU_MOE_AFFINITY=1 run_epyc_case shared_fixed -t 32
GGML_CPU_MOE_AFFINITY=0 run_epyc_case shared_scheduler -t 32
```

### Temporary kernel parameters

This machine boots a unified kernel image through systemd-boot. `bootctl status` reported Secure Boot disabled at inspection. At the physical or BMC console, hold Space during startup, select the existing Arch entry and press `e`. Preserve the entire existing command line, including root and filesystem options. Append the parameters for just one test and press Enter. Verify `cat /proc/cmdline` after boot. An ordinary reboot clears the one-time edit.

If the editor is unavailable or the existing root options are missing, cancel the edit. Have the administrator prepare a separate temporary boot entry that preserves the known-good image and arguments. Leave Secure Boot settings unchanged. See [systemd-boot controls](https://man.archlinux.org/man/systemd-boot.7.en) and [unified image command lines](https://man.archlinux.org/man/systemd-stub.7.en).

### Test 1. Suppress worker scheduler ticks

Use the original one-node firmware setting. CPUs 4-31 run 28 workers on seven L3 groups. Keep their SMT siblings 36-63 idle. CPUs 0-3 and 32-35 handle housekeeping. If CPU numbering differs, recalculate the masks before booting.

1. For the control boot append `preempt=full rcu_nocbs=4-31 irqaffinity=0-3,32-35 kthread_cpus=0-3,32-35`.
2. Run the setup block and the commands below. Expect an empty `nohz_full` list.
3. For the second boot append the same parameters plus `nohz_full=4-31`. Repeat the commands. Expect `4-31` and fewer local timer interrupts on those CPUs. Check that the CPU list in the log contains one worker per core.
4. Repeat in reverse order. A busy sibling or another runnable task can mask the effect. Compare the two sets of 28-worker runs. The 32-worker result above is a separate production reference.

```bash
cat /sys/devices/system/cpu/nohz_full
run_epyc_case ticks -t 28 -C 0xfffffff0 --cpu-strict 1
sort -k2n "$out/ticks.cpus"
awk '{ for (i=6; i<=33; i++) total+=(NR==1 ? -$i : $i) } END {print total}' "$out/ticks.before" "$out/ticks.after"
```

The counter includes model loading and both benchmark phases. An empty counter file invalidates the interrupt comparison. See [CPU isolation](https://docs.kernel.org/admin-guide/cpu-isolation.html) and the [kernel parameter reference](https://docs.kernel.org/admin-guide/kernel-parameters.html).

### Test 2. Split the experts across physical NUMA nodes

1. Boot normally. Photograph the current firmware memory settings. Look for **NUMA nodes per socket** under Memory Addressing. Select **NPS2** only if the installed firmware offers it. Keep interleaving on Auto and L3-as-NUMA off. See the [MZ32-AR1 manual](https://download.gigabyte.com/FileList/Manual/server_manual_MZ32-AR1_3001.pdf#page=73) and [AMD memory topology](https://www.amd.com/content/dam/amd/en/documents/processor-tech-docs/specifications/56338-socket-sp3-platform-numa-topology-family-17h-models-30h-3fh.pdf#page=7).
2. After reboot, run the setup block. Check `numactl --hardware` and `cat /sys/devices/system/node/has_memory`. Expect two physical nodes 0 and 1, each with CPUs, substantial local RAM and a higher remote distance. Stop if that topology is unavailable. Linux emulation or L3-only partitions cannot demonstrate physical locality.
3. Run the checks below. Both cases use the same NUMA policy. Confirm the split log reports eligible Q4_K and Q6_K rows. Check the bound weight ranges for pages assigned to the other node. The Qwen4 split needs about 9,300 MiB of private expert rows per node plus the remaining model and working memory.
4. Restore the photographed firmware settings after the experiment. Recheck the node count. Only retain NPS2 if it improves the intended workload.

```bash
build/bin/test-tiled-mulmat --numa
run_epyc_case ordinary -t 32 --numa distribute
GGML_CPU_NUMA_EXPERTS=1 run_epyc_case split -t 32 --numa distribute
grep 'split eligible' "$out/split.log"
grep -E ' bind(=static)?:[01] ' "$out/split.numa" | head
GGML_CPU_NUMA_EXPERTS=1 run_epyc_case split2 -t 32 --numa distribute
run_epyc_case ordinary2 -t 32 --numa distribute
```

### Test 3. Compare 1 GiB pages with transparent huge pages

Use normal one-node firmware. Check that at least 16 GiB can be removed from general use in addition to the model's other memory needs. Use Qwen4 for this test. The larger GLM model needs a different reservation.

1. Append only `hugepagesz=1G hugepages=16` for one boot. Run the setup block. Expect 16 free 1 GiB pages. If the pool is unavailable or shared with another service, skip this test.
2. Run the commands below on the same boot. If the log reports an allocation failure, classify the run as fallback. Have the administrator check HugeTLB permissions for the benchmark user if required. Keep inference unprivileged.
3. Confirm `KernelPageSize` of 1,048,576 kB and about 15,728,640 kB of `Private_Hugetlb` in the weight mapping. Check the free count returns to 16. The 2M runs should show substantial `AnonHugePages`.
4. Reboot without the reservation. Verify the count returns to the original value. See [HugeTLB configuration](https://docs.kernel.org/admin-guide/mm/hugetlbpage.html).

```bash
pool=/sys/kernel/mm/hugepages/hugepages-1048576kB
cat "$pool"/{nr,free}_hugepages
build/bin/test-tiled-mulmat --pages
GGML_CPU_MOE_AFFINITY=1 GGML_CPU_REPACK_PAGES=2M run_epyc_case thp -t 32
GGML_CPU_MOE_AFFINITY=1 GGML_CPU_REPACK_PAGES=1G run_epyc_case huge -t 32
GGML_CPU_MOE_AFFINITY=1 GGML_CPU_REPACK_PAGES=1G run_epyc_case huge2 -t 32
GGML_CPU_MOE_AFFINITY=1 GGML_CPU_REPACK_PAGES=2M run_epyc_case thp2 -t 32
grep -iE 'huge|failed|fallback' "$out"/huge*.log
awk '/^KernelPageSize:/{k=$2} /^Private_Hugetlb:/ && $2 {print k,$2}' "$out/huge.smaps"
awk '/^AnonHugePages:/{s+=$2} END{print s}' "$out/thp.smaps"
cat "$pool/free_hugepages"
```

### Before each reboot

Record the boot label, kernel version, CPU list, firmware mode and any warnings. Record the timer counts, memory placement or page sizes from the relevant test. Use this summary for the prompt and generation rates. The raw files in `$out` are temporary and can contain private paths and kernel arguments.

```bash
python3 - "$out" <<'PYTHON'
import json
from pathlib import Path
import statistics
import sys

for path in sorted(Path(sys.argv[1]).glob("*.jsonl")):
    for line in path.read_text().splitlines():
        case = json.loads(line)
        phase = "generation" if case["n_gen"] else "prompt"
        values = case["samples_ts"]
        print(path.stem, phase, case["n_threads"], "threads", round(statistics.mean(values), 3), "tokens/s", values)
PYTHON
```

## EPYC bare-metal results, 2026-12-19

This boot of the EPYC 7D12 exposed two memory nodes, CPUs 0-15 and 32-47 with 128,780 MiB on node 0 and CPUs 16-31 and 48-63 with 128,996 MiB on node 1. The local and remote distances were 10 and 12. Linux reported `nohz_full=4-31`, eight reserved 1 GiB pages per node, THP set to `always`, automatic NUMA balancing enabled and the `schedutil` governor. The [kernel arguments](USER_ACTIONS.md) were already in both `/etc/kernel/cmdline` and `/proc/cmdline`. No privileged changes were made during these measurements.

The CPU backend and benchmark binaries were unchanged from the [single-node reference](#epyc-hardware-benchmark-procedure). The benchmark reports its earlier build stamp `c68dbea`. The library includes the CPU changes through `99094f0`. The SHA256 digests were `60097f4c4dd87e01366b46c571d79195d18c4b77be90644122981706624038a7` for `llama-bench` and `45452adbe7da57a8ce8dcba2d084789dc0bdd79821ab3570048420f40afb249c` for `libggml-cpu.so.1`.

I used the original Qwen4 35B-A3B Q4_K_M and the [benchmark setup](#set-up-the-same-benchmark-after-each-boot). The first 32-worker run after boot gave 79.94 prompt and 11.97 generation tokens/s. Later comparisons used a warm file cache. Each table reports mean tokens/s with sample standard deviation in parentheses. Each condition ran twice in fresh processes, five samples per process, in table order then reverse order. The ten samples share two model loads. Times exclude startup. The observer ran on CPU 35 and sampled the benchmark about twice a second. Each benchmark started with CPUs 0-63 available.

```bash
bench=(build/bin/llama-bench -m "$model" --offline -ngl 0 -p 128 -n 64 -r 5 -o jsonl)
interleave=(numactl --interleave=0,1)
```

### Scheduler ticks on physical cores

Both cases pinned 28 workers to CPUs 4-31. I used the same boot, the same page placement policy and the same Python wrapper. An armed process CPU timer keeps [adaptive ticks](https://docs.kernel.org/timers/no_hz.html) from stopping. The [profiling timer](https://man7.org/linux/man-pages/man2/setitimer.2.html) survives exec and the 86,400 CPU-second deadline far exceeds each run. Setting it to zero disables the timer.

| Timer | Prompt 128 | Generation 64 | Local timer interrupts per worker per second, runs 1 and 2 |
| --- | ---: | ---: | ---: |
| Armed | 106.71 (0.52) | 15.076 (0.034) | 1000.01, 1000.03 |
| Disabled | 107.79 (0.63) | 15.163 (0.039) | 0.10, 0.42 |

I measured the change in `LOC` counters in `/proc/interrupts` during generation, dropping the first two samples after the prompt result and the last sample. All sampled generation workers had distinct single-CPU masks. The counters include other local timers. Tick suppression was active and generation improved by 0.58% in this comparison. The armed timer adds accounting work. A separate boot without `nohz_full` would be needed to isolate that boot argument.

```bash
for seconds in 86400 0 0 86400; do
    "${interleave[@]}" python3 -c 'import os, signal, sys
signal.setitimer(signal.ITIMER_PROF, int(sys.argv[1]))
os.execv(sys.argv[2], sys.argv[2:])' "$seconds" "${bench[@]}" -t 28 -C 0xfffffff0 --cpu-strict 1 --load-mode none
done
```

### 1 GiB pages on physical memory

Both cases pinned workers to CPUs 0-31 and interleaved allocations across nodes. Expert splitting was off. The split path uses finer policy boundaries and falls back to THP if asked for 1 GiB pages.

| Repacked weight pages | Prompt 128 | Generation 64 |
| --- | ---: | ---: |
| Transparent huge pages | 115.22 (3.89) | 16.051 (0.025) |
| 1 GiB HugeTLB | 112.43 (3.99) | 13.974 (0.025) |

Both HugeTLB runs showed `KernelPageSize` of 1,048,576 kB and `Private_Hugetlb` of 15,728,640 kB. Eight pages were on node 0 and seven on node 1. The pool fell from 16 to one free page and returned to 16 after each process. The THP runs showed more than 15,460,000 kB of anonymous huge pages and no private HugeTLB pages. The 1 GiB runs generated 12.9% fewer tokens per second. Interleaving at different page sizes also changes which weights share a node. These measurements do not identify a TLB effect in isolation.

```bash
for size in 2M 1G 1G 2M; do
    GGML_CPU_REPACK_PAGES=$size "${interleave[@]}" "${bench[@]}" -t 32 -C 0xffffffff --cpu-strict 1
done
```

### Physical NUMA expert placement

With ordinary file mapping and `--numa distribute`, the first comparison included both weight placement and CPU pinning. The unsplit workers each had 32 logical CPUs available on one node. The split workers each ran on a single physical core. The first file mappings were concentrated on node 1. This comparison alone overstates what can be attributed to local expert reads.

| Placement, automatic loading | Prompt 128 | Generation 64 |
| --- | ---: | ---: |
| Distribute | 88.43 (1.67) | 13.180 (0.383) |
| Distribute with split experts | 111.93 (4.46) | 15.871 (0.407) |

For a closer comparison I loaded into private memory with `--load-mode none` and interleaved allocations across nodes. All three used one worker per physical core. The OpenMP control matched the split worker order without changing expert storage. The observed CPU numbers during generation matched the specified order in every sample. One snapshot caught the split main thread with its wider mask restored between calls.

| Placement, interleaved private allocations | Prompt 128 | Generation 64 |
| --- | ---: | ---: |
| Unsplit, CPUs 0-31 in order | 117.95 (0.81) | 15.424 (0.029) |
| Unsplit, CPUs 0,16,1,17 through 15,31 | 113.59 (0.69) | 14.840 (0.062) |
| Split, CPUs 0,16,1,17 through 15,31 | 116.47 (1.02) | 17.388 (0.026) |

The split path generated 17.2% more tokens/s than the control with the same worker order and 12.7% more than the faster unsplit control. The NUMA path also changes work partitioning. The result measures that whole path. Using the [active matrix estimate](#qwen4-bandwidth-correction) gives 47.5 GB/s of logical weights at 17.388 tokens/s. I did not measure DRAM traffic.

Each split process above showed 120 bound regions per node in both snapshots of `/proc/PID/numa_maps`. I multiplied the resident counts for each node by the mapping's `kernelpagesize_kB`. Each node had 9,300 MiB of bound expert weights and zero resident bytes on the opposite node within those ranges. The split backend increased the repacked buffer from 14,961 to 19,161 MiB. Other tensors and the file cache can still be remote.

```bash
"${bench[@]}" -t 32 --numa distribute
GGML_CPU_NUMA_EXPERTS=1 "${bench[@]}" -t 32 --numa distribute

places=$(python3 -c 'print(",".join("{%d}" % c for i in range(16) for c in (i, i+16)))')
private=("${interleave[@]}" "${bench[@]}" -t 32 --load-mode none)
"${private[@]}" -C 0xffffffff --cpu-strict 1
OMP_NUM_THREADS=32 OMP_PLACES="$places" OMP_PROC_BIND=close "${private[@]}"
GGML_CPU_NUMA_EXPERTS=1 "${private[@]}" --numa distribute
```

### Output checks

Both `build/bin/test-tiled-mulmat --numa` and `--pages` passed. The 48 NUMA cases covered Q4_K and Q6_K with one, three and eight workers, batch sizes one and nine and four routing patterns. The largest absolute error was 0.00004578. The small allocation in the page test exercised the THP fallback.

I also checked all 248,320 float logits after each of 24 greedy steps using the C API, a 128-token prompt, 32 CPU threads, 512 context slots, 128 batch and microbatch slots and an F16 KV cache. The input string was `<|im_start|>user\nWhy does keeping data near an AMD CPU help inference? Please give two examples.<|im_end|>\n<|im_start|>assistant\n` with actual newlines. I tokenized it with special tokens enabled, repeated the token sequence and truncated to 128 tokens. Each check used a fresh process under `numactl --interleave=0,1`.

- Original Qwen4 with and without splitting in private memory and with 2M and 1G page requests under automatic loading produced byte-identical logits and token IDs. The SHA256 of each 23,838,720-byte logit stream was `a908d26ba161c2ce487e5ac983581697f505b9286beb2c544233fb6b5d50d4b1`.

### Choosing a Qwen4 command on the two-node host

I repeated the launcher placement settings with the same benchmark. The first pair compared the 32-worker default to the launcher's opt-in split. The second pair changed the loading policy for split experts. Each pair ran in both orders. The last row repeats the private, interleaved result from the earlier three-way comparison.

| Workers and loading | Process memory policy | Prompt 128 | Generation 64 |
| --- | --- | ---: | ---: |
| Default, auto | Default | 89.742 (2.278) | 13.034 (0.174) |
| Split, auto | Default | 110.567 (4.675) | 16.106 (0.129) |
| Split, none | Default | 112.278 (1.922) | 14.593 (1.010) |
| Split, auto | Interleave | 114.412 (3.930) | 17.099 (0.034) |
| Split, none | Interleave | 116.475 (1.022) | 17.388 (0.026) |

With default loading and memory policy the opt-in split improved generation by 23.6%. The fastest measured combination used both interleaving and private loading. The previous single-node boot reached 18.06 tokens/s. Several boot settings changed together, so these runs cannot isolate the effect of NPS2. I kept the two-node configuration opt-in. The measurements cover CPU inference for this Qwen4 file and exclude speculative decoding, model load time and server overhead.

The additional cases use the same `bench` and `interleave` arrays. Reverse the order within each pair for the second pass.

```bash
"${bench[@]}" -t 32
GGML_CPU_NUMA_EXPERTS=1 "${bench[@]}" -t 32 --numa distribute

GGML_CPU_NUMA_EXPERTS=1 "${bench[@]}" -t 32 --numa distribute --load-mode none
GGML_CPU_NUMA_EXPERTS=1 "${interleave[@]}" "${bench[@]}" -t 32 --numa distribute
```

For the current two-node host, the corresponding server command is `GGML_CPU_NUMA_EXPERTS=1 numactl --interleave=0,1 ./run-fastest.sh qwen4 --load-mode none`. The launcher adds `--numa distribute`. Its dry run now includes `GGML_CPU_NUMA_EXPERTS`. When copying the output, keep the external `numactl` prefix before the executable.

A single-turn CLI check with the same placement and `qwen4 cli --load-mode none -st --temp 0 -n 16` logged the Q4_K and Q6_K split and the 19,161 MiB buffer. It exited successfully at the token limit. The backend warned that Linux automatic NUMA balancing was enabled. I left this system-wide setting unchanged.

## Adaptive binding with physical split experts, 2026-12-20

The EPYC 7D12 still exposed the two memory nodes listed [above](#epyc-bare-metal-results-2026-12-19). The system reported the GIGABYTE MZ32-AR1-00, firmware R50, no detected hypervisor, Linux 7.3.8-arch1-1, `nohz_full=4-31`, NUMA balancing enabled and zero reserved 1 GiB pages. The [administrator settings](USER_ACTIONS.md) reflect this boot. The initial CPU library and benchmark hashes matched the previous boot.

I tried assigning Q6_K decode slots to worker teams independently on each node. Generation averaged 17.350 tokens/s versus 17.400 with the existing NUMA rotation, with ten samples each. I discarded the change.

The two-node split used to pin every worker even when another process competed on that CPU. It now uses the existing five-second backoff for eligible MoE graphs. Each worker may move only within its node and the CPU set allowed at NUMA initialization. A retry pins the worker again. `GGML_CPU_MOE_AFFINITY=1` keeps the placements fixed. Manual thread masks and OpenMP overrides bypass automatic backoff. The split still requires `GGML_CPU_NUMA_EXPERTS=1` and `--numa distribute`.

| CPU of competing task | Fixed tokens/s | Adaptive tokens/s |
| --- | ---: | ---: |
| 0 on node 0 | 9.078 (0.087) | 16.589 (0.310) |
| 16 on node 1 | 9.171 (0.077) | 16.851 (0.318) |

I used the original Qwen4 Q4_K_M file. Each cell gives the mean and sample deviation for two fresh processes, four 24-token samples each. On CPU 0 I used fixed, adaptive, adaptive, fixed order and reversed it on CPU 16. The harness started one CPU-bound `yes` process at 32-worker startup, stopped it at exit and sampled worker masks every 120 ms. Each adaptive run changed from one CPU to the allowed CPUs on that node, retried pinning about five seconds later and released again under sustained contention. The fixed runs stayed pinned. Each node still held 9,300 MiB of bound expert weights with no misplaced pages in the sampled mappings.

For reproduction, use the [host setup](#set-up-the-same-benchmark-after-each-boot). In a second terminal start `taskset -c 0 yes >/dev/null` when the benchmark reaches 32 threads and stop it at process exit. Repeat on CPU 16. For fixed placement also set `GGML_CPU_MOE_AFFINITY=1`.

```bash
GGML_CPU_NUMA_EXPERTS=1 numactl --interleave=0,1 build/bin/llama-bench -m "$model" --offline -ngl 0 -t 32 --load-mode none --numa distribute -p 0 -n 24 -r 4 -o jsonl --verbose
```

For the quiet comparison I used `-p 128 -n 64 -r 5`, with the new build, the previous CPU library from `5b49cc6` twice, then the new build. I discarded an earlier comparison because a solver ran on a sibling CPU. With the solver stopped, the means were 17.395 (0.049) after and 17.387 (0.042) before for generation and 116.16 (1.04) after and 116.64 (1.00) before for prompt processing. There was no clear quiet-host improvement.

I repeated the [logit checks](#output-checks) on Qwen4 with and without contention. Each 24-step stream matched the corresponding hash above. With CPUs restricted to `0-31,36-44,48-61` the sampled worker masks during backoff covered only the 25 or 30 allowed CPUs of the corresponding node. Setting `OMP_PROC_BIND=false` disabled automatic backoff as expected. I also checked unsplit Qwen4 against the split result.

The regular and non-OpenMP CPU builds passed `test-barrier` and all 48 `test-tiled-mulmat --numa` cases. The regular build passed `--pages` including the expected empty-pool fallback, `test-ngram-map` and all 50 `test-backend-ops test -b CPU -o MUL_MAT_ID -p 'n_mats=13'` cases. The separate device-cache test skipped all 14 cases on CPU.

## Bit-vector proofs with Z3 and Bitwuzla, 2026-12-20

[DecodeKernels.smt2](tests/DecodeKernels.smt2) checks selected quantized arithmetic and scheduling rules from [DecodeKernels.v](tests/DecodeKernels.v) and [CpuKernels.v](tests/CpuKernels.v). It also covers the adaptive worker policy. Each section first requires a witness for an interesting input. It then removes that extra constraint and asks whether any input in the full domain violates the claim. A passing pair is `sat` followed by `unsat`. A timeout, parser error or `unknown` fails the check.

| Code | Property checked | Deliberate error detected by both solvers |
| --- | --- | --- |
| `ggml_graph_compute` | The shared eligibility test gives the same decisions as separate single-node and split rules for binding, relaxation, monitoring and restoration. Only eligible split graphs may relax. | Relax whenever eligible |
| `ggml_worker_contended` | For nonnegative signed 64-bit durations the integer comparison agrees with a strict loss of over 2 ms and over one quarter of elapsed time after preemption. The reference uses 67 bits. | Treat a loss of exactly one quarter as sufficient |
| `for_expert_slices` and `set_numa_thread_affinity` | For 2-512 workers each local rank is valid. For the EPYC CPU numbering and any 64-bit allowed mask, the node intersection keeps exactly the allowed CPUs on that side. | Include CPU 0 in node 1 |
| `ggml_mmid_next` | For 1-512 workers, subtracting the extra groups and adding the team size only on wrap gives the unique remainder in range. | Wrap at equality |
| `dot_q4_0_grouped` product | Unsigned byte magnitude times the sign-adjusted nibble equals the signed product, including activation -128. | Reverse the sign for positive inputs |
| `dot_q4_0_grouped` accumulation | Each product has magnitude at most 1024. Two products cannot saturate a signed 16-bit pair. Each of four stripes adds two pairs and preserves the 32-bit result when widened. | Subtract the second pair |

Both solvers returned all six expected pairs. In six separate temporary copies I changed one expression at a time as described above. Each solver found a counterexample for precisely the changed property. These are proofs of the encoded fixed-width operations under the stated assumptions. They do not model compiler output, OS scheduling, page placement or model quality. The runtime checks above exercise those implementation boundaries.

To repeat on a system with Python wheels for both solvers, use a tmpfs directory. The Python binding runs Bitwuzla's SMT-LIB parser on the same file that Z3 reads. The script compares both results to the exact expected sequence. For the independent Rocq check, install Rocq with Stdlib and set `ROCQPATH` to the parent of `Stdlib` if needed.

```bash
(
    set -eu
    test "$(stat -f -c %T /tmp)" = tmpfs
    export TMPDIR=/tmp TEMP=/tmp TMP=/tmp
    work=$(mktemp -d "$TMPDIR/llama-proof-XXXXXXXX")
    trap 'rm -r -- "$work"' EXIT
    export TMPDIR="$work" TEMP="$work" TMP="$work" PIP_DISABLE_PIP_VERSION_CHECK=1
    python3 -m venv "$work/venv"
    bin="$work/venv/bin"
    "$bin/python" -m pip install --no-cache-dir --only-binary=:all: z3-solver==4.16.0.0 bitwuzla==0.11.1
    for spec in DecodeKernels:11 CpuSyscalls:5 CpuKernels:29 PageFaults:6 InferenceData:30 Hyperword:11 HyperwordVocab:9 HyperwordTemplate:9 HyperwordSource:4 HyperwordPrompt:4 Bf16Accumulator:1; do
        proof=tests/${spec%:*}.smt2
        pairs=${spec#*:}
        timeout 135 "$bin/z3" "$proof" >"$work/z3"
        timeout 135 "$bin/python" -c 'import sys, bitwuzla as bw; bw.Parser(bw.TermManager(), bw.Options()).parse(sys.argv[1])' "$proof" >"$work/bitwuzla"
        for ((i=0; i<pairs; ++i)); do printf 'sat\nunsat\n'; done >"$work/expected"
        diff -u "$work/expected" "$work/z3"
        diff -u "$work/expected" "$work/bitwuzla"
    done
    cp tests/{CpuKernels,DecodeKernels,PageFaults,InferenceData,ReasoningBudget,Hyperword}.v "$work/"
    (
        cd "$work"
        rocq compile -q CpuKernels.v
        rocq compile -q DecodeKernels.v
        rocq compile -q PageFaults.v
        rocq compile -q InferenceData.v
        rocq compile -q ReasoningBudget.v
        rocq compile -q Hyperword.v
        rocq check -silent -o CpuKernels DecodeKernels PageFaults InferenceData ReasoningBudget Hyperword
    )
)
```

### 2026-12-20 - Decode syscall baseline and proof before implementation

On the same EPYC boot, I traced the OpenMP build at de057b4 with a 32-thread pool at poll 100, split Qwen4 Q4_K_M experts, interleaved allocations and load mode none. The test marked each llama_process call in strace -f, starting with 128 prompt tokens and then 23 single-token calls. I counted syscall entries across all threads inside the 23 calls, excluding the markers, model loading, output copies and teardown.

All 23 calls made exactly 3,037 syscalls each. There were 2,924 FUTEX_WAKE_PRIVATE calls, 64 getrusage samples, 33 sched_setaffinity calls and 16 MADV_WILLNEED hints. There were no reads, writes, mappings or NUMA policy changes in these intervals. The 240 mbind calls happened while loading. Ordinary reads of resident weights use CPU loads. Syscall counts measure synchronization and OS requests, and cannot measure DRAM traffic or predict elapsed time.

Before changing either runtime path, I checked [CpuSyscalls.smt2](tests/CpuSyscalls.smt2) with the two solvers above. Both returned four sat/unsat pairs. Each solver also found the corresponding counterexample in four separate temporary mutations (publish one arrival early, let n-1 workers advance twice, skip a short batch, reject an exact byte count).

- Barrier. Assume a fixed team, identical barrier order, one arrival per worker per generation and progress by every worker. Each sequentially consistent fetch-add reads the previous arrival in modification order. Its acquire and release carry earlier workers' writes forward. The last arrival resets the count before publishing the next generation. A relaxed load that sees this publication followed by an [acquire fence](https://en.cppreference.com/w/c/atomic/atomic_thread_fence.html) imports those writes. A waiting worker is required for the next complete set of arrivals, so the others cannot advance twice while it waits. The first two checks prove the count, producer coverage and generation invariants for 2 to 512 workers, including 32-bit wrap. A single worker needs no synchronization.
- Scope. An [OpenMP barrier](https://www.openmp.org/spec-html/5.1/openmpsu100.html) also handles deferred tasks. Only use ggml's existing atomic barrier for ordinary CPU graphs without task-producing callbacks or cancellation. Keep OpenMP team creation, actual team size and the region's implicit barriers. Require explicit maximum polling and respect configured runtime wait policies.
- Prefetch. Assume positive merged range lengths and a prefix byte count from [process_madvise](https://man7.org/linux/man-pages/man2/process_madvise.2.html). With [PIDFD_SELF](https://github.com/torvalds/linux/blob/master/include/uapi/linux/pidfd.h) this targets the caller's own mappings. In each batch of up to 64 ranges, advance only over complete ranges. A full batch advances the cursor, while errors or short counts send the remaining suffix to madvise. A partial range may receive the hint again. The last two checks prove the 64-bit partition and subtraction invariants. They do not require all ranges to have equal lengths.

The solvers check the stated bit-vector properties. The C memory-order argument, task eligibility, scheduler progress and kernel semantics are assumptions or separate reasoning. The checks do not prove the generated machine code or a speedup.

### 2026-12-20 - OpenMP wakeups at maximum polling

For eligible graphs, `--poll 100` now reuses the existing ggml atomic barrier between operations inside the OpenMP parallel region. The selector checks each graph, even if the pool is reused. It requires GNU/Linux with OpenMP 4.0 or later at compile time. Abort callbacks, custom callbacks, OpenMP cancellation, an explicit OMP_WAIT_POLICY or GOMP_SPINCOUNT, and polling below 100 retain the runtime barrier. No preset enables continuous spinning. Use dedicated cores for this option because preemption can leave the entire team spinning.

On Qwen4, changing only the CPU library reduced the same trace to 116 syscalls per single-token call. Each call made three futex wakeups and kept the 16 separate prefetch hints. The 24 token IDs and all 5,959,680 F32 logits matched the previous binary byte for byte.

For timing, I used two separate processes per build in baseline, candidate, candidate, baseline order without strace. With the [same host setup](#set-up-the-same-benchmark-after-each-boot), each process ran the following command. The bound expert regions held 9,300 MiB per node with zero off-node pages at both snapshots.

```bash
GGML_CPU_NUMA_EXPERTS=1 numactl --interleave=0,1 build/bin/llama-bench -m "$model" --offline -ngl 0 -t 32 --load-mode none --numa distribute --poll 100 -p 128 -n 64 -r 5 -o jsonl --verbose
```

| CPU library | Prompt tokens/s, run means | Decode tokens/s, run means |
| --- | --- | --- |
| Original | 115.483, 116.699 | 17.429, 17.431 |
| Maximum polling with ggml barrier | 116.215, 117.025 | 17.460, 17.567 |

The new row storage checks ran with both default and maximum polling. I ran test-barrier with 1, 2, 3, 8 and 32 workers, with OMP_THREAD_LIMIT=3 on a seven-thread request, with OMP_WAIT_POLICY=PASSIVE and with OMP_CANCELLATION=TRUE. An eight-worker build without OpenMP also passed. A separate four-worker test alternated an ordinary graph, a map callback creating deferred OpenMP tasks, an abort callback returning false and the original graph on one pool. All outputs matched. Only the ordinary graph at poll 100 used fewer wakeups. I also checked poll 50, poll 99 and explicit GOMP_SPINCOUNT.

### 2026-12-20 - Page hints and combined results

Qwen4 prefetches selected rows of per_layer_token_embd.weight. The existing code already page-aligns, sorts and merges those ranges. The new path batches up to 64 remaining ranges in a stack vector on 64-bit Linux builds with glibc and PIDFD_SELF. It targets only the calling process. Error and short-count handling follow the [proof above](#2026-12-20---decode-syscall-baseline-and-proof-before-implementation). ENOSYS, EPERM and EBADF disable further attempts on that thread. A singleton still uses madvise. This change leaves model loading, NUMA policies, page sizes and all other advice unchanged.

| Syscalls per decode step, 32 workers at poll 100 | Before | Barrier only | Both |
| --- | ---: | ---: | ---: |
| futex | 2,924 | 3 | 3 |
| getrusage | 64 | 64 | 64 |
| sched_setaffinity | 33 | 33 | 33 |
| madvise | 16 | 16 | 0 |
| process_madvise | 0 | 0 | 1 |
| Total | 3,037 | 116 | 101 |

Each column covers 23 single-token calls with active contention monitoring. The total decreased from 69,851 to 2,323 (96.67%). Every vector reply matched the sum of all 16 lengths, including the three 8 KiB ranges in this sample. The 128-token prompt had 400 separate WILLNEED calls before and seven vector calls after. A separate control at default poll 50 kept all 2,924 OpenMP wakeups and used one vector hint per token.

For a separate control I used GGML_CPU_MOE_AFFINITY=1 to request fixed placement. It removed all 64 usage samples for 37 calls per token. This sacrifices the automatic response to contention. The other 33 affinity requests set 32 worker masks and restore the caller. Skipping them would assume the application and OpenMP runtime never change a worker's mask between graphs.

I repeated the untraced benchmark above with both libraries changed, in candidate, original, original, candidate order. I checked the loaded library paths and placement in each process. Values below are tokens/s. The ranges cover the ten individual samples per version.

| Workload | Original run means | Combined run means | Original range | Combined range |
| --- | --- | --- | --- | --- |
| Prompt 128 | 116.685, 117.229 | 115.238, 116.813 | 114.465-118.368 | 111.087-117.742 |
| Decode 64 | 17.409, 17.365 | 17.430, 17.518 | 17.290-17.424 | 17.403-17.537 |

Mean decode rate changed from 17.387 to 17.474 (+0.50%). Prompt processing changed from 116.957 to 116.025 (-0.80%). The samples overlap. With a competing job on CPU 0, one process per build at -p 0 -n 32 -r 3 gave 16.653 before and 16.636 after. Both backed off to node-local masks. The evidence supports fewer kernel entries. A consistent throughput gain is unconfirmed.

To repeat the batch boundary tests on this host, set TMPDIR to a verified tmpfs mount. The following traces cover a normal reply, a simulated short second reply and an unavailable feature. The test file lives in TMPDIR.

```bash
(
    set -eu
    test "$(stat -f -c %T /tmp)" = tmpfs
    export TMPDIR=/tmp TEMP=/tmp TMP=/tmp
    for extra in '' 'inject=process_madvise:retval=4097:when=2' 'inject=process_madvise:error=EPERM:when=1'; do
        opts=()
        if [[ -n $extra ]]; then opts=(-e "$extra"); fi
        strace -qq -e trace=process_madvise,madvise "${opts[@]}" build/bin/test-llama-mmap
    done
)
```

All three tests passed 619 assertions. On 4 KiB pages the normal result was three batches (64, 64, 2). The short second reply led to 65 individual hints. EPERM led to all 130 individual hints. A build with PIDFD_SELF hidden also issued all 130 individually. In the full Qwen4 test, injecting ENOSYS on the first attempt caused no further vector calls on the thread. Injecting a 4,097-byte result in the first decode step retried exactly the last 15 addresses and lengths. Both controls retained every token and logit.

I separately sampled getrusage(RUSAGE_SELF) around each llama_process call without strace. The prompt incurred 4,250 minor faults before and 4,525 after. The 23 single-token calls incurred 264 minor faults in each run, with zero major faults and zero block input operations in either run. These counters describe a warm model on this host. They provide no evidence of lower DRAM traffic or fewer decode page faults.

For the [output check](#output-checks), I compared the F32 buffers directly with cmp and compared every greedy token ID. All 24 output positions per model matched, for 72 token IDs and 15,897,600 logits in the rows below.

| Local preset | F32 values compared |
| --- | ---: |
| qwen4 | 5,959,680 |
| gemma | 6,291,456 |
| qwen2.5 | 3,646,464 |

I also ran all 48 NUMA cases in test-tiled-mulmat, its page fallback tests, 50 CPU MUL_MAT_ID backend cases, test-ngram-map and an offline run of `./run-fastest.sh qwen2.5 cli --poll 100 -n 8 -st -p 'Explain RAM in one sentence.'`. All passed. Z3 and Bitwuzla reproduced the four syscall and six decode proof pairs, and both solvers detected all ten deliberate mutations again.

## AVX2 kernel proofs and compact Q4_K logic, 2026-12-20

At `9546361`, [CpuKernels.smt2](tests/CpuKernels.smt2) contained 13 witness and counterexample pairs. The [compact shift study](#compact-avx2-shifts-and-shuffle-limits-2026-12-20) adds six more. Z3 4.16.0 and Bitwuzla 0.11.1 returned all 13 expected pairs. For each row I changed one expression in a separate tmpfs copy. Both solvers then returned `sat` for exactly that counterexample query. The [Rocq proofs](tests/DecodeKernels.v) use integer arithmetic for the corresponding bounds, column mapping, interleave and signed-byte exception. Rocq 9.3.0 checked `CpuKernels` and `DecodeKernels` with no axioms. The [solver commands](#bit-vector-proofs-with-z3-and-bitwuzla-2026-12-20) run all four SMT files.

| Path | Claim | Change detected |
| --- | --- | --- |
| Q4_0 | XOR with 8 followed by the signed lookup recovers the original nibble minus 8. | Change lookup entry zero |
| Q8_0 | The signed-byte trick differs from scalar multiplication exactly when the first byte is negative and the second is -128. | Include zero in the failure set |
| Q2_K | Fields survive shifts of adjacent bytes in a 16-bit word. | Clear a field bit |
| Q6_K | Low nibbles and high two-bit fields reconstruct all four codes in both bytes. | Drop a high bit |
| Unsigned products | With signed byte activations the absolute limits for six, four and two bits are 8064, 1920 and 384. | Lower 8064 by one |
| Pair additions | Valid products cannot saturate PMADDUBSW. Eight Q4_K pairs fit signed 16 bits with magnitude at most 30720. | Add the first term twice |
| Scaled totals | Eight signed pair steps fit 32 bits. The Q6_K correction using bounded Q8_K sums and its subtraction match wider arithmetic. | Multiply the correction by 16 |
| Q4_K metadata | Repacking eight six-bit scales and minima is reversible. Both shift formulas below agree. | Clear a scale bit |
| Q4_K weights | The original and proposed shuffles recover every column, dword and nibble in each 128-bit half. | Change `0xdd` to `0xdc` |
| Q4_K factors | Both copies of a scale and both bytes of its FP16 delta follow the same output column. | Swap a scale index |
| BF16 and F32 | For positive signed 32-bit lengths divisible by 32, four full vectors cover a step in bounds. BF16 expansion preserves the high bits. | Shift by 15 |
| Q4_K addressing | The eight-byte interleave inverts to the source column and byte. Old and direct Q8_K broadcasts select the same element. | Reuse the first dword |
| Q4_K minima | The shuffle selects bytes 8 through 15 in order. Adding two sums over 16 signed bytes fits a signed 16-bit lane. | Change `0x4e` to `0x4f` |

These are hand-written models of [AVX2 integer operations](https://clang.llvm.org/doxygen/avx2intrin_8h.html) and [AVX shuffles](https://clang.llvm.org/doxygen/avxintrin_8h.html). They assume valid blocks, the stated little-endian packing and correct input sums. They exclude pointer validity, floating-point reductions, generated machine code and timing. For example, the address check starts with one scalar index in a 256-element block and covers all eight columns. The lane check uses arbitrary contents of the two source halves selected by that column.

### Q8_0 input boundary

In [the AVX2 path](ggml/src/ggml-cpu/arch/x86/quants.c), negating a signed byte of -128 leaves the same bit pattern. At `x = -1` and `y = -128` the sign-based path returns -128 and the generic path returns 128. I called `ggml_cpu_init`, then tested both `ggml_vec_dot_q8_0_q8_0` and its generic version on two zero-filled, unit-scale Q8_0 blocks with one byte set in each. All 65,280 pairs with `y` in [-127,127] matched. The remaining 256 pairs produced exactly 128 differences, all with negative `x`. The normal Q8_0 activation quantizer targets [-127,127]. This boundary matters for callers supplying their own quantized inputs. The test did not establish a model regression.

### Q4_K packed shuffle experiment

I built temporary variants of [the x86 repacker](ggml/src/ggml-cpu/arch/x86/repack.cpp) against `f0901e1` using the Release build's compile and link commands. The first 11 SMT pairs passed before compiling the variants. The address and minimum checks and independent Rocq lemmas followed. The experiment leaves the production kernel and file layout unchanged.

- **Mask only.** Replace `(((x >> 6) & 0x03030303u) << 4)` with `((x >> 2) & 0x30303030u)` for the high scale and minimum bits in each little-endian word.
- **Shuffle only.** For each of four 64-byte stripes per 64-element sub-block, load two 32-byte vectors. Use `_mm256_shuffle_ps` with `0x88` and `0xdd` on the cast bits to collect the first and second dwords of every eight-byte record. Each result feeds both nibble extractions. Broadcast four activation bytes at `64*sb + 8*stripe + 4*part` and again 32 bytes later. Apply the existing multiply-adds. The lane order becomes `0,1,4,5,2,3,6,7`. Duplicate each scale and select both FP16 delta bytes in that order. Permute 64-bit pairs with `0xd8` before subtracting the minima in output order.
- **Combined.** Use both transformations. For a 256 by 8 tile the source now uses 32 weight shuffles in place of 64 shuffles and 64 blends. The activation broadcasts also changed, so the timing includes both effects.

On EPYC 7D12 with GCC 16.2.1, `-O3 -march=native`, `nm -S` and `objdump` gave the following static counts for `ggml_gemv_q4_K_8x8_one`. All four versions contain 64 `vpmaddubsw` and 12 `vpmaddwd` instructions. Static size alone did not predict timing.

| Variant | Bytes | Instructions | vpshufd | vpblendd | vshufps | vpbroadcastd |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 5005 | 888 | 140 | 64 | 0 | 1 |
| Mask only | 4973 | 882 | 140 | 64 | 0 | 1 |
| Shuffle only | 4081 | 741 | 12 | 0 | 32 | 65 |
| Combined | 4087 | 745 | 12 | 0 | 32 | 65 |

I compared 2,300 calls per version with 1, 2, 3, 6, 8, 11, 16, 20 and 35 input blocks and 8 to 88 output columns. The tests included random packed bytes, all-one bits, activations at -128 and 127, isolated -128 activations, varied finite scales and output sentinels. Each variant matched all 109,296 baseline floats bit for bit. An independent one-block scalar calculation also matched 55,200 unit-scale outputs. The combined library passed `test-quantize-fns`, `test-tiled-mulmat` with and without `--numa` and all 50 CPU `MUL_MAT_ID` cases with `n_mats=13`.

I pinned one thread to CPU 4. All versions read the same buffers in one process. I rotated and reversed their order across 16 rounds after two warmup rounds. Each sample repeated `max(3, floor(120000 / tiles))` calls, with `tiles = n*nc/2048`. Times are median microseconds per call. The last column is the median of the 16 paired time changes. Negative values mean less time.

| Input x outputs | Baseline | Mask | Shuffle | Combined | Paired combined |
| --- | ---: | ---: | ---: | ---: | ---: |
| 256 x 8 | 0.230 | 0.233 | 0.197 | 0.195 | -14.90% |
| 2048 x 32 | 2.225 | 2.265 | 1.788 | 1.787 | -19.73% |
| 2048 x 512 | 36.978 | 36.964 | 29.384 | 29.352 | -20.65% |
| 512 x 2048 | 37.919 | 38.512 | 30.591 | 30.228 | -20.34% |
| 1536 x 8960 | 497.730 | 504.444 | 402.176 | 403.622 | -18.96% |
| 8960 x 1536 | 494.409 | 504.753 | 404.791 | 395.277 | -20.09% |
| 4096 x 16384 | 3630.802 | 3552.940 | 3603.483 | 3752.432 | +3.82% |

I ran `llama-bench` in the order baseline, shuffle, combined, combined, shuffle, baseline on each Q4_K_M model. Each run used `numactl --interleave=0,1`, `--offline -ngl 0 --load-mode none -p 128 -o jsonl`. Qwen2.5 used `-t 16 -n 96 -r 5`. Qwen4 used `GGML_CPU_NUMA_EXPERTS=1` and `--numa distribute -t 32 -n 48 -r 4`. Entries are means of the two reported prompt and decode rates in tokens/s.

| Model | Baseline prompt / decode | Shuffle prompt / decode | Combined prompt / decode | Combined decode change |
| --- | ---: | ---: | ---: | ---: |
| Qwen2.5 1.5B | 308.201 / 46.738 | 304.858 / 46.797 | 308.413 / 46.945 | +0.44% |
| Qwen4 35B-A3B | 117.563 / 17.416 | 120.660 / 17.460 | 120.127 / 17.408 | -0.04% |

Qwen2.5 baseline decode varied from 46.445 to 47.030 t/s and the combined runs from 46.617 to 47.272. The small differences in generation, the regression on the largest matrix and the single CPU tested give insufficient evidence for changing the default. The prompt measurements include other kernels. They cannot isolate the effect of this GEMV change.

## Page faults during loading and generation, 2026-12-20

**Keep the default repack page policy on this two-node host.** It performed like an explicit 2 MiB transparent huge page request during startup. Keeping the model loaded avoided the repeated load cost. Forcing 4 KiB pages for those weights made startup slower. The only tested configuration that removed all first-pass Qwen4 decode faults used private loading with lazy loading disabled. It needed about 13 GiB more memory and gave little change in decode time.

### What the counters cover

I used the [output check](#output-checks) on the same EPYC 7D12 with Linux 7.3.8-arch1-1, two memory nodes, 4 KiB base pages and `always` in `/sys/kernel/mm/transparent_hugepage/enabled`. The production library was unchanged from `f0901e1`. All temporary libraries, traces and logits were on tmpfs. I did not flush the page cache or change host settings.

1. For each configuration, start a fresh CPU-only process with `numactl --interleave=0,1`. Set `GGML_CPU_NUMA_EXPERTS=1` and `GGML_NUMA_STRATEGY_DISTRIBUTE` for Qwen4, with 32 threads for both phases. For the Qwen2.5 control use 16 threads and no split. Pass the table's load and lazy modes in `llama_model_params`. Use the existing `GGML_CPU_REPACK_PAGES` environment variable for the page-size comparison.
2. Sample [getrusage(RUSAGE_SELF)](https://man7.org/linux/man-pages/man2/getrusage.2.html) and the steady clock around model loading, context creation and each `llama_process` through `llama_synchronize`. Subtract `ru_minflt`, `ru_majflt` and `ru_inblock` separately. `ru_maxrss` is the peak for the process. Minor faults require no I/O to service the fault. Major faults require I/O. Explicit file reads can cause block input even with zero major faults.
3. Use a 512-token context, 128 batch and microbatch slots and the same repeated 128-token prompt as the output check. Record the last-position logits and greedy token after the prompt and after 23 one-token calls. Exclude tokenization, logit writes and argmax from the timed calls. Clear the sequence with `llama_memory_clear(llama_get_memory(ctx), true)` and repeat in the same process, resetting positions to zero.
4. Compare both passes and every configuration byte for byte within each model. I checked 48 greedy IDs and 47,677,440 bytes of F32 logits per Qwen4 process and 48 IDs and 29,171,712 bytes per Qwen2.5 process. All 18 Qwen4 runs, including the three traced controls, and all three Qwen2.5 runs matched. The first Qwen4 pass also matched the earlier `a908d26b...` digest.

### Loading mode and page size

The first four private-load runs used lazy mode auto, off, off, auto. The first eager run read from storage, so the table separates it. The two mmap rows are single observations. Ranges give individual runs. The decode columns cover the first 23 single-token calls together.

| Qwen4 load / lazy | Load seconds | Load minor faults | Prompt minor faults | Decode minor faults | Decode seconds | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| none / auto | 9.924-9.930 | 171783-171785 | 2293-3536 | 264 | 1.328-1.332 | 21151-21187 |
| none / off, block input | 20.495 | 178506 | 1581 | 0 | 1.323 | 34580 |
| none / off, warm | 13.153 | 179016 | 3725 | 0 | 1.325 | 34581 |
| mmap / auto | 8.190 | 466666 | 68733 | 275 | 1.316 | 40077 |
| mmap / off | 8.140 | 466343 | 66840 | 312 | 1.323 | 40076 |

Each of these six processes recorded zero major faults. Only the first private eager load recorded block input (`ru_inblock` increased by 27,345,128). Replaying the same prompt and continuation in each process recorded zero prompt and decode faults. This repeated an identical row set with no competing memory pressure. A different request can need new rows. With `none / auto`, the loader mapped the 13,428 MiB `per_layer_token_embd.weight` lazily. With `none / off`, it read the tensor into private memory. Disabling lazy mode alone did not remove demand faults on mmap. Qwen2.5 recorded zero decode faults even on its first pass under both load modes.

I then changed only the repack page request with `--load-mode none --lazy-mode auto`. The order was 4K, 2M, 2M, 4K. The [Linux THP policy](https://docs.kernel.org/admin-guide/mm/transhuge.html) and mapping alignment affect the page sizes actually allocated.

| Repack page request | Load minor faults, two runs | Mean load seconds | Mean first prompt seconds | Mean first decode seconds |
| --- | ---: | ---: | ---: | ---: |
| 4K | 4925615, 4926657 | 18.634 | 1.108 | 1.315 |
| 2M | 173312, 172804 | 9.914 | 1.108 | 1.324 |

The 2M request reduced mean load faults from 4,926,136 to 173,058 (-96.49%) and mean load time by 46.80% relative to forced 4K. The two default runs above averaged 171,784 load faults and 9.927 seconds. First decode still incurred 263-264 minor faults. These figures measure setup cost for repacked weights. There is no demonstrated generation speedup over the default.

### Prefaulting just the selected rows

For a separate temporary variant, I used the existing sorted, page-aligned batches in [llama_prefetch](src/llama-mmap.cpp). For vectors up to 1 MiB I tried [process_madvise](https://man7.org/linux/man-pages/man2/process_madvise.2.html) with `PIDFD_SELF` and [MADV_POPULATE_READ](https://man7.org/linux/man-pages/man2/madvise.2.html) in place of `MADV_WILLNEED`. Linux permits this advice on the calling process since 6.13. The byte limit was an experimental cap on synchronous work. The probe checked each next length against the remaining capacity before adding it. For oversized batches, errors or any incomplete reply, it ran the existing hint for the entire batch. Single-range requests and the original fallback stayed unchanged.

With private loading, lazy mode auto and default repack pages, I ran the original library, the probe twice and the original again. No timing run used strace.

| Advice | First decode minor faults | Mean first decode seconds | Replay minor faults | Mean replay seconds |
| --- | ---: | ---: | ---: | ---: |
| WILLNEED | 263, 265 | 1.3225 | 0, 0 | 1.3243 |
| POPULATE_READ | 264, 264 | 1.3255 | 0, 0 | 1.3246 |

A separate diagnostic build sampled process counters directly around each population call. **All 264 first-pass decode faults occurred inside the 23 calls.** The seven first-pass prompt calls accounted for 400 minor faults. In both replay phases the calls accounted for zero. A separate `strace -qq -v -e trace=process_madvise` run showed 60 full replies across the two passes. Injecting a 4,097-byte result or `EINVAL` on call two caused one `MADV_WILLNEED` retry with the same 270,336-byte vector in each run. Both retained every token and logit. Synchronous population moved work into the hint without reducing the measured fault count. I kept the original advice.

Related upstream work covers [startup under memory pressure](https://github.com/ggml-org/llama.cpp/pull/34869), [delaying the embedding gather](https://github.com/ggml-org/llama.cpp/pull/34015) and [caching frequently read rows](https://github.com/ggml-org/llama.cpp/pull/33976). This experiment kept loading policy and gather order fixed during the hint comparison.

### What the page proofs establish

[PageFaults.v](tests/PageFaults.v) and [PageFaults.smt2](tests/PageFaults.smt2) model read-only mappings with valid nonempty ranges and a representable rounded end. The first four checks passed before the population experiment. The page-count and cap arithmetic checks followed. Use the [verification commands](#bit-vector-proofs-with-z3-and-bitwuzla-2026-12-20) above.

| Property | Deliberate error detected by Z3 and Bitwuzla |
| --- | --- |
| Outward rounding selects exactly the 4 KiB pages intersecting a half-open row. | Include the next page when the end is aligned |
| Merging overlapping or touching intervals preserves their union. | Take the smaller end |
| Only a full reply within the cap suppresses the original hint. | Accept a result one byte short |
| For one page without eviction, installing a translation cannot add a first-use miss. Rocq covers arbitrary finite traces. | Forget an already present translation |
| A nonempty contiguous byte interval intersects at least one naturally aligned 2 MiB page and at most as many as 4 KiB pages. The small-page count is at most 512 times the large-page count. | Lower 512 to 256 |
| Testing each length against remaining capacity agrees with a wider exact sum. | Reject a batch exactly at the limit |

The model assumes successful population installs the translation and the mapping remains stable through use. It counts first accesses that still need a translation. Linux can charge faults while installing it, reclaim pages or decline huge pages. The proofs establish address coverage and conditional accounting. Measurements establish the observed fault counts and timings.

## Compact AVX2 shifts and shuffle limits, 2026-12-20

**Q2_K needs three field shifts per 256 weights in the schedule studied here.** The current AVX2 loop uses six. Both three-shift variants preserved all measured results. With eight routed DeepSeek experts, shifting by two first gave the more consistent results at 16 workers. These are measurements of projections with synthetic activations. I left the production kernels unchanged.

### Scope of the proofs

Checks 14-19 in [CpuKernels.smt2](tests/CpuKernels.smt2) extend the [earlier AVX2 checks](#avx2-kernel-proofs-and-compact-q4_k-logic-2026-12-20). [PackedShifts](tests/DecodeKernels.v) gives independent integer proofs. I ran both SMT solvers and Rocq before compiling the two candidate kernels. This checkpoint tested 19 witness and counterexample pairs. The [verification commands](#bit-vector-proofs-with-z3-and-bitwuzla-2026-12-20) include later additions. Both solvers detected the six errors below in separate copies. I also repeated the 30 original mutations. Removing a bit in the shared two-bit extraction mask now produces counterexamples for both check 3 and check 15. All other mutations changed only their intended query.

| Check | Result | Deliberate error |
| --- | --- | --- |
| 14 | The only shift schedules in the stated family are (4,2) and (2,4). | Omit the field at bit 6 |
| 15 | The high fields can retain a factor of 16 across two adjacent bytes. The scale index from the repeated selector equals the input index divided by 16. | Clear a bit in the second mask |
| 16 | Both factors preserve the signed pair sum without saturation. A factor of 64 can saturate. | Drop bit 4 before multiplying |
| 17 | Applying the four-bit scale to a pair of pair sums commutes with either shift. | Scale only the first pair by the delayed factor |
| 18 | Four terms fit each accumulator. Arithmetic right shift and recombination agree with the wide reference. | Use a logical right shift |
| 19 | The [earlier Q4_K sequence](#q4_k-packed-shuffle-experiment) needs two rearranged vectors per stripe. | Supply the first stream already rearranged |

The fields and lane selectors are mathematical models of the intrinsics. The runtime tests below exercise the compiled implementation separately.

For **Q4_K**, tag the eight independent dwords in one 128-bit half of two loads with 0 through 7. A single broadcast of the first four activation bytes needs an all-even stream. The next broadcast needs its all-odd partner in the same column order. Each original load contains both parities. Even with any one additional vector and any common lane permutation, both streams cannot be supplied. The two [AVX shuffles](https://clang.llvm.org/doxygen/avxintrin_8h.html) with controls `0x88` and `0xdd` attain this bound. Changing the repacked layout, broadcast scheme or instruction model falls outside this claim.

### Q2_K field extraction

In [dot_q2_K_q8_K_avx2](ggml/src/ggml-cpu/arch/x86/quants.c) each half of a block loads 32 packed bytes. The four codes start at bits 0, 2, 4 and 6. Let `e` be a shared right shift of the packed input and `l` a shift after adding the scaled products. A field uses either the raw input or its shifted copy and goes into either the direct or delayed sum. Its offset must be in `{0, e, l, e+l}`. Covering all four offsets forces `e` and `l` to be 2 and 4 in either order. Both halves must use the same `e` when they share `l`. This costs one early shift per half and one late shift per block. The bound assumes these two input forms and two accumulators.

| Early / late | Direct fields | Delayed fields | Direct / delayed byte masks | Largest delayed pair magnitude |
| --- | --- | --- | --- | ---: |
| 4 / 2 | 0, 2 | 1, 3 | `0x03` / `0x0c` | 3072 |
| 2 / 4 | 0, 1 | 2, 3 | `0x03` / `0x30` | 12288 |

The [AVX2 VPMADDUBSW instruction](https://clang.llvm.org/doxygen/avx2intrin_8h.html) saturates the sum of two unsigned-byte times signed-byte products to signed 16 bits. Leaving field 3 at bit 6 gives `2 * 192 * (-128) = -49152`, which saturates at -32768. Shifting that result down by six gives -512 instead of -768. With either candidate, a normalized pair has magnitude at most 768. Two such pairs times a scale of at most 15 give 23040. Four terms times the larger factor of 16 fit in a signed 32-bit lane with magnitude at most 1474560. The delayed sum is an exact multiple of the factor even when negative. The combined normalized bound is 184320.

For the 2 / 4 experiment, initialize `direct` and `delayed` to zero once per block. The following lines replace the four field extractions inside the half-block loop.

```c
const __m256i hi   = _mm256_srli_epi16(q2bits, 2);
const __m256i mask = _mm256_set1_epi8(0x30);
const __m256i q2_0 = _mm256_and_si256(q2bits, m3);
const __m256i q2_1 = _mm256_and_si256(hi,     m3);
const __m256i q2_2 = _mm256_and_si256(q2bits, mask);
const __m256i q2_3 = _mm256_and_si256(hi,     mask);
```

Keep the eight multiply-add expressions that produce `p0` through `p3`. Replace the addition tree inside the loop with these two updates.

```c
direct  = _mm256_add_epi32(direct,  _mm256_add_epi32(p0, p1));
delayed = _mm256_add_epi32(delayed, _mm256_add_epi32(p2, p3));
```

After both halves, use `sumi = _mm256_add_epi32(direct, _mm256_srai_epi32(delayed, 4))`. For 4 / 2, shift by four first, use `0x0c`, swap the input and mask choices for fields 1 and 2, group the scaled products as in the table and shift by two last. Keep the minimum correction and all floating-point operations in their existing order.

### Compiled checks and DeepSeek measurements

I rebuilt the x86 quantization source and relinked the CPU library in tmpfs for each variant and the unchanged control. The build used GCC 16.2.1, `-O3 -march=native` and AVX2 on the EPYC 7D12. In `ggml_gemv_q2_K_q8_K_avx2`, `objdump` showed seven `vpsrlw` in the control and three `vpsrlw` plus one `vpsrad` in both variants. These counts include the unchanged minimum extraction. Function size was 700 bytes for the control, 697 for 4 / 2 and 698 for 2 / 4.

- The [Q2_K regression test](tests/test-quantize-fns.cpp) compares 128 adjacent pairs in both signs to decoded weights. It caught the saturating version and an incorrect final scale selector at pair 48. Both returned wrong results for input -127. The control and both candidates passed the full `test-quantize-fns` suite including this test, `test-tiled-mulmat` and all 50 CPU `MUL_MAT_ID` cases with `n_mats=13`. The regression also passed with AVX, AVX2 and OpenMP disabled.
- A separate unit-scale test compared the generic function, an independent scalar sum and both the single-dot and multi-row symbols. All 6656 blocks matched. These covered 2048 isolated positions, codes and activation signs, 512 full-code cases covering all scale and minimum bytes at both signed endpoints, and 4096 random blocks.
- I read layer 0 gate, up and down Q2_K tensors from shard 2 of DeepSeek V4.1 Flash 1214 Q2_K_S at revision `82dd7161eb985b16fb3035f434a359398c3888fa`. For experts 0, 1, 2, 63, 127, 191, 255 and 383, five activation vectors included all -128, all 127 and three randomized inputs. Each candidate matched all 389,120 F32 outputs bit for bit in both entry points.
- With one thread, the median paired time reduction on one expert was 5.28-6.04% for 4 / 2 and 4.39-5.17% for 2 / 4 across projections. These figures are medians of four run medians, three on CPU 4 and one on CPU 20. Each run rotated and reversed the variants for 24 measured rounds after three warmups. Absolute timings varied, particularly for the first projection.

For the routed test I used `ggml_mul_mat_id` with the first 32 experts from those tensors, one token and eight selected experts. Each group of eight ran in turn. Gate and up used 5120 inputs, 2304 outputs and one shared activation row. Down used 2304 inputs, 5120 outputs and eight activation rows. I interleaved allocations on NUMA nodes 0 and 1 and used `OMP_PROC_BIND=close` with `OMP_PLACES='{0}:32:1'` or `'{0}:16:1'`. The input generator used `std::mt19937` seeded with 914 and values `(int(rng() % 2049) - 1024) / 1024.0f`.

The initial separate-process timings were unstable. In one 16-worker comparison the 4 / 2 gate median was 15.16% slower. For the paired comparison all three backends used the same graph, weights and activation buffers in a single process. I checked every output in each routing group against the baseline. A deliberately broken scale selector failed the first group at both thread counts. I ran two processes per thread count and reversed the candidate load order in the second. Each process rotated and reversed execution order over 24 rounds after 12 warmups. Each sample averaged 64 graph calls. The table shows median microseconds per call and the median of 48 paired time changes. Negative percentages mean less time.

| Workers | Projection | Control | 4 / 2 | Paired change | 2 / 4 | Paired change |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 16 | Gate | 588.678 | 574.386 | -2.24% | 565.361 | -3.67% |
| 16 | Up | 528.435 | 527.634 | -0.13% | 523.619 | -0.95% |
| 16 | Down | 535.474 | 535.278 | -0.08% | 530.407 | -0.83% |
| 32 | Gate | 325.480 | 309.948 | -4.59% | 309.950 | -4.54% |
| 32 | Up | 187.573 | 180.590 | -3.71% | 180.161 | -4.03% |
| 32 | Down | 194.651 | 187.928 | -3.27% | 188.690 | -3.29% |

The 2 / 4 variant won 46, 46 and 47 of 48 comparisons at 16 workers and 48, 37 and 34 at 32 workers for gate, up and down. This makes 2 / 4 a candidate for a whole-model comparison. The proofs cover the stated integer operations and schedule constraints. They do not establish an optimum for arbitrary AVX2 programs, compiler equivalence or a generation speedup.

## Production AVX2 kernels, 2026-12-20

The production changes follow the [compact arithmetic study](#compact-avx2-shifts-and-shuffle-limits-2026-12-20) and [input boundary tests](#q8_0-input-boundary). All three paths are automatic on AVX2. They use the existing GGUF and repacked layouts. The benchmarks used an AMD EPYC 7D12, GCC 16.2.1, Release, native AVX2, OpenMP and CPU inference.

### What changed

- In `58a0239`, [Q2_K](ggml/src/ggml-cpu/arch/x86/quants.c) shares one two-bit shift per 128 inputs. The high fields stay scaled by 16 until one arithmetic right shift after summation. Six field shifts per 256 weights become three. Minimum correction and floating-point reduction order stay the same.
- In `982c636`, [Q4_K](ggml/src/ggml-cpu/arch/x86/repack.cpp) reuses the two shuffles of each stripe for both nibbles. It restores output order before subtracting minima. Direct four-byte broadcasts work well for small inputs. Above 16 MiB of packed weights per GEMV call, the kernel broadcasts 16 bytes at once and selects four dwords with register shuffles. Both paths use the same lane order and scale extraction. The cutoff applies to the rows passed by the scheduler, which can be a fraction of a matrix. It is a heuristic measured on this CPU. Both Qwen runs exercised the smaller path.
- In `6da8f29`, [Q8_0](ggml/src/ggml-cpu/arch/x86/quants.c) checks the activation minimum while computing the first row. If any byte equals -128, it recomputes that row with the full-range dot and uses that dot for all remaining rows of this call. Splitting each signed weight into its low seven bits minus its sign bit keeps each partial pair in signed 16 bits. The two sums are subtracted after widening. The direct signed VNNI path needs no check. The AVX-only path uses the generic dot when a vector contains -128. The change covers Q8_0 x Q8_0 in these x86 dot and row functions. Other formats and backends are separate. [Upstream PR 29359](https://github.com/ggml-org/llama.cpp/pull/29359) discusses the same byte endpoint in the shared helpers.
- In `ff77ca8`, the FP16 fallback accepts read-only scales and reuses the existing AVX load helper. The original source failed to compile for AVX2 without F16C. The native EPYC build uses F16C.

### Paired full-model results

The driver selected the original or changed CPU functions in a single process, keeping weights, context configuration and allocation addresses fixed. It started with one warmup per implementation, then ran six measured pairs per configuration, reversing order on alternating rounds. The input was `The capital of France is` with special tokens enabled. Each run cleared the context, decoded the prompt and continued greedily. The timed interval includes logit comparison and greedy selection for the generated steps. The verification compared every F32 logit to the first warmup, including the final prompt position. All comparisons matched byte for byte.

Both nodes were interleaved with `numactl --interleave=0,1`. The context was 512 with batch and microbatch 128. DeepSeek used all six shards of V4.1 Flash 1214 Q2_K_S with mmap and repacking off. Qwen2.5 1.5B and Qwen4 35B-A3B used Q4_K_M, repacking and load mode none. Qwen4 used split experts and NUMA distribute. The table shows median tokens/s per implementation and the median of the six within-pair rate changes. The two medians can give a different ratio.

| Model | CPU library comparison | Threads | Steps | Before | After | Paired change |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| DeepSeek | `2c96bcc` to `58a0239` | 16 | 16 | 5.0246 | 5.0252 | +0.07% |
| DeepSeek | `2c96bcc` to `58a0239` | 32 | 16 | 4.9237 | 4.9142 | +0.10% |
| Qwen2.5 | `58a0239` to `982c636` | 16 | 32 | 46.0708 | 46.3608 | +0.60% |
| Qwen4 | `58a0239` to `982c636` | 32 | 20 | 16.5459 | 16.6738 | +0.77% |
| DeepSeek | `2c96bcc` to `6da8f29` | 16 | 16 | 5.2837 | 5.2889 | +0.10% |
| DeepSeek | `2c96bcc` to `6da8f29` | 32 | 16 | 5.0385 | 5.0377 | +0.05% |

The Qwen changes favored the new kernel in all six pairs on each model. DeepSeek was effectively flat. The earlier improvement of 3.29-4.54% applied only to the 32-worker expert projections. Host frequency varied during the experiments. The reported CPU frequency limit changed to 1.1 GHz during a sweep. Compare implementations within the same run.

### Direct checks and tradeoffs

On CPU 4, the Q4_K sweep alternated order over 16 paired rounds after two warmup rounds. Each sample used `max(3, floor(120000 / tiles))` calls with `tiles = n * nc / 2048`. All 336,640 outputs matched the previous AVX2 library in 18 shapes across single and padded three-row calls. A separate exact comparison against the generic implementation covered 932,096 outputs at 256 inputs with 8, 116504 and 116512 outputs. The two larger shapes use 14563 and 14564 tiles on opposite sides of the cutoff.

| Q4_K input x outputs | Activation load | Median paired change in time |
| --- | --- | ---: |
| 256 x 8 | 4 bytes | -14.06% |
| 2048 x 512 | 4 bytes | -19.86% |
| 4096 x 7280 | 4 bytes | -18.28% |
| 4096 x 7288 | 16 bytes | -15.20% |
| 4096 x 16384 | 16 bytes | -11.83% |

The [Q8_0 regression](tests/test-quantize-fns.cpp) failed on the old kernel with -1048576 in place of +1048576 for two full blocks of -128. The original AVX2 implementation failed 128 of 65,536 repeated byte pairs. The new implementation matched all pairs and 4096 mixed cases with a forced -128 activation in the dot and row entry points. It matched 17,680 ordinary outputs and 8840 full-range outputs with padded row strides. In a separate sweep, the portable, AVX and AVX2 implementations each matched 65,536 two-block cases and 8192 mixed cases.

The Q8_0 row check has a cost. On ordinary inputs, median paired row times changed by -0.03% to +0.56% across seven shapes. For standalone dot calls, each invocation must check its own input. The 128-element case took 10.91% longer and the 5120-element cases took 0.87-1.68% longer. The row case shares the check across many dots.

### Verification

[CpuKernels.smt2](tests/CpuKernels.smt2) now has 21 pairs. Check 12 covers both Q4_K broadcast addresses and the ends of the 128-byte weight and 16-byte activation loads. Checks 20 and 21 cover the Q8_0 minimum test, signed reconstruction, saturation bounds and exact integer range of the two partial sums. Z3 and Bitwuzla returned the expected witness and no counterexample for all 38 pairs across the four files. Both found counterexamples when I separately changed the Q4_K activation offset, dropped a bit of the Q8_0 low mask and added one partial product twice. Rocq checked the three existing modules without axioms. The [commands](#bit-vector-proofs-with-z3-and-bitwuzla-2026-12-20) include the new count.

- Native Release passed all 80 CTest cases with the Python test environment. The two focused tests also passed in portable, AVX-only and AVX2 without F16C builds. The NUMA tiled test and all 50 CPU `MUL_MAT_ID` cases selected by `n_mats=13` passed. AVX-VNNI, AVX-VNNI-INT8 and AVX-512 were compile checks only.
- Clang AddressSanitizer and UndefinedBehaviorSanitizer passed the tiled test and direct checks of Q2_K, Q4_K and Q8_0, including 24,576 Q2_K results against independent scalar decoding. The full sanitized `test-quantize-fns` stops at a mismatched F32 callback type with halt-on-error enabled. In recovery mode the baseline and the new build reported the same 14 function-type diagnostics, including conversions and dot callbacks. The general callback types remain unchanged.

### Stock llama-bench cross-check

I also ran the unmodified benchmark with the original and updated CPU libraries from `2c96bcc` and `6da8f29`. Each table entry is one process mean over four repetitions in tokens/s. The benchmark uses synthetic token IDs. These checks include variation between independent processes and model loads. The initial Qwen4 run was 8.70% slower, so I repeated both orders, with verbose logging for the repeats.

| Model | Workers | Original | Updated |
| --- | ---: | ---: | ---: |
| Qwen2.5 | 16 | 46.449 | 47.196 |
| Qwen4 initial | 32 | 14.178 | 12.944 |
| Qwen4 original first | 32 | 14.291 | 14.110 |
| Qwen4 updated first | 32 | 14.307 | 15.015 |
| DeepSeek | 16 | 5.109 | 5.279 |
| DeepSeek | 32 | 4.779 | 4.952 |

During the four Qwen4 repeats, the frequency readings for CPUs 4-31 averaged about 1.1 GHz while CPUs 0-3 averaged about 2.6-2.7 GHz. The two versions' timing ranges overlapped. The median of the three process means decreased by 1.27%. The sample is too small to attribute that difference to the kernel.

I repeated the Qwen4 comparison in one process with a fixed 32-token stream, a 32-token context, seed 1 and ten alternating pairs. Each step compared all logits. All 158,924,800 timed values matched the initial warmup. The updated kernels won nine pairs. The medians were 13.5541 and 13.5843 tokens/s, with a paired change of +0.19%. These results support the direct kernel speedup on this host. They give little evidence for a repeatable whole-model speedup.

To repeat, use the same Release binary and set `cpu_dir` to a directory containing each build's `libggml-cpu.so.1` and its target. Set the three model variables to the local GGUF paths, using the first shard for DeepSeek. The CPU library selection determines which kernels run. The build identifier in JSON describes the shared benchmark executable.

```bash
export LD_LIBRARY_PATH="$cpu_dir:$PWD/build/bin"
bench=(numactl --interleave=0,1 build/bin/llama-bench --offline -ngl 0 -o jsonl -p 0 -r 4)
"${bench[@]}" -m "$qwen25" --load-mode none -n 64 -t 16
GGML_CPU_NUMA_EXPERTS=1 "${bench[@]}" -m "$qwen4" --load-mode none --numa distribute -n 32 -t 32
"${bench[@]}" -m "$deepseek" --load-mode mmap --repack 0 -n 16 -t 16,32
```

## Overlapping Q4_K preparation and products (2026-12-20)

**The best general candidate in this experiment decodes two scale records together and prepares one group ahead.** It reduced median time per AVX2 kernel call by 4.28-8.77% across eight shapes. For Qwen2.5 1.5B Q4_K_M, the median paired change in generation rate was +0.61% on one core and -0.27% at 16 threads. The [integration results](#ssse3-bounds-and-default-avx2-pipeline-2026-12-20) cover the default implementation in `b054161` and the separate SSSE3 fix.

### What can overlap

Each [repacked Q4_Kx8 tile](ggml/src/ggml-cpu/repack.h) contains 32 bytes of FP16 factors, 96 bytes of packed scales and minima, and 1,024 bytes of weights. In [the AVX2 loop](ggml/src/ggml-cpu/arch/x86/repack.cpp), one tile contributes 256 input elements to eight output rows. Each of four groups needs 24 bytes of metadata, 256 bytes of weights and 64 activation bytes. Preparing the next group's scale vectors depends only on immutable metadata. It can start before the current products finish.

| Step | Prepare | Consume | Live groups before consumption |
| --- | --- | --- | --- |
| Fill | 0 | - | 0 |
| First products | 1 | 0 | 0, 1 |
| Reuse slot 0 | 2 | 1 | 1, 2 |
| Reuse slot 1 | 3 | 2 | 2, 3 |
| Drain | - | 3 | 3 |

The prototype reads bytes 0-15 and 8-23 of each group into the two lanes of one AVX2 register. The eight overlapping bytes let both 12-byte records fit without a read past byte 95 of the scale array. A second 16-byte load at offset 12 would read four bytes of the weight field in the last group. Two byte shuffles select words, variable shifts extract fields, and masks combine them. The existing scale widening, weight products, accumulation order and final FP32 operations stay intact. The two slots describe live values. The compiler allocates registers and spill space.

In both GCC variants, each group has 16 `vpmaddubsw` instructions. In the paired decoder with immediate use, loads of the four groups started after 0, 16, 32 and 48 such instructions. Preparing one group ahead moved them to 0, 0, 16 and 32. This confirms instruction order in the object file. Neither static inspection nor the timing results measure actual overlap cycles or cache misses.

### Schedule and proof

[BlockPipeline in CpuKernels.v](tests/CpuKernels.v) models a bounded window of `n` items with an arbitrary pure preparation function and an arbitrary deterministic consumer. For distance `d`, fill the first `min(n,d)` items and use `d+1` slots. At step `i`, prepare `i+d` if it is in range, then consume `i`. The slot of `k` is `k mod (d+1)`.

- `distinct_slots` separates every two indices in the live window. With only `d` slots and `0 < d < n`, preparing item `d` can overwrite item 0 before its first read.
- `filled`, `issued` and `ordered` preserve the required window. `same_result` proves equality to a serial left fold, including empty inputs, zero lead, tails and windows longer than the row. The proof never exchanges two consumer calls. `exactly_once` partitions the indices into initial work and unique later launches.
- `guarded_block` bounds the complete block when the caller provides a valid span. `canonical_line` gives one in-range address per intersecting 64-byte line. The proof assumes immutable inputs, a fixed worker range and completed preparation before the first read. Asynchronous workers would also need publication, synchronization and a lifetime guarantee for each slot.

The timing model uses a common time unit. Let `L` be preparation latency, `B` the minimum gap between launches, `C` the consumer's occupancy, `S` the slot count and `I` the interval between consecutive items. Launch item `k` at `k*I`, start consumption at `k*I + phase` and release the slot after `C`. Feasibility requires `I >= max(B,C)`, `phase >= L` and `phase+C <= S*I`.

| Question | Proven result |
| --- | --- |
| How far ahead at a fixed interval? | For whole intervals and `S=d+1`, `phase=d*I`. The least lead at positive `I=max(B,C)` is `ceil(L/I)`. With a fixed positive lead, the least interval is `max(B,C,ceil(L/d))`. |
| How fast with a fixed number of slots? | `optimal_schedule` minimizes the elapsed time in this periodic model. Choose `phase=L` and `I=max(B,C,ceil((L+C)/S))` for `S>0`. Total time is zero for no work, otherwise `L+(n-1)*I+C`. |
| When does double buffering pay? | For independent resources, `B=L`, positive costs and `n>0`, two slots save exactly `(n-1)*min(L,C)` against `n*(L+C)`. A single item saves nothing. |

For example, with `L=15`, `B=7` and `C=8`, an interval of 8 needs a two-item lead. At a one-item lead the consumer would arrive seven units early. These are illustrative values. On one core both stages can compete for load ports, shuffle units and registers. A shared resource needs an interval at least as large as its combined demand. The ideal two-resource saving is conditional. The empirical sweep selects the lead for this kernel.

### Address checks and prefetching

Test `i < n && d < n-i` for unsigned indices before forming `i+d`. The test `i+d < n` alone accepts a wrapped sum for `i=2^64-2`, `n=2^64-1`, `d=2`. Restrict `n` to the current contiguous worker range. Start a new window after a stride gap or a change of expert.

**SSSE3 issue fixed in `5e53cf2`.** In [ggml_vec_dot_q4_0_q8_0](ggml/src/ggml-cpu/arch/x86/quants.c), the old SSSE3 fallback added `sizeof(block_q4_0)` and `sizeof(block_q8_0)` to typed pointers. That advances 18 and 34 blocks respectively, then 36 and 68 at the second hint. With two blocks and `ib=0`, the first addresses are at byte offsets 324 and 1,156 in rows of 36 and 68 bytes. Forming such pointers can exceed a standalone array even if the hint causes no fault. [GCC's prefetch documentation](https://gcc.gnu.org/onlinedocs/gcc/Other-Builtins.html) requires valid address expressions. The [fix and checks](#ssse3-q4_0-fix) remove all four hints and verify the remaining loads.

For a contiguous range starting at `base`, the first valid byte of the line containing `x` is `max(base, floor(x/64)*64)`. Emit the base once, then the aligned starts strictly inside the range. A 1,152-byte tile at offset 32 intersects 19 lines. Its last line also contains the beginning of the next contiguous tile. A fixed sequence of 18 hints at 64-byte offsets misses that last line in isolation. Keep address bounds separate from whether a hint merits its cost.

### Direct CPU timings

I used one AMD EPYC 7D12, GCC 16.2.1, Release `-O3 -march=native`, AVX2, Linux 7.3.8-arch1-1 and one OpenMP thread. CPUs 4 and 20 are on different NUMA nodes. The host exposes 64-byte lines, 32 KiB L1 data, 512 KiB L2 and 16 MiB L3 per four-core group. The reported frequency cap on these cores was 1.1 GHz. Frequency varied during testing, especially on the shortest input. Compare paired changes within a row.

Each condition used a pinned process with weight offsets 0 or 32 from a 64-byte boundary. I called `ggml_gemv_q4_K_8x8_one` through separate local library handles on identical buffers. Both the narrow and the over-16-MiB paths ran. The control was the unchanged kernel at `4487ba5`. Each shape had two warmups and 20 timed rounds per condition. In each pair of rounds the library order reversed, then the starting library rotated. Each measurement averaged `max(3, floor(128000 / tiles))` calls, where `tiles = (n/256)*(nc/8)`.

The first two timing columns give median nanoseconds per tile. The percentages are median within-round changes in elapsed time over 80 pairs per shape. Negative is faster. "Paired" means decoding both metadata records together. The scheduling column compares that same decoder with and without one group of lookahead. The last column comes from a separate sweep against its own unchanged control.

| Input x outputs | Weights | Control ns | Paired ahead ns | Scalar ahead vs control | Paired immediate vs control | Paired ahead vs control | Scheduling only | Prefetch vs control |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 x 8 | 1.125 KiB | 201.51 | 183.26 | -1.35% | -9.76% | -8.77% | +0.86% | -0.31% |
| 512 x 24 | 6.75 KiB | 59.97 | 56.14 | -2.79% | -5.83% | -6.36% | -0.51% | +0.21% |
| 768 x 152 | 64.125 KiB | 58.25 | 54.92 | -2.90% | -4.66% | -5.68% | -1.06% | +1.72% |
| 2048 x 512 | 576 KiB | 59.31 | 56.21 | -3.41% | -4.64% | -4.28% | -1.20% | +4.76% |
| 1536 x 8960 | 7.38 MiB | 60.96 | 56.78 | -2.55% | -4.78% | -6.91% | -2.17% | +4.79% |
| 4096 x 8192 | 18 MiB | 90.14 | 84.07 | -4.56% | -4.31% | -6.45% | -0.67% | -14.19% |
| 4096 x 16384 | 36 MiB | 101.19 | 93.93 | -5.47% | -6.72% | -6.80% | -0.06% | +12.11% |
| 8192 x 16384 | 72 MiB | 98.79 | 92.51 | -4.08% | -4.87% | -6.10% | -1.14% | +17.92% |

**Most of the gain comes from how the scales are decoded.** Scheduling alone saved up to 2.17%, with a 0.86% penalty on the smallest shape. The median of paired ratios can differ from a ratio of column medians. At 72 MiB the combined change saved 7.66% for aligned weights and 2.40% at offset 32. The process loaded five variants. They were the original kernel, scalar preparation in a separate helper with either immediate use or one group of lead, and the same two schedules for paired decoding. An exploratory sweep also tried two and three groups ahead. Neither consistently improved on one.

The prefetch sweep tested distances of one, two or four whole tiles, with two or 18 hints per future tile. The table uses 18 read hints with locality 3 at byte offsets `0,64,...,1088` of tile `b+2`, guarded by `2 < nb-b`. The first two shapes have no eligible hints. On those shapes the difference reflects generated code and run variation. The result at 18 MiB fails to generalize to 36 or 72 MiB. Avoid an unconditional prefetch loop.

The driver seeded `std::mt19937` once per process with 97031 and tested the shapes in table order. It generated random weight bytes, replaced the FP16 factors with finite encodings in `[0x3000,0x3fff]`, and generated signed Q8_K bytes with sums over every 16 entries. Activations used a signed scale in steps of 1/2048. The 50,616 output floats per condition and output padding matched byte for byte. A separate test placed the 24 bytes at each edge of a readable page between inaccessible guard pages. All-zero, all-one, 192 single-set, 192 single-clear and 65,536 random inputs per edge gave 131,844 matches to scalar decoding in both GCC and Clang 23.1.7 with AddressSanitizer and UndefinedBehaviorSanitizer on the Clang build.

### Generation and validation

I swapped only the CPU library under the same `llama-bench` executable, which reports `ff77ca8`. Each comparison used six pairs of separate processes in alternating order, with the normal warmup and three timed generation runs per process. The table gives medians of the process means and median within-pair changes in tokens/s. Positive is faster. Qwen2.5 1.5B Q4_K_M used CPU-only inference and repacking with load mode none. The 16-thread runs interleaved allocations over nodes 0 and 1. The single-thread runs used CPU 4 and memory node 0.

| Variant | Threads | Tokens | Control t/s | Trial t/s | Paired change | Pairs faster |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Scalar one ahead | 16 | 40 | 47.0144 | 46.9447 | -0.28% | 1/6 |
| Paired one ahead | 16 | 40 | 47.1136 | 46.9980 | -0.27% | 2/6 |
| Paired one ahead | 1 | 24 | 11.7347 | 11.7771 | +0.61% | 4/6 |

For the paired decoder the six changes were -1.45%, +1.81%, +2.25%, -0.47%, -0.90% and -0.07% at 16 threads, and +0.56%, +0.70%, +1.13%, -0.23%, -0.10% and +0.67% at one thread. This is weak evidence for a generation improvement on a single core. The original 16-thread comparison showed no benefit. Neither model test isolates the effect of scheduling from the paired decoder.

The experimental CPU library passed `test-tiled-mulmat`, `test-quantize-fns -v` and 50/50 cases of `test-backend-ops test -b CPU -o MUL_MAT_ID -p n_mats=13`. The earlier 80-test Release result applies to the production kernel. No model logits were compared in these timing runs.

At `b3ae74f`, [CpuKernels.smt2](tests/CpuKernels.smt2) added seven witness and counterexample pairs. Z3 4.16.0 and Bitwuzla 0.11.1 returned `sat` then `unsat` on all 28 pairs in this file and 45 across the four files. Both returned `sat` twice on each isolated mutation below. Rocq 9.3.0 compiled and checked the three modules with no axioms. The [proof commands](#bit-vector-proofs-with-z3-and-bitwuzla-2026-12-20) include the updated count.

| Check | Property | Mutation detected |
| --- | --- | --- |
| 22 | 64-bit index guard vs 65-bit sum | Accept distance equal to the remaining length |
| 23 | Last byte within a 32-bit block count at strides 18, 34 and 1,152 | Include the first byte past a Q4_Kx8 tile |
| 24 | Canonical address for each line | Round an unaligned first byte below the base |
| 25 | Four pairs of overlapping loads cover the 96-byte field | Admit group 4 |
| 26 | Every dword in both lanes matches the scalar decoder for arbitrary 192 input bits | Change a byte selector in the lower lane |
| 27 | Four arbitrary payloads retire in order through two slots | Copy the wrong live slot |
| 28 | Event times agree with launch, latency and consumer bounds for 1-3 groups of lead | Allow consumption to finish one interval after the slot is reserved again |

### Sources for the experiment

- [Rau, Iterative Modulo Scheduling (1994), section 3](https://shiftleft.com/mirrors/www.hpl.hp.com/techreports/94/HPL-94-115.pdf#page=24) separates resource and recurrence bounds. The slot constraint and finite timing model above are local derivations.
- [Mowry, Lam and Gupta, Design and Evaluation of a Compiler Algorithm for Prefetching (1992), section 2.3](https://www.cs.cmu.edu/afs/cs/academic/class/15745-s06/web/handouts/mowry-asplos92.pdf#page=5) motivates spacing requests by latency and iteration cost and accounting for instruction overhead.
- [Goto and van de Geijn, Anatomy of High-Performance Matrix Multiplication (2008)](https://www.cs.utexas.edu/~flame/pubs/GotoTOMS_revision.pdf) discusses preparing packed operands for the inner kernel. This experiment keeps the existing on-disk and repacked layouts.
- [Upstream Q4_K prefetch proposal #23793](https://github.com/ggml-org/llama.cpp/pull/23793) also explores explicit hints. The paired scale decoder here targets the branch's single-vector AVX2 routine. All measurements above are local.

<details>
<summary>Reproduce the two-library Qwen2.5 comparison on this host</summary>

Run from the repository root with the existing Release `build/bin/llama-bench` and the local model. The script builds the previous and integrated CPU libraries in a private tmpfs directory. It applies the diff only to an exported source tree. Read `avg_ts` from each JSON result and pair consecutive processes. The ratio is always trial divided by control, including reversed rounds.

```bash
(
set -euo pipefail
test "$(stat -f -c %T /tmp)" = tmpfs
work=$(mktemp -d /tmp/llama-q4-pipeline-XXXXXXXX)
trap 'rm -r -- "$work"' EXIT
export TMPDIR="$work" TEMP="$work" TMP="$work" XDG_CACHE_HOME="$work/cache"
mkdir "$work/src" "$work/control" "$work/ahead"
git archive 8e618b9 | tar -xf - -C "$work/src"
git diff 8e618b9..b054161 -- ggml/src/ggml-cpu/arch/x86/{quants.c,repack.cpp} > "$work/changes.diff"
cmake -S "$work/src" -B "$work/build" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
    -DGGML_NATIVE=ON -DGGML_OPENMP=ON -DGGML_CCACHE=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
for version in control ahead; do
    if test "$version" = ahead; then
        (cd "$work/src" && git apply --no-index "$work/changes.diff")
    fi
    cmake --build "$work/build" --target ggml-cpu -j 6
    cp -L "$work/build/bin/libggml-cpu.so.1" "$work/$version/"
done
model="$HOME/models/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf"
bench=(build/bin/llama-bench -m "$model" -ngl 0 -lm none --repack 1 -p 0 -r 3 -o json)
for placement in one sixteen; do
    for repeat in 1 2 3; do
        for version in control ahead ahead control; do
            export LD_LIBRARY_PATH="$work/$version:$PWD/build/bin"
            echo "$placement $repeat $version"
            if test "$placement" = one; then
                numactl --physcpubind=4 --membind=0 "${bench[@]}" -t 1 -n 24
            else
                numactl --interleave=0,1 "${bench[@]}" -t 16 -n 40
            fi
        done
    done
done
)
```

</details>

## SSSE3 bounds and default AVX2 pipeline (2026-12-20)

### SSSE3 Q4_0 fix

Commit `5e53cf2` removed the four explicit hints from [ggml_vec_dot_q4_0_q8_0](ggml/src/ggml-cpu/arch/x86/quants.c). The paired loop reads blocks `ib` and `ib+1` under `ib+1 < nb`. At most one scalar block remains. The scale loads, SIMD arithmetic and reduction order are unchanged.

To observe invalid hints even when the CPU ignores them, a temporary build recorded the addresses passed to `_mm_prefetch`. The two arrays each had 256 allocated blocks so even the old addresses were inside the backing storage. The observer checked them against the logical row size. For each block count from 0 through 129, both builds returned the exact scalar result. The old loop issued 16,640 hints, including 8,030 outside the logical rows. For two blocks, it requested Q4_0 offsets 324 and 648 and Q8_0 offsets 1,156 and 2,312. The corrected build issued zero hints. A separate Clang ASan and UBSan run with exactly sized arrays passed for block counts 1 through 129.

[Ssse3Row in CpuKernels.v](tests/CpuKernels.v) proves bounds for the 18-byte and 34-byte records, pair advancement and the scalar tail for a valid nonnegative 32-bit element count. [Check 29](tests/CpuKernels.smt2) compares the signed branch, indices and exclusive byte ends against the block sizes. Z3 and Bitwuzla each rejected two deliberate changes, permitting a pair at the final block and moving the second Q8_0 read one byte too far. Across the four suites, each solver returned 46 witness and no-counterexample pairs. Rocq checked all three modules without axioms. The [commands](#bit-vector-proofs-with-z3-and-bitwuzla-2026-12-20) run the current suites.

The following build isolates SSSE3 on x86-64. Confirm that the disassembled dot contains `pmaddubsw` and no prefetch instructions. The [short-row regression](tests/test-quantize-fns.cpp) covers one to five blocks with exact integer dot products. The numerical test alone cannot detect an ignored hint.

```bash
(
set -euo pipefail
test "$(stat -f -c %T /tmp)" = tmpfs
work=$(mktemp -d /tmp/llama-ssse3-XXXXXXXX)
trap 'rm -r -- "$work"' EXIT
export TMPDIR="$work" TEMP="$work" TMP="$work" XDG_CACHE_HOME="$work/cache"
cmake -S . -B "$work/build" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
    -DGGML_NATIVE=OFF -DGGML_CCACHE=OFF -DGGML_SSE42=OFF -DGGML_AVX=OFF -DGGML_AVX2=OFF \
    -DGGML_AVX512=OFF -DGGML_AVX_VNNI=OFF -DGGML_FMA=OFF -DGGML_F16C=OFF -DGGML_BMI2=OFF \
    -DCMAKE_C_FLAGS=-mssse3 -DCMAKE_CXX_FLAGS=-mssse3 -DLLAMA_BUILD_TESTS=ON \
    -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF
cmake --build "$work/build" --target test-quantize-fns test-tiled-mulmat -j 8
ctest --test-dir "$work/build" -R '^(test-quantize-fns|test-tiled-mulmat)$' --output-on-failure
objdump -d --disassemble=ggml_vec_dot_q4_0_q8_0 "$work/build/bin/libggml-cpu.so.1" > "$work/dot"
grep -q pmaddubsw "$work/dot"
if grep -qi prefetch "$work/dot"; then exit 1; fi
)
```

### Integrated pipeline

Commit `b054161` makes the [one-group schedule](#what-can-overlap) the default in [both AVX2 Q4_Kx8 GEMV variants](ggml/src/ggml-cpu/arch/x86/repack.cpp). The existing call-size threshold still selects the activation load width. Normal CPU repacking selects the kernel for eligible tensors. There is no new flag, intermediate heap allocation or model conversion. The explicit future-tile prefetch experiment stays out of the hot loop.

The [repacked matrix test](tests/test-tiled-mulmat.cpp) packs every six-bit scale and minimum once in a single tile and compares all eight outputs against scalar arithmetic. Substituting group 3's metadata for group 2's in a temporary build failed all eight rows. Release passed 80/80 tests. The SSSE3-only and AVX2-without-F16C builds passed both focused tests. The Clang ASan and UBSan tiled test, 48 two-node NUMA cases and 50 CPU `MUL_MAT_ID` cases selected by `n_mats=13` passed.

For each of native GCC, AVX2 without F16C and sanitized Clang, 1,701,792 outputs plus padding matched the old library byte for byte. The check used three input rows, a stride of `nc+16` floats and weight offsets 0 and 32. Besides the eight shapes below it used one input block with 14,563 and 14,564 tiles, the last narrow and first wide cases at the 16 MiB threshold.

### Integrated timing results

These are new runs on the EPYC 7D12 using the [direct timing method](#direct-cpu-timings). The controls were the previous and integrated Release libraries. Each shape ran on CPU 4 at two alignments with two warmups and 12 alternating pairs per alignment. Each change is the median paired time difference in percent. Negative means less time. Values in nanoseconds are medians per 1,152-byte tile.

| Input x outputs | Previous ns | Integrated ns | Combined | Offset 0 | Offset 32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 256 x 8 | 67.25 | 61.39 | -9.02% | -7.20% | -10.07% |
| 512 x 24 | 59.51 | 55.78 | -6.26% | -6.11% | -6.46% |
| 768 x 152 | 58.24 | 54.92 | -5.71% | -5.48% | -5.75% |
| 2048 x 512 | 60.00 | 54.91 | -7.48% | -11.06% | -1.94% |
| 1536 x 8960 | 61.18 | 57.28 | -6.30% | -5.78% | -7.08% |
| 4096 x 8192 | 97.77 | 88.12 | -10.13% | -11.02% | -9.83% |
| 4096 x 16384 | 104.72 | 96.04 | -8.31% | -11.52% | -7.50% |
| 8192 x 16384 | 100.29 | 94.80 | -5.44% | -7.70% | -2.39% |

**The kernel ran faster in isolation. Generation showed mixed results.** Both comparisons used Q4_K_M models, repacking, CPU-only execution, load mode none and interleaved allocations over nodes 0 and 1. Qwen4 35B-A3B used split experts and NUMA distribute. Rates are median tokens/s. Positive changes are faster. Each pair compared the integrated rate to its own control, reversing run order on alternate pairs.

| Model | Threads | Measurement | Steps | Pairs | Previous | Integrated | Paired change | Pairs faster |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5 1.5B | 16 | Separate processes | 40 | 6 | 46.8917 | 46.9014 | +0.22% | 4 |
| Qwen4 35B-A3B | 32 | Separate processes | 32 | 4 | 17.0085 | 15.9273 | -4.63% | 1 |
| Qwen2.5 1.5B | 16 | Same loaded model | 32 | 8 | 46.3097 | 46.1168 | -0.27% | 1 |
| Qwen4 35B-A3B | 32 | Same loaded model | 20 | 8 | 16.3027 | 16.3061 | -0.02% | 3 |

Separate processes used the same `llama-bench` executable with the default warmup, no prompt and three repetitions. The Qwen4 changes were -4.38%, -9.50%, +0.05% and -4.89%. To repeat the Qwen4 comparison with the libraries built above, use two rounds of `control ahead ahead control` with `GGML_CPU_NUMA_EXPERTS=1`, `--numa distribute -t 32 -n 32` and the local Qwen4 GGUF.

A second driver held model weights and context addresses fixed. A temporary wrapper called the actual old or new GEMV function via a function pointer. Warmup counted 263,884 calls per implementation on Qwen2.5 and 760,256 on Qwen4. Timed runs omitted the counter. Each run cleared the context, processed `The capital of France is` with special tokens, then timed greedy generation including logit copies and argmax. Context length was 512 with batch and microbatch 128. Each run matched the baseline's 5,013,888 Qwen2.5 and 5,214,720 Qwen4 FP32 logits, including the final prompt position. Independent launches with the two unmodified libraries also matched all logits and greedy token IDs. The same-model comparison did not reproduce the larger Qwen4 drop seen on separate launches. The sample leaves the cause of that difference unresolved.

## CPU inference data flow and workspace (2026-12-20)

This study starts at `d448de1`, after the rebase onto `f8de657`. [Rocq](tests/InferenceData.v) and [SMT-LIB](tests/InferenceData.smt2) are in `094aae9`. The [graph planner](ggml/src/ggml-cpu/ggml-cpu.c) and [tile allocation](ggml/src/ggml-cpu/tiled/tiled.cpp) changed in `846c621`. The [CPU split KV loop](ggml/src/ggml-cpu/ops.cpp) changed in `6821c30`. The [dense and routed matrix dispatches](ggml/src/ggml-cpu/ggml-cpu.c) gained BF16 destination checks in `5d7a199`. All three changes are automatic, preserve the GGUF format and require no launcher or operating system changes.

### Ownership through a request

```text
GGUF shards -> metadata and vocabulary -> tokens or input embeddings
     |                                            |
     +-> mapped or private rows -> packed rows    v
                        |                    batch -> microbatch
                        |                         |
                        |         reserve state and graph -> bind inputs
                        |                         |
                        +-------------------> layers <---------+
                                                  |            |
                        attention or recurrent update          |
                            dense or routed FFN -> residual ---+
                                                  |
               selected hidden rows -> logits or embeddings -> backend or host
                                                  |
                                  synchronize -> reorder -> sample -> next token
                                                  |
                    keep accepted state, discard suffix or restore checkpoint
                                                  |
                                 release context, then model and backing stores
```

The trace names physical regions and versions. A view borrows its backing region. A version can be written only in a free region, becomes readable on publication and remains live through the last read completion. A copy holds a source lease through destination publication. In-place reuse is represented by finishing the last use, retiring the old version and publishing its successor. `Workspace` is a lease on a reusable buffer. Ending the lease does not free the backend allocation.

| Data and owner | Producer, consumer and lifetime | Relevant code |
| --- | --- | --- |
| File shards, tensor offsets, vocabulary | The loader resolves tensor ranges and storage types. Mapped weights retain file backing. Private reads and repacking produce independent storage. Model-owned weights survive graph resets. | [loader](src/llama-model-loader.cpp), [model](src/llama-model.cpp), [vocabulary](src/llama-vocab.cpp) |
| Requests, tokens and embeddings | The caller supplies tokens or embedding rows. Batch splitting carries sequence IDs, positions and output selections. Graph inputs must stay valid until the last backend read. | [batch](src/llama-batch.cpp), [context](src/llama-context.cpp), [graph](src/llama-graph.cpp) |
| Persistent sequence state | Cache slots track ownership and positions independently of physical row order. Masks, optional row lists and padding determine visibility. Recurrent state advances separately. An accepted prefix can share old cells, while a rejected suffix must become invisible. State snapshots can restore data overwritten in place. | [KV](src/llama-kv-cache.cpp), [recurrent](src/llama-memory-recurrent.cpp), [hybrid](src/llama-memory-hybrid.cpp), [drafts](common/speculative.cpp) |
| Graph and backend buffers | The context reuses a compatible graph or rebuilds it. The scheduler partitions devices, queues transfers and waits for pending input reads. The allocator tracks children, views, output protection, buffer ownership and layout before reusing a parent. | [scheduler](ggml/src/ggml-backend.cpp), [allocator](ggml/src/ggml-alloc.c), [context](src/llama-context.cpp) |
| Layer data | Attention projects Q/K/V, updates cache rows and reads visible state. Other layers update recurrent state. Dense projections use the whole matrix. MoE routes gather active experts and scatter results to original slots. A missing ID contributes zero. Repeated IDs still occupy distinct slots. | [graph construction](src/llama-graph.cpp), [repack](ggml/src/ggml-cpu/repack.cpp), [generic CPU](ggml/src/ggml-cpu/ggml-cpu.c) |
| Scratch, barriers and reduction | The CPU graph takes the maximum requested scratch across nodes and adds a cache line per worker. The backend grows its buffer on demand. A worker cannot consume unpublished data. A barrier publishes split KV partials before reduction. | [backend](ggml/src/ggml-cpu/ggml-cpu.cpp), [plan](ggml/src/ggml-cpu/ggml-cpu.c), [attention](ggml/src/ggml-cpu/ops.cpp) |
| Output and release | Selected rows go to the requested output buffers. Synchronization precedes host consumption and reordering. Sampling can consume backend results or construct CPU candidates. A context owns its state, graph buffers and output storage. Model lifetime includes all dependent contexts. | [context](src/llama-context.cpp), [sampler](src/llama-sampler.cpp), [common sampling](common/sampling.cpp) |

### What the proofs check

`Lifetime.run` is an executable checker for event sequences. `initialized_read`, `pinned`, `untouched` and `no_leak` quantify over arbitrary traces. `session` builds an indexed stack of attention and recurrent layers, each with a dense or expert FFN. It exercises prompt, decode, speculative rollback, replay and release. A slot in the example represents a retained block or one token. Independent streams can use distinct region names. The checked traces include mapped mixed layers, private dense layers and a recurrent-only stack. Negative examples reject an outstanding read at reuse, stale KV history and access before completion.

`Storage` models byte spans, strided views, output rows, causal prefix rollback, cache lines and logical traffic. For a copy of B bytes the payload is B bytes read plus B written. For H query heads, G shared KV heads, N visible rows and K/V row sizes k and v, distinct KV payload is G*N*(k+v). A separate traversal per query head can request H*N*(k+v). Cache hits, strides and masking affect physical traffic. `Scratch` proves a minimal maximum over serialized node requirements, monotonicity under shrinking requests, expert multiplicity bounds, partial-record addressing and unchanged reduction order. It also checks the alternative layout below.

The [solver commands](#bit-vector-proofs-with-z3-and-bitwuzla-2026-12-20) run all five suites. Rocq 9.3.0 checked all four listed modules with no axioms. Z3 4.16.0 and Bitwuzla 0.11.1 each returned 16 new pairs of `sat` then `unsat`, bringing the total to 62 per solver. Each of the 17 new mutations was run in isolation. Both solvers returned `sat` for the witness and for the modified violation query.

| Checks | Subject | Errors detected in order |
| --- | --- | --- |
| 1-3 | Allocation | Ignore forced tiles, let 64 queries use row storage, discard a larger retained capacity |
| 4-6 | Ownership and chunks | Read the first head repeatedly, remove the line gap in the alternative layout, let the reducer read at the end |
| 7-8 | Production head traversal | Include head H, multiply the head by the chunk ID instead of the worker count |
| 9-11 | Files, views and transfer | Allow a wrapped end, ignore live views, accept the wrong version |
| 12-15 | KV, output and traffic | Retain the cut position, shift the output one element, use a 32-byte mask for 64-byte lines, miss the two-head saving |
| 16 | Destination width | Omit the F32 check on dense rows or on expert rows, tested separately |

These are explicit contracts. The lifetime checker consumes an abstract schedule with correctly named regions and completion events. It does not infer a happens-before relation from C++ source. A copy can stand for a logical transfer or derivation that has no separate physical copy on a shared backend. The examples collapse model-specific operations and individual sequences. The proofs assume valid tensor layouts, positive dimensions and representable allocation products. Rocq uses unbounded integers for the general results. The SMT sections state their own widths and bounds. Neither the solver checks nor the trace examples certify an arbitrary binary, floating-point implementation, OS placement, device driver or every model architecture.

### Where CPU time and scratch went

The machine was an AMD EPYC 7D12 with 32 physical cores, two NUMA nodes and native AVX2, GNU 16.2.1, Release, OpenMP, CPU only, flash attention on and polling at 100. A temporary build timed worker zero from immediately before fusion selection through the following barrier, stored elapsed microseconds by first node and flushed the records after the loop. Each record included the op, fused count, tensor shapes, strides, buffer use and view flags. The graph record included node count, worker count, wall time and `cplan.work_size`. The timings include synchronization and are approximate when a barrier is skipped. They rank operations within the original run. The separate timing trials below used libraries without tracing.

The table groups single-query executions by the first attention K tensor's row dimension. This includes padding. The percentage is the median per-graph share of worker-zero time in groups starting with MUL_MAT or MUL_MAT_ID, including the output projection. The MoE column is included in that share. All times are medians in microseconds on the baseline. The last two columns are per-graph requested bytes measured before and after the planner change.

| Model, workers, K rows | Graphs | Graph us | Products | MoE us | Attention us | Before B | After B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5 1.5B Q4_K_M, 16, 256 | 18 | 23976 | 95.4% | 0 | 195.5 | 8399936 | 25600 |
| Qwen2.5, 16, 1280 | 16 | 26225.5 | 88.4% | 0 | 2138 | 8399936 | 125440 |
| Qwen4 35B-A3B Q4_K_M, 32, 256 | 18 | 55321 | 80.8% | 8746 | 122 | 16781696 | 100352 |
| Qwen4, 32, 768 | 16 | 57430.5 | 78.1% | 8706 | 2005 | 16781696 | 100352 |
| Gemma 4 12B QAT Q4_0, 32, 256 | 17 | 111810 | 91.2% | 0 | 564 | 17893376 | 198656 |

**Matrix products dominate these runs.** Streaming one Q6_K output projection on Qwen4 involves 248320 rows of 2048 weights, or 417177600 bytes at 210 bytes per 256 weights. A single token offers little reuse across columns. Batching increases reuse but can increase latency. The trace alone cannot distinguish DRAM saturation from compute, scheduling or cache misses. Standalone greedy sampling also materializes one candidate per vocabulary entry. [PR 30659](https://github.com/ggml-org/llama.cpp/pull/30659) already addresses that separate cost. Upstream work on [GQA reuse](https://github.com/ggml-org/llama.cpp/pull/35128) and [multi-sequence and quantized split KV](https://github.com/ggml-org/llama.cpp/pull/35106) is separate from this branch.

**Workspace.** The tiled matrix path normally requires at least eight input rows. It used to request a 512 KiB slot per worker even for one row. The planner now uses the dispatch threshold and respects the force flag. For routed products the upper bound is the number of ID entries, since one expert may receive every slot. The generic dispatch still checks the actual count. With 16 workers and F16 K/V of width 128, the row path needs 16*(128+2*128+16)*4 = 25600 bytes. With 12 query heads and split KV, adding 16*12*(2+128)*4 gives 125440. Queries at or above 64 rows retain room for the tiled path. Indexed KV rows on Qwen4 bypass split KV even at 768 rows. The Qwen2.5 128-token prompt still requested 9697856 bytes. A prior prompt can leave a larger allocation resident. These reductions apply to requests and decode-only plans, with no promise of equal RSS savings.

**Partial records.** The two scalar fields and 128 F32 values occupy 520 bytes. Adjacent records can share a cache line even when their bytes are disjoint. A trial placing a worker's heads together with a full line gap separated writers onto different lines but made reads strided in the reducer. On the 3-head asymmetric case with 32 workers it cost 9.3% in paired median time. Writing directly to those records also lost 7.0% on that case. Neither layout shipped. The production loop passes the entire head range once to the existing chunk routine. It avoids per-head setup and leaves inactive chunks untouched because the reducer skips them. Chunk order, partial layout, FP operations per head and the publication barrier are unchanged.

**BF16 output.** A single-vector dense AVX2 kernel and the compact expert path wrote F32 into destinations that could be BF16. For 256 contiguous elements this attempts to write 1024 bytes into 512 bytes. `Destination.typed_store` proves that every subrange of a valid row fits under the new dispatch. `float_into_bf16` proves the size mismatch for every positive length. The fast paths now require an F32 destination. The existing generic code converts the result to the requested type at writeback. This avoids an additional temporary buffer. The original build failed all six new cases plus two existing Q4_K expert cases, one with a skipped expert. All eight passed after the change.

### Measuring split KV setup

For H heads and C active chunks, `Storage.batch_setup` accounts for H*C setup calls before and C after. With 12 heads and 16 active chunks that is 192 calls down to 16. The amount of attention arithmetic stays the same. In the table, H/G/DK/DV/N are query heads, KV heads, key width, value width and stored rows. Times are ns per graph. The changes are medians of the five paired ratios. The adjacent time columns are separate medians.

| H/G/DK/DV/N | 16 before | 16 after | Change | 32 before | 32 after | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 12/2/128/128/512 | 67544 | 64786 | -4.1% | 57802 | 55599 | -3.7% |
| 12/2/128/128/1280 | 105084 | 103436 | -1.4% | 96186 | 93977 | -2.1% |
| 12/2/128/128/4096 | 294778 | 292825 | -0.6% | 228879 | 227543 | -1.0% |
| 16/2/256/256/768 | 131079 | 129608 | -1.2% | 143424 | 140718 | -0.9% |
| 32/8/128/128/1024 | 217863 | 211395 | -1.9% | 191823 | 184664 | -3.1% |
| 32/8/128/128/4096 | 500661 | 494057 | -1.3% | 318020 | 316076 | -0.6% |
| 3/1/128/96/513 | 12362 | 12101 | -2.2% | 16896 | 16686 | -1.2% |
| 4/2/64/64/512 | 12338 | 12131 | -1.7% | 16414 | 16164 | -1.8% |
| 12/2/128/128/16384 | 704151 | 702221 | -0.5% | 422242 | 419492 | -0.7% |

The temporary driver loaded the CPU libraries at `d448de1` and `6821c30` in the same process with `RTLD_LOCAL | RTLD_NOW | RTLD_DEEPBIND`. It called each library's `ggml_graph_compute` on the same tensors, scratch and worker pool, alternating the first library across 40 rounds per process. Each round warmed each library once and averaged `max(3, min(80, 400000/(H*N)))` evaluations per library. Each process contributed the 21st sorted sample of 40 for each library. Five processes ran at each thread count, with `OMP_PROC_BIND=true`, `GOMP_CPU_AFFINITY=0-15` and `numactl -C 0-15 -m 0` for 16 workers, or CPUs 0-31 and `-i 0,1` for 32 workers. Tiny differences can be noise.

The graph contained one `ggml_flash_attn_ext` operation. Q was F32 [DK,1,H]. K and V were [D,G,N] permuted by (0,2,1,3), F16 except for the asymmetric F32 case. Q, K and V used consecutive samples from a 32-bit state starting at 1, updated with `s = 1664525*s + 1013904223` and mapped with `(int((s >> 8) & 4095) - 2048)/1024.f`. The F16 mask excluded rows with `i % 13 == 7` or `i >= N-41`. The scale was `1/sqrtf(DK)`, with no bias or soft cap. A separate comparison at 1, 7, 16 and 32 workers verified identical output bytes on all nine shapes against the final code and checked guard bytes on both sides of scratch.

### Model throughput and validation

The same two CPU libraries were measured with one Release `llama-bench` executable. The table shows median tokens/s for prompt processing (pp) and generation (tg). Each process used the default warmup. The first two comparisons ran in before, after, after, before order with three samples each. Fixed placement ran in reverse order with four samples each.

| Workload | Samples per build | pp before | pp after | tg before | tg after |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5, 16 workers | 6 | 294.8525 | 294.7780 | 39.2316 | 39.2168 |
| Qwen4, adaptive binding | 6 | 119.3360 | 115.4275 | 15.0971 | 16.9382 |
| Qwen4, fixed binding during proof checking | 8 | 100.1045 | 99.2236 | 16.0894 | 14.2285 |
| Qwen4, fixed binding on quiet host | 8 | 118.7695 | 117.4570 | 16.9536 | 16.8949 |

**No reliable end-to-end speedup emerged.** Qwen4 with adaptive binding had a slow baseline process. The first fixed trial overlapped a proof job. In the quiet repeat generation ranged from 16.9062 to 16.9877 before and 16.8304 to 16.9849 after. Prompt rates ranged from 115.844 to 119.286 before and 114.579 to 119.332 after. The isolated attention savings affected a small share of the measured graph.

For reproduction set `lib` to each Release CPU library directory and `dense` and `moe` to the Qwen2.5 and Qwen4 GGUF paths. Use the same host and thread placement for each library.

```bash
args=(-ngl 0 -fa on --poll 100 -p 128 -n 48 -d 512 -o jsonl)
LD_LIBRARY_PATH="$lib" numactl -C 0-15 -m 0 build/bin/llama-bench -m "$dense" -t 16 -C 0xffff --cpu-strict 1 "${args[@]}" -r 3
GGML_CPU_NUMA_EXPERTS=1 LD_LIBRARY_PATH="$lib" numactl -i 0,1 build/bin/llama-bench -m "$moe" -t 32 --numa distribute -lm none "${args[@]}" -r 3
GGML_CPU_MOE_AFFINITY=1 GGML_CPU_NUMA_EXPERTS=1 LD_LIBRARY_PATH="$lib" numactl -i 0,1 build/bin/llama-bench -m "$moe" -t 32 --numa distribute -lm none "${args[@]}" -r 4
```

The model check compared `d448de1` with `5d7a199` on all four GGUFs in the graph table. It tokenized the following text with special tokens enabled and a trailing space, then repeated the IDs to 512 positions.

> Compare the memory cost of reading a file and using a mapped array. Describe the data flow from storage to a CPU cache.

The CPU driver used a context of 792 positions, batch and microbatch 512, and the worker counts above. It called `llama_process` with only the final position selected, synchronized, checked the maximum position and finite logits, sampled greedily and decoded the token piece. After the prompt it saved the context with `llama_state_get_data`. After 24 single-token calls it restored with `llama_state_set_data` and repeated the first decode. Replay matched the first step. Across the two builds the sampled IDs and F32 values matched byte for byte, including the prompt and replay.

Release passed 81/81 CTest tests and 6419/6419 CPU flash attention cases. The matrix filters below selected 121 routed and 41 dense cases. They passed in all three modes. The workspace test rejected the original oversized plan. These commands assume the default tiling environment initially.

```bash
OMP_NUM_THREADS=4 ctest --test-dir build -j 6 --output-on-failure
OMP_NUM_THREADS=8 build/bin/test-backend-ops test -b CPU -o FLASH_ATTN_EXT
for mode in default forced disabled; do
    (
        if [ "$mode" = forced ]; then export GGML_CPU_TILED_MM_FORCE=1; fi
        if [ "$mode" = disabled ]; then export GGML_CPU_TILED_MM=0; fi
        build/bin/test-barrier 4 2
        build/bin/test-backend-ops test -b CPU -o MUL_MAT_ID -p 'type_dst=bf16|n_mats=13,|n_mats=8,n_used=(2|4|8),b=0,m=[0-9]+,n=1,'
        build/bin/test-backend-ops test -b CPU -o MUL_MAT -p 'type_dst=bf16|m=(273|16401),|m=19,n=1,k=768,'
    )
done
```

With GCC AddressSanitizer and UndefinedBehaviorSanitizer, `test-barrier` and a separate driver covering the nine attention shapes passed at the tested sizes. A standalone driver used independent, exactly sized BF16 output buffers and zero inputs for all eight matrix cases at 1, 7 and 32 threads. All 24 checks passed with no suppressions. The instrumented backend suite hit an existing UBSan enum diagnostic in [upscale test registration](tests/test-backend-ops/other.cpp) before the selected tests started. With leak checking off and `enum:*/tests/test-backend-ops/other.cpp` suppressed, all eight targeted matrix cases and six new attention cases passed. No suppression is part of the build.

### Sources for the data model

- Williams, Waterman and Patterson, [Roofline](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/Archive/EECS-2008-134.pdf#page=3), relates arithmetic intensity to bandwidth and compute limits. The logical byte counts here require hardware counters to establish actual DRAM traffic.
- Rabe and Staats, [Self-attention Does Not Need O(n^2) Memory](https://arxiv.org/abs/2112.05682), and Dao et al., [FlashAttention](https://arxiv.org/abs/2205.14135), motivate the distinction between row state, tiled scratch and the persistent KV cache. The CPU timing results above are local measurements.
- Shazeer, [Fast Transformer Decoding](https://arxiv.org/abs/1911.02150), motivates counting distinct KV data separately from the work of each query head.
- Kwon et al., [PagedAttention](https://arxiv.org/abs/2309.06180), discusses KV allocation and sharing. The local model represents llama.cpp row ownership and rollback independently of a paging algorithm.
- Linux kernel documentation on [false sharing](https://www.kernel.org/doc/html/latest/kernel-hacking/false-sharing.html) explains why independent writers to adjacent fields can compete for one line. The padded layout was tested and rejected above.

## Qwen4 launch repeat and private activation proof (2026-12-20)

The [earlier launch comparison](#integrated-timing-results) showed a 4.63% loss despite nearly identical results with fixed model addresses. I repeated the eight independent launches on the two-node EPYC 7D12 at `2233690`. The control used only `ggml/src/ggml-cpu/arch/x86/repack.cpp` from the parent of `fcdf365`, recompiled with the same Release flags and relinked with the other CPU objects unchanged. The integrated version used the branch library. The process order was ABBA ABBA, A for control and B for integrated. Select the corresponding directory with `LD_LIBRARY_PATH`.

```bash
GGML_CPU_NUMA_EXPERTS=1 numactl -i 0,1 build/bin/llama-bench -m "$moe" -ngl 0 -lm none -o jsonl -r 3 -t 32 --numa distribute -p 0 -n 32
```

| Pair | Control t/s | Integrated t/s | Change |
| --- | ---: | ---: | ---: |
| 1 | 17.3419 | 17.4158 | +0.43% |
| 2 | 17.3710 | 17.4834 | +0.65% |
| 3 | 17.4595 | 17.3045 | -0.89% |
| 4 | 17.3279 | 17.4302 | +0.59% |

Median process rates were 17.3565 and 17.4230 t/s. The median paired change was +0.51%. The 4.63% loss did not recur. Four pairs cannot identify what slowed the historical launches. Keep the integrated kernel based on the direct timings, identical outputs and two small end-to-end effects on repeat.

The [cp18d experiment](#cp18d-per-thread-src1-conversion-variant---flat-reverted-2026-12-17t161216z) replicated every converted input. A narrower experiment targets a shared, immutable, one-token gate/up input of at most 2,048 values. Each worker converts the same input to eight or fewer Q8_K blocks on its own stack and walks immutable expert IDs. It advances the row schedule once per live slot, including repeated experts, and skips -1. Only worker zero clears skipped destinations. The graph completion barrier remains required.

[LocalProjection](tests/InferenceData.v) proves that walking slots directly gives the same ordered slot and rank sequence as filtering first, that deterministic local and published conversions give the same products, and that one worker's write preserves another worker's storage. The byte bound uses 256 elements and 292 bytes per block. [Checks 17-19](tests/InferenceData.smt2) model the bound, the rank rotation and worker-indexed storage. Z3 and Bitwuzla returned a witness and excluded violations in each case. Both found violations for a 2,335-byte buffer, rotating on a skipped slot and aliasing a peer's row. These models assume distinct stacks, immutable inputs and unique output slots. They cannot establish those C++ conditions or timing.

## Barrier, expert access and Q4_0 controls (2026-12-20)

### Quiet host and conversion

Each cell is the median of two fresh processes, each reporting the mean of three repetitions. I used the Release build from `2233690` on the two-node EPYC with no other inference, compilation or proof jobs during the retained barrier runs. The Qwen4 test order was BAAB, the dense and private-buffer comparisons ABBA. An earlier Qwen4 run overlapped proof jobs and dropped to 113.26 prompt t/s. The independent repeat below excludes that whole first series. Flags were `-ngl 0 -lm none -o jsonl -r 3 -p 512 -n 64 -fa on --poll 100` under `numactl -i 0,1`. Qwen4 used `GGML_CPU_NUMA_EXPERTS=1 -t 32 --numa distribute`. Qwen2.5 used `-t 16 -C 0xffff --cpu-strict 1`. For the first two comparisons, A sets `GGML_CPU_DISABLE_BARRIER_SKIP=1` and B unsets it. This switch affects safe graph boundaries only.

| A and B | A prompt | B prompt | A generation | B generation |
| --- | ---: | ---: | ---: | ---: |
| Qwen4 forced and automatic graph barriers | 127.604 | 127.431 | 17.586 | 17.610 |
| Qwen2.5 forced and automatic graph barriers | 328.762 | 329.033 | 45.496 | 45.400 |
| Qwen4 shared and private gate/up input | 127.948 | 127.443 | 17.632 | 17.629 |

The private version implemented the [one-token conversion](#qwen4-launch-repeat-and-private-activation-proof-2026-12-20) in a temporary build of `repack_expert_pair_q4_K`. It used an aligned local array of eight Q8_K blocks and a direct ID walk per slice. The first generation-only test at 48 tokens moved by -0.25% and +1.00%. At 64 tokens it moved by +0.13% and -0.16%. There is no reason to replicate conversion work across all workers. The branch retains the shared activation and route publication barrier. Other repack barriers publish dense conversions, initialize chunk scheduling, publish prefill routes or synchronize a dense pair. Simply deleting any of them can expose unfinished data. The [earlier race](#cp18c-bug---dropped-mul_mat_id-barrier-raced-src1-restored-2026-12-17t155117z) is a concrete example.

### Isolating expert access

The [active payload correction](#qwen4-bandwidth-correction) gives 2,729,697,280 bytes per token, or 45.9 GB/s at 16.8 t/s and 48.1 GB/s at 17.61 t/s. The early 28.5 GB/s figure undercounted the active weights. I tested three proposed explanations for the remaining variation on the Q4_K gate/up component. This is a controlled CPU experiment, with no DRAM counters.

I ran the real AVX2 `ggml_gemv_q4_K_8x8_one` and spin `ggml_barrier` in a temporary driver. CPUs 0-15 and 16-31 first-touched their local halves under `numactl --localalloc`, with transparent huge pages requested. Each of 40 layers has two matrices, 64 experts per matrix, 256 output rows per half and K=2,048. Eight contiguous experts and eight randomly scattered copies carry the same data. The scattered IDs use the first eight entries after shuffling 8 through 63 for each layer with libstdc++ and `std::mt19937(31)`. Each sweep reads 377,487,360 bytes, writes 327,680 floats and checks every output byte against the reference. Every run includes a final barrier. Extra barriers per layer are zero, one after computation, or one before and one after. Inputs are already converted. Zero is a control with independent layers only.

For each group count `g` in 1, 4 and 8, use this schedule on each side. The [Rocq owner theorem](tests/InferenceData.v) recovers the worker from the row and slot. [SMT check 20](tests/InferenceData.smt2) also checks the fixed-width indices. Replacing the lane remainder by division produces a counterexample.

```cpp
const int group_size = 16 / g;
const int nc = 16 * g;
const int first = tid % group_size * nc;
for (int slot = tid / group_size; slot < 8; slot += g) {
    for (int z = 0; z < 2; ++z) {
        const auto * matrix = weights + ((layer * 2 + z) * 64 + ids[layer][slot]) * 256 * 1152;
        ggml_gemv_q4_K_8x8_one(2048, output[layer][z][slot][side] + first, matrix + first * 1152, row, nc);
    }
}
```

Median milliseconds per sweep over two launches, each with a randomized warmup round and 12 randomized rounds of all 18 cases. The preliminary run during a compilation was discarded.

| Expert order | Rows per call | No layer barrier | Completion only | Before and after |
| --- | ---: | ---: | ---: | ---: |
| Contiguous | 16 | 5.078 | 5.066 | 4.963 |
| Scattered | 16 | 5.122 | 4.929 | 5.031 |
| Contiguous | 64 | 5.209 | 5.170 | 5.255 |
| Scattered | 64 | 5.105 | 5.089 | 5.145 |
| Contiguous | 128 | 5.167 | 5.180 | 5.382 |
| Scattered | 128 | 5.165 | 5.198 | 5.257 |

With two barriers and 16 rows, scattering added 0.068 ms. Increasing the scattered slice to 64 or 128 rows added 0.114 or 0.226 ms. Adding a pre-compute barrier to the scattered 16-row completion case added 0.102 ms across 40 layers. The effects interact. Removing all intermediate synchronization was sometimes slower. These timings do not justify a wider Q4_K split or extrapolation to Q6_K down projections, KV reads or the entire model.

### Q4_0 cache lines

[ExpertWindows.legacy_cycle](tests/InferenceData.v) proves that four of 16 legacy 32-byte payload loads cross a 64-byte line in each group of four 144-byte blocks, for either residue of a 32-byte-aligned base. The legacy layout uses offsets `144*b + 16 + 32*stripe`. The [existing grouped kernel](ggml/src/ggml-cpu/arch/x86/repack.cpp) uses `64 + 128*b + 32*stripe` in the same 576 bytes. Check 21 and [GroupedQ4](tests/CpuKernels.v) exclude line crossings in that case. Moving the grouped payload to byte 48 fails both solvers. Unaligned loads remain valid for the fallback.

I compared the Gemma 4 12B QAT Q4_0 model with projection pairing disabled for Q4_0 on both sides. The legacy build also bypassed the grouped selector in `ggml-cpu/repack.cpp`. Both used the Qwen2.5 CPU flags above with `-p 0 -n 48`. Run order was legacy, grouped, grouped, legacy, grouped, legacy, legacy, grouped. Process rates were 7.548, 7.607, 7.604, 7.616, 7.598, 7.624, 7.624 and 7.630 t/s. Median paired change was -0.04%. This test includes changes in data order and arithmetic layout. It does not isolate a cache miss cost. Keep the existing guarded format and fallback. Padding each 144-byte tile to 192 would add one third to the weight footprint.

[Projection tests](tests/test-tiled-mulmat.cpp) now cover K=96, 128 and 160 for Q4_0 and K=2,048 and 2,304 for routed Q4_K. The tests passed with both Q4_0 variants and the two Qwen4 variants, including `--numa` with 1, 3 and 8 workers. A second driver used `The capital of France is`, context 2,048, batch and microbatch 512, Flash Attention on and 24 greedy steps. All 25 output rows matched byte for byte within each model across variants. Counts were 6,208,000 FP32 logits on Qwen4 (private, shared and skip disabled), 3,798,400 on Qwen2.5 (skip enabled and disabled) and 6,553,600 on Gemma (legacy, grouped and default).

## Why Qwen2.5 speculation changed greedy text (2026-12-20)

I reproduced the fresh-code symptom with Qwen2.5 1.5B Q4_K_M at `2233690`. The earlier notes describe the prompt without preserving its exact text. This reproduction used:

```bash
prompt='Write a C++ function to find the longest repeated substring using a suffix array. Explain its time and space complexity.'
numactl -i 0,1 ./run-fastest.sh qwen2.5 cli -st --reasoning off --temp 0 --seed 123 -n 128 -p "$prompt"
```

I traced the inputs of `llama_process` and copied every output of `llama_get_logits_ith` before sampling in a temporary build. The initial 52-token prompt and first four one-token inputs were identical. At position 56, verification processed tokens 11504, 38449, 1667, 264, 20525, 1334, 13, 81917 and 1181 together. The logits changed on the first row. The next row, at position 57, changed the seventh generated token. I replayed the same prompt and prefix with `llama_batch_ext` and no sampler, requesting every logit row for generation. The following table compares the same two choices at position 57. Future tokens are masked.

| Target rows | Logit 1667 | Logit 304 | Greedy choice |
| --- | ---: | ---: | ---: |
| 1 at a time, 2 or 3 together | 29.897476 | 29.725096 | 1667 |
| 4 or 5 | 29.665653 | 29.626060 | 1667 |
| 8 or 9 | 29.649679 | 29.955513 | 304 |
| 9 with only the repacked Q4_K path forced to GEMV | 30.031437 | 30.014801 | 1667 |
| 9 with only the tiled threshold raised from 8 to 10 | 29.665653 | 29.626060 | 1667 |
| 9 with both controls | 29.897476 | 29.725096 | 1667 |

The two controls applied only below ten rows. The [Q4_K control](ggml/src/ggml-cpu/repack.cpp) used individual row conversions and GEMV together in `forward_mul_mat` and `forward_mul_mat_one_chunk`. Changing only one would interpret the activation bytes incorrectly. The [tiled control](ggml/src/ggml-cpu/tiled/tiled.cpp) changed `ggml_tiled_min_batch`. With both, the first seven output rows matched the serial FP32 bytes. Holding both thread counts at 16, forcing Flash Attention on, and bypassing both llamafile calls for these short batches did not remove the original switch. Different matrix evaluation paths can change the ranking before any sampler runs. This result identifies the two dispatch boundaries for this reproduction. It does not imply a universal logit error bound.

[DraftVerification](tests/InferenceData.v) and checks 22-23 prove the single-request draft bound and an argmax stability condition. A leader stays ahead when the gap exceeds twice the per-logit error. At position 57 the ranking actually reversed. Both solvers detected allowing a third draft token or neglecting one of the two error terms.

For normal use, `./run-fastest.sh qwen2.5-short` limits the n-gram draft to two. With one request and the current token this stays below both matrix thresholds. It preserves prompt batching. In the trace it matched all 19,447,808 FP32 logits from the 128 serial outputs. With `-ub 1` the serial and eight-token draft also matched one another, but changing prompt batching changed the baseline text. Long contexts, different backends, other models or multiple simultaneous requests can still diverge. For serial verification use `--spec-type none`.

The timing runs used uninstrumented executables and the command above, in the order off, two, eight, eight, two, off. The copy prompt was `Copy the following C++ source exactly without any changes:` followed by a newline and the first 40 lines of `common/ngram-map.cpp` at `a270dfd`. Values are the means of two runs. All copy texts matched.

| Draft limit | Fresh prompt t/s | Fresh generation t/s | Copy prompt t/s | Copy generation t/s |
| --- | ---: | ---: | ---: | ---: |
| Off | 323.9 | 43.4 | 357.3 | 41.75 |
| Two | 325.0 | 45.25 | 380.75 | 89.85 |
| Eight | 313.9 | 42.5 | 369.85 | 142.05 |

Keep eight as the existing Qwen2.5 copy preset. The fresh eight-token run followed a different output sequence. These short runs describe this prompt pair only.

## Two and four node expert placement (2026-12-20)

The owner confirmed **NPS2** on the EPYC 7D12 and GIGABYTE MZ32-AR1-00 R50. Linux `7.3.8-arch1-1` exposes nodes 0 and 1, each with 16 cores. CPUs 0-15 and 32-47 are on node 0, the rest on node 1. The [board manual, p. 73](https://download.gigabyte.com/FileList/Manual/server_manual_MZ32-AR1_3001.pdf#page=73) lists NPS4 as a firmware choice. [AMD's SP3 topology specification](https://www.amd.com/content/dam/amd/en/documents/processor-tech-docs/specifications/56338-socket-sp3-platform-numa-topology-family-17h-models-30h-3fh.pdf#page=7) omits this OEM SKU. The [continuation](NPS4_CONTINUATION.md) separates the physical NPS4 test from the virtual checks below.

Use `GGML_CPU_NUMA_EXPERTS=1` and `--numa distribute`. The [launcher](run-fastest.sh) adds the NUMA argument for the standard Qwen4 and GLM worker presets if online and memory nodes agree on 0-1 or 0-3. Custom masks or thread counts override placement. Use `numactl --interleave=all` for the other allocations. Passing only 0 and 1 would exclude two nodes from the interleave after a four-node boot.

The [CPU initialization](ggml/src/ggml-cpu/ggml-cpu.c) probes one page per node and verifies allowed CPUs on every node. The [repacker](ggml/src/ggml-cpu/repack.cpp) stores the node count with the weight layout. Each node gets an equal row range from every eligible Q4_K or Q6_K expert. The entire node span must be page aligned. A single expert slice inside it can share a page with the next slice on that same node. For K=512 and 2,048 Q6_K rows, one quarter is 215,040 bytes or 52.5 pages. Grouping four experts gives a whole 210-page span. The row check still requires a multiple of 16 rows per slice.

With N nodes, thread i starts on node i mod N with local rank floor(i/N). A team smaller than N steps by the team size until every slice has an owner. The [NodeSlices proof](tests/InferenceData.v) covers both team cases, reversible byte indexing, page spans and bounds. [Queries 24-25](tests/InferenceData.smt2) check worker ownership for teams up to 512 and nonwrapping 64-bit spans. Both solvers detected a hardcoded two-way rank and accepting half-page alignment. The layout proofs assume the backend supplies a contiguous valid tensor. Page placement is tested with the kernel.

| Linux test | Result |
| --- | --- |
| Physical NPS2 | 80 routed cases passed. All 6,208,000 prompt and generation logits matched the previous two-node code. |
| Two-node and four-node KVM, eight vCPUs | 80 cases passed per topology, including every page checked by `move_pages`. |
| Four-node KVM, real Qwen4 35B-A3B Q4_K_M | Ordinary and split model loads passed. All 3,228,160 FP32 logits matched. |
| One or three nodes, or CPUs restricted to node 0 | Backend kept default placement. The placement-specific test returned failure as expected. |

I used the host kernel, QEMU with KVM and `-cpu host`, two cores per virtual socket in the four-node guest, one RAM backend per node and a read-only GGUF disk. The small test guest had 4 GiB. The full model guest had 70 GiB, copied the 36,007,915,296-byte GGUF into tmpfs through a 36,007,915,520-byte read-only virtio device (224 trailing bytes from sector rounding) and compared the prompt `The capital of France is` plus 12 greedy steps at eight threads. [test-tiled-mulmat --numa](tests/test-tiled-mulmat.cpp) uses 1, 2, 3, 5 and 8 workers, Q4_K and Q6_K, batches 1 and 9 and four routing patterns. The virtual runs validate mapping and outputs. Only the physical boot can establish a four-node performance result.

### NPS2 control for the next boot

This is the physical control for the [NPS4 continuation](NPS4_CONTINUATION.md). The machine has 32 cores and 64 hardware threads, Linux 7.3.8-arch1-1, `nohz_full=4-31`, NUMA balancing enabled and no reserved 1 GiB pages. The Qwen4 35B-A3B Q4_K_M file is the 36,007,915,296-byte snapshot named in the continuation. The Release executable included the changes in `90fe2cd`. The control and split runs used new processes, `OMP_NUM_THREADS=32`, `numactl --interleave=all`, `-ngl 0 -lm none -t 32 --numa distribute --poll 100 -fa on -p 512 -n 64 -r 3 -o jsonl` and the normal warmup. Each row gives the individual samples and their mean in tokens/s. `GGML_CPU_NUMA_EXPERTS` was 0 or 1. This changes both placement and worker binding.

| Split | Prompt samples | Mean | Generation samples | Mean |
| --- | --- | ---: | --- | ---: |
| 0 | 98.878, 95.023, 98.776 | 97.559 | 15.790, 15.757, 15.733 | 15.760 |
| 1 | 127.216, 127.150, 127.521 | 127.296 | 17.542, 17.608, 17.606 | 17.586 |
| 1 | 127.410, 127.419, 127.282 | 127.371 | 17.739, 17.696, 17.692 | 17.709 |
| 0 | 98.935, 99.471, 99.436 | 99.281 | 15.674, 15.662, 15.548 | 15.628 |

Across the two process means, prompt processing changed from 98.420 to 127.333 t/s (+29.38%). Generation changed from 15.694 to 17.647 (+12.44%). The two paired changes were +30.48% and +28.29% on prompts and +11.58% and +13.31% on generation. These compare an opt-in feature to ordinary distribution on the same build. They do not measure a gain from adding four-node support.

I also varied the number of tokens already in the KV cache using `llama-bench -d`. Split placement was enabled throughout. The 4,096 and zero-depth repeat used the preceding two-node implementation, then the 12,288-depth repeat used the extended implementation. At zero depth the rate of the previous implementation was within 0.3% on prompt processing and 0.7% on generation of the new split mean.

| Existing tokens | Next 512 prompt tokens/s | Next 64 generated tokens/s |
| ---: | ---: | ---: |
| 0 | 127.607 | 17.538 |
| 4,096 | 109.892 | 15.062 |
| 12,288 | 102.182 | 14.497 |

Preliminary trials overlapped solver work and gave 94.67 and 98.19 prompt t/s at the two longer depths. The table uses repeats without competing compute during the measured samples. The cost of reading a longer KV history and changing CPU placement can both move the prompt rate through 99 t/s. A stable displayed rate alone cannot distinguish them. Compare the same request depth, model, phase, concurrency and worker settings. Server averages include other effects such as prompt reuse and the number of accepted draft tokens.


## Review of row callbacks (2026-12-20)

Clang with UBSan stopped in the routed matrix path when the CPU trait called `ggml_cpu_fp32_to_fp32` through a pointer taking `void *` for the output. The implementation takes `float *`. The two function types differ even on targets with the same pointer representation. Four CPU conversion adapters now forward the element count to the typed functions. The internal F32, F16 x F32 and BF16 dot functions take the same input pointer types as the table. The casts now apply to data inside each function.

[RowCallbacks](tests/InferenceData.v) proves bounds for a final short chunk and the byte widths of both operands. Checks 26 and 27 of [InferenceData.smt2](tests/InferenceData.smt2) cover these calculations with a 33-element witness. Both solvers rejected a change that wrote one extra element and another that read the F16 right operand as half precision. These checks cover indexing. The compiler and UBSan check the callback types.

The new [test-quantize-fns](tests/test-quantize-fns.cpp) cases compare each output including untouched padding against the typed function. They use small integers for exact dot products. On NPS2 all 80 routed cases passed with address and undefined behavior sanitizers. The Release build passed all 81 CTest tests. The full sanitized quantization test then found the same kind of mismatch in the separate shared row table, starting at `dequantize_row_f8_e4m3`.

### Shared conversion table

The [shared table](ggml/src/ggml.c) used the same pointer casts for typed conversion functions. Reports covered F16, F8_E4M3, Q2_K and PTQ1_0. Small local C adapters now forward the same pointers and element count. Public signatures, null entries, quantization math and GGUF layouts are unchanged. Replaying the Clang compile commands with `-fsyntax-only -Werror=cast-function-type-strict -Werror=incompatible-function-pointer-types -ferror-limit=0` gave 55 cast diagnostics in `ggml.c` and seven in `ggml-cpu.c` at `2233690`, then zero in either file after both fixes.

The new test calls each populated direction for three blocks and compares it with three single-block calls, including a guard after each row. This also covers Q8_1 with no decoder and four IQ formats with no reference encoder. [PackedRows.extent](tests/InferenceData.v) proves the size identity and byte ranges for any positive block size and width with complete blocks. [Query 28](tests/InferenceData.smt2) checks the three-block test with 64-bit arithmetic, 1-512 bytes per block and power-of-two widths from 1 to 256 elements. Z3 and Bitwuzla both caught a one-block overrun.

The two sanitizer tests below passed on the physical NPS2 host with Clang 23.1.7 and the pthread backend. The native OpenMP Release build passed 81 of 81 CTest tests. The full [proof suite](#bit-vector-proofs-with-z3-and-bitwuzla-2026-12-20) gave 76 witness and violation pairs per solver. Rocq checked all four kernel and memory modules without axioms.

```bash
(
    set -eu
    test "$(stat -fc %T /tmp)" = tmpfs
    tmp=$(mktemp -d /tmp/llama-callbacks-XXXXXXXX)
    export TMPDIR="$tmp" TMP="$tmp" TEMP="$tmp"
    CC=clang CXX=clang++ cmake -S . -B "$tmp/san" -DCMAKE_BUILD_TYPE=Debug -DCMAKE_C_FLAGS_DEBUG="-O1 -g1" -DCMAKE_CXX_FLAGS_DEBUG="-O1 -g1" -DGGML_NATIVE=ON -DGGML_OPENMP=OFF -DGGML_CCACHE=OFF -DGGML_SANITIZE_ADDRESS=ON -DGGML_SANITIZE_UNDEFINED=ON -DLLAMA_SANITIZE_ADDRESS=ON -DLLAMA_SANITIZE_UNDEFINED=ON -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_TESTS=ON
    cmake --build "$tmp/san" --target test-tiled-mulmat test-quantize-fns --parallel 16
    export ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1
    "$tmp/san/bin/test-tiled-mulmat" --numa
    "$tmp/san/bin/test-quantize-fns"
)
```

## Final review and repository status (2026-12-20)

The follow-up starts at `2233690`. The [launch and barrier experiments](#qwen4-launch-repeat-and-private-activation-proof-2026-12-20) are in `2dcde8b` and `efa03ab`. The [short verification preset](#why-qwen25-speculation-changed-greedy-text-2026-12-20) is in `b48f074`. The [NUMA changes](#two-and-four-node-expert-placement-2026-12-20) are in `90fe2cd`, the physical controls in `7563523` and the [reboot checks](NPS4_CONTINUATION.md) in `aa28018`. Review found and fixed two groups of [callback type errors](#review-of-row-callbacks-2026-12-20) in `ff241e9` and `2a0627c`.

### End-to-end checks

I compared the CPU libraries at `2233690` with the updated Release build through `2a0627c`. Each run used a new process with the same model, the native CPU backend, interleaved allocations, 2,048 context positions, batch and microbatch sizes of 512, flash attention and the prompt `The capital of France is` with the model's special tokens. The test recorded the last prompt row and one full vocabulary row after each greedy step. All 84 listed rows matched byte for byte, including 17,953,920 FP32 logits. These checks cover model evaluation without speculative sampling.

| Local preset | Threads | Split experts | Greedy steps | FP32 logits |
| --- | ---: | --- | ---: | ---: |
| `qwen2.5` | 16 | No | 24 | 3,798,400 |
| `qwen4` | 32 | Yes | 24 | 6,208,000 |
| `gemma` | 16 | No | 24 | 6,553,600 |
| `glm` | 32 | Yes | 8 | 1,393,920 |

GLM-5.3 Flash used direct I/O with two shards. The other three used load mode `none`. The two- and four-node tests checked all pages of the synthetic routed weights. A fresh four-node KVM comparison after both callback fixes again matched all 3,228,160 Qwen4 logits with splitting off and on. The physical host remained in NPS2.

- `OMP_NUM_THREADS=4 ctest --test-dir build -j 6 --output-on-failure` passed 81/81 tests. `OMP_NUM_THREADS=4 build/bin/test-backend-ops test -b CPU -o MUL_MAT_ID` passed all 1,838 cases. The native page-policy tests and both Clang sanitizer tests passed.
- The launcher passed Bash syntax checks, dry runs of the listed presets and override checks for explicit NUMA policy, strict affinity, no repacking and custom thread counts. A separate CLI run of `qwen2.5-short` matched all 128 generated tokens of the serial reproduction.
- The [proof commands](#bit-vector-proofs-with-z3-and-bitwuzla-2026-12-20) passed 73 pairs in Z3 and the same 73 in Bitwuzla. Both solvers also detected 12 isolated changes to the retained inference checks 17-28. Rocq 9.3.0 checked the four kernel and memory modules with no axioms.
- Both Bash blocks in the [continuation](NPS4_CONTINUATION.md) passed `bash -n`. Its sample analysis reproduced the two NPS2 process means per setting. The one-token verbose check logged two nodes on this boot. The four-node gate deliberately requires the next physical boot.
- A final split run at `aa28018` used the [same NPS2 settings](#nps2-control-for-the-next-boot) with an empty context. Qwen4 prompt rates were 121.814, 126.088 and 125.468 t/s (mean 124.456). Generation rates were 17.582, 17.617 and 17.614 t/s (mean 17.604). This single process checks the rebuilt binary. Use the paired runs above to compare placement.

### Local branches and builds

- Keep `research/graph-hyperwords` at `1508cd4` as a reference. `git cherry HEAD research/graph-hyperwords` found 28 equivalent patches and no unique ones. The trees under `pocs/hyperwords` match exactly. There is nothing to merge.
- Keep `backup/mz32-devel-before-rebase-d3c4899` for rollback. Of 161 patches, 143 have identical patch IDs on the rebased branch. The other 18 differ. All 161 original subjects from `06e5baa..d3c4899` occur in `f8de657..2233690`. Matching subjects alone cannot establish code equivalence, so the backup stays separate.
- `git check-ignore` confirmed that `build/`, `build-pg/`, `llama-patches/` and the Python caches are ignored. No files in these build or patch directories are tracked. The local loader resolves `libggml`, `libggml-base` and `libggml-cpu` to 1.3.0. It still uses 1.2.0 for `libllama`, `libllama-common` and `libmtmd`. Deleting all 1.2.0 files would break the build. I kept existing artifacts and used tmpfs for temporary builds, checks and benchmark data.

### Related upstream work

The GitHub API reported open work on [sampling candidates](https://github.com/ggml-org/llama.cpp/pull/30659), [GQA reuse](https://github.com/ggml-org/llama.cpp/pull/35128), [multiple sequences and quantized split KV](https://github.com/ggml-org/llama.cpp/pull/35106) and [the signed byte endpoint](https://github.com/ggml-org/llama.cpp/pull/29359) at review time. These remain separate from this branch. The [distributed input conversion proposal](https://github.com/ggml-org/llama.cpp/pull/32946) shares work across threads. The local experiment measured the cost of each worker converting its own copy. The [first](https://github.com/ggml-org/llama.cpp/pull/16000) and [second](https://github.com/ggml-org/llama.cpp/pull/27986) NUMA mirroring proposals replicate weights. This branch splits eligible rows within one copy.

## Physical NPS4 boot with two populated nodes (2026-12-20)

The GIGABYTE MZ32-AR1-00 R50 exposed four CPU nodes on the EPYC 7D12 after the administrator selected NPS4. Linux reported RAM on **nodes 1 and 2 only**. This is a physical boot with four CPU groups and two memory targets. It cannot provide a measurement of a four-way expert split. The kernel changed from `7.3.8-arch1-1` to `7.3.9-arch1-1` between boots, so changes from the [NPS2 control](#nps2-control-for-the-next-boot) include a kernel change.

| Node | Physical core IDs | SMT siblings | Linux MemTotal in KiB | Memory blocks |
| ---: | --- | --- | ---: | ---: |
| 0 | 0-7 | 32-39 | 0 | 0 |
| 1 | 8-15 | 40-47 | 131,875,648 | 65 |
| 2 | 16-23 | 48-55 | 132,088,008 | 65 |
| 3 | 24-31 | 56-63 | 0 | 0 |

`/sys/devices/system/node/{online,has_cpu,has_memory}` returned `0-3`, `0-3` and `1-2`. Both nodes without RAM report zero memory system-wide. The process allowed CPUs 0-63 and memory nodes 1-2, matching the root cpuset. `numactl --interleave=all` selected 1 and 2. Firmware distances were 10 locally and 12 between any two nodes. Automatic NUMA balancing was on, transparent huge pages were set to `always`, the HugeTLB pool was empty and `nohz_full=4-31` was active. The CPU governor was `schedutil`.

The EDAC controller `F17h_M31h` reported four 16 GiB ranks per channel on channels 2, 3, 4 and 5, totalling 256 GiB. See `/sys/devices/system/edac/mc/mc0/rank*/{dimm_location,size}`. This agrees with the earlier [channel inventory](#what-can-be-placed-manually). [AMD's SP3 topology specification, pp. 7-9](https://docs.amd.com/api/khub/documents/ff~B9JMe67aQVtkGY92aQg/content#page=8) describes NPS4 interleaving within each quadrant. The [EPYC 7002 BIOS guide](https://www.amd.com/content/dam/amd/en/documents/epyc-technical-docs/tuning-guides/2019-amd-epyc-7002-tg-bios-workload-56745_0_80.pdf#page=10) gives the channel pairs. These readings are consistent with two populated quadrants. EDAC rank numbers alone cannot identify the installed DIMMs or authorize a slot change.

### Behavior at 81ac5f9

I stopped the four-way test at the topology check. A separate negative test of `test-tiled-mulmat --numa` exited 1 before any placement cases. The opt-in launcher omitted `--numa distribute`. Forcing that option in the one-token Qwen4 preflight also left default placement in effect. The old backend tried to bind a probe page on node 0. No expert split was active.

In four separate control processes I used the [NPS2 workload](#nps2-control-for-the-next-boot), with splitting disabled throughout. The launcher fallback omits `--numa`. The two options were tested in reverse order for the second pair. All rates are tokens/s.

| CPU policy | Prompt samples | Mean | Generation samples | Mean |
| --- | --- | ---: | --- | ---: |
| Distribute | 94.797, 97.398, 97.365 | 96.520 | 15.784, 15.796, 15.992 | 15.857 |
| Launcher fallback | 106.296, 99.865, 105.899 | 104.020 | 14.846, 14.895, 15.145 | 14.962 |
| Launcher fallback | 119.183, 109.552, 113.560 | 114.098 | 15.177, 15.229, 15.155 | 15.187 |
| Distribute | 95.356, 94.425, 97.498 | 95.759 | 15.973, 16.006, 15.921 | 15.967 |

The process means were 96.140 prompt and 15.912 generation t/s with distribution, and 109.059 and 15.075 with the launcher fallback. These are controls for the [split on the two populated nodes](#measured-placement-on-memory-nodes-1-and-2).

### Two memory targets and four CPU groups

[MiddleNodes](tests/InferenceData.v) proves that logical side 0 uses memory node 1 with CPUs from nodes 1 and 0, and side 1 uses memory node 2 with CPUs from nodes 2 and 3. Each pair is in one socket half on this layout. A worker on a CPU-only node still accesses remote RAM. The proof also covers merging unequal allowed CPU lists. After k ranks, the number of entries written is `min(k, local) + min(k, peer)`. Advancing one rank appends exactly the available entries without exceeding the sum of the two lengths. The local list must be nonempty.

[InferenceData queries 29 and 30](tests/InferenceData.smt2) check the inverse mapping for all 32 physical cores on this boot and the prefix bounds for lists totalling at most 512 CPUs. Z3 4.16.0 and Bitwuzla 0.11.1 each returned 78 witness and violation pairs across the five files. Both detected changing the peer index from `3 * side` to `side + 2` and allowing one extra peer at the end of the shorter list. Rocq 9.3.0 checked all four kernel and memory modules without axioms. The cached standard library required the matching OCaml 5.5.0 build of Rocq, extracted from the package cache into tmpfs. The proofs cover the ordering and bounds. Actual CPU masks and physical pages require separate tests.

### Measured placement on memory nodes 1 and 2

In `dc78be2`, the opt-in [launcher](run-fastest.sh) recognizes `online=0-3` with `has_memory=1-2` in addition to the two fully populated layouts. [CPU initialization](ggml/src/ggml-cpu/ggml-cpu.c) checks for an allowed CPU on each memory node and verifies a bound test page on each target. [Repacking](ggml/src/ggml-cpu/repack.cpp) uses two logical slices on this boot. The first is bound to node 1, the second to node 2. Each node stores half the repacked expert rows.

Within each CPU group the scheduler alternates the permitted ranks from the memory node and its CPU-only peer. On this host the first eight workers run on CPUs 8, 16, 0, 24, 9, 17, 1 and 25. At 32 workers this uses CPUs 0-31 once each. During affinity backoff a worker may move within its group. This pairing assumes the host's socket halves. All off-node distances in the firmware table are equal, so it does not establish a lower latency between any two different nodes.

I ran the [continuation procedure](NPS4_CONTINUATION.md) with the native AVX2 OpenMP Release build (GCC 16.2.1), the same 36,007,915,296-byte Qwen4 Q4_K_M snapshot and four fresh processes. The benchmark build reported `6751fbf` plus the uncommitted placement changes. Both modes used 32 threads, interleaved allocations on 1 and 2, private loading, `--numa distribute --poll 100 -fa on`, normal warmup and three repetitions of pp512 and tg64. Setting `GGML_CPU_NUMA_EXPERTS` to 1 enables both worker binding and row placement. The measured change includes both. All rates are tokens/s. Means use the benchmark time measurements before rounding.

| Split | Existing tokens | Prompt samples | Mean | Generation samples | Mean |
| --- | ---: | --- | ---: | --- | ---: |
| 0 | 0 | 94.1666, 95.4302, 98.5395 | 96.045 | 15.8355, 15.7153, 15.7295 | 15.760 |
| 1 | 0 | 125.324, 124.295, 125.444 | 125.021 | 17.3981, 17.3488, 17.3352 | 17.361 |
| 1 | 0 | 125.704, 125.621, 125.349 | 125.558 | 17.4070, 17.3435, 17.3390 | 17.363 |
| 0 | 0 | 99.1144, 96.5662, 99.2979 | 98.326 | 16.0494, 16.1072, 15.9743 | 16.044 |
| 1 | 4,096 | 107.016, 106.808, 106.836 | 106.887 | 15.0556, 15.1372, 15.1663 | 15.120 |
| 1 | 12,288 | 99.2454, 99.3564, 99.1191 | 99.240 | 14.5378, 14.5558, 14.5696 | 14.554 |

The two paired changes were +30.17% and +27.70% for prompts, and +10.16% and +8.22% for generation. The mean of the process rates changed from 97.186 to 125.289 prompt t/s (+28.92%) and from 15.902 to 17.362 generation t/s (+9.18%). A separate unsplit control with `--cpu-mask 0xffffffff --cpu-strict 1` in place of `--numa distribute` reached 127.378 and 123.411 prompt t/s and 15.926 and 15.946 generation t/s. These exploratory runs overlapped some tool setup. Binding alone is a strong prompt baseline. The split runs had higher generation rates.

The split means at zero depth are 1.60% and 1.62% below the earlier NPS2 control. The longer runs used separate processes with `-d 4096` and `-d 12288` on top of the split settings. At 12,288 existing tokens, all three prompt rates were close to 99 t/s with placement active. These are model evaluation rates. Speculative acceptance and prompt reuse also affect server reports. There is no evidence here of a speed advantage from switching the firmware to NPS4 with the present channel population.

### Strict pinning on the 32 physical cores

I repeated the four launches on a quiet host with Release build 485 at `dc78be2`. This time the unsplit runs used `--cpu-mask 0xffffffff --cpu-strict 1` in place of `--numa distribute`. The two split runs retained the preceding settings. Snapshots of `Cpus_allowed_list` for the worker threads in both split processes and the last pinned process showed one thread per physical core on CPUs 0-31. The pinned process used sequential CPU order. The split workers used the paired order above.

| Policy | Prompt samples | Mean | Generation samples | Mean |
| --- | --- | ---: | --- | ---: |
| Pinned | 128.773, 128.485, 128.221 | 128.493 | 15.9163, 15.9114, 15.8644 | 15.897 |
| Split | 123.750, 123.655, 124.191 | 123.865 | 17.2213, 17.2783, 17.2111 | 17.237 |
| Split | 124.729, 124.333, 122.838 | 123.967 | 17.2898, 17.2507, 17.2534 | 17.265 |
| Pinned | 128.180, 127.697, 127.743 | 127.873 | 15.9404, 15.9220, 15.9129 | 15.925 |

Relative to strict pinning, split placement changed prompt rates by -3.60% and -3.06% in the two pairs. The means were 128.183 pinned and 123.916 split (-3.33%). Generation changed by +8.43% and +8.41%, with means of 15.911 pinned and 17.251 split (+8.42%). For Qwen4 on this boot, use the split for generation and consider strict pinning for workloads dominated by prompt processing. The two policies also change worker order, so this comparison cannot isolate the contribution of memory placement alone.

### NPS4 correctness and fallback checks

The [placement test](tests/test-tiled-mulmat.cpp) passed all 80 Q4_K and Q6_K routing cases for each of three CPU masks, `0-63`, `8-23` and `0,8-11,16-19,24-25`. It checked page locations with `move_pages`, worker groups with `getcpu`, allowed CPUs and restoration of the caller's mask. A separate callback checked the exact worker order at 32 and 64 threads and the group assignments at 3, 10 and 16 threads. Hiding the CPUs on either or both memory nodes disabled placement. The page policy test passed. The portable build without AVX2 declined the split.

All 81 Release tests and 1,838 CPU `MUL_MAT_ID` cases passed. A Clang pthread build with AddressSanitizer, leak detection and UndefinedBehaviorSanitizer passed all 80 placement cases. KVM guests with two and four populated nodes each passed all 80 cases. Restricting them to one CPU node disabled the split. Guests with one or three nodes also retained default placement. All five retained launcher presets passed dry runs, including checks that manual CPU and repack options take precedence.

For each model below, the CPU API processed `The capital of France is` with special tokens and greedy decoding, 32 threads, a 2,048-token context, batch and microbatch 512, F16 KV and flash attention. The split build and the saved `81ac5f9` CPU library without splitting both used interleaved allocations and `--numa distribute`. Qwen4 used private loading and GLM used direct I/O. I compared the complete FP32 vocabulary at every step. Before and after generation, I queried every 4 KiB page in the split process's bound regions with `move_pages` and checked it against the policy in `/proc/self/numa_maps`.

| Launcher preset | Steps | Finite logits compared | Bound regions per node | Pages per node in each snapshot |
| --- | ---: | ---: | ---: | ---: |
| `qwen4` | 25 | 6,208,000 | 120 | 2,380,800 |
| `glm` (GLM-5.3 Flash Q4_K) | 9 | 1,393,920 | 126 | 20,901,888 |

All 7,601,920 logits matched byte for byte. Both snapshots for every model had zero misplaced pages. The snapshots cover the bound regions at those two times. They cannot establish continuous residency or the latency of individual memory channels. The [single-turn CLI check](NPS4_CONTINUATION.md) with reasoning and speculation disabled returned `Paris`.

## NPS4 with default kernel scheduling (2026-12-20)

The second physical NPS4 boot kept Linux `7.3.9-arch1-1` on the EPYC 7D12 and GIGABYTE MZ32-AR1-00 R50. Both the running command line and `/etc/kernel/cmdline` omitted `preempt=`, `rcu_nocbs=`, `irqaffinity=`, `kthread_cpus=` and `nohz_full=`. The isolated and tickless CPU lists were empty. The running command line confirms the result of the reboot. The EFI image itself required administrator access. The `schedutil` governor, NUMA balancing, transparent huge pages set to `always` and empty HugeTLB pool matched the previous boot.

The process could use CPUs 0-63 and RAM on nodes 1-2. Nodes 0 and 3 still reported zero memory. The native OpenMP Release build 487 at `7dbf7cd` passed the 80 routed placement cases and a verbose split preflight with the [same Qwen4 snapshot](NPS4_CONTINUATION.md). Both the workspace and `/opt/llama-dev` reported build 487. The benchmark used the workspace binary and libraries.

### Installed memory and interrupt routing

The supplied SMBIOS type 17 inventory reported eight dual-rank 32 GiB registered DDR4 modules. The rated speed was 3200 MT/s and the configured speed was 2933 MT/s. Each module had 64 data bits and 72 total bits. No device serial numbers are included here.

| Firmware channel | Populated slots | Capacity |
|---|---|---:|
| C | C0 and C1 | 64 GiB |
| D | D0 and D1 | 64 GiB |
| G | G0 and G1 | 64 GiB |
| H | H0 and H1 | 64 GiB |

EDAC reported four 16 GiB ranks on each controller channel 2, 3, 4 and 5, totalling 256 GiB. EDAC numbers and board slot letters are different naming schemes. The two inventories agree on capacity and the number of active channels. Four 64-bit channels at 2933 MT/s have a theoretical data rate of 93.856 GB/s. This calculation excludes overhead and does not measure physical traffic. No Data Fabric or memory controller performance counters were exposed under `/sys/bus/event_source/devices` during these tests.

The [board manual, pp. 10-13](https://download.gigabyte.com/FileList/Manual/server_manual_MZ32-AR1_3001.pdf#page=13) lists 16 slots across eight channels. [AMD's EPYC 7002 guide, p. 10](https://www.amd.com/content/dam/amd/en/documents/epyc-technical-docs/tuning-guides/2019-amd-epyc-7002-tg-bios-workload-56745_0_80.pdf#page=10) describes the NPS4 channel pairs. The [7D12 listing](https://ecomputertips.com/database/cpu/epyc-7d12-c2300) describes four channels but is a secondary source. The eight SMBIOS records do not establish that the processor can use the other four channels. Confirm the OEM limit before planning any slot change.

`irqbalance` was inactive. The [default IRQ mask](https://docs.kernel.org/core-api/irq/irq-affinity.html) allowed CPUs 0-63. Of 130 numbered sources in `/proc/interrupts`, the timer allowed all CPUs, 64 NVMe data queues had one target each, and 65 device IRQs used node masks. The 65 were distributed as 31, 16, 9 and 9 on nodes 0 through 3. No active source retained the old `0-3,32-35` mask. A boot with default IRQ routing and an experiment permitting all CPUs on each individual IRQ are distinct controls.

### Worker sweep without boot-time CPU isolation

Each row below represents a fresh `llama-bench` process on the same host, in launch order. Rates are tokens/s. The reported process means use the unrounded timing data. The command used the [model and preflight checks](NPS4_CONTINUATION.md), normal warmup, CPU only, private loading, F16 KV, a 2,048-token batch, a 512-token microbatch, zero existing tokens and no speculation. The initial scheduler run left both CPU and memory placement to Linux. All other runs used `numactl --interleave=all` on memory nodes 1 and 2. A plain invocation set `OMP_NUM_THREADS` equal to `-t` and used these flags.

```bash
GGML_CPU_MOE_AFFINITY=0 GGML_CPU_NUMA_EXPERTS=0 OMP_NUM_THREADS=32 build/bin/llama-bench -m "$model" -ngl 0 -lm none -t 32 --poll 100 -fa on -p 512 -n 64 -r 3 -o jsonl
```

- **Scheduler** left worker masks at 0-63. **Distribute** added `--numa distribute` to spread workers across the four CPU nodes.
- **Pinned** added `--cpu-strict 1 --cpu-mask MASK`. The masks in 16, 28, 32 and 64 worker order were `0x0f0f0f0f`, `0x7f7f7f7f`, `0xffffffff` and `0xffffffffffffffff`. These select the same CPUs as the split when all workers are pinned. The other pinned rows tested `0x00ffff00`, `0xff0000ff` and `0xfffffff0`.
- **Split** used `--numa distribute` with `GGML_CPU_NUMA_EXPERTS=1` and left `GGML_CPU_MOE_AFFINITY` unset for the normal adaptive policy. Eligible expert rows were split between nodes 1 and 2.

I sampled worker affinity through `/proc/PID/task/*/status` every two seconds. The numbered IRQ column sums system-wide interrupt counter changes across all CPUs over each full launch, including loading and warmup. It excludes local timer interrupts and does not attribute any interrupt to inference. The requested and effective device IRQ masks matched between the start and end of each run.


| Run | Workers | Prompt samples | Mean | Generation samples | Mean | Numbered IRQs |
|---|---:|---|---:|---|---:|---:|
| Default memory | 32 | 119.01, 119.634, 119.666 | 119.437 | 10.2646, 10.4798, 10.6609 | 10.468 | 38,744 |
| Scheduler | 32 | 123.12, 123.773, 123.335 | 123.409 | 15.0246, 14.985, 14.9748 | 14.995 | 6,741 |
| Distribute | 32 | 122.155, 122.626, 122.458 | 122.413 | 15.9763, 16.0652, 16.1172 | 16.053 | 3,690 |
| Split | 32 | 122.829, 122.402, 122.896 | 122.709 | 17.1849, 17.1593, 17.1525 | 17.166 | 22,572 |
| Split | 32 | 123.403, 123.109, 123.323 | 123.278 | 17.1225, 17.1265, 17.1613 | 17.137 | 1,243 |
| Distribute | 32 | 121.707, 119.678, 120.828 | 120.738 | 15.9682, 16.0159, 15.9796 | 15.988 | 6,595 |
| Pinned | 32 | 127.098, 126.711, 126.449 | 126.753 | 15.7454, 15.7669, 15.7632 | 15.758 | 5,672 |
| Scheduler | 32 | 125.069, 124.252, 123.816 | 124.379 | 15.0253, 14.9702, 14.986 | 14.994 | 3,213 |
| Pinned | 32 | 126.834, 127.485, 127.554 | 127.291 | 15.8093, 15.781, 15.7908 | 15.794 | 2,962 |
| Scheduler | 16 | 93.0229, 92.6299, 93.0545 | 92.902 | 13.4706, 13.4693, 13.4804 | 13.473 | 4,092 |
| Pinned 8-23 | 16 | 95.0568, 94.8321, 95.0591 | 94.983 | 13.0436, 13.0556, 13.0592 | 13.053 | 3,770 |
| Split | 16 | 93.4536, 93.6053, 93.7208 | 93.593 | 18.014, 17.9799, 18.0236 | 18.006 | 3,841 |
| Pinned | 16 | 96.0249, 95.9154, 95.9234 | 95.955 | 14.2155, 14.2648, 14.2894 | 14.257 | 3,833 |
| Pinned 0-7 and 24-31 | 16 | 95.0495, 94.853, 94.8818 | 94.928 | 13.1949, 13.1918, 13.1839 | 13.190 | 4,231 |
| Scheduler | 28 | 111.966, 112.173, 112.075 | 112.071 | 14.0312, 14.0156, 14.0368 | 14.028 | 5,527 |
| Pinned | 28 | 115.04, 115.009, 115.073 | 115.041 | 14.9781, 14.9376, 14.9656 | 14.960 | 3,106 |
| Split | 28 | 109.189, 109.084, 109.16 | 109.144 | 15.7624, 15.7232, 15.7791 | 15.755 | 3,682 |
| Pinned 4-31 | 28 | 116.555, 116.353, 116.744 | 116.551 | 15.2175, 15.2009, 15.1844 | 15.201 | 3,494 |
| Scheduler | 64 | 121.126, 117.729, 119.323 | 119.393 | 12.5577, 12.6683, 12.6887 | 12.638 | 3,234 |
| Pinned | 64 | 121.002, 122.694, 123.117 | 122.271 | 13.2479, 13.2863, 13.2762 | 13.270 | 5,692 |
| Split | 64 | 109.476, 115.871, 116.018 | 113.788 | 13.1696, 13.2073, 13.2249 | 13.201 | 5,232 |

At 32 workers the two distributed runs averaged **121.575 prompt and 16.020 generation t/s**. The two split runs averaged **122.993 and 17.151 t/s**. The changes were +1.17% for prompts and +7.06% for generation. The generation changes in the two pairs were +6.93% and +7.19%. Against 32 strictly pinned workers (127.022 and 15.776 t/s), the split changed prompt processing by -3.17% and generation by +8.72%. The strictly pinned and distributed controls both disabled automatic expert affinity. The split combines binding and data placement, so this comparison cannot separate their costs.

At 16 workers, using only the two CPU nodes with attached RAM did not improve generation over using only the other two. Interleaving still put data on both memory nodes in either case. Spreading the 16 pinned workers across all four CPU nodes did better than either restricted set. **16 split workers** gave the highest first-pass generation rate, while **32 pinned workers** gave the highest prompt rate. Enabling both hardware threads on each core with 64 workers reduced generation in every matched 32-to-64 comparison. The first-pass rows outside 32 workers are single launches.

On the [previous NPS4 boot](#physical-nps4-boot-with-two-populated-nodes-2026-12-20), the split improved prompt processing by 28.92% and generation by 9.18% against distributed placement. The unrestricted distributed prompt rate rose substantially, shrinking the split advantage. Several kernel arguments and the boot changed together, so this difference cannot be attributed to IRQ placement alone.

### Device IRQ affinity on the same boot

With administrator assistance, the experiment saved all 130 requested IRQ masks and effective CPU lists in tmpfs. For each of 65 device IRQs it requested CPUs `0-63` (A), then `0-3,32-35` (B), then `0-63` again. The middle phase ran twice. The timer, 64 NVMe data queues, global default affinity and all kernel arguments stayed unchanged. Every process used the 32-worker split command above with `GGML_CPU_MOE_AFFINITY=1` to hold binding fixed. Only the routing operations needed root. All benchmark processes ran as the regular user.

| Run | Workers | Prompt samples | Mean | Generation samples | Mean | Numbered IRQs |
|---|---:|---|---:|---|---:|---:|
| All | 32 | 124.463, 124.268, 124.391 | 124.374 | 17.0607, 17.0678, 17.07 | 17.066 | 1,009 |
| Restricted | 32 | 124.573, 124.433, 124.539 | 124.515 | 17.151, 17.1437, 17.1533 | 17.149 | 1,564 |
| Restricted | 32 | 124.444, 124.165, 124.475 | 124.361 | 17.0871, 17.0597, 17.0254 | 17.057 | 1,576 |
| All | 32 | 124.35, 124.353, 124.154 | 124.285 | 17.0503, 17.0587, 17.0746 | 17.061 | 1,813 |

All 65 requests took effect in the requested-mask files. The effective CPU changed on 40 devices. Nine effective targets remained outside the narrower mask and none of those nine fired. Only the USB controller (IRQ 74) fired among the 65 devices, with 996, 1,531, 1,540 and 1,716 interrupts in launch order. Its effective CPU changed from 21 to 3 and back to 21. The other 13, 33, 36 and 97 numbered interrupts came from NVMe. The requested and effective values matched the phase snapshots both before and after each process. After restoration an independent read of all 130 entries matched the original records exactly.

Allowing all CPUs averaged 124.330 prompt and 17.064 generation t/s. Restricting the masks averaged 124.438 and 17.103 t/s (+0.09% and +0.23%). The individual generation differences were +0.49% and -0.02%. These four runs provide no consistent reason to restrict IRQ affinity on this workload. They say little about sustained network or disk traffic.

### Interleaving versus default memory placement

The first unrestricted 32-worker run was much slower than the interleaved scheduler control. Four fresh processes repeated the comparison in reverse order for the second pair. Worker affinity was unrestricted in all four, with both automatic binding and splitting disabled. The two middle runs used `numactl --interleave=all`.

| Run | Workers | Prompt samples | Mean | Generation samples | Mean | Numbered IRQs |
|---|---:|---|---:|---|---:|---:|
| Default memory | 32 | 119.4, 118.999, 119.085 | 119.161 | 10.3486, 10.4143, 10.4504 | 10.404 | 5,436 |
| Interleaved | 32 | 123.684, 123.465, 123.067 | 123.405 | 15.0746, 15.0836, 15.1022 | 15.087 | 3,688 |
| Interleaved | 32 | 123.787, 124.023, 123.431 | 123.747 | 14.9839, 14.9699, 14.9651 | 14.973 | 3,523 |
| Default memory | 32 | 119.739, 119.4, 119.77 | 119.636 | 10.3122, 10.3501, 10.4071 | 10.356 | 5,232 |

Interleaving raised the two-process means from **119.399 to 123.576 prompt t/s (+3.50%)** and **10.380 to 15.030 generation t/s (+44.79%)**. Both pairs improved generation (+45.00% and +44.58%). This is a separate control from the split comparison, which already used interleaving on both sides.

A single read of `/proc/PID/numa_maps` about 16 seconds into each process counted large anonymous mappings with at least 256 anonymous pages and no file backing. The two default-policy snapshots had 4,355,470 and 4,342,462 pages, all on node 2. Interleaving put 50.10% and 50.07% of the sampled pages on node 1 and the rest on node 2. These are partial snapshots during startup. The processes had reached different points in loading, and the counts include allocations other than weights. They show a placement difference on this boot. They cannot measure DRAM traffic or predict how Linux will place another launch.

### Split generation by worker count

A follow-up ran the split on the same weights in ascending and descending order. Each process loaded the model once. Each worker count had a generation-only test with three samples. The second process used `-t 32,28,24,20,16,12,8`. The table takes the mean of the two process rates.

```bash
OMP_NUM_THREADS=32 GGML_CPU_NUMA_EXPERTS=1 numactl --interleave=all \
    build/bin/llama-bench -m "$model" -ngl 0 -lm none -t 8,12,16,20,24,28,32 \
    --numa distribute --poll 100 -fa on -p 0 -n 64 -r 3 -o jsonl
```

| Workers | Ascending samples | Descending samples | Mean t/s |
|---:|---|---|---:|
| 8 | 17.7645, 17.7072, 17.753 | 17.6878, 17.6884, 17.708 | 17.718 |
| 12 | 16.955, 16.9099, 16.8947 | 16.8242, 16.8205, 16.8168 | 16.870 |
| 16 | 18.1101, 18.0558, 18.0837 | 18.2788, 18.2735, 18.2764 | 18.180 |
| 20 | 15.8615, 15.8465, 15.8324 | 15.7472, 15.7453, 15.7437 | 15.796 |
| 24 | 16.0691, 15.9945, 16.0043 | 15.9387, 15.9157, 15.9197 | 15.974 |
| 28 | 15.8363, 15.7754, 15.7309 | 15.7695, 15.7532, 15.7375 | 15.767 |
| 32 | 17.1203, 17.068, 17.0827 | 17.1826, 17.1612, 17.1546 | 17.128 |

**16 workers led both orders**, averaging 18.180 t/s, 6.14% above 32 workers. Eight workers averaged 17.718 t/s. These are empty-context generation results for one request. The earlier prompt sweep favored 32 workers. For a combined launch, keep 32 batch workers and try 16 generation workers. Passing custom thread counts suppresses the launcher's automatic NUMA flag, so supply `--numa distribute` explicitly.

```bash
GGML_CPU_NUMA_EXPERTS=1 numactl --interleave=all \
    ./run-fastest.sh qwen4 cli --load-mode none --poll 100 -fa on --numa distribute -t 16 -tb 32 \
    --reasoning off --temp 0 -n 16 -st --verbose -p "What is the capital of France? Give only the city name."
```

The smoke test reported 16 generation workers, 32 batch workers and a split across nodes 1-2. It answered `Paris`. The log confirmed `ngram-map-k` was active with no drafts on this short input. The two-token response is a functional check only. The rates above come from `llama-bench` without speculation.

### Original master, rebased upstream and branch on the same host

I built `06e5baa` (original master) and `f8de657` (rebased upstream) from local detached checkouts on tmpfs. The tested branch binary was build 487 at `7dbf7cd`. All three used GNU 16.2.1, Release, shared libraries, native x86-64 AVX2, OpenMP, CPU repacking and no BLAS. The ggml CPU C and C++ flags and definitions matched. Each process loaded its own revision's libraries. The three revisions used the same `tools/llama-bench` source.

I used the following commands in each reference checkout with a private build directory. The run order was original, upstream, branch, branch, upstream, original. Each launch used the same Qwen4 snapshot with its original weights, zero existing tokens, the default warmup, F16 KV and no speculation. Strict affinity and memory interleaving were common to all revisions. Branch-specific expert placement and automatic worker binding were disabled.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_OPENMP=ON \
    -DGGML_CPU_REPACK=ON -DGGML_BLAS=OFF -DGGML_CCACHE=OFF -DBUILD_SHARED_LIBS=ON \
    -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=OFF
cmake --build build --parallel 16 --target llama-bench
OMP_NUM_THREADS=32 GGML_CPU_MOE_AFFINITY=0 GGML_CPU_NUMA_EXPERTS=0 numactl --interleave=all \
    build/bin/llama-bench -m "$model" -ngl 0 -lm none -t 32 --cpu-mask 0xffffffff --cpu-strict 1 \
    --poll 100 -fa on -p 512 -n 64 -r 3 -o jsonl
```

| Run | Workers | Prompt samples | Mean | Generation samples | Mean | Numbered IRQs |
|---|---:|---|---:|---|---:|---:|
| Original | 32 | 112.709, 112.358, 112.476 | 112.514 | 15.2475, 15.2439, 15.2244 | 15.239 | 3,323 |
| Upstream | 32 | 113.019, 113.049, 112.583 | 112.884 | 15.1694, 15.1922, 15.1553 | 15.172 | 3,256 |
| Branch | 32 | 127.708, 127.53, 127.185 | 127.474 | 15.741, 15.7528, 15.7548 | 15.750 | 3,396 |
| Branch | 32 | 127.908, 127.391, 127.553 | 127.617 | 15.7519, 15.6975, 15.7451 | 15.731 | 4,612 |
| Upstream | 32 | 112.659, 112.149, 112.447 | 112.418 | 15.093, 15.0281, 15.0907 | 15.071 | 4,369 |
| Original | 32 | 112.487, 110.719, 112.251 | 111.819 | 15.1983, 15.1395, 15.1869 | 15.175 | 3,730 |

| Revision | Prompt t/s | Generation t/s | Branch change, prompt | Branch change, generation |
|---|---:|---:|---:|---:|
| Original `06e5baa` | 112.166 | 15.207 | +13.71% | +3.51% |
| Upstream `f8de657` | 112.651 | 15.121 | +13.22% | +4.09% |
| Branch `7dbf7cd` | 127.546 | 15.741 | - | - |

The generation improvements for the two pairs were +3.35% and +3.67% over original master, and +3.81% and +4.39% over rebased upstream. The prompt improvements for the same pairs were +13.30% and +14.13%, and +12.93% and +13.52%. Every sampled 32-worker mask matched CPUs 0-31. Device IRQ masks matched before and after each run. These figures compare a single model and configuration. They do not measure other models, long contexts, speculation or an additional benefit from expert splitting.

## Lossless hyperwords on EPYC

On 2026-12-21 the Qwen2.5 1.5B Q4_K_M test ran on a 32-core EPYC 7D12 with NPS4 and memory in nodes 1 and 2. The Release build used GCC 16.2.1, native AVX2, CPU only, one server slot and a private Unix socket. The control was the previous `mz32-devel` at `0f9e2e8`. The updated build used the same target kernels. Speculation stayed opt-in.

| Method | HTTP time for 24 calls | Replies matching serial IDs | Draft tokens accepted / proposed |
|---|---:|---:|---:|
| Serial | 33.532 s | 24/24 | - |
| Previous hyperword | 23.422 s | 24/24 | 552/578 |
| Packed hyperword | 21.806 s | 24/24 | 552/578 |
| N-gram map, four-token key | 21.230 s | 16/24 | 576/726 |

The packed run took 35.0% less wall time than serial. The two hyperword rounds took 10.839 and 10.967 seconds with the new implementation, and 12.610 and 10.812 seconds with the previous implementation. These timings do not establish a repeatable gain over the previous drafter at model scale. The n-gram differences were on the prose and arithmetic prompts. Batched target decisions can differ from serial execution. The verification theorem assumes identical decisions for the same accepted prefix.

Use `llama-server -m "$model" --offline --host "$socket" -np 1 -ngl 0 -c 2048 -t 16 -tb 28 --spec-type hyperword --spec-draft-n-max 8` with the original model and a socket on tmpfs. For the controls use `--spec-type none` or `--spec-type ngram-map-k --spec-ngram-map-k-size-n 4 --spec-ngram-map-k-size-m 8 --spec-ngram-map-k-min-hits 1`. After a six-token warmup, POST each prompt twice to `/completion`, first with `cache_prompt=false` and then with `true`. Set `temperature=0`, `seed=42`, `n_predict=48`, `ignore_eos=true` and `return_tokens=true`. Repeat in reverse prompt order. Sum the request times, excluding startup. Compare all returned IDs against the corresponding serial request.

```python
prompts = [
    "Continue this pattern: " + "red fox, blue moon, " * 12,
    "def squared(x):\n    return x * x\n\ndef cubed(x):\n    return x * x * x\n\ndef fourth(x):",
    "The most important difference between a lake and an ocean is",
    "A librarian counted seven books, lent three and received four. The final count is",
    "Copy exactly.\n" + "The CPU reads data in units of cache lines. A cache miss can stall the processor.\n" * 16 + "The CPU reads data in",
    "1. apples\n2. pears\n3. oranges\n" * 46 + "1. apples\n2.",
]
```

With a 256-position unified cache, four slots, eight threads, context shifting disabled and four simultaneous copies of `"A " * 16`, the server paused one slot after 64 tokens and replayed it. Each of the four 70-token replies matched the previous build. [The codec](common/hyperword.cpp) compresses the host replay buffer while paused. Prompt processing and KV storage still use ordinary token positions.

| Alphabet size | 32-bit words for 512 tokens | Old draft, us | New draft, us |
|---:|---:|---:|---:|
| 1 | 32 | 59.764 | 3.620 |
| 2 | 118 | 61.499 | 3.171 |
| 7 | 255 | 61.526 | 2.808 |
| 64 | 485 | 64.023 | 2.077 |
| 4096 | 512 | 64.243 | 1.984 |

These are medians of three process means on CPU 10. Start one `std::mt19937` at seed 173 per process. For each alphabet in order, fill one 512-ID vector with `rng() % alphabet`. Pack once, check expansion, then time 12,000 calls to `common_speculative_draft` with budget eight, cycling the sampled token through the vector. The word counts exclude vector metadata and temporary scan storage. The former ordered map allocated nodes during each call. The fixed table uses full key comparisons and the final slice is copied from the committed prompt. Compression takes place on preemption and the single-slot timing does not measure a gain from reducing replay storage.

### Proof and implementation checks

[Hyperword.v](tests/Hyperword.v) proves that each terminal join can be represented by one backward reference, even if its source overlaps the destination. The replay theorem reconstructs the original prompt in order. The [native test](tests/test-hyperword.cpp) emitted the same 2,048 equations as the previous build. Rocq checked all equations, 2,044 binary prompt and token combinations plus four clipped cases. The new [bit-vector suite](tests/Hyperword.smt2) passed seven witness and counterexample pairs in both Z3 and Bitwuzla. Both solvers also exposed one deliberately broken variant per pair. See the [build and proof commands](docs/speculative.md#checking-the-hyperword-implementation).

Run the following from the root with Z3 on PATH and the Bitwuzla Python binding installed. The checks reject unknown results, missing answers and extra output. The formulas model the documented arithmetic and ordering assumptions. They do not prove the compiled backend, the OS scheduler, or the generated text.

```python
from pathlib import Path
import subprocess
import sys

files = sorted(Path("tests").glob("*.smt2")) + sorted(Path("pocs/smt-siblings").glob("*.smt2"))
parse = "import bitwuzla as bw,sys; bw.Parser(bw.TermManager(),bw.Options()).parse(sys.argv[1])"
for cmd in (["z3"], [sys.executable, "-c", parse]):
    total = 0
    for path in files:
        count = path.read_text().count("(check-sat)")
        result = subprocess.run([*cmd, path], capture_output=True, text=True, check=True)
        if not count or count % 2 or result.stderr.strip() or result.stdout.split() != ["sat", "unsat"] * (count // 2):
            raise RuntimeError((path, result.stdout, result.stderr))
        total += count // 2
    print(cmd[0], total)
```

## Qwen4 hyperwords over long continuations

**At `46af100` the drafter used only the last 512 committed tokens.** Its phrases could still become longer if the recent text became more repetitive. Earlier text outside that window could not change the proposed word for an identical suffix and sampled token. See the [subsequent dictionary and streaming changes](#persistent-hyperword-dictionaries-on-qwen4).

| Workload | Output IDs | Serial t/s | N-gram t/s | Hyperword t/s | N-gram accepted / proposed | Hyperword accepted / proposed |
|---|---:|---:|---:|---:|---:|---:|
| Numbered unit tests | 3,072 | 15.53 | 19.12 | 20.36 | 1,506 / 2,352 | 1,564 / 2,091 |
| Six-token cycle | 1,536 | 16.14 | 49.77 | 47.93 | 1,361 / 1,361 | 1,355 / 1,355 |
| Story continuation | 1,536 | 16.14 | 15.28 | 16.83 | 160 / 611 | 290 / 492 |

With an eight-token draft budget, both methods matched every serial ID on the code and cycle runs. Hyperword generated code 31.1% faster than serial and 6.5% faster than the launcher's n-gram method. N-gram led on the cycle. These observations cover one run per configuration. The story first differed from serial at output position 84 for n-gram and 165 for hyperword, counting from one. Those rates describe different continuations. The target verifies drafts in batches, and floating-point differences between batch shapes can change greedy decisions.

### Composition during generation

I replayed each output prefix in a copy of the scanner that records join width in tokens and nesting depth. I checked the selected phrase against the built drafter before budget clipping. Mean width averages the widest join over all prefixes with a following token, including positions skipped by batched generation. The accepted and proposed counts come from the server.

| Generated code IDs | Serial t/s | Hyperword t/s | Accepted / proposed | Mean widest join |
|---|---:|---:|---:|---:|
| 1-512 | 16.53 | 20.97 | 251 / 364 | 8.84 |
| 513-1,024 | 16.06 | 20.93 | 261 / 352 | 10.03 |
| 1,025-1,536 | 15.57 | 20.54 | 262 / 344 | 10.03 |
| 1,537-2,048 | 15.12 | 19.89 | 263 / 346 | 10.03 |
| 2,049-2,560 | 15.03 | 19.89 | 262 / 344 | 10.03 |
| 2,561-3,072 | 14.99 | 20.03 | 265 / 341 | 10.03 |

Code acceptance rose from 69.0% to 77.7%. After the first 512 tokens, the widest join averaged about 10 tokens and nine nested joins. The graph reached 11 tokens, but the longest word selected at an actual draft step was seven. None of the 775 nonempty drafts hit the eight-token cap. The entire code request took 152.03 s with hyperword versus 198.97 s for serial, including prompt evaluation and streaming.

The average widest join in the prose run rose from 3.39 to 4.01 to 7.87 tokens across the three intervals as the text began repeating dialogue. The corresponding acceptance counts were 10/50, 27/110 and 253/332. The first 164 output IDs matched serial, at 16.85 vs 16.81 t/s over that common prefix. The later output differed. A gain in this last interval does not establish a general prose speedup.

### When the draft cap matters

On the six-token cycle the full window consistently yielded a 13-token word. All proposals matched the target and all three calls produced the same 1,536 IDs as serial. Raising the draft cap let the verifier process a longer word per target pass. Changing the cap also changes which positions start a draft. The last column counts selected words longer than the cap before clipping.

| `--spec-draft-n-max` | First 512 t/s | Middle 512 t/s | Last 512 t/s | Overall t/s | Words above cap / nonempty drafts |
|---|---:|---:|---:|---:|---:|
| 3 (default) | 37.80 | 36.62 | 35.50 | 36.61 | 382 / 384 |
| 8 | 48.12 | 49.15 | 46.58 | 47.93 | 148 / 179 |
| 16 | 53.65 | 64.59 | 61.39 | 59.51 | 0 / 132 |

This shows why speed can rise as the first window fills. A cap of 16 helped exact repetition. Neither code nor prose selected a word above eight in the stock runs.

### What survives a longer history

The [drafter](common/hyperword.cpp) rescans at most the last 512 committed IDs and uses the sampled ID to find a continuation. A wider phrase can form as repeated pairs fill this window. The next step starts with a fresh pair table. Waiting longer, increasing `-c`, and serving unrelated requests do not train a persistent dictionary. The prompt packer separately encodes non-overlapping blocks of at most 512 IDs for paused requests. This saves host replay storage. Active KV positions stay unchanged.

I replayed three 65,536-token sequences with the Qwen4 tokenizer. At every index from 512 to 65,535 I called the built `common_hyperword_prompt::draft` twice, using the full prefix and its last 512 tokens, the same sampled token at that index, and a budget of 512. All 195,072 comparisons matched, including empty proposals. I also ran `assign(prefix, true)`, counted `words()` and verified `expand() == prefix` at each power of two from 64 to 65,536. All 33 round trips passed.

| Replay input | Packed entries at 64 | At 512 | At 8,192 | At 65,536 | Longest final reference at 65,536 |
|---|---:|---:|---:|---:|---:|
| Six-token cycle | 25 | 76 | 1,216 | 9,728 (14.84%) | 13 |
| Numbered unit tests | 45 | 187 | 2,980 | 23,613 (36.03%) | 11 |
| C++ source | 40 | 344 | 6,041 | 48,689 (74.29%) | 10 |

Each packed entry occupies four bytes, the same as a token ID. Percentages exclude allocator overhead. The cycle produced 70 backward references in its first 512 tokens and 8,960 across 128 blocks. The longest reference stayed at 13 tokens. On the C++ sample, the packed fraction increased from 67.19% at 512 tokens to 74.29% at 65,536. Later blocks contained less local repetition.

To reproduce the inputs, tokenize without special tokens or special parsing, then keep the first 65,536 IDs. For the cycle, repeat the six IDs of `" red fox, blue moon,"`. For the unit tests, concatenate the [unit test loop body](#reproducing-the-qwen4-runs) for `range(2300)` without the introductory comment or import. For C++ use `common/speculative.cpp`, `tools/server/server-context.cpp`, `common/arg.cpp` and `src/llama-context.cpp` at `46af100`, in that order, adding one newline after each file.

### Testing a longer history

I changed only the draft history and scanner capacity in a temporary build on tmpfs. For this comparison, template the internal `scan` on a history limit with 512 as the default. Allocate twice that many pair slots and one stack entry per possible token. In `common_hyperword_prompt::draft`, take at most 4,096 committed IDs and call `scan<4096>`. Keep the paused-prompt codec at 512, the output budget at eight, and all other objects and server options unchanged. Both libraries passed `test-hyperword` with the generated dense model. There is no runtime switch for the wider history in this revision.

With 4,096 tokens of draft history and an eight-token cap, **code generation reached 21.90 t/s**. This was 7.5% above the current hyperword build, with all 3,072 output IDs identical. The first 512 tokens ran at 20.97 t/s in both builds. Wider history produced longer useful drafts later. The gain needs repeated testing across workloads before changing the default.

| Code metric | 512-token history | 4,096-token history |
|---|---:|---:|
| Unclipped selected length, mean / maximum | 2.70 / 7 | 4.63 / 12 |
| Nonempty drafts | 775 | 614 |
| Accepted / proposed | 1,564 / 2,091 | 1,899 / 2,737 |
| Accepted share of proposed tokens | 74.80% | 69.38% |
| Accepted share of all output tokens | 50.91% | 61.82% |
| Total request time | 152.03 s | 141.52 s |

A lower acceptance rate can accompany higher throughput. Here the longer history allowed the target to accept 335 more tokens in fewer nonempty drafts.

The wider prose run produced 15.33 t/s and accepted 183/534 draft tokens. It diverged from serial at position 165 and from the 512-token build at position 543. The stream counted 1,536 tokens but returned only 1,402 IDs. In 134 events a space followed by U+1F60A took two IDs (`25677, 232`). The [partial response path](tools/server/server-context.cpp) waits for complete UTF-8 and then reports only the last ID. Repeating the request with `stream=false` returned all 1,536 IDs at 15.31 t/s, with identical text, draft totals and matching IDs at every emitted position. Use the non-streaming response for full ID comparisons if the stream skips positions.

The fixed traces isolate changes to the available words. For the six-token cycle, the widest join rose from 13 to 37 tokens. In both cases an eight-token budget matched 58,225 of the next 65,527 IDs in replay. For the C++ trace, the mean widest join rose from 4.47 to 7.44 tokens. The matched share of the trace rose from 11.28% to 18.99%, while the share of proposed tokens that matched fell from 32.57% to 27.67%. More candidates also mean more opportunities for rejection.

For replay, reserve the first eight IDs as the prompt. Start with one generated ID, clip each word to the budget and remaining length minus one, and compare it with the next recorded IDs. Advance by the matching prefix length plus one, and by one more on partial rejection to account for the Qwen4 checkpoint replay. The [server](tools/server/server-context.cpp) reuses the accepted prefix and target correction and samples an additional token when it restores a checkpoint. This rule reproduced the actual draft and acceptance counters in the hyperword runs. Only the live server runs measure inference speed.

### Reproducing the Qwen4 runs

On 2026-12-21 I used the Qwen4 35B-A3B Q4_K_M weights from OpenUncensored snapshot `81a0b3d826fcfb27cdc3a04ee91df94218a451d7` on an EPYC 7D12, NPS4, Linux 7.3.9-arch1-1. The native CPU Release build was `46af100`, GCC 16.2.1. All modes ran on the same host, one server at a time. Each process got a private socket on tmpfs, one 16-token warmup, and one measured request per listed workload. Each request started with zero cached tokens. Other work, including replay analysis on one CPU, could affect small timing differences.

```bash
OMP_NUM_THREADS=32 GGML_CPU_NUMA_EXPERTS=1 numactl --interleave=1,2 \
    build/bin/llama-server -m "$model" --offline --host "$socket" -np 1 -ngl 0 --no-mmproj \
    -c 8192 -t 32 -tb 32 --numa distribute --load-mode none --spec-type "$mode" \
    --spec-draft-n-max "$cap" --spec-ngram-map-k-size-n 4 --spec-ngram-map-k-size-m 8 --spec-ngram-map-k-min-hits 1
```

Use these literal prompts and lengths. Warm up with `Write the first ten integer squares starting at zero:`. POST each prompt to `/tokenize` with `add_special=true` and `parse_special=true`, then send its IDs as `prompt` to `/completion`. Set `n_predict` as shown, `temperature=0`, `seed=42`, `ignore_eos=true`, `cache_prompt=false`, `stream=true`, `return_tokens=true` and `timings_per_token=true`. These are fixed-length raw continuations. The model can start repeating itself.

```python
code = '# Python unit tests for an unsigned 16-bit binary codec. One test for every integer from 0 through 1023.\nimport struct\n\n'
for i in range(3):
    code += f'def test_value_{i}():\n    assert struct.unpack("<H", struct.pack("<H", {i}))[0] == {i}\n\n'
code += 'def test_value_3():\n'
cycle = 'Continue the pattern exactly, without changing any words.\n' + 'red fox, blue moon, ' * 8
prose = 'Chapter 1: The first crossing\n\nThe night I met the cartographer, I found him sitting alone on the pier, sketching an island no one had ever seen. He turned the map toward me.\n\n"Tell me what you see," he said.\n\n'
cases = [(code, 3072), (cycle, 1536), (prose, 1536)]
```

Use the server's final `predicted_per_second` for generation speed. For each 512-token interval, divide the change in `predicted_n` by the change in `predicted_ms` in seconds. Exclude the first token from the first interval because the prompt pass produces it. Attribute accepted drafts to the interval in which the verifier reports them. A batch can cross an interval boundary. Compare the concatenated output IDs, excluding the empty end event.

The order was `hyperword` (code, cycle, prose), `none` (prose, code, cycle), then `ngram-map-k` (cycle, prose, code) with a cap of eight. Repeat the cycle with `hyperword` at 16 then 3, then use the temporary longer history for code and prose at eight. The n-gram method takes its eight-token length from the map's value size. The launcher normally uses 2,048 context positions. The tests used 8,192 to avoid shifting the context.

## Persistent hyperword dictionaries on Qwen4

The [incremental drafter](common/hyperword.cpp) keeps a stack, pair table and index of the longest phrase after each two-token context. An exact comparison checks the retained IDs at each call. If the prefix matches, only appended tokens require new joins. An eviction, rollback or edit within retained history triggers a rebuild. The ordinary append path still reads the retained prefix. This is a bounded linear comparison, followed by incremental work.

Each active slot allocates its own tables on first use. On this x86-64 build the arrays take about 192 KiB at 4,096 tokens and 1.5 MiB at 32,768 tokens, excluding allocator and container overhead. Each token needs four bytes for the ID and eight bytes for the stack. Each of the two tables has the next power of two at or above twice the history length in slots. The pair table uses ten bytes per slot and the context index uses eight. The [runtime flags](docs/speculative.md#experimental-graph-words-hyperword) leave the 512-token replay codec and target KV positions unchanged.

### Draft length and throughput

I repeated the [Qwen4 setup and prompts](#reproducing-the-qwen4-runs) on 2026-12-21 with `--spec-type hyperword --spec-hyperword-history 4096`. The two code and story runs used `--spec-draft-n-max 8`, first with adaptation enabled and then with `--no-spec-hyperword-adaptive` in a fresh server. Each request started with zero cached tokens. Timings are one measurement per case on the same EPYC host.

| Workload | Policy | Accepted / proposed | Acceptance | Generation t/s | Request s |
|---|---|---:|---:|---:|---:|
| Code, 3,072 IDs | Fixed | 1,899 / 2,737 | 69.38% | 21.85 | 141.76 |
| Code, 3,072 IDs | Adaptive | 1,885 / 2,348 | 80.28% | 23.45 | 132.19 |
| Story, 1,536 IDs | Fixed | 183 / 534 | 34.27% | 15.27 | 101.17 |
| Story, 1,536 IDs | Adaptive | 248 / 443 | 55.98% | 16.53 | 93.50 |

Both code runs matched the earlier serial IDs exactly. Adaptive drafting proposed 389 fewer IDs and accepted 14 fewer, with a 7.3% higher generation rate. The fixed result was close to the earlier 21.90 t/s with a fresh 4,096-token scan. Code and story requests fit entirely in the new history. Both story runs first differed from serial at token 165, and from each other at token 313. Their timings describe different continuations.

An earlier experiment adjusted one limit for the entire sequence. On the same code IDs it accepted 1,624 / 2,334 proposals at 19.18 t/s. A miss could shorten drafts for unrelated phrases. The implemented controller tracks each two-token context separately and checks the committed IDs because checkpoint replay can include a correction in the callback count.

On the six-token cycle with a ceiling of 16, adaptive drafting accepted all 1,413 proposals and matched all 1,536 serial IDs. Generation took 25.92 s including prefill and ran at 60.80 t/s during decoding.

I also ran `-np 2 -c 16384` at that ceiling. Slot 0 generated 5,120 IDs and accepted all 4,783 proposals across history evictions. Slot 1 used the same instruction with `green sea, gold leaf, ` repeated 12 times. Its 256 IDs and 220 accepted proposals matched a standalone request and a repeat on slot 0 after reuse. The long output differed from the single-slot output at the first sampled token. It began with `10.` (three IDs), followed by 5,117 IDs of the expected cycle. The same prefix appeared with concurrent requests and `--spec-type none` in two 48-token checks. The prompt run alone on the two-slot server matched the original start with either mode. The difference occurred before drafting and depended on how requests were batched.

### Dictionary cost and reuse

I replayed the same three 65,536-ID traces from the [long continuation study](#qwen4-hyperwords-over-long-continuations). I pinned a single C++ driver to CPU 10 and compiled with GCC, `-O3 -march=native`. For each prefix length from 1 through 65,535, I passed the next recorded ID as the sampled token with a budget of eight. I compared the earlier 4,096-token scanner on the same aligned suffix with the persistent dictionary on the full prefix, with adaptation disabled. To keep the reference suffix aligned, erase its first 512 IDs each time it exceeds 4,096. Record each result length and all proposed IDs. Time the entire loop, excluding file I/O. Both paths include empty results.

| Trace | Fresh scan, us per prefix | Incremental, us per prefix | Proposed IDs |
|---|---:|---:|---:|
| C++ source | 43.322 | 0.489 | 94,645 |
| Six-token cycle | 36.644 | 0.478 | 523,637 |
| Numbered unit tests | 51.060 | 0.500 | 380,326 |

These are medians of three runs of the drafter alone. Model inference dominates end-to-end time. All 196,605 results matched byte for byte, including a separate incremental replay under AddressSanitizer and UndefinedBehaviorSanitizer. The [native tests](tests/test-hyperword.cpp) additionally check edits, short histories, rollback, acceptance feedback, slot reuse and clipping. Z3 and Bitwuzla each passed 86 example and counterexample pairs across the six solver files, including 11 for hyperwords. Rocq checked the [resumption and shared-stack proofs](tests/Hyperword.v) and 2,048 generated equations without axioms.

### Warming the dictionary from the prompt

The server calls `common_speculative_begin` after prefill and on resumption. It now seeds the hyperword dictionary before the first sample, including tokens restored from the prompt cache. A new request clears acceptance feedback. The first draft validates the retained IDs and uses the prepared index. Callers can still draft without an explicit warmup.

On the same Qwen4 server with a ceiling of eight and `--log-verbosity 5`, I extended the 60-token cycle prompt with the serial continuation to 4,097 IDs. I requested one token, then repeated the prompt with `cache_prompt=true` for 129 tokens. The server reused 4,093 KV positions and evaluated four tokens. Both warmups retained 3,585 IDs after the first 512-token eviction. The first sampled ID matched, the first draft had eight IDs and all 113 proposals were accepted. I then appended those 129 output IDs and requested 64 more. The server reused 4,225 KV positions, evaluated one token, retained 3,714 of 4,226 IDs and accepted all 56 proposals. A subsequent unrelated code request matched the first 512 IDs of the earlier adaptive run.

On CPU 10 I compared the first draft with and without explicit warmup over 2,000 windows from each of the three traces. For window `i` starting at `(79 * i) % (65536 - 4096)`, use 4,096 IDs and the following sampled ID. Alternate the order of the two modes and use a fresh dictionary per mode and window. The ceiling was eight. All 6,000 proposals matched, including empty results. Median times in microseconds exclude model inference.

| Trace | First draft without warmup | Warmup | First draft after warmup | Warmup on the same IDs again |
|---|---:|---:|---:|---:|
| C++ source | 96.26 | 96.38 | 0.44 | 5.96 |
| Six-token cycle | 81.47 | 83.31 | 0.44 | 5.99 |
| Numbered unit tests | 93.26 | 93.58 | 0.44 | 5.96 |

Warmup moves dictionary construction into prompt handling. These measurements show a shorter first draft and similar total setup work. They do not establish an end-to-end speedup from warmup alone.

### Streaming token IDs

The fixed story run reproduced the earlier text and all 1,536 IDs from the non-streaming response. The old stream delivered 1,402 IDs. The [streaming fix](tools/server/server-context.cpp) returned both IDs `[25677, 232]` in all 134 events that encoded a space followed by U+1F60A. Concatenate the ID arrays through the final event.

The [completion regression](tools/server/tests/unit/test_completion.py) forces a multi-token character and a limit inside it. In a separate Qwen4 check I forced ASCII, U+1F60A, U+20AC and U+00E9 with a grammar. Both settings of `return_tokens` gave matching streamed and non-streamed IDs at limits of 2, 3, 7, 24 and 40. When a limit cut a character, the stream withheld unfinished text and returned pending IDs in the final event. The non-streaming JSON represented the incomplete bytes as U+FFFD. The completed text matched exactly.

## CPU mask and sampling review, 2026-12-21

On the EPYC 7D12, `-t 8 -tb 8 -C 0xf0f00 --cpu-strict 1 --numa distribute` reproduced a placement problem during n-gram verification. Specifying the batch thread count discarded the default mask. Even when the pool had a mask, automatic NUMA placement could overwrite it. The [parser](common/common.cpp) now resolves masks and strict placement independently of the thread count. The [CPU backend](ggml/src/ggml-cpu/ggml-cpu.c) honors explicit worker masks across single-worker and parallel graphs.

In separate CPU-only server runs with Qwen4 35B-A3B and Qwen2.5 1.5B Q4_K_M, workers used CPUs 8-11 and 16-19 without a separate batch mask. Qwen4 used `GGML_CPU_NUMA_EXPERTS=1` on memory nodes 1 and 2. With `ngram-map-k`, key and draft lengths of 4, minimum hits 1, temperature 0.55, min-p 0.05 and seed 77, both accepted 18 of 18 drafts on a repeated counting prompt. Qwen4 returned the same 24 token IDs as the run with `-Cb 0xf0f00 --cpu-strict-batch 1`. This checks placement and output on a short prompt. It does not measure throughput.

Z3 and Bitwuzla each passed 93 witness and counterexample pairs. Both detected eight isolated changes to the formulas, covering batch inheritance, NUMA mask precedence, reading an unfilled expert CPU list, threshold overflow, hit-count saturation, min-p with zero minimum, a skipped prefetch suffix and the sign of the BF16 accumulator's initial zero. The [floating-point check](tests/Bf16Accumulator.smt2) starts at the final AVX lane and excludes NaN payloads and exception flags.

For the prefetch fallback, two successive calls each requested five disjoint single-page ranges. In 24 Linux syscall traces, injected short byte counts, interrupted or unavailable batch calls and failed individual hints exercised range order, subsequent batching and warning counts. A short count alone leaves batching enabled for the next call. Even if an individual hint fails, later ranges still receive a hint.

The Release build passed 81 of 81 CTests. The OpenMP and pthread builds each passed the strict and shared CPU mask checks plus 80 routing cases in `test-tiled-mulmat --numa`. The AVX BF16 dot product matched scalar sums for 140 lengths using unaligned, exactly representable inputs.

## Hyperword vocabulary selection, 2026-12-21

### What the dictionary should learn

The target vocabulary stays fixed. A hyperword is a proposal made of ordinary committed IDs, verified at ordinary target positions. The [original scanner](common/hyperword.cpp) interns repeated adjacent pairs of stack entries. A pair of words can become another word. The prompt codec needs exact replay. The drafter needs a prefix likely to survive verification. A phrase boundary useful for compression may fall inside a predictable continuation. Conversely, a long phrase observed after a common pair can run into a changing number or identifier.

The following results informed the experiment.

| Source | Design consequence |
|---|---|
| Nevill-Manning and Witten, [Identifying Hierarchical Structure in Sequences](https://arxiv.org/abs/cs/9709102) | Recursive reuse of repeated phrases motivates keeping the ordered joins. The local scanner does not enforce the full SEQUITUR grammar constraints. |
| He et al., [REST](https://aclanthology.org/2024.naacl-long.88/) | Retrieve spans of existing tokens for speculation. Restrict retrieval here to the current slot's committed history. |
| Hu et al., [SAM Decoding](https://aclanthology.org/2025.acl-long.595/) | A longer matching suffix distinguishes uses of a frequent token pair. Test bounded lookback without building a suffix automaton. |
| Oliaro et al., [SuffixDecoding](https://arxiv.org/abs/2411.04975) | Evidence for different continuations can guide draft selection. Here the verifier accepts a single linear draft, so compare two recorded continuations instead of building a branching verification tree. |
| Huang, Guo and Wang, [SpecDec++](https://arxiv.org/abs/2405.19715) | Rejection risk matters when choosing length. Keep per-context feedback and clip before disagreement. The published threshold model does not establish optimality on this CPU. |
| Leviathan, Kalman and Matias, [Fast Inference from Transformers via Speculative Decoding](https://proceedings.mlr.press/v202/leviathan23a.html) | Keep target verification in charge of output. This experiment uses the existing token-match verifier. It introduces no new sampling distribution. |

### Choice and proof

An occurrence becomes eligible when it has a full continuation of K committed tokens, where K is the configured maximum draft length, clamped to 512. Save its start at the head of the chain for its preceding pair. Visit the eight newest starts. Rank by the length of the common left suffix, including the sampled ID, up to 32 IDs. Break ties in favor of the newer start. If fewer than two starts qualify, or the two winning K-token ranges overlap, keep the original longest joined word. Otherwise propose only the prefix on which they agree. A mismatch on the first token leaves this drafter silent. The existing per-context adaptive limit and the remaining request budget still apply.

For two observed continuations A and B and an effective budget k, let L be the length of their longest common prefix. Every prefix shared by both has length at most L. The first min(k, L) tokens of A attain that bound. This is the longest draft supported in full by both selected examples under that budget. There is no assumption that the next continuation must be either A or B. Disjoint spans prevent counting overlapping data twice but do not imply statistical independence.

For a proposed sequence d of length k and future tokens Y, the expected accepted count is the sum over j from 1 to k of Pr[Y starts with the first j tokens of d]. This follows by writing the accepted length as a sum of prefix-match indicators. Longer proposals can increase that sum and still slow generation when verification or checkpoint replay is expensive. The experiments count accepted IDs and partial or fully rejected drafts separately and measure server time directly.

[The Rocq specification](tests/Hyperword.v) proves that the agreed prefix is bounded, occurs at the start of both sources, and contains any competing shared prefix within budget. The existing verifier theorem assumes identical target decisions for the same accepted prefix. [The bit-vector checks](tests/HyperwordVocab.smt2) cover position encoding, both lookup directions, prefix extension, table capacity, eligibility, ranking, feedback storage and the disjointness test. These are models of the rules. The [native tests](tests/test-hyperword.cpp) compare the C++ implementation with a separate scan and sort after appends, rollbacks, edits, warmups and evictions.

I checked the selection rules with Z3 and Bitwuzla before implementing each new rule. In the final [eight suites](#bit-vector-proofs-with-z3-and-bitwuzla-2026-12-20), both solvers passed all 102 witness and counterexample pairs. Each solver found a counterexample for precisely the changed property in nine temporary copies of the vocabulary suite. The changes shifted an encoded start, shifted the query, read past a continuation, kept a mismatch, increased the key count, advanced the eligible start by one, swapped second place, reversed the skip bit and rejected adjacent spans.

[Rocq](docs/speculative.md#checking-the-hyperword-implementation) checked 2057 generated examples and the specification without axioms. The Release build passed 81 of 81 tests. In a separate Clang build with AddressSanitizer and UndefinedBehaviorSanitizer, all three repetitions of each of the six traces matched the original disjoint experiment in proposal hashes and counts. The integrated library passed the same comparison.

### Vocabulary ablation

The independent Python experiment is in `pocs/hyperwords/vocabulary.py` at local commit `f3d5fb8` on `poc-branch`. Check out that branch and run `python3 pocs/hyperwords/vocabulary.py < traces.jsonl`. Inputs are JSON lines with `name`, `prompt` and `output` fields, with the latter two containing token ID arrays. Replay uses the original [Qwen4 prompts and serial continuations](#reproducing-the-qwen4-runs) and [three long traces](#qwen4-hyperwords-over-long-continuations), 4096 retained tokens and a ceiling of eight. Each draft can see only the committed prefix and a sampled token. Advance by one plus the matched count, plus a further step on partial rejection for the Qwen4 checkpoint path. All 36 sets of counts agreed between the Python and C++ experiments.

Each cell gives accepted IDs / proposed IDs / drafts with one or more rejected IDs. C++ and numbered tests use 65536 recorded IDs each with eight reserved as the prompt. The code and story traces use 3072 and 1536 generated IDs respectively. The story is the original serial continuation, which can differ from a fresh run with speculation.

| Policy | Generated code | Story | C++ source | Numbered tests |
|---|---:|---:|---:|---:|
| Widest joined phrase | 1885/2348/229 | 362/613/133 | 12084/35911/9516 | 41806/63363/7597 |
| Longest left match of at least four IDs | 1437/1723/164 | 478/858/66 | 14243/47801/5582 | 34880/46311/4053 |
| Agreement of two most recent sources | 2132/2188/56 | 427/508/37 | 13411/24553/4013 | 48143/50338/2160 |
| Agreement of two best left matches | 2131/2143/12 | 468/559/35 | 13958/24289/3699 | 47826/48885/1027 |
| Agreement with joined fallback when sparse | 2124/2323/44 | 498/639/57 | 15414/28111/4718 | 47823/49060/1059 |
| Joined fallback when sparse or overlapping | 2125/2338/49 | 494/641/61 | 15315/28809/4959 | 47785/49275/1106 |

The longest-match rule alone produced 47801 proposals on C++ source, of which only 14243 matched. Agreement alone minimized code rejections but discarded useful words in sparse contexts. The unrestricted hybrid treated nearby overlapping views of a repeated run as separate examples and lost the learned word at a transition. Requiring disjoint spans restored the original learned word in the run-boundary tests. On the 65536-ID periodic trace both the original and disjoint policies accepted all 58225 proposals. On the 1536-ID generated cycle they accepted all 1355 and 1354 proposals respectively.

The compact version adds one 16-bit link per retained token. The context record stays eight bytes on x86-64 by using 15 bits for the limit and one for the skip flag. The default arrays grow from 192 to 200 KiB per slot. At 32768 tokens they grow from 1536 to 1600 KiB. This excludes allocator overhead. The ranking visits at most eight starts and checks at most 30 extra IDs per start, then checks at most K IDs for agreement. Hash probes, retained-prefix comparison and periodic rebuilding remain separate costs. The last two still depend on history size.

The number of occurrences mattered more than the maximum suffix length on these traces. In the disjoint Python policy, reducing the occurrence deque from eight entries to four raised partial or full rejections on numbered tests from 1106 to 2318 despite accepting 94 more IDs. C++ source lost 215 accepted IDs. Reducing the maximum suffix match from 32 to 16 or eight with the full deque left five traces unchanged. On C++ source the accepted counts were 15315, 15314 and 15313 respectively. Eight sources and a 32-ID bound are tested limits, with no claim of optimality.

I also timed just the C++ replay loop on logical CPU 10. It included warmup, lookup, feedback, comparing and hashing proposals and appending committed IDs. In five A-B-B-A rounds, each process replayed a trace three times. Discarding the first iteration left 20 times per version per trace. Median nanoseconds per output ID rose from 82.3 to 90.0 for code, 82.5 to 109.8 for prose, 34.0 to 56.5 for the short cycle, 367.7 to 493.0 for C++ source, 256.5 to 291.0 for numbered tests and 192.9 to 239.6 for the long cycle. These costs include no model inference. The new selection adds CPU work, especially on repetitive inputs, and needs to save enough target work to pay for it.

### Matched CPU measurements

A used the adaptive hyperword source from `e023062`. B used the disjoint policy in `e5b5a7f`. Both versions used the same CMake Release flags and the same remaining objects. B came directly from the build. For A, only the hyperword object was replaced before relinking. An early prototype explicitly used C++17 while the Release compiler default was GNU C++20. The results below use GNU C++20 throughout. These comparisons isolate draft selection. Both servers loaded the same weights and used private sockets on tmpfs. For each model the harness waited until other llama processes used less than 0.05 of one core and the whole host used less than one core over three seconds before launch. The harness checked the loaded library paths, warmed each server with one 16-token completion and sent one request at a time. Each measured request had zero cached tokens. Early timings collected while a second service could have been active were discarded. During the reruns the other llama processes remained resident. The harness sampled their user and system ticks from `/proc` around every completion.

The host was an AMD EPYC 7D12 with NPS4, Linux 7.3.9-arch1-1, native AVX2 Release build and GCC 16.2.1. Use the Qwen4 35B-A3B Q4_K_M weights from the [previous run](#reproducing-the-qwen4-runs) and Qwen2.5-1.5B-Instruct-Q4_K_M from the launcher. For each model start A and B using the corresponding build and socket. Run the models separately.

```bash
args=(--offline --no-mmproj --no-ui --threads-http 2 --host "$socket" -c 4096 -np 1 -ngl 0 --no-warmup
      --spec-type hyperword --spec-hyperword-history 4096 --spec-draft-n-max 8)
# Qwen4
OMP_NUM_THREADS=32 GGML_CPU_NUMA_EXPERTS=1 nice -n 12 numactl --interleave=1,2 \
    "$server" -m "$model" "${args[@]}" -t 32 -tb 32 --numa distribute --load-mode none
# Qwen2.5
OMP_NUM_THREADS=16 nice -n 12 numactl --interleave=1,2 \
    "$server" -m "$model" "${args[@]}" -t 16 -tb 28
```

Use the [same warmup, code, cycle and prose prompts](#reproducing-the-qwen4-runs) and tokenization. JSON was a separate prompt outside the replay experiment.

```python
records = 'Complete the following list, increasing the numeric ID by one per record.\n[\n'
records += ''.join('  {"item": ' + str(i) + ', "status": "ready", "active": true, "unit": "ms"},\n' for i in range(7))
records += '  {"item": 7,'
cases = [(code, 512), (records, 320), (cycle, 192), (prose, 192)]
```

Send each ID array to `/completion` with `temperature=0`, `seed=42`, `return_tokens=true`, `stream=false`, `ignore_eos=true`, `cache_prompt=false` and the indicated `n_predict`. For Qwen4 run A then B for each short case, then B then A in reverse case order. For Qwen2.5 swap A and B in that schedule. For long Qwen4 code, start fresh servers and run one pair A then B. Allow 250 ms before each request. Rates use `predicted_per_second`. The time column includes prompt evaluation and measures the entire completion request. Each short case gave the same acceptance counts in both repeats of a given version. Changes use unrounded mean rates.

| Model, workload, generated IDs | A t/s | B t/s | Mean t/s | Change | Mean seconds | Accepted/proposed |
|---|---:|---:|---:|---:|---:|---:|
| Qwen4 code 512 | 21.89, 21.92 | 28.78, 28.88 | 21.91 to 28.83 | +31.61% | 24.54 to 18.95 | 250/336 to 334/386 |
| Qwen4 JSON 320 | 27.36, 27.35 | 36.58, 36.53 | 27.35 to 36.55 | +33.65% | 13.46 to 10.52 | 198/226 to 243/245 |
| Qwen4 cycle 192 | 46.21, 46.18 | 45.91, 45.82 | 46.19 to 45.87 | -0.71% | 4.79 to 4.82 | 160/160 to 159/159 |
| Qwen4 prose 192 | 16.88, 16.88 | 16.77, 16.78 | 16.88 to 16.77 | -0.63% | 11.94 to 12.01 | 2/2 to 2/2 |
| Qwen2.5 code 512 | 77.66, 77.86 | 95.56, 96.14 | 77.76 to 95.85 | +23.26% | 6.89 to 5.64 | 259/353 to 329/395 |
| Qwen2.5 JSON 320 | 97.80, 97.88 | 119.65, 120.35 | 97.84 to 120.00 | +22.64% | 3.76 to 3.14 | 202/232 to 241/243 |
| Qwen2.5 cycle 192 | 52.41, 52.57 | 53.50, 53.46 | 52.49 to 53.48 | +1.90% | 3.82 to 3.74 | 30/95 to 30/67 |
| Qwen2.5 prose 192 | 59.46, 59.19 | 64.09, 64.13 | 59.32 to 64.11 | +8.07% | 3.37 to 3.13 | 45/68 to 58/69 |
| Qwen4 code 3072 | 23.30 | 29.27 | 23.30 to 29.27 | +25.63% | 133.05 to 106.15 | 1885/2348 to 2125/2338 |

All 17 paired completions returned identical ID arrays, covering 7936 compared positions. Both long answers also matched the earlier serial trace. Maximum CPU use by other llama processes averaged over any one request was 0.0032 of one core. The two short repeats and single long pair on this host establish no general speed guarantee. In particular Qwen4 prose barely used the dictionary and the short cycle lost one accepted ID. Generation can change on other inputs when a different batch shape changes a target decision.

The long code replay explains the difference. The original implementation proposed 2348 tokens in 604 drafts. The new one proposed 2338 in 435 drafts. Of these drafts, 229 and 49 respectively needed at least one correction. For a draft of width `w` with `k` accepted tokens, the [Qwen4 checkpoint path](tools/server/server-context.cpp) processes `1 + w` rows for verification and a further `2 + k` rows when `k < w`. These replay counts estimate 4131 versus 3395 rows, including calls with no proposal. The estimate assumes a fixed target continuation and the checkpoint path on a miss. It illustrates how a similar number of proposed tokens can cost less to verify. Other backends can roll back without replay.

Use the [existing hyperword flags](docs/speculative.md#experimental-graph-words-hyperword) to try the policy. There is no separate training step or shared corpus. The selection rule cannot learn across unrelated requests, find arbitrarily old matches or predict a changed variable solely from a repeated prefix. The launcher retains its presets because these cases compare two hyperword policies. They do not rank all speculative methods.

## Hyperword templates, 2026-12-21

### What the original rule missed

The [two-source rule](#hyperword-vocabulary-selection-2026-12-21) ends a draft when its examples disagree. After a changing identifier, even the two-token lookup key can be new. A recurring test like `test_X ... pack(X) ... == X` contains both a predictable layout and a value already present in the current record. The new [drafter](common/hyperword.cpp) can continue through the layout and reuse a value. It never extrapolates an ID by numerical addition. IDs can encode parts of numbers, punctuation, names or arbitrary bytes.

| Primary source | Consequence for this experiment |
|---|---|
| Baker, [Parameterized Pattern Matching](https://www.sciencedirect.com/science/article/pii/S0022000096900033), and Jalsenius et al., [Parameterized Matching in the Streaming Model](https://arxiv.org/abs/1109.5269) | Code can repeat with renamed values. Separate fixed positions from possible references. Our two-example test checks local agreement and does not require a bijection over the whole alphabet. |
| Hamai et al., [The Parameterized Periodicity Lemma](https://arxiv.org/abs/2608.21912) | Reasoning from multiple periods requires assumptions about string length and renamings. Test each spacing directly. A short suffix is insufficient evidence to infer the fundamental period. |
| Gulwani, [Automating String Processing in Spreadsheets using Input-Output Examples](https://www.microsoft.com/en-us/research/publication/automating-string-processing-spreadsheets-using-input-output-examples/) | Several transformations can fit the same observations. Restrict the choices to a literal or a backward reference and abstain when the references disagree. |
| Wu et al., [TESS](https://arxiv.org/abs/2612.14213) | Use fixed regions as draft candidates. Infer them from the active history without requiring a supplied template. Measure the effect of this part separately. |
| Zhang et al., [RACER](https://arxiv.org/abs/2604.14885) | Exact matches can end at variable content. The local experiment uses previously observed IDs and needs no extra logits or model pass. |
| Li et al., [An Empirical Study of Speculative Decoding on Software Engineering Tasks](https://arxiv.org/abs/2604.26469) | Repetition varies by task. Measure generated boilerplate separately from ordinary source and prose. |
| Leviathan et al., [Fast Inference from Transformers via Speculative Decoding](https://proceedings.mlr.press/v202/leviathan23a.html) | Keep target verification in control. Here every candidate follows the existing match-based verifier. The experiments use greedy generation. |

The related upstream [ngram-suffix proposal](https://github.com/ggml-org/llama.cpp/pull/33352) retrieves exact continuations and can archive earlier conversations. The local change only extends the opt-in hyperword drafter. It keeps all evidence in the active slot and leaves the tokenizer, GGUF, prompt codec, KV positions and sampler unchanged.

### Selection and guarantees

Let `x` contain the retained prompt followed by the sampled ID. Write `t = len(x)`. For each spacing `p` from 8 through 128, use `w = min(p, 32)`. Require `t >= 2p + w`. Inspect the columns `(x[t-j-2p], x[t-j-p], x[t-j])` for `1 <= j <= w`. If the older two values agree, the current one must match. Allow at most `floor(w/5)` columns in which the older two differ.

For proposal offset `i` starting at zero, compare `a = x[t+i-2p]` and `b = x[t+i-p]`. Stop before `i = p-1` or the current budget. This keeps both source reads inside the committed history. Copy a literal if `a = b`. Otherwise, collect the current values of all inspected columns whose first two entries are `(a,b)` and whose distance `i+j` is strictly below `p`. This last condition excludes the same field of the preceding record. A single distinct value supports a substitution. Missing or conflicting values stop the proposal. The sampled ID can supply a value. Unverified draft tokens cannot.

Take the first proposal that strictly extends the old draft, including every old ID in order. A shorter or conflicting proposal leaves the old draft available. A period shorter than the old width plus two cannot help. This rule bounds the search and gives a deterministic preference for nearby repetitions. The bounds and four-fifths threshold are engineering choices. The method is sensitive to insertions, changing field widths and tokenization. A coincidental match can still be wrong.

The [Rocq proofs](tests/Hyperword.v) establish uniqueness of a resolved value and prefix preservation within budget. For a fixed target continuation, `Fields.accepted_prefix` proves that each prefix that matched the old draft also matches the extended one. This follows by composing prefix relations and applying maximality of the common prefix. It concerns a single verification step. A longer proposal can cost more to verify, change later decisions or trigger a checkpoint restore. Floating-point changes between batch shapes are outside this result.

The nine new [bit-vector checks](tests/HyperwordTemplate.smt2) cover aligned history reads, non-overlapping sources, field offsets, ambiguity, support, extension length, correction bounds, vacant lookup slots and fixed columns. Both Z3 and Bitwuzla passed 111 pairs across the nine suites. Each solver found a counterexample for precisely the changed property in nine temporary mutations. These changed the sample boundary, source stride, field reference, conflict handling, support divisor, length selection, feedback clip, empty-slot skip or fixed-column check.

The [native tests](tests/test-hyperword.cpp) exercise an ambiguous field, an edited value, a correction counted as accepted, clipping and the 128-token spacing boundary. For a run of 32 identical IDs the original join yields seven tokens and a supported extension yields eight. Separate generated equations check each result. The Release build passed 81 of 81 tests. Rocq checked 2063 equations and the specification without axioms. The sanitizer build and the integrated library each matched proposal hashes and counters for three replays of each of six traces.

For a separate comparison I used a temporary driver with seed 631, spacings 7 through 129 and ceilings 1, 3, 7, 8, 16, 64, 127, 128 and 512. The five input families were exact runs, changing fields, a changed token, a deletion and varied history limits. Each case warmed a fresh dictionary with feedback disabled and compared one proposal against the old native draft extended by the independent Python rule. The integrated and Clang AddressSanitizer/UndefinedBehaviorSanitizer builds agreed with the reference on all 5535 cases. Of these, 1366 were strict extensions. All preserved the old prefix and respected the request limit.

### Comparing the rules

Local commit `8de10e0` on `poc-branch` extends the [vocabulary replay](#vocabulary-ablation). Use the same records with `python3 pocs/hyperwords/vocabulary.py < traces.jsonl`. A is the published disjoint rule at `57e492e`. B permits extensions until the first variable. C also resolves repeated fields. Each cell below shows accepted IDs / proposed IDs / drafts needing correction. Python and native replay agreed for all 18 cells. These fixed traces measure matching and simulated checkpoint work.

| Qwen4 trace | A, disjoint | B, literals | C, literals and fields |
|---|---:|---:|---:|
| Code, 3072 IDs | 2125/2338/49 | 2503/2684/50 | 2542/2635/35 |
| Story, 1536 IDs | 494/641/61 | 496/643/61 | 496/643/61 |
| Cycle, 1536 IDs | 1354/1354/0 | 1360/1360/0 | 1360/1360/0 |
| C++ source, 65528 IDs | 15315/28809/4959 | 15331/28839/4961 | 15331/28843/4961 |
| Numbered tests, 65528 IDs | 47785/49275/1106 | 54307/55686/1001 | 54684/55993/975 |
| Cycle, 65528 IDs | 58225/58225/0 | 58236/58236/0 | 58236/58236/0 |

On the long code trace, estimated target steps including checkpoint replay fell from 947 to 569 to 530. Estimated target rows were 3395, 3406 and 3276. The literal rule covered much of the layout. Resolving fields reduced the corrections from 50 to 35. In contrast, the C++ source trace gained just 16 accepted IDs and needed two more corrections. This experiment provides little evidence for accelerating arbitrary source files.

The drafter can skip the scan when its budget is full. Otherwise it checks at most 121 spacings with at most 32 comparisons of triples per spacing. Each potential field tests at most 32 earlier positions. One 128-ID buffer costs 512 bytes per slot. It stores the actual proposal until feedback, since a substituted draft can contain IDs from different positions. A miss for a previously unseen key must leave the empty hash slot untouched.

In an isolated replay on CPU 10, the median time per output ID included warmup, lookup, feedback, comparing and hashing proposals and appending the committed IDs. Four A-C-C-A rounds with three repetitions per process and the first discarded gave 16 samples per method per trace. Code rose from 87.4 to 165.4 ns, story from 104.3 to 650.2 ns, C++ from 489.0 to 1136.4 ns and numbered tests from 290.5 to 328.4 ns. Short and long cycles changed from 56.1 to 55.3 and 237.4 to 232.5 ns. This isolates a cost that is small compared with the millisecond-scale model calls on this host.

### CPU validation of template drafts

Use the [previous CPU setup](#matched-cpu-measurements), including its model revisions, thread counts, interleaved allocations, single slot, Qwen4 expert split, 4096 context and history, eight-token maximum, adaptive feedback, warmup and greedy request settings. The added held-out prompt below tests repeated route handlers. Generate 320 IDs for it. In this example the slash and letter may tokenize differently from the identifier after the dot.

```python
route = '// Add a handler for each letter of the English alphabet in order.\n'
route += ''.join(f'router.get("/api/{c}", async (req, res) => res.json(await store.{c}.all()));\n' for c in 'abcdefg')
route += 'router.get("/api/h'
```

The first pilot used three variants of the same Release library. Qwen2.5 ran A, B, C for each case. Qwen4 ran C, B, A. The server returned the same IDs across all three variants on both models. Rates below are single observations in tokens/s. C's additional gain over B appeared on the Python unit tests, where a number occurs multiple times. On the JSON and route prompts B and C had identical acceptance counts.

| Model | Workload | A | B | C |
|---|---|---:|---:|---:|
| Qwen4 | Code | 28.74 | 35.13 | 38.89 |
| Qwen4 | JSON | 36.24 | 42.91 | 42.98 |
| Qwen4 | Routes | 30.70 | 42.71 | 42.62 |
| Qwen4 | Story | 16.67 | 16.71 | 16.85 |
| Qwen4 | Cycle | 45.48 | 48.66 | 48.62 |
| Qwen2.5 | Code | 95.93 | 129.36 | 135.53 |
| Qwen2.5 | JSON | 119.59 | 150.28 | 150.01 |
| Qwen2.5 | Routes | 99.26 | 159.17 | 159.19 |
| Qwen2.5 | Story | 64.03 | 63.96 | 63.76 |
| Qwen2.5 | Cycle | 53.34 | 53.57 | 53.31 |

The final comparison used the integrated CMake build at `c3b5567` for C and the saved Release library from `57e492e` for A. The harness verified the loaded library in each process. For Qwen4 run A then C on code, JSON, routes, story and cycle, then C then A in reverse workload order. Swap A and C for Qwen2.5. Run long Qwen4 code once in fresh servers, C then A. Use private sockets on tmpfs with one active request at a time and zero cached tokens. Check host and other llama CPU activity before each model load and sample the other processes' CPU ticks around each request.

The first two columns of rates show both repeats where available, separated by a slash. Percentages use unrounded mean generation rates. Wall time includes prompt evaluation. Accepted and proposed counts are per request.

| Model, workload, generated IDs | A t/s | C t/s | Mean t/s | Change | Mean seconds | Accepted/proposed |
|---|---:|---:|---:|---:|---:|---:|
| Qwen4 code 512 | 28.91/28.83 | 38.84/38.70 | 28.87 to 38.77 | +34.29% | 18.92 to 14.40 | 334/386 to 419/437 |
| Qwen4 JSON 320 | 36.55/36.49 | 42.71/42.62 | 36.52 to 42.67 | +16.83% | 10.55 to 9.28 | 243/245 to 273/281 |
| Qwen4 routes 320 | 30.94/31.01 | 42.36/42.42 | 30.97 to 42.39 | +36.87% | 11.85 to 9.08 | 212/212 to 273/273 |
| Qwen4 cycle 192 | 45.71/45.73 | 48.21/48.39 | 45.72 to 48.30 | +5.63% | 4.84 to 4.62 | 159/159 to 165/165 |
| Qwen4 prose 192 | 16.92/16.91 | 16.86/16.85 | 16.91 to 16.85 | -0.36% | 11.92 to 11.96 | 2/2 to 2/2 |
| Qwen2.5 code 512 | 95.17/94.94 | 135.49/135.91 | 95.06 to 135.70 | +42.76% | 5.69 to 4.07 | 329/395 to 420/446 |
| Qwen2.5 JSON 320 | 119.76/119.49 | 150.12/150.36 | 119.63 to 150.24 | +25.59% | 3.16 to 2.62 | 241/243 to 272/280 |
| Qwen2.5 routes 320 | 98.84/98.79 | 158.64/158.77 | 98.82 to 158.71 | +60.61% | 3.63 to 2.41 | 208/208 to 271/271 |
| Qwen2.5 cycle 192 | 53.34/53.30 | 53.17/53.15 | 53.32 to 53.16 | -0.30% | 3.75 to 3.76 | 30/67 to 30/67 |
| Qwen2.5 prose 192 | 63.78/63.66 | 63.83/63.94 | 63.72 to 63.88 | +0.26% | 3.15 to 3.14 | 58/69 to 58/69 |
| Qwen4 code 3072 | 29.24 | 36.73 | 29.24 to 36.73 | +25.61% | 106.27 to 84.84 | 2125/2338 to 2542/2635 |

All 21 final pairs matched across 9216 generated token positions. Short runs also matched the pilot outputs and draft counts. Both long answers matched the earlier serial trace. Other llama processes were resident and averaged at most 0.0083 of one CPU core on any measured request. These measurements compare two hyperword policies on one CPU. They support using extensions on recurring layouts. Neither the short prose runs nor the C++ trace justify a general speed claim. The launcher presets are unchanged.

## Hyperword quality audit, 2026-12-22

The previous 21 pairs compared two hyperword policies. To check the actual answers, rerun with three modes. S uses `--spec-type none`. A is disjoint agreement from `57e492e`. C is the published field extension at `e5511a4`. Reuse the [EPYC CPU configuration](#matched-cpu-measurements) and [routes prompt](#cpu-validation-of-template-drafts). Use the same tokenized prompt, one request at a time, cache disabled, seed 42, temperature zero, 16 warmup tokens and a separate Unix socket on tmpfs per mode. Check each loaded common library in the server process map. A replaces just `common/hyperword.cpp` in the Release build. S and C use the same binary and library.

### Fixed-length generation

The five short requests per model total 1536 positions each. Add a 1536-token story on both models and a 3072-token Qwen4 code run. A and C matched at all 9216 positions across the 13 requests. C and S matched in 10 of 13 requests. The short and long stories use the same prompt, so their early tokens are repeated observations.

| Check | Qwen4 | Qwen2.5 |
|---|---:|---:|
| Complete unit tests in 512 generated IDs | 17 | 18 |
| Complete JSON records in 320 IDs | 12 | 13 |
| Complete routes in 320 IDs | 15 | 16 |
| Correct repetitions of the requested cycle in 192 IDs | 32 | 0 |
| First change from S in long prose, one-based | 165 | 333 |

The counts agree across S, A and C. Check entire records against the expected incrementing keys and matching values. Check that the trailing fragment is a prefix of the next record. Parse completed Python functions with `ast.parse` and compare the assertion trees without executing them. Close the JSON array after the final complete object and parse it. The long Qwen4 run completed tests 3 through 101, then stopped partway through test 102. Qwen2.5 counted integers instead of following the cycle in every mode.

For 1536 forced-length story tokens, the fraction of different four-word sequences (lowercase, regex `\w+`) was 61.6% in S and 79.2% in A and C on Qwen4. On Qwen2.5 the fractions were 6.5% and 6.6%. This measures repetition only. Ignoring EOS can produce long loops.

### Why verified output can differ

A diagnostic build recorded the full unfiltered target logits at each sampling decision on the five short requests per model. The probe tracked generated positions across sampler clones and restores, used the first evaluation of each position and checked that token IDs and proposal counts matched the uninstrumented server. Compare distributions only through the first different decision, inclusive. Use float64 log-softmax over the entire vocabulary and average KL in nats over positions. These are model-generated prefixes. They do not measure held-out accuracy.

| Model | Pair | Positions | Mean KL | Peak KL | Different argmax |
|---|---|---:|---:|---:|---:|
| Qwen4 | S to C | 1509 | 0.00011735 | 0.017354 | 1 |
| Qwen4 | A to C | 1536 | 0.00009000 | 0.015429 | 0 |
| Qwen2.5 | S to C | 1536 | 0.00045283 | 0.048587 | 0 |
| Qwen2.5 | A to C | 1536 | 0.00003825 | 0.004870 | 0 |

At Qwen4 story position 165, S preferred " showed" over " was" by 0.069 logits. Both hyperword runs favored " was" by 0.299. The prefixes were still identical. The [verification proof](docs/speculative.md#experimental-graph-words-hyperword) assumes identical target decisions on identical prefixes, consistent with the idealized [speculative sampling argument](https://proceedings.mlr.press/v202/leviathan23a.html). Different batch shapes can change floating-point results on this CPU. Even a small average KL leaves room for a different answer. Lossless prompt expansion and token-for-token reproducibility of inference are separate properties.

### Scored questions

The `poc-branch` fixtures in `pocs/hyperwords/quality_cases.py` at `922f26f` provide prompts, limits and answer keys. Use all 64 cases from `structured()` for each model. These cover exceptions in JSON and code, a one-record edit, UTF-8 copying, nullable values, lookup, sorting and a deliberate break from a repeated pattern. Render one user message with `/apply-template` and `enable_thinking=false`, then tokenize with both special-token options enabled. Request `/completion` with `return_tokens=true`, `ignore_eos=false` and the case limit. Cycle through all six permutations of S, A and C in order.

Count a pass only when the server reports EOS and the reference matches. Trim outside whitespace. Parse JSON, preserving value types and rejecting duplicate keys. The second score also accepts one enclosing Markdown fence. The EOS requirement treats a truncated or rambling answer as a failure even if its first line is correct.

| Model | Strict S / A / C | Allow a fence S / A / C | Same IDs S vs C | Same IDs A vs C |
|---|---:|---:|---:|---:|
| Qwen4 | 45 / 45 / 45 | 56 / 56 / 56 | 62/64 | 64/64 |
| Qwen2.5 | 18 / 19 / 19 | 36 / 34 / 34 | 56/64 | 64/64 |

On Qwen4, allowing fences exposed a gain on `order.4` and a loss on `order.6`. The failing run in each case kept the integer it was asked to remove and ran into the token limit. On Qwen2.5 both hyperword modes fixed `break.4` but retained a removed number in `order.0`, dropped another number in `order.1` and placed a null on the wrong row in `nullable.7`. These differences versus S predate the template change. Strict scores alone miss them.

Across the same 64 matched answers, A to C went from 20.13 to 20.76 generated tokens/s on Qwen4 (4765 IDs) and 75.36 to 79.05 on Qwen2.5 (5205 IDs). For pooled rates divide the sum of `predicted_n - 1` by summed server generation time in seconds. The first token of each request comes from prefill. Summed request time including prefill fell from 345.01 to 337.45 s and 97.98 to 94.88 s respectively. Each case ran once. Other llama processes used at most 0.008 of one core per timed request. The gains were smaller here than in the repeated-record tests.

## Hyperword source and column experiments, 2026-12-22

### Research questions

A request to copy a paragraph often provides only one earlier example. Agreement between two earlier continuations cannot help at many such positions. Repeated records pose a different problem. Fixed text can surround a field that changes every time, with no example earlier in the current record.

| Question | Prior evidence and local experiment |
|---|---|
| When is one earlier example enough? | [CopySpec](https://aclanthology.org/2025.emnlp-main.1337/) reuses text following a match. [SAM Decoding](https://aclanthology.org/2025.acl-long.595/) uses suffix matches and [SuffixDecoding](https://arxiv.org/abs/2411.04975) ranks continuations in suffix trees. Test a long winning suffix using the eight starts that the current dictionary already visits. |
| How can an ambiguous copy be avoided? | [AdaPLD](https://arxiv.org/abs/2606.05742) considers alternative continuations. [SwitchSD](https://arxiv.org/abs/2609.20186) identifies accidental overlap as a source of slowdowns. Require a gap over the runner-up and keep the complete template proposal. The gap is a local heuristic. It gives no probability of acceptance. |
| Can a draft resume after an edit? | [EfficientEdit](https://arxiv.org/abs/2506.02780) exploits local changes in code. [Baker](https://www.sciencedirect.com/science/article/pii/S0022000096900033) studies matching with renaming. Test skipping one changed ID between two exact spans. Separately test substituting that changed ID in the continuation. This is a more limited operation than general parameterized matching. |
| Can a variable column predict its next value? | [Sazeides and Smith](https://jes.ece.wisc.edu/papers/micro97.yanos.pdf) compare stride with prediction from recent values. [Cleary and Teahan](https://www.cs.ucf.edu/courses/cap5015/Cleary.pdf) study contexts with only one observed successor. Test an ordered pair in earlier rows of the same column, requiring all observed successors to agree. After two equal unit steps, the alternative predicts a third step only if its result occurs among the last 512 committed IDs. |
| Is extra coverage worth the work? | [SpecDec++](https://arxiv.org/abs/2405.19715) and [dynamic speculation lookahead](https://arxiv.org/abs/2405.04304) study stopping decisions. [SSSD](https://aclanthology.org/2026.acl-long.1530/) models hardware costs. Count target calls and rows separately. Test skipping weak proposals and measure the actual CPU time. |

The fork uses per-slot committed IDs and the existing verifier. No external datastore, model layer, logits classifier or training is needed. The comparisons use the existing hyperword implementation at `e5511a4` (C), with no launcher changes. Related llama.cpp work on [adaptive suffix drafting](https://github.com/ggml-org/llama.cpp/pull/33352) and [checkpoint costs](https://github.com/ggml-org/llama.cpp/issues/35291) concerns other paths. The experiments here leave those paths alone.

### How the candidates were screened

The Python reference, proofs and fixtures live under `pocs/hyperwords` on `poc-branch`. Checkpoints `e2abadd`, `08e9650` and `a9e98fc` preceded the respective source/column, edit and abstention prototypes. Both Z3 and Bitwuzla checked reachable boundaries and the absence of counterexamples for the bit-vector obligations. Both found counterexamples in six intentionally damaged variants of the first suite. Rocq checked the ranking and cost theorems with no extra axioms. The solver obligations cover the stated models and bounds. They are separate from tests of compiled code and floating-point inference.

For a fixed trace of N output IDs with A accepted proposals, count N - A target steps including the first token. A rejected draft of length D with j matches on the Qwen4 checkpoint path needs a second call covering the accepted prefix and correction. This adds D + 1 target rows. With direct removal on Qwen2.5 it adds D - j rows. In a simple cost model F per call plus R per row, a full match saves D F. A partial checkpoint match saves j F - (D + 1) R. This explains why accepting more IDs can still cost time. The ledger ignores kernel choices, checkpoint overhead, early EOS and changes to later target choices.

Screen thresholds using `replay(..., policy="source", work=True)` with a 4096-ID history and eight-token maximum. The score is a suffix length including the sampled token, capped at 32. The gap is relative to the second of up to eight complete, indexed continuations. A single candidate has runner-up score zero. Preserve every ID of the current proposal. A change to the verification boundary can still affect later lookups.

| Minimum score / gap | Copy and edit, 5332 IDs | Open text and code, 13760 IDs | Repeated records, 18498 IDs |
|---|---:|---:|---:|
| C, existing fields | 2930 / 5532 / 50 | 11445 / 16802 / 767 | 3235 / 20015 / 260 |
| 8 / 2 | 879 / 5763 / 60 | 11237 / 17499 / 828 | 3202 / 20031 / 256 |
| 12 / 4 | 947 / 5739 / 61 | 11331 / 17042 / 789 | 3207 / 20014 / 256 |
| 16 / 4 | 1021 / 5715 / 56 | 11380 / 16929 / 778 | 3235 / 20033 / 261 |
| 20 / 8 | 1075 / 5655 / 48 | 11410 / 16849 / 771 | 3235 / 20024 / 261 |
| C plus same-column pairs | 2930 / 5532 / 50 | 11445 / 16802 / 767 | 2987 / 19849 / 214 |
| C plus unit stride | 2930 / 5532 / 50 | 11445 / 16802 / 767 | 3013 / 19702 / 223 |
| Same-column pairs then 16 / 4 | 1021 / 5715 / 56 | 11380 / 16929 / 778 | 2966 / 19856 / 214 |

Cells give estimated target steps / rows / drafts with a rejection. The 16 / 4 rule retained most of the copy savings with 11 extra corrections on open material, compared with 61 extra for 8 / 2. This was the working choice for live tests. The thresholds are empirical. The proof of a winning margin applies to the candidates actually visited. It cannot exclude conflicting continuations outside that set.

For context, the full 65528-ID C++ continuation went from 50197 steps and 86923 rows to 49355 and 88149 with 16 / 4. The same-column policy alone left that trace unchanged and reduced the long numbered trace from 10844 to 9932 steps, with 117 more rows. Python and native replays agreed on proposal checksums and counters for C, the source, both column variants and the combination across 29 traces totaling 230397 output IDs per policy. These are replay checks, independent of server timings.

### Live source pilot

Use `copies(root, wiki)` from the research branch with the exact source revision and [WikiText-2](https://arxiv.org/abs/1609.07843) file specified there. Use the first four cases in order. Rotate C, source, bridge and rename by the request index. Repeat in reverse prompt and policy order. Use the scored chat settings above. The bridge alternative accepts a suffix of 4 to 15 IDs with a lead of two if the twelve IDs just before a single mismatch agree. Rename also replaces the old ID with the changed ID in that continuation when the complete prior proposal still matches.

| Model | C | Source 16 / 4 | Bridge | Rename | All IDs match | Strict passes |
|---|---:|---:|---:|---:|---:|---:|
| Qwen4 | 21.20 | 38.09 | 38.26 | 38.75 | 8/8 | 4/4 |
| Qwen2.5 | 62.09 | 101.48 | 101.38 | 101.12 | 8/8 | 1/4 |

Rates pool generation time over two repeats of the four requests. The last column counts distinct tasks. C to source reduced total time including the prompts from 138.95 to 88.48 seconds on Qwen4 and from 42.78 to 28.79 seconds on Qwen2.5. Qwen2.5 failed to apply requested edits and normalized punctuation in the article. Its faster generation of those answers does not make them correct. The more complex edit rules added little to this pilot.

### Live column pilot

Use the first four raw prompts from `records()` at `e6f1701` on `poc-branch`, plus both numbered code lengths. Run code 512, idtable, alphabet, week, event and code 3072. Rotate through C, column and stride in that order. Restart all three servers for the short Qwen4 code timing because the initial pilot overlapped a proof check. Each other case ran once. All three policies returned the same 5632 IDs per model. The replay with checkpoint restoration for Qwen4 and direct removal for Qwen2.5 reproduced the acceptance and proposal counters for all 36 responses.

| Model | C | Column | Stride | Seconds C / column / stride | Correct |
|---|---:|---:|---:|---|---:|
| Qwen4 | 38.01 | 39.07 | 38.66 | 163.37 / 159.29 / 160.90 | 6/6 |
| Qwen2.5 | 108.46 | 112.41 | 110.01 | 55.95 / 54.17 / 55.24 | 5/6 |

For a changed column, look for the two preceding values at the same offset in earlier rows. Only an unambiguous successor can supply a value. A conflict in the current record stops substitution. The largest gain was on the alphabet pattern, 37.17 to 45.07 tokens/s on Qwen4 and 117.77 to 150.80 on Qwen2.5. Short Qwen4 code changed from 38.99 to 38.95. All three Qwen2.5 modes departed from the requested weekday schedule. The unit-stride alternative assumes neighboring token IDs predict useful transitions. That assumption depends on the tokenizer.

### Confirmation protocol

Use the last nine `copies()` requests and last eleven `records()` prompts. These use separate input material from their pilots. For copies rotate C, source and rename. For records rotate C, source and source with columns. Reverse both orders for the second run. Keep both timings for a prompt only if the two compared policies give identical IDs across both repeats and the other llama processes average at most 0.05 of one core on each request. Evaluate all answers, including the mismatches. Repeats count once for accuracy. For records compare the full text to the reference prefix, including whitespace, and require all 512 IDs. For chat use the scored EOS and exact-answer rule.

Pooled generation rates exclude the first token of each request. Wall time includes prefill. Where given, descriptive 95% resampling intervals use 10000 draws with replacement of *whole prompts*, retaining both paired repeats, with NumPy `default_rng(20261222)`. Each draw recomputes the pooled change in rate. These purpose-built requests cannot establish performance on a population of arbitrary chat prompts.

### Held-out copies and edits

| Model | Equal output and quiet | C / source tokens/s | Change (resampling interval) | Request seconds C / source | Strict passes C / source |
|---|---:|---:|---:|---:|---:|
| Qwen4 | 9/9 | 21.16 / 33.48 | +58.20% (+26.87 to +91.12%) | 436.87 / 303.05 | 7 / 7 |
| Qwen2.5 | 7/9 | 71.65 / 103.18 | +44.01% (+15.98 to +69.20%) | 65.11 / 50.28 | 0 / 0 |

All 7708 Qwen4 IDs matched over two runs. Accepted / proposed rose from 3000 / 3322 to 5870 / 6392. Each request ran faster. On the seven correct answers alone (6360 IDs), the rate went from 21.32 to 36.37 tokens/s (+70.58%, interval +33.64 to +105.30%) and request time from 357.57 to 234.30 seconds. All modes changed the initial capitalized "The" in the case-sensitive article edit and left an occurrence of `idxs` inside a longer identifier in the batch edit.

Qwen2.5 finished all nine with EOS but none matched the reference, even allowing a code fence. Its answers differed between C and source in `edit.topic` and `copy.source`. For the latter, both versions copied the entire requested text and then appended different code. Neither result qualifies as a correct copy. The timing for this model covers only the other seven requests. The shorter extraction test below checks performance on a different set of prompts.

The additional rename rule changed no Qwen4 answer. Compared with source alone, it raised the pooled rate by 4.23% over the nine requests. Three requests gained. On correct answers the gain was 2.90% (interval -0.17 to +8.30%), concentrated in `edit.queue` and `edit.options`. This motivated a separate comparison on new code before deciding whether to pay for edit detection or substitution.

### Held-out records

The three policies matched all 11264 IDs on each model. Qwen4 followed all 11 schedules. Qwen2.5 failed the day schedule on all three. No matched pair exceeded 0.003 of another llama core.

| Model | C | Source | Source with columns | Increment from columns (resampling interval) |
|---|---:|---:|---:|---:|
| Qwen4 | 42.15 | 42.43 | 42.66 | +0.56% (-0.70 to +2.29%) |
| Qwen2.5 | 142.12 | 144.04 | 145.67 | +1.13% (-0.65 to +3.27%) |

Adding the column rule took hexadecimal records from 42.09 to 45.35 tokens/s and from 141.17 to 153.31, respectively. On CSV the rates fell from 32.28 to 31.45 and from 111.32 to 108.73. On the hourly schedule the two Qwen4 completions gained 20 accepted tokens for 52 extra proposals and ran 0.86% slower. More accepted tokens did not reliably improve throughput. Keep these column predictors on the research branch.

### Did the copy rule help outside copying?

In a separate single-pass diagnostic, generate 192 and 1536 tokens of the original story and repeat the cycle, JSON, route and 3072-token code prompts. Compare C, abstention, source and source with columns. Abstention suppresses a joined word with just one indexed occurrence and a score below four, unless the template extended it. An earlier form also suppressed very short prompts and another lost valid overlapping repeats. The C++ regression tests ruled those out.

Both C stories reproduced the earlier control. At 1536 forced tokens, the first differences with source occurred at position 865 on Qwen4 and 174 on Qwen2.5. The share of distinct four-word sequences on Qwen4 fell from 79.22% to 61.63%. Abstention gave 35.75%. On Qwen2.5 the three shares were 6.64%, 6.89% and 9.84%. The long requests ignore EOS. They measure susceptibility to repetition in this one continuation. No speed comparison is justified when the answers differ. This finding motivated limiting the new copy rule to a continuation that was already present when the prompt was evaluated.

### Is the checkpoint the main cost?

The [discussion of recurrent checkpoint costs](https://github.com/ggml-org/llama.cpp/issues/35291) motivated a separate Qwen4 test. In an isolated build set `cparams.n_rs_seq = 8` just before `llama_init_from_model` and check that the resulting context actually supports eight steps. Restrict the test to `qwen4exp`, a single slot, hyperword with draft cap eight, and one unshared physical batch with room for nine tokens. The proofs in `Rollback.v` and `Rollback.smt2` on `poc-branch` cover position arithmetic and replay for a deterministic transition. They exclude numerical differences between batch shapes.

Compare two passes of `copy.range`, `edit.lcs`, code (512), JSON (320), alphabet (512) and story (192), using the same paired protocol as above. Each row matched all 4352 output IDs across the two passes. Intervals resample the six prompts.

| Drafter | Checkpoint tokens/s | Pending replay tokens/s | Change (95% interval) | Elapsed request seconds |
|---|---:|---:|---:|---:|
| C | 29.36 | 29.35 | -0.04% (-1.70 to +0.98%) | 177.92 to 178.38 |
| Source | 34.38 | 34.73 | +1.01% (-1.24 to +3.13%) | 156.22 to 155.88 |

With source, the edit gained 5.09% while the story lost 3.72%. Total request time changed by less than 0.3% for both drafters. Keep the existing context initialization.

### Limiting copy evidence

Require the entire indexed continuation, including the configured draft ceiling, to fit inside the prompt present at warmup. Keep all existing ways to learn from generation. The restriction applies only to extra copies. Continue to rank all eight recent starts. If the best one is outside the prompt, abstain from extending. Do not select an older, weaker match in its place.

As a second candidate, let a suffix of 4 through 15 IDs beat the next score by at least two. Require a further 12 matching IDs immediately before a gap of one to three IDs on each side. The two gaps may have different lengths. The earlier continuation must end before the new fragment. This uses the aligned suffix to resume a copy after an edit. It does not attempt another replacement. [PAN-SD](https://arxiv.org/abs/2612.01605) uses positions for grammatical correction. Testing these small gaps avoids assuming a known offset inside a rendered conversation.

On the first C responses of the nine held-out Qwen4 copy and edit requests, replay the fixed 3854 IDs, including early EOS, with the original request limits. Count the sampling step and any replay after a partial match. The counts estimate work on a fixed path.

| Rule | Estimated target calls | Rows | Drafts needing correction |
|---|---:|---:|---:|
| C | 2358 | 4136 | 70 |
| Source | 925 | 4311 | 71 |
| Prompt source | 927 | 4284 | 68 |
| Source with gaps | 815 | 4329 | 65 |
| Prompt source with gaps | 818 | 4294 | 62 |

Both prompt restrictions reproduced the C drafts on the three 65528-ID traces, which start with only eight prompt IDs. Test both against C on separate Python edits. Judge the extra gap rule against prompt source alone. Give priority to matched, correct answers, measured CPU time and changes to free generation.

### Short edit comparison

Before imposing the prompt boundary, compare four ways to resume a copy. Use the eight new C++ inputs from `substitutions(root)` and separately rerun the six earlier `edit.*` code prompts. The single-token bridge checks 12 older matches after skipping one ID in each sequence. Rename also substitutes the new ID for the old one in the draft. The variable gap test checks one to three skipped IDs independently and copies the original continuation. Require the previous draft to agree in full. All modes ran twice in rotated and reversed order.

| Eight new edits | Source tokens/s | Bridge | Rename | Variable gap | Source to variable gap, elapsed seconds |
|---|---:|---:|---:|---:|---:|
| Qwen4 | 27.04 | 27.76 | 27.63 | 28.63 | 202.88 to 194.06 |
| Qwen2.5 | 109.94 | 112.48 | 112.77 | 117.26 | 46.16 to 44.10 |

All four variants returned the same IDs in both passes on each model. Qwen4 passed six of eight strict checks. Its pooled gain for variable gaps was 5.90% (resampling interval +3.58 to +8.34%), or 5.72% on those six correct answers. Qwen2.5 gained 6.65% (+1.63 to +11.23%) across all eight but only two passed. Rerun all eight Qwen4 measurements of `change.grammar` because a proof compilation overlapped some of the first timings. The replacement runs reproduced the IDs, proposal counts and accepted counts.

Including the six earlier examples, Qwen4 passed 11 of 14. The source and variable gap policies agreed over 9276 IDs. Throughput rose from 28.92 to 30.77 tokens/s, with 413.71 and 394.46 seconds of request time. The 11 correct answers gained 6.17% (interval +3.21 to +9.81%). On Qwen2.5 the corresponding totals were 7842 IDs, 117.73 and 122.83 tokens/s and 91.68 and 89.02 seconds. Only the same two answers passed. This motivated testing variable gaps under the prompt restriction.

### Targeted column retest

An aligned record can appear at several spacings. In a separate CPU variant, remember the first aligned spacing seen while attempting the ordinary field extension. A retry for a missing field skips all earlier spacings. Increasing the required draft width can exclude more spacings. It cannot turn a failed alignment into a successful one because alignment only reads the committed record and the sample.

Compare the source candidate with and without this implementation of recurring columns. Select alphabet, months, hexadecimal, hours and conflicting columns, all at 512 tokens, plus the 3072-token code continuation. This is a targeted retest after seeing the earlier results. Two passes returned identical IDs on each model, 11264 per mode. Both passed the same prefix checks, including the incomplete final code record.

| Model | Source tokens/s | With columns | Elapsed request seconds | Alphabet | Hex | Long code |
|---|---:|---:|---:|---:|---:|---:|
| Qwen4 | 38.64 | 39.92 | 335.75 to 326.40 | +21.71% | +7.74% | +1.69% |
| Qwen2.5 | 121.33 | 127.81 | 104.97 to 100.23 | +28.04% | +8.92% | +2.86% |

To test transfer beyond these prompts, fix twelve more inputs before running the predictor again. Use `schedules()` at `48d4912` on `poc-branch`. It includes four code sequences with increasing indices, four fixed cycles and four patterns in which an ordered pair has several successors. For each, compare 1024 greedy IDs with the reference prefix as well as with the other mode.

### Prompt-restricted Python edits

Call the prompt-only source rule W and its variable gap extension E. Run `python_edits(root)` from `poc-branch` against `gguf-py/gguf` and `scripts` at 50283ac using Python 3.14. One function per eligible file gives 22 requests independent of the C++ comparison. Each asks for all literal occurrences of one name to become `item_value` while keeping the rest of the text. Require EOS within 650 tokens and an exact match after trimming surrounding whitespace. As secondary checks, allow one Markdown fence and compare nonempty Python ASTs using `ast.parse` and `ast.dump`. No replies are executed.

| Model | Strict C / W / E | AST match C / W / E | Same IDs all three | Correct among identical |
|---|---:|---:|---:|---:|
| Qwen4 | 21 / 22 / 21 | 21 / 22 / 21 | 21/22 | 21 |
| Qwen2.5 | 1 / 1 / 1 | 1 / 2 / 2 | 21/22 | 1 |

All replies parsed. On Qwen2.5 every mode omitted the replacement entirely in 20 answers. In `server-test-model.py` both new rules produced the required edit inside a code fence. On Qwen4 only W preserved the singular `key` when asked to change the plural `keys` in `tensor_mapping.py`. C and E gave the same unintended substitution, including `for item_value in item_value:`.

Use the 21 completely matched requests on each model, two passes apiece. Timings include only matching outputs across all three modes. For each rate divide the number of decode steps by the sum of prediction times. The wall times include prompt processing and the server request.

| Model | Total IDs | C tokens/s | W tokens/s | E tokens/s | Seconds C / W / E |
|---|---:|---:|---:|---:|---:|
| Qwen4 | 8506 | 20.21 | 25.89 | 28.35 | 514.61 / 421.98 / 393.55 |
| Qwen2.5 | 7868 | 61.05 | 83.50 | 87.78 | 154.56 / 120.14 / 115.54 |

Qwen4 gained 28.10% with W and 40.26% with E over C on matching correct answers. E improved on W for 19 of 21 requests, with a pooled gain of 9.50% (interval +6.84 to +12.46%). Including the incorrect answer shared by C and E gives a gain of 39.50% over C on all 22. Qwen2.5 gained 43.77% over C on the 21 matching outputs. Only one was correct.

In a separate single pass, C, W and E matched all 16 Qwen4 outputs from the nine copy and edit prompts, the five original short prompts, the 1536-token story and the 3072-token code sequence. On Qwen2.5 they matched 14 of 16. The same two incorrect copying responses as before changed. Both new policies recovered all original story and code IDs on both models. This resolves the specific story regression above under these settings.

### Similar names and the choice of copy rule

To follow up the `keys` edit, run `plural_edits(root)` from `poc-branch` at 37b9c69 on the same source revision with Python 3.14. Select functions with repeated uses of both the singular and plural variable and a request to change only the plural name. Exclude prior requests and duplicate functions. Rotate S, C, W and E for one pass. Repeat the original case separately.

On the 31 new Qwen4 requests, W and E matched the serial IDs on all 31 and passed 19 strict checks. C passed 20. Six C answers contained too many instances of the replacement, compared with seven for each other mode. On the 19 correct answers shared by all four modes (4609 IDs), rates were 19.69 tokens/s with C, 30.49 with W and 33.75 with E. Their elapsed times were 281.89, 199.37 and 185.01 seconds. On Qwen2.5 the two candidates also agreed on all 31. They matched 29 serial replies. None of the four modes passed even after allowing a code fence.

Record the first unforced target decision at every position in a separate run. Check the complete generated IDs against the earlier runs. At the first disagreement, compare the full vocabulary on the still identical prefix. The following KL values describe single decisions, not corpus means.

| Qwen4 case | First differing position | Choices | KL in nats |
|---|---:|---|---:|
| `tensor_mapping.py`, requested `keys` | 82 | C also changed `key`. W preserved it. S and E agreed with C. | C to W 0.16981 |
| `test_metrics.py`, requested `chunks` | 259 | C preserved `chunk`. S, W and E changed it. | C to E 0.40289 |

For the second edit, S and C both sampled row zero at position 259. Their earlier batches had differed. The winning margins over the other choice were 0.916 and 1.405 respectively. Checking the current row index or a small top-two margin alone would have missed the discrepancy. In these two cases, matching serial decoding reproduces the model's mistake.

Select E for the next comparisons. On the fresh diagnostic it matched W and the serial tokens exactly on Qwen4 and improved on W by 10.70% for the 19 correct edits. W had one additional correct answer on the earlier Python comparison. E preserved C's 22 earlier Python outputs but lost one correct answer relative to C on the 31 new edits. Results are specific to these model files and batching settings.

### Decision on recurring columns

Run the 12 new schedules above in two passes with E, then compare the same rule with the optimized recurring-column retry. Each model matched all 24576 IDs across modes. Check each completion against the beginning of the generated reference. Qwen4 passed all 12 and Qwen2.5 passed eight with either mode.

| Model | E tokens/s | With retry | Pooled change (95% interval) | Elapsed request seconds |
|---|---:|---:|---:|---:|
| Qwen4 | 40.40 | 40.32 | -0.20% (-2.20 to +1.11%) | 709.83 to 711.09 |
| Qwen2.5 | 129.54 | 130.01 | +0.36% (-0.44 to +1.35%) | 217.72 to 216.97 |

On Qwen4 the retry improved ten of twelve timings, but `cycle.planets` slowed by 9.77%. There were 26 fewer accepted IDs despite 18 more proposed IDs on that task. Even the eight correctly followed Qwen2.5 schedules only gained 0.81% (interval -0.25 to +2.16%). The extra lookup failed to replicate the earlier targeted benefit. Keep the cycle, stride, abstention and recurrent rollback experiments on `poc-branch`. The runtime uses E alone.

## Prompt copy implementation and validation, 2026-12-22

The runtime in this branch uses E. Commit `9642ab2` contains the [proofs](docs/speculative.md#experimental-graph-words-hyperword) and `2bbd10f` contains the native code and tests. The change is confined to the existing opt-in hyperword drafter. It needs no extra parameters, model files, classifier or cache of arbitrary requests. Use the same `--spec-type hyperword` command as before.

### Evidence and limitations

Rocq proves properties of the executable specification given the indexed starts. A winning source comes from the visited set and has the required score advantage. An edit needs an actual matching fragment of the required length. A new copy preserves every prior draft ID and cannot exceed its budget. For fixed target IDs, one such verification preserves the previously matching prefix. Future batch boundaries and acceptance counts may still change.

An initial experimental build counted the entire current context as a fresh prompt after rewinding. This could promote generated text to source material. On rebuild the final version retains only a matching suffix of the old warm prompt after the window advances. If the context instead rewinds or changes in place, the new rule abstains until warmup. The earlier prototypes failed the new native regression test. A shift by 65536 tokens also checks that eviction precedes narrowing to 16 bits.

A zero draft budget can clear the dictionary between two valid calls. At `2bbd10f`, the next draft treated the empty dictionary as a new request and could extend from generated text. An invalid prompt at warmup could do the same. In `d9dedb6`, both solvers and Rocq check that after initialization the prompt count cannot increase without an explicit warmup. Substituting an empty-window check for the initialization bit produced a counterexample in both solvers. The native regression failed at `2bbd10f`. The fix in `9eff3a7` preserves initialization through a reset and clears the count. It passed the regression and retained all 29 replay digests at all six settings below.

- Both Z3 and Bitwuzla passed 119 sat/unsat pairs in the main tree and 21 in the research directory. Rocq checked all six main modules and the generated hyperword equations without added axioms. The 2078 equations include six new score and preservation examples and nine combinations of edit lengths. The unbounded results concern the definitions. The generated equations compare particular native executions.
- All 81 release tests passed. The separate PoC directory passed 81 Python tests with the native library built. Run `CHECK_SMT=1 ./check-proof.sh /absolute/path/to/test-hyperword` from that directory with its own build, Z3, Bitwuzla's Python bindings, Rocq and Stdlib.
- In a separate ASan and UBSan check, use a raw scan for the eight most recent matching pairs, rank by suffix and recency, try gap positions directly, and compare the entire proposal with C plus this independent extension. Among 150000 randomized cases (seed 30629), 7622 extended C. These extensions included 2175 nonempty drafts. Before checking agreement with the previous draft, 1461 candidates matched across short edits. The cases include clipped histories, changed prefixes, rewinds, missing warmup and partial prompt continuations.
- C++ and the Python reference agreed on the candidate's proposal digests and replay counts across 29 traces totaling 230397 output IDs. The integrated library reproduced the candidate at (ceiling, history) pairs (3, 512), (8, 4096), (15, 4096), (32, 2048), (128, 4096) and (512, 32768). A separate check against the live acceptance and proposal counters covered 1615 responses across experimental policies. Of these, 1176 ended at EOS.

### CPU work in the dictionary

Pin a single replay thread to CPU 10 on the same EPYC host. Use the first C response for each Qwen4 request and a separate dictionary per trace, with history 4096 and cap eight. Set the limit to the recorded length, including any EOS. Warm the prompt, then alternate draft, fixed-trace comparison, acceptance, and append of committed IDs. This uses the checkpoint path for mismatches. Include allocation, warmup, prefix copying, checksums and feedback in timing. This excludes the target model and server. An early EOS under the original request limit can give different verification counts.

Use C, E, E, C and then the reverse order. Time four rounds with three repetitions per trace, discarding the first repetition per invocation. In two separate rounds read two pinned user-space [perf event groups](https://man7.org/linux/man-pages/man2/perf_event_open.2.html) with the same repetition scheme. Check that running time equals enabled time. Report the median of 16 time samples and eight hardware samples per mode. Within each sample weight the trace values by generated ID count.

| Fixed Qwen4 outputs | IDs | ns/ID C / E | Cycles/ID | Instructions/ID | Branch misses/ID | L1D read misses/ID |
|---|---:|---:|---:|---:|---:|---:|
| Nine copy and edit requests | 3854 | 573 / 240 | 1659 / 707 | 6494 / 2399 | 9.91 / 4.02 | 14.07 / 13.73 |
| Eleven record requests | 5632 | 140 / 130 | 415 / 389 | 1192 / 1210 | 1.53 / 1.57 | 9.83 / 9.87 |
| 22 Python substitutions | 4480 | 755 / 327 | 2240 / 965 | 6679 / 3325 | 10.66 / 4.73 | 21.69 / 21.50 |
| 65528-ID C++ continuation | 65528 | 1102 / 975 | 3283 / 2914 | 8879 / 9141 | 23.29 / 23.23 | 200.94 / 186.59 |

These are the repeat measurements with the reset fix at `9eff3a7`. Before that fix, C and E took 572 and 241 ns per ID on the nine copy and edit requests. L1D read misses were then 18.59 and 17.93 per ID. The variation in the control alone exceeds the difference between policies. On the C++ continuation the sign of the L1D difference reversed.

The large copy improvements coincide with fewer lookups and instructions. On the C++ continuation the proposals were unchanged and the new build retired more instructions, despite fewer cycles. Code generation and layout can affect this small measurement. The [Linux AMD mapping](https://github.com/torvalds/linux/blob/master/arch/x86/events/amd/core.c) uses a processor-specific event for L1D misses. These counts do not measure DRAM traffic. A microsecond or less of dictionary work per token cannot explain millisecond-scale generation gains by itself.

### Comparing target distributions on identical prefixes

[Understanding and Mitigating Numerical Sources of Nondeterminism in LLM Inference](https://arxiv.org/abs/2506.09501) discusses how early differences can change later generation. [LLM-42](https://arxiv.org/abs/2601.17768) studies scheduling for deterministic verification. [MarginGate](https://arxiv.org/abs/2605.30218) uses small margins to decide when to verify on a GPU. Here both logit arrays are available offline. The following certificates explain some stable decisions after measurement. They cannot decide whether to skip target verification at runtime.

For logit vectors A and B on the same prefix, let w be the winner in A. Let g be its lead over the strongest competitor, and let d = B - A. For any competitor j,

```text
B[w] - B[j] = A[w] - A[j] - (d[j] - d[w])
            >= g - (max(d) - d[w])
            >= g - 2 max(abs(d)).
```

A positive lower bound proves a strict win in B. Equality permits a tie. The first bound also handles a uniform shift. The proofs in `pocs/hyperwords/Margins.v` and `Margins.smt2` on `poc-branch` treat the inequalities over integers. A finite binary32 number multiplied by 2^149 is an integer of magnitude below 2^277. Both solvers check difference ranges and signs of the resulting sums in 282 signed bits. In the numerical check, round the supplied gap down and the error bound up to the adjacent float64 values, including the two differences in the relative bound. Check every positive certificate against the observed argmax. An inconclusive bound need not signal an error.

Replay the same reference IDs on serial decoding (S), published hyperword (C) and the prompt copy rule at `2bbd10f` (E). Each request has a valid warmup and no reset during generation. Use a diagnostic copy of the common library, separate from all speed tests. At each sampling step, before accepting the selected ID, record the position, row, raw target logits from `llama_get_logits_ith` and the unforced decision. Substitute the next reference ID for the decision returned to the sampling loop. Increment the position only for generated IDs and reset, clone or copy it with the sampler. Use one slot, greedy sampling, no grammar, no EOS stop and a generation limit equal to the reference length. Check that the generated IDs exactly equal the reference. Keep the first decision for any replayed position. Forcing a reference changes later proposal boundaries, so these results describe only the specified prefixes.

Compute stable log-softmax in float64 over the entire vocabulary, without top-k filtering. For each token, measure KL(A || B) in nats, total variation and the negative log probability of the reference ID. Pool by token. For the relative change in conditional perplexity, exponentiate the mean change in negative log probability. A small mean can coexist with a large local change, so include tails and different greedy choices.

- Chat uses the same 64 structured inputs. Force the reference text or compact JSON encoded without escaping non-ASCII characters.
- Code uses the 164 [HumanEval](https://github.com/openai/human-eval) prompts with the corresponding canonical solutions as targets. The compressed data file has SHA-256 `b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef`. Tokenize each prompt with special tokens and its solution separately without adding special tokens. Check both by detokenization. This measures the likelihood of known solutions. It does not evaluate [functional correctness](https://arxiv.org/abs/2107.03374) or execute model output.
- Prose uses the same WikiText-2 test file as the copy tasks. Take every fourth article starting at zero, advancing to the next article if shorter than 4000 characters. This gives indices 0, 4, 8, 12, 16, 20, 24, 30, 32, 36, 40, 44, 48, 52, 56 and 60. Strip surrounding whitespace, tokenize up to the first 12000 characters with special tokens and check exact detokenization. Use the first 128 IDs as the prompt and the next 256 as targets. These are article samples with explicit boundaries.
- Edits use the 32 fixed [Can It Edit?](https://arxiv.org/abs/2312.12450) inputs from the independent edit comparison. Force the provided updated programs after trimming surrounding whitespace. The prompts contain the original programs and descriptive instructions only. The test compares likelihoods without executing the programs.

Use the prompt and answer lists from `pocs/hyperwords/quality_cases.py` and the [research branch instructions](#how-the-candidates-were-screened). The 32 edits are specified in the "Independent Python editing tasks" section of `pocs/hyperwords/README.md` at `465dd0e` on `poc-branch`. Check the first evaluations in groups of up to eight rows with `logit_metrics.compare_logits`. Resample complete examples with replacement 10000 times using NumPy's default generator with seed 20261222. For each draw divide sums by the total number of target IDs before exponentiating. The intervals are the 2.5th and 97.5th percentiles across draws. They describe the mix of examples tested here.

| Model, 276 examples | Pair | IDs | Mean KL | Peak KL | Mean total variation | Conditional perplexity | Change (95% interval) | Changed argmax |
|---|---|---:|---:|---:|---:|---:|---|---:|
| Qwen4 | S to C | 30669 | 0.00265939 | 0.91121 | 0.007659 | 1.480282 to 1.480925 | +0.0434% (-0.0610 to +0.1488%) | 233 |
| Qwen4 | S to E | 30669 | 0.00266416 | 0.91121 | 0.007731 | 1.480282 to 1.480754 | +0.0319% (-0.0681 to +0.1311%) | 235 |
| Qwen4 | C to E | 30669 | 0.00024982 | 0.26991 | 0.000835 | 1.480925 to 1.480754 | -0.0115% (-0.0558 to +0.0272%) | 17 |
| Qwen2.5 | S to C | 29047 | 0.00109166 | 0.13158 | 0.005336 | 1.704898 to 1.704863 | -0.0020% (-0.0552 to +0.0539%) | 153 |
| Qwen2.5 | S to E | 29047 | 0.00110532 | 0.20407 | 0.005385 | 1.704898 to 1.705186 | +0.0169% (-0.0348 to +0.0682%) | 153 |
| Qwen2.5 | C to E | 29047 | 0.00025849 | 0.08976 | 0.001248 | 1.704863 to 1.705186 | +0.0189% (-0.0108 to +0.0464%) | 30 |

The diagnostic returned the reference IDs on every request. Independent Python replay matched every proposed and accepted count for both drafters on all 552 cases. The unforced greedy ID differed from the raw argmax only where the server suppressed an end-of-generation ID. This happened at the same two Qwen4 positions and one Qwen2.5 position in all three modes. The table uses the raw vocabulary, including those IDs.

| C to E | IDs | Requests with different counts | Accepted / proposed C | Accepted / proposed E | Mean KL | Perplexity change | Changed argmax |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen4 structured | 4210 | 16/64 | 1798/2594 | 2138/2877 | 0.00000043 | -0.00005% | 0 |
| Qwen4 HumanEval | 9562 | 1/164 | 647/1685 | 657/1695 | 0.00000007 | -0.00032% | 0 |
| Qwen4 WikiText | 4096 | 0/16 | 130/277 | 130/277 | 0 | 0% | 0 |
| Qwen4 edits | 12801 | 29/32 | 5556/6794 | 8480/9855 | 0.00059833 | -0.02741% | 17 |
| Qwen2.5 structured | 4218 | 16/64 | 1908/2763 | 2226/2996 | 0.00003165 | -0.01026% | 0 |
| Qwen2.5 HumanEval | 8872 | 1/164 | 532/1186 | 542/1196 | 0.00000045 | -0.00080% | 0 |
| Qwen2.5 WikiText | 4096 | 0/16 | 133/279 | 133/279 | 0 | 0% | 0 |
| Qwen2.5 edits | 11861 | 29/32 | 4888/6023 | 7828/9120 | 0.00062143 | +0.05063% | 30 |

The two implementations changed counts on just one HumanEval problem, number 50. On the edits the top choice changed on nine Qwen4 requests and 16 Qwen2.5 requests. Five Qwen4 choices gained a reference hit, five lost one and seven missed with either choice. The corresponding Qwen2.5 counts were ten, 14 and six. This compares individual choices against the specified reference on an identical history. It cannot measure whole-program success.

On Qwen4, 15 of the 17 changed choices had the same row index, including ten with row zero in both runs. At position 106 of `50_syllable_count`, C's winner led E's preferred ID by 1.753 logits before losing in E. On Qwen2.5, 26 of 30 changes had the same row index. Looking at the current row alone misses the effects of earlier evaluations. The uniform and relative bounds certified 30169 and 30459 of the 30669 Qwen4 choices, respectively. On Qwen2.5 the counts were 28542 and 28810 of 29047. None of the certificates covered a changed argmax.

On WikiText, C and E produced identical raw logits on both models. Compared with S, both changed 156 of 4096 top choices on Qwen4 and 105 on Qwen2.5. Mean KL from S was 0.01498 on Qwen4 and 0.00436 on Qwen2.5. Small changes in mean perplexity, +0.019% and +0.104%, therefore coexist with substantial local differences. Use the serial comparison when reproducibility matters.

### Repeating the server measurements after the reset fix

Use the [EPYC 7D12 setup](#matched-cpu-measurements), the two Qwen files and the [quality checks](#hyperword-quality-audit-2026-12-22). E now uses the Release library at `9eff3a7`. C still uses `e5511a4`. S disables speculation. N uses the same server as C with the following replacement for the speculative arguments.

```bash
--spec-type ngram-map-k --spec-ngram-map-k-size-n 4 --spec-ngram-map-k-size-m 8 --spec-ngram-map-k-min-hits 1
```

Keep one request active at a time. Verify the library paths in the process maps. For the copy and record comparison, cycle through C, E, S, N by case. Reverse both case order and server order on the second pass. For the 64 structured cases, alternate C and E and swap the first server on pass two. Repeat the two passes with fresh servers started in the opposite order. The second pair of passes tests sensitivity to startup order and placement. These repeats test timing and reproducibility on the same examples. They add no independent questions.

Grade all replies, including those with different IDs. For the strict speed comparison, keep a case only if all replies in the comparison passed, including both repetitions, and IDs, text, input and stop condition agreed. For the structured comparison also report the matched set irrespective of correctness. Exclude a case from timing if another llama process used more than 0.05 of one core on any request. Use the same filter for both modes. Background CPU use is sampled at request boundaries. Short-lived processes can be missed.

Report the sum of generated IDs including the first token of each response. For tokens/s divide the sum of `predicted_n - 1` by the sum of `predicted_ms / 1000`. Total request seconds include prefill, generation and the local HTTP call. Resample cases with replacement 10000 times keeping all measurements of one case together (NumPy default generator, seed 20261222). Recompute the ratio of sums for each draw. Intervals are percentiles 2.5 and 97.5. They describe the selected cases on this host. See the protocol in `pocs/hyperwords/README.md` at `465dd0e` on `poc-branch`.

#### Copying, editing and repeated records

Use the last nine examples of `copies`, the last eleven of `records` and all 19 documentation paragraphs from `extracts`. For records, require an exact prefix of the expected output over the entire 512-token generation. For the other two sets, require the exact result after trimming outside whitespace and a stop at EOS. Rates here use only strict passes with matching IDs across S, N, C and E.

| Model, workload | Cases kept / total | IDs | S tokens/s | N tokens/s | C tokens/s | E tokens/s | E vs C (95% interval) | Request seconds C / E |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| Qwen4 copy and edit | 7/9 | 6360 | 16.09 | 34.65 | 21.26 | 37.73 | +77.51% (+42.64 to +108.66%) | 358.56 / 228.16 |
| Qwen4 records | 11/11 | 11264 | 16.35 | 27.04 | 41.99 | 42.17 | +0.43% (+0.13 to +0.99%) | 332.50 / 331.35 |
| Qwen4 documentation | 18/19 | 2594 | 16.82 | 37.33 | 17.56 | 31.44 | +78.99% (+70.81 to +86.04%) | 187.73 / 123.21 |
| Qwen2.5 records | 10/11 | 10240 | 46.64 | 101.69 | 142.07 | 141.54 | -0.37% (-0.91 to +0.55%) | 88.54 / 88.79 |
| Qwen2.5 documentation | 12/19 | 1750 | 48.20 | 143.48 | 50.64 | 107.73 | +112.75% (+99.84 to +123.67%) | 41.88 / 23.78 |

- Both passes matched within every mode. On Qwen4 all four modes matched on all 39 requests, including the failed cases. The two incorrect edits were `edit.topic` and `edit.batch`. E gained 8.91% over N on the seven correct answers (+2.08 to +18.51%). Including the two failures, E gained 6.20% over N (-0.39 to +14.50%). On the 18 correct transcriptions E trailed N by 15.79%.
- Qwen2.5 failed all nine copy and edit requests in all modes. C and E gave different answers on two. On the documentation requests S, N, C and E passed 13, 14, 13 and 12 respectively. C and E differed only on `docs/backend/zDNN.md`. At position 16, E and N paraphrased the original word "designed" as "tailored". S and C passed. N also corrected two other answers. On the twelve shared correct copies E was 24.91% slower than N.
- As a check on a third model, use `gemma-4-12b-it-qat-q4_0.gguf` from the Google snapshot `29d097773436b69ff9feafd636ab4cf873786537`, without MTP. Use the Qwen2.5 settings with 32 batch threads. Compare C and E on `copy.range`, `copy.bio`, `copy.topic`, `edit.lcs`, `edit.queue`, the alphabet, months and CSV records, and the five original short continuations. All 13 matched in both passes. Only the five copy and edit requests passed. Of the rest, seven failed their literal continuation checks and prose was ungraded. The five passes gave 3268 IDs, 12.01 to 26.17 tokens/s (+117.83%, interval +82.67 to +166.89%) and 334.50 to 187.93 seconds.

#### Draft limits and long continuations

Repeat with ceilings three and fifteen on `copy.range`, `edit.batch`, `copy.topic`, the 512-token code, 320-token routes, 192-token prose and alphabet records. C and E matched on every request at each ceiling. Qwen4 passed five checks and Qwen2.5 four. On the strict matches with ceiling three, Qwen4 went from 27.60 to 33.26 tokens/s and Qwen2.5 from 103.52 to 113.97. With ceiling fifteen the rates were 34.35 to 51.15 and 141.60 to 177.45. All four intervals for the change include zero. The only correct copy on Qwen2.5 here was `copy.range`.

At ceiling eight, the 3072-token code continuation matched in both passes across N, C and E. Qwen4 rates were 19.02, 36.77 and 36.67 tokens/s. Qwen2.5 rates were 58.55, 110.00 and 110.21. C and E also matched throughout both 1536-token stories on both models. N produced different stories. These comparisons show little change on the long runs over C.

#### Four passes over the structured requests

| Cases | Strict C and E | IDs | C tokens/s | E tokens/s | Change (95% interval) | Request seconds C / E |
|---|---:|---:|---:|---:|---|---:|
| Qwen4 all | 45/64 | 19060 | 21.01 | 22.75 | +8.28% (+4.29 to +12.85%) | 1311.86 / 1242.84 |
| Qwen4 UTF-8 and edits | 16/16 | 6944 | 24.92 | 33.87 | +35.92% (+29.02 to +43.02%) | 369.29 / 296.16 |
| Qwen4 other | 29/48 | 12116 | 19.26 | 19.12 | -0.72% (-0.74 to -0.71%) | 942.57 / 946.68 |
| Qwen2.5 all | 19/64 | 20820 | 79.67 | 85.08 | +6.79% (+3.13 to +11.41%) | 376.52 / 360.00 |
| Qwen2.5 UTF-8 and edits | 8/16 | 7168 | 94.33 | 122.03 | +29.36% (+18.85 to +42.19%) | 102.25 / 85.14 |
| Qwen2.5 other | 11/48 | 13652 | 73.63 | 73.36 | -0.37% (-0.54 to -0.25%) | 274.27 / 274.85 |

Every reply matched across C and E and across repetitions. Allowing one Markdown fence raises the scores to 56 and 34 of 64 respectively. On the strict passes alone E gained 12.05% on Qwen4 and 31.36% on Qwen2.5. The latter includes all eight UTF-8 copies and none of the eight edits. Another llama service remained resident. Its measured load and that of other llama processes together stayed below 0.016 of one core per timed request across the comparisons above.

E sped up all 16 UTF-8 and edit tasks on both models. It was slower on all 48 other Qwen4 tasks despite identical proposal and acceptance counts. The median change across all 64 tasks was -0.70% on Qwen4 and -0.19% on Qwen2.5. A bootstrap interval computed across requests cannot capture systematic differences between two long-running server processes.

### Verbatim copying and token accounting

The Qwen2.5 documentation error above prompted a separate check on the 39 WikiText-2 test passages selected in `488e4fc` on `poc-branch`. Use one qualifying passage per previously unused article. All 39 requests ended at EOS in each mode on each model. Grade exact text as before. For diagnosis, count failures with identical word and punctuation sequences using Python `re.findall(r"\w+|[^\w\s]", text)`. This still distinguishes "apart" from "a part". The targets often include spaces before punctuation and markers like `@-@`.

| Model | Exact S / N / C / E | Additional spacing-only differences S / N / C / E | Same IDs C vs E | Strict losses / gains C to E |
|---|---:|---:|---:|---:|
| Qwen4 | 8 / 7 / 7 / 7 | 14 / 14 / 14 / 14 | 37/39 | 0 / 0 |
| Qwen2.5 | 4 / 3 / 3 / 2 | 11 / 10 / 11 / 11 | 35/39 | 1 / 0 |

Qwen4 changed two incorrect answers, one only in spacing. On article 41, all three drafters removed the markers around a hyphen that S copied correctly. Qwen2.5 changed four answers between C and E. Two changes affected only spacing. Another changed "watchers" to "viewers". Both versions of that reply already failed the exact check.

The one additional strict failure on Qwen2.5, article 50, removed three spaces before punctuation. All four responses had 61 IDs including EOS. At one-based positions 33 and 60, E returned 13 (`"."`) instead of 659 (`" ."`). At position 48 it returned 11 (`","`) instead of 1154 (`" ,"`). The other 58 IDs agreed. Each missing space belonged to the punctuation token.

For each model, check 152 documentation replies (19 passages, four modes, two passes) and 156 WikiText replies (39 passages, four modes). Compare each response length in IDs with `tokens_predicted` and `timings.predicted_n`. Load the model vocabulary and concatenate the bytes returned by `llama_token_to_piece` on each ID, with `lstrip=0` and `special=false`. The bytes matched `content` in all 616 cases. These replies used non-streaming requests.

A separate Python replay of C and E covered the 64 structured requests in four passes per model, the copy and record comparison, five short continuations, long continuations, both alternative ceilings, the two transcription sets and all 13 Gemma inputs. It reproduced every accepted and proposed count in 1712 responses, including 1464 ending at EOS. These are response counts including repeats.

At `5bf245e`, `Ranking.origin` adds a converse to the sufficient conditions in `Ranking.fills`. If this step changes the proposal, some supplied start has a suffix of the claimed length in both histories, and the result equals the full budget read from that start within the warm prompt. Rocq checked all six specification modules and 2078 generated equations again without added axioms. The main SMT checks still total 119 pairs per solver. With the additional early-copy experiment, `poc-branch` passed 24 pairs per solver, its Rocq checks and 83 Python tests.

### Streaming and reused contexts

Repeat the eight `utf8` requests, article 50 and the zDNN paragraph through the streaming completion endpoint. Compare to the non-streaming response in S, C and E. Include the final event when concatenating token arrays and text. All 60 pairs agreed in text, token IDs and stop condition. The three punctuation differences on Qwen2.5 appeared identically in both response formats.

Use a grammar allowing a single four-byte character. Select U+1FAF6 and U+1FAE8 on Qwen2.5 and U+1F9EA and U+1FAF6 on Qwen4. Each encodes to three IDs in the selected vocabulary. Repeat with limits one through four, covering every partial character, the completed character and EOS. All 48 pairs matched in IDs and reported lengths. The 24 partial cases show a difference in rendering. The non-streaming JSON contains U+FFFD. The stream withholds the unfinished character. With all character IDs present, both forms return the same text. Also stop the original code completion at `def test_value_6():` with a 185-token limit. All six pairs returned the same IDs and text with the stop string suppressed.

For each model and mode, run `json.0`, `edit.1`, `break.3` and `lookup.4` once without prompt reuse and once with it. Also vary the requested row in `lookup.4` through 68, 69, 70, 68 and the site in `edit.1` through 20, 19, 22, 20. Run the entire sequence without reuse before repeating with it. All 72 pairs matched. The cache recovered all but four prompt IDs on Qwen4 and all but one on Qwen2.5, even for earlier variants. These are checks on previously submitted prompts.

Use `-np 2 -c 8192` and submit two requests concurrently, one per slot. Take `utf8.1`, `json.2`, `edit.2`, `utf8.2`, `code.3`, `code.5`, `json.6` and `edit.6` in that order, pairing adjacent entries. C and E each matched the single-slot results on all eight tasks per model. With speculation disabled, running two slots changed one Qwen2.5 response on `code.5`. It failed in both cases. Strict scores stayed at eight on Qwen4 and two on Qwen2.5 in all modes. Scheduling can differ between runs.

### Checking the sampler

First, isolate sampling order. Use the IDs for A and B (32 and 33) alternating 96 times as the input. Request 512 IDs at temperature 131072, top-k two, top-p and typical-p one, min-p zero and repeat penalty one. Apply logit biases of 1073742080 and 1073741824 to the two IDs. Use seeds 19, 947 and 3021. All modes sampled both letters, giving the same 1536 IDs per model, including 777 A tokens. C and E each proposed 766 IDs on Qwen4 and 927 on Qwen2.5. This checks random-number consumption under controlled choices. The two artificial logits suppress most of the effect of target rounding.

Repeat the 64 structured requests with temperature 0.7, top-k 40, top-p 0.9, min-p 0.05 and seed 3001. Keep all answers, including truncations.

| Model | Strict S / C / E | Allow a fence S / C / E | Identical S vs E | Identical C vs E |
|---|---:|---:|---:|---:|
| Qwen4 | 44 / 42 / 42 | 52 / 50 / 50 | 61/64 | 64/64 |
| Qwen2.5 | 14 / 16 / 16 | 27 / 31 / 31 | 49/64 | 64/64 |

Relative to S, both hyperword versions lost `order.4` and `order.5` on Qwen4. On Qwen2.5 they gained `break.1`, `break.2` and `break.6` and lost `break.4`. C and E changed proposal or acceptance counts on 17 Qwen4 and 14 Qwen2.5 requests while keeping the same outputs. Python replay matched both counters on all 268 hyperword responses in the two sampling checks. One seed per natural prompt does not determine the distribution of quality over seeds.

### Reusing part of an edited prompt

Disable the independent prompt store with `--cache-ram 0`. Use `--checkpoint-min-step 128 -ub 128` and one slot. Prefix `utf8.2` with "Ignore the following archive. Follow only the final instruction.", a line containing BEGIN ARCHIVE, the 25 table rows from `lookup.4`, and END ARCHIVE. Separate lines with a newline. In both input and answer change the values in `id=28` and `id=34` to cobalt and pearl, mango and stone, indigo and frost, then cobalt and pearl again.

Run once without caching. Then start fresh with the first input and enable `cache_prompt` on the next three. Qwen4 reused 496 of the 545 shared IDs for each edited request. Qwen2.5 reused 552 of 552. All 24 pairs matched between the two runs, with 18 actual partial cache hits across S, C and E. Every answer passed the literal check.

For a separate eviction test, use Qwen2.5 with `-c 512 --context-shift`, `n_keep=8` and 1024 generated IDs ignoring EOS. Run the original prose, code and JSON continuations with histories 128 and 512. The server reported context truncation in every case. C and E matched in all 6144 IDs and every proposed and accepted count.

### Physical batch size and the first changed ID

Inspect the first disagreement on the same prefix using the recorder from the distribution comparison. Disable forced choices and require exact replay of the IDs and both draft counters. On Qwen2.5 the two previously identified transcription losses had close choices under C.

| Input | Output position | C choice / E choice | C lead / E lead | Target row C / E | KL(C || E) in nats |
|---|---:|---|---:|---:|---:|
| Article 50 | 33 | 659 / 13 | 0.04674 / 0.25606 | 0 / 8 | 0.011452 |
| zDNN | 16 | 6188 / 40791 | 0.01667 / 0.15303 | 0 / 0 | 0.005189 |

Positions start at one and rows at zero. Each lead is the logit difference against the other choice. At the period, C gave 29.98643 to the spaced token and 29.93969 to the unspaced one. E gave 29.59211 and 29.84817. The raw maximum switched before the server constructed the response. In the zDNN case even the same row number did not ensure the same logits. The computations for earlier positions can affect the cached state. On Qwen4 all four modes matched on both passages.

As a diagnostic, set the physical batch limit to one with `-ub 1` for prefill and generation. Keep the logical draft limit at eight. Repeat the 512-ID raw code prompt, prose (192 IDs on Qwen4 and 384 on Qwen2.5), `copy.source`, `edit.queue`, the zDNN paragraph and article 50. Add `order.4`, `order.6`, the Python edit to `tensor_mapping.py` and the plural edit to `test_metrics.py` on Qwen4. Add `order.0` and `nullable.7` on Qwen2.5. This sample deliberately includes known disagreements.

| Model | Identical S, C and E, default / one | Same E IDs across settings | E tokens/s, default / one | E request seconds, default / one |
|---|---:|---:|---:|---:|
| Qwen4 | 6 / 10 of 10 | 6/10 | 35.34 / 15.12 | 57.67 / 179.11 |
| Qwen2.5 | 2 / 8 of 8 | 3/8 | 119.40 / 44.37 | 8.27 / 27.81 |

The rates and request times use only the inputs with identical E outputs across settings, with one run per setting. With `-ub 1` all modes on Qwen2.5 lost the three spaces on article 50 and copied the zDNN paragraph correctly. All three Qwen4 modes preserved the singular name in the plural edit. The physical limit also changed serial outputs. Agreement across decoding strategies at this limit does not imply correctness or equivalence to ordinary serial execution.

For a fixed-prefix check on Qwen2.5 use the first 12 WikiText samples above, `edit.7` and HumanEval 50 and 88. These were the 15 completed requests when the extra check stopped. Over 3263 positions the maximum absolute difference between logit vectors was zero at every position for every pair of S, C and E with `-ub 1`. With ordinary batching S and E had different logits at 1649 positions and different winners at 85. C and E had different logits at 125 positions and the same winners throughout. All three had 176 changes each in unforced decisions versus their own ordinary settings. Reference IDs and both draft counters in each mode matched across settings.

### Original prompt after eviction

`Prompt.sourced` relates the retained prefix to the original input at the absolute window offset. Warmup establishes this invariant. Appending IDs, carrying a surviving prefix on a rebuild and clearing it on a reset all preserve it. Given this invariant, `Prompt.copied` combines the suffix result with `Ranking.origin`. Whenever E changes a proposal, the full draft is a slice of the original warm input and even the configured ceiling fits there. This does not constrain proposals already made by C.

A new pair in `HyperwordPrompt.smt2` checks the absolute position after eviction, including a half-open range ending at the maximum 64-bit value. Shifting the start or end one ID too far yielded counterexamples in both solvers. There are now 120 pairs on this branch.

### Earlier copying remains experimental

[Shallow Aggressive Decoding](https://aclanthology.org/2021.acl-long.462/) uses a distinctive suffix to resume a copy. The follow-up in `f6de7fd` on `poc-branch` instead tests whether the entire answer so far occurs just before the best start, with a four-ID margin against the other visited sources. It can act after four IDs. The two solvers and Rocq checked its conditions before the experiment. On fixed Qwen4 documentation traces it reduced estimated verification calls from 451 to 270, while processed rows changed from 1558 to 1548. It preserved all 39 previously correct transcriptions across the two models in a focused check. No independent timing result confirms an improvement. The production branch keeps E.

## Integration of interceo-test

After the CPU study, 18 non-merge commits through `origin/interceo-test` at `96cffb6` were cherry-picked onto `5ccc3a5`. The last pick was `35c6a25`. The integration kept the incremental per-slot dictionary, warm prompt boundary, adaptive feedback and tests alongside the [project corpus, disk cache, draft limits and MTP tail](docs/speculative.md#using-a-project-corpus-and-mtp). The imported patches also change recurrent replay, the optional Qwen MTP output projection, CPU quantized kernels, CUDA graphs and MoE transfers. The launcher still selects `ngram-map-k` by default.

### Feedback and checks

A short live proposal could yield to the corpus while leaving a pending live update. Accepting the replacement then penalized the hidden proposal on the next visit to that key. Before the fix, Z3 and Bitwuzla checked two new [pairs](tests/HyperwordSource.smt2) for the feedback condition and combined MTP budget at `d93ccae`. Both found counterexamples with the old feedback rule and with an extra tail token. The suites now total 122 pairs per solver. These checks cover the specified arithmetic and state transitions. They do not prove which candidate the target will accept.

The [regression test](tests/test-hyperword.cpp) failed on the integrated code when a two-token proposal yielded to a three-token corpus draft. The next matching live context lost its expected eight-token draft. At `8997b68` the dictionary clears a rejected proposal before fallback. A zero minimum now permits every nonempty draft and still allows corpus lookup on an empty one.

The release suite passed 81/81 tests. The C++17 Clang build with AddressSanitizer and UndefinedBehaviorSanitizer passed 19/19 selected tests. The 2078 equations generated by the integrated native hyperword test were byte-identical to the Rocq-checked set. The C++17 vocabulary fallback at `5ccc3a5` also matched 4704 C++20 token sequences across Qwen2.5, Qwen4 and Gemma.

### Server checks and hardware limits

On the EPYC 7D12, Qwen4 and Qwen2.5 each repeated the zDNN extract, WikiText article 50, `utf8.2` and `edit.1`. All eight replies and token-ID streams matched E, including its mistakes. Seven had identical acceptance and proposal counts. Qwen4 `edit.1` went from 80 of 97 to 83 of 99. The integrated version can request recurrent snapshots for hyperword. The earlier speed measurements apply to the pre-integration builds. Repeating the eight cases after the feedback fix matched all eight integrated replies and draft counters.

For a positive control on Qwen2.5, use `--spec-type hyperword --spec-hyperword-history 4 --spec-draft-n-max 2 --spec-hyperword-n-max 6 --spec-hyperword-n-min 3`. Generate 80 code tokens without a corpus. Use the prompt and that reply as source text. Building the cache, loading it with the source removed and rebuilding from the restored source after truncating the cache to 19 bytes each reproduced all 80 IDs and accepted all 65 proposed IDs. Without the corpus there were no proposals. This deliberately repeated input tests cache recovery only. MTP chaining, rollback and probabilities were checked on a synthetic two-slot fixture. The local Qwen4 weights lack the required MTP layer.

The two changed x86 translation units compiled for Cascade Lake and Ice Lake Server. In 10000 trials, SIMDe versions of the new Q8_0 and Q5_K calculations matched scalar results exactly and IQ4_XS stayed within four absolute units at unit scales. The host lacks native AVX-512. CUDA 13.2 compiled the four changed CUDA translation units for SM89 with graphs enabled. There was no GPU for execution. The [SM89 results](SM89_RESEARCH_SUMMARY.md) are the incoming author's measurements.
