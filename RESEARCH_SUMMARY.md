# CPU inference and model research on `mz32-devel`

The original study covered the 160 commits and 147 changed files from `origin/HEAD` (`origin/master` at `06e5baa`) through `b054161`, with author dates from December 14 to 20, 2026. The [AVX2 follow-up](RESEARCH_HISTORY.md#production-avx2-kernels-2026-12-20) includes the production results and test limits. The [pipeline follow-up](RESEARCH_HISTORY.md#ssse3-bounds-and-default-avx2-pipeline-2026-12-20) covers the default AVX2 schedule, SSSE3 fix and generation measurements. The [research log](RESEARCH_HISTORY.md) contains the detailed runs and reproduction commands. [Administrator settings](USER_ACTIONS.md) and [local presets](run-fastest.sh) describe the tested host.

**On the current NPS4 boot, Qwen4 generation peaked at 18.18 t/s with 16 split workers in the tested range.** The [latest tests](#nps4-with-default-kernel-settings) favor interleaving memory across the two populated nodes and leaving IRQ routing alone. Earlier measurements found a 17.2% gain from splitting experts with worker order held constant. On an already split model, adaptive binding recovered most of the throughput lost to a competing process. The syscall work cut kernel entries by 96.67% with little change in generation speed.

Most measurements used one AMD EPYC 7D12, 32 physical cores, 64 hardware threads, 251 GiB RAM and the native AVX2 CPU backend. Rates are tokens per second (t/s) unless stated otherwise. Each comparison has its own baseline. Adding the percentages would double-count changes.

The [early comparison with `06e5baa`](RESEARCH_HISTORY.md#checkpoint-5-real-35b-moe-validation-qwen4-35b-a3b-uncensored-q4_k_m-2026-12-14t223336z) tested only the first vocabulary and matrix-vector changes. The [matched three-revision comparison](RESEARCH_HISTORY.md#original-master-rebased-upstream-and-branch-on-the-same-host) used 32 pinned workers, interleaved RAM and no expert split. Qwen4 on the branch reached 127.55 prompt and 15.74 generation t/s. That was **+13.71% and +3.51% over original master** (`06e5baa`), and **+13.22% and +4.09% over rebased upstream** (`f8de657`). Both pairs improved in each comparison.

## Follow-up review

The [final review](RESEARCH_HISTORY.md#final-review-and-repository-status-2026-12-20) covers the follow-up from `2233690`, including two callback fixes. All 81 Release tests and 1,838 CPU routed matrix cases passed. The four listed weight files matched the starting build on 17,953,920 FP32 logits. The rebuilt Qwen4 split preset reached 124.46 prompt and 17.60 generation t/s in a final empty-context check.

Use [the placement controls](RESEARCH_HISTORY.md#nps2-control-for-the-next-boot) to compare like workloads. The [NPS4 boot results](RESEARCH_HISTORY.md#physical-nps4-boot-with-two-populated-nodes-2026-12-20) include the actual memory map and measured rates. The [branch and library audit](RESEARCH_HISTORY.md#local-branches-and-builds) explains why both reference branches and the active 1.2.0 libraries remain in place. [Related upstream work](RESEARCH_HISTORY.md#related-upstream-work) is tracked separately.

## CPU data flow after the rebase

The [data flow study](RESEARCH_HISTORY.md#cpu-inference-data-flow-and-workspace-2026-12-20) follows a request from GGUF storage through graph allocation, layer state, sampling, rollback and teardown. It compares the rebased branch at `d448de1` with the changes through `5d7a199`. The [Rocq model](tests/InferenceData.v) represents buffer ownership, pending reads, persistent state and scratch usage. The runtime changes are active by default.

- **Decode workspace** fell from 8,399,936 to 25,600 requested bytes on Qwen2.5 at 256 KV rows, and from 16,781,696 to 100,352 on Qwen4. The planner skips unreachable matrix tiles and sizes attention scratch by query shape. A larger prompt allocation can remain resident.
- **Split KV attention** took 0.5-4.1% less time in 18 paired comparisons after sharing setup across heads. Separating workers' records onto different cache lines slowed one case by 9.3%, so the layout stayed unchanged. Matrix operations accounted for 78.1-95.4% of sampled graph time. The [full generation runs](RESEARCH_HISTORY.md#model-throughput-and-validation) showed no reliable speedup.
- **BF16 correctness** required two dispatch guards. Dense and routed single-vector kernels could write four bytes per two-byte output. Both now use the existing typed fallback for BF16. All 81 Release tests passed. Qwen2.5, Qwen4 and Gemma 4 matched the baseline on the tested token IDs and F32 logits, including replay after state restoration.

## Expert placement, memory and synchronization

The [quiet repeat and access controls](RESEARCH_HISTORY.md#barrier-expert-access-and-q4_0-controls-2026-12-20) put Qwen4 at 17.586 t/s with forced graph barriers and 17.610 with automatic skipping. Worker-private conversion gave 17.629 versus 17.632 t/s shared. Keep shared conversion. The corrected payload gives 48.1 logical GB/s at 17.61 t/s. In 40 pairs of Q4_K gate/up products, scattered experts cost 0.068 ms at 16 rows per worker with two barriers. Wider slices cost more. The grouped Q4_0 layout removed four line crossings per 16 payload reads and changed Gemma generation by -0.04% with pairing disabled.

The Qwen4 35B-A3B Q4_K_M runs in this table used 32 workers except for the timer test. Single-node, two-node and virtual machine tests used different setups.

| Change and control | Before | After | Interpretation |
| --- | ---: | ---: | --- |
| [One node](RESEARCH_HISTORY.md#automatic-moe-worker-placement-on-linux-x86-64-2026-12-19), scheduler vs automatic physical cores | 17.063 | 17.748 | +4.0%. The previous explicit mask reached 17.766. |
| [Two physical nodes](RESEARCH_HISTORY.md#physical-numa-expert-placement), interleaved allocations and matched worker order | 14.840 | 17.388 | +17.2% for split placement and scheduling together. The fastest unsplit order reached 15.424. |
| [Fixed vs adaptive binding](RESEARCH_HISTORY.md#adaptive-binding-with-physical-split-experts-2026-12-20), competing job on CPU 0 | 9.078 | 16.589 | On CPU 16 the rates were 9.171 and 16.851. On a quiet host they were 17.387 and 17.395. |
| [Worker timer](RESEARCH_HISTORY.md#scheduler-ticks-on-physical-cores), armed vs disabled, 28 cores | 15.076 | 15.163 | +0.58% in a same-boot control. |
| [Page size](RESEARCH_HISTORY.md#1-gib-pages-on-physical-memory), transparent huge pages vs 1 GiB HugeTLB | 16.051 | 13.974 | 1 GiB pages lost 12.9%. Keep the default `auto` policy here. |
| [Maximum polling and batched page hints](RESEARCH_HISTORY.md#2026-12-20---page-hints-and-combined-results), `--poll 100` in both builds | 17.387 | 17.474 | Decode +0.50%, prompt 116.957 to 116.025 (-0.80%). Both sample ranges overlapped. |

- **Placement.** The Linux x86-64 backend replaced the hard-coded launcher mask with topology-aware binding for eligible mixture-of-experts (MoE) graphs. It respects allowed CPUs, spreads workers across L3 groups and restores the caller's mask. When preemption costs over 2 ms and over a quarter of elapsed time, it relaxes pinning for five seconds. Split workers stay within their assigned CPU group. On one node with a competitor on CPU 0, fixed and adaptive binding reached [9.448 and 16.959 t/s](RESEARCH_HISTORY.md#qwen4-with-32-workers-and-one-competing-task-2026-12-19).
- **Memory cost.** The opt-in split partitions repacked Q4_K and Q6_K expert rows across two or four nodes. On NPS2 each node held 9,300 MiB in 120 bound regions with zero off-node pages in the snapshots. The repacked buffer grew from 14,961 to 19,161 MiB. Software selects a [NUMA node](https://docs.kernel.org/admin-guide/mm/numa_memory_policy.html). Firmware controls [channel interleaving](https://www.amd.com/content/dam/amd/en/documents/processor-tech-docs/specifications/56338-socket-sp3-platform-numa-topology-family-17h-models-30h-3fh.pdf#page=9) within each node. A [single-node first-touch test](RESEARCH_HISTORY.md#first-touch-experiment) found no consistent benefit from choosing the writer by L3 group.
- **Pages and kernels.** `GGML_CPU_REPACK_PAGES` accepts `auto`, `4K`, `2M` and `1G` for large repacked buffers. [Single-node tests](RESEARCH_HISTORY.md#page-sizes-for-repacked-cpu-weights-2026-12-19) gave 17.674, 17.758 and 17.773 t/s for 4K, 2M and auto. Split placement or an unavailable 1 GiB pool triggers a transparent huge page request. In [KVM](RESEARCH_HISTORY.md#arch-stock-and-lts-generation-difference-2026-12-19), matching preemption modes left a stock Arch kernel deficit. [Suppressing worker ticks](https://docs.kernel.org/timers/no_hz.html) closed the gap on Qwen2.5. Stock went from 31.899 to 32.310 t/s and LTS from 32.065 to 32.250. This comparison did not isolate kernel version or timer frequency by rebuilding one kernel.
- **Syscalls.** On eligible Linux OpenMP graphs, `--poll 100` reuses ggml's atomic barrier. Callbacks, cancellation and explicit wait policies retain [OpenMP synchronization](https://www.openmp.org/spec-html/5.1/openmpsu100.html). Supported Linux builds batch up to 64 merged ranges with [process_madvise](https://man7.org/linux/man-pages/man2/process_madvise.2.html) on the current process and retry incomplete ranges individually. Per generated token, futex calls fell from 2,924 to 3, prefetch calls from 16 to 1 and total calls from 3,037 to 101. Both 23-step runs had 264 minor faults and zero major faults. Maximum polling keeps workers busy and remains opt-in.

The [NPS2 control](RESEARCH_HISTORY.md#nps2-control-for-the-next-boot) gave **98.42 versus 127.33 prompt t/s** and **15.69 versus 17.65 generation t/s** on Qwen4 with ordinary distribution versus split expert placement. With splitting active, prompt processing at 4,096 and 12,288 existing tokens measured 109.89 and 102.18 t/s. Compare the same cache depth before attributing changes to the kernel.

### NPS4 on the EPYC 7D12

The [physical boot](RESEARCH_HISTORY.md#physical-nps4-boot-with-two-populated-nodes-2026-12-20) exposed four CPU nodes. Only **nodes 1 and 2 have RAM**. The launcher can now split expert rows between those nodes while using all 32 physical cores. The backend pairs CPUs from nodes 0 and 1 with RAM on 1, and CPUs from 2 and 3 with RAM on 2. The four-way layout has passed KVM tests. Testing it on hardware needs RAM in all four quadrants.

The [NPS4 correctness checks](RESEARCH_HISTORY.md#nps4-correctness-and-fallback-checks) found zero misplaced pages before and after generation. Qwen4 and GLM-5.3 Flash matched the original CPU library on all 7,601,920 FP32 logits tested. The [proofs](RESEARCH_HISTORY.md#two-memory-targets-and-four-cpu-groups) cover worker ordering and list bounds.

| Boot and placement | Existing tokens | Prompt t/s | Generation t/s |
| --- | ---: | ---: | ---: |
| NPS2, split across 0 and 1 | 0 | 127.33 | 17.65 |
| NPS4, ordinary distribution | 0 | 97.19 | 15.90 |
| NPS4, split across 1 and 2 | 0 | 125.29 | 17.36 |
| NPS4, split across 1 and 2 | 4,096 | 106.89 | 15.12 |
| NPS4, split across 1 and 2 | 12,288 | 99.24 | 14.55 |

The [two paired comparisons](RESEARCH_HISTORY.md#measured-placement-on-memory-nodes-1-and-2) on this boot favored the split over ordinary distribution by 28.9% for prompt processing and 9.2% for generation on average. These gains include CPU binding. The earlier NPS2 split was about 1.6% faster at zero depth. The kernel changed from 7.3.8 to 7.3.9 between boots. Use the [repeat procedure](NPS4_CONTINUATION.md) with the same kernel to isolate the firmware setting.

In a [second comparison](RESEARCH_HISTORY.md#strict-pinning-on-the-32-physical-cores) against strict pinning on the same 32 physical cores, the split raised generation from 15.91 to 17.25 t/s (+8.4%) and reduced prompt speed from 128.18 to 123.92 t/s (-3.3%). These are Qwen4 `llama-bench` results without speculation. Both server commands below keep the launcher's n-gram preset. Use `--poll 100` on dedicated cores.

### NPS4 with default kernel settings

The [next boot](RESEARCH_HISTORY.md#nps4-with-default-kernel-scheduling-2026-12-20) removed the five kernel overrides. Memory remained on nodes 1 and 2. The board inventory showed two 32 GiB DIMMs on each of C, D, G and H at 2933 MT/s. Their theoretical peak is 93.856 GB/s. Physical bandwidth and support for the four unpopulated channels remain unverified.

| Same-boot Qwen4 control | Prompt t/s | Generation t/s |
|---|---:|---:|
| 32 unbound workers, default allocation | 119.40 | 10.38 |
| 32 unbound workers, interleaved | 123.58 | 15.03 |
| 32 distributed workers, interleaved | 121.58 | 16.02 |
| 32 pinned workers, interleaved | 127.02 | 15.78 |
| 32 split workers, interleaved | 122.99 | 17.15 |

The [allocation repeat](RESEARCH_HISTORY.md#interleaving-versus-default-memory-placement) found all sampled large anonymous mappings on node 2 with the default policy. Interleaving increased generation by 44.79%. In the separate [worker sweep](RESEARCH_HISTORY.md#worker-sweep-without-boot-time-cpu-isolation), splitting improved generation by 7.06% over distributed placement with interleaving on both sides. Using 64 workers reduced generation across all three tested placement policies.

The [IRQ comparison](RESEARCH_HISTORY.md#device-irq-affinity-on-the-same-boot) restricted 65 device IRQ masks to CPUs `0-3,32-35`. Only the USB controller was active among those devices. The two generation comparisons differed in sign (+0.49% and -0.02%). Leave the default masks in place.

For generation, the [ascending and descending sweeps](RESEARCH_HISTORY.md#split-generation-by-worker-count) both favored 16 workers over 32. The means were 18.18 and 17.13 t/s (+6.14%). Keep 32 workers for prompts. The launcher smoke test confirmed both thread counts, the split and n-gram speculation. Its defaults remain unchanged.

```bash
GGML_CPU_NUMA_EXPERTS=1 numactl --interleave=all ./run-fastest.sh qwen4 --load-mode none --poll 100 -fa on --numa distribute -t 16 -tb 32
```

For prompt-heavy workloads on this host, pin one thread to each physical core.

```bash
GGML_CPU_NUMA_EXPERTS=0 numactl --interleave=all ./run-fastest.sh qwen4 --load-mode none --poll 100 -fa on --cpu-mask 0xffffffff --cpu-strict 1
```

### Page faults during inference

[Phase-by-phase measurements](RESEARCH_HISTORY.md#page-faults-during-loading-and-generation-2026-12-20) used Qwen4 on the two-node host, 32 workers and split experts. Private loading with default lazy reads gave the best balance of startup faults and peak memory in these trials. All six loading-mode comparisons recorded zero major faults. A process can still issue explicit file reads during loading.

| Comparison | Measured result | Decision for this host |
| --- | --- | --- |
| [Forced 4K vs requested 2M repack pages](RESEARCH_HISTORY.md#loading-mode-and-page-size) | Mean load minor faults fell from 4,926,136 to 173,058 (-96.49%). Mean load time fell from 18.634 to 9.914 s. The default averaged 171,784 faults and 9.927 s. | Keep `GGML_CPU_REPACK_PAGES=auto`. Decode time did not improve. |
| Private loading, lazy auto vs off | First-pass decode fell from 264 minor faults to zero over 23 calls. Warm load time rose from 9.927 to 13.153 s and peak RSS rose by about 13 GiB. | Use `--load-mode none --lazy-mode off` only if avoiding first-use faults warrants the cost. With mmap, disabling lazy reads still left 312 faults. |
| [Populate selected rows synchronously](RESEARCH_HISTORY.md#prefaulting-just-the-selected-rows) | Both variants averaged 264 first-pass decode faults. The probe incurred all 264 inside the population calls. Mean time for 23 calls rose from 1.3225 to 1.3255 s. | Retain `MADV_WILLNEED`. Repeating the same tokens in the same process produced zero decode faults under either policy. |

The CPU library and launcher defaults remain unchanged by these experiments. All 18 Qwen4 trials and three Qwen2.5 controls produced byte-identical logits and greedy token IDs within each model. Other row sets, memory pressure and cold storage can change the results.

## CPU kernels and correctness fixes

Clang UBSan caught a call through the wrong function type while converting routed F32 inputs. The CPU table now uses matching callbacks for F32, F16, BF16 and I32. [test-quantize-fns](tests/test-quantize-fns.cpp) compares 33-element rows and padding with direct conversion and checks the dot products. The [row callback proofs](tests/InferenceData.v) cover tail lengths and operand widths. The [shared conversion table](RESEARCH_HISTORY.md#shared-conversion-table) also gained typed adapters and three-block tests for every populated direction. Clang diagnosed 62 incompatible casts at `2233690` and zero in the updated tables. Both sanitizer tests passed. The proofs do not establish C function type compatibility.

| Work | What changed | Measured effect |
| --- | --- | --- |
| [Fusion and barriers](RESEARCH_HISTORY.md#cp19-cp23-verified-cpu-fixes-and-speed-measurements-2026-12-18) | Fused activation with multiplication or scale and combined eligible F32 ADD chains. Aligned row ownership across normalization and fused operations. Skipped barriers only when the next real consumer can safely reuse those rows. | Qwen4 prompt 512 rose from 110.77 to 116.96 (+5.6%) and decode 128 from 16.72 to 16.94 (+1.3%) against `8a8d972` with fusion and skipping disabled. |
| [Repacked weights](RESEARCH_HISTORY.md#gemma-4-12b-qat-q4_0) | Simplified Q4_K and Q4_0-family matrix-vector loops, grouped four Q4_0 blocks into aligned 576-byte tiles and shared input conversion across independent projections. | Early branch removal alone was flat. The later CPU changes took Gemma at 32 threads from 52.152 to 58.038 prompt and 8.986 to 9.123 decode without speculation. |
| [Expert routing](RESEARCH_HISTORY.md#sparse-experts-and-thread-counts) | Shared one compact row map, listed active slots, rotated partial 16-float groups and preserved repeated and skipped IDs. Used the AVX2 Q2_K dot directly over rows. | The map used 36 KiB for 256 experts, eight routes and 512 tokens. DeepSeek's synthetic Q2_K reverse projection fell from 211 to 205 us. Whole-model rates varied with placement. |
| [Q6_K worker teams](RESEARCH_HISTORY.md#qwen4-bandwidth-correction) | Assigned consecutive rows of an active expert to a worker team when slots divide the worker count. | Qwen4 Q6_K down projections rose from 33.1 to 51.6 logical GB/s. Whole-model decode rose from 17.811 to 18.042 (+1.30%). |
| [Short activation rows](RESEARCH_HISTORY.md#dividing-moe-activation-conversion-across-workers-2026-12-19) | Divided short MoE input conversions by whole rows to avoid idle workers and adjacent partial writes. | Qwen4 prompt 512 rose from 121.811 to 123.595 (+1.46%). Decode changed by -0.15% at 64 tokens and +0.26% at 128. |

The [corrected Qwen4 trace](RESEARCH_HISTORY.md#qwen4-bandwidth-correction) counted 2,729,697,280 active matrix bytes per token, including both halves of fused pairs. At 18.04 t/s that is 49.2 logical GB/s. The earlier 28.5 GB/s estimate omitted weights. Measuring physical DRAM traffic would require separate counters.

The [single-vector comparison](RESEARCH_HISTORY.md#preset-comparison) isolates `344c6a7` through `bda710b`. It covers AVX2 Q6_K, Q8_0 and Q4_K row kernels, full BF16/F32 blocks, shared dense and expert conversions, Q4 tile scheduling and fewer idle waits. All rows used a 64-token prompt without speculation. Qwen2.5 generated 64 tokens four times, Gemma 40 tokens three times and Qwen4 48 tokens three times.

| Model | Threads | Prompt before / after | Decode before / after | Decode change |
| --- | ---: | ---: | ---: | ---: |
| Qwen2.5 1.5B | 16 | 302.626 / 306.125 | 59.185 / 60.819 | +2.76% |
| Gemma 4 12B | 16 | 40.634 / 40.930 | 9.398 / 9.402 | +0.05% |
| Qwen4 35B-A3B | 32 | 96.301 / 97.589 | 16.881 / 17.226 | +2.04% |

Two individual changes have separate controls. In [the quiet barrier trial](RESEARCH_HISTORY.md#cp14-quiet-host-ab-of-barrier-skip--ggml_cpu_disable_barrier_skip-toggle-2026-12-17t082241z), skipping eligible barriers took the 35B model from 16.93-16.97 to 17.10-17.11 t/s. Dense generation at 32 threads was flat. The [Q4_K loop rewrite](RESEARCH_HISTORY.md#sparse-experts-and-thread-counts) cut static function size from 15,244 to 5,104 bytes and conditional jumps from ten to seven. Its generation gain was within run variation.

**Corrections that affect interpretation.** An early barrier removal caused stale reads, so the branch restored synchronization after shared activation conversion (`85778e2`, `5d770ad`). It fixed an omitted ADD operand, observable intermediate outputs, offset views, strides, storage reuse and abort synchronization. It retained scalar sigmoid evaluation for matching logits. Fixed-size byte copies and unsigned operations addressed misaligned packed loads and signed shifts. The multi-row Q4_K wrapper now respects output stride. An unrolled Q4_K matrix-matrix loop was reverted after prompt throughput fell from 431.81 to 382.02 t/s. `GGML_BENCH_SPIN`, `GGML_CENSUS_PAIRS` and the fusion and barrier toggles support controlled comparisons.

## Tokenization, sampling and speculation

| Change | Result and scope |
| --- | --- |
| String views for BPE symbol and byte lookups, cheaper pair hashing (`7d4f8b1`) | A 200 KB corpus took 35.9-36.1 ms per pass on master and 35.3-35.5 ms after. |
| [AVX argmax and in-place min-p](RESEARCH_HISTORY.md#token-selection-and-verification) | Skipping blocks strictly below the current best cut a 248,320-logit argmax from 178.1 to 15.7 us. Min-p compaction with `min_keep` checks cut a 131,072-candidate test from 2,054 to 481 us. Typical top-k inputs are smaller. |
| Indexed draft probabilities after rejection (`4877b2d`) | Verification after forced rejection of a uniform distribution over 4,096 tokens fell from 383 to 26 ms. A singleton took 26.4 vs 26.5 ms. |
| [N-gram maps](RESEARCH_HISTORY.md#replay-time-in-microseconds) | Replaced scans of 88-byte records with four 8-byte key slots per aligned bucket. At 32,768 tokens, code-copy replay fell from 17.23 to 1.63 ms and continuation from 16.24 to 2.67 ms. A 2,048-token random copy rose from 84.8 to 91.4 us. Replay excludes inference. |

The [drafting rules](docs/speculative.md) now index complete continuations once, verify full keys, reuse prompt storage and adapt lengths to acceptance. Rejected keys retry with one token. A full bucket can decline a new key. `ngram-simple` honors minimum hits without copying the key. CLI hit counts must be between 1 and 65,535.

With `ngram-map-k` off vs on in the **same build** (four-token key, eight-token draft, one hit), [copy prompts](RESEARCH_HISTORY.md#cpu-generation-in-tokens-per-second) rose from 50.9 to 150.4 t/s on Qwen2.5 and 16.6 to 39.9 on Qwen4. Fresh generation was flat on Qwen2.5. The fresh Qwen2.5 answer changed under batched verification.

### Local models and server behavior

[run-fastest.sh](run-fastest.sh) resolves offline model paths, checks shards, supports CLI and server modes, preserves explicit overrides and shows the command with `--dry-run`. Thread pairs below mean decode / prompt. The [DeepSeek V4.1 Flash Q2_K_S sweep](RESEARCH_HISTORY.md#sparse-experts-and-thread-counts) measured 22.391 prompt and 5.037 decode at 32 threads versus 17.558 and 5.258 at 16. A two-row trial dropped decode to 4.935 and was discarded. The launcher later removed the DeepSeek preset (`861b42e`).

| Presets | Threads | Behavior and measurements |
| --- | ---: | --- |
| `qwen4` | 32 / 32 | N-gram lookup and optional split experts. |
| [`qwen2.5-short`](RESEARCH_HISTORY.md#why-qwen25-speculation-changed-greedy-text-2026-12-20) | 16 / 28 | Two draft tokens kept the verification batch below the four-row repack and eight-row tiled thresholds. All 128 greedy logit rows matched serial decoding on the fresh code prompt. Copy generation was 89.85 t/s versus 142.05 with eight drafts. Use `--spec-type none` for serial decoding. |
| `qwen2.5` | 16 / 28 | Prompt lookup with eight draft tokens. |
| `gemma` | 16 / 32 | Uses the cached Q4_0 multi-token prediction assistant with eight draft threads and up to three proposals. It tries a six-token key and 15-token lookup first. Without the assistant it uses lookup alone. [Nine requests](RESEARCH_HISTORY.md#end-to-end-comparison) took 72.34 vs 50.82 s. Eight answers matched. One near tie changed the greedy answer. |
| `glm` | 32 / 32 | [Direct I/O](RESEARCH_HISTORY.md#glm-53-flash-q4_k-startup-on-local-nvme-2026-12-19) with two shards and no lookup. Startup fell from 383.23 to 105.29 s and peak RSS from 237.95 to 170.42 GiB. Cache pressure differed. Decode was 3.88 vs 3.96 t/s. |

The [server fix](tools/server/server-common.cpp) honors disabled reasoning even if a template opens a thinking block. Explicit budgets take precedence. GLM passed the `none` and `off` checks without emitting reasoning text.

## Lossless hyperwords

The [lossless codec and drafter](docs/speculative.md#experimental-graph-words-hyperword) share the same pair-joining algorithm. The server packs paused text prompts into literals and backward references, then replays the original IDs at their original positions. During generation the drafter proposes a bounded slice after a matching two-token context. Target verification is still required.

On the [Qwen2.5 test](RESEARCH_HISTORY.md#lossless-hyperwords-on-epyc), 24/24 greedy replies matched serial decoding. The 24 requests took 21.806 s with hyperwords and 33.532 s with serial decoding. Repetitive prompts account for most of the gain. This test does not guarantee identical outputs for different batch shapes or a speedup for fresh prose.

In the [long Qwen4 runs](RESEARCH_HISTORY.md#qwen4-hyperwords-over-long-continuations), the drafter reused only the latest 512 committed tokens. On 3,072 tokens of repetitive code, serial, n-gram and hyperword produced identical IDs at 15.53, 19.12 and 20.36 t/s respectively. A temporary 4,096-token draft history reached 21.90 t/s on the same IDs. The prose outputs differed.

The [incremental dictionary](RESEARCH_HISTORY.md#persistent-hyperword-dictionaries-on-qwen4) now keeps up to 4,096 committed IDs per slot by default. On the same code prompt it measured 21.85 t/s with a fixed limit of eight and 23.45 t/s with adaptive limits up to eight. All 3,072 IDs matched serial in both runs. These are single measurements. The launcher still uses its existing presets. Select `--spec-type hyperword` to try the dictionary.

The [vocabulary comparison](RESEARCH_HISTORY.md#hyperword-vocabulary-selection-2026-12-21) selected the common prefix of two disjoint continuations with matching left context. It falls back to joined words when evidence is sparse or overlapping. Compared with the previous adaptive hyperword version, Qwen4 rose from 23.30 to 29.27 t/s on 3,072 code tokens (+25.6%). Over two short pairs per workload, mean generation rates on code and JSON gained 31.6% and 33.6% on Qwen4 and 23.3% and 22.6% on Qwen2.5. Qwen4 prose and its short cycle lost 0.6% and 0.7% respectively. All 17 paired outputs matched. The extra index uses 8 KiB per slot at the default history.

The [template extension](RESEARCH_HISTORY.md#hyperword-templates-2026-12-21) reuses the fixed parts of repeated records and fields that have one unambiguous current value. Compared with `57e492e`, Qwen4 generated 3,072 code tokens at 36.73 versus 29.24 t/s (+25.6%). Short code, JSON and route workloads gained 16.8-36.9% on Qwen4 and 25.6-60.6% on Qwen2.5. Prose stayed within 0.4% on both. All 9,216 IDs matched across 21 pairs. The scan costs extra CPU time and needs a 512-byte buffer per slot. The existing hyperword flag enables it.

The [prompt copy rule](RESEARCH_HISTORY.md#prompt-copy-implementation-and-validation-2026-12-22) extends a draft from a distinctive match in the retained prompt, including matches separated by a short edit. It preserves the prior proposal and keeps ordinary target verification. The existing `--spec-type hyperword` enables it. Across four passes on 64 structured Qwen4 requests, throughput rose from 21.01 to 22.75 tokens/s over `e5511a4`. All 64 replies matched. The 16 copying and editing tasks gained 35.92%. The other 48 lost 0.72%. The effect depends on the workload.

[Quality checks](RESEARCH_HISTORY.md#verbatim-copying-and-token-accounting) found regressions outside that set, including one more incorrect identifier edit on Qwen4 and a paraphrase and a punctuation spacing change on Qwen2.5. Verification still depends on the target logits, which can vary with batch size. The launcher retains its previous default.

The [integration of interceo-test](RESEARCH_HISTORY.md#integration-of-interceo-test) adds an optional [project index and MTP continuation](docs/speculative.md#using-a-project-corpus-and-mtp). The CPU rates above predate the change to recurrent replay. After integration, eight Qwen4 and Qwen2.5 checks reproduced the previous replies and token IDs. The [SM89 measurements](SM89_RESEARCH_SUMMARY.md) come from the patch author. This host had no CUDA device.

The separate `poc-branch` holds the learned embeddings, graph research and sibling-thread pipeline. Local commit `8de10e0` on that branch extends the six replay policies in `f3d5fb8` with literal and field extensions. The Qwen4 pipeline did not produce a repeatable gain over the same worker placement. The ternary kernels and migration tools remain on `poc-ternary`. Historical hashes in these notes identify the original measurements before the branch split.

## Verification and papers

At the earlier CPU checkpoints, the Release suite passed 80/80 tests. Focused runs covered sanitizer and portable builds, repeated and skipped experts, strided outputs, storage reuse and speculative rejection. The [final syscall comparison](RESEARCH_HISTORY.md#2026-12-20---page-hints-and-combined-results) matched 72 token IDs and 15,897,600 F32 logits byte for byte across Qwen4, Gemma and Qwen2.5. Short and failed page-hint requests exercised the fallback.

Rocq/Coq specifications cover [routing, block order and slot reuse](tests/CpuKernels.v), [decode arithmetic](tests/DecodeKernels.v), [reasoning budgets](tests/ReasoningBudget.v), [draft expansion](tests/Hyperword.v). The [reproduction commands](RESEARCH_HISTORY.md#bit-vector-proofs-with-z3-and-bitwuzla-2026-12-20) run the same formulas in Z3 and Bitwuzla. Each pair requires a valid example, then rules out a counterexample under the stated assumptions.

| Proof suite | Pairs per solver | Scope |
| --- | ---: | --- |
| [Decode and scheduling](tests/DecodeKernels.smt2) | 11 | CPU mask inheritance, worker placement, backoff, expert rotation, signed Q4_0 arithmetic, n-gram hit limits and host min-p filtering |
| [Syscalls](tests/CpuSyscalls.smt2) | 5 | Barrier generations, publication, partial page hints and progress after a failed retry |
| [AVX BF16 accumulator](tests/Bf16Accumulator.smt2) | 1 | IEEE floating-point equivalence of assigning the block sum and adding it to a zero accumulator, including signed zeros |
| [x86 kernels](tests/CpuKernels.smt2) | 29 | Packed codes, signed products, saturation, scales and minima, lane order, input addresses, BF16 and F32 indexing, Q2_K shift schedules and Q4_K shuffle limits, full-range Q8_0 reconstruction, lookahead bounds, cache lines, overlapping Q4_K loads and scale decoding, SSSE3 pair and tail bounds |
| [Page faults](tests/PageFaults.smt2) | 6 | Page coverage and merging, incomplete replies, first use without eviction, page counts and batch size limits |
| [Inference data](tests/InferenceData.smt2) | 30 | CPU grouping across populated and memoryless nodes, packed row sizes, row callbacks, NUMA partitions, draft verification, expert windows, Q4_0 crossings, private activations, routing, workspace, routed counts, split KV traversal, file and view bounds, transfer ownership, rollback, output addresses, cache lines, setup cost and destination width |
| [Hyperword replay and drafting](tests/Hyperword.smt2) | 11 | Reference packing, overlapping copies, bounded drafts, collision probes, stack coverage, progress, in-place compaction, history eviction, table capacity, context offsets and adaptive limits |
| [Hyperword vocabulary](tests/HyperwordVocab.smt2) | 9 | Occurrence links, suffix and prefix offsets, first disagreement, table capacity, eligible starts, ranking, feedback storage and disjoint spans |
| [Hyperword templates](tests/HyperwordTemplate.smt2) | 9 | Aligned windows, literal and field indices, ambiguity, support, extension, feedback bounds, empty slots and fixed columns |
| [Hyperword source](tests/HyperwordSource.smt2) | 6 | Score margins, bounded continuations, prefix preservation, short edits, corpus feedback and MTP tail budgets |
| [Warm prompt](tests/HyperwordPrompt.smt2) | 5 | History eviction, source eligibility, changed prefixes, absolute positions and reset behavior |

Both solvers passed all 122 pairs, including the [incremental dictionary](RESEARCH_HISTORY.md#persistent-hyperword-dictionaries-on-qwen4), [vocabulary](RESEARCH_HISTORY.md#hyperword-vocabulary-selection-2026-12-21), [template](RESEARCH_HISTORY.md#hyperword-templates-2026-12-21) and [prompt copy](RESEARCH_HISTORY.md#prompt-copy-implementation-and-validation-2026-12-22) checks. Rocq checked `CpuKernels.v`, `DecodeKernels.v`, [PageFaults.v](tests/PageFaults.v), [InferenceData.v](tests/InferenceData.v), [ReasoningBudget.v](tests/ReasoningBudget.v) and [Hyperword.v](tests/Hyperword.v) without axioms. The proofs cover the stated models. Compiler output, floating-point reductions, OS behavior and speed require separate tests.

**[Production AVX2 kernels](RESEARCH_HISTORY.md#production-avx2-kernels-2026-12-20).** The following changes require no flags. The speed figures compare paired runs on the EPYC host. The research log gives separate stock benchmark results.

- **Q2_K** uses the [two-bit then four-bit schedule](RESEARCH_HISTORY.md#compact-avx2-shifts-and-shuffle-limits-2026-12-20), reducing six field shifts to three. Expert projection time fell 3.29-4.54% at 32 workers in the experiment. Complete DeepSeek V4.1 Flash 1214 generation stayed effectively flat at both 16 and 32 threads.
- **Q4_K** shares two weight shuffles per stripe across both nibbles. The [initial experiment](RESEARCH_HISTORY.md#q4_k-packed-shuffle-experiment) lost time on the largest input. The production version uses wider activation loads above 16 MiB per call. The final direct sweep reduced latency by 11.83-19.86% across 18 sizes. Median paired greedy generation rates rose 0.60% on Qwen2.5 and 0.77% on Qwen4. The [Qwen4 cross-check](RESEARCH_HISTORY.md#stock-llama-bench-cross-check) gave +0.19% with a fixed token stream in one process and -1.27% across separate process medians.
- **Q8_0** handles [-128, 127] in the x86 dot and AVX2 row functions. The [previous sign error](RESEARCH_HISTORY.md#q8_0-input-boundary) affected 128 signed byte pairs. All 65,536 pairs now agree with scalar multiplication. Checking the shared activation once limited the measured overhead to 0.56% or less in the seven multi-row cases. The shortest standalone dot case took 10.91% longer.

Release passed 80/80 tests. Direct sanitized checks passed on all three kernels. The general quantization suite still reports the same 14 function-type diagnostics as the baseline under Clang's undefined behavior sanitizer.

### Overlapping data preparation with CPU work

**The [AVX2 Q4_K pipeline](RESEARCH_HISTORY.md#integrated-pipeline) is enabled by default for repacked Q4_Kx8 matrix-vector calls.** Two overlapping 16-byte loads cover a 24-byte pair of scale records. Both activation load variants prepare the next group before evaluating the current products. No new option or model conversion is needed. The [original scheduling comparison](RESEARCH_HISTORY.md#overlapping-q4_k-preparation-and-products-2026-12-20) held the decoder constant and measured a 2.17% saving to a 0.86% slowdown from scheduling alone.

The [integrated kernel](RESEARCH_HISTORY.md#integrated-timing-results) reduced median time by 5.44-10.13% across eight direct tests. On Qwen2.5 1.5B Q4_K_M at 16 threads, generation changed by +0.22% across launches and -0.27% with the same model loaded. For Qwen4 35B-A3B Q4_K_M at 32 threads, the results were -4.63% and -0.02% respectively. A [repeat with eight fresh processes](RESEARCH_HISTORY.md#qwen4-launch-repeat-and-private-activation-proof-2026-12-20) gave +0.51% median paired change, from -0.89% to +0.65%. The earlier loss did not reproduce. Its cause is unknown. All 10,228,608 FP32 logits matched the previous library.

The [SSSE3 Q4_0 fix](RESEARCH_HISTORY.md#ssse3-q4_0-fix) removed four prefetches that added byte counts to typed pointers. The observer counted 8,030 hints outside logical rows before the fix and zero afterwards. The separate AVX2 experiment with 18 explicit hints two tiles ahead slowed the 36 and 72 MiB cases. It stays disabled.

### Research behind the changes

The method papers explain the algorithms used or explored on this branch. The systems papers provide context for interpreting the page measurements. The two solver papers describe the verification tools. The last three rows identify the evaluation datasets. All throughput, latency and quality figures come from local experiments. The CPU layout, placement and syscall changes use the linked hardware and operating system specifications and local measurements.

| Paper | How it relates to the branch |
| --- | --- |
| Rau (1994), [Iterative Modulo Scheduling](https://shiftleft.com/mirrors/www.hpl.hp.com/techreports/94/HPL-94-115.pdf#page=24) | Resource and recurrence limits for starting the next iteration. The local proof also bounds slot reuse and finite completion time. |
| Mowry, Lam and Gupta (1992), [Design and Evaluation of a Compiler Algorithm for Prefetching](https://www.cs.cmu.edu/afs/cs/academic/class/15745-s06/web/handouts/mowry-asplos92.pdf#page=5) | Selective prefetch and the tradeoff between latency hiding and extra instructions. |
| Goto and van de Geijn (2008), [Anatomy of High-Performance Matrix Multiplication](https://www.cs.utexas.edu/~flame/pubs/GotoTOMS_revision.pdf) | Preparing packed operands for the inner loop. The AVX2 pipeline keeps the existing Q4_Kx8 layout. |
| Nguyen et al. (2024), [Turning Up the Heat](https://arxiv.org/abs/2407.01082) | [Min-p sampling](RESEARCH_HISTORY.md#token-selection-and-verification) sets the threshold relative to the most probable token. The branch optimizes candidate storage. |
| Leviathan, Kalman and Matias (2022), [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192) | Draft acceptance and residual sampling after rejection. The branch indexes draft probabilities to speed up that step. |
| Geng et al. (2025), [zip2zip](https://arxiv.org/abs/2506.01084) | Motivated adapting the dictionary to repeated spans at inference time. |
| Navarro et al. (2002), [Practical, Transparent Operating System Support for Superpages](https://www.usenix.org/conference/osdi-02/practical-transparent-operating-system-support-superpages) | Explains how larger pages increase translation lookaside buffer (TLB) coverage. We measured OS page faults. TLB misses would need separate counters. |
| Kwon et al. (2016), [Coordinated and Efficient Huge Page Management with Ingens](https://www.usenix.org/conference/osdi16/technical-sessions/presentation/kwon) | Explains why physical contiguity and access patterns matter for huge page allocation. The experiments used stock Linux page policies. |
| de Moura and Bjorner (2008), [Z3](https://link.springer.com/chapter/10.1007/978-3-540-78800-3_24) | One of two independent solvers used to search for counterexamples to the bit-vector claims. |
| Niemetz and Preiner (2023), [Bitwuzla](https://link.springer.com/chapter/10.1007/978-3-031-37703-7_1) | Checked the same SMT-LIB formulas and deliberately perturbed versions. |
| Merity et al. (2016), [Pointer Sentinel Mixture Models](https://arxiv.org/abs/1609.07843) | Introduced WikiText. The conversion tests used WikiText-2 validation and test excerpts. |

<details>
<summary>Historical index of 160 commits through b054161</summary>

Each range excludes its left endpoint. These identifiers refer to historical builds and may require a pre-rebase checkout.

| Range | Commits | Scope |
| --- | ---: | --- |
| `06e5baa..85a275c` | 9 | Hyperword drafting, composition, graph memory, native experiments and certificates |
| `85a275c..59d9a62` | 7 | Prose evaluation, collision and reversal proofs, ordered adapter |
| `59d9a62..1508cd4` | 12 | Python graph slicing, source recovery, client, real-file audit and deployment |
| `1508cd4..3348869` | 7 | First matrix-vector and vocabulary changes, attribution and benchmark log |
| `3348869..dd29dfe` | 25 | Fusion, barrier selection, instrumentation, race fixes and shared routing |
| `dd29dfe..f742748` | 13 | Sampling, presets and n-gram changes |
| `f742748..99c2db1` | 14 | Mixed GGUF loader and historical conversion trials |
| `99c2db1..861b42e` | 15 | Gemma and GLM tuning, routed kernels, alignment, server fix and DeepSeek trials |
| `861b42e..5ded7d6` | 9 | Single-vector kernels, projection pairs, tiling and arithmetic checks |
| `5ded7d6..43366fd` | 10 | Memory locality, CPU placement, NUMA, page policies and kernel experiments |
| `43366fd..7b5ab7d` | 12 | Expert teams, adaptive binding, activation rows, Q4_0 kernels and checked models |
| `7b5ab7d..f0901e1` | 8 | Administrator notes, physical host results, split backoff, solver proofs and syscall changes |
| `f0901e1..9546361` | 3 | Branch summary, AVX2 kernel proofs, compact shuffle validation and signed-byte limits |
| `9546361..4216c23` | 3 | Kernel research log, page coverage, first-use model and bounded population requests |
| `4216c23..3f69e58` | 3 | Page-fault results, compact shift and shuffle proofs, Q2_K field regression test |
| `3f69e58..ff77ca8` | 5 | Compact shift study, production Q2_K and Q4_K, Q8_0 endpoint handling and read-only FP16 loads |
| `ff77ca8..b3ae74f` | 2 | Production AVX2 measurements and formal checks for pipelining, prefetch bounds and scale decoding |
| `b3ae74f..b054161` | 3 | Pipeline study, SSSE3 bounds fix and default AVX2 Q4_K pipeline with regression tests |

</details>
