# CPU inference results for mz32-devel

**For Qwen4 on the current NPS4 boot, use interleaved memory, split expert rows and try 16 generation workers with 32 batch workers.** The [generation sweep](RESEARCH_HISTORY.md#split-generation-by-worker-count) measured 18.18 t/s with 16 workers and 17.13 t/s with 32. The [IRQ test](RESEARCH_HISTORY.md#device-irq-affinity-on-the-same-boot) gave no consistent reason to restrict interrupts. See the [launch command](#11-qwen4-performance-and-recommended-launch) and [remaining work](#12-remaining-work).

The earlier full-model tests used the branch through `7dbf7cd` on 2026-12-20. Most tests used an AMD EPYC 7D12 with 32 physical cores, 64 hardware threads, 251 GiB of usable RAM and the native AVX2 CPU backend. Rates are tokens per second (t/s). Each comparison has its own baseline. Adding the percentages would double-count changes.

## 1. Overall branch status

| Item | Status at the measured revision |
|---|---|
| Branch | `mz32-devel` |
| Full-model benchmark revision | `7dbf7cd` |
| Historical commits since rebased `upstream/master` at `f8de657` | 181 |
| Historical changed files since upstream | 156 |
| Release build | Completed, build 487 |
| Local model validation | Completed |
| NPS4 implementation | Completed |
| Installed `/opt/llama-dev` | Build 487 at `7dbf7cd` |

## 2. CPU computation improvements

The [matched branch comparison](RESEARCH_HISTORY.md#original-master-rebased-upstream-and-branch-on-the-same-host) used Qwen4, 32 strictly pinned workers, interleaved memory, no expert split and no speculation. Both process pairs improved for prompts and generation.

| Revision | Prompt t/s | Generation t/s |
|---|---:|---:|
| Original master `06e5baa` | 112.17 | 15.21 |
| Rebased upstream `f8de657` | 112.65 | 15.12 |
| Branch `7dbf7cd` | 127.55 | 15.74 |

Compared with original master, the branch gained **13.71% for prompts and 3.51% for generation**. Compared with rebased upstream, it gained **13.22% and 4.09%**. The kernel measurements below use their own workloads.

| Improvement | Measured result |
|---|---|
| AVX2 Q4_K matrix-vector optimization | 11.83-19.86% lower kernel latency |
| AVX2 Q4_K instruction pipelining | 5.44-10.13% lower kernel latency |
| AVX2 Q2_K shift simplification | 3.29-4.54% lower projection latency |
| Q6_K expert worker grouping | 33.1 to 51.6 logical GB/s |
| Specialized single-vector kernels | Qwen2.5 generation +2.76%, Qwen4 +2.04% |
| Fused activation and arithmetic operations with barrier changes | Qwen4 prompt +5.6%, generation +1.3% |
| Parallel MoE activation conversion | Qwen4 prompt +1.46% |
| Shared attention initialization | 0.5-4.1% lower operation latency |
| Conditional barrier elimination | About +0.9% in the early Qwen4 comparison |

Other changes in the [CPU kernels](RESEARCH_SUMMARY.md#cpu-kernels-and-correctness-fixes) include the following.

- Specialized AVX2 paths for Q6_K, Q8_0 and Q4_K.
- BF16 and F32 full-block processing.
- Shared input conversion between independent projections.
- Fused SiLU, sigmoid, softplus, multiplication, scale and ADD operations.
- Removal of unnecessary branches, divisions and worker waits.
- Compact active-expert routing.
- Improved distribution of partially occupied expert batches.

The [Q4_K pipeline repeat](RESEARCH_HISTORY.md#qwen4-launch-repeat-and-private-activation-proof-2026-12-20) measured a median +0.51% change in Qwen4 generation across eight fresh processes. An earlier 4.63% slowdown did not reproduce. Its cause remains unknown.

## 3. Cache lines, RAM and NUMA

| Improvement | Measured result |
|---|---|
| Automatic physical-core binding | +4.0% generation |
| Two-node expert placement | +17.2% generation with matched worker order |
| Adaptive binding under contention | 9.08 to 16.59 t/s |
| NPS4 split versus ordinary distribution, earlier boot | +28.9% prompt, +9.2% generation |
| NPS4 split versus strict pinning, earlier boot | +8.4% generation, -3.3% prompt |
| NPS4 split versus ordinary distribution, default kernel settings | +1.17% prompt, +7.06% generation |
| NPS4 split versus strict pinning, default kernel settings | -3.17% prompt, +8.72% generation |
| Interleaving versus Linux default allocation, 32 unbound workers | +3.50% prompt, +44.79% generation |
| Requested 2 MiB transparent huge pages versus forced 4 KiB | 96.49% fewer minor faults during loading |
| Loading time with larger repack pages | 18.63 to 9.91 seconds |
| Qwen4 requested decode workspace | 16,781,696 to 100,352 bytes |
| Qwen2.5 requested decode workspace | 8,399,936 to 25,600 bytes |

The [placement and memory changes](RESEARCH_SUMMARY.md#expert-placement-memory-and-synchronization) include the following.

- Automatic CPU topology detection.
- Physical-core selection before SMT siblings on the tested host.
- L3-aware worker distribution.
- Five-second adaptive affinity backoff under contention.
- Two-way and four-way expert row partitioning.
- Support for four CPU nodes with RAM on nodes 1 and 2.
- Physical page placement verification.
- Configurable `4K`, `2M`, `1G` and `auto` page policies.
- Aligned Q4_0 weight tiles.
- Compact expert lookup structures.
- Removal of unsafe misaligned accesses.
- Reduced temporary memory allocation and fewer writes to adjacent partial rows.

### Physical NPS4 configuration

| NUMA node | Physical CPUs | RAM |
|---|---|---:|
| 0 | 0-7 | 0 GiB |
| 1 | 8-15 | 126 GiB |
| 2 | 16-23 | 126 GiB |
| 3 | 24-31 | 0 GiB |

With the split enabled at 32 workers, the backend uses all 32 physical cores. Workers on CPU nodes 0 and 1 use expert rows bound to RAM on node 1. Workers on CPU nodes 2 and 3 use rows on node 2. The workers on CPU-only nodes still access remote RAM. Firmware determines channel interleaving within each memory node.

The [DIMM inventory](RESEARCH_HISTORY.md#installed-memory-and-interrupt-routing) confirmed 32 GiB modules in C0/C1, D0/D1, G0/G1 and H0/H1 at 2933 MT/s. Four channels carry data. Whether this OEM CPU supports the other four remains unconfirmed. Removing CPU isolation left the same two memory nodes.

The [page-size tests](RESEARCH_HISTORY.md#1-gib-pages-on-physical-memory) found that 1 GiB HugeTLB pages reduced generation by 12.9% versus transparent huge pages. Keep `GGML_CPU_REPACK_PAGES=auto` on this host.

## 4. Syscall and operating system improvements

| Metric per generated token | Before | After |
|---|---:|---:|
| Futex calls | 2,924 | 3 |
| Prefetch calls | 16 | 1 |
| Total syscalls | 3,037 | 101 |

**Total syscall reduction reached 96.67%.** The [combined measurements](RESEARCH_HISTORY.md#2026-12-20---page-hints-and-combined-results) showed a small generation change of +0.50%, within the observed variation.

- Eligible OpenMP graphs reuse the ggml atomic barrier at maximum polling.
- Linux batches memory prefetch requests and merges adjacent ranges.
- Incomplete prefetch requests retry the remaining ranges.
- Workers avoid unnecessary wakeups.
- Scheduler and tickless CPU tests compared stock and LTS kernels. Suppressing scheduler ticks improved generation by 0.58% in a same-boot test with 28 workers.
- Restricting 65 device IRQ masks to CPUs `0-3,32-35` changed prompt and generation by +0.09% and +0.23%. Only the USB controller interrupted among those devices. All 130 original requested and effective CPU lists matched after restoration.

## 5. Tokenization, sampling and speculative generation

| Optimization | Before | After |
|---|---:|---:|
| BPE lookup and hashing on a 200 KB corpus | 35.9-36.1 ms | 35.3-35.5 ms |
| AVX greedy argmax, 248,320 logits | 178.1 us | 15.7 us |
| Min-p filtering, 131,072 candidates | 2,054 us | 481 us |
| Broad draft rejection verification | 383 ms | 26 ms |
| N-gram code-copy replay, 32,768 tokens | 17.23 ms | 1.63 ms |
| N-gram continuation replay, 32,768 tokens | 16.24 ms | 2.67 ms |

The [n-gram implementation](docs/speculative.md) now uses four-way cache-aligned lookup buckets and compact eight-byte key slots. It removes linear statistics scans, indexes complete continuations once, reuses prompt storage and verifies full keys. It adapts draft lengths, honors minimum hits and retries rejected keys with one token.

### Speculative generation results

These [same-build measurements](RESEARCH_HISTORY.md#cpu-generation-in-tokens-per-second) used repetitive copy workloads.

| Model | Ordinary | Speculative | Speedup |
|---|---:|---:|---:|
| Qwen2.5 | 50.9 t/s | 150.4 t/s | 2.95x |
| Qwen4 | 16.6 t/s | 39.9 t/s | 2.40x |

Fresh generation showed much smaller benefits. Speculation depends heavily on repetition and draft acceptance. Batched verification can change a greedy choice near a tie. The [short Qwen2.5 preset](RESEARCH_HISTORY.md#why-qwen25-speculation-changed-greedy-text-2026-12-20) matched serial decoding on all 128 tested rows of the fresh code prompt.

## 6. Branch scope

The separate `poc-ternary` branch contains the experimental formats, converters, CPU kernels, model presets, proofs and measurements. Build that branch before using its GGUF files. The performance figures below and in the [research history](RESEARCH_HISTORY.md) identify the revisions tested before the branch split.

## 7. Correctness bugs fixed

- Race conditions caused by unsafe barrier elimination.
- Stale shared activation reads.
- Incorrect fused ADD operands.
- Incorrect handling of observable intermediate tensors.
- Output stride and offset errors.
- BF16 destination buffer overwrites.
- Incompatible conversion and dot-product callbacks.
- Signed integer shift and packed-load issues.
- Q8_0 multiplication errors involving `-128`.
- Out-of-range SSSE3 prefetch addresses.
- Repeated and skipped expert IDs.
- N-gram rejection and minimum-hit handling.
- Disabled reasoning handling in chat templates.
- NUMA placement failures on the tested layout with memoryless nodes.
- Incorrect mixed GGUF model type identification.

The earlier `/opt/llama-dev` crash was traced to incompatible shared libraries loaded from `/opt/llama/lib`.

## 8. Local models and launcher

All five [launcher presets](run-fastest.sh) resolved their local model files. The launcher checks shards, supports server and CLI modes, preserves explicit overrides and accepts `--dry-run`.

| Preset | Decode / prompt threads | Speculation |
|---|---:|---|
| `qwen4` | 32 / 32 | N-gram |
| `qwen2.5` | 16 / 28 | N-gram |
| `qwen2.5-short` | 16 / 28 | Short n-gram |
| `gemma` | 16 / 32 | N-gram + MTP |
| `glm` | 32 / 32 | Disabled |

- **Gemma 4** took 50.82 seconds for nine requests, down from 72.34 seconds. Eight answers matched and one near tie changed the greedy answer.
- **GLM-5.3 Flash** startup decreased from 383.23 to 105.29 seconds using direct I/O. Peak memory decreased from 237.95 to 170.42 GiB. Cache pressure differed between runs.
- **DeepSeek V4.1 Flash** was downloaded and benchmarked. All six shards remained available. Its launcher preset was removed in `861b42e`.

## 9. Formal proofs and validation

| Validation | Result |
|---|---:|
| Release tests | 81/81 passed |
| CPU `MUL_MAT_ID` tests | 1,838/1,838 passed |
| Z3 proof pairs on `mz32-devel` | 122/122 passed |
| Bitwuzla proof pairs on `mz32-devel` | 122/122 passed |
| Hyperword specification and generated cases | Rocq verified 2,044 binary, 8 clipping and extension, 9 agreement, 2 field, 6 source and 9 gap cases without axioms |
| Rocq kernel and memory modules | 4 verified without axioms |
| Native NUMA routing cases | 80/80 per tested mask |
| Two-node and four-node KVM cases | 80/80 each |
| NPS4 full-model FP32 logits | 7,601,920 identical |
| Misplaced pages in model snapshots | 0 |

The [NPS4 comparison](RESEARCH_HISTORY.md#nps4-correctness-and-fallback-checks) covered Qwen4 and GLM-5.3 Flash. AddressSanitizer and UndefinedBehaviorSanitizer checks also passed for the placement implementation.

The [mathematical proofs](RESEARCH_SUMMARY.md#verification-and-papers) cover arithmetic, memory bounds, scheduling and specified invariants. Runtime tests separately validate compiled behavior and physical placement.

## 10. Hyperword compression

The [lossless codec and drafter](docs/speculative.md#experimental-graph-words-hyperword) share the same pair-joining algorithm. The server packs paused text prompts into literals and backward references, then replays the original IDs at their original positions. During generation the drafter proposes a bounded slice after a matching two-token context. Target verification is still required.

On the [Qwen2.5 test](RESEARCH_HISTORY.md#lossless-hyperwords-on-epyc), 24/24 greedy replies matched serial decoding. The 24 requests took 21.806 s with hyperwords and 33.532 s with serial decoding. Repetitive prompts account for most of the gain. This test does not guarantee identical outputs for different batch shapes or a speedup for fresh prose.

In the [long Qwen4 runs](RESEARCH_HISTORY.md#qwen4-hyperwords-over-long-continuations), the drafter reused only the latest 512 committed tokens. On 3,072 tokens of repetitive code, serial, n-gram and hyperword produced identical IDs at 15.53, 19.12 and 20.36 t/s respectively. A temporary 4,096-token draft history reached 21.90 t/s on the same IDs. The prose outputs differed.

The [incremental dictionary](RESEARCH_HISTORY.md#persistent-hyperword-dictionaries-on-qwen4) now keeps up to 4,096 committed IDs per slot by default. On the same code prompt it measured 21.85 t/s with a fixed limit of eight and 23.45 t/s with adaptive limits up to eight. All 3,072 IDs matched serial in both runs. These are single measurements. The launcher still uses its existing presets. Select `--spec-type hyperword` to try the dictionary.

The [vocabulary comparison](RESEARCH_HISTORY.md#hyperword-vocabulary-selection-2026-12-21) selected the common prefix of two disjoint continuations with matching left context. It falls back to joined words when evidence is sparse or overlapping. Compared with the previous adaptive hyperword version, Qwen4 rose from 23.30 to 29.27 t/s on 3,072 code tokens (+25.6%). Over two short pairs per workload, mean generation rates on code and JSON gained 31.6% and 33.6% on Qwen4 and 23.3% and 22.6% on Qwen2.5. Qwen4 prose and its short cycle lost 0.6% and 0.7% respectively. All 17 paired outputs matched. The extra index uses 8 KiB per slot at the default history.

The [template extension](RESEARCH_HISTORY.md#hyperword-templates-2026-12-21) reuses the fixed parts of repeated records and fields that have one unambiguous current value. Compared with `57e492e`, Qwen4 generated 3,072 code tokens at 36.73 versus 29.24 t/s (+25.6%). Short code, JSON and route workloads gained 16.8-36.9% on Qwen4 and 25.6-60.6% on Qwen2.5. Prose stayed within 0.4% on both. All 9,216 IDs matched across 21 pairs. The scan costs extra CPU time and needs a 512-byte buffer per slot. The existing hyperword flag enables it.

With [prompt copying](RESEARCH_HISTORY.md#repeating-the-server-measurements-after-the-reset-fix), Qwen4 improved by 8.28% (95% interval +4.29 to +12.85%) over `e5511a4` on 64 structured requests. Request time across four passes fell from 1311.86 to 1242.84 seconds. Copying and editing gained 35.92%. The other 48 tasks lost 0.72%. Qwen2.5 gained 6.79% overall. The outputs were identical between versions, including failures. Qwen4 passed 45/64 and Qwen2.5 passed 19/64 strictly.

On seven correct copy and edit requests, Qwen4 ran at 37.73 tokens/s versus 21.26 with the previous hyperword rule and 34.65 with ngram-map-k. On 18 correct documentation copies the same rates were 31.44, 17.56 and 37.33. Keep the launcher default for general use. [Separate tests](RESEARCH_HISTORY.md#physical-batch-size-and-the-first-changed-id) found new errors on identifier edits and transcriptions. Three dropped spaces came from different punctuation choices. The server returned every token ID.

The [integration of interceo-test](RESEARCH_HISTORY.md#integration-of-interceo-test) adds an optional [project index and MTP continuation](docs/speculative.md#using-a-project-corpus-and-mtp). The CPU rates above predate the change to recurrent replay. After integration, eight Qwen4 and Qwen2.5 checks reproduced the previous replies and token IDs. The [SM89 measurements](SM89_RESEARCH_SUMMARY.md) come from the patch author. This host had no CUDA device.

The separate `poc-branch` holds the learned embeddings, graph research and sibling-thread pipeline. Local commit `8de10e0` on that branch extends the six replay policies in `f3d5fb8` with literal and field extensions. The Qwen4 pipeline did not produce a repeatable gain over the same worker placement. The ternary kernels and migration tools remain on `poc-ternary`. Historical hashes in these notes identify the original measurements before the branch split.

## 11. Qwen4 performance and recommended launch

The earlier Qwen4 35B-A3B Q4_K_M measurements used 32 workers with `llama-bench`, a 512-token prompt test and a 64-token generation test without speculation. The strict-pinning row comes from a second paired comparison. The NPS2 and NPS4 boots used different kernel patch releases.

| Configuration | Prompt t/s | Generation t/s |
|---|---:|---:|
| NPS2 ordinary | 98.42 | 15.69 |
| NPS2 split | 127.33 | **17.65** |
| NPS4 ordinary | 97.19 | 15.90 |
| NPS4 strict pinning | **128.18** | 15.91 |
| NPS4 split | 125.29 | 17.36 |
| NPS4 split, 4,096 existing tokens | 106.89 | 15.12 |
| NPS4 split, 12,288 existing tokens | 99.24 | 14.55 |

The observed prompt rate near 99 t/s is consistent with the measurement at 12,288 existing tokens. In the [separate strict-pinning comparison](RESEARCH_HISTORY.md#strict-pinning-on-the-32-physical-cores), the split measured 123.92 prompt and 17.25 generation t/s. Strict pinning favored prompt processing, while split placement favored generation.

### After removing the kernel overrides

The [worker sweep](RESEARCH_HISTORY.md#worker-sweep-without-boot-time-cpu-isolation) used the same Qwen4 model and build on Linux 7.3.9. The 32-worker split reached 122.99 prompt and 17.15 generation t/s. Unsplit strict pinning reached 127.02 and 15.78. For the unbound control, [interleaving](RESEARCH_HISTORY.md#interleaving-versus-default-memory-placement) raised generation from 10.38 to 15.03 t/s. Both default-allocation snapshots showed all sampled large anonymous mappings on node 2.

In the generation-only sweep, 16 workers led both test orders. The following command keeps 32 workers for prompts and n-gram speculation enabled. It sets `--numa distribute` explicitly because custom thread counts suppress automatic NUMA selection. Use maximum polling on dedicated cores.

```bash
GGML_CPU_NUMA_EXPERTS=1 numactl --interleave=all \
  ./run-fastest.sh qwen4 --load-mode none --poll 100 -fa on --numa distribute -t 16 -tb 32
```

## 12. Remaining work

| Task | Status |
|---|---|
| Check the installed build and default kernel arguments | Verified after reboot |
| Worker, allocation and IRQ controls on NPS4 | Completed and device IRQ routing restored |
| OEM support for eight memory channels | Needs confirmation before any DIMM move |
| Physical four-memory-node benchmark | Requires RAM in all four quadrants |
| Matched NPS2 versus NPS4 comparison | Requires another boot with the same kernel |
| Exact attribution of stock versus LTS kernel differences | Partially resolved |
| Physical DRAM bandwidth and channel counter measurements | Open research |
| Original master, rebased upstream and branch | Completed for Qwen4 pp512 and tg64 on 32 pinned cores |
| Lossless hyperword replay and verified drafting | Implemented and tested with Qwen2.5 and Qwen4 |

The largest demonstrated practical benefits came from expert placement, adaptive CPU affinity and speculative decoding on repetitive workloads. The remaining opportunities are predominantly memory bandwidth, hardware topology and model compression.

## Documentation

- [RESEARCH_SUMMARY.md](RESEARCH_SUMMARY.md) collects improvements, measurements and references to papers.
- [RESEARCH_HISTORY.md](RESEARCH_HISTORY.md) contains detailed experiments, results and reproduction procedures.
- [USER_ACTIONS.md](USER_ACTIONS.md) lists privileged kernel and BIOS settings.
- [NPS4_CONTINUATION.md](NPS4_CONTINUATION.md) describes the physical NUMA comparison procedure.
- [run-fastest.sh](run-fastest.sh) contains the tuned local model configurations.
