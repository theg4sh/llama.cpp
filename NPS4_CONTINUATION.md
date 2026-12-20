# Resume the EPYC 7D12 NPS4 test

Continue on `mz32-devel` in `/home/devel/llama.cpp`. Record the physical topology, validate every page of the routed test tensors, repeat the measurements below and add the results to both research files. The owner confirmed NPS2 in firmware on the GIGABYTE MZ32-AR1-00 R50. The four-node layout has passed KVM tests. Physical NPS4 support and speed still require a boot on this CPU.

## Physical NPS2 reference

Each empty-context value is the mean of two independent processes with three samples each. The [full controls](RESEARCH_HISTORY.md#nps2-control-for-the-next-boot) include the paired results and the long-context repeats.

| Existing tokens | Split | Prompt t/s | Generation t/s |
| ---: | --- | ---: | ---: |
| 0 | Off | 98.420 | 15.694 |
| 0 | On | 127.333 | 17.647 |
| 4,096 | On | 109.892 | 15.062 |
| 12,288 | On | 102.182 | 14.497 |

## Before the maintenance reboot

The administrator changes only **NUMA nodes per socket** from **NPS2** to **NPS4** in **Memory Addressing**. Keep memory interleaving Auto, L3 as NUMA disabled, the DIMM arrangement, kernel, command line and page settings unchanged. Save the original profile. If firmware omits NPS4 or reverts it, record what happened. Do not emulate extra nodes with `numa=fake`.

## After boot

Use a quiet host. Check that the CPU, kernel and boot arguments match the [NPS2 control](RESEARCH_HISTORY.md#two-and-four-node-expert-placement-2026-12-20). Verify that all four nodes have CPUs and usable RAM and are allowed for this process. If Linux still shows one or two nodes, stop the four-node test and record the topology. Do not label the run NPS4.

```bash
cd /home/devel/llama.cpp
git status -sb
git rev-parse HEAD
uname -r
cat /proc/cmdline
cat /sys/devices/system/node/{online,has_cpu,has_memory}
grep -E '^(Cpus|Mems)_allowed_list' /proc/self/status
numactl --hardware
lscpu -e=CPU,CORE,NODE,ONLINE
cat /proc/sys/kernel/numa_balancing
cat /sys/kernel/mm/transparent_hugepage/enabled
```

Run the following in a fresh Bash subshell. It checks the local Release build and the same Qwen4 Q4_K_M weights. It leaves the outputs in tmpfs for inspection until the next reboot. A restricted CPU set, blocked page queries or an unsupported node count should cause the placement check to fail. Check the log before benchmarking.

```bash
(
    set -euo pipefail
    for key in online has_cpu has_memory; do
        test "$(cat "/sys/devices/system/node/$key")" = 0-3
    done
    test "$(stat -fc %T /tmp)" = tmpfs
    out=$(mktemp -d /tmp/llama-nps4-XXXXXXXX)
    printf 'Results in %s\n' "$out"
    export TMPDIR="$out" TEMP="$out" TMP="$out" OMP_NUM_THREADS=32
    unset LD_LIBRARY_PATH OMP_PROC_BIND OMP_PLACES GOMP_CPU_AFFINITY
    unset GGML_CPU_MOE_AFFINITY GGML_CPU_REPACK_PAGES GGML_CPU_DISABLE_BARRIER_SKIP
    unset LLAMA_ARG_NUMA LLAMA_ARG_THREADS LLAMA_ARG_REPACK
    cmake --build build --parallel 16 --target llama-app llama-cli llama-bench test-tiled-mulmat
    ldd build/bin/llama-bench | grep 'libggml-cpu'
    build/bin/test-tiled-mulmat --numa > "$out/pages.log" 2>&1
    grep -F 'across 4 NUMA nodes' "$out/pages.log"
    test "$(grep -c '^NUMA .*threads=' "$out/pages.log")" = 80
    GGML_CPU_NUMA_EXPERTS=1 ./run-fastest.sh --dry-run qwen4 | grep -F -- '--numa distribute'
    repo="$HOME/.cache/huggingface/hub/models--OpenUncensored--Qwen4-35B-A3B-Uncensored-GGUF"
    model="$repo/snapshots/81a0b3d826fcfb27cdc3a04ee91df94218a451d7/Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf"
    test "$(stat -Lc %s "$model")" = 36007915296
    GGML_CPU_NUMA_EXPERTS=1 numactl --interleave=all build/bin/llama-bench -m "$model" -ngl 0 -lm none -t 32 --numa distribute --poll 100 -fa on -p 0 -n 1 -r 1 --no-warmup -v -o jsonl > "$out/preflight.txt" 2> "$out/preflight.log"
    grep -F 'across 4 NUMA nodes' "$out/preflight.log"
    if grep -E 'CPU_REPACK: (failed to bind|existing pages|.*affinity failed)' "$out/preflight.log"; then exit 1; fi
    i=0
    for split in 0 1 1 0; do
        GGML_CPU_NUMA_EXPERTS=$split numactl --interleave=all build/bin/llama-bench -m "$model" -ngl 0 -lm none -t 32 --numa distribute --poll 100 -fa on -p 512 -n 64 -r 3 -o jsonl > "$out/$i-$split.jsonl" 2> "$out/$i-$split.log"
        i=$((i+1))
    done
    python3 - "$out" <<'PY'
import json, pathlib, statistics, sys
files = [pathlib.Path(sys.argv[1]) / name for name in ("0-0.jsonl", "1-1.jsonl", "2-1.jsonl", "3-0.jsonl")]
runs = [[json.loads(line) for line in path.read_text().splitlines()] for path in files]
for run in runs:
    assert [(r["n_prompt"], r["n_gen"], r["n_depth"]) for r in run] == [(512, 0, 0), (0, 64, 0)]
    assert all(r["n_threads"] == 32 and r["repack"] and len(r["samples_ts"]) == 3 for r in run)
for i, label in enumerate(("pp512", "tg64")):
    print(label, "raw samples", [run[i]["samples_ts"] for run in runs])
    a, b, c, d = (run[i]["avg_ts"] for run in runs)
    print(label, "process means", a, b, c, d)
    print("control", statistics.mean([a,d]), "split", statistics.mean([b,c]))
    print("paired change percent", 100*(b/a-1), 100*(c/d-1))
PY
)
```

Compare prompt and generation separately against the NPS2 control. Report the two paired differences and the raw samples. If the signs disagree, repeat before choosing a setting. For the long-context comparison, add `-d 4096` or `-d 12288` to a separate split run. Never compare an empty-cache prompt directly to a long-context generation rate.

For an interactive check, use `GGML_CPU_NUMA_EXPERTS=1 numactl --interleave=all ./run-fastest.sh qwen4 cli --load-mode none --poll 100 -fa on --spec-type none -st -p "The capital of France is"`. No service restart is needed. Leave any firmware rollback to the administrator.
