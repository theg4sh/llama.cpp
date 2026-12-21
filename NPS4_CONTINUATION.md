# Repeat the EPYC 7D12 NUMA placement test

The [physical NPS4 boot](RESEARCH_HISTORY.md#physical-nps4-boot-with-two-populated-nodes-2026-12-20) succeeded on the GIGABYTE MZ32-AR1-00 R50. CPU nodes 0-3 were online, with RAM on 1-2. The two-way split used nodes 1 and 2. A physical four-way comparison still needs RAM on all four nodes. Only KVM has tested the four-way split.

To repeat the test, use `mz32-devel` in `/home/devel/llama.cpp`. Record CPU and memory nodes separately in both research files. Use the [NPS4 boot with default scheduling](RESEARCH_HISTORY.md#nps4-with-default-kernel-scheduling-2026-12-20) as the reference for a new NPS2 boot. Keep Linux `7.3.9-arch1-1` and the same boot arguments without the experimental overrides. The original NPS2 and NPS4 boots used different kernel patch releases.

## Unrestricted NPS4 reference

The [same-boot controls](RESEARCH_HISTORY.md#worker-sweep-without-boot-time-cpu-isolation) on Linux 7.3.9 used 32 workers with memory interleaved over nodes 1 and 2. Compare the next NPS2 boot with these Qwen4 pp512 and tg64 means. Keep the 32-worker comparison separate from the [generation-only tuning sweep](RESEARCH_HISTORY.md#split-generation-by-worker-count), which favored 16 workers.

| Placement | Prompt t/s | Generation t/s |
|---|---:|---:|
| Ordinary distribution | 121.575 | 16.020 |
| Strict pinning, CPUs 0-31 | 127.022 | 15.776 |
| Split across 1 and 2 | 122.993 | 17.151 |

Use the boot's default IRQ routing. The [IRQ-only comparison](RESEARCH_HISTORY.md#device-irq-affinity-on-the-same-boot) found little difference under light device traffic, and all original masks were restored.

## Physical NPS2 reference

Each empty-context value is the mean of two independent processes with three samples each. The [full controls](RESEARCH_HISTORY.md#nps2-control-for-the-next-boot) include the paired results and the long-context repeats.

| Existing tokens | Split | Prompt t/s | Generation t/s |
| ---: | --- | ---: | ---: |
| 0 | Off | 98.420 | 15.694 |
| 0 | On | 127.333 | 17.647 |
| 4,096 | On | 109.892 | 15.062 |
| 12,288 | On | 102.182 | 14.497 |

## Before another firmware comparison

No reboot is needed to repeat the two-way split on this boot. For a matched comparison, the administrator can save the current profile and change only **NUMA nodes per socket** under **Memory Addressing**. Keep memory interleaving Auto, L3 as NUMA disabled, the DIMM arrangement, kernel, command line and page settings unchanged. Do not emulate extra nodes with `numa=fake`.

## After boot

Use a quiet host. Record the firmware setting separately. The test below accepts three layouts. With CPUs and RAM on 0-1 it repeats the original two-node test. With CPUs on 0-3 and RAM on 1-2 it checks the paired CPU groups. With CPUs and RAM on 0-3 it checks the four-way split. Stop on any other layout.

```bash
cd /home/devel/llama.cpp
git status -sb
git rev-parse HEAD
uname -r
cat /proc/cmdline
cat /sys/devices/system/cpu/{isolated,nohz_full}
cat /proc/irq/default_smp_affinity
grep -H . /proc/irq/[0-9]*/{smp_affinity_list,effective_affinity_list}
cat /sys/devices/system/node/{online,has_cpu,has_memory}
grep MemTotal /sys/devices/system/node/node*/meminfo
grep -E '^(Cpus|Mems)_allowed_list' /proc/self/status
numactl --hardware
lscpu -e=CPU,CORE,NODE,ONLINE
cat /proc/sys/kernel/numa_balancing
cat /sys/kernel/mm/transparent_hugepage/enabled
```

Run the following in a fresh Bash subshell. It checks the local Release build and the same Qwen4 Q4_K_M weights. It leaves the outputs in tmpfs for inspection until the next reboot. The benchmark requires the original CPU mask for comparability. The backend itself allows restricted masks if both populated nodes retain CPUs. On four populated nodes each needs at least one allowed CPU.

```bash
(
    set -euo pipefail
    online=$(cat /sys/devices/system/node/online)
    memory=$(cat /sys/devices/system/node/has_memory)
    test "$(cat /sys/devices/system/node/has_cpu)" = "$online"
    test "$(awk '/^Cpus_allowed_list:/ {print $2}' /proc/self/status)" = 0-63
    test "$(awk '/^Mems_allowed_list:/ {print $2}' /proc/self/status)" = "$memory"
    case "$online/$memory" in
        0-1/0-1|0-3/1-2) parts=2 ;;
        0-3/0-3) parts=4 ;;
        *) echo "Unsupported CPU/RAM layout $online/$memory" >&2; exit 1 ;;
    esac
    placement="across $parts NUMA nodes ($memory)"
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
    grep -F "$placement" "$out/pages.log"
    test "$(grep -c '^NUMA .*threads=' "$out/pages.log")" = 80
    GGML_CPU_NUMA_EXPERTS=1 ./run-fastest.sh --dry-run qwen4 | grep -F -- '--numa distribute'
    repo="$HOME/.cache/huggingface/hub/models--OpenUncensored--Qwen4-35B-A3B-Uncensored-GGUF"
    model="$repo/snapshots/81a0b3d826fcfb27cdc3a04ee91df94218a451d7/Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf"
    test "$(stat -Lc %s "$model")" = 36007915296
    GGML_CPU_NUMA_EXPERTS=1 numactl --interleave=all build/bin/llama-bench -m "$model" -ngl 0 -lm none -t 32 --numa distribute --poll 100 -fa on -p 0 -n 1 -r 1 --no-warmup -v -o jsonl > "$out/preflight.txt" 2> "$out/preflight.log"
    grep -F "$placement" "$out/preflight.log"
    if grep -E 'CPU_REPACK: (failed to bind|existing pages|.*affinity failed)' "$out/preflight.log"; then exit 1; fi
    i=0
    for split in 0 1 1 0; do
        unset GGML_CPU_MOE_AFFINITY
        if ((split == 0)); then export GGML_CPU_MOE_AFFINITY=0; fi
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

Compare prompt and generation separately against the other boot with matching kernel settings. Report the two paired differences and the raw samples. If the signs disagree, repeat before choosing a setting. For the long-context comparison, add `-d 4096` or `-d 12288` to a separate split run. Never compare an empty-cache prompt directly to a long-context generation rate.

To compare against strict pinning on this host, repeat the four launches in a fresh directory on tmpfs. For each run with `split=0`, replace `--numa distribute` with `--cpu-mask 0xffffffff --cpu-strict 1`. Keep the split runs unchanged. This mask selects CPUs 0-31, one per physical core on this boot. The two configurations differ in worker order as well as memory placement. See the [pinning comparison](RESEARCH_HISTORY.md#strict-pinning-on-the-32-physical-cores).

For a single-turn check, use `GGML_CPU_NUMA_EXPERTS=1 numactl --interleave=all ./run-fastest.sh qwen4 cli --load-mode none --poll 100 -fa on --spec-type none --reasoning off --temp 0 -n 16 -st -p "What is the capital of France? Give only the city name."`. No service restart is needed. Leave any firmware rollback to the administrator.
