# EPYC 7D12 maintenance and inference tests

## What to do now

1. Keep the current Arch kernel, automatic worker placement and the default transparent huge page policy for normal service. Use `./run-fastest.sh qwen4`. No privileged changes are needed.
2. The table below records the normal boot baseline. Repeat it if the binary, model or machine setup changes. Allow a quiet window with console or BMC access for each boot test. Keep other inference jobs, VMs and builds off the test cores and their SMT siblings.
3. Test scheduler ticks first, then physical NUMA if the firmware supports it. Test 1 GiB pages last. Return to the ordinary boot between experiments.
4. Record the numbers before each reboot. The raw logs live on tmpfs and disappear on reboot. Keep a setting only when repeated runs improve the workload you actually serve, with stable output and acceptable load time. See the [CPU measurements](RESEARCH_HISTORY.md#dividing-moe-activation-conversion-across-workers-2026-12-19) and [model comparison](RESEARCH_HISTORY.md#comparing-the-pair-with-the-source).

This host has a GIGABYTE MZ32-AR1-00, firmware R50, 32 physical cores, 64 logical CPUs and about 251 GiB usable RAM. On the original boot, CPU `i` and `i+32` share a core for `i=0..31`. Linux sees one memory node. Recheck CPU numbering and available RAM after each firmware change.

The running `7.3.8-arch1-1` kernel has `CONFIG_HZ=1000` and enables `CONFIG_NO_HZ_FULL`, `CONFIG_RCU_NOCB_CPU`, `CONFIG_NUMA` and `CONFIG_HUGETLBFS`. All 64 logical CPUs advertise `pdpe1gb`. On this boot, `nohz_full` is empty and the 1 GiB pool contains zero pages. Check those runtime values after each change.

On the normal boot with CPU revision `99094f0`, I measured the original Qwen4 Q4_K_M model with ten samples for automatic placement and five for pinned workers. The largest mapping used 15,431,680 kB of anonymous huge pages in each snapshot. The scheduler experiment still needs its own control boot with the housekeeping parameters below.

| Placement | Prompt, 128 tokens (tokens/s) | Generation, 64 tokens (tokens/s) |
| --- | ---: | ---: |
| 32 automatic workers | 116.07 | 18.06 |
| 28 pinned workers on CPUs 4-31 | 108.09 | 17.48 |

## Set up the same benchmark after each boot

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
    build/bin/llama-bench -m "$model" --offline -ngl 0 -p 128 -n 64 -r 5 -o jsonl "$@" >"$out/$label.jsonl" 2>"$out/$label.log" &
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

## Shared host tuning without a reboot

Leave `GGML_CPU_MOE_AFFINITY` unset for everyday use. If a pinned worker loses substantial CPU time to another task, the backend releases automatic placement for five seconds and then retries. Explicit CPU masks and NUMA placement still take precedence.

In the [32-worker contention test](RESEARCH_HISTORY.md#qwen4-with-32-workers-and-one-competing-task-2026-12-19), a competing task on CPU 0 reduced fixed binding to 9.45 tokens/s. Automatic placement sustained 16.96 tokens/s. With the competing task on CPU 32, the SMT sibling, both modes delivered about 17.23 tokens/s.

To check the effect during your normal workload, use the same setup block and repeat the following commands in reverse order with new labels. Compare the generation samples and check whether other jobs slow down. A continually busy host may benefit from `GGML_CPU_MOE_AFFINITY=0 ./run-fastest.sh qwen4`. The value `1` keeps eligible workers pinned even under contention.

```bash
run_epyc_case shared_auto -t 32
GGML_CPU_MOE_AFFINITY=1 run_epyc_case shared_fixed -t 32
GGML_CPU_MOE_AFFINITY=0 run_epyc_case shared_scheduler -t 32
```

## Temporary kernel parameters

This machine boots a unified kernel image through systemd-boot. `bootctl status` reported Secure Boot disabled at inspection. At the physical or BMC console, hold Space during startup, select the existing Arch entry and press `e`. Preserve the entire existing command line, including root and filesystem options. Append the parameters for just one test and press Enter. Verify `cat /proc/cmdline` after boot. An ordinary reboot clears the one-time edit.

If the editor is unavailable or the existing root options are missing, cancel the edit. Have the administrator prepare a separate temporary boot entry that preserves the known-good image and arguments. Leave Secure Boot settings unchanged. See [systemd-boot controls](https://man.archlinux.org/man/systemd-boot.7.en) and [unified image command lines](https://man.archlinux.org/man/systemd-stub.7.en).

## Test 1. Suppress worker scheduler ticks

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

## Test 2. Split the experts across physical NUMA nodes

1. Boot normally. Photograph the current firmware memory settings. Look for **NUMA nodes per socket** under Memory Addressing. Select **NPS2** only if the installed firmware offers it. Keep interleaving on Auto and L3-as-NUMA off. Availability on this OEM CPU is uncertain. See the [MZ32-AR1 manual](https://download.gigabyte.com/FileList/Manual/server_manual_MZ32-AR1_3001.pdf#page=73) and [AMD memory topology](https://www.amd.com/content/dam/amd/en/documents/processor-tech-docs/specifications/56338-socket-sp3-platform-numa-topology-family-17h-models-30h-3fh.pdf#page=7).
2. After reboot, run the setup block. Check `numactl --hardware` and `cat /sys/devices/system/node/has_memory`. Expect two physical nodes 0 and 1, each with CPUs, substantial local RAM and a higher remote distance. Stop if that topology is unavailable. Linux emulation or L3-only partitions cannot demonstrate physical locality.
3. Run the checks below. Both cases use the same NUMA policy. Confirm the split log reports eligible Q4_K and Q6_K rows. Check the bound weight ranges for pages assigned to the other node. The Qwen4 split needs about 9,300 MiB of private expert rows per node plus the remaining model and working memory.
4. Restore the photographed firmware settings after the experiment. Recheck the node count. Only retain NPS2 if it improves the intended workload.

```bash
build/bin/test-tiled-mulmat --numa
run_epyc_case ordinary -t 32 --numa distribute
GGML_CPU_NUMA_EXPERTS=1 run_epyc_case split -t 32 --numa distribute
grep 'split eligible' "$out/split.log"
grep 'bind:' "$out/split.numa" | head
GGML_CPU_NUMA_EXPERTS=1 run_epyc_case split2 -t 32 --numa distribute
run_epyc_case ordinary2 -t 32 --numa distribute
```

## Test 3. Compare 1 GiB pages with transparent huge pages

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

## Before each reboot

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
