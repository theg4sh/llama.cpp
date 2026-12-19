# EPYC 7D12 administrator settings

Keep the current defaults for normal use. These three options are unverified on this host. Apply one at a time during maintenance.

## Kernel command line

In systemd-boot, select the Arch entry, press `e`, append one line below to the existing arguments and press Enter. Keep all root and filesystem options. The edit lasts one boot.

**Scheduler tick suppression** uses CPUs 4-31 for workers on the current one-node topology. Keep their SMT siblings 36-63 idle.

```text
preempt=full rcu_nocbs=4-31 irqaffinity=0-3,32-35 kthread_cpus=0-3,32-35 nohz_full=4-31
```

**1 GiB huge pages for Qwen4** reserve 16 GiB of RAM exclusively for HugeTLB.

```text
hugepagesz=1G hugepages=16
```

## BIOS via the BMC remote console

On the GIGABYTE MZ32-AR1 (R50), open **Memory Addressing** in BIOS. Record the original settings. Skip this change if NPS2 is unavailable.

- Set **NUMA nodes per socket** to **NPS2**.
- Set **Memory interleaving** to **Auto**.
- Set **L3 as NUMA** to **Disabled**.

Reboot with the normal kernel arguments. Restore the original BIOS settings afterward.

[Benchmark procedure](RESEARCH_HISTORY.md#epyc-hardware-benchmark-procedure)
