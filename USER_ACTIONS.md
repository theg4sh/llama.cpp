# EPYC 7D12 administrator settings

This Arch host boots `/boot/EFI/Linux/arch-linux.efi`. The `linux` mkinitcpio preset embeds the command line in this unified kernel image.

## Kernel command line

- For **one boot**, run `sudo bootctl set-timeout-oneshot 10`. At the next boot select Arch, press `e`, edit the existing line and press Enter. Press Esc if the root arguments are missing.
- For **persistent changes**, run `sudoedit /etc/kernel/cmdline`, then `sudo mkinitcpio -p linux`. Preserve the existing root and filesystem arguments on the same line. Inspect the result with `sudo bootctl kernel-inspect /boot/EFI/Linux/arch-linux.efi`. Reboot only after the build succeeds.

After boot, verify the effective arguments with `cat /proc/cmdline`.

These **scheduler tick** arguments were active on 2026-12-20. Suppressing ticks improved generation by about 0.6% with 28 workers on CPUs 4-31 in a same-boot comparison.

```text
preempt=full rcu_nocbs=4-31 irqaffinity=0-3,32-35 kthread_cpus=0-3,32-35 nohz_full=4-31
```

Leave `hugepagesz=1G hugepages=16` off for Qwen4. The **1 GiB page pool** is now empty. Transparent huge pages were faster and leave the 16 GiB available for general use.

## BIOS via the BMC remote console

The GIGABYTE MZ32-AR1 (R50) is running **NPS4** with CPUs on nodes 0-3 and RAM on 1-2. The new two-way split works on this boot. No administrator action is required to use it.

- For a [matched comparison](NPS4_CONTINUATION.md), save the current profile, change only **Memory Addressing > NUMA nodes per socket** to **NPS2** and keep the same kernel. A physical four-way split requires usable RAM in every quadrant.
- Set **Memory interleaving** to **Auto**.
- Set **L3 as NUMA** to **Disabled**.

[Measurements](RESEARCH_HISTORY.md#epyc-bare-metal-results-2026-12-19) | [bootctl](https://man.archlinux.org/man/bootctl.1.en) | [systemd-boot](https://man.archlinux.org/man/systemd-boot.7.en) | [mkinitcpio](https://man.archlinux.org/man/mkinitcpio.8.en)
