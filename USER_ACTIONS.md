# EPYC 7D12 administrator settings

This Arch host boots `/boot/EFI/Linux/arch-linux.efi`. Both parameter groups below are already active. The `linux` mkinitcpio preset embeds the command line in this unified kernel image.

## Kernel command line

- For **one boot**, run `sudo bootctl set-timeout-oneshot 10`. At the next boot select Arch, press `e`, edit the existing line and press Enter. Press Esc if the root arguments are missing.
- For **persistent changes**, run `sudoedit /etc/kernel/cmdline`, then `sudo mkinitcpio -p linux`. Preserve the existing root and filesystem arguments on the same line. Inspect the result with `sudo bootctl kernel-inspect /boot/EFI/Linux/arch-linux.efi`. Reboot only after the build succeeds.

After boot, verify the effective arguments with `cat /proc/cmdline`.

The **scheduler tick** test used these arguments for workers on CPUs 4-31. Suppressing ticks improved generation by about 0.6% in a same-boot comparison.

```text
preempt=full rcu_nocbs=4-31 irqaffinity=0-3,32-35 kthread_cpus=0-3,32-35 nohz_full=4-31
```

Remove `hugepagesz=1G hugepages=16` if no other service needs the **1 GiB page pool**. It reserves 16 GiB and Qwen4 ran faster with transparent huge pages.

## BIOS via the BMC remote console

The GIGABYTE MZ32-AR1 (R50) now exposes two memory nodes. The earlier single-node boot was faster for Qwen4. Record the original settings before using this two-node configuration under **Memory Addressing**.

- Set **NUMA nodes per socket** to **NPS2**.
- Set **Memory interleaving** to **Auto**.
- Set **L3 as NUMA** to **Disabled**.

[Measurements](RESEARCH_HISTORY.md#epyc-bare-metal-results-2026-12-19) | [bootctl](https://man.archlinux.org/man/bootctl.1.en) | [systemd-boot](https://man.archlinux.org/man/systemd-boot.7.en) | [mkinitcpio](https://man.archlinux.org/man/mkinitcpio.8.en)
