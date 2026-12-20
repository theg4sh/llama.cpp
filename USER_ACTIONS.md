# EPYC 7D12 administrator settings

This Arch host boots `/boot/EFI/Linux/arch-linux.efi`. The `linux` mkinitcpio preset embeds the command line in this unified kernel image.

## Kernel command line

- For **one boot**, run `sudo bootctl set-timeout-oneshot 10`. At the next boot select Arch, press `e`, edit the existing line and press Enter. Press Esc if the root arguments are missing.
- For **persistent changes**, run `sudoedit /etc/kernel/cmdline`, then `sudo mkinitcpio -p linux`. Preserve the existing root and filesystem arguments on the same line. Inspect the result with `sudo bootctl kernel-inspect /boot/EFI/Linux/arch-linux.efi`. Reboot only after the build succeeds.

Keep the kernel defaults for the [unrestricted baseline](RESEARCH_HISTORY.md#nps4-with-default-kernel-scheduling-2026-12-20). After reboot, `cat /proc/cmdline` confirmed that `preempt=`, `rcu_nocbs=`, `irqaffinity=`, `kthread_cpus=` and `nohz_full=` were absent. Leave these overrides off when comparing NPS2 and NPS4. The earlier 28-worker test measured scheduler ticks only.

Leave `hugepagesz=1G hugepages=16` off for Qwen4. The **1 GiB page pool** is now empty. Transparent huge pages were faster and leave the 16 GiB available for general use.

## BIOS via the BMC remote console

The GIGABYTE MZ32-AR1 (R50) is running **NPS4** with CPUs on nodes 0-3 and RAM on 1-2. The new two-way split works on this boot. No administrator action is required to use it.

- The installed 32 GiB modules occupy both slots on C, D, G and H. Confirm the OEM 7D12 channel limit with the system supplier before considering a DIMM move.
- For a [matched comparison](NPS4_CONTINUATION.md), save the current profile, change only **Memory Addressing > NUMA nodes per socket** to **NPS2** and keep the same kernel. A physical four-way split requires usable RAM in every quadrant.
- Set **Memory interleaving** to **Auto**.
- Set **L3 as NUMA** to **Disabled**.

[Measurements](RESEARCH_HISTORY.md#epyc-bare-metal-results-2026-12-19) | [bootctl](https://man.archlinux.org/man/bootctl.1.en) | [systemd-boot](https://man.archlinux.org/man/systemd-boot.7.en) | [mkinitcpio](https://man.archlinux.org/man/mkinitcpio.8.en)
