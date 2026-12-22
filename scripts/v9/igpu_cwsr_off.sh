#!/bin/bash
# iGPU (780M, gfx1103) training-hang workaround: add amdgpu.cwsr_enable=0 to the kernel command line.
# Idempotent. Run with: sudo bash scripts/v9/igpu_cwsr_off.sh   then reboot.
# Undo: remove "amdgpu.cwsr_enable=0" from /etc/default/grub (backup: /etc/default/grub.bak-cwsr), update-grub, reboot.
set -e
G=/etc/default/grub
[ "$(id -u)" = 0 ] || { echo "run with sudo"; exit 1; }
if grep -q "amdgpu.cwsr_enable=0" $G; then echo "already set"; else
  cp -n $G $G.bak-cwsr
  sed -i 's/^GRUB_CMDLINE_LINUX_DEFAULT="\(.*\)"/GRUB_CMDLINE_LINUX_DEFAULT="\1 amdgpu.cwsr_enable=0"/' $G
fi
grep '^GRUB_CMDLINE_LINUX_DEFAULT' $G
update-grub
echo "OK. reboot to apply; after reboot: cat /sys/module/amdgpu/parameters/cwsr_enable  (should be 0)"
