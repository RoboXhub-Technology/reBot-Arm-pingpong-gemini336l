#!/usr/bin/env bash
# Build only. No installation, module loading, CAN configuration or robot access.
set -euo pipefail

if [[ $(id -u) == 0 || $(uname -r) != 5.15.148-tegra || $(uname -m) != aarch64 ]]; then
    echo 'Only for a non-root user on aarch64 5.15.148-tegra.' >&2
    exit 1
fi
kdir="/lib/modules/$(uname -r)/build"
for item in Makefile Module.symvers include/config/auto.conf include/generated/utsrelease.h; do
    if [[ ! -s "$kdir/$item" ]]; then
        echo "Missing or empty: $kdir/$item" >&2
        exit 1
    fi
done
if ! grep -Fq "\"$(uname -r)\"" "$kdir/include/generated/utsrelease.h"; then
    echo 'Kernel release mismatch. Check the installed headers.' >&2
    exit 1
fi
work=$(mktemp -d "$HOME/peak-build.XXXXXXXX")
cd "$work"
echo "Build directory: $work"
base=https://raw.githubusercontent.com/gregkh/linux/v5.15.148
files=(pcan_usb.c pcan_usb_core.c pcan_usb_core.h pcan_usb_fd.c pcan_usb_pro.c pcan_usb_pro.h)
for f in Makefile "${files[@]}"; do
    curl -fsSL "$base/drivers/net/can/usb/peak_usb/$f" -o "$f"
done
hdr=include/linux/can/dev/peak_canfd.h
mkdir -p include/linux/can/dev
curl -fsSL "$base/$hdr" -o "$hdr"
sha=$(cat Makefile "$hdr" "${files[@]}" | sha256sum | cut -d' ' -f1)
if [[ "$sha" != 40957d50329da20a2e21e9041291219083732580a790ca75222e833f914fb347 ]]; then
    echo 'Source checksum mismatch. Stopping before build.' >&2
    exit 1
fi
extra=""
if [[ ! -f "$kdir/$hdr" ]]; then
    extra="-I$work/include"
fi
make -C "$kdir" M="$work" ARCH=arm64 CONFIG_CAN_PEAK_USB=m EXTRA_CFLAGS="$extra" -j2 modules
test -s peak_usb.ko
echo "BUILD_OK $work/peak_usb.ko"
