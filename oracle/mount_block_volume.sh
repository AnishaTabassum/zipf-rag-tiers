#!/usr/bin/env bash
# Format (only if empty) and mount an attached OCI block volume at /mnt/blockvol.
#
#   bash oracle/mount_block_volume.sh /dev/oracleoci/oraclevdb
#
# The device is the "Device path" you picked when attaching the volume in the
# console (Instance > Attached block volumes). `lsblk` also lists it (e.g. /dev/sdb).
#
# Safety: the script refuses to touch the disk that holds the root filesystem,
# a disk with partitions, or a disk with a filesystem other than ext4. It only
# formats a disk that has no filesystem at all. Re-running it is harmless.
set -euo pipefail

DEV="${1:-}"
MNT=/mnt/blockvol
if [ -z "$DEV" ]; then
    echo "usage: bash oracle/mount_block_volume.sh <device>   e.g. /dev/oracleoci/oraclevdb"
    echo; lsblk -o NAME,SIZE,TYPE,FSTYPE,MOUNTPOINTS
    exit 1
fi
[ -b "$DEV" ] || { echo "ERROR: $DEV is not a block device. Is the volume attached? Check: lsblk"; exit 1; }
REAL="$(readlink -f "$DEV")"

if mountpoint -q "$MNT"; then
    echo "$MNT is already mounted: $(findmnt -no SOURCE,FSTYPE,SIZE "$MNT")"
    exit 0
fi

ROOT_SRC="$(findmnt -no SOURCE /)"
ROOT_DISK="/dev/$(lsblk -no PKNAME "$ROOT_SRC" 2>/dev/null | head -1)"
if [ "$REAL" = "$ROOT_DISK" ] || [ "$REAL" = "$(readlink -f "$ROOT_SRC")" ]; then
    echo "ERROR: $DEV is the boot disk. Pick the block volume you attached (see lsblk)."; exit 1
fi
if [ "$(lsblk -no NAME "$REAL" | wc -l)" -gt 1 ]; then
    echo "ERROR: $DEV has partitions; not touching it."; lsblk "$REAL"; exit 1
fi

FSTYPE="$(sudo blkid -o value -s TYPE "$REAL" || true)"
if [ -z "$FSTYPE" ]; then
    echo "Formatting empty volume $DEV ($REAL, $(lsblk -dno SIZE "$REAL")) as ext4..."
    sudo mkfs.ext4 -q -L blockvol "$REAL"
elif [ "$FSTYPE" != "ext4" ]; then
    echo "ERROR: $DEV already has a $FSTYPE filesystem; not formatting it."; exit 1
else
    echo "$DEV already has an ext4 filesystem; mounting it as is."
fi

UUID="$(sudo blkid -o value -s UUID "$REAL")"
sudo mkdir -p "$MNT"
if ! grep -q "UUID=$UUID" /etc/fstab; then
    # _netdev,nofail: the VM still boots if the volume is detached (Oracle's recommendation)
    echo "UUID=$UUID $MNT ext4 defaults,_netdev,nofail 0 2" | sudo tee -a /etc/fstab >/dev/null
fi
sudo systemctl daemon-reload || true
sudo mount "$MNT"
sudo mkdir -p "$MNT/partitions"
sudo chown "$(id -u):$(id -g)" "$MNT/partitions"
echo "Mounted: $(findmnt -no SOURCE,FSTYPE,SIZE "$MNT")  (SSD tier dir: $MNT/partitions)"
