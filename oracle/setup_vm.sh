#!/usr/bin/env bash
# One-time setup of an Oracle Cloud Ampere A1 VM (Ubuntu 22.04/24.04, aarch64).
# Safe to run again: every step checks what is already done.
#
#   bash oracle/setup_vm.sh
#
# Does:
#   1. installs system packages (python3-venv, tmux, ...)
#   2. creates ./venv and installs requirements-vm.txt (numpy, pandas, boto3)
#   3. mounts the RAM tier: tmpfs at /mnt/ram (kept across reboots via /etc/fstab)
#   4. checks the SSD tier: the block volume must be mounted at /mnt/blockvol
#      (run oracle/mount_block_volume.sh first)
#   5. creates workspaces/ and runs/, and ~/oci.env from the example
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
RAM_TMPFS_SIZE="${RAM_TMPFS_SIZE:-4G}"   # an upper limit; tmpfs only uses memory for files it holds

echo "=== 1. System packages ==="
sudo apt-get update -y -qq
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3-venv python3-pip python3-dev tmux git htop curl
echo "    $(uname -m), $(python3 --version)"

echo "=== 2. Python environment ($REPO/venv) ==="
if [ ! -x venv/bin/python ]; then
    python3 -m venv venv
fi
venv/bin/pip install -q --upgrade pip
venv/bin/pip install -q -r requirements-vm.txt
venv/bin/python -c "import numpy, pandas, boto3; print('    numpy', numpy.__version__, '| pandas', pandas.__version__, '| boto3', boto3.__version__)"

echo "=== 3. RAM tier: tmpfs at /mnt/ram (size limit $RAM_TMPFS_SIZE) ==="
sudo mkdir -p /mnt/ram
if ! grep -qE '^\S+\s+/mnt/ram\s' /etc/fstab; then
    echo "tmpfs /mnt/ram tmpfs size=$RAM_TMPFS_SIZE,mode=1777 0 0" | sudo tee -a /etc/fstab >/dev/null
fi
mountpoint -q /mnt/ram || sudo mount /mnt/ram
mkdir -p /mnt/ram/partitions
echo "    $(findmnt -no FSTYPE,SIZE /mnt/ram | tr -s ' ') mounted"

echo "=== 4. SSD tier: block volume at /mnt/blockvol ==="
if mountpoint -q /mnt/blockvol; then
    sudo mkdir -p /mnt/blockvol/partitions
    sudo chown "$(id -u):$(id -g)" /mnt/blockvol/partitions
    echo "    $(findmnt -no SOURCE,FSTYPE,SIZE /mnt/blockvol | tr -s ' ') mounted"
else
    echo "    WARNING: /mnt/blockvol is not mounted. Attach the block volume in the console,"
    echo "    then run:  bash oracle/mount_block_volume.sh /dev/oracleoci/oraclevdb"
fi

echo "=== 5. Folders and credentials file ==="
mkdir -p workspaces runs
if [ ! -f "$HOME/oci.env" ]; then
    cp oracle/oci.env.example "$HOME/oci.env"
    chmod 600 "$HOME/oci.env"
    echo "    created ~/oci.env: fill in your namespace, region, bucket and keys (nano ~/oci.env)"
else
    echo "    ~/oci.env exists"
fi
chmod +x oracle/*.sh
echo
echo "Setup done. Next: fill in ~/oci.env, copy a dataset to workspaces/, then"
echo "    bash oracle/check_setup.sh <dataset-name>"
