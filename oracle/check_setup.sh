#!/usr/bin/env bash
# Check the VM before running experiments, measure tier speeds, upload the
# dataset's partitions to Object Storage (first time only).
#
#   bash oracle/check_setup.sh <dataset-name>
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_env.sh"
use_dataset "${1:-}"
python oracle/check_setup.py
