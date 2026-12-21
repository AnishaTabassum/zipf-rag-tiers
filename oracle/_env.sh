# Sourced by the oracle/*.sh scripts: repo path, venv, credentials, dataset selection.
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
if [ -f "$HOME/oci.env" ]; then
    # shellcheck disable=SC1091
    source "$HOME/oci.env"
fi
export TIERS_PROFILE="${TIERS_PROFILE:-oracle}"
if [ ! -x "$REPO/venv/bin/python" ]; then
    echo "ERROR: $REPO/venv missing. Run: bash oracle/setup_vm.sh"; exit 1
fi
# shellcheck disable=SC1091
source "$REPO/venv/bin/activate"
export PYTHONUNBUFFERED=1

# use_dataset <name>: point the experiments at workspaces/<name>
use_dataset() {
    local name="$1"
    if [ -z "$name" ]; then
        echo "ERROR: give a dataset name. Available: $(ls "$REPO/workspaces" 2>/dev/null | grep -v '\.tar' | tr '\n' ' ')"; exit 1
    fi
    export DATASET="$name"
    export WORKSPACE="$REPO/workspaces/$name"
    if [ ! -d "$WORKSPACE" ] || [ -z "$(find "$WORKSPACE" -name 'partition_*.npz' -print -quit)" ]; then
        echo "ERROR: no partitions in $WORKSPACE. Copy and unpack the dataset first (oracle/unpack_dataset.sh)."; exit 1
    fi
    # one bucket holds several datasets, each under its own prefix
    export S3_PREFIX="${S3_PREFIX:-$name/}"
}
