#!/usr/bin/env bash
# Put a dataset into workspaces/<name>/ on the VM.
#
#   bash oracle/unpack_dataset.sh workspaces/nq-1m.tar   # a tar made by prepare_dataset.py
#   bash oracle/unpack_dataset.sh original-100k          # the original 100k bundle (GitHub release)
#
# A tar is checked against its .sha256 file (if it was copied too), unpacked,
# and then deleted to free disk space (keep it with KEEP_TAR=1).
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
mkdir -p workspaces
ARG="${1:-}"

if [ "$ARG" = "original-100k" ]; then
    URL="https://github.com/AnishaTabassum/zipf-rag-tiers/releases/download/v1.0-data/rag_cloud_bundle.zip"
    DEST="workspaces/nq-100k"
    if [ -d "$DEST" ]; then echo "$DEST already exists"; exit 0; fi
    command -v unzip >/dev/null || sudo apt-get install -y -qq unzip
    curl -L --fail -o /tmp/rag_cloud_bundle.zip "$URL"
    unzip -q /tmp/rag_cloud_bundle.zip -d "$DEST"
    rm -f /tmp/rag_cloud_bundle.zip
    echo "Unpacked the original 100k bundle into $DEST ($(find "$DEST" -name 'partition_*.npz' | wc -l) partitions)"
    exit 0
fi

TAR="$ARG"
[ -f "$TAR" ] || { echo "usage: bash oracle/unpack_dataset.sh <file.tar> | original-100k"; exit 1; }
NAME="$(basename "$TAR" .tar)"
if [ -f "$TAR.sha256" ]; then
    echo "Checking $TAR against $TAR.sha256 ..."
    (cd "$(dirname "$TAR")" && sha256sum -c "$(basename "$TAR").sha256")
else
    echo "No $TAR.sha256 next to the tar; skipping the integrity check."
fi
if [ -d "workspaces/$NAME" ]; then
    echo "workspaces/$NAME already exists; delete it first to unpack again."; exit 1
fi
tar -xf "$TAR" -C workspaces/
echo "Unpacked into workspaces/$NAME: $(find "workspaces/$NAME" -name 'partition_*.npz' | wc -l) partitions, $(du -sh "workspaces/$NAME" | cut -f1)"
if [ "${KEEP_TAR:-0}" != "1" ]; then rm -f "$TAR" "$TAR.sha256"; echo "Deleted $TAR (KEEP_TAR=1 keeps it)."; fi
