#!/bin/bash
set -e

BUNDLE_URL="https://github.com/AnishaTabassum/zipf-rag-tiers/releases/download/v1.0-data/rag_cloud_bundle.zip"

echo "=== 1. Installing system tools & Python packages ==="
apt-get update -qq && apt-get install -y -qq unzip wget curl python3-pip
pip install --break-system-packages -q numpy pandas boto3 scipy matplotlib || pip install -q numpy pandas boto3 scipy matplotlib

echo "=== 2. Mounting Real RAM Disk (/mnt/ram) & SSD (/mnt/ssd) ==="
mkdir -p /mnt/ram /mnt/ssd /mnt/minio_data
mountpoint -q /mnt/ram || mount -t tmpfs -o size=512M tmpfs /mnt/ram

echo "=== 3. Installing & Starting MinIO (S3 Object Storage) ==="
if [ ! -f /usr/local/bin/minio ]; then
    wget -q https://dl.min.io/server/minio/release/linux-amd64/minio -O /usr/local/bin/minio
    wget -q https://dl.min.io/client/mc/release/linux-amd64/mc -O /usr/local/bin/mc
    chmod +x /usr/local/bin/minio /usr/local/bin/mc
fi

pkill -f "minio server" || true
MINIO_ROOT_USER=minioadmin MINIO_ROOT_PASSWORD=minioadmin \
    nohup minio server /mnt/minio_data --address ":9000" --console-address ":9001" > /tmp/minio.log 2>&1 &
sleep 3

mc alias set local http://127.0.0.1:9000 minioadmin minioadmin >/dev/null
mc mb --ignore-existing local/rag-partitions >/dev/null

echo "=== 4. Downloading & Unpacking Partitioned Vector Data ==="
wget -q --show-progress "$BUNDLE_URL" -O rag_cloud_bundle.zip
rm -rf cloud_workspace
unzip -q rag_cloud_bundle.zip -d cloud_workspace

echo "=== SETUP COMPLETE! ==="
echo "RAM Tier:    $(df -h /mnt/ram | awk 'NR==2 {print $2}') mounted at /mnt/ram"
echo "SSD Tier:    Ready at /mnt/ssd"
echo "Object Tier: MinIO S3 running on port 9000 (bucket: rag-partitions)"
echo "Partitions:  $(ls cloud_workspace/partitions | wc -l) files unpacked"