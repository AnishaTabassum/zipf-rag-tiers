#!/bin/bash
# Killercoda setup for the original 100k bundle. For Oracle Cloud use oracle/setup_vm.sh
# (see docs/ORACLE_WALKTHROUGH.md).
set -e

BUNDLE_URL="https://github.com/AnishaTabassum/zipf-rag-tiers/releases/download/v1.0-data/rag_cloud_bundle.zip"

echo "=== 1. Installing system tools & Python packages ==="
apt-get update -qq && apt-get install -y -qq unzip wget curl python3-pip
pip install --break-system-packages --root-user-action=ignore --ignore-installed -q numpy pandas pyarrow scipy matplotlib boto3 "moto[server]"

echo "=== 2. Mounting Real RAM Disk (/mnt/ram) & SSD (/mnt/ssd) ==="
mkdir -p /mnt/ram /mnt/ssd
mountpoint -q /mnt/ram || mount -t tmpfs -o size=512M tmpfs /mnt/ram

echo "=== 3. Starting S3 Object Storage Server (port 9000) ==="
pkill -f "moto" || true
nohup bash -c 'command -v moto_server >/dev/null && moto_server -H 127.0.0.1 -p 9000 || python3 -m moto.server -H 127.0.0.1 -p 9000' > /tmp/s3_server.log 2>&1 &

python3 -c '
import time, boto3
s3 = boto3.client("s3", endpoint_url="http://127.0.0.1:9000",
                  aws_access_key_id="minioadmin", aws_secret_access_key="minioadmin",
                  region_name="us-east-1")
for _ in range(15):
    try:
        s3.create_bucket(Bucket="rag-partitions")
        break
    except Exception:
        time.sleep(1)
print("S3 Bucket ready:", [b["Name"] for b in s3.list_buckets()["Buckets"]])
'

echo "=== 4. Downloading & Unpacking Partitioned Vector Data ==="
wget --progress=bar:force "$BUNDLE_URL" -O rag_cloud_bundle.zip
rm -rf cloud_workspace
unzip -q rag_cloud_bundle.zip -d cloud_workspace

echo "=== SETUP COMPLETE! ==="
echo "RAM Tier:    $(df -h /mnt/ram | awk 'NR==2 {print $2}') mounted at /mnt/ram"
echo "SSD Tier:    Ready at /mnt/ssd"
echo "Object Tier: S3 Server running on port 9000 (bucket: rag-partitions)"
echo "Partitions:  $(find cloud_workspace -name 'partition_*.npz' | wc -l) files unpacked"
