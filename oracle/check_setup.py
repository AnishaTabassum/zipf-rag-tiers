"""Pre-flight check for the cloud VM (run through oracle/check_setup.sh).

1. configuration: profile, object-store endpoint, credentials present
2. tiers: RAM dir on tmpfs, SSD dir on the block volume (not the boot disk)
3. dataset: loads, fits in memory (Full RAM keeps the whole index resident)
   and on the block volume
4. speeds: SSD tier read MB/s (page cache dropped, like the experiments),
   object-storage GET latency and MB/s, partition parse MB/s
   -> saved to <workspace>/bench.json, used by oracle/estimate_run.py
5. uploads the dataset's partitions to Object Storage if they are not there yet
   (one PUT each, only the first time)

Exit code 0 = ready (warnings allowed), 1 = something must be fixed.
"""
import io
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402

import common as C  # noqa: E402

problems, warnings = [], []


def ok(msg):
    print(f"  [ OK ] {msg}")


def warn(msg):
    warnings.append(msg)
    print(f"  [WARN] {msg}")


def fail(msg):
    problems.append(msg)
    print(f"  [FAIL] {msg}")


def findmnt(path, field):
    try:
        return subprocess.run(["findmnt", "-no", field, "--target", path], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return ""


def mem_available_mb():
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024.0
    return float("nan")


print("1. Configuration")
print("   " + C.describe_setup())
s3cfg = C._S3_CFG
for var in (s3cfg["access_key_env"], s3cfg["secret_key_env"]):
    val = os.environ.get(var, "")
    if not val or val == "REPLACE_ME":
        fail(f"{var} is not set (fill in ~/oci.env)")
    else:
        ok(f"{var} set ({val[:4]}...)")
if any(ch in C.S3_ENDPOINT + C.S3_BUCKET for ch in "<$") or "REPLACE_ME" in C.S3_ENDPOINT:
    fail(f"endpoint/bucket incomplete: {C.S3_ENDPOINT} / {C.S3_BUCKET} (fill in OCI_NAMESPACE and OCI_REGION)")
else:
    ok(f"object storage: {C.S3_ENDPOINT}  bucket {C.S3_BUCKET}  prefix {C.S3_PREFIX or '(none)'}")

print("2. Storage tiers")
os.makedirs(C.RAM_DIR, exist_ok=True)
os.makedirs(C.SSD_DIR, exist_ok=True)
ram_fs = findmnt(C.RAM_DIR, "FSTYPE")
(ok if ram_fs == "tmpfs" else warn)(f"RAM dir {C.RAM_DIR} is on {ram_fs or '?'}"
                                    + ("" if ram_fs == "tmpfs" else " (expected tmpfs; run oracle/setup_vm.sh)"))
ssd_src, root_src = findmnt(C.SSD_DIR, "SOURCE"), findmnt("/", "SOURCE")
if ssd_src and ssd_src == root_src:
    fail(f"SSD dir {C.SSD_DIR} is on the boot disk ({root_src}); mount the block volume "
         f"(oracle/mount_block_volume.sh)")
else:
    ok(f"SSD dir {C.SSD_DIR} is on {ssd_src} ({findmnt(C.SSD_DIR, 'SIZE')}), boot disk is {root_src}")

print("3. Dataset")
try:
    ws = C.load_workspace()
except Exception as e:  # noqa: BLE001
    fail(f"cannot load {C.WORKSPACE}: {e}")
    print("\nNOT READY: " + "; ".join(problems))
    sys.exit(1)
sizes = np.array(list(ws["part_mb"].values()))
ok(f"{C.DATASET_NAME}: {ws['num_clusters']} partitions, {ws['total_mb']:.0f} MB "
   f"(partition {sizes.min():.2f}-{sizes.max():.2f} MB, mean {sizes.mean():.2f}), nprobe {C.NPROBE}, "
   f"{len(ws['query_embs'])} queries, stream {len(ws['stream'])}")
if C.MANIFEST:
    m = C.MANIFEST
    ok(f"manifest: {m['n_docs']:,} passages, Recall@10 at nprobe {m['nprobe']} = "
       f"{m['recall_at_10'][str(m['nprobe'])]:.4f} (exhaustive {m['exhaustive_recall_at_10']:.4f})")
need = ws["total_mb"] * (2.0 if C.RAM_FILE_COPY else 1.0) + 1024
avail = mem_available_mb()
(ok if avail > need else fail)(f"memory available {avail:,.0f} MB; Full RAM needs about {need:,.0f} MB")
free_ssd = shutil.disk_usage(C.SSD_DIR).free / 2**20
(ok if free_ssd > ws["total_mb"] * 1.2 else fail)(f"block volume free {free_ssd:,.0f} MB for a {ws['total_mb']:.0f} MB index")

print("4. Speeds")
bench = {"nprobe": C.NPROBE, "mean_partition_mb": float(sizes.mean()), "time": time.strftime("%Y-%m-%d %H:%M:%S")}
rng = np.random.default_rng(0)
cids = sorted(ws["part_path"])
sample = [int(c) for c in rng.choice(cids, size=min(len(cids), max(2 * C.NPROBE, int(300 / max(sizes.mean(), 1e-3)))),
                                     replace=False)]
bench_dir = os.path.join(C.SSD_DIR, "_bench")
shutil.rmtree(bench_dir, ignore_errors=True)
os.makedirs(bench_dir)
t0 = time.perf_counter()
for c in sample:
    shutil.copyfile(ws["part_path"][c], os.path.join(bench_dir, f"p{c}.npz"))
os.sync()
bench_mb = sum(ws["part_mb"][c] for c in sample)
bench["ssd_write_mb_s"] = bench_mb / (time.perf_counter() - t0)


def read_dropcache(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        raw = os.read(fd, os.fstat(fd).st_size)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)
    return raw


paths = [os.path.join(bench_dir, f"p{c}.npz") for c in sample]
for p in paths:
    read_dropcache(p)        # drop anything the copy left in the page cache
t0 = time.perf_counter()
for p in paths:
    read_dropcache(p)
bench["ssd_read_mb_s_sequential"] = bench_mb / (time.perf_counter() - t0)
t0 = time.perf_counter()
with ThreadPoolExecutor(max_workers=C.NPROBE) as pool:
    blobs = list(pool.map(read_dropcache, paths))
bench["ssd_read_mb_s_parallel"] = bench_mb / (time.perf_counter() - t0)
t0 = time.perf_counter()
for b in blobs:
    C.parse_npz(io.BytesIO(b))
bench["parse_mb_s"] = bench_mb / (time.perf_counter() - t0)
shutil.rmtree(bench_dir, ignore_errors=True)
ok(f"SSD tier read {bench['ssd_read_mb_s_sequential']:.0f} MB/s one-at-a-time, "
   f"{bench['ssd_read_mb_s_parallel']:.0f} MB/s with {C.NPROBE} threads (write {bench['ssd_write_mb_s']:.0f} MB/s); "
   f"parse {bench['parse_mb_s']:.0f} MB/s")
mb_per_query = C.NPROBE * sizes.mean()
ok(f"a query reads ~{mb_per_query:.1f} MB -> ~{1000 * mb_per_query / bench['ssd_read_mb_s_parallel']:.0f} ms from the SSD tier")

if not problems:
    try:
        s3 = C.connect_s3(ws, upload_all=False)
        s3.head_bucket(Bucket=C.S3_BUCKET)
        ok(f"bucket {C.S3_BUCKET} reachable")
        key = f"{C.S3_PREFIX}_check/partition.npz"
        c0 = sample[0]
        with open(ws["part_path"][c0], "rb") as f:
            body = f.read()
        s3.put_object(Bucket=C.S3_BUCKET, Key=key, Body=body)
        lat = []
        for _ in range(5):
            t0 = time.perf_counter()
            s3.get_object(Bucket=C.S3_BUCKET, Key=key)["Body"].read()
            lat.append((time.perf_counter() - t0) * 1000)
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=C.NPROBE) as pool:
            list(pool.map(lambda _: s3.get_object(Bucket=C.S3_BUCKET, Key=key)["Body"].read(), range(C.NPROBE)))
        par = time.perf_counter() - t0
        s3.delete_object(Bucket=C.S3_BUCKET, Key=key)
        mb = len(body) / 2**20
        bench["s3_get_ms"] = float(np.median(lat))
        bench["s3_get_mb"] = mb
        bench["s3_read_mb_s_parallel"] = C.NPROBE * mb / par
        ok(f"object storage GET of a {mb:.2f} MB partition: median {bench['s3_get_ms']:.0f} ms; "
           f"{C.NPROBE} in parallel: {bench['s3_read_mb_s_parallel']:.0f} MB/s")
        ratio = bench["ssd_read_mb_s_parallel"] / bench["s3_read_mb_s_parallel"]
        (ok if ratio >= 1.5 else warn)(
            f"SSD tier reads {ratio:.1f}x as fast as object storage"
            + ("" if ratio >= 1.5 else ": the tiers are not in the intended order (RAM > SSD > object). "
               "Block volume speed grows with volume size and VM OCPUs; see docs/ORACLE_WALKTHROUGH.md D1"))

        existing = C.list_keys(s3)
        missing = [c for c in ws["part_path"] if C.s3_key(c) not in existing]
        if missing:
            print(f"5. Uploading {len(missing)} partitions to {C.S3_BUCKET}/{C.S3_PREFIX} "
                  f"({sum(ws['part_mb'][c] for c in missing):.0f} MB, {len(missing)} requests)...")
            t0 = time.perf_counter()
            C.connect_s3(ws, upload_all=True)
            ok(f"uploaded in {time.perf_counter() - t0:.0f}s")
        else:
            print("5. Upload")
            ok(f"all {len(ws['part_path'])} partitions already in {C.S3_BUCKET}/{C.S3_PREFIX}")
    except Exception as e:  # noqa: BLE001
        fail(f"object storage: {type(e).__name__}: {e}")
else:
    print("   (object storage checks skipped until the problems above are fixed)")

with open(os.path.join(C.WORKSPACE, "bench.json"), "w") as f:
    json.dump(bench, f, indent=2)
if C.LEDGER.budget is not None:
    print(f"   Object-storage requests this month on this VM: {C.LEDGER.month_total():,} of {C.LEDGER.budget:,} "
          f"(after this check)")

print()
if problems:
    print("NOT READY. Fix: \n  - " + "\n  - ".join(problems))
    sys.exit(1)
print("READY" + (f" ({len(warnings)} warning(s) above)" if warnings else "") +
      f". Speeds saved to {os.path.join(C.WORKSPACE, 'bench.json')}.")
