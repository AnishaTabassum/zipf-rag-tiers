# Running the Zipf-RAG tiering experiments on Oracle Cloud (Always Free)

This guide takes you from nothing to finished results:

1. **Part A** — build the larger dataset on your own computer
2. **Parts B–E** — create an Oracle Cloud account, a free Arm VM, a block volume (SSD tier) and an Object Storage bucket (object tier)
3. **Parts F–H** — set up the VM, copy the dataset to it, check everything
4. **Part I** — run the experiments (Exp 1–5, including the Exp 5 cost-aware sweep)
5. **Part J** — copy the results back
6. **Part K / L** — staying free, and fixing problems

Every command is meant to be copied as is. Replace only the parts in `<angle brackets>`.
Commands marked **(your computer)** run on your laptop; **(VM)** run on the Oracle VM over SSH.

---

## 0. What you need and how long it takes

| Item | Notes |
|---|---|
| A computer | Windows 10/11, macOS or Linux, 8 GB+ memory, **~15 GB free disk**. An NVIDIA GPU makes Part A much faster but is not needed. |
| Python 3.11 or 3.12 | <https://www.python.org/downloads/> (Windows: tick **"Add python.exe to PATH"**). |
| Git | <https://git-scm.com/downloads> |
| A credit card, or a debit card that works like one | Oracle uses it to verify identity (a small temporary hold, refunded). Prepaid, virtual and single-use cards are refused. The card must allow **international online payments**. |
| A phone number | for the sign-up SMS |

Time: Part A 2–5 h of mostly waiting (CPU) or ~30 min (GPU). Parts B–H about 1 h.
Part I: a smoke test of 1–2 hours, then the full runs, which on `nq-full` take one to
several days of VM time in total (the script prints an estimate before each run).
They run unattended; you only check in now and then.

### Which dataset?

| Name | Passages | Partitions | Index size | Use |
|---|---|---|---|---|
| **`nq-full`** | 2,681,468 (all of NQ) | 2,048 | ~4 GB | **the main dataset**: the whole, unmodified NQ corpus |
| `nq-100k` | 100,000 | 100 | 0.15 GB | the original dataset; also run on Oracle so the platforms can be compared |
| `nq-1m` | 1,000,000 | 1,000 | ~1.5 GB | optional middle point for a scaling curve; reuses the `nq-full` vectors (A4) |

All use the same queries, ground truth, embedding model (all-MiniLM-L6-v2)
and code. **Every command below uses `nq-full`.**

---

## Part A — Build the dataset on your computer

### A1. Get the code (your computer)

Windows (PowerShell):
```powershell
cd $HOME
git clone -b Testing https://github.com/AnishaTabassum/zipf-rag-tiers.git
cd zipf-rag-tiers
py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1
```
If PowerShell refuses to run `Activate.ps1`, run
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, answer `Y`, and try again.

macOS / Linux:
```bash
cd ~
git clone -b Testing https://github.com/AnishaTabassum/zipf-rag-tiers.git
cd zipf-rag-tiers
python3 -m venv venv
source venv/bin/activate
```

### A2. Install the packages (your computer, venv active)

No NVIDIA GPU (or not sure):
```bash
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-prep.txt
```
With an NVIDIA GPU: pick the CUDA command for your system at <https://pytorch.org/get-started/locally/>,
run it instead of the `torch` line above, then `pip install -r requirements-prep.txt`.
Apple Silicon Macs: just `pip install -r requirements-prep.txt` (the GPU, "mps", is used automatically).

### A3. Build `nq-full` (your computer, venv active, inside `zipf-rag-tiers`)

```bash
python prepare_dataset.py --preset nq-full
```

What it does (it prints each step with a time stamp):

| Stage | What happens | Time (typical laptop) |
|---|---|---|
| download | BEIR Natural Questions zip (~0.5 GB) into `data/nq.zip` | minutes |
| select | all 2,681,468 passages of the corpus (this includes every ground-truth passage of the 3,452 test queries) | ~2 min |
| embed | all-MiniLM-L6-v2 vectors (384-d), shows passages/s and ETA | CPU 1.5–4 h, GPU ~15 min |
| cluster | k-means into 2,048 partitions (~1,300 passages, ~2 MB each), writes `partition_XXX.npz` files | 5–15 min |
| evaluate | exact Recall@10 for nprobe 1…64 vs exhaustive search; picks nprobe | 5–15 min |
| pack | `datasets/nq-full.tar` (~4 GB) + `datasets/nq-full.tar.sha256` | a few min |

**If it stops** (closed laptop, crash, Ctrl+C): run the same command again. Finished
stages are skipped and embedding continues from its last checkpoint.

At the end you get a table like this (numbers will differ):
```
   nprobe | Recall@10 | of exhaustive | MB read per query (avg)
        5 |    0.6900 |         90.2% |     10.0
        8 |    0.7300 |         95.4% |     16.0  <- chosen
   exhaustive Recall@10 = 0.7650
```
`nprobe` (how many partitions each query reads) is chosen automatically as the
smallest value reaching 95% of exhaustive-search recall, and saved in the
dataset's `manifest.json`. The experiments read it from there. **Send this table to
the team**; it goes in the paper.

Files produced:
```
datasets/nq-full/build/        big intermediate files (~4 GB) - stay on your computer
datasets/nq-full/workspace/    the experiment input (manifest.json, data/, partitions/)
datasets/nq-full.tar           <- copy this to the VM (Part G)
datasets/nq-full.tar.sha256    <- and this (integrity check)
```

### A4. Optional: `nq-1m` as a middle point (no second embedding run)

Only if the team wants three sizes for a scaling curve. It copies its vectors from
`nq-full`, so it takes minutes:
```bash
python prepare_dataset.py --preset nq-1m --reuse-embeddings datasets/nq-full
```
Then repeat Parts G–I with `nq-1m` in place of `nq-full`.

You do not need to build `nq-100k`; the VM downloads the original bundle directly (Part G).

---

## Part B — Oracle Cloud account

### B1. Sign up

1. Go to <https://www.oracle.com/cloud/free/> → **Start for free**.
2. Country, name, email → verify the email.
3. **Home region: choose carefully, it can never be changed.** Always Free VMs and
   volumes can only be created in the home region. Pick one near you, e.g.
   *India South (Hyderabad)*, *India West (Mumbai)* or *Singapore*. Distance does not
   change the results (the VM talks to Object Storage inside the region); it only
   affects how snappy SSH feels.
4. Address, phone (SMS code), then the card check. Oracle places a small temporary
   hold that your bank releases in a few days; nothing is charged.
   If the card is refused: make sure international online/e-commerce payments are
   enabled for it (often a setting in the bank app), or try another card.
5. Wait for the "Your account is ready" email (minutes, sometimes longer), then sign
   in at <https://cloud.oracle.com>.

You start with a **30-day trial with US$300 credit** on top of the Always Free
resources. Everything in this guide stays inside Always Free, except possibly
Object Storage requests (see B3).

### B2. Set a budget alert (2 minutes, recommended)

Console menu (☰) → **Billing & Cost Management → Budgets → Create budget**:
target your root compartment, amount `1` (USD), alert at 50% actual spend, your email.
You will then get an email if anything ever starts costing money.

### B3. The Always Free limits that matter here

From Oracle's [Always Free resources](https://docs.oracle.com/iaas/Content/FreeTier/resourceref.htm) page (December 2026):

| Resource | Free amount | This guide uses |
|---|---|---|
| Arm VM (Ampere A1) | **2 OCPUs and 12 GB memory** in total (Oracle halved this in 2026; older tutorials say 4/24) | 1 VM, 2 OCPUs, 12 GB |
| Block storage | 200 GB total, boot volumes included | 50 GB boot + 150 GB block volume |
| Object Storage | 20 GB (during the trial: 10 GB Standard); **50,000 API requests per month** | ~4.2 GB (nq-full + nq-100k); requests: see below |
| Outbound data | 10 TB / month | tiny |

**Object Storage requests are the one limit the experiments can exceed.** Every query
that reads a partition from the object tier is one request, and the full Exp 5 sweep on
`nq-full` is likely to need more than 50,000 in a month. The code counts every request it sends,
prints an estimate before each run and **stops before going over 50,000** unless you
allow it. Requests over the allowance cost US$0.0034 per 10,000 (100,000 extra
requests ≈ 3.4 US cents), which comes out of the trial credit while the trial lasts.
**So: do the full runs during the 30-day trial**, and allow going over the free
request count only then (`ALLOW_OVER_BUDGET=1`, Part I4). Oracle does not document
what happens to a free-only (post-trial) account that goes over.

---

## Part C — Create the VM

### C1. Make an SSH key (your computer)

Windows (PowerShell) and macOS/Linux alike:
```bash
ssh-keygen -t ed25519 -f ~/.ssh/oci_zipf -N ""
```
This creates `~/.ssh/oci_zipf` (private key, never share) and `~/.ssh/oci_zipf.pub` (public key).
Show the public key so you can copy it:
- Windows: `Get-Content $HOME\.ssh\oci_zipf.pub`
- macOS/Linux: `cat ~/.ssh/oci_zipf.pub`

### C2. Create the instance (Oracle console)

☰ → **Compute → Instances → Create instance**. Labels can differ slightly between console versions.

1. **Name:** `zipf-rag-a1`. **Compartment:** your root compartment.
2. **Placement:** keep AD-1 for now (see C3 if it fails).
3. **Image and shape → Change shape → Virtual machine → Ampere → `VM.Standard.A1.Flex`**,
   then set **OCPUs = 2** and **Memory = 12 GB** → Select shape.
4. **Change image → Ubuntu → Canonical Ubuntu 24.04** (the aarch64 build is picked
   automatically for the Ampere shape; not the "Minimal" one) → Select image.
5. **Networking:** *Create new virtual cloud network* and *Create new public subnet*
   (defaults are fine). Make sure **Assign a public IPv4 address** is **Yes**.
6. **Add SSH keys → Paste public keys** → paste the whole line from C1.
7. **Boot volume:** leave the default size (about 47–50 GB). Do not enlarge it; the
   remaining ~150 GB of the free 200 GB is for the block volume.
8. **Create.** After 1–2 minutes the state is **Running**. Copy the **Public IP address**
   from the instance page; it is `<VM-IP>` below.

### C3. "Out of capacity for shape VM.Standard.A1.Flex"

Very common: free Arm capacity in a region is often full. In order of what works best:
1. Try the other availability domains (AD-2, AD-3) in Placement, if your region has them.
2. Try again later (early morning or late night local time often works); capacity
   comes back unpredictably, sometimes after hours or days.
3. Create a smaller VM (1 OCPU, 6 GB) when that succeeds, and later grow it:
   Instance → **Edit → Edit shape** → 2 OCPUs / 12 GB (needs a reboot; also subject to capacity).
4. Upgrading the account to **Pay As You Go** (☰ → Billing → Upgrade and Manage
   Payment) is widely reported to make A1 capacity much easier to get. Always Free
   resources stay free after upgrading, but anything beyond them is billed and the
   upgrade cannot be undone. **Ask Mehraj before doing this.**

Do not create more than 2 OCPUs / 12 GB in total: at the end of the trial, A1
instances beyond the free amount are disabled and later deleted.

---

## Part D — Block volume (the SSD tier)

### D1. Create it (Oracle console)

☰ → **Storage → Block Volumes → Create block volume**
- **Name:** `zipf-ssd`, **Compartment:** root
- **Availability domain:** the **same AD as the VM** (shown on the instance page)
- **Volume size and performance → Custom:** size **150 GB**, performance **Balanced (10 VPUs/GB)** (the default; higher performance costs money)
- **Backup policy:** none
- **Create**

150 GB is the most that fits next to a 50 GB boot volume. Balanced performance scales
with size (480 KB/s and 60 IOPS per GB), so 150 GB gives ~72 MB/s and 9,000 IOPS.
That is part of what the experiments measure; note it in the paper.

> **Update after the first `nq-full` smoke run (29 Dec 2026).** At 150 GB the SSD
> tier read ~70 MB/s and object storage ~150-230 MB/s, so object storage was the
> *faster* tier. Trial accounts are limited to 200 GB of block storage in total, so
> the volume stays at 150 GB and its performance is raised to **Ultra High
> Performance, 120 VPUs/GB** (270 MB/s on paper; the VM allows 120 MB/s per OCPU).
> Oracle only supports that level on VMs with 16+ OCPUs and gives no figure for
> smaller ones, so **the measured speed decides**: rerun `oracle/check_setup.sh`,
> which warns when the SSD tier is not at least 1.5x as fast as object storage.
> `ssd_per_gb_month` in `tiers_config.json` must match the VPU setting:
> $0.0255 + VPUs x $0.0017 ($0.2295 at 120, $0.0425 at 10).
> With Pay As You Go, 1,000 GB Balanced on 4 OCPUs (up to 480 MB/s) is the
> alternative; a volume cannot be shrunk, and it is billed after the trial.

### D2. Attach it to the VM (Oracle console)

Instance page → **Attached block volumes** (under Resources or a "Storage" tab) → **Attach block volume**
- Volume: `zipf-ssd`
- **Device path: `/dev/oracleoci/oraclevdb`**
- **Attachment type: Paravirtualized** (no iSCSI commands needed)
- Access: **Read/Write**
- **Attach**, wait until it shows **Attached**.

Formatting and mounting happen in Part F.

---

## Part E — Object Storage bucket and S3 keys (the object tier)

### E1. Bucket (Oracle console)

☰ → **Storage → Object Storage & Archive Storage → Buckets**
- **Compartment:** the **root** compartment (buckets used through the S3 API live there by default)
- **Create bucket:** name `rag-partitions`, default storage tier **Standard**, leave the rest → **Create**

Open the bucket: the details show the **Namespace** (a short random string). Note it.
You can also find it under Profile menu (top right) → **Tenancy: <name>** → *Object storage namespace*.

### E2. Region identifier

Top bar → region name → **Manage regions**: your home region's identifier, e.g.
`ap-hyderabad-1`, `ap-mumbai-1`, `ap-singapore-1`.

### E3. Customer secret key (S3 credentials)

Profile menu (top right) → **My profile** (or **User settings**) → **Customer secret keys**
(in some consoles under the **Tokens and keys** tab) → **Generate secret key**
- Name: `zipf-rag`
- **Copy the secret now.** It is shown only once.
- Close the dialog; the list now shows the **Access key** for it. Copy that too.

Keep these four values for Part F4: namespace, region identifier, access key, secret.

---

## Part F — Set up the VM

### F1. Connect (your computer)

```bash
ssh -i ~/.ssh/oci_zipf ubuntu@<VM-IP>
```
Type `yes` the first time. You are now on the VM (prompt `ubuntu@zipf-rag-a1:~$`).
Problems connecting: see Part L.

### F2. Code and Python environment (VM)

```bash
sudo apt-get update && sudo apt-get install -y git
git clone -b Testing https://github.com/AnishaTabassum/zipf-rag-tiers.git
cd ~/zipf-rag-tiers
bash oracle/setup_vm.sh
```
This installs Python packages into `~/zipf-rag-tiers/venv` (numpy, pandas, boto3,
pyarrow: all have ready-made wheels for the VM's Arm CPU, nothing compiles), mounts
the RAM tier (tmpfs at `/mnt/ram`) and creates `~/oci.env`. It ends with a warning
that `/mnt/blockvol` is not mounted yet; that is the next step.

### F3. Mount the block volume (VM)

```bash
lsblk
bash oracle/mount_block_volume.sh /dev/oracleoci/oraclevdb
```
`lsblk` should show a 150G disk (usually `sdb`) next to the boot disk (`sda`). The
script formats it only if it is empty, mounts it at `/mnt/blockvol` and adds it to
`/etc/fstab` so it comes back after a reboot. Expected last line:
`Mounted: /dev/sdb ext4 147.1G  (SSD tier dir: /mnt/blockvol/partitions)`.

### F4. Credentials (VM)

```bash
nano ~/oci.env
```
Replace the four `REPLACE_ME` values (namespace, region, access key, secret; the bucket
is already `rag-partitions`). Save with **Ctrl+O, Enter**, exit with **Ctrl+X**.
The file is readable only by you (`chmod 600`) and is never committed.

---

## Part G — Copy the dataset to the VM

### G1. Upload the tar (your computer, in `zipf-rag-tiers`)

```bash
scp -i ~/.ssh/oci_zipf datasets/nq-full.tar datasets/nq-full.tar.sha256 ubuntu@<VM-IP>:~/zipf-rag-tiers/workspaces/
```
(~4 GB: 15 minutes to a few hours depending on your upload speed; at 10 Mbit/s upload it takes about an hour.) If the upload breaks,
resume instead of starting over:
```bash
sftp -i ~/.ssh/oci_zipf ubuntu@<VM-IP>
sftp> cd zipf-rag-tiers/workspaces
sftp> reput datasets/nq-full.tar
sftp> put datasets/nq-full.tar.sha256
sftp> bye
```

### G2. Unpack (VM)

```bash
cd ~/zipf-rag-tiers
bash oracle/unpack_dataset.sh workspaces/nq-full.tar
bash oracle/unpack_dataset.sh original-100k
```
The first checks the sha256 (`nq-full.tar: OK`), unpacks to `workspaces/nq-full/` and
deletes the tar. The second downloads the original 100k bundle into `workspaces/nq-100k/`.

---

## Part H — Check everything (VM)

```bash
cd ~/zipf-rag-tiers
bash oracle/check_setup.sh nq-full
```
It checks the credentials, that the RAM tier is tmpfs and the SSD tier is the block
volume, that the dataset fits in memory and on disk, measures the SSD and Object
Storage speeds (saved for the estimate), and **uploads the partitions to the bucket**
the first time (one request per partition: 2,048 for `nq-full`, ~4 GB, a few minutes). It ends with `READY`
or `NOT READY` and the list of things to fix (see Part L).

Do the same for the 100k dataset:
```bash
bash oracle/check_setup.sh nq-100k
```

---

## Part I — Run the experiments (VM)

### I1. Always inside tmux

Runs take hours; tmux keeps them alive if SSH disconnects or you close the laptop.
```bash
tmux new -s exp
cd ~/zipf-rag-tiers
```
- Detach (leave it running): **Ctrl+b**, then **d**
- Come back later (after `ssh` again): `tmux attach -t exp`

### I2. Smoke test first (about 1–2 hours on `nq-full`; the estimate it prints is more precise)

```bash
bash oracle/run_experiments.sh nq-full smoke
```
Runs all five experiments on a short stream (2 x 600 queries), Exp 5 with one repeat
at 20% RAM. It must end with `=== Done ===` and every line of the status ending in
`exit=0`. If any experiment failed, its log is in the run folder (Part L).

### I3. Full runs

`nq-full` runs are long (each query reads several tens of MB from the SSD tier), so
split them into two sessions. Start each one in tmux and check the estimate it prints.

```bash
# session 1: baselines and Exp 3-4 (several hours)
EXPS="1 2 3 4" bash oracle/run_experiments.sh nq-full full

# session 2: the Exp 5 cost-aware sweep (the longest part, possibly a day or more)
EXPS=5 bash oracle/run_experiments.sh nq-full full

# the original 100k dataset, for the platform comparison (an hour or two)
bash oracle/run_experiments.sh nq-100k full
```
If the Exp 5 estimate is longer than you can wait, run 2 repeats instead of 3:
`REPEATS=2 EXPS=5 bash oracle/run_experiments.sh nq-full full`.

Before starting, each prints an estimate, for example (made-up numbers):
```
                                                                time  object GETs
  Exp 1 Full RAM                                              0.10 h            0
  Exp 2A Full SSD                                             0.25 h            0
  Exp 2B Full object storage (1000 queries)                   0.20 h        8,000
  ...
  TOTAL                                                       7.50 h       60,000
Free object-storage requests left this month on this VM: 48,500 of 50,000
```
then runs Exp 1, 2, 3, 4 and 5 (the cost-aware sweep: adaptive / static / LRU at 5,
10, 20 and 40% RAM, plus Full SSD and Full RAM references, 3 repeats in shuffled
order). Results are saved after every Exp 5 run, so a crash loses at most one run.

Watch progress from a second SSH window: `tail -f ~/zipf-rag-tiers/runs/*/exp5_log.txt`.

### I4. If the estimate says "Stopped before running anything"

The runs could go over the 50,000 free Object Storage requests this month. Choose one:

- **During the trial (recommended):** allow it; the few cents come out of the trial credit.
  ```bash
  ALLOW_OVER_BUDGET=1 EXPS=5 bash oracle/run_experiments.sh nq-full full
  ```
- **Fit inside the free count:** run less, e.g. Exp 5 with 2 repeats at two budgets, or
  fewer Full-object-storage queries:
  ```bash
  REPEATS=2 RAM_FRACS=0.10,0.20 FULL_S3_MAX_QUERIES=500 bash oracle/run_experiments.sh nq-full full
  ```

### I5. Running parts only

```bash
EXPS=5 bash oracle/run_experiments.sh nq-full full            # only the Exp 5 sweep
EXPS="1 2" bash oracle/run_experiments.sh nq-full full        # only the baselines
```
Other settings (put them before `bash`, as above):

| Variable | Default (full) | Meaning |
|---|---|---|
| `EXPS` | `1 2 3 4 5` | which experiments |
| `QUERIES_PER_PHASE` | `1750` | queries before the first popularity shift and after each one (smoke: 600) |
| `SHIFTS` | `rotate` | popularity shifts in order; `rotate,swap,gradual` gives three (see `CHANGES.md`) |
| `REPEATS` | `3` | Exp 5 repeats |
| `RAM_FRACS` | `0.05,0.10,0.20,0.40` | Exp 5 RAM budgets (fraction of index size) |
| `POLICIES` | `adaptive,static,lru` | Exp 5 policies |
| `HOLD_DEMOTIONS` | `1` | Exp 5 adaptive: nothing goes to object storage until the second move after a shift; `0` = old behaviour |
| `FULL_S3_MAX_QUERIES` | `1000` | Exp 2B (Full object storage) query count; `0` = whole stream |
| `NPROBE` | from `manifest.json` | override nprobe |
| `ALLOW_OVER_BUDGET` | `0` | `1` = allow more than 50,000 object requests this month |

### I6. Memory note

The `nq-full` index (~4 GB) fits the VM's 12 GB memory for the Full RAM runs. Do not
run two experiments at the same time on the VM: it would not fit, and the timings
would disturb each other.

---

## Part J — Copy the results back

Every run creates a folder and a packed copy:
```
~/zipf-rag-tiers/runs/nq-full_full_20261222-031500/          (folder)
~/zipf-rag-tiers/runs/nq-full_full_20261222-031500.tar.gz    (the same, packed)
```
The last lines of the run print the exact copy command. On **your computer**:
```bash
mkdir oracle-results
cd oracle-results
scp -i ~/.ssh/oci_zipf "ubuntu@<VM-IP>:~/zipf-rag-tiers/runs/*.tar.gz" .
tar -xzf nq-full_full_20261222-031500.tar.gz
```
(`tar` is built into Windows 10/11 PowerShell too.)

What is inside each run folder:

| File | Content |
|---|---|
| `run_info.txt` | date, git commit, every setting, CPU/memory/disk of the VM, package versions |
| `manifest.json` | dataset: size, partitions, nprobe, recall table |
| `bench.json`, `estimate.txt` | measured tier speeds; the pre-run estimate |
| `tiers_config.json` | prices and tier locations used |
| `exp1_full_ram.csv` … `exp4_adaptive_tiering.csv` | one row per query: latency, tier hits, recall |
| `exp4_rebalance_events.csv` | Exp 4 migrations |
| `exp5_queries/` | Exp 5: one CSV per run with every query, and the query stream of each repeat |
| `exp5_runs.csv`, `exp5_summary.csv` | Exp 5: one row per run; mean ± std per policy and RAM budget, with `meets_goal` |
| `expN_log.txt` | full console output (the summary tables are at the end) |
| `status.txt` | exit code of each experiment |

Send the `.tar.gz` files to Mehraj (or put them in the shared drive). They are not
committed from the VM.

---

## Part K — Staying free, and cleaning up

- Keep to 1 VM with 2 OCPUs / 12 GB, 50 GB boot + 150 GB block volume, < 10 GB in the bucket.
- Oracle may reclaim an Always Free VM that is **idle for 7 days** (CPU, network and
  memory use under 20%). Copy results off promptly; the VM itself can be recreated.
- **Before the trial ends:** keep the bucket under 20 GB (over 20 GB at trial end,
  Oracle deletes all objects). Delete a dataset's objects when done:
  ```bash
  cd ~/zipf-rag-tiers && source venv/bin/activate && source ~/oci.env
  python -c "import common as C, boto3; s3=C.connect_s3({'part_path':{}}, upload_all=False); [s3.delete_object(Bucket=C.S3_BUCKET, Key=k) for k in C.list_keys(s3, 'nq-full/')]"
  ```
  (or in the console: bucket → select objects → Delete).
- When the project is finished: delete the customer secret key (Profile → Customer secret keys).

---

## Part L — Troubleshooting

| Symptom | Fix |
|---|---|
| `ssh: connect ... Connection timed out` | Wrong IP, or the VM has no public IP (Instance → Attached VNICs → edit → assign public IP). The default subnet allows port 22. |
| `Permission denied (publickey)` | User must be `ubuntu`; use the private key whose `.pub` you pasted (`-i ~/.ssh/oci_zipf`). |
| Windows: `UNPROTECTED PRIVATE KEY FILE` or `bad permissions` | `icacls $HOME\.ssh\oci_zipf /inheritance:r` then `icacls $HOME\.ssh\oci_zipf /grant:r "$($env:USERNAME):(R)"` |
| `Out of capacity for shape VM.Standard.A1.Flex` | Part C3. |
| `check_setup`: `SSD dir ... is on the boot disk` | The block volume is not mounted: Part D2 (attached?) and F3. |
| `check_setup`: `OCI_S3_ACCESS_KEY_ID is not set` / `endpoint incomplete` | Fill in `~/oci.env` (F4). |
| `SignatureDoesNotMatch` / `InvalidAccessKeyId` | Access key or secret wrong (secrets cannot be shown again: generate a new key), or `OCI_REGION` is not your home region. |
| `NoSuchBucket` | Bucket name, namespace or region wrong; or the bucket is not in your home region. |
| `AccessDenied` / 403 on the bucket | The secret key belongs to a user without Object Storage rights; use the account you signed up with. |
| `Object-storage request budget reached` | Part I4. |
| An experiment shows `exit=137` or `Killed` | Out of memory: are you on 12 GB? Close other programs; check `free -h`, then run `EXPS="1"` alone to see whether Full RAM fits. |
| `No space left on device` | `df -h`; delete old `runs/*/` folders after copying their `.tar.gz`, and finished `workspaces/*.tar`. |
| `pip` tries to compile something on the VM | Run `venv/bin/pip install --upgrade pip` and run `bash oracle/setup_vm.sh` again. |
| Part A: `ssl.SSLCertVerificationError` (macOS) | Run *Install Certificates.command* from your Python folder in Applications. |
| Part A: very slow embedding | Normal on CPU (it shows the ETA). Leave it running; it resumes if interrupted. |

---

## Appendix 1 — Arm (aarch64) compatibility

The VM has an Ampere Arm CPU (`uname -m` prints `aarch64`). Everything the experiments
use has prebuilt Linux aarch64 wheels on PyPI: numpy, pandas, pyarrow, boto3/botocore.
The Killercoda-only `moto` S3 emulator is not needed on Oracle. PyTorch and transformers
(only for Part A) also have aarch64 wheels, so Part A *could* run on the VM, but with 2
OCPUs the embedding would take several times longer than on a typical laptop.

## Appendix 2 — Preparing the dataset on the VM instead (fallback)

Only if no computer can do Part A:
```bash
cd ~/zipf-rag-tiers && source venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu && pip install -r requirements-prep.txt
python prepare_dataset.py --preset nq-full --out /mnt/blockvol/datasets --zip /mnt/blockvol/nq.zip
tar -xf /mnt/blockvol/datasets/nq-full.tar -C workspaces/
```
Run it inside tmux; it resumes if interrupted. On 2 OCPUs embedding `nq-full` can take a day.

## Appendix 3 — How the code handles datasets

See `CHANGES.md` (section "Larger datasets and Oracle Cloud") for what changed:
dataset manifest with nprobe, the v2 query stream for many partitions, per-dataset
object-key prefixes, the request counter, and the run scripts.
