# Changes on branch `fix/exp4-and-measurement`

`main` is untouched. This branch fixes the Experiment 4 controller and the
measurement setup shared by all four experiments.

## How to run

Same as before (`setup.sh`, then `python3 exp1_full_ram.py` ... `exp4_adaptive_tiering.py`
from the folder that holds `cloud_workspace/`). New options:

| Variable | Default | Meaning |
|---|---|---|
| `TIERS_PROFILE` | `killercoda` | Profile in `tiers_config.json` (`killercoda` or `oracle`) |
| `RESIDENT_RAM` | `1` | RAM tier keeps partitions in process memory (0 = v1: re-read tmpfs file each probe) |
| `PARALLEL_FETCH` | `1` | Fetch the 5 probed partitions concurrently (0 = v1: one after another) |
| `LEGACY_PRICES` | `0` | 1 = v1 per-MB prices, to reproduce the original report |
| `DRIFT_TVD_THRESHOLD` | `auto` | Exp 4 threshold; a number (e.g. `0.32`) fixes it as in v1 |
| `REF_WINDOW` | `300` | Exp 4: queries used to rebuild the reference after a rebalance |
| `REFINE_REBALANCE` | `1` | Exp 4: rebalance again once that reference is complete |

To measure the way v1 did (file re-read on every RAM probe, sequential fetch,
v1 prices): `RESIDENT_RAM=0 PARALLEL_FETCH=0 LEGACY_PRICES=1`. This does **not**
reproduce v1's Exp 3 and Exp 4 exactly: budgets are now in MB, and Exp 4 rebuilds
its reference differently, even with `DRIFT_TVD_THRESHOLD=0.32`. To get the v1
numbers, run the v1 scripts from `main`.

## Switching to Oracle Cloud

Follow `docs/ORACLE_WALKTHROUGH.md`. The `oracle` profile reads the endpoint, region,
bucket and keys from `~/oci.env` (template: `oracle/oci.env.example`); nothing in
`tiers_config.json` needs editing.

## What changed

### New shared module `common.py`
The four scripts duplicated ~80 lines of loading code each. They now share
loading, the query stream, tier reads, migration, query timing and the cost
model, so every experiment measures the same way.

### Measurement fixes (all experiments)
- **RAM tier is really in memory.** v1 re-read and parsed the `.npz` from tmpfs on
  every probe, so "RAM" cost ~10 ms per query, mostly parsing. RAM partitions are
  now parsed once and kept as arrays (files stay in `/mnt/ram` for the footprint).
- **Parallel probe fetch** for SSD and object storage, as real systems do.
- **Real per-GB prices** from the config. v1's per-MB prices were about 2.5x (RAM),
  25x (SSD) and 10x (S3 storage) the real ones.
- **Clean tier directories** before each run; v1 results depended on which
  experiment ran before.

### `step4_workload_and_tiers.py` marked as legacy
It builds a different workload (10k queries, Zipf 1.0, 5-partition swap) and a
simulated S3 latency that no experiment uses. The experiments use the stream in
`common.py` (Zipf 1.2, full ranking flip at Q1750). The script now says so and
is not needed to run Exp 1-4.

### Object storage client
Checksum headers are only sent when an operation requires them, so uploads work
against S3-compatible stores such as Oracle's that reject boto3's default
checksums.

### Experiment 3
- RAM / SSD budgets are 20% / 30% of the index **in MB**, not 20 / 30 partitions.

### Experiment 4
- **Migration stalls are charged.** Migration blocks the loop, so its time is added
  to the next query's `latency_ms`; `service_ms` is the query alone. v1 measured
  latency before migrating and never charged it.
- **Same MB budgets as Exp 3.**
- **Calibrated drift threshold.** v1 used 0.32 by hand while no-drift TVD already
  reached 0.20. The threshold is now the 99th percentile of no-drift TVD
  (bootstrapped from the reference queries) x 1.2, recalibrated after each rebalance.
- **Stable reference after a rebalance.** v1 replaced the reference with one noisy
  100-query window. Now a fresh 300-query reference is collected (no drift checks
  meanwhile) and placement is refined with it. This replaces the v1 "stabilization"
  rebalance that always fired 100 queries later.
- **Reports false triggers, detection delay and migration GET cost**, and writes
  `results/exp4_rebalance_events.csv`.

## Test run (sandbox, not the lab VM)

All four scripts ran end to end in a Linux sandbox (tmpfs RAM, local disk,
moto S3), default settings. Numbers are not comparable to the Killercoda results.

| Setup | Monthly cost | Mean latency | Post-drift mean | Recall@10 |
|---|---|---|---|---|
| Exp 1 Full RAM | $0.867 | 0.75 ms | 0.70 ms | 0.7310 |
| Exp 2A Full SSD | $0.011 | 15.16 ms | 14.32 ms | 0.7310 |
| Exp 2B Full S3 | $2.003 | 39.31 ms | 38.63 ms | 0.7310 |
| Exp 3 Static | $0.942 | 19.45 ms | 23.90 ms | 0.7310 |
| Exp 4 Adaptive | $0.710 | 16.61 ms | 18.13 ms | 0.7310 |

Exp 4: calibrated threshold 0.262, drift detected at Q1799 (49 queries after the
drift; v1 needed 99), 0 false triggers, 98 partitions / 145 MB moved in two rebalances.

Full SSD is still cheaper than every tiered setup and faster than both, at this
index size. Tiering only pays off once RAM is needed for latency or the index
is too big for one machine's disk, which is why a larger dataset is the next step.

## Experiment 5: cost-aware adaptive tiering sweep (`exp5_cost_aware_sweep.py`)

Goal: **mean latency below Full SSD at a monthly cost below Full RAM**.

**Placement rule** (`common.cost_aware_placement`):
1. RAM: partitions with the most reads per MB, up to a RAM budget.
2. Object storage: partitions read less often than their SSD/object break-even,
   `reads/month < (ssd_price - object_price) x size_GB / price_per_GET`
   (about 200 reads/month for a 1.5 MB partition at AWS prices).
3. SSD: everything else.
Prices come from the active profile in `tiers_config.json`.

**Policies**, each at every RAM budget (default 5, 10, 20, 40% of index size):
- `adaptive`: EWMA read rates + calibrated TVD drift detection (Exp 4 controller),
  re-placing with the rule above on drift.
- `static`: the same rule from the first 500 queries, never updated.
- `lru`: SSD/object base placement, RAM as an LRU cache of the same MB budget.
Plus Full SSD and Full RAM references. Everything is repeated (`REPEATS=3`) in a
shuffled order so VM speed changes spread over all runs.

**Run** (after `setup.sh`; takes about 35-40 minutes with the defaults, so start
it in a fresh Killercoda session; results are saved after every run):
```
python3 exp5_cost_aware_sweep.py 2>&1 | tee results/exp5_log.txt
```
Shorter: `REPEATS=2 RAM_FRACS=0.10,0.20 python3 exp5_cost_aware_sweep.py`.

**Outputs:** `results/exp5_runs.csv` (one row per run) and
`results/exp5_summary.csv` (mean and std per policy and budget, with a
`meets_goal` column).

**Sandbox test** (1 repeat, budgets 10% and 20%; not the lab VM): Full SSD 17.29 ms
and $0.011/mo, Full RAM 1.02 ms and $0.867/mo. At 20% RAM ($0.180/mo): adaptive
11.00 ms, static 12.60 ms, LRU 14.14 ms. At 10% ($0.09/mo): 15.1-16.1 ms for all
three. All configurations met the goal. The rule put nothing on object storage:
every partition is read 4,000+ times/month at 1M queries/month, far above the
~200 break-even. Expect object storage to be used only with the larger dataset.

## Larger datasets and Oracle Cloud

Step-by-step guide for running everything: **`docs/ORACLE_WALKTHROUGH.md`**.
Nothing changes for the original 100k bundle on Killercoda: `setup.sh` and the
experiment commands work as before, and the query stream is identical (checked
against the committed `results/workload_stream.npy`).

### New: `prepare_dataset.py` (run on your own computer)
Builds a dataset of any size from BEIR Natural Questions, replacing
step1 -> step2 -> step3 -> pack_for_cloud.py for sizes other than 100k:
`python prepare_dataset.py --preset nq-1m` (1M passages, 1,000 partitions) or
`--preset nq-full` (all 2,681,468, 2,048 partitions), or `--name/--docs/--partitions`.
- Same selection rule (all ground-truth passages + first passages of the corpus),
  same model and pooling as step1/step2.
- Streams the corpus instead of holding it in memory; embeddings go to a
  memory-mapped file with checkpoints, so an interrupted run resumes.
- k-means is trained on a sample (default 300k vectors) and assigns every passage
  in chunks, so 2.7M x 2,048 fits in laptop memory.
- **nprobe is chosen per dataset**: exact Recall@10 for nprobe 1..64 and for
  exhaustive search, smallest nprobe reaching 95% of exhaustive (`--recall-target`).
  Fixed nprobe=5 would read 5% of the index at 100 partitions but 0.5% at 1,000.
- Writes `manifest.json` (sizes, nprobe, recall table) and JSON queries/qrels
  (no pandas pickles, so no version issues between machines), packs a `.tar` + sha256.

### Experiments (`common.py`, exp1-exp5)
- `WORKSPACE` selects the dataset; nprobe comes from its manifest (`NPROBE` overrides).
- `RESULTS_DIR` (default `results`) is where CSVs go; the run scripts give each run its own folder.
- `QUERIES_PER_PHASE` sets the stream length (default 1750, as before).
- **Stream v2 for new datasets**: Zipf over the partitions that are the nearest
  centroid of at least one query. With 1,000+ partitions many have no such query,
  and v1 turned their draws into random queries, flattening the Zipf curve. The
  drift still rotates the ranking by half. The original bundle keeps v1.
- Number of partitions is read from the data (was fixed at 100).
- Object keys get a per-dataset prefix (`S3_PREFIX`, default `<dataset>/`), so one
  bucket holds several datasets; bucket listing is paginated (>1,000 objects) and
  uploads run in parallel.
- **Request counter**: every object-storage request is counted. With the oracle
  profile, a ledger in `~/.zipf_rag_s3_requests.json` keeps the month's total and
  requests stop at the Always Free 50,000/month unless `ALLOW_OVER_BUDGET=1`.
- `RAM_FILE_COPY`: with `RESIDENT_RAM=1` (default) the tmpfs file copy of RAM-tier
  partitions is no longer written; it was never read in that mode and doubled the
  memory of Full RAM (matters on the 12 GB Oracle VM). Measurements are unchanged.
- Exp 2: `FULL_S3_MAX_QUERIES` runs Full object storage on part of the stream, and
  `EXP2_TIERS` picks the baselines, to fit the free request allowance.
- `tiers_config.json` values can read environment variables (`${OCI_REGION}`), so the
  oracle profile needs no editing. Endpoint uses Oracle's current domain
  (`<namespace>.compat.objectstorage.<region>.oci.customer-oci.com`).
- Oracle prices updated: SSD tier is block volume storage **plus** Balanced
  performance units ($0.0255 + $0.017 = $0.0425/GB-month). Without the performance
  units SSD and object storage had the same price, so the Exp 5 break-even was 0 and
  nothing would ever go to object storage.

### New: `oracle/` scripts (run on the VM)
| Script | Does |
|---|---|
| `setup_vm.sh` | packages, venv, tmpfs RAM tier, `~/oci.env` template |
| `mount_block_volume.sh <dev>` | formats (only if empty) and mounts the block volume at `/mnt/blockvol` |
| `unpack_dataset.sh <tar>` / `original-100k` | verifies sha256 and unpacks into `workspaces/` |
| `check_setup.sh <dataset>` | checks tiers, memory, disk, credentials; measures tier speeds; uploads partitions |
| `estimate_run.py` | time and object-request estimate before a run (exact for static placements) |
| `run_experiments.sh <dataset> smoke\|full` | runs Exp 1-5 into `runs/<dataset>_<mode>_<time>/` with logs, settings and machine info, then packs it as `.tar.gz` |

### Tested
In a Linux sandbox on a synthetic NQ-shaped dataset (20k passages, 64 partitions,
fake embeddings): all prepare stages incl. resume after interruption and
`--reuse-embeddings`; the recall evaluation matches brute-force IVF search exactly;
all five experiments and the oracle scripts (`check_setup`, `estimate_run`,
`run_experiments.sh smoke`) against a local S3 emulator; the request budget stops a
run before it goes over. Not tested: the real embedding model download, and real OCI.

## Fixes after the first Oracle smoke run (29 Dec 2026)

Results from before and after these changes are not directly comparable.

**All experiments (`common.py`)**
- **Copies are finished before timing starts** (`SYNC_WRITES=1`, default). Copying
  the index into the SSD tier left data in the page cache that was still being
  written while the first queries ran: the first 18 Full SSD queries averaged
  1,793 ms against ~957 ms later, which inflated p99.
- **Migration time includes writing to the disk.** Before, a migration ended when
  the files were in the page cache (the smoke run "moved" 217 MB/s on a 70 MB/s
  disk), and later queries paid for it. Stalls are now longer and honest.
- **Connection pool = nprobe.** It was 16 while nprobe is 32, so half of the
  object-storage connections were reopened for every query.
- `STREAM_SEED` (default 42) selects the query stream.

**Experiment 5**
- **The first 500 queries are no longer scored.** They train the placement, so
  scoring them favoured `static` and `adaptive`. `mean_all_ms` keeps the old mean.
  Exp 1-4 still report all queries; their CSVs have every query, so the same cut
  can be made there.
- **A new query stream per repeat** (seeds 42, 43, 44; `NEW_STREAM_PER_REPEAT=0`
  for the old behaviour). Repeats used one stream, so their spread showed only
  machine noise. All policies of a repeat share its stream, and the log prints the
  paired difference adaptive - LRU and adaptive - static per repeat.
- **Migration GETs are in the adaptive cost** (`migration_get_cost`), as in Exp 4.
- **Every query is saved** in `exp5_queries/`.

**Oracle profile**
- RAM price is now E5 memory ($0.002/GB-hour = $1.46/GB-month); it was A1's.
- SSD price is for a 120 VPU volume ($0.2295/GB-month; $0.0425 at 10 VPU). This also
  raises the break-even, so a few more rarely read partitions go to object storage.
- `check_setup.sh` warns when the SSD tier is not at least 1.5x as fast as object
  storage. `estimate_run.py` follows the per-repeat streams.
- The SSD price covers the GB used by the index. Its speed comes from a much larger
  provisioned volume; say so in the paper.

## More popularity shifts (30 Dec 2026)

The query stream had one popularity shift. `SHIFTS` now sets how many there are and of
what kind; `QUERIES_PER_PHASE` queries run before the first shift and after each one.

```bash
SHIFTS=rotate,swap,gradual ALLOW_OVER_BUDGET=1 EXPS=5 bash oracle/run_experiments.sh nq-full full
```

| Kind | What happens to the popularity ranking |
|---|---|
| `rotate` | everything changes at once: the ranking is rolled by half its length (the shift used so far) |
| `swap` | every other one of the 20 most popular partitions trades places with a rarely used one; the rest stay |
| `gradual` | the ranking is rolled by a quarter, and queries move to it bit by bit over the first half of the phase |
| `return` | the ranking of the first phase comes back |

- **The default is still `rotate`**, so runs without `SHIFTS` give the same queries as
  before, and the finished full run (`nq-full_full_20261229-185544`) stays reproducible.
- A stream that starts with `rotate` has the same first 3,500 queries as the old one.
- These shifts are synthetic: the questions are real, their order and popularity are not.
- "Post-drift" figures cover everything after the **first** shift. With several shifts
  Exp 5 also reports the mean latency of each phase (`phase0_ms`, `phase1_ms`, ...).
- `detect_delays` lists the detection delay per shift ("-" = missed), `extra_triggers`
  counts further triggers after a shift was already detected. Per-query files have a
  `phase_no` column. Exp 4 prints the delay of every shift.
- Three shifts double the stream (7,000 queries per run), so a run takes about twice as long.

## Hold back moves to object storage (31 Dec 2026)

Experiment 5, adaptive policy only. After each shift adaptive moves data twice: once when
it detects the shift, and again 300 queries later with better counts. The first move
rests on few queries, so many useful partitions looked unread and were sent to object
storage; in the Oracle run `nq-full_full_20261230-142548` 73% of the partitions fetched
back at the second move had been sent there by the first one. Each needs a GET and an SSD
write while a query waits.

- **`HOLD_DEMOTIONS=1` (new default):** the first move sends nothing to object storage;
  partitions that would have gone there go to, or stay on, the SSD. The second move decides.
- **`HOLD_DEMOTIONS=0`:** the old behaviour, needed to reproduce earlier runs. Replaying
  the run above with it gives the same tier hits for every query and the same cost.
- Detection, LRU, static, the references and Exp 1-4 are unchanged. Exp 4 has a fixed SSD
  budget, so it cannot hold partitions back in the same way.
- `run_info.txt` and the first line of `exp5_log.txt` record the setting.

Simulated on `nq-full` with three shifts, mean of 12 query streams (modelled latency,
not measured):

| RAM | Mean ms, old / new / LRU | Waiting per run, old / new | $ per month, old / new / LRU |
|---|---|---|---|
| 5% | 188 / 184 / 210 | 81 / 39 s | 1.63 / 1.47 / 1.64 |
| 10% | 153 / 150 / 174 | 86 / 44 s | 1.87 / 1.70 / 1.85 |
| 20% | 114 / 111 / 125 | 92 / 53 s | 2.34 / 2.18 / 2.31 |
| 40% | 70 / 68 / 69 | 92 / 62 s | 3.29 / 3.12 / 3.30 |
