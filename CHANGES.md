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

1. Fill in `endpoint_url` (`https://<namespace>.compat.objectstorage.<region>.oraclecloud.com`),
   `region` and `ssd_dir` (the block-volume mount) in the `oracle` profile of `tiers_config.json`.
2. Create the bucket in the OCI console and a Customer Secret Key for the S3 Compatibility API.
3. `export OCI_S3_ACCESS_KEY_ID=... OCI_S3_SECRET_ACCESS_KEY=...` (keys are never written to the config).
4. Check the `oracle` prices against Oracle's price list, then run with `TIERS_PROFILE=oracle`.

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
