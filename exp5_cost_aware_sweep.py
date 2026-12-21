"""Experiment 5: cost-aware adaptive tiering, swept over RAM budgets.

Goal: latency below Full SSD at a monthly cost below Full RAM.

Placement rule (common.cost_aware_placement):
  * RAM    - partitions with the most reads per MB, up to a RAM budget
  * object - partitions read less often than their SSD/object break-even
             rate (~200 reads/month for a 1.5 MB partition at AWS prices)
  * SSD    - everything else

Policies, each run at every RAM budget:
  * adaptive - placement from the first PROFILE_WINDOW queries, then an online
               loop: EWMA read rates + calibrated TVD drift detection; on drift,
               re-place with EWMA rates, then refine with a fresh REF_WINDOW
               reference (same controller as Exp 4).
  * static   - same placement from the profile window, never updated.
  * lru      - base placement (SSD / object) by break-even from the profile;
               RAM is an LRU cache of the same MB budget that admits every
               partition read on a miss. Cache copies are extra: the base copy
               stays on SSD / object storage and is paid for.
References, once per repeat: Full SSD and Full RAM.

Every (policy, budget) run and the references are repeated REPEATS times in a
shuffled order, so slow and fast periods of a shared VM spread over all of
them. Outputs:
  <RESULTS_DIR>/exp5_runs.csv     one row per run
  <RESULTS_DIR>/exp5_summary.csv  mean and std over repeats, per (policy, budget)

Options (environment variables):
  RAM_FRACS=0.05,0.10,0.20,0.40   RAM budgets as fractions of index size
  POLICIES=adaptive,static,lru
  REPEATS=3
  SWEEP_SEED=7                     order shuffling
Plus the measurement switches and TIERS_PROFILE described in common.py.
"""
import os
import time
from collections import OrderedDict, deque

import numpy as np
import pandas as pd

import common as C


RAM_FRACS = [float(x) for x in os.environ.get("RAM_FRACS", "0.05,0.10,0.20,0.40").split(",")]
POLICIES = [p.strip() for p in os.environ.get("POLICIES", "adaptive,static,lru").split(",")]
REPEATS = int(os.environ.get("REPEATS", "3"))
SWEEP_SEED = int(os.environ.get("SWEEP_SEED", "7"))

PROFILE_WINDOW = 500
EWMA_DECAY = 0.98
WINDOW_SIZE = 100
CHECK_INTERVAL = 50
REF_WINDOW = 300


# ---------------------------------------------------------------------------
# LRU store: base placement + RAM cache of fixed MB
# ---------------------------------------------------------------------------
class LRUStore(C.TierStore):
    """RAM is an LRU cache over a base SSD / object placement."""

    def __init__(self, ws, base_map, s3, ram_budget_mb, warm=()):
        super().__init__(ws, base_map, s3=s3)
        self.budget = ram_budget_mb
        self.cache = OrderedDict()      # cid -> (embs, idxs)
        self.cache_mb = 0.0
        for cid in warm:                # warm start with the profile's hottest
            if self.cache_mb + ws["part_mb"][cid] <= self.budget:
                embs, idxs, _ = super()._read(cid)
                self._admit(cid, embs, idxs)

    def _admit(self, cid, embs, idxs):
        size = self.ws["part_mb"][cid]
        if size > self.budget:
            return
        while self.cache and self.cache_mb + size > self.budget:
            old, _ = self.cache.popitem(last=False)
            self.cache_mb -= self.ws["part_mb"][old]
        self.cache[cid] = (embs, idxs)
        self.cache_mb += size

    def _read(self, cid):
        hit = self.cache.get(cid)
        if hit is not None:
            return hit[0], hit[1], "RAM"
        return super()._read(cid)

    def fetch(self, cids):
        parts = super().fetch(cids)
        for cid, (embs, idxs, tier) in zip([int(c) for c in cids], parts):
            if cid in self.cache:
                self.cache.move_to_end(cid)
            else:  # a miss, or a hit evicted by an earlier admit in this same query
                self._admit(cid, embs, idxs)
        return parts


# ---------------------------------------------------------------------------
# One run
# ---------------------------------------------------------------------------
def summarize(df, policy, frac, repeat, ram_mb, ssd_mb, s3_mb, extra):
    pre, post = df[df["step"] < C.DRIFT_AT], df[df["step"] >= C.DRIFT_AT]
    storage, parts = C.storage_cost(ram_mb, ssd_mb, s3_mb)
    gets = C.get_cost(df["s3_hits"].mean())
    r, s, o = C.hit_pct(df)
    row = {
        "policy": policy, "ram_frac": frac, "repeat": repeat,
        "ram_mb": ram_mb, "ssd_mb": ssd_mb, "s3_mb": s3_mb,
        "storage_cost": storage, "get_cost": gets, "total_cost": storage + gets,
        "mean_ms": df["latency_ms"].mean(), "p50_ms": df["latency_ms"].median(),
        "p95_ms": np.percentile(df["latency_ms"], 95), "p99_ms": np.percentile(df["latency_ms"], 99),
        "pre_ms": pre["latency_ms"].mean(), "post_ms": post["latency_ms"].mean(),
        "post_p99_ms": np.percentile(post["latency_ms"], 99),
        "ram_hit_pct": r, "ssd_hit_pct": s, "s3_hit_pct": o,
        "recall_10": df["recall_10"].mean(),
    }
    row.update(extra)
    return row


def run_reference(ws, s3, tier, repeat):
    store = C.TierStore(ws, {cid: tier for cid in ws["part_path"]}, s3=s3)
    df = pd.DataFrame([C.run_query(ws, store, step)[0] for step in range(len(ws["stream"]))])
    store.close()
    mb = ws["total_mb"]
    return summarize(df, f"full_{tier.lower()}", 1.0 if tier == "RAM" else 0.0, repeat,
                     mb if tier == "RAM" else 0.0, mb if tier == "SSD" else 0.0, 0.0, {})


def run_static(ws, s3, frac, repeat):
    K = ws["num_clusters"]
    share = C.probe_dist(ws["probes"][:PROFILE_WINDOW], K)
    tmap = C.cost_aware_placement(share, ws["part_mb"], frac * ws["total_mb"])
    store = C.TierStore(ws, tmap, s3=s3)
    df = pd.DataFrame([C.run_query(ws, store, step)[0] for step in range(len(ws["stream"]))])
    ram_mb, ssd_mb, s3_mb = store.tier_mb()
    store.close()
    return summarize(df, "static", frac, repeat, ram_mb, ssd_mb, s3_mb, {})


def run_lru(ws, s3, frac, repeat):
    K = ws["num_clusters"]
    share = C.probe_dist(ws["probes"][:PROFILE_WINDOW], K)
    base = C.cost_aware_placement(share, ws["part_mb"], 0.0)        # SSD / object only
    warm = sorted(ws["part_mb"], key=lambda c: (-share[c] / ws["part_mb"][c], c))
    store = LRUStore(ws, base, s3, frac * ws["total_mb"], warm=warm)
    records, cache_mb = [], []
    for step in range(len(ws["stream"])):
        records.append(C.run_query(ws, store, step)[0])
        cache_mb.append(store.cache_mb)
    _, ssd_mb, s3_mb = store.tier_mb()
    store.close()
    df = pd.DataFrame(records)
    # RAM is paid for the cache it holds (mean over the run); base copies stay paid too
    return summarize(df, "lru", frac, repeat, float(np.mean(cache_mb)), ssd_mb, s3_mb, {})


def run_adaptive(ws, s3, frac, repeat):
    K = ws["num_clusters"]
    rng = np.random.default_rng(repeat)
    ram_budget = frac * ws["total_mb"]
    init_rows = ws["probes"][:PROFILE_WINDOW]
    ref_dist = C.probe_dist(init_rows, K)
    threshold = C.calibrate_tvd_threshold(init_rows, K, WINDOW_SIZE, rng)
    ewma = ref_dist * (C.NPROBE / (1.0 - EWMA_DECAY))
    store = C.TierStore(ws, C.cost_aware_placement(ref_dist, ws["part_mb"], ram_budget), s3=s3)

    records, mb_log = [], []
    window = deque(maxlen=WINDOW_SIZE)
    rebuild_start, stall = None, 0.0
    n_rebal, moved_mb, mig_gets, false_trig, detect_step = 0, 0.0, 0, 0, None

    for step in range(len(ws["stream"])):
        rec, top_c = C.run_query(ws, store, step)
        rec["latency_ms"] = rec["service_ms"] + stall
        stall = 0.0
        ewma *= EWMA_DECAY
        ewma[top_c] += 1.0
        window.append(top_c)

        mig = None
        if rebuild_start is not None:
            if step - rebuild_start + 1 >= REF_WINDOW:
                ref_rows = ws["probes"][rebuild_start:step + 1]
                ref_dist = C.probe_dist(ref_rows, K)
                threshold = C.calibrate_tvd_threshold(ref_rows, K, WINDOW_SIZE, rng)
                rebuild_start = None
                mig = store.migrate(C.cost_aware_placement(ref_dist, ws["part_mb"], ram_budget))
        elif len(window) == WINDOW_SIZE and (step + 1) % CHECK_INTERVAL == 0:
            cur = C.probe_dist(list(window), K)
            if 0.5 * np.abs(cur - ref_dist).sum() >= threshold:
                if step < C.DRIFT_AT:
                    false_trig += 1
                elif detect_step is None:
                    detect_step = step
                mig = store.migrate(C.cost_aware_placement(ewma / ewma.sum(), ws["part_mb"], ram_budget))
                rebuild_start = step + 1
        if mig is not None:
            n_rebal += 1
            moved_mb += mig["moved_mb"]
            mig_gets += mig["s3_gets"]
            stall += mig["ms"]
        records.append(rec)
        mb_log.append(store.tier_mb())

    store.close()
    df = pd.DataFrame(records)
    ram_mb, ssd_mb, s3_mb = np.mean(mb_log, axis=0)
    extra = {"rebalances": n_rebal, "moved_mb": moved_mb, "migration_gets": mig_gets,
             "false_triggers": false_trig,
             "detect_delay": (detect_step - C.DRIFT_AT) if detect_step is not None else np.nan}
    return summarize(df, "adaptive", frac, repeat, ram_mb, ssd_mb, s3_mb, extra)


RUNNERS = {"adaptive": run_adaptive, "static": run_static, "lru": run_lru}

# ---------------------------------------------------------------------------
# Sweep
# ---------------------------------------------------------------------------
print("Setup:", C.describe_setup())
print("1. Loading metadata, centroids, embeddings and workload stream...")
ws = C.load_workspace()
s3 = C.connect_s3(ws)
be = C.break_even_reads_per_month(np.mean(list(ws["part_mb"].values())))
share0 = C.probe_dist(ws["probes"][:PROFILE_WINDOW], ws["num_clusters"])
reads0 = C.reads_per_month(share0)
print(f"   Break-even for an average partition: {be:,.0f} reads/month "
      f"({C.QUERIES_PER_MONTH:,} queries/month). Profiled reads/month: min {reads0.min():,.0f}, "
      f"median {np.median(reads0):,.0f}, max {reads0.max():,.0f}; "
      f"{int((reads0 < be).sum())} of {len(reads0)} partitions below break-even.")

jobs = [("full_ssd", None), ("full_ram", None)] + [(p, f) for p in POLICIES for f in RAM_FRACS]
rng = np.random.default_rng(SWEEP_SEED)
rows = []
t_start = time.time()
total = len(jobs) * REPEATS
for rep in range(REPEATS):
    order = [jobs[i] for i in rng.permutation(len(jobs))]
    for policy, frac in order:
        t0 = time.time()
        if policy == "full_ssd":
            row = run_reference(ws, s3, "SSD", rep)
        elif policy == "full_ram":
            row = run_reference(ws, s3, "RAM", rep)
        else:
            row = RUNNERS[policy](ws, s3, frac, rep)
        rows.append(row)
        pd.DataFrame(rows).to_csv(C.result_path("exp5_runs.csv"), index=False)   # save as we go
        print(f"   [{len(rows):3d}/{total}] rep {rep} {policy:9s} RAM {row['ram_frac']*100:5.1f}% | "
              f"${row['total_cost']:.3f}/mo | mean {row['mean_ms']:6.2f} ms | p99 {row['p99_ms']:6.2f} ms | "
              f"S3 hits {row['s3_hit_pct']:4.1f}% | {time.time() - t0:5.1f}s")

runs = pd.DataFrame(rows)
metrics = ["total_cost", "mean_ms", "p95_ms", "p99_ms", "pre_ms", "post_ms", "ram_mb", "s3_hit_pct", "recall_10"]
summary = runs.groupby(["policy", "ram_frac"])[metrics].agg(["mean", "std"])
summary.columns = [f"{m}_{s}" for m, s in summary.columns]
summary = summary.reset_index()

ref_ssd = summary[summary["policy"] == "full_ssd"].iloc[0]
ref_ram = summary[summary["policy"] == "full_ram"].iloc[0]
summary["faster_than_full_ssd"] = summary["mean_ms_mean"] < ref_ssd["mean_ms_mean"]
summary["cheaper_than_full_ram"] = summary["total_cost_mean"] < ref_ram["total_cost_mean"]
summary["meets_goal"] = summary["faster_than_full_ssd"] & summary["cheaper_than_full_ram"]
summary.to_csv(C.result_path("exp5_summary.csv"), index=False)

print(f"\n================ EXPERIMENT 5: COST-AWARE SWEEP ({REPEATS} repeats, {time.time() - t_start:.0f}s) ================")
print(f"Cost model: {C.price_label()}, {C.QUERIES_PER_MONTH:,} queries/month. Mean +- std over repeats.")
print(f"Goal: mean latency < Full SSD ({ref_ssd['mean_ms_mean']:.2f} ms) and cost < Full RAM (${ref_ram['total_cost_mean']:.3f}/mo)\n")
print(f"{'policy':10s} {'RAM':>6s} {'$/month':>8s} {'mean ms':>14s} {'p99 ms':>14s} {'post ms':>14s} {'S3 hit%':>8s}  goal")
for _, r in summary.sort_values(["policy", "ram_frac"]).iterrows():
    print(f"{r['policy']:10s} {r['ram_frac']*100:5.1f}% {r['total_cost_mean']:8.3f} "
          f"{r['mean_ms_mean']:7.2f}+-{r['mean_ms_std']:5.2f} {r['p99_ms_mean']:7.2f}+-{r['p99_ms_std']:5.2f} "
          f"{r['post_ms_mean']:7.2f}+-{r['post_ms_std']:5.2f} {r['s3_hit_pct_mean']:8.1f}  "
          f"{'YES' if r['meets_goal'] else '-'}")
ad = runs[runs["policy"] == "adaptive"]
if len(ad):
    print(f"\nAdaptive drift detection: false triggers {int(ad['false_triggers'].sum())} over {len(ad)} runs; "
          f"detection delay {ad['detect_delay'].min():.0f}-{ad['detect_delay'].max():.0f} queries")
print(f"Saved: {C.result_path('exp5_runs.csv')}, {C.result_path('exp5_summary.csv')}")
