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
               reference (same controller as Exp 4). The first of these two
               moves sends nothing to object storage (HOLD_DEMOTIONS below).
  * static   - same placement from the profile window, never updated.
  * lru      - base placement (SSD / object) by break-even from the profile;
               RAM is an LRU cache of the same MB budget that admits every
               partition read on a miss. Cache copies are extra: the base copy
               stays on SSD / object storage and is paid for.
References, once per repeat: Full SSD and Full RAM.

Scoring: the first PROFILE_WINDOW queries train the placement, so they are run
but not scored; every mean, percentile, hit rate and cost below is over the
queries after them (mean_all_ms keeps the mean over all queries). Repeat r uses
the query stream of seed STREAM_SEED + r, the same one for every policy in that
repeat, so the spread over repeats includes the workload, not only the machine.
The adaptive cost includes the object-storage GETs of its migrations.

With several popularity shifts (SHIFTS in common.py), "post" means everything
after the first shift, phase<i>_ms is the mean latency of each phase, and
detect_delays lists the delay per shift ("-" = missed).

Every (policy, budget) run and the references are repeated REPEATS times in a
shuffled order, so slow and fast periods of a shared VM spread over all of
them. Outputs:
  <RESULTS_DIR>/exp5_runs.csv     one row per run
  <RESULTS_DIR>/exp5_queries/     one CSV per run with every query
  <RESULTS_DIR>/exp5_summary.csv  mean and std over repeats, per (policy, budget)

Options (environment variables):
  RAM_FRACS=0.05,0.10,0.20,0.40   RAM budgets as fractions of index size
  POLICIES=adaptive,static,lru
  REPEATS=3
  NEW_STREAM_PER_REPEAT=1          0 = the same stream in every repeat
  SWEEP_SEED=7                     order shuffling
  HOLD_DEMOTIONS=1                 adaptive: the move made on detecting drift keeps
                                   partitions on SSD instead of sending them to object
                                   storage; the refine move, with REF_WINDOW queries
                                   of counts, decides that. 0 = demote in both moves
                                   (all runs before 31 Dec 2026)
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

NEW_STREAM_PER_REPEAT = C._env_flag("NEW_STREAM_PER_REPEAT", True)
HOLD_DEMOTIONS = C._env_flag("HOLD_DEMOTIONS", True)

PROFILE_WINDOW = 500                 # trains the placement; not scored
if C.DRIFT_AT <= PROFILE_WINDOW:
    raise SystemExit(f"QUERIES_PER_PHASE must be above {PROFILE_WINDOW} (the unscored profile window)")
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
def summarize(all_df, policy, frac, repeat, ram_mb, ssd_mb, s3_mb, extra):
    name = f"rep{repeat}_{policy}" + ("" if policy.startswith("full_") else f"_ram{frac * 100:g}")
    all_df.to_csv(os.path.join(QUERY_DIR, f"{name}.csv"), index=False)
    df = all_df[all_df["step"] >= PROFILE_WINDOW]
    pre, post = df[df["step"] < C.DRIFT_AT], df[df["step"] >= C.DRIFT_AT]
    storage, parts = C.storage_cost(ram_mb, ssd_mb, s3_mb)
    gets = C.get_cost(df["s3_hits"].mean())
    # migration GETs, scaled as if this stream (and its drift) repeated all month
    mig = C.get_cost(extra.get("migration_gets", 0) / len(df))
    r, s, o = C.hit_pct(df)
    row = {
        "policy": policy, "ram_frac": frac, "repeat": repeat,
        "ram_mb": ram_mb, "ssd_mb": ssd_mb, "s3_mb": s3_mb,
        "storage_cost": storage, "get_cost": gets, "migration_get_cost": mig,
        "total_cost": storage + gets + mig,
        "mean_all_ms": all_df["latency_ms"].mean(), "mean_ms": df["latency_ms"].mean(), "p50_ms": df["latency_ms"].median(),
        "p95_ms": np.percentile(df["latency_ms"], 95), "p99_ms": np.percentile(df["latency_ms"], 99),
        "pre_ms": pre["latency_ms"].mean(), "post_ms": post["latency_ms"].mean(),
        "post_p99_ms": np.percentile(post["latency_ms"], 99),
        "ram_hit_pct": r, "ssd_hit_pct": s, "s3_hit_pct": o,
        "recall_10": df["recall_10"].mean(),
    }
    if len(C.SHIFTS) > 1:
        row.update({f"phase{i}_ms": ms for i, ms in df.groupby("phase_no")["latency_ms"].mean().items()})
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
    return summarize(df, "lru", frac, repeat, float(np.mean(cache_mb[PROFILE_WINDOW:])), ssd_mb, s3_mb, {})


def hold_demotions(new_map, old_map):
    """new_map, but partitions not yet on object storage go to / stay on SSD instead.

    On detecting drift the EWMA rates rest on few queries, so many useful
    partitions look unread. Demoting them then means fetching most of them back
    (one GET and one SSD write each) at the refine move.
    """
    return {cid: "SSD" if tier == "S3" and old_map[cid] != "S3" else tier for cid, tier in new_map.items()}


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
    n_rebal, moved_mb, mig_gets, triggers = 0, 0.0, 0, []

    for step in range(len(ws["stream"])):
        rec, top_c = C.run_query(ws, store, step)
        rec["stall_ms"] = stall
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
                triggers.append(step)
                new_map = C.cost_aware_placement(ewma / ewma.sum(), ws["part_mb"], ram_budget)
                if HOLD_DEMOTIONS:
                    new_map = hold_demotions(new_map, store.tier_map)
                mig = store.migrate(new_map)
                rebuild_start = step + 1
        if mig is not None:
            n_rebal += 1
            moved_mb += mig["moved_mb"]
            if step >= PROFILE_WINDOW:
                mig_gets += mig["s3_gets"]
            stall += mig["ms"]
        records.append(rec)
        mb_log.append(store.tier_mb())

    store.close()
    df = pd.DataFrame(records)
    ram_mb, ssd_mb, s3_mb = np.mean(mb_log[PROFILE_WINDOW:], axis=0)
    found = C.shift_detection(triggers)
    first = found["delays"][0]
    extra = {"rebalances": n_rebal, "moved_mb": moved_mb, "migration_gets": mig_gets,
             "false_triggers": found["false"], "extra_triggers": found["extra"],
             "detect_delay": first if first is not None else np.nan,
             "detect_delays": ";".join("-" if d is None else str(d) for d in found["delays"])}
    return summarize(df, "adaptive", frac, repeat, ram_mb, ssd_mb, s3_mb, extra)


RUNNERS = {"adaptive": run_adaptive, "static": run_static, "lru": run_lru}

# ---------------------------------------------------------------------------
# Sweep
# ---------------------------------------------------------------------------
print("Setup:", C.describe_setup(), f"HOLD_DEMOTIONS={int(HOLD_DEMOTIONS)}")
print("1. Loading metadata, centroids, embeddings and workload stream...")
ws = C.load_workspace()
QUERY_DIR = C.result_path("exp5_queries")
os.makedirs(QUERY_DIR, exist_ok=True)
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
    seed = C.STREAM_SEED + (rep if NEW_STREAM_PER_REPEAT else 0)
    ws_rep = C.use_stream(ws, seed)
    np.save(os.path.join(QUERY_DIR, f"rep{rep}_stream_seed{seed}.npy"), ws_rep["stream"])
    order = [jobs[i] for i in rng.permutation(len(jobs))]
    for policy, frac in order:
        t0 = time.time()
        if policy == "full_ssd":
            row = run_reference(ws_rep, s3, "SSD", rep)
        elif policy == "full_ram":
            row = run_reference(ws_rep, s3, "RAM", rep)
        else:
            row = RUNNERS[policy](ws_rep, s3, frac, rep)
        rows.append(row)
        pd.DataFrame(rows).to_csv(C.result_path("exp5_runs.csv"), index=False)   # save as we go
        print(f"   [{len(rows):3d}/{total}] rep {rep} {policy:9s} RAM {row['ram_frac']*100:5.1f}% | "
              f"${row['total_cost']:.3f}/mo | mean {row['mean_ms']:6.2f} ms | p99 {row['p99_ms']:6.2f} ms | "
              f"S3 hits {row['s3_hit_pct']:4.1f}% | {time.time() - t0:5.1f}s")

runs = pd.DataFrame(rows)
metrics = ["total_cost", "mean_ms", "p95_ms", "p99_ms", "pre_ms", "post_ms", "ram_mb", "s3_hit_pct", "recall_10"]
phase_cols = [f"phase{i}_ms" for i in range(len(C.SHIFTS) + 1)] if len(C.SHIFTS) > 1 else []
metrics += phase_cols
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
print(f"Scored: queries {PROFILE_WINDOW}-{len(ws['stream']) - 1} of each run (the first {PROFILE_WINDOW} train the placement).")
print(f"Popularity shifts: {C.shift_label()}")
print(f"Goal: mean latency < Full SSD ({ref_ssd['mean_ms_mean']:.2f} ms) and cost < Full RAM (${ref_ram['total_cost_mean']:.3f}/mo)\n")
print(f"{'policy':10s} {'RAM':>6s} {'$/month':>8s} {'mean ms':>14s} {'p99 ms':>14s} {'post ms':>14s} {'S3 hit%':>8s}  goal")
for _, r in summary.sort_values(["policy", "ram_frac"]).iterrows():
    print(f"{r['policy']:10s} {r['ram_frac']*100:5.1f}% {r['total_cost_mean']:8.3f} "
          f"{r['mean_ms_mean']:7.2f}+-{r['mean_ms_std']:5.2f} {r['p99_ms_mean']:7.2f}+-{r['p99_ms_std']:5.2f} "
          f"{r['post_ms_mean']:7.2f}+-{r['post_ms_std']:5.2f} {r['s3_hit_pct_mean']:8.1f}  "
          f"{'YES' if r['meets_goal'] else '-'}")
if phase_cols:
    names = ["start"] + C.SHIFTS
    print("\nMean ms in each phase (one phase per popularity shift):")
    print(f"{'policy':10s} {'RAM':>6s} " + " ".join(f"{n:>9s}" for n in names))
    for _, r in summary.sort_values(["policy", "ram_frac"]).iterrows():
        print(f"{r['policy']:10s} {r['ram_frac']*100:5.1f}% " + " ".join(f"{r[c + '_mean']:9.2f}" for c in phase_cols))
ad = runs[runs["policy"] == "adaptive"]
for other in ("lru", "static"):
    if len(ad) and other in POLICIES:
        print(f"\nAdaptive minus {other}, mean ms, one value per repeat (same stream; negative = adaptive faster):")
        for frac in RAM_FRACS:
            a, b = (runs[(runs["policy"] == p) & (runs["ram_frac"] == frac)].set_index("repeat")["mean_ms"]
                    for p in ("adaptive", other))
            print(f"  RAM {frac * 100:5.1f}%: " + "  ".join(f"{d:+8.2f}" for d in (a - b)))
if len(ad):
    print(f"\nAdaptive drift detection: false triggers {int(ad['false_triggers'].sum())} over {len(ad)} runs, "
          f"extra triggers {int(ad['extra_triggers'].sum())}")
    delays = ad["detect_delays"].str.split(";", expand=True)
    for i, (kind, at) in enumerate(zip(C.SHIFTS, C.SHIFT_STEPS)):
        d = pd.to_numeric(delays[i], errors="coerce").dropna()
        print(f"  {kind} at Q#{at}: detected in {len(d)} of {len(ad)} runs"
              + (f", delay {d.min():.0f}-{d.max():.0f} queries" if len(d) else ""))
print(f"Saved: {C.result_path('exp5_runs.csv')}, {C.result_path('exp5_summary.csv')}")
