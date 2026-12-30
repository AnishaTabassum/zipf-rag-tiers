"""Experiment 4: Adaptive drift-aware tiering (proposed system).

Starts from the same placement and the same MB budgets as Experiment 3, then
runs an online controller:

1. EWMA temperature per partition (EWMA_DECAY per query).
2. Drift detection every CHECK_INTERVAL queries: Total Variation Distance
   between the last WINDOW_SIZE queries' probe distribution and a reference
   distribution.
3. On drift: migrate partitions (rank by EWMA, fill RAM then SSD by MB), then
   collect a fresh reference over the next REF_WINDOW queries and, once it is
   complete, refine placement with it.

Changes from v1 (see CHANGES.md):
* Migration is blocking, so its time is now added to the latency of the next
  query (latency_ms); service_ms is the query alone.
* RAM / SSD budgets are in MB, identical to Experiment 3.
* The drift threshold is calibrated from the sampling noise of the reference
  window instead of being hand-set (DRIFT_TVD_THRESHOLD=auto). A number can
  still be given through the environment to reproduce v1 (0.32).
* After a rebalance the reference is rebuilt from REF_WINDOW queries instead
  of being one noisy 100-query window, and no drift check runs until it is
  complete (this also replaces the fixed COOLDOWN).
* The v1 "stabilization" rebalance (always fired 100 queries later, 70% weight
  on one 100-query window) is replaced by the refinement step above.
* False triggers (before the known drift point) and detection delay are
  reported.
"""
import os
from collections import deque

import numpy as np
import pandas as pd

import common as C


# Budgets (identical to Exp 3)
PROFILE_WINDOW = 500
RAM_FRAC = 0.20
SSD_FRAC = 0.30

# Controller parameters
EWMA_DECAY = 0.98          # per query (half-life ~34 queries)
WINDOW_SIZE = 100          # sliding window for drift detection
CHECK_INTERVAL = 50        # evaluate drift every 50 queries
REF_WINDOW = int(os.environ.get("REF_WINDOW", "300"))   # queries to rebuild the reference after a rebalance
REFINE_REBALANCE = C._env_flag("REFINE_REBALANCE", True)

# Drift threshold: "auto" = calibrate from reference sampling noise
_thr_env = os.environ.get("DRIFT_TVD_THRESHOLD", "auto").strip().lower()
AUTO_THRESHOLD = _thr_env == "auto"
FIXED_THRESHOLD = None if AUTO_THRESHOLD else float(_thr_env)
CALIB_QUANTILE = 0.99      # no-drift TVD quantile to exceed
CALIB_MARGIN = 1.20        # safety factor on that quantile
CALIB_SAMPLES = 2000
CALIB_SEED = 0


def probe_dist(probe_rows, num_clusters):
    counts = np.bincount(np.asarray(probe_rows).ravel(), minlength=num_clusters).astype(np.float64)
    return counts / counts.sum()


def calibrate_threshold(ref_rows, num_clusters, rng):
    """TVD threshold from the no-drift sampling noise of the reference.

    Bootstrap: resample a reference of the same size and a WINDOW_SIZE window
    (queries with replacement) from the reference queries, and record the TVD
    between them. Both are drawn from the same distribution, so this is the TVD
    the detector sees with no drift. Threshold = quantile * margin.
    """
    ref_rows = np.asarray(ref_rows)
    n = len(ref_rows)
    tvds = np.empty(CALIB_SAMPLES)
    for b in range(CALIB_SAMPLES):
        ref_b = probe_dist(ref_rows[rng.integers(0, n, n)], num_clusters)
        win_b = probe_dist(ref_rows[rng.integers(0, n, WINDOW_SIZE)], num_clusters)
        tvds[b] = 0.5 * np.abs(win_b - ref_b).sum()
    return float(np.quantile(tvds, CALIB_QUANTILE) * CALIB_MARGIN), float(np.quantile(tvds, CALIB_QUANTILE))


def current_threshold(ref_rows, num_clusters, rng):
    if AUTO_THRESHOLD:
        return calibrate_threshold(ref_rows, num_clusters, rng)
    return FIXED_THRESHOLD, float("nan")


print("Setup:", C.describe_setup())
print("1. Loading metadata, centroids, embeddings and workload stream...")
ws = C.load_workspace()
stream, total_mb, K = ws["stream"], ws["total_mb"], ws["num_clusters"]
ram_budget_mb, ssd_budget_mb = RAM_FRAC * total_mb, SSD_FRAC * total_mb
rng = np.random.default_rng(CALIB_SEED)

print("2. Computing initial placement (identical to Exp 3)...")
init_rows = ws["probes"][:PROFILE_WINDOW]
init_counts = np.bincount(init_rows.ravel(), minlength=K).astype(np.float64)
tier_map = C.build_tier_map_by_size(init_counts, ws["part_mb"], ram_budget_mb, ssd_budget_mb)
ref_dist = init_counts / init_counts.sum()
threshold, noise_q = current_threshold(init_rows, K, rng)
ewma_scores = ref_dist * (C.NPROBE / (1.0 - EWMA_DECAY))
print(f"   Drift threshold: {threshold:.3f} "
      + (f"(auto: no-drift TVD q{int(CALIB_QUANTILE*100)} = {noise_q:.3f} x {CALIB_MARGIN})" if AUTO_THRESHOLD else "(fixed)"))

print(f"3. Provisioning initial tiers across RAM ({C.RAM_DIR}), SSD ({C.SSD_DIR}) and durable object storage...")
s3 = C.connect_s3(ws)
store = C.TierStore(ws, tier_map, s3=s3)
cur_ram_mb, cur_ssd_mb, cur_s3_mb = store.tier_mb()
print(f"   RAM {cur_ram_mb:.2f} MB (budget {ram_budget_mb:.2f}) | SSD {cur_ssd_mb:.2f} MB "
      f"(budget {ssd_budget_mb:.2f}) | S3 {cur_s3_mb:.2f} MB")

print(f"\n4. Running Exp 4: Adaptive Drift-Aware Tiering on {len(stream)} queries ({C.shift_label()})...")
records = []
recent_window = deque(maxlen=WINDOW_SIZE)
rebuild_start = None          # step at which the fresh reference started (None = monitoring)
pending_stall_ms = 0.0        # migration time the next query has to wait for
last_tvd = np.nan
events = []


def rebalance(step, reason, rank_signal):
    global cur_ram_mb, cur_ssd_mb, cur_s3_mb
    new_map = C.build_tier_map_by_size(rank_signal, ws["part_mb"], ram_budget_mb, ssd_budget_mb)
    mig = store.migrate(new_map)
    cur_ram_mb, cur_ssd_mb, cur_s3_mb = store.tier_mb()
    events.append({"step": step, "reason": reason, "tvd": last_tvd, "threshold": threshold, **mig})
    print(f"   >>> [ADAPT @ Q#{step}] {reason} | Migrated {mig['moved']} partitions "
          f"({mig['moved_mb']:.2f} MB, {mig['s3_gets']} S3 GETs) in {mig['ms']:.1f} ms")
    return mig["ms"]


for step in range(len(stream)):
    rec, top_c = C.run_query(ws, store, step)

    # A blocking migration delays the query that arrives after it.
    rec["stall_ms"] = pending_stall_ms
    rec["latency_ms"] = rec["service_ms"] + pending_stall_ms
    pending_stall_ms = 0.0

    # Online temperature + sliding window
    ewma_scores *= EWMA_DECAY
    ewma_scores[top_c] += 1.0
    recent_window.append(top_c)

    mig_ms = 0.0
    rebalanced = 0

    if rebuild_start is not None:
        # Collecting a fresh reference after a rebalance
        if step - rebuild_start + 1 >= REF_WINDOW:
            ref_rows = ws["probes"][rebuild_start:step + 1]   # queries already served
            ref_dist = probe_dist(ref_rows, K)
            threshold, noise_q = current_threshold(ref_rows, K, rng)
            rebuild_start = None
            if REFINE_REBALANCE:
                mig_ms = rebalance(step, f"Refine with {REF_WINDOW}-query reference", ref_dist)
                rebalanced = 1
    elif len(recent_window) == WINDOW_SIZE and (step + 1) % CHECK_INTERVAL == 0:
        cur_dist = probe_dist(list(recent_window), K)
        last_tvd = float(0.5 * np.abs(cur_dist - ref_dist).sum())
        if last_tvd >= threshold:
            mig_ms = rebalance(step, f"Drift detected (TVD={last_tvd:.3f} >= {threshold:.3f})", ewma_scores)
            rebalanced = 1
            rebuild_start = step + 1

    pending_stall_ms += mig_ms
    rec.update({
        "tvd": last_tvd, "threshold": threshold, "rebalanced": rebalanced,
        "migration_ms": mig_ms, "monitoring": int(rebuild_start is None),
        "ram_mb": cur_ram_mb, "ssd_mb": cur_ssd_mb, "s3_mb": cur_s3_mb,
    })
    records.append(rec)
    if (step + 1) % 700 == 0:
        print(f"   [Exp 4: Adaptive Drift-Aware] Completed {step + 1}/{len(stream)} queries...")

store.close()
csv_path = C.result_path("exp4_adaptive_tiering.csv")
df = pd.DataFrame(records)
df.to_csv(csv_path, index=False)
pd.DataFrame(events).to_csv(C.result_path("exp4_rebalance_events.csv"), index=False)

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
pre_df, post_df = df[df["phase"] == "Pre-Drift"], df[df["phase"] == "Post-Drift"]
avg_ram, avg_ssd, avg_s3 = df["ram_mb"].mean(), df["ssd_mb"].mean(), df["s3_mb"].mean()
storage_total, parts = C.storage_cost(avg_ram, avg_ssd, avg_s3)
api_all = C.get_cost(df["s3_hits"].mean())
api_pre = C.get_cost(pre_df["s3_hits"].mean())
api_post = C.get_cost(post_df["s3_hits"].mean())
mig_gets = sum(e["s3_gets"] for e in events)
# Migration GETs if this stream (and its drift) repeated over a month
mig_cost = (C.QUERIES_PER_MONTH / len(df)) * mig_gets / 1000.0 * C.S3_GET_PER_1000

drift_events = [e for e in events if e["reason"].startswith("Drift")]
false_triggers = [e for e in drift_events if e["step"] < C.DRIFT_AT]
detection = C.shift_detection([e["step"] for e in drift_events])
pre_checks = df[(df["step"] < C.DRIFT_AT) & ((df["step"] + 1) % CHECK_INTERVAL == 0)]["tvd"].dropna()

print("\n================ EXPERIMENT 4: ADAPTIVE DRIFT-AWARE TIERING (20/30/50 by MB) ================")
print(f"Cost model               : {C.price_label()}, {C.QUERIES_PER_MONTH:,} queries/month")
print(f"Avg Storage Footprint    : RAM {avg_ram:.2f} MB | SSD {avg_ssd:.2f} MB | S3 {avg_s3:.2f} MB")
print(f"Monthly Storage Cost     : ${storage_total:.3f}/mo (RAM ${parts['RAM']:.3f} + SSD ${parts['SSD']:.3f} + S3 ${parts['S3']:.3f})")
print(f"S3 GET Cost (queries)    : ${api_all:.3f}/mo overall (Pre: ${api_pre:.3f} | Post: ${api_post:.3f})")
print(f"S3 GET Cost (migrations) : ${mig_cost:.5f}/mo if this drift repeated every {len(df)} queries")
print(f"Total Monthly Cost       : ${storage_total + api_all + mig_cost:.3f} / month")
print("Latency including migration stalls (latency_ms):")
for line in C.latency_lines(df, "latency_ms"):
    print("  " + line)
print("Latency of the query alone (service_ms):")
for line in C.latency_lines(df, "service_ms"):
    print("  " + line)
for label, sub in (("Overall", df), ("Pre-Drift", pre_df), ("Post-Drift", post_df)):
    r, s, o = C.hit_pct(sub)
    print(f"Tier Hit % ({label:<10}): RAM {r:.1f}% | SSD {s:.1f}% | S3 {o:.1f}%")
print(f"Drift threshold          : {'auto-calibrated' if AUTO_THRESHOLD else 'fixed'}; "
      f"initial {events[0]['threshold'] if events else threshold:.3f}")
if len(pre_checks):
    print(f"Pre-drift TVD (no drift) : mean {pre_checks.mean():.3f} | max {pre_checks.max():.3f}")
print(f"False triggers (pre-drift): {len(false_triggers)}")
for kind, at, delay in zip(C.SHIFTS, C.SHIFT_STEPS, detection["delays"]):
    print(f"Detection delay          : {delay if delay is not None else 'not detected'} queries after Q#{at} ({kind})")
print(f"Extra triggers           : {detection['extra']} (after a shift was already detected)")
print(f"Rebalance events         : {[(e['step'], e['reason'].split(' (')[0]) for e in events]}")
print(f"Total Migration          : {sum(e['moved'] for e in events)} partitions | "
      f"{sum(e['moved_mb'] for e in events):.2f} MB | {mig_gets} S3 GETs | {sum(e['ms'] for e in events):.1f} ms")
print(f"Mean Recall@10           : {df['recall_10'].mean():.4f}")
print(f"Saved CSV                : {csv_path} (+ exp4_rebalance_events.csv)")
print("-----------------------------------------------------------------------------------------")
print(f"Per-Window Mean Latency (500-query windows; {C.shift_label()}):")
for w, grp in df.groupby("window"):
    r, s, o = C.hit_pct(grp)
    print(f"  Window {w} (Q{w*500:4d}-Q{min((w+1)*500-1, len(df)-1):4d}): {grp['latency_ms'].mean():5.2f} ms | "
          f"RAM {r:4.1f}% | SSD {s:4.1f}% | S3 {o:4.1f}%")
