"""Estimate run time and object-storage requests before starting experiments.

Uses the same settings the experiments will see (environment variables
EXPS, QUERIES_PER_PHASE, SHIFTS, REPEATS, RAM_FRACS, POLICIES, FULL_S3_MAX_QUERIES)
and the speeds oracle/check_setup.py measured (<workspace>/bench.json).

Placements of Exp 3 and of Exp 5's static policy are computed exactly, so
their object-storage GETs are exact. Exp 4 and Exp 5's adaptive / LRU runs
are estimated with the static placement, which reads object storage at least
as often (they move hot partitions off it after the drift): an upper bound.
Times are rough (query time from measured tier speeds, plus copying the index
into the tiers before every run).

Exit code 2 when the GETs would go over this month's remaining free request
allowance and ALLOW_OVER_BUDGET is not 1.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402

import common as C  # noqa: E402

EXPS = os.environ.get("EXPS", "1 2 3 4 5").replace(",", " ").split()
REPEATS = int(os.environ.get("REPEATS", "3"))
RAM_FRACS = [float(x) for x in os.environ.get("RAM_FRACS", "0.05,0.10,0.20,0.40").split(",")]
POLICIES = [p.strip() for p in os.environ.get("POLICIES", "adaptive,static,lru").split(",")]
FULL_S3_MAX_QUERIES = int(os.environ.get("FULL_S3_MAX_QUERIES", "0"))
EXP2_TIERS = [t.strip().lower() for t in os.environ.get("EXP2_TIERS", "ssd,s3").split(",")]

ws = C.load_workspace()
bench_path = os.path.join(C.WORKSPACE, "bench.json")
if not os.path.exists(bench_path):
    sys.exit(f"{bench_path} missing: run oracle/check_setup.sh first")
with open(bench_path) as f:
    B = json.load(f)

K, Q = ws["num_clusters"], len(ws["stream"])
mb = np.array([ws["part_mb"][c] for c in range(K)])
probes = ws["probes"]
total_mb = ws["total_mb"]
ssd_bw = B["ssd_read_mb_s_parallel"]
s3_bw = B.get("s3_read_mb_s_parallel", 50.0)
s3_ms = B.get("s3_get_ms", 50.0)
parse_bw = B["parse_mb_s"]
write_bw = B.get("ssd_write_mb_s", ssd_bw)


def run_cost(tmap, n_queries=None, probes=probes):
    """(seconds, object GETs) for one pass over the stream with a fixed placement."""
    n = n_queries or Q
    tier = np.array([{"RAM": 0, "SSD": 1, "S3": 2}[tmap[c]] for c in range(K)])
    t = tier[probes[:n]]
    pm = mb[probes[:n]]
    ssd_mb = (pm * (t == 1)).sum(1)
    s3_mb = (pm * (t == 2)).sum(1)
    s3_n = (t == 2).sum(1)
    ms = np.maximum(1000 * ssd_mb / ssd_bw, np.where(s3_n > 0, np.maximum(s3_ms, 1000 * s3_mb / s3_bw), 0.0))
    ms += 1000 * (ssd_mb + s3_mb) / parse_bw + 0.2
    # copying partitions into the RAM / SSD tiers before the run
    setup = sum(mb[c] for c in range(K) if tmap[c] != "S3") / write_bw
    return float(ms.sum() / 1000 + setup), int(s3_n.sum())


rows = []
allmap = {t: {c: t for c in range(K)} for t in ("RAM", "SSD", "S3")}
if "1" in EXPS:
    rows.append(("Exp 1 Full RAM", *run_cost(allmap["RAM"])))
if "2" in EXPS:
    if "ssd" in EXP2_TIERS:
        rows.append(("Exp 2A Full SSD", *run_cost(allmap["SSD"])))
    if "s3" in EXP2_TIERS:
        n = min(FULL_S3_MAX_QUERIES or Q, Q)
        rows.append((f"Exp 2B Full object storage ({n} queries)", *run_cost(allmap["S3"], n)))
counts = np.bincount(probes[:500].ravel(), minlength=K)
exp3_map = C.build_tier_map_by_size(counts, ws["part_mb"], 0.2 * total_mb, 0.3 * total_mb)
if "3" in EXPS:
    rows.append(("Exp 3 Static 20/30/50", *run_cost(exp3_map)))
if "4" in EXPS:
    s, g = run_cost(exp3_map)
    g += 2 * len(C.SHIFTS) * sum(1 for v in exp3_map.values() if v == "S3")   # promotions, 2 rebalances per shift
    rows.append(("Exp 4 Adaptive 20/30/50 (<=)", s, g))
if "5" in EXPS:
    new_stream = C._env_flag("NEW_STREAM_PER_REPEAT", True)
    s5, g5 = 0.0, 0
    for rep in range(REPEATS):      # each repeat has its own stream, as in Exp 5
        rp = C.use_stream(ws, C.STREAM_SEED + (rep if new_stream else 0))["probes"]
        share = C.probe_dist(rp[:500], K)
        for t in ("SSD", "RAM"):
            s, g = run_cost(allmap[t], probes=rp)
            s5, g5 = s5 + s, g5 + g
        for frac in RAM_FRACS:
            static = C.cost_aware_placement(share, ws["part_mb"], frac * total_mb)
            base = C.cost_aware_placement(share, ws["part_mb"], 0.0)
            for pol in POLICIES:
                s, g = run_cost(base if pol == "lru" else static, probes=rp)
                if pol == "adaptive":
                    g += 2 * len(C.SHIFTS) * sum(1 for v in static.values() if v == "S3")
                s5, g5 = s5 + s, g5 + g
    share = C.probe_dist(probes[:500], K)
    n_obj = sum(1 for v in C.cost_aware_placement(share, ws["part_mb"], 0.0).values() if v == "S3")
    rows.append((f"Exp 5 sweep: {REPEATS} x ({len(POLICIES)} policies x {len(RAM_FRACS)} budgets + 2) (<=)", s5, g5))

print(f"Estimate for {C.DATASET_NAME}: {K} partitions, {total_mb:.0f} MB, nprobe {C.NPROBE}, "
      f"{Q} queries per pass ({C.shift_label()}); SSD {ssd_bw:.0f} MB/s, object GET {s3_ms:.0f} ms")
if "5" in EXPS:
    print(f"Exp 5 cost rule puts {n_obj} of {K} partitions on object storage "
          f"(break-even {C.break_even_reads_per_month(mb.mean()):,.0f} reads/month for a mean-size partition)")
print(f"{'':58s} {'time':>9s} {'object GETs':>12s}")
tot_s, tot_g = 0.0, 0
for name, s, g in rows:
    print(f"  {name:56s} {s / 3600:7.2f} h {g:12,d}")
    tot_s, tot_g = tot_s + s, tot_g + g
print(f"  {'TOTAL':56s} {tot_s / 3600:7.2f} h {tot_g:12,d}")
print("  (<= : upper bound; times are rough, expect +-50%)")

if C.LEDGER.budget is not None:
    rem = C.LEDGER.remaining()
    print(f"Free object-storage requests left this month on this VM: {rem:,} of {C.LEDGER.budget:,}")
    if tot_g > rem:
        print(f"\nThese runs may need up to {tot_g:,} requests, more than the {rem:,} left. Options:\n"
              f"  - lower FULL_S3_MAX_QUERIES (Exp 2B), REPEATS or RAM_FRACS, or skip experiments with EXPS\n"
              f"  - run while the 30-day trial credits are active, or on Pay As You Go, and allow it:\n"
              f"      ALLOW_OVER_BUDGET=1 (over-allowance requests cost $0.0034 per 10,000: "
              f"{tot_g:,} requests = ${tot_g / 10000 * 0.0034:.2f})")
        if not C.ALLOW_OVER_BUDGET:
            sys.exit(2)
        print("ALLOW_OVER_BUDGET=1 is set: continuing.")
