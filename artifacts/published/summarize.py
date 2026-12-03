"""Summarize the compact published TA-DVFG evidence (standard library only)."""
import csv
import math
import statistics as st
from pathlib import Path
from itertools import product

ROOT = Path(__file__).resolve().parent
SEEDS = range(42, 47)
METHODS = (
    "TA-DVFG", "Adaptive Pairwise", "Adaptive Complementarity",
    "Best Neighbor", "Best Neighbor + Mixture", "Top-Reliability broadcast",
    "Greedy broadcast", "Broadcast mixture", "No collaboration",
)

def read(name):
    with (ROOT / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def ci(deltas):
    mean = st.mean(deltas)
    half = 2.7764451051977987 * st.stdev(deltas) / math.sqrt(5)
    return mean, mean - half, mean + half

def main():
    rows = read("deployment_ceiling45.csv")
    results = {}
    for row in rows:
        key = (row["dataset"], row["protocol"], row["objective"], int(row["method"]))
        assert key not in results
        scores = [float(row[f"utility_{s}"]) for s in SEEDS]
        blocks = [int(row[f"blocks_{s}"]) for s in SEEDS]
        assert all(0 <= x <= 1 for x in scores)
        assert all(0 <= x <= 45 for x in blocks)
        results[key] = scores, blocks
    assert set(results) == set(product(("ACM", "DBLP"), ("A", "B"), ("L", "J"), range(9)))
    print("45-block ceiling: utility mean +/- sample SD (%), achieved logical blocks")
    for key in sorted(results):
        scores, blocks = results[key]
        d, p, o, i = key
        print(f"{d} {p} {o} {METHODS[i]:28s} {100*st.mean(scores):6.2f} +/- {100*st.stdev(scores):.2f}; {st.mean(blocks):.1f}")
        if i in (4, 5):
            base = results[(d, p, o, 0)][0]
            avg, lo, hi = ci([100*(a-b) for a,b in zip(scores,base)])
            print(f"  comparator minus TA-DVFG: {avg:+.2f} pp [{lo:+.2f}, {hi:+.2f}]")
    print("\nMovieLens-5: mean AUC +/- sample SD and mean logical inference scalars")
    movie = read("movielens5_seeds.csv")
    for name in sorted({r["method"] for r in movie}):
        group = [r for r in movie if r["method"] == name]
        assert sorted(int(r["seed"]) for r in group) == list(SEEDS)
        auc = [float(r["auc"]) for r in group]
        print(f"{name:24s} {st.mean(auc):.5f} +/- {st.stdev(auc):.5f}; {st.mean(int(r['total_inference_scalars']) for r in group):.0f}")
    print("\nMovieLens-15 corrected baseline cells")
    for row in read("movielens15_corrections.csv"):
        auc = [float(row[f"auc_{s}"]) for s in SEEDS]
        assert f"{st.mean(auc):.4f}" == row["corrected_mean"]
        print(f"{row['setting']} {row['method']}: {st.mean(auc):.4f} +/- {st.stdev(auc):.5f}")
    print("\nCompact export checks passed. No model training or cache replay performed.")

if __name__ == "__main__":
    main()
