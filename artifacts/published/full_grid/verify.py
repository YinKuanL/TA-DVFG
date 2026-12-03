"""Verify full-grid public evidence; no ML dependencies."""
import argparse
import csv
import itertools
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SEEDS = tuple(range(42, 47))
GRID = (0, 8, 12, 16, 20, 24, 28, 32, 40, 45)
METHODS = (
    "TA-DVFG", "Adaptive Pairwise", "Adaptive Complementarity",
    "Best Neighbor", "Best Neighbor + Mixture",
    "Top-Reliability subset + broadcast", "Greedy subset + broadcast",
    "Validation-selected broadcast mixture", "No collaboration",
)
KEY = ("dataset", "protocol", "objective", "ceiling_vectors")
METRICS = ("test_objective", "active_accuracy", "local_accuracy", "joint_utility",
           "total_inference_scalars", "negative_transfer_count")
TOL = 1e-12

def read(name):
    with (ROOT / name).open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def key(r):
    return r["dataset"], r["protocol"], r["objective"], int(r["ceiling_vectors"])

def paired(values):
    d = [0.0 if abs(x) <= TOL else x for x in values]
    mean, sd = st.mean(d), st.stdev(d)
    half = 2.7764451051977987 * sd / math.sqrt(5)
    effects = sorted((abs(v), v > 0) for v in d if v != 0)
    ranks, positive = [], 0.0
    i = 0
    while i < len(effects):
        j = i + 1
        while j < len(effects) and abs(effects[i][0] - effects[j][0]) <= TOL:
            j += 1
        rank = (i + 1 + j) / 2
        ranks.extend([rank] * (j - i))
        positive += rank * sum(sign for _, sign in effects[i:j])
        i = j
    total = sum(ranks)
    observed = min(positive, total - positive)
    sums = [sum(r*s for r,s in zip(ranks, signs)) for signs in itertools.product((0,1), repeat=len(ranks))]
    p = sum(min(x,total-x) <= observed+TOL for x in sums) / len(sums)
    return dict(mean_difference=mean, sd_difference=sd, ci95_lower=mean-half,
                ci95_upper=mean+half, signed_rank_w=observed, exact_signed_rank_p=p,
                effective_nonzero_pairs=len(effects), wins=sum(x>0 for x in d),
                ties=sum(x==0 for x in d), losses=sum(x<0 for x in d),
                **{f"delta_seed_{s}":x for s,x in zip(SEEDS,d)})

def close(a,b):
    return math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-10)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    rows = read("acm_seeds.csv") + read("dblp_seeds.csv")
    groups = defaultdict(dict)
    allkeys = set()
    for r in rows:
        k = key(r) + (r["method"],)
        seed = int(r["seed"])
        assert (k,seed) not in allkeys
        allkeys.add((k,seed))
        groups[k][seed] = r
        total = int(r["total_inference_scalars"])
        assert total == sum(int(r[c]) for c in ("peer_scalars","central_collection_scalars","broadcast_scalars"))
        assert 0 <= total <= int(r["budget_scalars"]) == int(r["scalar_block"])*k[3]
        assert int(r["scalar_block"]) == (9075 if k[0]=="ACM" else 16228)
        if k[1]=="B":
            assert int(r["max_physical_degree"]) <= 3 and int(r["physical_link_count"]) <= 15
        for m in ("test_objective","active_accuracy","local_accuracy","joint_utility"):
            assert 0 <= float(r[m]) <= 1
        assert 0 <= int(r["negative_transfer_count"]) <= 15
    expected=set(itertools.product(("ACM","DBLP"),("A","B"),("local_mean","joint"),GRID,METHODS))
    assert set(groups)==expected and len(rows)==3600
    for k in groups:
        assert tuple(sorted(groups[k]))==SEEDS
    summary=read("matched_payload_summary.csv")
    assert len(summary)==720
    seen=set()
    checked=0
    for r in summary:
        k=key(r)+(r["method"],)
        assert k in groups and k not in seen and int(r["n_seeds"])==5
        seen.add(k)
        for metric in METRICS + ("validation_objective","checkpoint","peer_scalars",
            "central_collection_scalars","broadcast_scalars","positive_transfer_count",
            "worst_party_gain","peer_edge_count","physical_link_count","max_physical_degree",
            "coordinator_interface_scalars","max_endpoint_interface_scalars","coordinator_local_consumed_scalars"):
            v=[float(groups[k][s][metric]) for s in SEEDS]
            assert close(st.mean(v),float(r[metric+"_mean"])),(k,metric,"mean")
            assert close(st.stdev(v),float(r[metric+"_sd"])),(k,metric,"sd")
            checked+=2
    assert seen==expected
    out=[]
    for cohort in sorted({k[:4] for k in groups}):
        for a,b in itertools.combinations(METHODS,2):
            for m in METRICS:
                delta=[float(groups[cohort+(a,)][s][m])-float(groups[cohort+(b,)][s][m]) for s in SEEDS]
                out.append(dict(zip(KEY,cohort))|dict(method_a=a,method_b=b,metric=m,n_seeds=5,
                    exploratory_unadjusted=True,**paired(delta)))
    assert len(out)==17280
    if args.output_dir:
        args.output_dir.mkdir(parents=True,exist_ok=True)
        with (args.output_dir/"paired_statistics.csv").open("w",newline="",encoding="utf-8") as f:
            writer=csv.DictWriter(f,fieldnames=list(out[0]))
            writer.writeheader()
            writer.writerows(out)
    print(f"Verified {len(rows)} configurations; {len(groups)} groups; {checked} published mean/SD values.")
    print(f"Recomputed {len(out)} paired contrasts (exploratory; no multiplicity adjustment).")
    print("All published inference ceilings and Protocol B degree/link limits satisfied.")
    print("No training, original-cache replay, or measured network validation performed.")

if __name__=="__main__":
    main()
