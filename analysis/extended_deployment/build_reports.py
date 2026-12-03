"""Render the predeclared closure results from the immutable locked test evaluation."""
from __future__ import annotations

import collections
import csv
import itertools
import json
import math
import platform
import re
import statistics as st
import sys

import reportlab
from reportlab.graphics import renderSVG
from reportlab.graphics.charts.lineplots import LinePlot
from reportlab.graphics.shapes import Circle, Drawing, Line, Rect, String
from reportlab.lib.colors import HexColor

import run_closure as rc

OUT, ROOT = rc.OUT, rc.ROOT
AUDIT = ROOT / "outputs/camera_ready_evidence_recovery"
DATASETS, PROTOCOLS, OBJECTIVES = rc.DATASETS, rc.PROTOCOLS, rc.OBJECTIVES
METHODS, GRID, SEEDS = rc.METHODS, rc.GRID, rc.SEEDS
KEY = ("dataset", "protocol", "objective", "ceiling_vectors")
CORE = KEY + ("method", "seed", "checkpoint", "budget_scalars", "scalar_block")
COMM = (
    "peer_scalars", "central_collection_scalars", "broadcast_scalars", "total_inference_scalars",
    "contributor_count", "collection_contributor_count", "recipient_count", "broadcast_recipient_count",
    "peer_edge_count", "physical_link_count", "peer_degree_sequence", "physical_links", "physical_degree_sequence",
    "max_physical_degree", "coordinator_party", "coordinator_local_consumed_scalars",
    "coordinator_interface_scalars", "max_endpoint_interface_scalars", "endpoint_sent_scalars",
    "endpoint_received_scalars", "measured_network_transmissions",
)
METRICS = (
    "active_accuracy", "local_accuracy", "joint_utility", "test_objective", "connected_party_accuracy",
    "recipient_accuracy", "negative_transfer_count", "positive_transfer_count", "worst_party_gain",
)
SUMMARY = METRICS + (
    "validation_objective", "checkpoint", "contributor_count", "collection_contributor_count",
    "recipient_count", "broadcast_recipient_count", "peer_edge_count", "physical_link_count", "max_physical_degree",
    "peer_scalars", "central_collection_scalars", "broadcast_scalars", "total_inference_scalars",
    "coordinator_interface_scalars", "max_endpoint_interface_scalars", "coordinator_local_consumed_scalars",
)
T975_DF4 = 2.7764451051977987
TOL = 1e-12
DISPLAY = ("Local mean", "Joint λ=0.5")
METHOD_SHORT = {
    "TA-DVFG": "TA-DVFG", "Adaptive Pairwise": "Adaptive Pairwise",
    "Adaptive Complementarity": "Adaptive Complementarity", "Best Neighbor": "Best Neighbor",
    "Best Neighbor + Mixture": "Best Neighbor + Mixture",
    "Top-Reliability subset + broadcast": "Top-Reliability broadcast",
    "Greedy subset + broadcast": "Greedy broadcast",
    "Validation-selected broadcast mixture": "Broadcast mixture", "No collaboration": "No collaboration",
}


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def csv_out(name, rows):
    header = list(dict.fromkeys(k for row in rows for k in row))
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, header)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False, separators=(",", ":"))
                             if isinstance(v, (tuple, list, dict)) else v for k, v in row.items()})


def md_out(name, markdown):
    (OUT / name).write_text(markdown.strip() + "\n", encoding="utf-8")


def table(header, rows):
    return "\n".join(["| " + " | ".join(header) + " |",
                      "| " + " | ".join(["---"] * len(header)) + " |",
                      *("| " + " | ".join(str(v) for v in row) + " |" for row in rows)])


def pick(row, fields):
    return {k: row[k] for k in fields}


def paired(values):
    assert len(values) == 5
    normalized = [0.0 if abs(x) <= TOL else x for x in values]
    avg, sd = st.mean(normalized), st.stdev(normalized)
    half = T975_DF4 * sd / math.sqrt(5)
    effects = sorted((abs(diff), diff > 0) for diff in normalized if diff != 0.0)
    positive = 0.0
    ranks = []
    i = 0
    while i < len(effects):
        j = i + 1
        while j < len(effects) and abs(effects[i][0] - effects[j][0]) <= TOL:
            j += 1
        midrank = (i + 1 + j) / 2
        ranks.extend([midrank] * (j - i))
        positive += midrank * sum(sign for _, sign in effects[i:j])
        i = j
    rank_total = sum(ranks)
    observed = min(positive, rank_total - positive)
    assignments = itertools.product((0, 1), repeat=len(ranks))
    sums = [sum(r * sign for r, sign in zip(ranks, signs)) for signs in assignments]
    p = sum(min(z, rank_total - z) <= observed + TOL for z in sums) / (2 ** len(ranks))
    return dict(mean_difference=avg, sd_difference=sd, ci95_lower=avg - half, ci95_upper=avg + half,
                signed_rank_w=observed, exact_signed_rank_p=p, effective_nonzero_pairs=len(effects),
                wins=sum(v > 0 for v in normalized), ties=sum(v == 0 for v in normalized),
                losses=sum(v < 0 for v in normalized),
                **{f"delta_seed_{seed}": v for seed, v in zip(SEEDS, normalized)})


def validation_provenance():
    plans = {path.name: json.loads(path.read_text(encoding="utf-8")) for path in rc.complete_paths()}
    manifest = json.loads((OUT / "VALIDATION_LOCK.json").read_text(encoding="utf-8"))
    assert manifest["runner_sha256"] == rc.digest(OUT / "run_closure.py")
    assert manifest["plans"] == {p.name: rc.digest(p) for p in rc.complete_paths()}
    assert all(r["equivalent"] for plan in plans.values() for r in plan["trace_gate"])
    return plans


def export(rows, plans):
    all_expected = set(itertools.product(DATASETS, SEEDS, PROTOCOLS, OBJECTIVES, GRID, METHODS))
    actual = {(r["dataset"], r["seed"], r["protocol"], r["objective"], r["ceiling_vectors"], r["method"]) for r in rows}
    assert len(rows) == len(actual) == len(all_expected) == 3600 and actual == all_expected
    per_seed, communication, costs, party = [], [], [], []
    grouped = collections.defaultdict(dict)
    for r in rows:
        cohort = tuple(r[k] for k in KEY)
        assert r["total_inference_scalars"] == sum(r[k] for k in COMM[:3]) <= r["budget_scalars"]
        assert sum(r["endpoint_sent_scalars"]) == sum(r["endpoint_received_scalars"])
        assert sum(r["endpoint_sent_scalars"]) + r["coordinator_local_consumed_scalars"] == r["total_inference_scalars"]
        assert r["protocol"] == "A" or (r["max_physical_degree"] <= 3 and r["physical_link_count"] <= 15)
        assert r["objective"] != "local_mean" or r["method"] not in rc.PEER or not r["central_collection_scalars"]
        assert len(r["deployed_party_accuracy"]) == 15 and sum(r["useful_party_mask"]) == 3
        assert abs(st.mean(r["deployed_party_accuracy"]) - r["local_accuracy"]) <= TOL
        assert sum(x < -TOL for x in r["same_checkpoint_party_gains"]) == r["negative_transfer_count"]
        assert r["protocol"] == "A" or r["broadcast_recipient_count"] <= 4
        if r["ceiling_vectors"] == 0 or r["method"] == rc.NO:
            assert r["total_inference_scalars"] == 0 and max(map(abs, r["same_checkpoint_party_gains"])) == 0
        group = grouped[cohort].setdefault(r["method"], [])
        group.append(r)
        base = pick(r, CORE)
        plan = plans[r["validation_lock_path"].split("/")[-1]]
        facts = plan["provenance"]
        policy = r["policy"]
        evals = r["selection_cost"]
        per_seed.append(dict(**base, **pick(r, METRICS), **pick(r, COMM),
                             **pick(r, ("validation_objective", "validation_lock_path", "validation_lock_sha256")),
                             **facts, refresh_epoch=policy["refresh"],
                             selected_peer_edges=policy["peer_edges"], selected_contributors=policy["contributors"],
                             selected_broadcast_recipients=policy["recipients"], broadcast_mixing_weights=policy["coefficients"],
                             admitted_recipient_proposals=policy["proposals"],
                             selected_nonempty=bool(policy["peer_edges"] or policy["contributors"]),
                             below_original_minimum_edges=0 < r["peer_edge_count"] < 5 if r["method"] in rc.PEER[:3] else None,
                             validation_input_logical_scalars=(r["validation_checkpoint_bank_scalars"] if r["method"] == rc.NO
                                                               else r["validation_collection_scalars"]),
                             declared_fit_no_test_access=True))
        communication.append(dict(**base, **pick(r, COMM), inference_payload_targets=facts["inference_payload_targets"],
                                  test_targets=facts["test_targets"], classes=facts["classes"],
                                  validation_acquisition_logic="shared full checkpoint bank",
                                  collaborator_fit_collection_scalars=r["validation_collection_scalars"],
                                  shared_checkpoint_validation_scalars=r["validation_checkpoint_bank_scalars"],
                                  shared_topology_validation_scalars=r["validation_topology_bank_scalars"] if r["method"] != rc.NO else 0,
                                  total_logical_validation_inputs=(r["validation_checkpoint_bank_scalars"] if r["method"] == rc.NO
                                                                   else r["validation_collection_scalars"]),
                                  traffic_convention="logical prediction-vector blocks incl. coordinator-local consumption",
                                  topology_delivery_signals="unmeasured", external_link_traffic="modeled endpoint interfaces"))
        waste = {"TA-DVFG": "feasible graph objective scorings", "Adaptive Pairwise": "feasible graph objective scorings",
                 "Adaptive Complementarity": "feasible graph objective scorings",
                 "Best Neighbor": "positive recipient proposals considered for admission",
                 "Best Neighbor + Mixture": "positive recipient proposals considered for admission",
                 rc.NO: "standalone checkpoint only"}
        costs.append(dict(record_type="method_configuration", **base, **evals,
                          policy_count_unit=waste.get(r["method"], "feasible contributor-and-recipient policies"),
                          wall_clock_scope="shared memoization among ceilings and methods within a seed",
                          seed_jobs_concurrent=4, topology_labels=facts["topology_targets"], checkpoint_labels=facts["checkpoint_targets"],
                          shared_bank_counts_not_additive=True))
        proposed = {q[0]: (q[1], q[2]) for q in policy["proposals"]}
        broadcaster = dict(zip(policy["recipients"], policy["coefficients"]))
        edges = rc.connections(policy["peer_edges"])
        for i in range(15):
            pre, post = r["standalone_party_accuracy"][i], r["deployed_party_accuracy"][i]
            gain = post - pre
            party.append(dict(**base, party=i, is_useful_predictor=r["useful_party_mask"][i],
                              peer_connected=bool(edges[i]), peer_degree=len(edges[i]),
                              communication_degree=r["physical_degree_sequence"][i],
                              chosen_neighbor=proposed[i][0] if i in proposed else None,
                              receives_broadcast=i in broadcaster,
                              sent_to_central_aggregate=(i in policy["contributors"] or
                                                         (r["objective"] == "joint" and bool(edges[i]))),
                              mixing_coefficient=proposed[i][1] if i in proposed else broadcaster.get(i),
                              standalone_same_checkpoint_accuracy=pre, deployed_local_accuracy=post,
                              gain=gain, improved=gain > TOL, harmed=gain < -TOL))
    for p in plans.values():
        costs.append(dict(record_type="shared_seed_validation_bank", dataset=p["dataset"], seed=p["seed"],
                          total_seed_validation_wall_seconds=p["wall_seconds"], **p["validation_shared_cost"],
                          topology_labels=p["provenance"]["topology_targets"],
                          checkpoint_labels=p["provenance"]["checkpoint_targets"],
                          shared_bank_counts_not_additive=True, seed_jobs_concurrent=4))
    for row in csv_rows(AUDIT / "SELECTION_COST_AUDIT.csv"):
        if row["suite"] not in {"party_scalability", "topology_frequency"}:
            continue
        costs.append(dict(record_type="historical_cumulative_selector", dataset=row["dataset"],
                          seed=row["seed"], method=row["method"], historical_suite=row["suite"],
                          historical_variant=row["variant"], historical_parties=row["parties"],
                          refresh_calls=row["verified_refreshes"], chronological_epochs=row["epochs"],
                          refresh_interval_epochs=row["refresh_every_epochs"],
                          cumulative_candidate_evaluations=row["cumulative_candidate_evaluations"],
                          cumulative_selector_seconds=row["cumulative_selection_seconds"],
                          derived_mean_seconds_per_refresh=row["within_run_mean_seconds_per_refresh"],
                          exact_per_refresh_seconds=row["exact_per_refresh_seconds"],
                          historical_validation_collection_scalars=row["cumulative_validation_collection_scalars"],
                          wall_clock_scope=row["timing_method"], recorded_device=row["recorded_device"],
                          source_path=row["source_path"], source_csv_line=row["source_csv_line"],
                          config_path=row["config_path"], log_path=row["log_path"]))
    assert len(party) == 54000
    csv_out("PER_SEED_RESULTS.csv", per_seed)
    csv_out("PER_PARTY_GAINS.csv", party)
    csv_out("COMMUNICATION_DECOMPOSITION.csv", communication)
    csv_out("SELECTION_COSTS.csv", costs)

    summaries = []
    contrasts = []
    for cohort, methods in grouped.items():
        dimensions = dict(zip(KEY, cohort))
        for method in METHODS:
            records = sorted(methods[method], key=lambda r: r["seed"])
            assert [r["seed"] for r in records] == list(SEEDS)
            summary = dict(**dimensions, method=method, n_seeds=5,
                           budget_scalars=records[0]["budget_scalars"], scalar_block=records[0]["scalar_block"],
                           seeds_with_collaboration=sum(r["total_inference_scalars"] > 0 for r in records),
                           seeds_with_full_broadcast=sum(r["broadcast_recipient_count"] == 15 for r in records))
            for metric in SUMMARY:
                x = [r[metric] for r in records if r[metric] is not None]
                summary[f"{metric}_n"] = len(x)
                summary[f"{metric}_mean"] = st.mean(x) if x else None
                summary[f"{metric}_sd"] = st.stdev(x) if len(x) > 1 else None
            summaries.append(summary)
        for a,b in itertools.combinations(METHODS, 2):
            first, second = [sorted(methods[k], key=lambda r: r["seed"]) for k in (a,b)]
            for metric in ("test_objective", "active_accuracy", "local_accuracy", "joint_utility",
                           "total_inference_scalars", "negative_transfer_count"):
                stats = paired([ar[metric] - br[metric] for ar,br in zip(first, second, strict=True)])
                contrasts.append(dict(**dimensions, method_a=a, method_b=b, metric=metric, n_seeds=5,
                                      direction="A minus B. Wins count positive differences.", exploratory_unadjusted=True,
                                      **stats))
    assert len(summaries) == 720 and len(contrasts) == 17280
    csv_out("MATCHED_PAYLOAD_SUMMARY.csv", summaries)
    csv_out("PAIRED_STATISTICS.csv", contrasts)
    return summaries, contrasts


def pareto(summaries):
    panels = collections.defaultdict(list)
    for row in summaries:
        panels[tuple(row[k] for k in KEY[:3])].append(row)
    pareto_rows = []
    for rows in panels.values():
        for r in rows:
            cost, score = r["total_inference_scalars_mean"], r["test_objective_mean"]
            dominated_at_grid = False
            dominated_at_ceiling = False
            for other in rows:
                c, s = other["total_inference_scalars_mean"], other["test_objective_mean"]
                if c <= cost and s >= score - TOL and (c < cost or s > score + TOL):
                    dominated_at_grid = True
                    dominated_at_ceiling |= other["ceiling_vectors"] == r["ceiling_vectors"]
            pareto_rows.append(dict(**pick(r, KEY + ("method", "n_seeds", "budget_scalars", "scalar_block")),
                                    mean_payload_scalars=cost, payload_sd_scalars=r["total_inference_scalars_sd"],
                                    mean_payload_vectors=cost/r["scalar_block"], mean_test_objective=score,
                                    sd_test_objective=r["test_objective_sd"], pooled_grid_nondominated=not dominated_at_grid,
                                    own_ceiling_nondominated=not dominated_at_ceiling,
                                    full_broadcast_feasible=r["protocol"] == "A" and r["ceiling_vectors"] >= 16,
                                    endpoint_routing="direct star", frontier_descriptive=True))
    csv_out("PARETO_RESULTS.csv", pareto_rows)
    return panels


def plot_curves(panels):
    palette = tuple(map(HexColor, ("#1765ac", "#4f7eab", "#969fbe", "#7f4b9a", "#b42f76",
                                    "#158054", "#51935e", "#c36c18", "#606875")))
    canvas = Drawing(1152, 756)
    canvas.add(Rect(0,0,1152,756,strokeColor=None,fillColor=HexColor("#ffffff")))
    canvas.add(String(36,720,"Accuracy and logical inference payload",fontName="Helvetica-Bold",
                      fontSize=24,fillColor=HexColor("#15243c")))
    canvas.add(String(36,695,"Mean over five seeds. One point per predeclared ceiling. A is unrestricted and B includes coordinator links under the degree cap.",
                      fontName="Helvetica",fontSize=10,fillColor=HexColor("#344760")))
    panel_keys = list(itertools.product(DATASETS, PROTOCOLS, OBJECTIVES))
    for idx,(dataset, protocol, objective) in enumerate(panel_keys):
        row, col = divmod(idx,4)
        x, y = 45 + 280*col, 425 - 247*row
        plot = LinePlot()
        plot.x,plot.y,plot.width,plot.height = x, y, 228, 178
        plot.xValueAxis.valueMin,plot.xValueAxis.valueMax,plot.xValueAxis.valueStep = 0, 24, 6
        plot.yValueAxis.valueMin,plot.yValueAxis.valueMax,plot.yValueAxis.valueStep = 20, 100, 20
        plot.yValueAxis.visibleGrid = True
        plot.yValueAxis.gridStrokeColor = HexColor("#e1e6ee")
        plot.xValueAxis.labels.fontSize = plot.yValueAxis.labels.fontSize = 8
        data = []
        for j,method in enumerate(METHODS):
            records = sorted((r for r in panels[dataset,protocol,objective] if r["method"]==method),
                             key=lambda r:r["ceiling_vectors"])
            coords = [(r["total_inference_scalars_mean"]/r["scalar_block"],r["test_objective_mean"]*100) for r in records]
            assert all(0 <= a <= 24 and 20 <= b <= 100 for a,b in coords)
            data.append(coords)
            plot.lines[j].strokeColor = palette[j]
            plot.lines[j].strokeWidth = 2.1 if j in (0,4,5,7) else 1.35
            if j in (1,2,3,6,8):
                plot.lines[j].strokeDashArray = [4,2]
        plot.data = data
        canvas.add(plot)
        canvas.add(String(x,y+191, f"{dataset} · {protocol} · " + ("Local accuracy" if objective == "local_mean" else "Joint utility"),
                          fontSize=11,fontName="Helvetica-Bold",fillColor=HexColor("#15243c")))
        for j,items in enumerate(data):
            for a,b in set(items):
                canvas.add(Circle(x+a/24*228,y+(b-20)/80*178,1.8,fillColor=palette[j],strokeColor=None))
    canvas.add(String(36,133,"Horizontal axis · logical vector blocks",fontSize=10,fillColor=HexColor("#344760")))
    canvas.add(String(430,133,"Vertical axis · target utility (%)",fontSize=10,fillColor=HexColor("#344760")))
    canvas.add(String(754,133,"ACM block = 9,075 scalars   DBLP block = 16,228 scalars",
                      fontSize=10,fillColor=HexColor("#344760")))
    for j,method in enumerate(METHODS):
        xr,yr = 38 + (j % 3)*365, 100 - (j // 3)*21
        canvas.add(Line(xr,yr+3,xr+16,yr+3,strokeColor=palette[j],strokeWidth=2))
        canvas.add(Circle(xr+8,yr+3,2,fillColor=palette[j],strokeColor=None))
        canvas.add(String(xr+23,yr,METHOD_SHORT[method],fontSize=10,fillColor=HexColor("#15243c")))
    renderSVG.drawToFile(canvas,str(OUT/"ACCURACY_COMMUNICATION_CURVES.svg"))


def movielens():
    configs = json.loads((AUDIT / "MOVIELENS_RESOLVED_CONFIGS.json").read_text(encoding="utf-8"))
    published = (("main", "full_mesh", "Main Full Mesh", "0.7455", "0.7457"),
                 ("hard", "adaptive_pair", "Hard Adaptive Pairwise", "0.7433", "0.7440"),
                 ("hard", "full_mesh", "Hard Full Mesh", "0.7427", "0.7435"))
    corrected = []
    for scope, method, name, old, review in published:
        source = ROOT / f"outputs/movielens_{scope}15_leakage_safe_20260705/movielens_tadvfg_per_seed.csv"
        x = [r for r in csv_rows(source) if r["method"] == method]
        x.sort(key=lambda r: int(r["seed"]))
        assert [int(r["seed"]) for r in x] == list(SEEDS)
        mean = st.mean(float(r["auc"]) for r in x)
        assert f"{mean:.4f}" == review
        corrected.append((name, old, review, repr(mean), repr(st.stdev(float(r["auc"]) for r in x)),
                          *(r["auc"] for r in x), f"[{scope} raw per-seed run](../../{source.relative_to(ROOT).as_posix()})"))
    cfgs = []
    for key,label in (("five","MovieLens-5"),("main","MovieLens-15 Main"),("hard","MovieLens-15 Hard")):
        r = configs["settings"][key]
        keylist = ("num_parties", "adaptive_edge_budget_B", "adaptive_min_edges_m", "resolved_topk_k", "max_degree",
                   "adaptive_min_gain_tau", "pred_consensus_steps_K", "pred_self_weight_eta")
        cfgs.append((label,*(r[k] for k in keylist),"Accuracy","ROC-AUC","1 / 1"))
    md_out("MOVIELENS_CORRECTED_TABLES.md",f"""# MovieLens camera-ready corrections

The three published baseline cells resolve to the verified leakage-safe seed outputs used within the same 2026-07-05 experiment version. The experiment recovery audit did not locate the original table-generating version for the inconsistent submitted cells. The corrected table uses a single experiment version. Full precision is retained for each source AUC and the five-seed mean. [Prior reconciliation](../camera_ready_evidence_recovery/MOVIELENS_COMMUNICATION_AUDIT.csv)

{table(["MovieLens-15 baseline","Submitted","Corrected","Mean AUC","Sample SD","42","43","44","45","46","Verified source"],corrected)}

{table(["Setting","Parties","B","m","k","Degree cap","τ","K","η","Validation reliability and topology scoring","Test reporting","Cached final-local states / adaptive refreshes"],cfgs)}

The retained launcher derives k from the historical wrapper arguments. Reliability and topology selection both use validation accuracy. Each run caches one final local-model state and refreshes the adaptive topology once. These settings were recovered from the archived runner, cache and output records. This closure runs no MovieLens experiments. [Resolved configurations and provenance](../camera_ready_evidence_recovery/MOVIELENS_RESOLVED_CONFIGS.json)
""")


def formatted_ci(r, invert=False):
    delta,l,u = (r["mean_difference"],r["ci95_lower"],r["ci95_upper"])
    if invert:
        delta,l,u = -delta,-u,-l
    return f"{100*delta:+.2f} [{100*l:+.2f}, {100*u:+.2f}]"


def research_reports(rows, panels, contrasts, plans):
    key_index = {(r["dataset"],r["protocol"],r["objective"],r["ceiling_vectors"],r["method_a"],
                  r["method_b"],r["metric"]):r for r in contrasts}
    delta = lambda d,p,o,b,alt: key_index[d,p,o,b,rc.PEER[0],alt,"test_objective"]
    summary_index = {(r["dataset"],r["protocol"],r["objective"],r["ceiling_vectors"],r["method"]):r
                     for records in panels.values() for r in records}
    def cell(d,p,o,b,m):
        r = summary_index[d,p,o,b,m]
        return f"{100*r['test_objective_mean']:.2f} ± {100*r['test_objective_sd']:.2f}"
    def compact_table(ceiling):
        records = []
        for d,p,o in itertools.product(DATASETS,PROTOCOLS,OBJECTIVES):
            records.append((d,p,DISPLAY[OBJECTIVES.index(o)],*(cell(d,p,o,ceiling,m) for m in METHODS)))
        return table(["Dataset","Protocol","Target",*(METHOD_SHORT[m] for m in METHODS)],records)

    contrasts45 = []
    for d,p,o in itertools.product(DATASETS,PROTOCOLS,OBJECTIVES):
        for m in (rc.PEER[1],rc.PEER[2],rc.PEER[3],rc.PEER[4],rc.CENTRAL[0],rc.CENTRAL[2],rc.NO):
            r=delta(d,p,o,45,m)
            contrasts45.append((d,p,DISPLAY[OBJECTIVES.index(o)],METHOD_SHORT[m],formatted_ci(r),
                                f"{r['exact_signed_rank_p']:.4f}",f"{r['wins']}/{r['ties']}/{r['losses']}"))
    high = compact_table(45)
    middle = compact_table(16)
    effects = table(["Dataset","Protocol","Target","Comparator","TA-DVFG minus comparator, pp [95% CI]",
                     "Exact p","W/T/L"],contrasts45)
    pareto_path = "ACCURACY_COMMUNICATION_CURVES.svg"
    md_out("PAPER_READY_TABLES.md",f"""# Paper-ready numerical tables

Five paired seeds per cell. The displayed target is mean local accuracy for local deployment or equal-weight active and all-party local accuracy for joint deployment. Values are percentages, mean ± sample SD. Scalar ceilings apply per seed, with equal provisioning across methods. The 16-block row covers the historical sparse operating region and 45 blocks covers the loose endpoint. The full ten-point grid is available in the summary. [Full matched-payload summary](MATCHED_PAYLOAD_SUMMARY.csv) · [Accuracy and payload curves]({pareto_path})

## Common ceiling of 16 vector blocks

{middle}

## Common ceiling of 45 vector blocks

{high}

## Paired contrasts at the 45-block ceiling

The output contains all method pairs and all ten ceilings. Effects below use percentage points and a paired Student-t interval with four degrees of freedom. The two-sided exact p-values enumerate sign assignments over nonzero paired differences with midranks. With five nonzero pairs, the minimum two-sided p-value is 0.0625. The contrasts are exploratory and unadjusted for multiplicity. Positive differences count as wins for TA-DVFG.

{effects}

[All paired contrasts and per-seed deltas](PAIRED_STATISTICS.csv) · [Peer, collection and broadcast accounting](COMMUNICATION_DECOMPOSITION.csv) · [MovieLens corrections](MOVIELENS_CORRECTED_TABLES.md)
""")

    constrained = [r for r in rows if r["protocol"]=="B" and r["method"] in rc.CENTRAL]
    unlimited = [r for r in rows if r["protocol"]=="A" and r["method"] in rc.CENTRAL]
    worst = min(rows,key=lambda r:r["worst_party_gain"])
    worst_party = min(range(15),key=lambda idx:worst["same_checkpoint_party_gains"][idx])
    mix_negative = sum(r["negative_transfer_count"] for r in rows if r["method"]==rc.PEER[4])
    def locus(d,p,o,m):
        return summary_index[d,p,o,45,m]
    key_effects = []
    for dataset in DATASETS:
        for proto in PROTOCOLS:
            for obj in OBJECTIVES:
                ta = locus(dataset,proto,obj,rc.PEER[0])
                mixture = locus(dataset,proto,obj,rc.PEER[4])
                direct = locus(dataset,proto,obj,rc.CENTRAL[0])
                key_effects.append((dataset,proto,DISPLAY[OBJECTIVES.index(obj)],
                                    cell(dataset,proto,obj,45,rc.PEER[0]),
                                    cell(dataset,proto,obj,45,rc.PEER[4]),
                                    cell(dataset,proto,obj,45,rc.CENTRAL[0]),
                                    f"{ta['total_inference_scalars_mean']/ta['scalar_block']:.1f} / "
                                    f"{mixture['total_inference_scalars_mean']/mixture['scalar_block']:.1f} / "
                                    f"{direct['total_inference_scalars_mean']/direct['scalar_block']:.1f}"))
    key_effects = table(["Dataset","Protocol","Target","TA-DVFG (%)","Best Neighbor + Mixture (%)",
                         "Top-Reliability broadcast (%)","Mean achieved blocks in method order"],key_effects)
    tcost = csv_rows(AUDIT/"SELECTION_COST_AUDIT.csv")
    historical = []
    for parties in ("5","30"):
        key = [r for r in tcost if r["suite"]=="party_scalability" and r["parties"]==parties]
        assert len(key) == 5 and all(r["epochs"]=="300" and r["refresh_every_epochs"]=="20" and
                                     r["verified_refreshes"]=="15" for r in key)
        t = st.mean(float(r["cumulative_selection_seconds"]) for r in key)
        n = st.mean(float(r["cumulative_candidate_evaluations"]) for r in key)
        historical.append((parties,f"{n:,.1f}",f"{t:.2f}",f"{t/15:.3f}",key[0]["recorded_device"]))
    historical_table = table(["Historical ACM parties","Mean evaluations per run","Mean seconds per run",
                              "Derived mean seconds per refresh","Recorded compute device"],historical)
    rep = f"""# Final AAAI-27 experimental closure

**The bounded closure is complete.** The locked test stage evaluated 3,600 configurations from ten frozen ACM Hard and DBLP Hard trajectories. All 960 loose-ceiling graph-selector refresh checks and all 60 independent checkpoint checks matched September. Both payload protocols have 100% ceiling compliance. The degree-three union constraint held for every Protocol B policy. [Protocol](EXPERIMENT_PROTOCOL.md) · [Validation lock](VALIDATION_LOCK.json) · [All per-seed results](PER_SEED_RESULTS.csv)

## What the common ceilings show

At every positive shared ceiling, the validation-selected broadcast mixture and the two direct subset broadcast methods had higher mean target utility than TA-DVFG under unrestricted coordinator access. At 45 blocks, Top-Reliability broadcast exceeds TA-DVFG by {formatted_ci(delta("ACM","A","local_mean",45,rc.CENTRAL[0]),True)} pp on ACM local accuracy and {formatted_ci(delta("DBLP","A","local_mean",45,rc.CENTRAL[0]),True)} pp on DBLP local accuracy. Some methods spend fewer blocks than the ceiling. Achieved payloads are reported separately from provisioned capacity. [Full matched-payload summary](MATCHED_PAYLOAD_SUMMARY.csv)

Best Neighbor + Mixture exceeds TA-DVFG's mean local and joint utility in all eight dataset × protocol × objective panels at the loose ceiling. Its local gains over TA-DVFG are {formatted_ci(delta("ACM","B","local_mean",45,rc.PEER[4]),True)} pp on ACM and {formatted_ci(delta("DBLP","B","local_mean",45,rc.PEER[4]),True)} pp on DBLP. The larger allowed neighbor weights and recipient-specific topology are both parts of this comparator. The comparison does not isolate their individual effects. Fixed-weight Best Neighbor is much closer to TA-DVFG. [Paired statistics](PAIRED_STATISTICS.csv)

The degree-three coordinator can deliver to at most three other parties under B. In the observed B broadcast rows, the maximum number of recipients including the host was {max(r['broadcast_recipient_count'] for r in constrained)}, compared with {max(r['broadcast_recipient_count'] for r in unlimited)} under A. At 45 blocks, the constrained Top-Reliability policy still exceeds TA-DVFG's mean joint utility on both datasets. Best Neighbor + Mixture has the highest mean B local accuracy at 45 blocks in both settings. The full-broadcast limit is a direct-star feasibility boundary for the specified coordinator placement. No such limit is inferred for routed or higher-degree systems.

{key_effects}

The worst party-level change in the completed grid was {100*worst['worst_party_gain']:+.2f} pp for {worst['method']} on {worst['dataset']} seed {worst['seed']}, party {worst_party}, compared with the same standalone prediction at that checkpoint. Best Neighbor + Mixture had {mix_negative} harmed party-by-configuration rows across the grid. These are repeated configurations over five shared seeds, with separate per-party data for mechanism checks. [Per-party gains and negative transfer](PER_PARTY_GAINS.csv)

## Timing and accounting

Historical scalability time and search evaluations were accumulated over 15 refreshes at epochs 20 through 300. This closure follows the separate September schedule, which also initializes at epoch 1 and therefore has 16 refreshes. Historical means per refresh below divide the cumulative time by 15. They are derived averages. Inspection of the original control ledgers and job logs establishes the count, and the CUDA logs identify the recorded device. The exact historical GPU model, versions and individual refresh times for runs with multiple refreshes remain unavailable.

{historical_table}

New CPU measurements distinguish per-configuration selector time, shared candidate-bank time, checkpoint scoring and logical validation collection. Network traffic was modeled as scalar payload including coordinator-local consumption. The endpoint-interface counts use only distinct modeled parties. [Selection-cost ledger](SELECTION_COSTS.csv) · [Communication decomposition](COMMUNICATION_DECOMPOSITION.csv)

## Camera-ready corrections and reproducibility

The corrected 15-party AUCs are 0.7457 for Main Full Mesh, 0.7440 for Hard Adaptive Pairwise, and 0.7435 for Hard Full Mesh. The source preserves full precision for all five seeds. MovieLens-5 used B=6, m=2, k=2, and MovieLens-15 used B=15, m=5, k=5. Both used degree cap 2, τ=0.0, K=1, η=0.85, validation accuracy and test ROC-AUC, one final cached local-model state, and one adaptive refresh. The submitted source version for the three inconsistent cells remains unidentified. [MovieLens tables](MOVIELENS_CORRECTED_TABLES.md)

The package records the executables, original September artifacts, cache and split fingerprints, source configs, pre-test policy locks, and all new outputs with SHA-256 digests. It establishes a completed cache-only replay. The underlying training pipelines and live deployment timing were outside this closure. [Reproducibility manifest](REPRODUCIBILITY_MANIFEST.json)

## Files for the revision

- [Paper-ready tables](PAPER_READY_TABLES.md) and [accuracy–communication curves]({pareto_path})
- [Reviewer response matrix](REVIEWER_RESPONSE_MATRIX.md) and [final claim boundaries](FINAL_CLAIM_BOUNDARIES.md)
- [Pareto points](PARETO_RESULTS.csv) and [exact paired-test details](PAIRED_STATISTICS.csv)
"""
    md_out("FINAL_CLOSURE_REPORT.md",rep)

    broad_assumption = "A centralized endpoint can collect and distribute a shared prediction within the ceiling."
    decisions = [
        ("Supported", "Peer collaboration can improve the local objective over standalone classifiers on the audited Hard caches.",
         "TA-DVFG versus standalone at 45 blocks gives " +
         formatted_ci(delta("ACM","B","local_mean",45,rc.NO))+" pp on ACM and "+
         formatted_ci(delta("DBLP","B","local_mean",45,rc.NO))+" pp on DBLP. Same-checkpoint gains include some harmed parties."),
        ("Supported in a narrower setting", "Whole-graph scoring can improve DBLP local accuracy over particular fixed rankings at the same ceiling.",
         "Loose-ceiling TA-DVFG minus Adaptive Pairwise is "+formatted_ci(delta("DBLP","A","local_mean",45,rc.PEER[1]))+
         " pp. Corresponding complementarity and joint intervals include zero or change with the protocol."),
        ("Contradicted", "TA-DVFG generally maximizes local or joint utility at matched scalar capacity.",
         "All three unrestricted central families have higher means at every positive ceiling in both settings and objectives. "+broad_assumption),
        ("Contradicted", "A learned whole graph is necessary for the strongest peer-local accuracy in these scenarios.",
         "Recipient-selected neighbor mixtures exceed TA-DVFG's loose-ceiling mean in both local and joint settings under A and B. This comparison changes both mixing weights and neighbor-selection rules."),
        ("Deployment dependent", "Degree-constrained deployment can make all-party direct broadcast infeasible.",
         "The shared degree cap counts coordinator links. One degree-three star can reach three remote peers. Partial broadcast remains competitive. Routed dissemination is outside the tested protocol."),
        ("Open beyond scope", "Privacy, broad generalization and calibrated uncertainty.",
         "Frozen strict-label processing constrains who accesses validation labels. Predictions and metadata can still reveal information. These two datasets and five seeds do not establish formal privacy, held-out calibration, or equivalence among methods."),
    ]
    md_out("FINAL_CLAIM_BOUNDARIES.md",f"""# Final claim boundaries

{table(["Status","Claim","Scope and evidence"],decisions)}

The paired unit is one seed. Across methods and repeated budgets, the signed-rank tests are exploratory and unadjusted. The confidence intervals are paired Student-t intervals. Absence of a detectable difference leaves equivalence open. [Paper-ready tables](PAPER_READY_TABLES.md) · [Complete paired results](PAIRED_STATISTICS.csv)
""")
    review = [
        ("Independent recipient baseline", "Closed for the requested frozen-cache comparison",
         "Fixed-weight and validation-selected mixture variants score each recipient independently, allow abstention, and use deterministic undirected admission.", "EXPERIMENT_PROTOCOL.md"),
        ("Matched inference payload", "Closed at the common predeclared ceilings",
         "All nine methods obey the same ceilings and report achieved payload. A and B use separate and explicit coordinator permissions.", "COMMUNICATION_DECOMPOSITION.csv"),
        ("Equal access and hub fairness", "Closed for the shared direct-link and degree-three model",
         "Both peer and central collection/delivery links enter the same degree calculation. Full broadcast is infeasible with that hub placement.", "PARETO_RESULTS.csv"),
        ("Selection independence and transfer", "Closed",
         "Policies lock before test scoring. Every method chooses its own validation checkpoint. Party-level gains retain abstention and harm.", "PER_PARTY_GAINS.csv"),
        ("MovieLens inconsistency and configuration", "Closed for corrected values, missing older version documented",
         "Same leakage-safe source and seeds for the three corrections. Corrected selection metric, reporting metric and refresh settings.", "MOVIELENS_CORRECTED_TABLES.md"),
        ("Runtime interpretation", "Closed for selector accumulation and refresh count",
         "Historical 15-refresh totals are distinguished from this 16-refresh cache replay. Actual distributed transmission and end-to-end timing remain unmeasured.", "SELECTION_COSTS.csv"),
        ("Reproducibility and scope", "Closed for the archived-input replay",
         "Original September sources and new artifacts are inventoried and hashed. Evidence covers one bounded replay from verified caches.", "REPRODUCIBILITY_MANIFEST.json"),
        ("Privacy and validation boundaries", "Caveats retained",
         "Strict-label execution gives no formal privacy guarantee. Calibration quality and three-way validation remain outside this follow-up.", "FINAL_CLAIM_BOUNDARIES.md"),
    ]
    md_out("REVIEWER_RESPONSE_MATRIX.md",f"""# Reviewer response matrix

{table(["Concern","Disposition","Response","Artifact"],[(a,b,c,f"[{d}]({d})") for a,b,c,d in review])}

These dispositions concern the requested experimental evidence. The statistical and deployment qualifications accompany any use of the results in the revision.
""")


def reproducibility(plans):
    root_paths = set()
    for path in ("experiments/run_matched_deployment_audit.py", "experiments/analyze_matched_deployment_audit.py",
                 "experiments/verify_matched_deployment_artifacts.py",
                 "main experiment/ta_dvfg_hgb_reliability.py",
                 "outputs/matched_deployment_20260916/raw_hashes.json",
                 "outputs/matched_deployment_20260916/matched_per_seed.csv",
                 "outputs/matched_deployment_20260916/subset_broadcast_per_seed.csv",
                 "outputs/matched_deployment_20260916/compact_comparison.csv",
                 "outputs/matched_deployment_20260916/summary.csv",
                 "outputs/matched_deployment_20260916/rewiring_raw.csv",
                 "outputs/matched_deployment_20260916/paired_statistics.csv",
                 "outputs/matched_deployment_20260916/artifact_validation.csv",
                 "outputs/matched_deployment_20260916/experiment_findings.md",
                 "outputs/movielens_main15_leakage_safe_20260705/movielens_tadvfg_per_seed.csv",
                 "outputs/movielens_hard15_leakage_safe_20260705/movielens_tadvfg_per_seed.csv",
                 "outputs/movielens_leakage_safe_20260705/movielens_tadvfg_per_seed.csv",
                 "outputs/movielens_final_package_leakage_safe_20260705/README_USE_THIS.md",
                 "outputs/movielens_final_package_leakage_safe_20260705/scripts/experiments/movielens/run_movielens_tadvfg.py"):
        root_paths.add(ROOT/path)
    root_paths.update(p for p in AUDIT.iterdir() if p.is_file())
    for plan in plans.values():
        facts = plan["provenance"]
        root_paths.update(ROOT/facts[k] for k in ("source_config","historical_json","cache_path"))
    for r in csv_rows(AUDIT/"SELECTION_COST_AUDIT.csv"):
        if r["suite"] in {"party_scalability","topology_frequency"}:
            root_paths.update(ROOT/r[k] for k in ("source_path","config_path","log_path") if r[k])
    artifacts = sorted(f for f in OUT.rglob("*") if f.is_file() and f.name != "REPRODUCIBILITY_MANIFEST.json")
    def files(items):
        return [{"path":p.relative_to(ROOT).as_posix(),"sha256":rc.digest(p),"bytes":p.stat().st_size}
                for p in sorted(items)]
    inventory = dict(
        scope="One completed cache-only closure using frozen archived predictions",
        evidence_classification={"cache_only_replay":"executed successfully","local_predictor_training":"historical only",
                                 "measured_network_or_end_to_end_experiment":"outside this replay"},
        run_commands=[["<Python 3.12>", "outputs/camera_ready_final_closure/run_closure.py", "plan", "--workers", "4"],
                      ["<Python 3.12>", "outputs/camera_ready_final_closure/run_closure.py", "evaluate"],
                      ["<Python 3.12>", "outputs/camera_ready_final_closure/build_reports.py"]],
        command_working_directory="TA-DVFG repository root",
        archive_reproduction_usage="Run plan and evaluate in a fresh closure copy with original paths intact. The execute guard prevents overwriting a completed evaluation. Report regeneration reads the existing lock and TEST_EVALUATION.json.",
        runtime={"python":sys.version.split()[0],"numpy":rc.np.__version__,"reportlab":reportlab.Version,
                 "platform":platform.platform(),"validation_workers":4,"openblas_threads":"1","execution":"CPU NumPy",
                 "training_or_torch_install":False},
        locked_grid_prediction_vector_blocks=GRID,
        validation_checkpoint_count=300, historical_selector_refresh_epochs=list(range(20,301,20)),
        closure_selector_refresh_epochs=[a+1 for a in rc.REFRESHES],
        guarantees_checked={"cache_hashes":10,"split_fingerprints":10,"archived_trajectory_refreshes":960,
                           "archived_loose_ceiling_checkpoint_choices":60,"evaluated_method_seed_conditions":3600,
                           "test_stage":1,"every_test_row_uses_pre_test_lock":True},
        historical_movie_15_original_table_version={"status":"MISSING","corrected_version":"leakage-safe 2026-07-05"},
        frozen_cache_audit=[dict(dataset=r["dataset"],seed=r["seed"],**r["provenance"]) for r in plans.values()],
        input_files=files(root_paths), new_artifacts=files(artifacts),
        source_note="The historical matched-deployment script implements both topology and subset/broadcast sections. All paths are repository-relative. The manifest does not hash itself."
    )
    rc.save(OUT/"REPRODUCIBILITY_MANIFEST.json",inventory)


def verify_links():
    for p in OUT.glob("*.md"):
        for link in re.findall(r"\]\(([^)]+)\)",p.read_text(encoding="utf-8-sig")):
            if not link.startswith(("http://","https://","#")):
                assert (OUT/link).is_file(), (p.name, link)


def main():
    rows = json.loads((OUT / "TEST_EVALUATION.json").read_text(encoding="utf-8"))
    plans = validation_provenance()
    summaries, contrasts = export(rows, plans)
    panels = pareto(summaries)
    for records in panels.values():
        if records[0]["protocol"] == "A":
            scored={(r["method"],r["ceiling_vectors"]):r["test_objective_mean"] for r in records}
            assert all(scored[m,b]>scored[rc.PEER[0],b] for m in rc.CENTRAL for b in GRID if b>0)
    plot_curves(panels)
    movielens()
    research_reports(rows,panels,contrasts,plans)
    reproducibility(plans)
    verify_links()
    print(f"Verified and exported {len(rows):,} test rows, {len(summaries):,} summary rows and "
          f"{len(contrasts):,} paired contrasts.",flush=True)


if __name__ == "__main__":
    main()
