"""Bounded AAAI closure on the archived strict-label prediction trajectories."""
from __future__ import annotations

import argparse
import collections
from dataclasses import asdict, dataclass
import hashlib
import io
import itertools
import json
from pathlib import Path
import pickle
import sys
from time import perf_counter
import zipfile

import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
ARCHIVE = ROOT / "outputs/matched_deployment_20260916"
GRID = (0, 8, 12, 16, 20, 24, 28, 32, 40, 45)
DATASETS = ("ACM", "DBLP")
SEEDS = tuple(range(42, 47))
OBJECTIVES = ("local_mean", "joint")
PROTOCOLS = ("A", "B")
PEER = ("TA-DVFG", "Adaptive Pairwise", "Adaptive Complementarity",
        "Best Neighbor", "Best Neighbor + Mixture")
CENTRAL = ("Top-Reliability subset + broadcast", "Greedy subset + broadcast",
           "Validation-selected broadcast mixture")
NO = "No collaboration"
METHODS = PEER + CENTRAL + (NO,)
N = 15
HOST = 0
EDGES = tuple(itertools.combinations(range(N), 2))
EMPTY = ((),) * N
WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)
REFRESHES = tuple([0] + list(range(19, 300, 20)))


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def fingerprint(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, default=str).encode()).hexdigest()


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".tmp")
    partial.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    partial.replace(path)


@dataclass(frozen=True)
class Tensor:
    storage_key: str
    dtype: str
    offset: int
    shape: tuple
    stride: tuple


class CacheMetadata(pickle.Unpickler):
    """Parse the fixed cache schema without importing or executing PyTorch."""
    def find_class(self, module, name):
        if module == "collections" and name == "OrderedDict":
            return collections.OrderedDict
        if module == "torch" and name in {"FloatStorage", "LongStorage", "BoolStorage", "DoubleStorage"}:
            return {"FloatStorage": "f4", "LongStorage": "i8",
                    "BoolStorage": "?", "DoubleStorage": "f8"}[name]
        if module == "torch._utils" and name == "_rebuild_tensor_v2":
            return lambda storage, offset, shape, stride, *_: Tensor(
                storage[2], storage[1], offset, shape, stride)
        raise pickle.UnpicklingError(f"Unexpected cache global {(module, name)}")

    def persistent_load(self, value):
        if value[0] != "storage":
            raise pickle.UnpicklingError("Unknown cache storage record")
        return value


class FrozenCache:
    def __init__(self, dataset, seed):
        base = f"{dataset.lower()}_seed{seed}"
        self.archive_path = ARCHIVE / "raw" / f"{base}.json"
        raw_hashes = json.loads((ARCHIVE / "raw_hashes.json").read_text(encoding="utf-8"))
        assert digest(self.archive_path) == raw_hashes[self.archive_path.name]
        self.historical = json.loads(self.archive_path.read_text(encoding="utf-8"))
        filename = f"strict_logit_gradient_{dataset.lower()}_hard_useful3_seed{seed}_party_preds.pt"
        self.cache_path = ROOT / "results/strict_label_cache_v1" / filename
        self.sha256 = digest(self.cache_path)
        assert self.sha256 == self.historical["cache_sha256"]
        self.zip = zipfile.ZipFile(self.cache_path)
        member, = [name for name in self.zip.namelist() if name.endswith("/data.pkl")]
        self.prefix = member.rsplit("/", 1)[0]
        self.metadata = CacheMetadata(io.BytesIO(self.zip.read(member))).load()
        assert self.zip.read(self.prefix + "/byteorder") == b"little"
        self.arrays = {}
        self.train, self.val, self.test = (self.tensor(k) for k in ("train_idx", "val_idx", "test_idx"))
        split = fingerprint({f"{k}_idx": arr.tolist()
                             for k, arr in zip(("train", "val", "test"), (self.train, self.val, self.test))})
        c = self.metadata
        hash_config = fingerprint(dict(training_config=c["training_config"], split_fingerprint=split))
        assert split == c["split_fingerprint"] == self.historical["split_fingerprint"]
        assert hash_config == c["cache_fingerprint"] == self.historical["cache_fingerprint"]
        assert c["training_config"] == self.historical["training_config"]
        assert str(c["dataset"]).upper() == dataset and c["seed"] == seed
        assert c["num_parties"] == N and c["training_config"]["useful_parties"] == 3
        assert c["local_training_protocol"] == "active_party_logit_gradient"
        assert c["local_training_labels"] == "active_party_only_logit_gradient"
        assert c["training_config"]["training_active_party_id"] == HOST
        self.top, self.checkpoint = (np.array(self.historical[k], dtype=int) for k in
                                    ("topology_validation_indices", "selection_validation_indices"))
        assert sorted(np.r_[self.top, self.checkpoint]) == list(range(len(self.val)))
        assert len(set(self.train) & set(self.val)) == len(set(self.val) & set(self.test)) == len(set(self.train) & set(self.test)) == 0
        cfg = self.historical["config"]
        self.config_path = ROOT / "results/deployment_objective_runs/deployment_objective" / (
            f"{dataset.lower()}_hard_tadvfg_local_mean/{dataset.lower()}_hard_tadvfg_local_mean_config.json")
        original_config = json.loads(self.config_path.read_text(encoding="utf-8"))
        locked = dict(num_parties=15, useful_parties=3, adaptive_edge_budget=15, max_degree=3,
                      adaptive_min_edges=5, adaptive_min_gain=0.001, pred_consensus_steps=1,
                      pred_self_weight=0.85, joint_lambda=0.5, active_party_id=0, topology_every=20,
                      topology_max_updates=0, reliability_power=1., topology_degree_power=0.5,
                      adaptive_candidate_edges=0, final_reliability_floor=0.,
                      consensus_mode="standard", vote_weighting="topology_reliability",
                      readout_mode="active_vote", diversity_weight=0., validation_split_mode="disjoint")
        for key, value in locked.items():
            assert cfg[key] == original_config[key] == value, (key, cfg[key], original_config[key], value)
        self.block = c["target_node_count"] * c["num_classes"]
        assert c["target_node_count"] >= len(self.test)
        self.provenance = dict(cache_path=self.cache_path.relative_to(ROOT).as_posix(),
                               cache_sha256=self.sha256, cache_fingerprint=hash_config,
                               split_fingerprint=split, topology_positions_hash=fingerprint(self.top.tolist()),
                               checkpoint_positions_hash=fingerprint(self.checkpoint.tolist()),
                               historical_json=self.archive_path.relative_to(ROOT).as_posix(),
                               historical_json_sha256=raw_hashes[self.archive_path.name],
                               source_config=self.config_path.relative_to(ROOT).as_posix(),
                               source_config_sha256=digest(self.config_path), test_targets=len(self.test),
                               inference_payload_targets=c["target_node_count"],
                               validation_targets=len(self.val), topology_targets=len(self.top),
                               checkpoint_targets=len(self.checkpoint), classes=c["num_classes"])

    def tensor(self, name):
        info = self.metadata[name]
        if info.storage_key not in self.arrays:
            self.arrays[info.storage_key] = self.zip.read(f"{self.prefix}/data/{info.storage_key}")
        dtype = np.dtype("<" + info.dtype)
        return np.ndarray(info.shape, dtype=dtype, buffer=self.arrays[info.storage_key],
                          offset=info.offset * dtype.itemsize,
                          strides=tuple(s * dtype.itemsize for s in info.stride))

    def validation(self):
        probabilities = self.tensor("probs_val_epochs")
        assert probabilities.shape == (300, N, len(self.val), self.metadata["num_classes"])
        labels = self.tensor("y")[self.val]
        cfg = self.historical["config"]
        rng = np.random.default_rng(self.metadata["seed"] + cfg["validation_split_seed_offset"])
        expected = []
        for label in sorted(np.unique(labels)):
            eligible = np.flatnonzero(labels == label)
            rng.shuffle(eligible)
            count = max(1, round(len(eligible) * cfg["topology_val_fraction"]))
            if len(eligible) > 1:
                count = min(count, len(eligible) - 1)
            expected.extend(eligible[:count])
        assert sorted(expected) == self.top.tolist()
        return probabilities, labels

    def final_test(self):
        probabilities = self.tensor("probs_test_epochs")
        assert probabilities.shape == (300, N, len(self.test), self.metadata["num_classes"])
        return probabilities, self.tensor("y")[self.test]


@dataclass(frozen=True)
class Policy:
    peer_edges: tuple = ()
    contributors: tuple = ()
    recipients: tuple = ()
    coefficients: tuple = ()
    proposals: tuple = ()
    refresh: int = 0


def accuracy(p, y):
    return np.mean(p.argmax(axis=-1) == y, axis=-1, dtype=np.float32)


def reliability(p, y):
    return accuracy(p, y)


def deployment_objective(active, locals_, objective):
    local = float(np.mean(locals_, dtype=np.float64))
    return local if objective == "local_mean" else 0.5 * (local + float(active))


def mix(p, neighbor, alpha):
    return (1.0 - alpha) * p + alpha * neighbor


def vote(p, weights):
    weights = np.asarray(weights, dtype=np.float32)
    weights = weights / weights.sum(dtype=np.float32)
    return (p * weights[:, None, None]).sum(axis=0, dtype=np.float32)


def connections(edges):
    neighbors = [list() for _ in range(N)]
    for i, j in edges:
        neighbors[i].append(j)
        neighbors[j].append(i)
    return tuple(tuple(sorted(neigh)) for neigh in neighbors)


def connected(edges):
    return tuple(sorted(set(itertools.chain.from_iterable(edges))))


def star(parties):
    return tuple((HOST, i) for i in parties if i != HOST)


def graph_add(neighbors, i, j):
    new = list(neighbors)
    new[i] = tuple(sorted((*new[i], j)))
    new[j] = tuple(sorted((*new[j], i)))
    return tuple(new)


def graph_edges(neighbors):
    return tuple((i, j) for i, neigh in enumerate(neighbors) for j in neigh if j > i)


def peer_feasible(neighbors, edge_count, objective, protocol, ceiling):
    participants = tuple(i for i, neigh in enumerate(neighbors) if neigh)
    units = edge_count * 2 + (len(participants) if objective == "joint" else 0)
    if units > ceiling:
        return False
    if protocol == "B" and objective == "joint":
        if len(set(neighbors[HOST]) | (set(participants) - {HOST})) > 3:
            return False
        if any(len(neighbors[i]) >= 3 and HOST not in neighbors[i] for i in participants if i != HOST):
            return False
    return True


class TopologyValidation:
    def __init__(self, p, y, rel):
        self.p = p
        self.y = y
        self.rel = np.maximum(rel, np.float32(1e-3))
        self.locals = accuracy(p, y)
        self.post_cache = {}
        self.graph_cache = {}

    def post(self, i, neigh):
        if not neigh:
            return self.p[i], self.locals[i]
        key = i, neigh
        if key not in self.post_cache:
            post = mix(self.p[i], vote(self.p[list(neigh)], self.rel[list(neigh)]), 0.15)
            self.post_cache[key] = post, accuracy(post, self.y)
        return self.post_cache[key]

    def scores(self, neighbors):
        if neighbors in self.graph_cache:
            return self.graph_cache[neighbors]
        active_ids = [i for i, neigh in enumerate(neighbors) if neigh]
        post = self.locals.copy()
        if not active_ids:
            scores = float(post.mean(dtype=np.float64)), deployment_objective(
                accuracy(vote(self.p, self.rel), self.y), post, "joint")
        else:
            predictions = []
            for i in active_ids:
                p, post[i] = self.post(i, neighbors[i])
                predictions.append(p)
            weights = [float(self.rel[i]) * (len(neighbors[i]) + 1) ** 0.5 for i in active_ids]
            active = accuracy(vote(np.stack(predictions), weights), self.y)
            scores = float(post.mean(dtype=np.float64)), deployment_objective(active, post, "joint")
        self.graph_cache[neighbors] = scores
        return scores

    def edge_orders(self, config):
        """Reproduce the September float32 pair and complementarity rankings."""
        proba = self.p
        correct = proba.argmax(axis=-1) == self.y
        a = np.array([i for i, _ in EDGES])
        b = np.array([j for _, j in EDGES])
        p, q = proba[a], proba[b]
        pa = accuracy(0.5 * (p + q), self.y).astype(np.float64)
        r = self.locals.astype(np.float64)
        p, q = np.maximum(p, 1e-8), np.maximum(q, 1e-8)
        js_mean = np.mean(0.5 * (p * np.log(p / (0.5 * (p + q)))).sum(axis=-1)
                          + 0.5 * (q * np.log(q / (0.5 * (p + q)))).sum(axis=-1), axis=-1)
        pair = (config["pair_acc_weight"] * pa + config["reliability_weight"] * (r[a] + r[b]) / 2
                + config["disagreement_weight"] * js_mean.astype(np.float64))
        corrective = np.mean(correct[a] ^ correct[b], axis=-1, dtype=np.float32)
        wrong = np.mean(~correct[a] & ~correct[b], axis=-1, dtype=np.float32)
        comp = (pair + config["pair_gain_weight"] * (pa - np.maximum(r[a], r[b]))
                + config["corrective_weight"] * corrective.astype(np.float64)
                - config["both_wrong_weight"] * wrong.astype(np.float64))
        return tuple(sorted(zip(values.astype(np.float32).tolist(), *zip(*EDGES)), reverse=True)
                     for values in (pair, comp))


def select_graph(model, order, method, objective, protocol, ceiling):
    neighbors = EMPTY
    evaluations = 0
    obj_index = OBJECTIVES.index(objective)
    current = model.scores(neighbors)[obj_index]
    for n_edges in range(15):
        best = None
        for utility, i, j in order:
            if len(neighbors[i]) >= 3 or len(neighbors[j]) >= 3 or j in neighbors[i]:
                continue
            candidate = graph_add(neighbors, i, j)
            if not peer_feasible(candidate, n_edges + 1, objective, protocol, ceiling):
                continue
            value = model.scores(candidate)[obj_index]
            evaluations += 1
            if (best is None or value > best[0] + 1e-12
                    or (abs(value - best[0]) <= 1e-12 and utility > best[1])):
                best = value, utility, candidate
            if method != PEER[0]:
                break
        if best is None or (n_edges >= 5 and best[0] < current + 0.001):
            break
        current, _, neighbors = best
    return Policy(peer_edges=graph_edges(neighbors)), evaluations


def neighbor_preferences(p, y, rel):
    """Score recipient i and sender j on i's own post-mixing validation accuracy."""
    alone = accuracy(p, y)
    recipient_idx, sender_idx = np.where(~np.eye(N, dtype=bool))
    pairs = {}
    for alpha in (0.15, *WEIGHTS[1:]):
        outcomes = accuracy(mix(p[recipient_idx], p[sender_idx], alpha), y)
        pairs[alpha] = [(int(i), int(j), float(result - alone[i]), alpha)
                        for i, j, result in zip(recipient_idx, sender_idx, outcomes)]
    preferences = []
    for alphas in ((0.15,), WEIGHTS[1:]):
        candidates = [r for alpha in alphas for r in pairs[alpha]]
        best = []
        for i in range(N):
            proposal = max((r for r in candidates if r[0] == i),
                           key=lambda r: (r[2], -r[3], float(rel[r[1]]), -r[1]))
            if proposal[2] > 0.0:
                best.append(proposal)
        preferences.append(tuple(sorted(best, key=lambda r: (-r[2], r[0], r[1]))))
    return preferences


def admit_neighbors(proposals, objective, protocol, ceiling):
    neighbors = EMPTY
    n_edges = 0
    admitted = []
    for i, j, gain, alpha in proposals:
        if j in neighbors[i]:
            admitted.append((i, j, alpha))
            continue
        if n_edges >= 15 or len(neighbors[i]) >= 3 or len(neighbors[j]) >= 3:
            continue
        candidate = graph_add(neighbors, i, j)
        if peer_feasible(candidate, n_edges + 1, objective, protocol, ceiling):
            n_edges += 1
            neighbors = candidate
            admitted.append((i, j, alpha))
    return Policy(peer_edges=graph_edges(neighbors), proposals=tuple(sorted(admitted)))


def prefixes(p, y, rel, forced_host):
    available = list(range(N))
    top = sorted(available, key=lambda i: (-float(rel[i]), i))
    start = [HOST] if forced_host else []
    top = start + [i for i in top if i not in start]
    selected = start.copy()
    remaining = [j for j in available if j not in selected]
    evaluations = 0
    if forced_host:
        # Four logical contributors can share a degree-three star if the host contributes.
        top = top[:4]
    while remaining and len(selected) < len(top):
        candidates = []
        for j in remaining:
            ids = selected + [j]
            candidates.append((float(accuracy(vote(p[ids], rel[ids]), y)), float(rel[j]), -j, j))
        evaluations += len(candidates)
        chosen = max(candidates)[3]
        selected.append(chosen)
        remaining.remove(chosen)
    return [[tuple(order[:i]) for i in range(1, len(order) + 1)] for order in (top, selected)], evaluations


def broadcast_options(p, y, rel):
    top_greedy, full_evals = prefixes(p, y, rel, False)
    pinned, pinned_evals = prefixes(p, y, rel, True)
    # The two prefix orders can contain the same set. Cache scoring by canonical set.
    options = {}
    alone = accuracy(p, y)
    for order in (*top_greedy, *pinned):
        for group in order:
            ids = tuple(sorted(group))
            if ids in options:
                continue
            aggregate = vote(p[list(ids)], rel[list(ids)])
            scores = np.stack([accuracy(mix(p, aggregate, weight), y) for weight in WEIGHTS[1:]])
            best = scores.argmax(axis=0)
            options[ids] = (float(accuracy(aggregate, y)),
                            (scores[-1] - alone).astype(np.float64),
                            (scores[best, np.arange(N)] - alone).astype(np.float64),
                            best, alone)
    return top_greedy, pinned, options, full_evals, pinned_evals


def choose_broadcast(families, options, mixture, objective, protocol, ceiling):
    baseline = next(iter(options.values()))[-1]
    best = (deployment_objective(baseline[HOST], baseline, objective), 0, (), ())
    policies_evaluated = 0
    for group in sorted(set(tuple(sorted(g)) for g in families)):
        q = len(group)
        remaining_payload = ceiling - q
        if remaining_payload < 0:
            continue
        linked = set(group) - {HOST}
        if protocol == "B" and len(linked) > 3:
            continue
        active, direct_gain, mixed_gain, best_weight, _ = options[group]
        gains = mixed_gain if mixture else direct_gain
        recipients = []
        extra = 3 - len(linked)
        for i in sorted(range(N), key=lambda j: (-gains[j], j)):
            if len(recipients) >= remaining_payload or gains[i] <= 0.0:
                break
            if protocol == "B" and i != HOST and i not in linked:
                if extra == 0:
                    continue
                extra -= 1
            recipients.append(i)
        if not recipients and objective == "local_mean":
            continue
        local = float(baseline.mean(dtype=np.float64)) + float(gains[recipients].sum()) / N
        obj = local if objective == "local_mean" else 0.5 * (active + local)
        policies_evaluated += 1
        # Ties favor lower payload, then the first lexicographic contributor/recipient lists.
        score = obj, -(q + len(recipients))
        if score > best[:2]:
            best = *score, group, tuple(sorted(recipients))
    group, recipients = best[2:]
    coefficients = (tuple(WEIGHTS[int(options[group][3][i]) + 1] for i in recipients) if mixture
                    else (1.0,) * len(recipients))
    return Policy(contributors=group, recipients=recipients, coefficients=coefficients), policies_evaluated


def deployed_predictions(policy, p, rel, objective):
    post = p.copy()
    if policy.contributors:
        contributors = list(policy.contributors)
        aggregate = vote(p[contributors], np.maximum(rel[contributors], 1e-3))
        for i, alpha in zip(policy.recipients, policy.coefficients):
            post[i] = mix(p[i], aggregate, alpha)
        active = aggregate if objective == "joint" else post[HOST]
        return active, post
    if not policy.peer_edges:
        return post[HOST], post
    neighbors = connections(policy.peer_edges)
    if policy.proposals:
        for i, j, alpha in policy.proposals:
            post[i] = mix(p[i], p[j], alpha)
    else:
        for i, neigh in enumerate(neighbors):
            if neigh:
                weights = np.maximum(rel[list(neigh)], 1e-3)
                post[i] = mix(p[i], vote(p[list(neigh)], weights), 0.15)
    if objective == "local_mean":
        return post[HOST], post
    ids = connected(policy.peer_edges)
    weights = [max(float(rel[i]), 1e-3) * (len(neighbors[i]) + 1) ** 0.5 for i in ids]
    return vote(post[list(ids)], weights), post


def transport(policy, objective, protocol, block):
    parties = connected(policy.peer_edges)
    collected = policy.contributors or (parties if objective == "joint" else ())
    recipients = policy.recipients
    peer_arcs = tuple(edge for i, j in policy.peer_edges for edge in ((i, j), (j, i)))
    collection_arcs = tuple((i, HOST) for i in collected)
    broadcast_arcs = tuple((HOST, i) for i in recipients)
    arcs = peer_arcs + collection_arcs + broadcast_arcs
    links = tuple(sorted({tuple(sorted((i, j))) for i, j in arcs if i != j}))
    degree = tuple(map(len, connections(links)))
    if protocol == "B":
        assert max(degree) <= 3 and len(links) <= 15
    sent = [0] * N
    received = [0] * N
    self_payload = 0
    for i, j in arcs:
        if i == j:
            self_payload += block
        else:
            sent[i] += block
            received[j] += block
    load = [s + r for s, r in zip(sent, received)]
    return dict(peer_scalars=len(peer_arcs) * block, central_collection_scalars=len(collected) * block,
                broadcast_scalars=len(recipients) * block, total_inference_scalars=len(arcs) * block,
                contributor_count=len(policy.contributors or parties),
                collection_contributor_count=len(collected), recipient_count=(
                    len(recipients) if policy.contributors else
                    len(policy.proposals) if policy.proposals else len(parties)),
                broadcast_recipient_count=len(recipients),
                peer_edge_count=len(policy.peer_edges), physical_link_count=len(links),
                peer_degree_sequence=list(map(len, connections(policy.peer_edges))),
                physical_links=links, physical_degree_sequence=degree, max_physical_degree=max(degree),
                coordinator_party=HOST if collection_arcs or broadcast_arcs else None,
                coordinator_local_consumed_scalars=self_payload,
                coordinator_interface_scalars=load[HOST] if collection_arcs or broadcast_arcs else 0,
                max_endpoint_interface_scalars=max(load), endpoint_sent_scalars=sent,
                endpoint_received_scalars=received, measured_network_transmissions=None)


def solve_validation(cache, validation):
    val, labels = validation
    config = cache.historical["config"]
    keys = list(itertools.product(PROTOCOLS, OBJECTIVES, GRID, METHODS))
    fitted = {}
    best = {}
    steps = collections.defaultdict(collections.Counter)
    shared = collections.Counter()
    references = {(r["objective"], r["method"], r["epoch"]): r for r in
                  cache.historical["selection_traces"] if r["method"] in PEER[:3]}
    trace_checks = []
    ceiling_failures = []
    for epoch, p in enumerate(val, 1):
        rel_tick = perf_counter()
        rel = reliability(p[:, cache.top, :], labels[cache.top])
        shared["reliability_seconds"] += perf_counter() - rel_tick
        if epoch - 1 in REFRESHES:
            ptop, ytop = p[:, cache.top, :], labels[cache.top]
            common_tick = perf_counter()
            model = TopologyValidation(ptop, ytop, rel)
            pair, comp = model.edge_orders(config)
            shared["peer_edge_utility_seconds"] += perf_counter() - common_tick
            common_tick = perf_counter()
            proposals = neighbor_preferences(ptop, ytop, rel)
            shared["recipient_preference_seconds"] += perf_counter() - common_tick
            shared["recipient_weight_evaluations"] += len(EDGES) * 2 * 5
            common_tick = perf_counter()
            families_a, pinned, options, greedy_a, greedy_pinned = broadcast_options(
                ptop, ytop, np.maximum(rel, np.float32(1e-3)))
            shared["broadcast_candidate_bank_seconds"] += perf_counter() - common_tick
            shared["broadcast_greedy_prefix_evaluations"] += greedy_a + greedy_pinned
            shared["broadcast_candidate_contributor_sets"] += len(options)
            shared["broadcast_mixing_weight_evaluations"] += len(options) * N * len(WEIGHTS[1:])
            for key in keys:
                protocol, objective, ceiling, method = key
                tick = perf_counter()
                n_eval = 0
                if method in PEER[:3]:
                    order = pair if method == PEER[1] else comp
                    policy, n_eval = select_graph(model, order, method, objective, protocol, ceiling)
                    if protocol == "A" and ceiling == GRID[-1]:
                        expected = references[objective, method, epoch]
                        actual = [list(edge) for edge in policy.peer_edges]
                        matches = expected["edges"] == actual and expected["evaluations"] == n_eval
                        trace_checks.append(dict(objective=objective, method=method, refresh_epoch=epoch,
                                                 archived_edges=expected["edges"], replay_edges=actual,
                                                 archived_evaluations=expected["evaluations"],
                                                 replay_evaluations=n_eval, equivalent=matches))
                elif method in PEER:
                    index = PEER.index(method) - 3
                    policy = admit_neighbors(proposals[index], objective, protocol, ceiling)
                    n_eval = len(proposals[index])
                elif method in CENTRAL:
                    groups = list(range(2)) if method == CENTRAL[-1] else [CENTRAL.index(method)]
                    candidates = list(itertools.chain.from_iterable(families_a[index] for index in groups))
                    if protocol == "B":
                        candidates.extend(itertools.chain.from_iterable(pinned[index] for index in groups))
                    policy, n_eval = choose_broadcast(candidates, options, method == CENTRAL[-1],
                                                     objective, protocol, ceiling)
                else:
                    policy = Policy()
                fitted[key] = dict(asdict(policy), refresh=epoch)
                steps[key]["refresh_calls"] += method != NO
                steps[key]["policy_candidate_evaluations"] += n_eval
                steps[key]["selector_seconds_shared_cache_excluded"] += perf_counter() - tick
                if method in PEER[:3] and 0 < len(policy.peer_edges) < 5:
                    steps[key]["constrained_refreshes_below_m"] += 1
                if method in PEER and not policy.peer_edges:
                    steps[key]["no_peer_edges_refreshes"] += 1
                if method in CENTRAL and not policy.contributors:
                    steps[key]["broadcast_abstention_refreshes"] += 1
                trans = transport(policy, objective, protocol, cache.block)
                if trans["total_inference_scalars"] > ceiling * cache.block:
                    ceiling_failures.append((key, epoch))
            assert not ceiling_failures, ceiling_failures
        psel, ysel = p[:, cache.checkpoint, :], labels[cache.checkpoint]
        seen = {}
        for key, state in fitted.items():
            _, objective, _, method = key
            tick = perf_counter()
            policy = Policy(**state)
            score_key = objective, policy
            if score_key in seen:
                objective_value = seen[score_key]
            else:
                active, post = deployed_predictions(policy, psel, rel, objective)
                objective_value = deployment_objective(accuracy(active, ysel), accuracy(post, ysel), objective)
                seen[score_key] = objective_value
                shared["unique_checkpoint_scores"] += 1
            steps[key]["checkpoint_candidates"] += 1
            steps[key]["checkpoint_seconds_allocated"] += perf_counter() - tick
            if key not in best or objective_value > best[key]["validation_objective"] + 1e-12:
                best[key] = dict(policy=state, checkpoint=epoch, validation_objective=objective_value,
                                 reliability=rel.tolist(), method=method)
    traces_diff = [r for r in trace_checks if not r["equivalent"]]
    assert len(trace_checks) == 96
    # A disagreement prevents test access. It can indicate changed math or a changed cache format.
    if traces_diff:
        raise ValueError(f"September selector gate failed: {traces_diff[:8]}")
    for objective, method in itertools.product(OBJECTIVES, PEER[:3]):
        archived, = [r for r in cache.historical["records"]
                     if r["objective"] == objective and r["method"] == method
                     and r["regime"] == "independent_best_validation"]
        candidate = best["A", objective, GRID[-1], method]
        # Local deployments change the diagnostic active output. The checkpoint utility is invariant.
        assert archived["epoch"] == candidate["checkpoint"], (method, objective, archived["epoch"], candidate["checkpoint"])
        assert archived["selected_edges"] == [list(edge) for edge in candidate["policy"]["peer_edges"]]
        assert abs(archived["selection_score"] - candidate["validation_objective"]) < 2e-8
    return best, steps, shared, trace_checks


def seed_plan(dataset, seed):
    path = OUT / "locked_validation" / f"{dataset.lower()}_seed{seed}.json"
    if path.exists():
        raise FileExistsError(path)
    start = perf_counter()
    with_cache = FrozenCache(dataset, seed)
    try:
        best, steps, shared, checks = solve_validation(with_cache, with_cache.validation())
        entries = []
        for (protocol, objective, ceiling, method), selection in best.items():
            key = protocol, objective, ceiling, method
            entries.append(dict(protocol=protocol, objective=objective, ceiling_vectors=ceiling, **selection,
                                selection_cost=dict(steps[key])))
        plan = dict(dataset=dataset, seed=seed, provenance=with_cache.provenance,
                    validation_shared_cost=dict(shared), wall_seconds=perf_counter() - start,
                    trace_gate=checks, policies=entries)
        save(path, plan)
        print(f"Validation locked {dataset} {seed} in {plan['wall_seconds']:.1f}s", flush=True)
    finally:
        with_cache.zip.close()
    return str(path)


def complete_paths():
    return [OUT / "locked_validation" / f"{d.lower()}_seed{s}.json" for d in DATASETS for s in SEEDS]


def lock_manifest():
    paths = complete_paths()
    if any(not p.is_file() for p in paths):
        raise FileNotFoundError("All ten validation selections must be frozen before test scoring.")
    manifest = dict(runner_sha256=digest(Path(__file__)), grid=GRID, datasets=DATASETS,
                    seeds=SEEDS, checkpoints=300, refresh_epochs=[r + 1 for r in REFRESHES],
                    plans={p.name: digest(p) for p in paths})
    save(OUT / "VALIDATION_LOCK.json", manifest)


def get_policy(raw):
    return Policy(tuple(map(tuple, raw["peer_edges"])), tuple(raw["contributors"]),
                  tuple(raw["recipients"]), tuple(raw["coefficients"]),
                  tuple(map(tuple, raw["proposals"])), raw["refresh"])


def evaluate():
    lock = json.loads((OUT / "VALIDATION_LOCK.json").read_text(encoding="utf-8"))
    paths = complete_paths()
    assert lock["runner_sha256"] == digest(Path(__file__))
    assert lock["plans"] == {p.name: digest(p) for p in paths}
    evaluated = []
    for path in paths:
        plan = json.loads(path.read_text(encoding="utf-8"))
        dataset, seed = plan["dataset"], plan["seed"]
        cache = FrozenCache(dataset, seed)
        try:
            assert cache.provenance == plan["provenance"]
            probabilities, ytest = cache.final_test()
            for selection in plan["policies"]:
                policy = get_policy(selection["policy"])
                protocol = selection["protocol"]
                objective = selection["objective"]
                epoch = selection["checkpoint"]
                p = probabilities[epoch - 1]
                rel = np.array(selection["reliability"], dtype=np.float32)
                active, post = deployed_predictions(policy, p, rel, objective)
                own = accuracy(p, ytest).astype(np.float64)
                party = accuracy(post, ytest).astype(np.float64)
                active_score = float(accuracy(active, ytest))
                local = float(party.mean())
                gains = party - own
                connected_parties = connected(policy.peer_edges)
                transport_info = transport(policy, objective, protocol, cache.block)
                assert transport_info["total_inference_scalars"] <= selection["ceiling_vectors"] * cache.block
                metrics = dict(active_accuracy=active_score, local_accuracy=local, joint_utility=0.5*(active_score + local),
                               test_objective=deployment_objective(active_score, party, objective),
                               connected_party_accuracy=float(party[list(connected_parties)].mean()) if connected_parties else None,
                               recipient_accuracy=float(party[list(policy.recipients)].mean()) if policy.recipients else None,
                               negative_transfer_count=int((gains < 0).sum()),
                               positive_transfer_count=int((gains > 0).sum()), worst_party_gain=float(gains.min()),
                               standalone_party_accuracy=own.tolist(), deployed_party_accuracy=party.tolist(),
                               same_checkpoint_party_gains=gains.tolist())
                row = dict(dataset=dataset, seed=seed, **selection, **metrics, **transport_info,
                           validation_lock_path=path.relative_to(OUT).as_posix(), validation_lock_sha256=lock["plans"][path.name],
                           useful_party_mask=cache.metadata["useful_party_mask"],
                           budget_scalars=selection["ceiling_vectors"]*cache.block, scalar_block=cache.block,
                           validation_collection_scalars=(0 if selection["method"] == NO
                                                          else N * len(cache.val) * cache.metadata["num_classes"] * 300),
                           validation_checkpoint_bank_scalars=N * len(cache.checkpoint) * cache.metadata["num_classes"] * 300,
                           validation_topology_bank_scalars=N * len(cache.top) * cache.metadata["num_classes"] * 300,
                           local_no_aggregate=objective == "local_mean")
                evaluated.append(row)
        finally:
            cache.zip.close()
        print(f"Test scored frozen policies {dataset} {seed}", flush=True)
    save(OUT / "TEST_EVALUATION.json", evaluated)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["plan", "evaluate"])
    ap.add_argument("--workers", default=4, type=int)
    args = ap.parse_args()
    if args.stage == "plan":
        from concurrent.futures import ProcessPoolExecutor
        if (OUT / "TEST_EVALUATION.json").exists():
            raise FileExistsError("Completed test artifact already exists")
        pairs = list(itertools.product(DATASETS, SEEDS))
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            jobs = [pool.submit(seed_plan, d, s) for d, s in pairs
                    if not (OUT / "locked_validation" / f"{d.lower()}_seed{s}.json").exists()]
            for job in jobs:
                job.result()
        lock_manifest()
    else:
        if (OUT / "TEST_EVALUATION.json").exists():
            raise FileExistsError("Bounded test evaluation already exists")
        evaluate()


if __name__ == "__main__":
    main()
