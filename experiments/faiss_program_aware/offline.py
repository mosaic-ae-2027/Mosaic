#!/usr/bin/env python3
"""Frozen-budget continuation-fork experiment; NumPy only, no GPU calls."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
GIB = 2**30


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class Experiment:
    def __init__(self, config):
        self.config = config
        source = ROOT / config["source"]
        self.source = source
        self.raw = json.loads((source / "workloads.json").read_text())["workloads"]
        self.activation_path = ROOT / config["activation_cache"] if config.get("activation_cache") else source / "activation_cache.npz"
        with np.load(self.activation_path, allow_pickle=False) as cache:
            self.queries = list(map(str, cache["queries"]))
            self.probes = cache["probe_ids"].copy()
            self.payload = cache["list_bytes"].copy()
            self.owner = cache["list_owner"].copy()
        with np.load(source / "embeddings.npz", allow_pickle=False) as cache:
            mapping = dict(zip(map(str, cache["queries"]), cache["embeddings"]))
            self.embeddings = np.stack([mapping[q] for q in self.queries])
        self.query_index = {q: i for i, q in enumerate(self.queries)}
        dim = self.embeddings.shape[1]
        vectors = self.payload // (dim * 4 + 8)
        self.gpu_bytes = ((vectors + 31) // 32) * 32 * dim * 4 + vectors * 8
        self.pinned = set(np.flatnonzero(self.gpu_bytes > config["pinned_threshold_mib"] * 2**20).tolist())
        self.eligible = [np.array([i for i in range(len(self.payload)) if self.owner[i] == s and i not in self.pinned], dtype=int) for s in range(4)]
        self.splits = {}
        self.programs = {}
        for workload, rows in self.raw.items():
            programs = []
            for row in rows:
                events = [[q] for q in row["queries"]] if workload == "search_r1" else [v["queries"] for v in row["waves"]]
                events = [[self.query_index[q] for q in event] for event in events]
                prefix = config["prefix_events"][workload]
                assert len(events) > prefix
                programs.append({"id": str(row["program_id"]), "events": events,
                                 "prefix": sum(events[:prefix], []), "suffix": sum(events[prefix:], []),
                                 "first_return": events[prefix]})
            programs.sort(key=lambda p: digest([config["seed"], workload, p["id"]]))
            n = len(programs)
            bg = n // 5
            calibration = (n // 5) // 2 * 2
            if (n - bg - calibration) % 2:
                bg += 1
            self.splits[workload] = {
                "background": [p["id"] for p in programs[:bg]],
                "calibration": [p["id"] for p in programs[bg:bg+calibration]],
                "test": [p["id"] for p in programs[bg+calibration:]],
            }
            self.programs[workload] = {p["id"]: p for p in programs}

    def history(self, workload, left, right, interference):
        group = self.programs[workload]
        background = sum([sum(group[p]["events"], []) for p in self.splits[workload]["background"]], [])
        prefixes = [group[left]["prefix"], group[right]["prefix"]]
        interleaved = [qs[i] for i in range(max(map(len, prefixes))) for qs in prefixes if i < len(qs)]
        # Repeated background traffic is explicit and identical for both branches.
        offset = int(digest([workload, left, right])[:8], 16) % len(background)
        noise = [background[(offset+i) % len(background)] for i in range(interference)]
        return background + interleaved + noise

    def footprint(self, queries):
        value = np.zeros(len(self.payload), dtype=float)
        alpha = self.config["footprint_alpha"]
        for q in queries:
            value *= 1-alpha
            value[value < 1e-3] = 0
            value[self.probes[q]] += alpha
        maximum = value.max()
        return value / maximum if maximum else value

    def history_score(self, queries, policy):
        score = np.zeros(len(self.payload), dtype=float)
        if policy.startswith("window"):
            for q in queries[-int(policy[6:]):]:
                score[self.probes[q]] += 1
        elif policy == "lru":
            for index, q in enumerate(queries, 1):
                score[self.probes[q]] = index
        else:
            interval = int(policy[3:])
            for index, q in enumerate(queries, 1):
                score[self.probes[q]] += 1
                if interval and index % interval == 0:
                    score = np.floor(score / 2)
        return score

    def select(self, history, program, budget, previous=None):
        target = int(budget * GIB / 4 * self.config["payload_fill_fraction"])
        move_cap = int(self.config["migration_cap_gib"] * GIB / 4)
        selected = set()
        used, moved = [], []
        for ids in self.eligible:
            local = set()
            nbytes = newbytes = 0
            def add(ranked, cap):
                nonlocal nbytes, newbytes
                for i in ranked:
                    i = int(i)
                    if i in local:
                        continue
                    size = int(self.gpu_bytes[i])
                    new = size if previous is not None and i not in previous else 0
                    if nbytes + size <= cap and (previous is None or newbytes + new <= move_cap):
                        local.add(i); nbytes += size; newbytes += new
            hmax = max(float(history[ids].max()), 1.0)
            hs = np.log1p(history[ids]) / np.log1p(hmax)
            rank_h = sorted(ids, key=lambda i: (-history[i], -(previous is not None and int(i) in previous), int(i)))
            if program is None:
                add(rank_h, target)
            else:
                add(rank_h, int(target * self.config["lfu_core_fraction"]))
                pmax = float(program[ids].max())
                ps = np.log1p(program[ids]) / np.log1p(pmax) if pmax else np.zeros(len(ids))
                score = dict(zip(ids, self.config["history_weight"] * hs + self.config["program_weight"] * ps))
                rank = sorted(ids, key=lambda i: (-score[i], -history[i], -(previous is not None and int(i) in previous), int(i)))
                add(rank, target)
            selected.update(local); used.append(nbytes); moved.append(newbytes)
        return sorted(selected), {"gpu_bytes_by_shard": used, "added_gpu_bytes_by_shard": moved,
                                  "fill_attainment": sum(used)/(4*target), "target_per_shard": target}

    def metrics(self, queries, selected):
        demand = self.probes[queries]
        resident = np.zeros(len(self.payload), dtype=bool)
        resident[list(set(selected) | self.pinned)] = True
        hit = resident[demand]
        weights = self.payload[demand]
        missed = np.where(hit, 0, weights)
        shard_miss = np.stack([np.where(self.owner[demand] == s, missed, 0).sum(axis=1) for s in range(4)], axis=1)
        unpinned = ~np.isin(demand, list(self.pinned))
        return {
            "requests": len(queries), "list_hit": float(hit.mean()),
            "byte_hit": float(weights[hit].sum()/weights.sum()),
            "elastic_byte_hit": float(weights[hit & unpinned].sum()/weights[unpinned].sum()),
            "mean_cpu_scan_mib": float(missed.sum(axis=1).mean()/2**20),
            "p95_cpu_scan_mib": float(np.percentile(missed.sum(axis=1),95)/2**20),
            "mean_max_shard_cpu_scan_mib": float(shard_miss.max(axis=1).mean()/2**20),
        }

    def pairs(self, workload, split):
        ids = self.splits[workload][split]
        return list(zip(ids[::2], ids[1::2]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("experiment.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    exp = Experiment(config)
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "frozen_config.json", config)
    write_json(args.output / "splits.json", exp.splits)
    calibration = []
    chosen = {}
    for workload in exp.programs:
        for candidate in config["history_candidates"]:
            values = []
            for left, right in exp.pairs(workload, "calibration"):
                for k in config["interference_requests"]:
                    history = exp.history(workload,left,right,k)
                    score = exp.history_score(history,candidate)
                    for budget in config["budgets_gib"]:
                        selected,_ = exp.select(score,None,budget)
                        for pid in [left,right]:
                            values.append(exp.metrics(exp.programs[workload][pid]["suffix"],selected)["byte_hit"])
            calibration.append({"workload":workload,"candidate":candidate,"mean_byte_hit":float(np.mean(values))})
        eligible=[x for x in calibration if x["workload"]==workload]
        chosen[workload]=max(eligible,key=lambda x:x["mean_byte_hit"])["candidate"]
        print('calibrated',workload,chosen[workload],flush=True)
    write_csv(args.output/"calibration.csv",calibration)
    write_json(args.output/"chosen_history.json",chosen)
    rows=[]; episodes=[]; checks=[]
    for workload in exp.programs:
        for pair_index,(left,right) in enumerate(exp.pairs(workload,"test")):
            programs=exp.programs[workload]
            pf={pid:exp.footprint(programs[pid]["prefix"]) for pid in [left,right]}
            for k in config["interference_requests"]:
                sequence=exp.history(workload,left,right,k)
                hs=exp.history_score(sequence,chosen[workload])
                for budget in config["budgets_gib"]:
                    common,common_meta=exp.select(hs,None,budget)
                    state_digest=digest({"queries":sequence,"scores":hs.tolist(),"resident":common,"budget":budget})
                    neutral,neutral_meta=exp.select(hs,pf[left]+pf[right],budget,common)
                    target={pid:exp.select(hs,pf[pid],budget,common) for pid in [left,right]}
                    checks.append({"workload":workload,"pair_index":pair_index,"budget_gib":budget,"interference":k,
                                   "program_layouts_differ":target[left][0]!=target[right][0],"common_state_digest":state_digest})
                    for branch,pid in enumerate([left,right]):
                        other=right if pid==left else left
                        choices={"history":(common,common_meta),"session":(neutral,neutral_meta),
                                 "program":target[pid],"wrong_program":target[other]}
                        episode_id=f'{workload}-p{pair_index:03d}-b{branch}-g{budget}-k{k}'
                        episode={"episode_id":episode_id,"workload":workload,"pair_index":pair_index,"branch":branch,
                                 "program_id":pid,"other_program_id":other,"budget_gib":budget,"interference":k,
                                 "common_state_digest":state_digest,"common_resident":common,
                                 "prefix_queries":programs[pid]["prefix"],"future_queries":programs[pid]["suffix"],
                                 "first_return_queries":programs[pid]["first_return"],"layouts":{}}
                        for arm,(layout,meta) in choices.items():
                            metrics=exp.metrics(programs[pid]["suffix"],layout)
                            first=exp.metrics(programs[pid]["first_return"],layout)
                            added=set(layout)-set(common);removed=set(common)-set(layout)
                            row={"workload":workload,"pair_index":pair_index,"branch":branch,"program_id":pid,
                                 "budget_gib":budget,"interference":k,"arm":arm,"episode_id":episode_id,
                                 **metrics,"first_return_byte_hit":first["byte_hit"],
                                 "added_mib":float(exp.gpu_bytes[list(added)].sum()/2**20),
                                 "removed_mib":float(exp.gpu_bytes[list(removed)].sum()/2**20),
                                 "resident_gpu_mib":float(exp.gpu_bytes[layout].sum()/2**20),
                                 "fill_attainment":meta["fill_attainment"],"layout_digest":digest(layout),
                                 "common_state_digest":state_digest}
                            assert max(meta["gpu_bytes_by_shard"])<=meta["target_per_shard"]
                            assert row["added_mib"]<=config["migration_cap_gib"]*1024+1e-6
                            rows.append(row);episode["layouts"][arm]=layout
                        episodes.append(episode)
            print('test_pair',workload,pair_index,flush=True)
    write_csv(args.output/"episode_metrics.csv",rows)
    write_csv(args.output/"fork_checks.csv",checks)
    write_json(args.output/"episodes.json",episodes)
    live=[x for x in episodes if x["budget_gib"]==config["live"]["budget_gib"] and x["interference"]==config["live"]["interference_requests"] and x["pair_index"]<config["live"]["test_pairs_per_workload"]]
    write_json(args.output/"live_episodes.json",live)
    provenance={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [args.config,Path(__file__),exp.source/"workloads.json",exp.activation_path,exp.source/"embeddings.npz"]}
    gates={"split_disjoint":all(len(set(sum(s.values(),[])))==sum(map(len,s.values())) for s in exp.splits.values()),
           "five_pinned":len(exp.pinned)==5,"budget_and_migration_checked":True,
           "minimum_fill_98pct":min(x["fill_attainment"] for x in rows)>=.98,
           "nonempty_live":len(live)==2*config["live"]["test_pairs_per_workload"]*len(exp.programs)}
    write_json(args.output/"manifest.json",{"valid":all(gates.values()),"gates":gates,"hashes":provenance,
               "pinned_ids":sorted(exp.pinned),"pinned_gpu_bytes":int(exp.gpu_bytes[list(exp.pinned)].sum()),
               "episode_count":len(episodes),"live_episode_count":len(live),"rows":len(rows),
               "semantic_scope":config["scope"],"background_repetition":"cycles frozen background requests when K exceeds background length; target suffixes never included"})
    if not all(gates.values()):raise RuntimeError(gates)
    print('OFFLINE_COMPLETE',args.output,flush=True)


if __name__ == "__main__":
    main()
