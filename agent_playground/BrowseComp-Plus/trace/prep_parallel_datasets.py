#!/usr/bin/env python3
"""
prep_parallel_datasets.py — Convert parallel-decomposable QA benchmarks into the
BrowseComp-Plus collection format:
  * <out>/queries.tsv                (query_id<TAB>question)  -> collector input
  * <out>/ground_truth.jsonl         ({query_id, query, answer}) -> evaluator input

Supports:
  * hotpotqa_comparison  — HotpotQA validation, type=='comparison' subset
  * fanoutqa             — FanOutQA dev (fan-out questions)

Usage:
  python trace/prep_parallel_datasets.py --dataset hotpotqa_comparison \
      --n 60 --seed 2026 --out data/parallel/hotpot_comp
  python trace/prep_parallel_datasets.py --dataset fanoutqa \
      --fanout-json data/fanoutqa/fanout-final-dev.json \
      --n 60 --seed 2026 --out data/parallel/fanoutqa
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path


def prep_hotpot(n: int, seed: int):
    from datasets import load_dataset

    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
    comp = [r for r in ds if r["type"] == "comparison"]
    random.Random(seed).shuffle(comp)
    comp = comp[:n]
    rows = []
    for r in comp:
        rows.append(
            {
                "query_id": str(r["id"]),
                "query": r["question"].strip(),
                "answer": str(r["answer"]).strip(),
            }
        )
    return rows


def _fanout_answer_to_str(ans) -> str:
    """FanOutQA answers are dict/list of per-entity facts; render compactly."""
    if isinstance(ans, dict):
        return "; ".join(f"{k}: {v}" for k, v in ans.items())
    if isinstance(ans, list):
        return "; ".join(str(x) for x in ans)
    return str(ans)


def prep_fanout(path: str, n: int, seed: int):
    data = json.load(open(path))
    random.Random(seed).shuffle(data)
    data = data[:n]
    rows = []
    for r in data:
        rows.append(
            {
                "query_id": str(r["id"]),
                "query": r["question"].strip(),
                "answer": _fanout_answer_to_str(r.get("answer")),
                "num_subquestions": len(r.get("decomposition", []) or []),
            }
        )
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True,
                    choices=["hotpotqa_comparison", "fanoutqa"])
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--fanout-json", default="data/fanoutqa/fanout-final-dev.json")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if args.dataset == "hotpotqa_comparison":
        rows = prep_hotpot(args.n, args.seed)
    else:
        rows = prep_fanout(args.fanout_json, args.n, args.seed)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tsv = out / "queries.tsv"
    gt = out / "ground_truth.jsonl"
    with tsv.open("w", encoding="utf-8") as ft, gt.open("w", encoding="utf-8") as fg:
        for r in rows:
            q = r["query"].replace("\t", " ").replace("\n", " ")
            ft.write(f"{r['query_id']}\t{q}\n")
            fg.write(json.dumps(r, ensure_ascii=False) + "\n")

    avg_sub = (
        sum(r.get("num_subquestions", 0) for r in rows) / len(rows) if rows else 0
    )
    print(f"Wrote {len(rows)} questions -> {tsv} and {gt}")
    if args.dataset == "fanoutqa":
        print(f"avg sub-questions per fan-out question: {avg_sub:.1f}")


if __name__ == "__main__":
    main()
