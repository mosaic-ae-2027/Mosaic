#!/usr/bin/env python3
"""Build a 500-question FanOutQA set: dev full (evaluable) + test sample (no answers).

Outputs into --out:
  queries.tsv          all 500 (id<TAB>question), dev first then test sample
  ground_truth.jsonl   dev-only rows with answers (for evaluation)
  split_map.json       {query_id: "dev"|"test"} so we know which are evaluable
"""
import argparse, json, random
from pathlib import Path


def answer_to_str(ans):
    if isinstance(ans, dict):
        return "; ".join(f"{k}: {v}" for k, v in ans.items())
    if isinstance(ans, list):
        return "; ".join(str(x) for x in ans)
    return str(ans)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", default="data/fanoutqa/fanout-final-dev.json")
    ap.add_argument("--test", default="/tmp/fanout_test.json")
    ap.add_argument("--total", type=int, default=500)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    dev = json.load(open(args.dev))
    test = json.load(open(args.test))
    # dev with answers only
    dev = [d for d in dev if d.get("answer")]
    need_test = max(0, args.total - len(dev))
    rng = random.Random(args.seed)
    rng.shuffle(test)
    test_sample = test[:need_test]

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    tsv = out / "queries.tsv"
    gt = out / "ground_truth.jsonl"
    smap = out / "split_map.json"

    split = {}
    with tsv.open("w", encoding="utf-8") as ft, gt.open("w", encoding="utf-8") as fg:
        for d in dev:
            qid = str(d["id"]); q = d["question"].strip().replace("\t"," ").replace("\n"," ")
            ft.write(f"{qid}\t{q}\n")
            fg.write(json.dumps({"query_id": qid, "query": d["question"].strip(),
                                 "answer": answer_to_str(d["answer"]),
                                 "num_subquestions": len(d.get("decomposition") or [])},
                                ensure_ascii=False) + "\n")
            split[qid] = "dev"
        for d in test_sample:
            qid = str(d["id"]); q = d["question"].strip().replace("\t"," ").replace("\n"," ")
            ft.write(f"{qid}\t{q}\n")
            split[qid] = "test"

    json.dump(split, smap.open("w"), indent=2)
    print(f"dev(evaluable)={len(dev)}  test(sample)={len(test_sample)}  total={len(dev)+len(test_sample)}")
    print(f"-> {tsv}\n-> {gt} (dev only)\n-> {smap}")


if __name__ == "__main__":
    main()
