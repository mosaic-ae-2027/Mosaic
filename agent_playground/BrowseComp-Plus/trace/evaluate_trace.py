#!/usr/bin/env python3
"""
evaluate_trace.py — Judge collected ``records.jsonl`` traces with an OpenAI
client (minimax-m2.5 via .env), computing BrowseComp-Plus accuracy.

This is the OpenAI-API analogue of scripts_evaluation/evaluate_run.py (which
uses a local vLLM Qwen3-32B judge). It reads the agent's final answer directly
from each trace record's last assistant turn, asks the judge whether it is
semantically equivalent to the ground-truth answer, and reports accuracy.

Usage:
    python trace/evaluate_trace.py \
        --records runs/e5_ivf/A_50/records.jsonl \
        --ground-truth data/browsecomp_plus_decrypted.jsonl \
        --num-threads 8
"""

from __future__ import annotations

import argparse
import json
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List

import openai
from tqdm import tqdm

try:
    from dotenv import load_dotenv

    load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env"))
except Exception:
    pass

# Grader template + parser are inlined (verbatim from
# scripts_evaluation/evaluate_run.py) to avoid importing that module, which
# pulls in vllm at import time.
GRADER_TEMPLATE = """
Judge whether the following [response] to [question] is correct or not based on the precise and unambiguous [correct_answer] below.

[question]: {question}

[response]: {response}

[correct_answer]: {correct_answer}

Your judgement must be in the format and criteria specified below:

extracted_final_answer: The final exact answer extracted from the [response].

[correct_answer]: Repeat the [correct_answer] given above.

reasoning: Explain why the extracted_final_answer is correct or incorrect based on [correct_answer], in the context of this [question]. You should judge whether the extracted_final_answer is semantically equivalent to [correct_answer], allowing the extracted_final_answer to be string variations of [correct_answer]. You should also allow the extracted_final_answer to be more precise or verbose than [correct_answer], as long as its additional details are correct. Do not comment on any background to the problem, do not attempt to solve the problem, do not argue for any answer different than [correct_answer], focus only on whether the answers are semantically equivalent.

correct: Answer 'yes' if extracted_final_answer matches the [correct_answer] given above, or is within a small margin of error for numerical problems. Answer 'no' otherwise, i.e. if there if there is any inconsistency, ambiguity, non-equivalency, or if the extracted answer is incorrect.


confidence: The extracted confidence score between 0|\\%| and 100|\\%| from [response]. Put 100 if there is no confidence score available.
""".strip()


def parse_judge_response(judge_response: str) -> dict:
    """Parse the judge's correct/confidence fields (subset of the repo parser)."""
    result = {
        "extracted_final_answer": None,
        "correct": None,
        "confidence": None,
        "parse_error": False,
    }
    if not judge_response:
        result["parse_error"] = True
        return result

    for pat in (
        r"\*\*extracted_final_answer:\*\*\s*(.*?)(?=\n|$)",
        r"\*\*extracted_final_answer\*\*:\s*(.*?)(?=\n|$)",
        r"extracted_final_answer:\s*(.*?)(?=\n|$)",
    ):
        m = re.search(pat, judge_response, re.IGNORECASE | re.DOTALL)
        if m:
            result["extracted_final_answer"] = m.group(1).strip()
            break

    for pat in (
        r"\*\*correct:\*\*\s*(yes|no)",
        r"\*\*correct\*\*:\s*(yes|no)",
        r"correct:\s*(yes|no)",
    ):
        m = re.search(pat, judge_response, re.IGNORECASE)
        if m:
            result["correct"] = m.group(1).lower() == "yes"
            break

    for pat in (
        r"\*\*confidence:\*\*\s*(\d+(?:\.\d+)?)",
        r"\*\*confidence\*\*:\s*(\d+(?:\.\d+)?)",
        r"confidence:\s*(\d+(?:\.\d+)?)",
    ):
        m = re.search(pat, judge_response, re.IGNORECASE)
        if m:
            result["confidence"] = min(float(m.group(1)), 100)
            break

    if result["correct"] is None:
        result["parse_error"] = True
    return result


def load_ground_truth(jsonl_path: Path) -> Dict[str, Dict[str, str]]:
    gt: Dict[str, Dict[str, str]] = {}
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            gt[str(obj["query_id"])] = {
                "question": obj["query"],
                "answer": obj["answer"],
            }
    return gt


def final_answer_from_record(rec: Dict[str, Any]) -> str:
    """The agent's final answer = last turn's llm_output that has no search."""
    # Prefer the record-level answer field captured at collection time.
    ans = rec.get("answer") or ""
    if ans:
        return ans
    # Fallback: last turn without a search call.
    for turn in reversed(rec.get("trace_turns", [])):
        if not turn.get("searches"):
            return turn.get("llm_output", "") or ""
    return ""


def judge_one(
    client: openai.OpenAI, model: str, question: str, response: str, answer: str
) -> Dict[str, Any]:
    prompt = GRADER_TEMPLATE.format(
        question=question, response=response, correct_answer=answer
    )
    try:
        r = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=8192,  # headroom so a reasoning judge doesn't starve on CoT
        )
        text = r.choices[0].message.content or ""
    except Exception as e:
        return {"correct": None, "parse_error": True, "error": str(e)[:200]}
    return parse_judge_response(text)


def main():
    ap = argparse.ArgumentParser(description="Judge trace records with an OpenAI judge.")
    ap.add_argument("--records", required=True, help="records.jsonl to evaluate.")
    ap.add_argument("--ground-truth", default="data/browsecomp_plus_decrypted.jsonl")
    ap.add_argument("--model", default=os.getenv("TRACE_JUDGE_MODEL")
                    or os.getenv("TRACE_LLM_MODEL", "minimax-m2.5"),
                    help="Judge model (default: TRACE_JUDGE_MODEL / TRACE_LLM_MODEL env).")
    ap.add_argument("--base-url", default=os.getenv("OPENAI_BASE_URL"))
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--num-threads", type=int, default=8)
    ap.add_argument("--output", default=None,
                    help="Summary JSON path (default: <records dir>/eval_summary.json).")
    args = ap.parse_args()

    records_path = Path(args.records)
    recs = [json.loads(l) for l in records_path.open() if l.strip()]
    gt = load_ground_truth(Path(args.ground_truth))
    print(f"Loaded {len(recs)} records, {len(gt)} ground-truth answers.")

    api_key = args.api_key or os.getenv("OPENAI_API_KEY") or "EMPTY"
    client_kwargs: Dict[str, Any] = {"api_key": api_key}
    if args.base_url:
        client_kwargs["base_url"] = args.base_url
    client = openai.OpenAI(**client_kwargs)

    results: List[Dict[str, Any]] = []
    lock = threading.Lock()

    def work(rec):
        qid = str(rec.get("question_id"))
        g = gt.get(qid)
        response = final_answer_from_record(rec)
        completed = bool(response)
        if g is None:
            return {"query_id": qid, "skipped": "no ground truth"}
        if not completed:
            jr = {"correct": False, "parse_error": True, "error": "empty/no answer"}
        else:
            jr = judge_one(client, args.model, g["question"], response, g["answer"])
        return {
            "query_id": qid,
            "question": g["question"],
            "predicted": (jr.get("extracted_final_answer") or response)[:300],
            "correct_answer": g["answer"],
            "judge_correct": bool(jr.get("correct")),
            "confidence": jr.get("confidence"),
            "completed": completed,
            "num_searches": rec.get("num_searches"),
            "parse_error": jr.get("parse_error", False),
        }

    with ThreadPoolExecutor(max_workers=args.num_threads) as ex, tqdm(
        total=len(recs), desc="Judging"
    ) as pbar:
        futs = [ex.submit(work, r) for r in recs]
        for fut in as_completed(futs):
            res = fut.result()
            with lock:
                if "skipped" not in res:
                    results.append(res)
            pbar.update(1)

    total = len(results)
    correct = sum(1 for r in results if r["judge_correct"])
    completed = sum(1 for r in results if r["completed"])
    acc = round(100.0 * correct / total, 2) if total else 0.0
    avg_searches = round(
        sum(r.get("num_searches") or 0 for r in results) / total, 2
    ) if total else 0.0

    summary = {
        "records": str(records_path),
        "judge_model": args.model,
        "num_evaluated": total,
        "num_completed": completed,
        "completion_rate_pct": round(100.0 * completed / total, 2) if total else 0.0,
        "num_correct": correct,
        "accuracy_pct": acc,
        "avg_searches": avg_searches,
        "per_query": sorted(results, key=lambda r: r["query_id"]),
    }

    out = Path(args.output) if args.output else records_path.parent / "eval_summary.json"
    with out.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\n=== {records_path.parent.name} ===")
    print(f"Evaluated:       {total}")
    print(f"Completed:       {completed} ({summary['completion_rate_pct']}%)")
    print(f"Correct:         {correct}")
    print(f"Accuracy:        {acc}%")
    print(f"Avg searches:    {avg_searches}")
    print(f"Summary -> {out}")


if __name__ == "__main__":
    main()
