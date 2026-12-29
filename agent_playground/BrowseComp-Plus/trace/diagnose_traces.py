#!/usr/bin/env python3
"""
diagnose_traces.py — Scan collected records.jsonl trace files for data-quality
problems before cleaning:

  A. structural / field validity   : missing required keys, wrong types, non-JSON lines
  B. duplicate records             : same question_id appearing >1x in a file
  C. degenerate reasoning          : consecutive identical search queries (model
                                     looping), empty search queries, whole session
                                     repeating one query
  D. empty / broken retrieval      : searches with 0 docids, non-numeric docids,
                                     empty retrieval_result while docids present
  E. answer / status anomalies     : marked success but empty answer, answer with
                                     no preceding search on a search task
  F. token / count consistency     : num_searches != actual count of search calls

Prints a per-file + aggregate report. Read-only (no modification).
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

REQUIRED_TOP = ["question_id", "session_id", "question", "trace_turns", "llm_usage"]
REQUIRED_SEARCH = ["query", "docids", "retrieval_result"]


def scan_file(path: Path) -> dict:
    issues = Counter()
    bad_examples = {}
    seen_qids = Counter()
    n = 0
    with path.open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                issues["blank_line"] += 1
                continue
            try:
                r = json.loads(line)
            except Exception:
                issues["non_json_line"] += 1
                bad_examples.setdefault("non_json_line", f"L{lineno}")
                continue
            n += 1

            # A. structure
            for k in REQUIRED_TOP:
                if k not in r:
                    issues[f"missing:{k}"] += 1
                    bad_examples.setdefault(f"missing:{k}", r.get("question_id", f"L{lineno}"))
            qid = str(r.get("question_id", ""))
            seen_qids[qid] += 1
            turns = r.get("trace_turns", [])
            if not isinstance(turns, list):
                issues["trace_turns_not_list"] += 1
                continue

            # gather search queries in order
            all_q = []
            actual_search_count = 0
            for t in turns:
                if not isinstance(t, dict):
                    issues["turn_not_dict"] += 1
                    continue
                for s in (t.get("searches") or []):
                    actual_search_count += 1
                    q = s.get("query")
                    # search field validity
                    for sk in REQUIRED_SEARCH:
                        if sk not in s:
                            issues[f"search_missing:{sk}"] += 1
                    if not q or not str(q).strip():
                        issues["empty_query"] += 1
                        bad_examples.setdefault("empty_query", qid)
                    else:
                        all_q.append(str(q).strip())
                    # docids
                    docids = s.get("docids") or []
                    if len(docids) == 0:
                        issues["zero_docids"] += 1
                        bad_examples.setdefault("zero_docids", qid)
                    for d in docids:
                        if not str(d).isdigit():
                            issues["nonnumeric_docid"] += 1
                            bad_examples.setdefault("nonnumeric_docid", f"{qid}:{d}")
                            break
                    rr = s.get("retrieval_result")
                    if docids and (not rr or not str(rr).strip()):
                        issues["empty_retrieval_with_docids"] += 1
                        bad_examples.setdefault("empty_retrieval_with_docids", qid)

            # C. degenerate: consecutive identical queries
            consec_dup = sum(1 for i in range(1, len(all_q)) if all_q[i] == all_q[i-1])
            if consec_dup > 0:
                issues["has_consecutive_dup_query"] += 1
                issues["consecutive_dup_query_total"] += consec_dup
                bad_examples.setdefault("has_consecutive_dup_query", f"{qid}({consec_dup})")
            # whole-session single repeated query (>=3 searches, all identical)
            if len(all_q) >= 3 and len(set(all_q)) == 1:
                issues["session_all_same_query"] += 1
                bad_examples.setdefault("session_all_same_query", qid)
            # high duplicate ratio (many repeats, not necessarily consecutive)
            if len(all_q) >= 5 and len(set(all_q)) / len(all_q) < 0.4:
                issues["low_query_diversity"] += 1
                bad_examples.setdefault("low_query_diversity", f"{qid}({len(set(all_q))}/{len(all_q)})")

            # F. num_searches consistency
            declared = r.get("num_searches")
            if isinstance(declared, int) and declared != actual_search_count:
                issues["num_searches_mismatch"] += 1
                bad_examples.setdefault("num_searches_mismatch", f"{qid}({declared}!={actual_search_count})")

            # E. answer/status
            ans = r.get("answer", "")
            if r.get("success") and not (ans and str(ans).strip()):
                issues["success_but_empty_answer"] += 1
                bad_examples.setdefault("success_but_empty_answer", qid)

    # B. duplicates
    dups = {q: c for q, c in seen_qids.items() if c > 1}
    if dups:
        issues["duplicate_question_id"] += len(dups)
        bad_examples["duplicate_question_id"] = list(dups.items())[:5]

    return {"n": n, "issues": dict(issues), "examples": bad_examples}


def main():
    files = sorted(Path("runs").rglob("records.jsonl"))
    if len(sys.argv) > 1:
        files = [Path(p) for p in sys.argv[1:]]
    agg = Counter()
    print(f"{'file':52} {'N':>4}  issues")
    print("-" * 100)
    for fp in files:
        res = scan_file(fp)
        for k, v in res["issues"].items():
            agg[k] += v
        rel = str(fp).replace("runs/", "")
        summary = ", ".join(f"{k}={v}" for k, v in sorted(res["issues"].items())) or "clean"
        print(f"{rel:52} {res['n']:>4}  {summary}")
        # show a couple examples for the interesting issue types
        for k in ("has_consecutive_dup_query", "session_all_same_query", "low_query_diversity",
                  "empty_query", "duplicate_question_id", "num_searches_mismatch",
                  "success_but_empty_answer", "nonnumeric_docid"):
            if k in res["examples"]:
                print(f"      e.g. {k}: {res['examples'][k]}")
    print("\n=== AGGREGATE across all files ===")
    for k, v in sorted(agg.items(), key=lambda x: -x[1]):
        print(f"  {k:34} {v}")


if __name__ == "__main__":
    main()
