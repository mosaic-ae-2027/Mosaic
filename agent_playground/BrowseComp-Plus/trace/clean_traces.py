#!/usr/bin/env python3
"""
clean_traces.py — Clean/normalize collected records.jsonl trace files.

Based on diagnose_traces.py findings, the data is structurally sound; the only
real artifacts are (a) occasional consecutive exact-duplicate search queries
(model retrying the identical query in back-to-back turns) and (b) a few
degenerate sessions that loop without converging. This tool is conservative:

  DROP (hard errors, record removed):
    - non-JSON lines
    - records missing any required top-level field
    - duplicate question_id (keep first occurrence)
    - records with zero search turns AND empty answer (no signal at all)

  NORMALIZE (record kept, fixed in place):
    - collapse consecutive exact-duplicate search queries that are ALONE in
      their turn (wave size 1) into a single search turn (default on;
      --keep-dups to disable). Never touches multi-query parallel waves.
    - recompute num_searches to match actual search calls after collapsing.

  FLAG (record kept, annotated with `quality_flags`):
    - "incomplete"            : no final answer (hit iteration cap / stopped)
    - "trailing_stuck"        : last 3 searches identical (loop at the end)
    - "low_query_diversity"   : >=5 searches with <40% unique
    - "had_consecutive_dups"  : had adjacent identical queries (pre-collapse)
    - "semantic_loop"         : >=15 searches dominated (>=60%) by one content
                                token — model rephrases the same sub-goal (catches
                                high-lexical-diversity loops)
    - "redundant_retrieval"   : same retrieval-result block returned >=3 times

Writes <dir>/records.clean.jsonl next to each input (or --in-place to overwrite
after backing up to records.raw.jsonl), plus a clean_report.json.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from collections import Counter

REQUIRED_TOP = ["question_id", "session_id", "question", "trace_turns", "llm_usage"]


def clean_record(r: dict, collapse_dups: bool) -> tuple[dict, list, int]:
    """Return (cleaned_record, quality_flags, num_collapsed)."""
    flags = []
    collapsed = 0

    turns = r.get("trace_turns", [])
    # Collapse consecutive size-1 search turns whose query == previous search query.
    if collapse_dups:
        new_turns = []
        prev_q = None
        for t in turns:
            ss = t.get("searches") or []
            if len(ss) == 1:
                q = (ss[0].get("query") or "").strip()
                if q and q == prev_q:
                    collapsed += 1
                    continue  # drop this redundant duplicate search turn
                prev_q = q
            elif len(ss) > 1:
                prev_q = None  # a parallel wave resets the adjacency chain
            new_turns.append(t)
        turns = new_turns
        r["trace_turns"] = turns

    # Recompute num_searches
    actual = sum(len(t.get("searches") or []) for t in turns)
    r["num_searches"] = actual

    # Flags
    q = [s["query"].strip() for t in turns for s in (t.get("searches") or []) if s.get("query")]
    if not (r.get("answer") and str(r["answer"]).strip()):
        flags.append("incomplete")
    if collapsed > 0:
        flags.append("had_consecutive_dups")
    if len(q) >= 3 and len(set(q[-3:])) == 1:
        flags.append("trailing_stuck")
    if len(q) >= 5 and len(set(q)) / len(q) < 0.4:
        flags.append("low_query_diversity")

    # semantic_loop: many searches but content dominated by one token (the model
    # keeps rephrasing the same sub-goal). Catches high-lexical-diversity loops
    # that low_query_diversity misses.
    if len(q) >= 15:
        import re as _re
        _stop = {"the", "a", "an", "of", "to", "in", "for", "and", "or", "on", "at",
                 "by", "with", "what", "who", "are", "is", "were", "was", "each",
                 "list", "complete", "name", "names", "their", "which"}
        toks = Counter()
        for qq in q:
            for w in set(w.lower() for w in _re.findall(r"[a-z0-9]+", qq) if len(w) > 2):
                if w not in _stop:
                    toks[w] += 1
        if toks and toks.most_common(1)[0][1] / len(q) >= 0.6:
            flags.append("semantic_loop")

    # redundant_retrieval: same retrieval_result block returned >=3 times (model
    # re-fetching identical documents across turns).
    rr = Counter(
        s.get("retrieval_result", "").strip()
        for t in turns for s in (t.get("searches") or [])
        if s.get("retrieval_result") and len(s["retrieval_result"]) > 30
    )
    if rr and rr.most_common(1)[0][1] >= 3:
        flags.append("redundant_retrieval")

    if flags:
        r["quality_flags"] = flags
    return r, flags, collapsed


def process_file(path: Path, collapse_dups: bool, in_place: bool, drop_dead_loops: bool,
                 drop_capped_incomplete: bool, max_iter: int) -> dict:
    stats = Counter()
    seen = set()
    out_records = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                stats["dropped_blank"] += 1
                continue
            try:
                r = json.loads(line)
            except Exception:
                stats["dropped_non_json"] += 1
                continue
            if any(k not in r for k in REQUIRED_TOP):
                stats["dropped_missing_field"] += 1
                continue
            qid = str(r.get("question_id"))
            if qid in seen:
                stats["dropped_duplicate_qid"] += 1
                continue
            seen.add(qid)
            turns = r.get("trace_turns", [])
            has_search = any((t.get("searches") for t in turns))
            if not has_search and not (r.get("answer") and str(r["answer"]).strip()):
                stats["dropped_empty"] += 1
                continue

            r, flags, collapsed = clean_record(r, collapse_dups)
            # DROP confirmed dead-loops: semantic_loop AND incomplete (the model
            # looped on one sub-goal and never converged — always unanswered).
            if drop_dead_loops and {"semantic_loop", "incomplete"} <= set(flags):
                stats["dropped_dead_loop"] += 1
                continue
            # DROP capped runs: reached the iteration cap. Naturally-converged
            # traces stop before the cap; hitting it means the loop was truncated
            # (even if the final turn's text was recorded as an "answer", it is a
            # forced cutoff, not a real convergence).
            if drop_capped_incomplete and len(r.get("trace_turns", [])) >= max_iter:
                stats["dropped_capped_incomplete"] += 1
                continue
            stats["kept"] += 1
            stats["collapsed_dup_searches"] += collapsed
            for fl in flags:
                stats[f"flag:{fl}"] += 1
            out_records.append(r)

    out_path = path.with_name("records.clean.jsonl")
    if in_place:
        raw = path.with_name("records.raw.jsonl")
        if not raw.exists():
            shutil.copy2(path, raw)
        out_path = path
    with out_path.open("w", encoding="utf-8") as f:
        for r in out_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    return {"file": str(path), "out": str(out_path), "stats": dict(stats)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="*", help="records.jsonl files (default: all under runs/)")
    ap.add_argument("--keep-dups", action="store_true",
                    help="Do NOT collapse consecutive duplicate search queries.")
    ap.add_argument("--in-place", action="store_true",
                    help="Overwrite input (backs up original to records.raw.jsonl).")
    ap.add_argument("--drop-dead-loops", action="store_true",
                    help="Remove records flagged both semantic_loop AND incomplete "
                         "(confirmed dead-loops: looped on one sub-goal, never answered).")
    ap.add_argument("--drop-capped-incomplete", action="store_true",
                    help="Remove records that reached --max-iter turns (truncated by "
                         "the iteration cap, not naturally converged).")
    ap.add_argument("--max-iter", type=int, default=60,
                    help="Iteration cap used during collection (for --drop-capped-incomplete).")
    args = ap.parse_args()

    files = [Path(p) for p in args.paths] if args.paths else sorted(Path("runs").rglob("records.jsonl"))
    agg = Counter()
    report = []
    print(f"{'file':50} {'kept':>5} {'collapsed':>9} {'flags'}")
    print("-" * 100)
    for fp in files:
        res = process_file(fp, collapse_dups=not args.keep_dups, in_place=args.in_place,
                           drop_dead_loops=args.drop_dead_loops,
                           drop_capped_incomplete=args.drop_capped_incomplete,
                           max_iter=args.max_iter)
        report.append(res)
        s = res["stats"]
        for k, v in s.items():
            agg[k] += v
        flags = ", ".join(f"{k[5:]}={v}" for k, v in sorted(s.items()) if k.startswith("flag:"))
        drops = sum(v for k, v in s.items() if k.startswith("dropped"))
        rel = str(fp).replace("runs/", "")
        print(f"{rel:50} {s.get('kept',0):>5} {s.get('collapsed_dup_searches',0):>9}  {flags}{'  DROPS='+str(drops) if drops else ''}")

    Path("runs/clean_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print("\n=== AGGREGATE ===")
    for k, v in sorted(agg.items(), key=lambda x: -x[1]):
        print(f"  {k:32} {v}")
    print("\nReport -> runs/clean_report.json")


if __name__ == "__main__":
    main()
