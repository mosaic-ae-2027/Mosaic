#!/usr/bin/env python3
"""Convert the trace-faithful replay output into Search-R1's log format
(records.jsonl + summary.json) so replay_perf_table.py / plot_results.py work
unchanged. Reuses Search-R1's OWN metric functions (copied verbatim from
scripts/inference_test/run.py) for byte-identical summary semantics."""
import json, math, sys, heapq
from pathlib import Path

# ---- verbatim from Search-R1 run.py (_quantile, _compute_phase_metrics, _detect_steady_state_auto) ----
def _quantile(values_sorted, q):
    if not values_sorted: return None
    if len(values_sorted)==1: return float(values_sorted[0])
    q=min(1.0,max(0.0,float(q))); pos=(len(values_sorted)-1)*q
    lo=int(math.floor(pos)); hi=int(math.ceil(pos))
    if lo==hi: return float(values_sorted[lo])
    w=pos-lo; return float(values_sorted[lo]*(1.0-w)+values_sorted[hi]*w)

def _compute_phase_metrics(records, start_idx, end_idx):
    if start_idx>=end_idx: return {"count":0}
    phase=records[start_idx:end_idx]; count=len(phase)
    lats=sorted(float(r.get("latency_ms") or 0.0) for r in phase if r.get("success") or r.get("latency_ms"))
    avg_lat=(sum(lats)/len(lats)) if lats else None
    first=float(phase[0].get("arrival_offset_s") or 0.0); last=float(phase[-1].get("arrival_offset_s") or 0.0)
    span_s=(last-first)+((avg_lat/1000.0) if avg_lat else 0.0)
    throughput_rps=(count/span_s) if span_s>0 else None
    pt=ct=0
    for r in phase:
        u=r.get("llm_usage")
        if not isinstance(u,dict): continue
        _pt=u.get("prompt_tokens"); _ct=u.get("cached_tokens")
        if isinstance(_pt,(int,float)) and not isinstance(_pt,bool): pt+=int(_pt)
        if isinstance(_ct,(int,float)) and not isinstance(_ct,bool): ct+=int(_ct)
    return {"count":count,"throughput_rps":throughput_rps,
            "latency_ms":{"avg":float(avg_lat) if avg_lat is not None else None,
                "p50":_quantile(lats,0.50),"p90":_quantile(lats,0.90),"p99":_quantile(lats,0.99)},
            "prefix_cache":{"prompt_tokens_total":pt,"cached_tokens_total":ct,
                "hit_rate":(float(ct)/float(pt)) if pt>0 else None}}

def _detect_steady_state_auto(records, window_size=5, hit_threshold=0.5):
    hr=[]
    for r in records:
        u=r.get("llm_usage")
        if not isinstance(u,dict): hr.append(0.0); continue
        _pt=u.get("prompt_tokens"); _ct=u.get("cached_tokens")
        try:
            pt=int(_pt) if _pt is not None and not isinstance(_pt,bool) else 0
            ct=int(_ct) if _ct is not None and not isinstance(_ct,bool) else 0
        except (ValueError,TypeError): pt,ct=0,0
        hr.append((ct/pt) if pt>0 else 0.0)
    n=len(hr)
    if n<window_size: return None
    for i in range(n-window_size+1):
        if sum(hr[i:i+window_size])/window_size>=hit_threshold:
            return int(records[i].get("request_index",i))
    return None
# ---------------------------------------------------------------------------------------------------

REPLAY=sys.argv[1]; TRACE=sys.argv[2]; OUTDIR=Path(sys.argv[3]); CONC=int(sys.argv[4])
OUTDIR.mkdir(parents=True, exist_ok=True)
d=json.load(open(REPLAY)); ps=d["per_session"]; S=d["summary"]
tt=Path(TRACE).read_text().strip()
trace={r["question_id"]:r for r in (json.loads(tt) if tt[0]=="[" else [json.loads(l) for l in tt.splitlines() if l.strip()])}

# Reconstruct closed-loop arrival offsets: CONC workers pull sessions in completion order.
workers=[0.0]*CONC; heapq.heapify(workers:=[0.0]*CONC)
recs=[]
for i,m in enumerate(ps):
    t0=heapq.heappop(workers); heapq.heappush(workers, t0+m["e2e_ms"]/1000.0)
    tr=trace.get(str(m["qid"]),{})
    ct=m.get("cached_tokens",0); pt=m.get("prompt_tokens",0)
    rec={
        "question_id":str(m["qid"]),"question":tr.get("question",""),
        "ground_truth":tr.get("ground_truth") or "",
        "is_replay":True,"request_index":i,"arrival_offset_s":round(t0,4),
        "timestamp":0.0,"llm_engine":"sglang","session_id":m.get("session_id") or f"sf_{m['qid']}",
        "llm_backend_session_id":None,
        "latency_ms":float(m["e2e_ms"]),
        "success":(m["error"] is None),
        "answer":tr.get("answer",""),
        "error":(m["error"] or ""),
        "num_searches":tr.get("num_searches",0),
        "llm_time_ms":float(m["llm_ms"]),"retrieval_time_ms":float(m["retr_ms"]),
        "llm_usage":{"prompt_tokens":pt,"cached_tokens":ct,
                     "prefix_cache_hit_rate":(ct/pt if pt else 0.0)},
        "failure_reason":("context_overflow" if m["error"] and "longer than the model" in m["error"] else None),
        "is_correct":None,
    }
    recs.append(rec)

with open(OUTDIR/"records.jsonl","w") as f:
    for r in recs: f.write(json.dumps(r,ensure_ascii=False)+"\n")

sorted_records=recs  # already request_index order
total=len(recs); succ=sum(1 for r in recs if r["success"])
lat=sorted(r["latency_ms"] for r in recs if r["success"] or r["latency_ms"])
elapsed=S["wall_s"]
ptT=sum(r["llm_usage"]["prompt_tokens"] for r in recs); ctT=sum(r["llm_usage"]["cached_tokens"] for r in recs)
cold_ratio=0.2; cold_end=int(total*cold_ratio)
cold=_compute_phase_metrics(sorted_records,0,cold_end); steady=_compute_phase_metrics(sorted_records,cold_end,total)
auto=_detect_steady_state_auto(sorted_records); auto_idx=auto if auto is not None else total
a_cold=_compute_phase_metrics(sorted_records,0,auto_idx) if auto_idx>0 else None
a_steady=_compute_phase_metrics(sorted_records,auto_idx,total) if auto_idx<total else None
summary={
    "count":total,"success":succ,"success_rate":(succ/total if total else None),
    "accuracy":None,"correct_answers":0,"accuracy_count":0,
    "elapsed_s":float(elapsed),
    "throughput_rps":(total/elapsed if elapsed>0 else None),
    "latency_ms":{"avg":(sum(lat)/len(lat) if lat else None),
        "p50":_quantile(lat,0.50),"p90":_quantile(lat,0.90),"p99":_quantile(lat,0.99),
        "min":(lat[0] if lat else None),"max":(lat[-1] if lat else None)},
    "llm_usage":{"prompt_tokens_total":ptT,"cached_tokens_total":ctT,
        "global_prefix_cache_hit_rate":(ctT/ptT if ptT else None)},
    "phase_analysis":{"cold_start_ratio":cold_ratio,
        "window_based":{"cold_start":cold,"steady_state":steady,"boundary_request_index":cold_end},
        "auto_detected":{"cold_start":a_cold,"steady_state":a_steady,"transition_request_index":auto,
            "detection_window_size":5,"detection_hit_threshold":0.5}},
    "config":{"dataset":"browsecomp_fanout_DR_it40_dl08","replay_records":TRACE,
        "llm_engine":"sglang","llm_model":"/opt/mosaic-ae/Qwen3-4B/","no_thinking":True,
        "retrieval_url":"http://localhost:8001 (cpu_faiss_80GB)","rps":-1.0,
        "concurrency":CONC,"max_iterations":40,"top_k":5,"max_tokens":4096,
        "note":"trace-faithful teacher-forced replay; rps=-1 closed-loop burst; arrival_offset_s reconstructed"},
    "artifacts":{"records_jsonl":str(OUTDIR/"records.jsonl"),"summary_json":str(OUTDIR/"summary.json")},
}
json.dump(summary, open(OUTDIR/"summary.json","w"), ensure_ascii=False, indent=2)
print("wrote", OUTDIR/"records.jsonl", "and summary.json")
print(f"count={total} throughput_rps={summary['throughput_rps']:.6f} "
      f"steady_rps={steady.get('throughput_rps')} lat_p50={summary['latency_ms']['p50']:.0f} "
      f"cache={summary['llm_usage']['global_prefix_cache_hit_rate']:.3f}")
