#!/usr/bin/env python3
"""Trace-faithful agent replay for BrowseComp-Plus.

Measures REAL latency of naive SGL Qwen3-4B (/v1/chat/completions) + live 80GB CPU
Faiss (/retrieve) while teacher-forcing the conversation from a collected trace so
the LLM input AND output stay consistent with the trace. On any Faiss text mismatch
the trace is ground truth (context is always built from the trace, never live Faiss).

Per turn: rebuild the exact growing context (system=FANOUT, user=QUERY_TEMPLATE_PARALLEL,
recorded assistant tool_calls, dedup tool payloads), send to Qwen forcing decode length
= recorded completion_tokens (ignore_eos), and fire the wave's queries at live Faiss.
Reports P50/P90/P99/avg session latency + throughput."""
from __future__ import annotations
import argparse, asyncio, json, os, re, time, statistics as st, uuid
from contextlib import nullcontext
from pathlib import Path
import aiohttp

FANOUT_SYSTEM_PROMPT=ANSWER_DEADLINE_MSG=None; format_query=None

# ---- Search-R1 log-format helpers (verbatim from scripts/inference_test/run.py) ----
def _quantile(vs,q):
    if not vs: return None
    if len(vs)==1: return float(vs[0])
    q=min(1.0,max(0.0,float(q))); pos=(len(vs)-1)*q; lo=int(__import__("math").floor(pos)); hi=int(__import__("math").ceil(pos))
    if lo==hi: return float(vs[lo])
    w=pos-lo; return float(vs[lo]*(1.0-w)+vs[hi]*w)
def _phase_metrics(records,a,b):
    if a>=b: return {"count":0}
    ph=records[a:b]; c=len(ph)
    lats=sorted(float(r.get("latency_ms") or 0.0) for r in ph if r.get("success") or r.get("latency_ms"))
    avg=(sum(lats)/len(lats)) if lats else None
    f=float(ph[0].get("arrival_offset_s") or 0.0); l=float(ph[-1].get("arrival_offset_s") or 0.0)
    span=(l-f)+((avg/1000.0) if avg else 0.0); thr=(c/span) if span>0 else None
    pt=ct=0
    for r in ph:
        u=r.get("llm_usage")
        if isinstance(u,dict):
            _pt=u.get("prompt_tokens"); _ct=u.get("cached_tokens")
            if isinstance(_pt,(int,float)) and not isinstance(_pt,bool): pt+=int(_pt)
            if isinstance(_ct,(int,float)) and not isinstance(_ct,bool): ct+=int(_ct)
    return {"count":c,"throughput_rps":thr,"latency_ms":{"avg":avg,"p50":_quantile(lats,.5),"p90":_quantile(lats,.9),"p99":_quantile(lats,.99)},
            "prefix_cache":{"prompt_tokens_total":pt,"cached_tokens_total":ct,"hit_rate":(ct/pt if pt>0 else None)}}
def _auto_steady(records,ws=5,ht=0.5):
    hr=[]
    for r in records:
        u=r.get("llm_usage"); 
        if not isinstance(u,dict): hr.append(0.0); continue
        pt=u.get("prompt_tokens") or 0; ct=u.get("cached_tokens") or 0
        hr.append((ct/pt) if pt>0 else 0.0)
    n=len(hr)
    if n<ws: return None
    for i in range(n-ws+1):
        if sum(hr[i:i+ws])/ws>=ht: return int(records[i].get("request_index",i))
    return None

def _fixed_even_arrival_deadline(run_t0,request_index,rps):
    if rps <= 0:
        return run_t0
    return run_t0 + (float(request_index) / float(rps))


SEARCH_TOOL=[{"type":"function","function":{
    "name":"search",
    "description":"Search the corpus and return the top-k most relevant passages for a query.",
    "parameters":{"type":"object","properties":{
        "query":{"type":"string","description":"Search query string"}},
        "required":["query"],"additionalProperties":False}}}]

def _load_prompts():
    import sys
    base=Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(base)); sys.path.insert(0, str(base/"search_agent"))
    ct=(base/"trace/collect_trace.py").read_text()
    g={}
    for name in ("FANOUT_SYSTEM_PROMPT","ANSWER_DEADLINE_MSG"):
        m=re.search(name+r"\s*=\s*\(\n(.*?)\n\)\n", ct, re.S)
        if m: g[name]=eval("(\n"+m.group(1)+"\n)")
    from prompts import format_query as fq
    return g["FANOUT_SYSTEM_PROMPT"], g["ANSWER_DEADLINE_MSG"], fq

def parse_candidates(rr, docids, scores):
    parts=re.split(r'Doc \d+\(Title: ', rr or "")
    bodies=[]
    for p in parts[1:]:
        title,_,body=p.partition(') '); bodies.append((title, body.rstrip('\n')))
    cands=[]
    for i,d in enumerate(docids or []):
        title,body = bodies[i] if i<len(bodies) else ("","")
        c={"docid":str(d),"snippet":(f"{title}\n{body}" if title else body)}
        if scores and i<len(scores): c["score"]=scores[i]
        cands.append(c)
    return cands

def tool_payload(cands, seen):
    out=[]
    for c in cands:
        d=c["docid"]
        if d in seen: out.append({"docid":d,"snippet":f"[already retrieved in step {seen[d]}; omitted]"})
        else:
            e={"docid":d,"snippet":c.get("snippet","")}
            if c.get("score") is not None: e["score"]=c["score"]
            out.append(e)
    return json.dumps(out, ensure_ascii=False, indent=2)

async def post_json(session, url, payload, timeout):
    t0=time.monotonic()
    async with session.post(url, json=payload, timeout=aiohttp.ClientTimeout(total=timeout)) as r:
        body=await r.read()
        return r.status, body, (time.monotonic()-t0)*1000.0

async def post_retrieval_json(session, url, payload, timeout, attempts=3):
    """Retry only transport failures for the read-only retrieval endpoint.

    A long replay may reuse an HTTP keep-alive socket after the server has
    expired it.  Retrying that read-only lookup is safe; LLM calls deliberately
    continue to use ``post_json`` directly because replaying a session-mutating
    generation request would not be safe.
    """
    started=time.monotonic()
    for attempt in range(attempts):
        try:
            status,body,_=await post_json(session,url,payload,timeout)
            return status,body,(time.monotonic()-started)*1000.0
        except aiohttp.ClientConnectionError:
            if attempt+1>=attempts:
                raise
            await asyncio.sleep(0.05*(2**attempt))
    raise AssertionError("unreachable")

async def post_bounded_retrieval_json(session, args, payload):
    """Apply the retrieval-only concurrency limit to one HTTP request."""
    semaphore=getattr(args,"retrieval_sem",None)
    if semaphore is None:
        return await post_retrieval_json(
            session,args.faiss_url,payload,args.timeout)
    async with semaphore:
        return await post_retrieval_json(
            session,args.faiss_url,payload,args.timeout)

async def _replay_retrieval_wave_untracked(session, args, queries, session_id):
    """Issue one logical retrieval wave and reject partial/HTTP failures."""
    protocol=args.faiss_protocol
    if protocol=="auto":
        protocol="batch_search" if args.faiss_url.rstrip("/").endswith("batch_search") else "retrieve"
    if protocol=="batch_search":
        status,body,lat=await post_bounded_retrieval_json(
            session,args,
            {"queries":queries,"num":args.top_k,"return_score":True,"session_id":session_id})
        if status!=200:
            raise RuntimeError(f"Faiss batch_search {status}: {body[:160]!r}")
        try:
            response=json.loads(body)
            results=response.get("results") if isinstance(response,dict) else None
        except Exception as exc:
            raise RuntimeError(f"Faiss batch_search returned invalid JSON: {exc}") from exc
        if not isinstance(results,list) or len(results)!=len(queries):
            raise RuntimeError(
                f"Faiss batch_search returned {len(results) if isinstance(results,list) else 'invalid'} "
                f"result groups for {len(queries)} queries")
        return lat

    started=time.monotonic()
    replies=await asyncio.gather(*[
        post_bounded_retrieval_json(
            session,args,{"query":q,"session_id":session_id}) for q in queries
    ])
    for status,body,_ in replies:
        if status!=200:
            raise RuntimeError(f"Faiss retrieve {status}: {body[:160]!r}")
    return (time.monotonic()-started)*1000.0


async def replay_retrieval_wave(
    session, args, queries, component_session_id, ams_root_id
):
    """Publish one logical retrieval route before downstream admission."""
    hooks=getattr(args,"ams_call_hooks",None)
    component_ids=getattr(args,"ams_retrieval_component_ids",())
    call_id=f"retrieval:{uuid.uuid4().hex}"
    if hooks is None or not ams_root_id or not component_ids:
        return await _replay_retrieval_wave_untracked(
            session,args,queries,component_session_id)
    with hooks.component_call(
        root_id=ams_root_id,
        call_id=call_id,
        component_ids=component_ids,
    ):
        return await _replay_retrieval_wave_untracked(
            session,args,queries,component_session_id)

def _ebnf_escape(x):
    x = str(x or "")
    x = x.replace("\\", "\\\\").replace('"', '\\"')
    x = x.replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t")
    return x

def _regex_exact(x):
    sp = set("\\.^$|?*+()[]{}")
    return "^" + "".join(("\\" + c) if c in sp else c for c in str(x or "")) + "$"

def turn_output_text(t):
    """The exact tokens the model generated this turn = reasoning + content + tool calls.
    (reasoning is generated but NOT re-fed to context, matching DeepSeek; it still counts as decode.)"""
    parts = []
    if t.get("reasoning"): parts.append(t["reasoning"])
    if t.get("llm_output"): parts.append(t["llm_output"])
    for tc in (t.get("tool_calls") or []):
        parts.append('\n<tool_call>\n{"name": "' + str(tc.get("name", "")) +
                     '", "arguments": ' + str(tc.get("arguments", "")) + '}\n</tool_call>')
    return "".join(parts)


def assistant_history_message(t):
    """Lower one recorded assistant turn to portable chat history.

    Some chat templates (including Llama 3.3's) accept only one structured
    tool call per assistant message.  A BrowseComp wave may contain several
    parallel calls, and splitting that wave into synthetic assistant turns
    would change the program structure.  Preserve the single assistant turn
    and serialize only a multi-call wave into the same textual tool-call form
    used by the recorded output.  Single calls retain the native structured
    representation.
    """
    calls = list(t.get("tool_calls") or [])
    message = {"role": "assistant", "content": t.get("llm_output") or ""}
    if len(calls) == 1:
        tc = calls[0]
        message["tool_calls"] = [{
            "id": tc["id"],
            "type": "function",
            "function": {"name": tc["name"], "arguments": tc["arguments"]},
        }]
    elif calls:
        blocks = []
        for tc in calls:
            blocks.append(
                '\n<tool_call>\n{"name": "' + str(tc.get("name", ""))
                + '", "arguments": ' + str(tc.get("arguments", ""))
                + "}\n</tool_call>"
            )
        message["content"] += "".join(blocks)
    return message

async def open_session(session, base, timeout):
    """SGLang /open_session -> backend session id (required before session_params.id)."""
    url=base.rstrip("/").replace("/v1/chat/completions","")+"/open_session"
    async with session.post(url, json={"capacity_of_str_len":1048576,"session_id":None},
                            timeout=aiohttp.ClientTimeout(total=timeout)) as r:
        body=(await r.text()).strip()
        if r.status!=200: raise RuntimeError(f"open_session {r.status}: {body[:120]}")
        try:
            import json as _j; d=_j.loads(body)
            return d.get("session_id") or d.get("id") if isinstance(d,dict) else str(d).strip('"')
        except Exception:
            return body.strip('"')

async def close_session(session, base, sid, timeout):
    url=base.rstrip("/").replace("/v1/chat/completions","")+"/close_session"
    try:
        async with session.post(url, json={"session_id":sid},
                                timeout=aiohttp.ClientTimeout(total=timeout)) as r:
            await r.read()
            return r.status == 200
    except Exception:
        return False

async def release_thunderagent_program(session, base, program_id, timeout):
    url=base.rstrip("/").replace("/v1/chat/completions","")+"/programs/release"
    try:
        async with session.post(url, json={"program_id":str(program_id)},
                                timeout=aiohttp.ClientTimeout(total=min(timeout, 30))) as r:
            await r.read()
            return r.status == 200
    except Exception:
        return False

async def replay_session(session, rec, args, metrics, run_t0, req_index):
    arrival_offset_s=time.monotonic()-run_t0
    root_id=rec.get("session_id") or f"sf_{rec.get('question_id')}"
    hooks=getattr(args,"ams_call_hooks",None)
    program_hooks=getattr(args,"ams_program_hooks",None)
    llm_component_id=getattr(args,"ams_llm_component_id","")
    route_entered=False
    if hooks is not None:
        hooks.enter_route(
            root_id=root_id,
            reachable_component_ids=hooks.declared_component_ids,
        )
        route_entered=True
    backend_sid=None
    msgs=[{"role":"system","content":FANOUT_SYSTEM_PROMPT},
          {"role":"user","content":format_query(rec["question"],"QUERY_TEMPLATE_PARALLEL")}]
    seen={}; deadline_sent=False
    llm_ms=retr_ms=0.0; nturns=0; err=None; cached=0; ptok=0
    turns = rec["trace_turns"]
    if args.max_turns > 0:
        turns = turns[: args.max_turns]
    try:
        if args.session_aware:
            backend_sid=await open_session(session, args.llm_url, args.timeout)
            if not backend_sid:
                raise RuntimeError("SGLang returned an empty backend session id")
        for i,t in enumerate(turns):
            wid=t.get("wave_id", i)
            if wid>=args.deadline_wave and not deadline_sent:
                msgs.append({"role":"user","content":ANSWER_DEADLINE_MSG}); deadline_sent=True
            # ---- LLM call: force decode = trace's exact per-turn output (constrained), length bounded by 128K ----
            comp=(t.get("usage",{}) or {}).get("completion_tokens",0) or 1
            payload={"model":args.model,"messages":msgs,
                     "temperature":0.0,"stream":False}
            _constrained=False
            if args.constrain!="off":
                _out=turn_output_text(t)
                # grammar-constrain only when feasible; huge-reasoning turns (>threshold) blow up xgrammar
                if _out and len(_out)<=args.constrain_max_chars:
                    payload["regex" if args.constrain=="regex" else "ebnf"]=(
                        _regex_exact(_out) if args.constrain=="regex" else 'root ::= "'+_ebnf_escape(_out)+'"')
                    payload["max_tokens"]=max(1,min(args.cap_tokens,int(comp*1.5)+512))  # grammar headroom
                    _constrained=True
            if not _constrained:
                payload["max_tokens"]=max(1,min(comp,args.cap_tokens))   # free-gen to trace length
                payload["ignore_eos"]=True
            if args.session_aware and backend_sid: payload["session_params"]={"id": backend_sid}
            if getattr(args, "thunderagent_program_id", False):
                payload["extra_body"]={"program_id": str(root_id)}
            if (not _constrained) and (not args.no_tools) and t.get("searches"): payload["tools"]=SEARCH_TOOL
            semantic_call_ordinal=None
            if program_hooks is not None and backend_sid and llm_component_id:
                semantic_call_ordinal=program_hooks.call_enter(
                    root_id=root_id,
                    continuation_id=root_id,
                    component_id=llm_component_id,
                )
                program_hooks.scope_bound(
                    root_id=root_id,
                    continuation_id=root_id,
                    component_id=llm_component_id,
                    scope_id=backend_sid,
                    call_ordinal=semantic_call_ordinal,
                )
            llm_call=(
                hooks.component_call(
                    root_id=root_id,
                    call_id=f"llm:{uuid.uuid4().hex}",
                    component_ids=(llm_component_id,),
                )
                if hooks is not None and llm_component_id
                else nullcontext()
            )
            try:
                with llm_call:
                    status,body,lat=await post_json(
                        session,args.llm_url,payload,args.timeout)
                if status!=200:
                    raise RuntimeError(f"LLM {status}: {body[:160]!r}")
                llm_ms+=lat; nturns+=1
                u=json.loads(body).get("usage",{}) or {}
                prompt_tokens=int(u.get("prompt_tokens",0) or 0)
                completion_tokens=int(u.get("completion_tokens",0) or 0)
                ptok+=prompt_tokens
                d=u.get("prompt_tokens_details") or {}
                cached+=int(d.get("cached_tokens",0) or 0)
                if semantic_call_ordinal is not None:
                    program_hooks.call_exit(
                        root_id=root_id,
                        continuation_id=root_id,
                        call_ordinal=semantic_call_ordinal,
                        completed_context_tokens=prompt_tokens+completion_tokens,
                        must_resume=bool(t.get("searches")),
                    )
                    semantic_call_ordinal=None
            except BaseException:
                if semantic_call_ordinal is not None:
                    program_hooks.call_exit(
                        root_id=root_id,
                        continuation_id=root_id,
                        call_ordinal=semantic_call_ordinal,
                    )
                raise
            # ---- teacher-force assistant message from trace ----
            msgs.append(assistant_history_message(t))
            if not t.get("searches"): break   # final answer turn
            # ---- fire live 80GB CPU Faiss per query (measure), context from TRACE ----
            qs=[s.get("query","") for s in t["searches"]]
            retrieval_session_id=root_id if args.session_aware else None
            retr_ms+=await replay_retrieval_wave(
                session,args,qs,retrieval_session_id,root_id)
            for s in t["searches"]:
                cands=parse_candidates(s.get("retrieval_result"),s.get("docids"),s.get("scores"))
                pay=tool_payload(cands, seen)
                for dd in (s.get("docids") or []): seen.setdefault(str(dd), wid)
                msgs.append({"role":"tool","tool_call_id":s.get("call_id",""),"content":pay})
    except Exception as e:
        err=str(e)[:200]
    finally:
        if args.session_aware and backend_sid:
            closed=await close_session(
                session,args.llm_url,backend_sid,args.timeout)
            if closed and program_hooks is not None:
                program_hooks.continuation_closed(
                    root_id=root_id,continuation_id=root_id)
                program_hooks.root_closed(root_id)
            elif not closed and err is None:
                err="failed to close SGLang backend session"
        if getattr(args, "thunderagent_program_id", False):
            await release_thunderagent_program(
                session,args.llm_url,root_id,args.timeout)
        if route_entered:
            hooks.exit_route(root_id=root_id)
    metrics.append({
        "question_id":str(rec.get("question_id")),"question":rec.get("question",""),
        "ground_truth":rec.get("ground_truth") or "","is_replay":True,
        "request_index":int(req_index),"arrival_offset_s":round(arrival_offset_s,4),
        "timestamp":0.0,"llm_engine":"sglang","session_id":root_id,
        "llm_backend_session_id":None,
        "latency_ms":round(llm_ms+retr_ms,1),"success":(err is None),
        "answer":rec.get("answer",""),"error":(err or ""),
        "num_searches":rec.get("num_searches",0),
        "llm_time_ms":round(llm_ms,1),"retrieval_time_ms":round(retr_ms,1),
        "llm_usage":{"prompt_tokens":ptok,"cached_tokens":cached,
                     "prefix_cache_hit_rate":(cached/ptok if ptok else 0.0)},
        "failure_reason":("context_overflow" if err and "longer than the model" in err else (None if err is None else "error")),
        "is_correct":None,
        # extra (non-Search-R1) breakdown kept for convenience:
        "turns":nturns})

def pct(xs,p):
    xs=sorted(xs); return xs[min(len(xs)-1,int(round(p/100*(len(xs)-1))))] if xs else 0.0

async def main():
    global FANOUT_SYSTEM_PROMPT,ANSWER_DEADLINE_MSG,format_query
    ap=argparse.ArgumentParser()
    ap.add_argument("--records",required=True)
    ap.add_argument("--llm-url",default="http://localhost:8000/v1/chat/completions")
    ap.add_argument("--faiss-url",default="http://localhost:8011/api/v1/batch_search")
    ap.add_argument("--faiss-protocol",choices=["auto","batch_search","retrieve"],default="auto")
    ap.add_argument("--top-k",type=int,default=5)
    ap.add_argument("--model",default="/opt/mosaic-ae/models/Qwen3-4B")
    ap.add_argument("--concurrency",type=int,default=64)
    ap.add_argument(
        "--retrieval-concurrency",type=int,default=16,
        help="maximum in-flight retrieval HTTP requests (default: 16)",
    )
    ap.add_argument("--rps",type=float,default=-1.0,help="sessions/sec open-loop fixed-even arrival; <=0 = closed-loop burst")
    ap.add_argument("--seed",type=int,default=2026)
    ap.add_argument("--session-aware",action="store_true")
    ap.add_argument(
        "--thunderagent-program-id",action="store_true",
        help="inject extra_body.program_id and call /programs/release for ThunderAgent proxy",
    )
    ap.add_argument("--cap-tokens",type=int,default=131072)  # 128K = Qwen3-4B context window (was arbitrary 4096)
    ap.add_argument("--constrain",choices=["off","regex","ebnf"],default="off")  # force exact trace output tokens
    ap.add_argument("--constrain-max-chars",type=int,default=40000)  # above this (huge reasoning) -> free-gen fallback
    ap.add_argument("--deadline-wave",type=int,default=32)
    ap.add_argument("--timeout",type=float,default=600.0)
    ap.add_argument("--no-tools",action="store_true")
    ap.add_argument("--limit",type=int,default=0)
    ap.add_argument(
        "--max-turns",
        type=int,
        default=0,
        help="maximum replayed turns per root; 0 preserves the full trace",
    )
    ap.add_argument("--output",required=True)
    args=ap.parse_args()
    if args.retrieval_concurrency <= 0:
        raise ValueError("--retrieval-concurrency must be positive")
    args.retrieval_sem=asyncio.Semaphore(args.retrieval_concurrency)
    args.ams_call_hooks=None
    args.ams_program_hooks=None
    args.ams_retrieval_component_ids=()
    args.ams_llm_component_id=""
    if os.getenv("AMS_COMPONENT_DEMAND_PATH","").strip():
        from ams import AMSCallHooks
        args.ams_call_hooks=AMSCallHooks.from_env()
        if args.ams_call_hooks is not None:
            args.ams_call_hooks.flush()
            declared=args.ams_call_hooks.declared_component_ids
            requested_retrieval={
                value.strip()
                for value in os.getenv(
                    "AMS_RETRIEVAL_COMPONENT_IDS","embedder,vector-index"
                ).split(",")
                if value.strip()
            }
            args.ams_retrieval_component_ids=tuple(
                component for component in declared
                if component in requested_retrieval
            )
            requested_llm=os.getenv("AMS_LLM_COMPONENT_ID","").strip()
            if requested_llm:
                if requested_llm not in declared:
                    raise ValueError("AMS LLM component is outside the declared route")
                args.ams_llm_component_id=requested_llm
    semantic_publisher_config=os.getenv(
        "AMS_SEMANTIC_PUBLISHER_CONFIG",""
    ).strip()
    if semantic_publisher_config:
        if not args.session_aware:
            raise ValueError("AMS semantic publication requires --session-aware")
        if not args.ams_llm_component_id:
            raise ValueError("AMS semantic publication requires AMS_LLM_COMPONENT_ID")
        from ams import AMSProgramHooks
        args.ams_program_hooks=AMSProgramHooks.from_config(
            enabled=True,
            publisher_config_path=semantic_publisher_config,
        )
    FANOUT_SYSTEM_PROMPT,ANSWER_DEADLINE_MSG,format_query=_load_prompts()
    txt=Path(args.records).read_text().strip()
    recs=json.loads(txt) if txt[0]=="[" else [json.loads(l) for l in txt.splitlines() if l.strip()]
    if args.limit: recs=recs[:args.limit]
    metrics=[]; sem=asyncio.Semaphore(args.concurrency)
    conn=aiohttp.TCPConnector(limit=args.concurrency*8)
    async def bound(sess,r):
        async with sem: await replay_session(sess,r,args,metrics)
    run_t0=time.monotonic()
    async def bound_idx(sess,r,idx):
        async with sem: await replay_session(sess,r,args,metrics,run_t0,idx)
    async with aiohttp.ClientSession(connector=conn) as sess:
        if args.rps and args.rps>0:
            # Open-loop fixed-even arrivals at absolute deadlines. Absolute
            # scheduling avoids cumulative drift from repeated relative sleeps.
            tasks=[]
            for i,r in enumerate(recs):
                if i>0:
                    delay=_fixed_even_arrival_deadline(run_t0,i,args.rps)-time.monotonic()
                    if delay>0:
                        await asyncio.sleep(delay)
                tasks.append(asyncio.create_task(bound_idx(sess,r,i)))
            await asyncio.gather(*tasks)
        else:
            await asyncio.gather(*[bound_idx(sess,r,i) for i,r in enumerate(recs)])
    if args.ams_call_hooks is not None:
        args.ams_call_hooks.close()
    if args.ams_program_hooks is not None:
        args.ams_program_hooks.close()
    elapsed=time.monotonic()-run_t0
    metrics.sort(key=lambda m:m["request_index"])
    lat=sorted(m["latency_ms"] for m in metrics if m["success"] or m["latency_ms"])
    total=len(metrics); succ=sum(1 for m in metrics if m["success"])
    ptT=sum(m["llm_usage"]["prompt_tokens"] for m in metrics); ctT=sum(m["llm_usage"]["cached_tokens"] for m in metrics)
    cold_ratio=0.2; cold_end=int(total*cold_ratio)
    cold=_phase_metrics(metrics,0,cold_end); steady=_phase_metrics(metrics,cold_end,total)
    auto=_auto_steady(metrics); aidx=auto if auto is not None else total
    summary={
        "count":total,"success":succ,"success_rate":(succ/total if total else None),
        "accuracy":None,"correct_answers":0,"accuracy_count":0,
        "elapsed_s":round(elapsed,3),"throughput_rps":(total/elapsed if elapsed>0 else None),
        "latency_ms":{"avg":(sum(lat)/len(lat) if lat else None),"p50":_quantile(lat,.5),
            "p90":_quantile(lat,.9),"p99":_quantile(lat,.99),"min":(lat[0] if lat else None),"max":(lat[-1] if lat else None)},
        "llm_usage":{"prompt_tokens_total":ptT,"cached_tokens_total":ctT,
            "global_prefix_cache_hit_rate":(ctT/ptT if ptT else None)},
        "phase_analysis":{"cold_start_ratio":cold_ratio,
            "window_based":{"cold_start":cold,"steady_state":steady,"boundary_request_index":cold_end},
            "auto_detected":{"cold_start":_phase_metrics(metrics,0,aidx) if aidx>0 else None,
                "steady_state":_phase_metrics(metrics,aidx,total) if aidx<total else None,
                "transition_request_index":auto,"detection_window_size":5,"detection_hit_threshold":0.5}},
        "config":{"dataset":args.records,"llm_engine":"sglang","llm_model":args.model,"no_thinking":True,
            "retrieval_url":args.faiss_url,"rps":float(args.rps),
            "arrival_pattern":("even" if args.rps>0 else "burst"),
            "arrival_interval_s":((1.0/args.rps) if args.rps>0 else 0.0),
            "concurrency":args.concurrency,"session_aware":bool(args.session_aware),"constrain":args.constrain,
            "retrieval_concurrency":args.retrieval_concurrency,
            "max_iterations":40,"replay_max_turns":args.max_turns,
            "parallel_tool_history":"portable_wave_text_for_multi_call",
            "top_k":5,"max_tokens":args.cap_tokens,
            "ams_semantic_publisher_config":semantic_publisher_config,
            "ams_retrieval_component_ids":list(args.ams_retrieval_component_ids),
            "note":("trace-faithful teacher-forced replay; fixed-even open-loop arrivals"
                if args.rps>0 else "trace-faithful teacher-forced replay; closed-loop burst")},
    }
    outdir=Path(args.output)
    if outdir.suffix==".json": outdir=outdir.parent/(outdir.stem+"_dir")
    outdir.mkdir(parents=True,exist_ok=True)
    with open(outdir/"records.jsonl","w",encoding="utf-8") as f:
        for m in metrics: f.write(json.dumps(m,ensure_ascii=False)+"\n")
    with open(outdir/"summary.json","w",encoding="utf-8") as f:
        json.dump(summary,f,ensure_ascii=False,indent=2); f.write("\n")
    print(json.dumps({k:summary[k] for k in ("count","success","elapsed_s","throughput_rps","latency_ms","llm_usage")},indent=2))
    print("wrote",outdir/"records.jsonl","and summary.json")

if __name__=="__main__":
    asyncio.run(main())
