#!/usr/bin/env python3
"""Independent single-GPU matched LRU/LFU/Ours continuation measurements."""
from __future__ import annotations
import argparse
import concurrent.futures
import importlib.util
import json
import logging
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
from prepare import Experiment, ROOT, GIB, digest, write_json


def legacy_helpers(config):
    root = ROOT / config["legacy_microbench"]
    sys.path.insert(0, str(root / "v3"))
    spec = importlib.util.spec_from_file_location("legacy_v3", root / "v3/run_point.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def ids(result):
    if isinstance(result, dict):
        return str(result["id"])
    if isinstance(result, tuple):
        return ids(result[0])
    if isinstance(result, list):
        return [ids(x) for x in result]
    return str(result)


def summary(values):
    return {"count": len(values), "mean": float(np.mean(values)),
            **{f"p{p}": float(np.percentile(values, p)) for p in [50, 90, 95, 99]},
            "max": float(np.max(values))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workload", choices=["search_r1", "deep_research"], required=True)
    parser.add_argument("--arm", choices=["lru", "history", "program", "all"], default="all")
    parser.add_argument("--replicate", type=int, default=0)
    parser.add_argument("--rps", type=float)
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    benchmark_cpus = sorted(os.sched_getaffinity(0))[-8:]
    os.sched_setaffinity(0, benchmark_cpus)
    offline = args.offline.resolve()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / "traces").mkdir()
    logging.basicConfig(level=logging.INFO, filename=str(out / "engine.log"),
                        format="%(asctime)s %(levelname)s %(message)s")
    config = json.loads((offline / "frozen_config.json").read_text())
    exp = Experiment(config)
    chosen = json.loads((offline / "chosen_history.json").read_text())
    episode_file = "calibration_episodes.json" if args.calibrate else "live_episodes.json"
    episodes = [e for e in json.loads((offline / episode_file).read_text()) if e["workload"] == args.workload]
    if args.smoke:
        episodes = episodes[:1]
    # Counterbalance episode order across fresh processes; it never changes layouts.
    if args.replicate % 2:
        episodes = list(reversed(episodes))
    arms = config["live"]["arms"] if args.calibrate or args.arm == "all" else [args.arm]
    helpers = legacy_helpers(config)
    v2 = helpers.v2
    legacy_config = json.loads((ROOT / config["legacy_microbench"] / "v3/config/experiment.json").read_text())
    budget = config["live"]["budget_gib"]
    legacy_config["budget"]["high_per_device_gib"] = budget
    legacy_config["runtime"]["gpu_devices"] = [0]
    v2._install_frozen_data_plane(exp.source / "embeddings.npz")
    import faiss
    from faiss.engine.engine import FaissEngine
    from faiss.engine.faiss_socket_server import FaissSocketServer
    from faiss import gpu_wrappers
    assert int(os.environ["OMP_NUM_THREADS"]) == config["live"]["cpu_offload_omp_threads_per_shard"]
    faiss.omp_set_num_threads(config["live"]["cpu_offload_omp_threads_per_shard"])
    ec = v2._build_engine_config(legacy_config, out)
    ec.gpu_pool_size_bytes = int(budget * GIB)
    ec.gpu_devices = [0]
    ec.gpu_ngpu = 1
    ec.gpu_pool_chunk_size_bytes = 64 * 2**20
    ec.async_max_batch_size = config["live"]["batch_size"]
    ec.cpu_offload_omp_threads_per_shard = config["live"]["cpu_offload_omp_threads_per_shard"]
    print('ENGINE_LOADING', args.workload, args.arm, flush=True)
    engine = None
    reports = []
    all_rows = []
    calibration_qps = []
    started = time.monotonic()
    log = (out / "requests.jsonl").open("w")
    try:
        engine = FaissEngine(ec)
        # Use the same CPU common quantizer and native threaded-IVF wrapper as
        # the accepted four-GPU experiment, now with one GPU shard. This avoids
        # the native single-GPU quantizer's different boundary rounding.
        assert faiss.get_num_gpus() == 1
        assert engine._gpu_device_ids == [0]
        gpu_shard = engine.index
        common_index = faiss.IndexShardsIVF(engine._cpu_index.quantizer, 4096, True, False)
        gpu_shard.nprobe = config['nprobe']
        common_index.add_shard(gpu_shard)
        if hasattr(common_index, 'setListToShardMapping'):
            mapping = faiss.Int32Vector()
            for _ in range(4096):
                mapping.push_back(0)
            common_index.setListToShardMapping(mapping)
        engine.index = common_index
        engine._single_gpu_shard_keepalive = gpu_shard
        engine._common_quantizer_wrapper_keepalive = common_index
        engine._list_ids_per_shard = [list(range(4096))]
        engine._apply_cpu_offload_fastpath_flag(ec, engine.index)
        engine._apply_cpu_offload_experiment_flags(ec, engine.index)
        control = FaissSocketServer(engine, component_name="hit-tail-single-gpu")
        shards = list(engine._iter_gpu_ivf_shards())
        bytes_by_id = v2._list_bytes(engine)
        assert np.array_equal(np.array([bytes_by_id[i] for i in range(4096)]), exp.payload)
        assert all(int(i) in engine._list_ids_per_shard[int(exp.owner[i])] for i in range(4096))
        pin = helpers._pin_oversized_lists(engine, bytes_by_id, 64 * 2**20)
        assert set(pin["pinned_ids"]) == exp.pinned
        initial = v2._compact_layout(control._cmd_get_pool_layout())
        assert initial["pool_total_per_device_bytes"] == [int(budget * GIB)]
        write_json(out / "runtime.json", {"faiss_path": faiss.__file__, "pin": pin,
                  "pool_bytes_per_gpu": initial["pool_total_per_device_bytes"],
                  "scheduling_strategy": ec.scheduling_strategy, "batch_size": ec.async_max_batch_size,
                  "nprobe": ec.nprobe, "omp_threads": faiss.omp_get_max_threads(),
                  "cpu_offload_omp_threads_per_shard": ec.cpu_offload_omp_threads_per_shard,
                  "omp_environment": os.environ["OMP_NUM_THREADS"],
                  "namespace": os.environ.get("FAISS_MICROBENCH_SHM_NAMESPACE"),
                  "rps": args.rps, "pid": os.getpid(), "coarse_quantizer":"CPU common quantizer, IndexShardsIVF with one GPU shard", "cpu_affinity":benchmark_cpus, "gpu_count":1, "gpu_uuid":config["runtime_gpu_uuid"], "arms":arms, "run_order":config["run_order"]})

        def layout_ids():
            return set(v2._compact_layout(control._cmd_get_pool_layout())["resident_ids"])

        def replace(layout):
            selection = [{"shard_id": s, "selected_ids": [i for i in layout if exp.owner[i] == s]} for s in range(1)]
            return helpers._load_canonical_layout(engine, control, selection, bytes_by_id)

        def transition(previous, target):
            begin = time.monotonic_ns()
            acquired_at = None
            with control._maintenance_lock(timeout_s=180) as acquired:
                if not control._maintenance_lock_acquired(acquired):
                    raise TimeoutError('maintenance lock')
                acquired_at = time.monotonic_ns()
                def one(s):
                    removed = [i for i in set(previous)-set(target) if exp.owner[i] == s]
                    added = sorted([i for i in set(target)-set(previous) if exp.owner[i] == s], key=lambda i:(-int(exp.gpu_bytes[i]), i))
                    for i in removed: gpu_wrappers.evict_ivf_lists(shards[s], int(i))
                    for i in added: gpu_wrappers.load_ivf_lists(shards[s], int(i))
                    return {"shard":s,"added":added,"removed":removed}
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                    moved=list(pool.map(one,range(1)))
            end=time.monotonic_ns()
            if layout_ids()!=set(target):raise AssertionError('incremental target mismatch')
            return {"total_ms":(end-begin)/1e6,"lock_wait_ms":(acquired_at-begin)/1e6,
                    "added_gpu_bytes":int(exp.gpu_bytes[list(set(target)-set(previous))].sum()),"shards":moved}

        references = {}
        needed = sorted(set(q for e in episodes for q in e["future_queries"] + e["warm_common_queries"]))
        probe_queries = list(range(len(exp.queries)))
        actual_probes = [row for offset in range(0, len(probe_queries), 4)
                         for row in v2._query_probes(engine, exp.embeddings[probe_queries[offset:offset+4]], config["nprobe"])]
        probe_check = {"ordered_equal": np.array_equal(actual_probes, exp.probes[probe_queries]),
                       "set_equal": np.array_equal(np.sort(actual_probes, axis=1), np.sort(exp.probes[probe_queries], axis=1)),
                       "differences": [{"query": q, "runtime_only": sorted(set(actual)-set(map(int, frozen))),
                                        "frozen_only": sorted(set(map(int, frozen))-set(actual))}
                                       for q, actual, frozen in zip(probe_queries, actual_probes, exp.probes[probe_queries])
                                       if set(actual)!=set(map(int, frozen))]}
        write_json(out/'probe_check.json', probe_check)
        assert probe_check['set_equal'], 'CPU frozen and runtime quantizer probe sets differ' 
        engine._cpu_index.nprobe = config["nprobe"]
        print('CPU_REFERENCE',len(needed),flush=True)
        for q in needed:
            distances, reference_ids = engine._cpu_index.search(exp.embeddings[q:q+1],config["topk"])
            references[q] = list(map(str,reference_ids[0]))
        write_json(out/"references.json",{str(q):v for q,v in references.items()})

        def requests(episode, arm, phase, query_ids, rps=None, burst=False):
            begin=time.monotonic_ns()
            pending=[];rows=[]
            for index,q in enumerate(query_ids):
                planned=begin+int(index/rps*1e9) if rps else time.monotonic_ns()
                if rps:
                    delay=(planned-time.monotonic_ns())/1e9
                    if delay>0:time.sleep(delay)
                row={"workload":args.workload,"episode_id":episode["episode_id"],"pair_index":episode["pair_index"],
                     "branch":episode["branch"],"arm":arm,"phase":phase,"replicate":args.replicate,
                     "query_index":int(q),"ordinal":index,"planned_ns":planned,"submit_ns":time.monotonic_ns()}
                future=engine.search_async(exp.queries[q],num=config["topk"],return_score=False,
                          source_id=f'{episode["episode_id"]}:{arm}:{phase}:{index}',session_id=episode["program_id"])
                future.add_done_callback(lambda f,row=row:row.update(complete_ns=time.monotonic_ns()))
                pending.append((future,row));rows.append(row)
                if rps is None and not burst:
                    future.result(timeout=180)
            for future,row in pending:
                result=future.result(timeout=180)
                got=ids(result)
                if set(got)!=set(references[row["query_index"]]):
                    write_json(out/'correctness_failure.json',{"row":row,"got":got,"reference":references[row["query_index"]]})
                    raise AssertionError('CPU/GPU top-k ID mismatch')
                row['latency_ms']=(row['complete_ns']-row['planned_ns'])/1e6
                row['submitted_latency_ms']=(row['complete_ns']-row['submit_ns'])/1e6
                row['send_lag_ms']=(row['submit_ns']-row['planned_ns'])/1e6
                row['result_ids']=got
                log.write(json.dumps(row,separators=(',',':'))+'\n')
            log.flush();all_rows.extend(rows)
            elapsed=(max(r['complete_ns'] for r in rows)-begin)/1e9
            return {"latency_ms":summary([r['latency_ms'] for r in rows]),"wall_s":elapsed,
                    "qps":len(rows)/elapsed,"send_lag_ms":summary([r['send_lag_ms'] for r in rows])}

        print('ENGINE_READY',flush=True)
        for episode_index, episode in enumerate(episodes):
            offset = (args.replicate + episode_index) % len(arms)
            episode_arms = arms[offset:] + arms[:offset]
            for arm in episode_arms:
                qs=episode['future_queries'];target=episode['layouts'][arm]
                print('EPISODE',episode['episode_id'],arm,flush=True)
                load=replace(episode['common_resident'])
                # Equal warm-up before incremental transition (not included in service timing).
                requests(episode,arm,'warm_common',episode['warm_common_queries'])
                move=transition(episode['common_resident'],target)
                continuation=requests(episode,arm,'continuation',qs)
                assert layout_ids()==set(target)
                unloaded_count=8 if args.smoke else config['live']['unloaded_requests_per_episode']
                unloaded=requests(episode,arm,'unloaded',[qs[i%len(qs)] for i in range(unloaded_count)])
                if args.calibrate:
                    saturated=requests(episode,arm,'calibrate_burst',[qs[i%len(qs)] for i in range(64)],burst=True)
                    calibration_qps.append(saturated['qps'])
                    loaded=saturated
                else:
                    count=32 if args.smoke else config['live']['open_loop_requests_per_episode']
                    if not args.rps or args.rps<=0:raise ValueError('positive RPS required')
                    loaded=requests(episode,arm,'open_loop',[qs[i%len(qs)] for i in range(count)],rps=args.rps)
                after=v2._compact_layout(control._cmd_get_pool_layout())
                assert set(after['resident_ids'])==set(target)
                assert after['pool_total_per_device_bytes']==[int(budget*GIB)]
                report={"episode_id":episode['episode_id'],"arm":arm,"pair_index":episode['pair_index'],
                        "branch":episode['branch'],"target_digest":digest(target),"layout_load_ms":load['load_total_ms'],
                        "move":move,"continuation":continuation,"continuation_including_move_s":continuation['wall_s']+move['total_ms']/1000,
                        "unloaded":unloaded,"loaded":loaded,"actual_resident_payload_bytes":sum(bytes_by_id[i] for i in target),
                        "pool_total_per_device_bytes":after['pool_total_per_device_bytes'],"valid":True}
                reports.append(report)
                write_json(out/'episodes_completed.json',reports)
        result={"valid":True,"calibration":args.calibrate,"smoke":args.smoke,"workload":args.workload,
                "arm":args.arm,"replicate":args.replicate,"rps":args.rps,"episodes":reports,
                "request_count":len(all_rows),"duration_s":time.monotonic()-started,
                "code_sha256":digest(Path(__file__).read_text()),"config_digest":digest(config)}
        if args.calibrate:
            result['calibrated_rps']=min(calibration_qps)*config['live']['load_fraction']
            result['saturated_qps']=calibration_qps
        write_json(out/'report.json',result)
        print('LIVE_COMPLETE',out,flush=True)
    except Exception:
        write_json(out/'failure.json',{"traceback":traceback.format_exc(),"episodes_completed":len(reports)})
        raise
    finally:
        log.close()
        if engine is not None:engine.shutdown_async(drain=True)


if __name__ == '__main__':
    main()
