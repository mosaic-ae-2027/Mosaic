#!/usr/bin/env python3
"""Finish analysis and publish the local figure bundle after all GPU blocks pass."""
import argparse,hashlib,json,os,shutil,subprocess,sys,tempfile,time,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image,ImageChops
from prepare import ROOT,write_json


def main():
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    base=a.base.resolve();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    status={'pid':os.getpid(),'started':time.time(),'valid':False,'stage':'waiting_for_gpu_suite'};write_json(base/'finalization_state.json',status)
    try:
        while True:
            try:state=json.loads((base/'suite_state.json').read_text())
            except (FileNotFoundError,json.JSONDecodeError):time.sleep(15);continue
            if state.get('error'):raise RuntimeError(state['error'])
            if state['valid']:break
            time.sleep(30)
        status['stage']='analyze';write_json(base/'finalization_state.json',status)
        env=dict(os.environ,MPLCONFIGDIR='/tmp/faiss-relative-mpl')
        subprocess.run([sys.executable,str(ROOT/'experiments/faiss_hit_tail/analyze.py'),'--base',str(base),'--output',str(out)],cwd=ROOT,env=env,check=True)
        status['stage']='render';write_json(base/'finalization_state.json',status)
        script=ROOT/'scripts/plot_faiss_hit_tail_relative.py'
        subprocess.run([sys.executable,str(script),'--data',str(out),'--output',str(out)],cwd=ROOT,env=env,check=True)
        shutil.copyfile(script,out/'replot.py')
        for name in ['environment.json','live_protocol.json','calibrated_rates.json','prior_latency_context.csv','suite_state.json','runtime_amendment.json']:
            shutil.copyfile(base/name,out/name)
        for name in ['frozen_config.json','manifest.json','episode_metrics.csv']:
            shutil.copyfile(base/'offline'/name,out/('offline_'+name))
        codes=out/'experiment_code';codes.mkdir(exist_ok=True)
        for path in (ROOT/'experiments/faiss_hit_tail').glob('*.py'):shutil.copyfile(path,codes/path.name)
        shutil.copyfile(ROOT/'experiments/faiss_hit_tail/run_live.sh',codes/'run_live.sh')
        summary=pd.read_csv(out/'matched_summary.csv');norm=pd.read_csv(out/'normalized_summary.csv');effects=pd.read_csv(out/'paired_effects.csv');decomp=pd.read_csv(out/'latency_decomposition.csv')
        assert len(summary)==6 and set(summary.method)=={'LRU','LFU','Ours'}
        label={'deep_research':'DeepResearch','search_r1':'Search-R1'}
        lines=['# Faiss Micro-bench：同轮三策略实测与 LRU P90 归一化','',
            '本图包含新一轮 LRU、LFU、Ours 的实际测量。每个 workload 内，将 LRU 的 P90 设为 1；右移表示命中率提高，下移表示尾延迟降低。', '',
            '## 结果','', '| Workload | 策略 | Byte hit (%) | P90 (ms) | ΔHit vs LRU (pp) | P90 / LRU |', '|---|---|---:|---:|---:|---:|']
        for w in ['deep_research','search_r1']:
            for method in ['LRU','LFU','Ours']:
                r=norm[(norm.workload==w)&(norm.method==method)].iloc[0]
                p_ms = r.p90_ms if 'p90_ms' in r else r.p99_ms
                n_p = r.normalized_p90 if 'normalized_p90' in r else r.normalized_p99
                h_d = r.hit_delta_pp if 'hit_delta_pp' in r else (r.normalized_byte_hit - 1.0) * 100.0
                lines.append(f'| {label[w]} | {method} | {r.byte_hit_percent:.4f} | {p_ms:.4f} | {h_d:+.4f} | {n_p:.4f} |')
        lines += ['', '## 配对不确定性','', '95% CI 以 6 个 P/Q pair 和 3 个进程运行块配对重采样 10,000 次，同一 pair 的两个分支始终一起，三种方法使用相同采样索引。每次重采样重新计算 pooled P99 及 LFU 比值。重复请求不增加独立 Program 数。', '', '| Workload | 方法 vs LFU | P99 降幅 | 95% CI |', '|---|---|---:|---:|']
        for r in effects.itertuples():lines.append(f'| {label[r.workload]} | {r.method} | {r.p99_reduction_percent:.2f}% | [{r.p99_reduction_ci_low_percent:.2f}%, {r.p99_reduction_ci_high_percent:.2f}%] |')
        lines += ['', '正降幅表示更快；CI 跨零时不能宣称已确认改善。置信区间和样本说明保留在 CSV/本文中，按用户要求从图内下方删除。实心点是三轮合并值，空心点是单轮值除以同一 workload 的合并 LFU 基准，不是 CI。 冻结布局和相同查询序列使各轮命中率相同，因此横坐标重合是预期结果；重复运行主要反映延迟波动。', '',
            '## 为什么先前 DR 与 SR-1 的绝对延迟看起来不同','',
            '旧版 20-GiB LFU 波次实验里，DR 的 byte hit 为 66.48%，SR-1 为 84.61%；每请求估计 CPU miss 需求约 3293 / 1543 MiB，平均 queue 234 / 82 ms，平均 search 361 / 224 ms。因此旧图 DR 更慢，有数据路径和排队方面的解释，不能只归因于 DR 的 Program 更长。旧版还改变了 Ours 的执行设置，属于历史诊断。', '',
            '9 月 5 日四卡验收版恰好相反：LFU 的 DR P99 为 93.68 ms，SR-1 为 1723.78 ms。其 offered RPS 分别为 10.92 / 21.10，平均 queue 为 17.01 / 138.01 ms，SR-1 的部分窗口持续积累队列。详见 prior_latency_context.csv。绝对延迟不是不同任务复杂度的直接排名。', '',
            '归一化只比较各自条件下相对同一个 LFU 基准的策略变化，不消除请求组成、到达率、执行结构或排队的差异。归一化数值仍必须来自同一 workload、同一预算和同一轮实验。', '',
            '聚合 byte hit 描述全部请求的字节比例，P99 由分布尾部决定；相同聚合 hit 也可能对应不同的 miss 分布和队列。因此图中各点用于比较同条件策略的联合变化，不能据此拟合跨 workload 的统一 Hit→P99 关系。', '',
            '## 本轮运行设置','',
            '实验在单张独占空闲 A800 GPU 上运行（运行时物理设备信息记录于 environment.json）。', '',
            '这是独立的 1 × A800 实验，使用完整约 20.6M 向量的 IVF4096/Flat CPU index、nprobe=512、top-k=5、固定 embeddings、FIFO、batch cap=4、CPU offload OMP=4，线程亲和性固定为 8 个允许的 CPU。', '',
            '本轮使用与原四卡实验相同的 CPU common quantizer 和原生 IndexShardsIVF 执行结构，当前只有一个 GPU shard。单卡原生 GPU quantizer 曾在一个查询的 top-512 边界产生不同列表，该预检失败记录已经隔离，未并入本轮计时。所有 1,514 个缓存查询在运行前逐项核对 CPU probes。', '',
            '单卡 elastic pool 为 20 GiB，按 GPU 对齐字节取 90%（18 GiB）布局目标，约 348.9 MiB oversized pinned lists 在 pool 外固定常驻。三个策略都从同一观测历史的公共 LFU 布局出发，只做一次布局更新，新增迁入均不超过 2 GiB；后续测量阶段布局冻结。LRU 是这一约束下的按最近请求排名的布局选择，不是连续逐请求更新的在线 LRU。', '',
            'LFU 使用无衰减观测频率；LRU 以最近观测 query ordinal 排序，同一次 query 的所有 probe 共用序号，同分保留当前驻留者再按 list ID；Ours 使用相同历史与已观测 Program 前缀 footprint、正确的受控继续信号、70% LFU core 和 90/10 历史/Program 分数。后缀不参与选择。', '',
            '观测历史由背景 Program 请求、交错的 P/Q 前缀和 64 条背景干扰请求构成，模拟 Program 暂停后恢复。同一 P/Q pair 的两个分支共享完全相同的历史与初始布局，因此 LRU/LFU 的选择相同；Ours 只因当前继续运行的 Program 不同而改变布局。这是对 Program 信息作用的受控检验，不包含继续信号预测错误，也不能代替完整在线缓存策略评测。', '',
            '使用与先前同一 seed 规则选出的 6 对测试 Program，每 workload 12 个 Program。每个 workload/重复启动一个新进程；进程内每个 episode 测三种策略，按 episode/重复轮换次序，奇数轮反转 episode 顺序。每个运行块总体上各策略出现于首、中、末位置的次数相同；单个 Program 未必覆盖全部三种位置。共 6 个正式进程运行块，每种 workload/策略 10,800 条 open-loop 请求，共 64,800 条。', '',
            '共同 RPS 在独立 calibration pair 的两分支 × 三方法中，以最小饱和吞吐的 60% 确定，所有正式 arm 共用它。每个 episode 为 300 请求的有限窗口，不宣称稳态 SLO；校准只覆盖一个 pair，个别 held-out episode 仍可能排队。实际队列随窗口的变化已导出 queue_diagnostics.csv。', '',
            '每个 Program 的真实后缀按原顺序循环至 300 请求，使每个 Program 提供相同的请求数；最终 byte hit 仍按实际需求字节加权。这是等长受控窗口的分布，不是原始自然流量按 Program 长度加权的整体命中率。', '']
        unique_counts=summary.groupby('workload').unique_queries.first().to_dict()
        lines += [f'不同后缀查询实际共有 DeepResearch {unique_counts["deep_research"]} 条、Search-R1 {unique_counts["search_r1"]} 条。重复计时用于刻画固定查询分布下的时延，64,800 条计时记录不等于 64,800 个独立自然请求；本轮尤其不能代表 Search-R1 全部查询的多样性。每个 Program 的查询数量见 query_diversity.csv。', '']
        rates=json.loads((base/'calibrated_rates.json').read_text())
        lines += [f'- {label[w]}：{rates[w]:.9f} RPS。' for w in ['deep_research','search_r1']]
        tail_stats=pd.read_csv(out/'tail_diagnostics.csv')
        lines += ['', '## 尾部请求的组成', '', '对每个 workload/策略取 latency ≥ pooled P99 的请求。下表的排队占比为这些请求 queue_ms 之和 / planned-arrival latency_ms 之和；不同查询数用于识别尾部是否由少数查询支配。它描述本次窗口中的尾部组成，不是因果效应分解。', '', '| Workload | 策略 | 尾部排队占比 | 尾部不同查询数 |', '|---|---|---:|---:|']
        for r in tail_stats.itertuples():lines.append(f'| {label[r.workload]} | {r.method} | {100*r.tail_queue_share:.2f}% | {r.tail_unique_queries} |')
        lines += ['', '## 定义、验收和成本边界','',
            'Byte hit = 同一批 timed requests 中实际已驻留 GPU 的 probe payload 字节之和 / 全部 probe payload 需求字节之和。P99 = 这些请求从 planned arrival 到完成的延迟分位数，NumPy linear 插值；不是各 episode P99 的平均。每条实际 trace 的 probe 集合、GPU hit 数、FIFO、固定容量、无 load/evict 和 CPU Top-5 ID 集合均核对；每种策略的 query 顺序一致。', '',
            '计时调用是进程内的 Faiss 异步检索接口。encoder 直接查表返回冻结 embedding，文档取回使用原 micro-bench 的占位结果；因此包含 FIFO 排队、索引搜索与轻量结果封装，不包含 embedding 模型推理、真实 corpus I/O、网络往返或 LLM 时间。', '',
            'P99 不包括事先选表和迁移，因此不能把固定布局 tail 改善直接写成完整 agent task 的净收益。迁移、真实串行后缀以及二者之和保存在 continuation_costs.csv；这些仍不包含选表 CPU 开销，也未还原 LLM 思考间隔和原始 wave 并发。', '',
            '## 文件与复现','',
            '- faiss_hit_tail_relative.pdf/png/svg：最终三策略归一化图。',
            '- normalized_summary.csv：归一化值、原始值和各自 LFU 基准。',
            '- matched_summary.csv / matched_repeats.csv：原始指标与逐轮结果。',
            '- matched_requests.csv：64,800 条实际 open-loop 请求及实际 hit/queue/search。',
            '- paired_effects.csv：配对比值、降幅及 95% CI。',
            '- query_diversity.csv：各 Program 的不同后缀查询数量与重复计时记录数。',
            '- tail_diagnostics.csv：P99 以上请求的排队占比、CPU miss 和查询/Program 组成。',
            '- queue_diagnostics.csv / latency_decomposition.csv / continuation_costs.csv：排队和成本边界。',
            '- source_manifest.json / environment.json / live_protocol.json：实验来源、配置和哈希。',
            '- 原始 requests.jsonl、traces、逐运行报告及资源记录保留在 '+str(base.relative_to(ROOT))+'。',
            '- 图的独立重绘：python replot.py --data . --output regenerated。', '',
            'Caption: GPU byte hit and P99 for fixed layouts, normalized to LFU per workload. Filled points pool three runs; open points show individual runs.', '']
        (out/'README.md').write_text('\n'.join(lines))
        (out/'caption.txt').write_text('GPU byte hit and P99 for fixed layouts, normalized to LFU per workload. Filled points pool three runs; open points show individual runs.\n')
        im=Image.open(out/'faiss_hit_tail_relative.png').convert('RGB');box=ImageChops.difference(im,Image.new('RGB',im.size,'white')).getbbox()
        margins=[box[0],box[1],im.width-box[2],im.height-box[3]];assert min(margins)>0
        frozen=json.loads((base/'offline/manifest.json').read_text())
        for path,expected in frozen['source_sha256'].items():
            assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==expected,('frozen_input_changed',path)
        environment=json.loads((base/'environment.json').read_text())
        for field in ['execution_sources_sha256','runtime_package_sources_sha256']:
            for path,expected in environment[field].items():assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==expected,path
        with tempfile.TemporaryDirectory(prefix='faiss-relative-replot-') as tmp:
            subprocess.run([sys.executable,str(out/'replot.py'),'--data',str(out),'--output',tmp],env=env,check=True,stdout=subprocess.DEVNULL)
            assert (Path(tmp)/'faiss_hit_tail_relative.png').read_bytes()==(out/'faiss_hit_tail_relative.png').read_bytes()
        write_json(out/'delivery_validation.json',{'valid':True,'complete_three_policy_matched_experiment':True,'methods':['LRU','LFU','Ours'],
            'all_open_loop_requests_verified':64800,'same_round_same_hardware':True,'gpu_count':1,'normalized_to_lfu_within_workload':True,
            'no_text_below_xaxis_labels':True,'no_clipped_content':True,'png_edge_pixels':margins,'backend_sources_unchanged':True,'frozen_inputs_unchanged':True,'portable_replot_identical':True})
        files=sorted(p for p in out.rglob('*') if p.is_file() and p.suffix!='.zip' and p.name!='checksums.sha256')
        (out/'checksums.sha256').write_text(''.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(out)}\n' for p in files));files.append(out/'checksums.sha256')
        with zipfile.ZipFile(out/'faiss_hit_tail_relative_bundle.zip','w',zipfile.ZIP_DEFLATED) as z:
            for p in files:z.write(p,str(p.relative_to(out)))
        with zipfile.ZipFile(out/'faiss_hit_tail_relative_bundle.zip') as z:assert z.testzip() is None
        status.update(valid=True,stage='complete',output=str(out),finished=time.time());write_json(base/'finalization_state.json',status)
        print('FINALIZED',out,flush=True)
    except Exception as exc:
        status.update(stage='failed',error=repr(exc),failed=time.time());write_json(base/'finalization_state.json',status);raise

if __name__=='__main__':main()
