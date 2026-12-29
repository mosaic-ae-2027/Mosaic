#!/usr/bin/env python3
"""Generate the Chinese report from accepted data, without hard-coded outcomes."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from offline import write_json, write_csv
p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);a=p.parse_args();base=a.base.resolve();analysis=base/'analysis'
def csv_rows(name):return list(csv.DictReader((analysis/name).open()))
def get(rows,**kw):return next(r for r in rows if all(str(r[k])==str(v) for k,v in kw.items()))
means=csv_rows('offline_means.csv');effects=csv_rows('offline_paired_effects.csv');lat=csv_rows('live_latency.csv');tails=csv_rows('live_pooled_tail_bootstrap.csv');costs=csv_rows('live_migration.csv');selection=csv_rows('selection_cost.csv');queue=csv_rows('open_loop_window_summary.csv');cost_ci=csv_rows('paired_continuation_costs.csv')
trace=json.loads((base/'live_trace_validation.json').read_text());assert trace['valid']
validation=json.loads((base/'validation.json').read_text());assert validation['valid']
index_before=json.loads((base/'index_stat_before.json').read_text());index_stat=Path(index_before['path']).stat()
assert index_stat.st_size==index_before['size'] and index_stat.st_mtime_ns==index_before['mtime_ns'], 'Input index changed during experiments'
acceptance=json.loads((analysis/'live_acceptance.json').read_text());assert acceptance['valid']
assert json.loads((base/'omp_diagnostics/validation.json').read_text())['valid']
assert json.loads((base/'provenance_validation.json').read_text())['valid']
resource=[json.loads(line) for line in (base/'resource_samples.jsonl').read_text().splitlines()]
contamination=[r for r in resource if r['unexpected_gpu_pids'] and r['pipeline_stage']=='suite.py']
assert not contamination, 'Competing GPU process samples need manual investigation'
suite=json.loads((base/'suite_state.json').read_text())
assert max(r['ts'] for r in resource)>=suite['finished']-60, 'Resource monitoring ended before the GPU suite'
thread_note='- 进程环境 OMP_NUM_THREADS、主线程及 engine cap 同时固定为 4。相同 Faiss 原生 ThreadedIndex/IndexIVF 路径记录四个 worker 的实际 OpenMP team 均为 4；诊断见 omp_diagnostics/。'
if (base/'preflight_worker_omp1').exists():thread_note+=' 此前仅修改主线程 cap 时，worker 仍继承环境值 1；三次完成的 preliminary live 运行和中断记录均已隔离，重新进行了全部最终校准与 live 对照。未修改生产 Faiss 代码。详见 runtime_amendment.json。'
wn={'deep_research':'DeepResearch','search_r1':'Search-R1'}
an={'history':'History LFU','session':'Session（屏蔽 liveness）','program':'Program-aware','wrong_program':'错误 liveness'}
lines=['# Program-aware Faiss Microbench：完成报告','',
'本实验评估：在观测历史和公共 GPU cache 相同的两个世界中，知道哪个 Program 继续、哪个结束，能否改进 IVF list 驻留和实际检索延迟。生命周期信号由受控分叉驱动提供，查询前后缀来自既有真实 trace。每个 episode 在继续前只做一次布局决策，随后所有对照都冻结布局；它评估这次决策的价值，没有比较后续持续逐请求更新的在线 cache 策略。','',
'## 1. 命中率：额外信息是否有用','',
'Cache Hit 表示被 probe 的 IVF list payload 中，在检索开始时已驻留 GPU 的字节比例。DeepResearch 源数据来自原先成功 trace 中具有至少 12 个完整 retrieval waves 的 Program，仅使用前 12 waves（4 个 prefix + 8 个 suffix）；Search-R1 源数据限定至少两次检索，每个 2–4 个 query。单次检索和较短 DeepResearch 任务未覆盖。','', '主条件在测试前固定为四卡合计 20 GiB elastic pool、64 个干扰请求。所有策略按实际对齐后的 GPU 字节控制容量，统一最多使用 18 GiB，其余为 allocator 余量；5 个 oversized pinned lists 约 348.9 MiB 在 pool 外恒定常驻。下表为全量 held-out Program 的 byte hit rate；每 Program 内按需求字节加权，再对 Program 等权平均。','',
'| Workload | LFU | 屏蔽 liveness | Program-aware | 错误 liveness |', '|---|---:|---:|---:|---:|']
for w in wn:
 row=[get(means,workload=w,budget_gib=20,interference=64,arm=arm) for arm in ['history','session','program','wrong_program']]
 lines.append('| '+wn[w]+' | '+' | '.join(f"{float(r['byte_hit'])*100:.2f}%" for r in row)+' |')
lines+=['','第一个尚未见过的 query（Search-R1）或 wave（DeepResearch）的命中率如下。此时历史策略还没有机会利用该次返回产生的新访问统计。','',
'| Workload | LFU | 屏蔽 liveness | Program-aware | 错误 liveness |','|---|---:|---:|---:|---:|']
for w in wn:
 rr=[get(means,workload=w,budget_gib=20,interference=64,arm=arm) for arm in ['history','session','program','wrong_program']]
 lines.append('| '+wn[w]+' | '+' | '.join(f"{float(r['first_return_byte_hit'])*100:.2f}%" for r in rr)+' |')
lines+=['','以下置信区间采用 10,000 次 paired bootstrap，将同一 P/Q 的两个分支一起重采样。DeepResearch 有 12 个独立 pair（24 个 Program），Search-R1 有 73 个（146 个 Program）。','',
'| Workload | Program-aware 对照 | Byte hit 增益（百分点） | 95% CI |','|---|---|---:|---:|']
for w in wn:
 for c in ['history','session','wrong_program']:
  r=get(effects,workload=w,budget_gib=20,interference=64,arm='program',comparator=c,metric='byte_hit')
  lines.append(f"| {wn[w]} | {an[c]} | {float(r['mean']):+.2f} | [{float(r['low']):.2f}, {float(r['high']):.2f}] |")
lines+=['','与 LFU 的差异包含“Program 分组 + 生命周期”信息价值；与 Session 的差异更直接隔离继续/结束信号。错误 liveness 的对照使用完全相同的选表规则，只将两个分支的标签对调。','',
'![Cache hit](analysis/01_cache_hit.png)','', '![Information ablation](analysis/02_information_ablation.png)','',
'![Same-history forks](analysis/03_same_history_forks.png)','', '事后补充分析允许参考方案从 LFU、屏蔽 liveness、P-layout、Q-layout 四个冻结候选中，用真实后缀选出最好的一个，但两个世界必须共用这个固定选择。结果如下；这只是四个候选内的强参考，不是所有可行布局上的最优性界。后缀没有用于实际 cache policy 或 live 子集选择。','', '![Best fixed candidate](analysis/09_best_fixed_candidate.png)','',
'![Liveness sensitivity](analysis/10_liveness_accuracy_projection.png)','', '上图根据正确/错配布局作独立随机标签翻转的离线期望推算，不是实测生产信号准确率；它说明提供 liveness 还需要保证信息质量。','', '## 2. Tail latency：同一个执行器的真实 GPU 测量','',
'使用 4 × A800、同一 Faiss FIFO scheduler、nprobe=512、top-k=5、batch 上限 4、每 shard 4 个 CPU fallback 线程。每 workload 使用 seed 排序前 6 个测试 pair，三种 arm 各运行三个独立进程；共 18 个正式进程。每个 Program 的布局保持固定，先按真实后缀的 query 顺序逐条串行执行一次，再进行单请求和 open-loop 重复计时。这里未还原 DeepResearch wave 内的并发与 LLM 思考间隔，因此后缀成本是串行检索成本，不是原始 agent trace 的完成时间。open-loop 延迟从计划到达时刻计算，包含提交滞后。','',
'| Workload | 对照 | 固定 RPS | Open-loop P95 | Open-loop P99 | 请求数 |','|---|---|---:|---:|---:|---:|']
for w in wn:
 for arm in ['history','session','program']:
  r=get(lat,workload=w,arm=arm,phase='open_loop')
  lines.append(f"| {wn[w]} | {an[arm]} | {float(r['rps']):.3f} | {float(r['p95_ms']):.2f} ms | {float(r['p99_ms']):.2f} ms | {r['requests']} |")
lines+=['','RPS 取独立 calibration pair 的六个「分支 × arm」饱和吞吐最小值的 60%，没有按测试结果挑负载。两个 workload 可以有不同 RPS，同一 workload 的三种 arm 到达率完全相同。','',
'| Workload | Program-aware 的 P99 降幅 | 95% paired CI |','|---|---|---:|']
for w in wn:
 for comparator in ['history','session']:
  r=get(tails,workload=w,phase='open_loop',quantile=99,comparator=comparator)
  lines.append(f"| {wn[w]} vs {an[comparator]} | {float(r['reduction_percent']):+.2f}% | [{float(r['reduction_ci_low_percent']):.2f}%, {float(r['reduction_ci_high_percent']):.2f}%] |")
lines+=['','正值表示延迟下降；CI 跨 0 时，不宣称总体尾延迟改善已被确认。这里对 6 个 pair 和 3 次运行重复作配对分层 bootstrap，统计的是 pooled P99 的差异。重复请求只增加运行时采样，不能当成新的独立 Program。','',
'![Tail latency](analysis/04_tail_latency.png)','', '![Tail survival](analysis/05_latency_survival.png)','', '![Latency decomposition](analysis/07_latency_decomposition.png)','',
'![Queue evolution](analysis/11_queue_evolution.png)','', '排队增长图是事后诊断，没有用于修改到达率或挑选 episode。calibration 只有一个独立 pair；统一负载并不保证每个 held-out Program 都低于饱和点。若某些 episode 随请求序号持续积累队列，open-loop P99 表示这个 300 请求有限窗口里的尾部，不能解释为稳态延迟或长期可持续 SLO；其改善也可能包含排队放大效应。图 4 中的单 outstanding request 对照和图 7 的实际 search 时间帮助区分这些因素。','', '## 3. 迁移与选表：收益能否覆盖成本','',
'每次真实迁移最多新装载 2 GiB（每卡 512 MiB）。公共状态已经是历史 LFU 当前布局，因此 LFU 无需迁入数据；其他 arm 从同一状态做增量 evict/load。表中迁移时间包含布局提交与同步，LFU 也记录了实际执行的无变化提交开销。完整公共布局恢复属于实验 setup，未计入在线迁移，耗时另存于原始报告。下表对 live Program 等权平均，再合并三次运行。','',
'| Workload | 对照 | 新装载 MiB | 迁移 ms | 后缀执行 ms | 迁移 + 后缀 ms | 独立测得选表 ms |','|---|---|---:|---:|---:|---:|---:|']
serial=[]
for w in wn:
 for arm in ['history','session','program']:
  r=get(costs,workload=w,arm=arm)
  t=float(np.mean([float(x['median_selection_ms']) for x in selection if x['workload']==w and x['arm']==arm]))
  total=float(r['mean_continuation_including_move_ms'])+t
  serial.append({'workload':w,'arm':arm,'mean_selection_ms':t,'serial_selection_move_suffix_ms':total})
  lines.append(f"| {wn[w]} | {an[arm]} | {float(r['mean_added_mib']):.1f} | {float(r['mean_migration_ms']):.2f} | {float(r['mean_continuation_ms']):.2f} | {float(r['mean_continuation_including_move_ms']):.2f} | {t:.2f} |")
write_csv(analysis/'serial_cost_estimate.csv',serial)
lines+=['', '实测布局更新 + 真实后缀的平均总耗时，另按 6 个 pair 和 3 个运行 block 做 10,000 次配对 bootstrap：', '']
for w in wn:
 r=get(cost_ci,workload=w,definition='measured_move_and_suffix')
 lines.append(f"- {wn[w]}：Program-aware 相对 LFU 的耗时降幅 {float(r['reduction_percent']):+.2f}%，95% CI [{float(r['reduction_ci_low_percent']):.2f}%, {float(r['reduction_ci_high_percent']):.2f}%]。正值为节省，跨 0 表示净改善未确认。")
lines+=['','选表耗时在全部 GPU 实验结束后，使用与 Faiss executor 相同的 Python 环境单独测量，每个冻结布局重复 10 次，输入为已经维护好的 frequency/footprint。驻留 ID 使用 set 加速查找，计时包括 set 构造，所有输出必须与冻结布局逐项一致；原 list 查找版本另存于 selection_cost_reference.csv。它没有插入检索请求计时；将它与迁移、后缀相加，是串行执行的成本估计。以下数字不能解释为额外实测端到端 trace。','']
for w in wn:
 h=get(serial,workload=w,arm='history');p=get(serial,workload=w,arm='program');reduction=100*(1-p['serial_selection_move_suffix_ms']/h['serial_selection_move_suffix_ms'])
 lines.append(f"- {wn[w]}：串行成本估计 LFU {h['serial_selection_move_suffix_ms']:.2f} ms，Program-aware {p['serial_selection_move_suffix_ms']:.2f} ms，变化为 {reduction:+.2f}%（正值为降低）。")
 h_free=float(get(costs,workload=w,arm='history')['mean_continuation_ms'])
 free_reduction=100*(1-p['serial_selection_move_suffix_ms']/h_free)
 lines.append(f"  若 LFU 跳过重新选表与无变化提交，直接沿用公共布局，其基线为 {h_free:.2f} ms，Program-aware 相对这一更强基线的串行成本变化为 {free_reduction:+.2f}%。")
lines+=['','![Migration amortization](analysis/06_migration_amortization.png)','',
'若短后缀的命中率有所提高，但迁移和选表超过节省的执行时间，应据此限制主动装载，而不能用 repeated timing 的收益掩盖真实后缀的亏损。','',
'![Lead-time projection](analysis/08_lead_time_projection.png)','', '上图是将实测选表、迁移、后缀耗时代入理想重叠模型的推算，未实测并发计算。LFU 直接沿用公共布局，只计算后缀执行时间，不收取额外信号处理成本。它说明验证生产信号的提前量为什么重要，不能作为并发端到端加速结果。','', '## 4. 实验完整性与已修复问题','',
'- Background/calibration/test 按 Program 互斥；背景与测试后缀没有完全相同的 query 字符串。修改测试后缀不会改变前缀阶段的选择。',
f"- 独立逐项重算 {validation['episode_arm_metrics_recomputed']} 条命中率记录，最大误差 {validation['max_hit_error']}；510 个 fork 条件的公共历史、公共 cache 和屏蔽标签布局均一致，正确/错误标签的布局严格互换。",
f"- 所有正式请求执行 CPU Top-5 ID 集合一致性检查；另有 {trace['requests_verified']} 条实际 trace 通过 probe、GPU resident hit、固定容量和 FIFO 检查。",
'- 旧 coarse-probe 缓存使用大 BLAS batch，16/1514 个查询在 top-512 边界发生 1 个 list 的舍入差异。已在正式测试前使用实际 batch=4 重建全部缓存，重算布局和校准；未放宽 probe 集合一致性校验。',
thread_note,
f"- 资源监测获得 {len(resource)} 次只读采样，在正式 suite 期间没有发现其他 GPU 计算进程。GPU 频率未锁定，因此运行顺序已轮换，仍保留硬件时序噪声的可能。",
'- 未使用 sudo，未修改生产检索代码；每个 Faiss 进程使用独立共享内存 namespace。','',
'## 5. 能支持的结论与后续实验','',
'该实验直接检验“历史状态相同，但正确下一步可能不同”的情况。正确信号相对屏蔽/错配信号的增量，说明 liveness 中包含历史统计无法辨别的分支信息。它支持将 Program 状态作为 cache policy 的输入；不构成任何历史策略都无法达到同样平均性能的最优性证明。','',
'实测 Tail latency 与真实后缀成本应分别判断：前者反映固定驻留集合对数据通路的影响，后者决定一次 Program-aware 决策是否值得实施。短 Program、错误或过期 liveness、足够大的 cache 都可能降低或消除收益。','',
'没有对比拿到当前 query 后再进行 query-aware admission/prefetch 的方案；受控分叉隔离的是新 query 尚未可见时的 Program 信息价值，不能据此宣称优于后者。','', 'held-out 指本次实验内部按 Program 互斥的划分；同一原始 trace 已用于先前 session 的探索和审计，不是从未接触过的外部数据集。本次冻结参数与布局可以避免当前测试后缀参与选择，但不能消除历史研究过程带来的数据集适应。还需要用新采集的 trace 和生产 AMS 的带时间戳事件验证信号是否足够准确、提前，以及多 Program 并发下的真实到达过程。本队列还条件化在 prefix 后确实存在 retrieval suffix，没有包括仍 active 但以后不再检索的任务。当前受控分叉是等概率的继续/结束世界，live 一次仅评价一个分支；cached embedding、RAM-resident index、相同预热和重复后缀也限制了对完整 agent task 延迟的外推。DeepResearch 原始 eligible Program 较少，live 又只有 6 个独立 pair，不能将 10,800 次 timing 当作 10,800 个任务。','',
'## 产物与复现','',
'- `analysis/01..11_*.png/.pdf/.svg`：可查看、投稿排版或继续编辑的图。',
'- `offline/episode_metrics.csv`、`analysis/*.csv`：原始布局指标、置信区间与延迟统计。',
'- `live/*/requests.jsonl`、`live/*/traces/`、各 run 的 `report.json`：逐请求数据与验收记录。',
'- 复现入口：仓库 `experiments/faiss_program_aware/README.md`；核心为 `offline.py`、`live.py`、`suite.py`、`verify_live.py`、`analyze.py`、`tail_statistics.py`。','']
(base/'REPORT.md').write_text('\n'.join(lines))
write_json(base/'accepted_result.json',{'valid':True,'offline':True,'live':True,'trace_verified_requests':trace['requests_verified'],
 'formal_runs':18,'open_loop_requests_per_workload_arm':10800,'independent_test_programs':170,
 'live_independent_pairs_per_workload':6,'gpu_resource_samples':len(resource),'unexpected_gpu_process_samples':len(contamination),
 'report':'REPORT.md','figures':'analysis/'})
print('REPORT_COMPLETE',base/'REPORT.md')
