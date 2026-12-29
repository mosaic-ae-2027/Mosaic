# Faiss continuation-information microbenchmark

本实验把问题限定为：**两个受控世界拥有同一对 Program 的观测历史和相同 GPU cache，此刻得知哪个 Program 还会继续，是否足以改变值得保留的 IVF lists，并改善后续检索？** 结果目录为 `results/faiss_program_aware/20260905/`。它是基于真实查询的受控分叉实验，生命周期信号由实验驱动提供；不是一份真实 AMS 调度轨迹，也不把重复计时解释为新的独立 Program。

## 相比原实验的改进

- 输入范围固定：DeepResearch 来自原先成功 trace 中具有至少 12 个完整 retrieval waves 的 38 个 Program，截取每个的前 12 waves，以前 4 waves 为 prefix、后 8 waves 为 suffix；Search-R1 为原先 243 个至少两次检索的 Program，每个 2–4 queries，以第一个 query 为 prefix。单次检索和更短 DeepResearch 任务未覆盖。
- Background、calibration、test 按 Program 划分，固定 seed。DeepResearch 为 8/6/24 个 Program；Search-R1 为 49/48/146 个。测试后缀不进入历史、footprint 或参数选择。背景与测试后缀也不存在完全相同的 query 字符串。
- 同一 P/Q 的观测前缀和干扰请求只产生一个公共状态。两个世界分别是 P 继续、Q 结束，以及 Q 继续、P 结束。两个分支的历史基线布局和屏蔽生命周期布局完全相同；正确与错配生命周期的布局恰好互换。
- 用相同预算、相同选表实现、相同 CPU/GPU 数据通路，只改变输入信息。历史基线在 calibration 上从 7 种 LFU/LRU/window 设置中选择，两类 workload 均选出无衰减 LFU。
- 10/20 GiB 是四卡 elastic pool 总量；统一保留 10% allocator 余量，即选表最多使用 9/18 GiB。按 GPU 实际向量对齐后的字节计容量，按逻辑 IVF payload 字节计 byte hit。5 个超过 64 MiB 的 pinned lists 合计约 348.9 MiB，始终在 pool 外常驻，所有对照相同。GPU temporary memory、CUDA context 也不计入上述 elastic pool。
- 每个 shard 新装载不超过 512 MiB，总计不超过 2 GiB。公共状态先取历史基线的当前最优布局，历史基线因此无需迁移；Program-aware 必须用后缀收益偿付新增迁移。
- 正式 GPU 实验采用相同 FIFO scheduler、nprobe=512、top-k=5、batch 上限 4 和每 shard 4 个 CPU offload 线程。预检发现 engine 配置只修改主线程，原生 WorkerThread 仍继承 OMP_NUM_THREADS=1。现同时固定进程环境和 engine cap 为 4，使用同一 Faiss 原生 ThreadedIndex/IndexIVF 路径直接记录每个 worker 的实际 team=4。此前所有 live 数据保留于 preflight_worker_omp1/ 并从最终分析排除，重新进行全部校准与 live 对照。诊断见 omp_diagnostics/，变更见 runtime_amendment.json。
- 每个 workload 的 live 子集为 seed 排序后的前 6 个测试 pair，共 12 个 Program；在读取新实验结果前固定 20 GiB 和 64 个干扰请求。每 arm 三个独立进程，Latin square 轮换 arm 顺序，第二次重复反转 episode 顺序。
- 先按真实 query 顺序串行执行后缀一次并单独计迁移（未还原 wave 内并发和 LLM 思考间隔），再测单请求延迟，再以固定到达率重复后缀 300 次测延迟分布。RPS 由独立 calibration pair 的六个「分支 × arm」饱和吞吐最小值乘 0.6 得到，同一 workload 所有 arm 使用同一到达率。请求延迟从计划到达时刻算起，记录实际提交延迟，避免仅使用闭环计时。
- 全量重算 coarse probes：旧缓存使用大 BLAS batch，真实执行 batch ≤ 4；1,514 个查询中有 16 个在 top-512 边界换了一个 list。`prepare_probes.py` 用相同 Faiss CPU quantizer、batch=4 生成独立新缓存，旧输入不改动。修正前结果保留于 `offline_before_quantizer_fix/`。
- 每次请求与 CPU IVF 的 Top-5 ID 集合对照；逐请求核对 probe 集合、真实 GPU 命中数量、固定布局、FIFO scheduler 和 pool 容量。校验 centroid 的 512 个 list 集合，允许近似相等距离造成的集合内顺序置换。

## 四个信息对照

| Arm | 历史访问 | 每 Program footprint | 继续/结束信号 |
|---|---|---|---|
| history | 有，calibration 选出的 LFU | 无 | 无 |
| session | 有 | P 与 Q 两份等权汇总 | 屏蔽 |
| program | 有 | 仅继续的 Program | 正确 |
| wrong_program | 有 | 仅结束的 Program | 对调 |

`session/program/wrong_program` 采用同一规则：先用 LFU 填 70% 核心区域，再按 `0.9 × log-normalized frequency + 0.1 × log-normalized footprint` 排序填剩余空间。footprint 仅来自已观测前缀，EWMA alpha=0.3。`wrong_program` 是离线负对照；live 实测 history/session/program 三种。

## 复现

已有 index、查询缓存、`inputs/activation_runtime_batch4.npz` 和工作树 Faiss 构建为输入，不下载模型或修改服务代码。无需 sudo。运行需要空闲的四张 A800 和足够 host RAM。使用新的结果目录，避免覆盖既有实验。

```bash
python3 experiments/faiss_program_aware/pipeline.py --base results/faiss_program_aware/NEW_RUN
```

`pipeline.py` 会先记录环境、验证原生 OpenMP team，并自动启动只读资源监测，最后生成报告和图。`suite.py` 顺序使用四张 GPU，某个子运行失败即停止，不把不完整数据并入结果。每个进程通过已有的 `faiss_microbench_shm_namespace` shim 使用独立共享内存名称，不调整其他 Faiss/AMS 服务的 pool。`environment.json`、`offline/manifest.json`、`live_protocol.json`、各进程 `runtime.json` 记录配置、输入和代码来源。

## 结果解释边界

这里的 held-out 是本次实验内部按 Program 互斥的划分；原始 trace 已在先前 session 中被探索和审计，不是从未接触的外部测试集。新实验冻结策略、划分和布局，仍需新采集数据验证跨数据集推广。

每个 episode 只允许一次继续前的布局更新，后缀阶段各 arm 均冻结布局。本实验不比较持续逐请求更新的在线 LFU/Program-aware 策略，也不能从重复计时推断在线收益不会衰减。

离线统计每个 Program 内按 payload 字节加权，再对 Program 等权平均；95% bootstrap CI 以 P/Q pair 为重采样单位，共 10,000 次。6 个预算/干扰条件共享同一批 Program，不算成 6 倍独立样本。正式 live 每 workload 每 arm 有 10,800 个 open-loop 请求，但只有 6 个独立 pair 和 3 次计时重复。P99 是该固定子集的运行时尾部，不是对总体 Program 分布的高精度估计。到达率由一个独立 calibration pair 确定，部分 held-out episode 仍可能在此到达率下积累队列；因此这是每个 300 请求窗口内的 P99，不是稳态 SLO。`11_queue_evolution` 是事后检查队列增长的图，不用于重选负载。

迁移从真实 common layout 增量 evict/load，计入真实后缀的 completion time；每个 episode 的完整公共布局恢复是实验 setup，单独记录，不计入在线迁移。选表在测量前完成，所以 net completion **不包含 Python 选表 CPU 开销**。同一组 observed-history 请求在两个分支中做相同预热；CPU reference 查询也在测量前执行，本实验不宣称冷 CPU page cache。CPU scan MiB 是被探测的 nonresident list payload 需求估计，不是内存带宽计数器或 PCIe 传输量。

分叉实验能证明：在这些真实查询前缀对应的受控生命周期分叉中，继续/结束信息有可测的增量价值；单靠完全相同的历史无法辨别两个分支。它不证明所有 Program-aware 算法都优于任何历史算法，不证明 production 系统总能及时、准确提供 liveness，也不证明完整 agent task 的端到端收益。需要生产 AMS trace 验证信号时效、错误率、并发和实际未来请求量。

最终报告还单独测量选表 CPU 开销，并同时给出 LFU 可以完全跳过无变化更新的更强成本参考。`08_lead_time_projection` 使用实测部件耗时和理想重叠假设；`10_liveness_accuracy_projection` 使用随机标签翻转的期望模型，两者均不能解释为额外实测端到端实验。

验收完成后可打包全部图、CSV、最终原始 trace、实验代码和小型输入（不含大索引与运行环境）：

```bash
python3 experiments/faiss_program_aware/package_results.py --base results/faiss_program_aware/NEW_RUN
```
