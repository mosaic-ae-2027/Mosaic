# OpenCode agent team for SWE-bench

这个场景直接运行官方 OpenCode（固定验证版本 `1.18.5`），让一个主 agent 调用三个独立
subagent 处理 SWE-Bench Lite：

- `swe-lead`：唯一允许修改代码的主 agent；
- `investigator`：只读定位根因；
- `patch-planner`：只读制定补丁和测试计划；
- `reviewer`：只读审查最终 diff。

四个角色分别配置模型，因此既可以全部使用 `deepseek-v4-pro` 做基线，也可以组成真正的异构
team。它不是 Python 中模拟的“多角色提示词”：subagent 由 OpenCode 的原生 `task` 工具启动，
各自拥有独立的 OpenCode session。

## 上下文怎样变化

OpenCode 的同一个 session 通常把新 user/assistant/tool 消息追加到下一次模型请求的
`messages` 后面，但并不承诺永远保持纯追加：

1. 主 agent 与每个 subagent 的 session 相互独立。创建 subagent 时只传委派任务及其角色
   prompt，不复制主 agent 的完整历史；subagent 的最终结果作为 `task` 工具结果回到主 session。
2. 同一 session 达到上下文阈值时会执行 compaction。旧消息可能被摘要替换，因此请求前缀会
   改写，而不是继续无限追加。
3. 工具输出还可能在进入模型前被截断；provider transform 也会规范化消息。
4. OpenCode 会在非 OpenCode provider 请求上发送 `X-Session-Id`、`x-session-affinity`；
   子 session 还发送 `x-parent-session-id`。

本场景的 `trace.json` 会对每个 OpenCode session 保存每轮完整请求、每条消息的 SHA-256、
公共前缀长度和以下 transition：

- `append_only`：上一轮 messages 是本轮的完整前缀；
- `unchanged`；
- `rewritten_or_trimmed`：发生摘要、裁剪或其他前缀改写；
- `first_request`。

因此可以用真实轨迹直接验证某个 OpenCode 版本和模型组合的上下文行为，而不依赖推测。

## 安装

```bash
cd agent_playground/opencode-agent-team
python -m venv .venv
. .venv/bin/activate
pip install -e '.[dev]'
./scripts/install_opencode.sh
export OPENCODE_BIN="$PWD/.opencode/node_modules/.bin/opencode"
```

API key 从 `.env` 读取，默认变量是本仓库已有的 `API_KEY`，不会写入生成的 OpenCode 配置或轨迹：

```dotenv
API_KEY=...
```

## SWE-Bench Lite

使用给定 Infini endpoint 和本地镜像目录运行多个实例；`--workers` 控制同时运行的正式
Docker SWE task 数量，`--task-rps` 可选地控制任务提交到线程池的速率：

```bash
opencode-agent-team \
  --env-file ../../.env \
  --base-url https://api.example.com/maas/v1 \
  --dataset princeton-nlp/SWE-bench_Lite \
  --image-dir /opt/mosaic-ae/images \
  --lead-model deepseek-v4-pro \
  --investigator-model deepseek-v4-pro \
  --planner-model deepseek-v4-pro \
  --reviewer-model deepseek-v4-pro \
  --limit 20 \
  --workers 4 \
  --task-rps 2
```

runner 先完整读取 task 列表，再用任务级线程池执行。未指定 `--task-rps` 时，所有 task 会像
之前一样立即提交；指定正数时，第一个 task 立即提交，后续 task 按 `1 / task_rps` 秒的间隔
提交。`--workers` 仍是最大实际并发数。每个 task 都有独立的 Docker 容器、
recording proxy、trace recorder、replay controller 和后端 session/program 生命周期；不会
因为 `--workers > 1` 共享 session id。显式的 `--backend-session-id` 或 `--program-id` 因而
只允许单任务运行。

异构模型只需分别设置四个 model 参数。若所有模型由同一兼容 endpoint 提供，继续使用
`--base-url` 即可；若不同角色对应不同模型推理实例，使用下文的 endpoint/launcher 配置。

先做一次不依赖 Docker 的真实 OpenCode/API team 冒烟：

```bash
python -m opencode_agent_team.smoke \
  --env-file ../../.env \
  --opencode-bin "$OPENCODE_BIN"
```

该命令创建临时 git 仓库，要求 lead 调用三个 subagent 并修正一个确定性文本错误；成功条件
同时检查文件修改和三个带 parent id 的子 session。

runner 会给 OpenCode 显式设置 localhost/`host.docker.internal` 的 `NO_PROXY`；这在开发机
存在全局 `HTTP_PROXY` 时是必要的，否则 OpenCode/Bun 可能把本地记录代理流量发到外部代理。
runner 同时关闭 models.dev 刷新、默认插件和 LSP 下载；本场景的模型/provider 元数据均在
生成配置和 OpenCode 二进制中，因此高并发容器无需重复访问这些外部初始化资源。

镜像已存在时直接使用；否则 runner 在 `--image-dir` 查找对应 `.tar`、执行 `docker load` 并
补齐 SWE-bench 标准 tag。若宿主机有 `rg`，runner 会同时复制其静态二进制，避免 OpenCode
在离线 SWE 容器中尝试从 GitHub 下载 ripgrep。输出包含：

- `preds.json`：与 mini-swe-agent 相同，按 instance id 索引，可供 SWE-bench evaluator 使用；
- `summary.json`：整个批次的 task 成功率、patch 数、请求/token/cache 总量、wall/inference
  throughput、请求级 latency 和 trajectory 端到端 wall time 的 p50/p90/p95/p99、replay
  match rate，以及按 model/agent/endpoint 拆分的指标；
- `<instance>/model.patch` 和 `result.json`；
- `<instance>/opencode.stdout.jsonl`、stderr；
- `<instance>/trace.json`：请求、父子 session、上下文变化、usage、延迟、分模型统计。

每个角色通过 OpenCode agent options 带一个仅供本地代理消费的 `opencode_role` 标记；代理在
转发真实 API 前删除它。因此统计同时提供 `per_model`、`per_agent` 和
`per_opencode_session`，即使多个角色使用同一个 model id 也能拆分。

## 统一启动、并发与多推理实例

[`scripts/run_swebench_lite.sh`](scripts/run_swebench_lite.sh) 是 record/replay 的统一入口。
脚本默认使用场景目录内的 `.opencode/node_modules/.bin/opencode`；如需切换二进制，
可设置 `OPENCODE_BIN=/path/to/opencode` 覆盖，无需在命令末尾传 `--opencode-bin`。
脚本同时默认设置 `HF_HUB_OFFLINE=1` 和 `HF_DATASETS_OFFLINE=1`，直接复用本机已缓存的
SWE-bench Lite，避免无网络环境下向 Hugging Face Hub 重试。
当前本地双模型 replay 配置还默认读取 `logs/instances_100.txt`，并设置任务级
`TASK_TIMEOUT=14400`；因此可以直接运行脚本。需要更换列表或超时时，可分别覆盖
`INSTANCE_ID_FILE` 和 `TASK_TIMEOUT`。
默认使用 [`configs/external-cloud.json`](configs/external-cloud.json) 中的外部 API：

```bash
# 收集 20 条 trajectory，最多并发 4 个正式 Docker task
WORKERS=4 OUTPUT_DIR="$PWD/runs/deepseek-record" \
  bash scripts/run_swebench_lite.sh --limit 20

# 最多并发 16 个 task，并以每秒 2 个 task 的速率提交
WORKERS=16 TASK_RPS=2 OUTPUT_DIR="$PWD/runs/deepseek-record-rps2" \
  bash scripts/run_swebench_lite.sh --limit 20

# 用同一批 task 的 trace 目录在 Qwen/SGLang 上做真实后端约束回放
MODE=replay \
REPLAY_TRACE="$PWD/runs/deepseek-record" \
WORKERS=4 \
OUTPUT_DIR="$PWD/runs/qwen-replay" \
ENGINE_CONFIG="$PWD/configs/prestarted-sglang.example.json" \
  bash scripts/run_swebench_lite.sh --limit 20
```

已有 instance id 列表时可直接传文件，无需在 shell 中展开为多个 `--instance-id`：

```bash
MODE=replay \
REPLAY_TRACE="$PWD/runs/deepseek-record" \
WORKERS=8 \
OUTPUT_DIR="$PWD/runs/qwen-replay" \
ENGINE_CONFIG="$PWD/configs/prestarted-sglang.example.json" \
  bash scripts/run_swebench_lite.sh --instance-id-file logs/instances_100.txt
```

runner 会自动创建 `OUTPUT_DIR`，不需要预先执行 `mkdir`。列表文件每行一个 instance id，
并允许空行和以 `#` 开头的注释。

`REPLAY_TRACE` 在多 task 模式下应指向原始 run 根目录；runner 会为每个 instance 自动选择
`<root>/<instance_id>/trace.json`。单 task 时仍可直接传一个 `trace.json`。

推理服务由 JSON 配置描述。每个 `engines.<name>` 是一个逻辑 endpoint，并由 `roles` 把四个
OpenCode agent 映射过去。代理先按 role 路由，再按可选的 model 路由，最后才使用全局
`--base-url`。因此四个角色即便上报相同 model id，也可使用四个不同实例。

当前启动适配包括：

- `kind: external`：不启动服务，直接使用 `base_url`；
- `kind: sglang`：自动生成 `python -m sglang.launch_server`；
- `kind: vllm`：自动生成 `vllm serve`；
- `kind: continuum`、`kind: ours` 或其他定制服务：用 JSON 数组形式的 `command`；
- SGLang/vLLM engine 设置 `thunderagent.enabled: true` 后，launcher 可自动执行本地
  ThunderAgent bootstrap（参数与 `python -m ThunderAgent` 一致），代理 endpoint 自动切到
  ThunderAgent，同时保留底层 `wire_backend` 供 replay 选择正确约束协议；bootstrap 会先应用
  router 配置再构造服务，避免部分 ThunderAgent 版本过早导入全局 app；
- 已经启动的本地服务设置 `start: false, check_health: true`，launcher 只等待它健康并启动
  对应 ThunderAgent。一个 ThunderAgent 的 `backends` 可以列出多个服务副本。

两个可直接修改的模板：

- [`configs/prestarted-sglang.example.json`](configs/prestarted-sglang.example.json)：当前已有
  SGLang，只启动 ThunderAgent；
- [`configs/prestarted-qwen-8b-4b.json`](configs/prestarted-qwen-8b-4b.json)：lead 路由到
  `127.0.0.1:8000` 的 Qwen3-8B，三个 subagent 路由到 `127.0.0.1:8001` 的 Qwen3-4B，
  并分别启动独立 ThunderAgent；
- [`configs/prestarted-qwen-4b-1.7b.json`](configs/prestarted-qwen-4b-1.7b.json)：实验主配置，
  lead 路由到 `127.0.0.1:8000` 的 Qwen3-4B，三个 subagent 路由到
  `127.0.0.1:8001` 的 Qwen3-1.7B；它默认直连 SGLang，并由 `ours` lifecycle adapter
  管理 application-continuation session，不启动 ThunderAgent；
- [`configs/multi-engine.example.json`](configs/multi-engine.example.json)：lead 使用 Qwen
  SGLang，三个 subagent 使用另一套 DeepSeek vLLM，各自占用独立 GPU/端口并各自启动
  ThunderAgent。

例如启动多模型配置：

```bash
export QWEN_MODEL_PATH=/models/Qwen3
export DEEPSEEK_MODEL_PATH=/models/DeepSeek
ENGINE_CONFIG="$PWD/configs/multi-engine.example.json" \
WORKERS=8 \
OUTPUT_DIR="$PWD/runs/multi-model-record" \
  bash scripts/run_swebench_lite.sh --limit 50
```

`scripts/run_swebench_lite.sh` 默认设置 `ENABLE_THUNDERAGENT=0`，直接访问配置中的推理引擎。
ThunderAgent 仅作为显式可选路径；如确实需要它且安装在单独环境里，可指定该环境的 Python：

```bash
ENABLE_THUNDERAGENT=1 \
THUNDERAGENT_PYTHON=/path/to/conda/envs/thunderagent/bin/python \
  bash scripts/run_swebench_lite.sh --limit 50
```

启动器将服务 stdout/stderr、ThunderAgent profile 和实际生成的 endpoint 路由配置写到配置中
的 `log_dir`。任务结束或发生异常时只终止本次启动器创建的进程；外部/预启动服务不会被停止。
执行前可用 dry-run 检查所有命令和路由：

```bash
python -m opencode_agent_team.launch \
  --config configs/multi-engine.example.json \
  --dry-run -- --workers 4 --limit 20
```

若服务需要完全自定义的启动参数，把 `command` 写成参数数组；launcher 不经 shell 解析它：

```json
{
  "kind": "ours",
  "served_model_name": "qwen-custom",
  "port": 30000,
  "command": ["python", "-m", "my_server", "--port", "30000"],
  "admin_url": "http://127.0.0.1:30000",
  "wire_backend": "sglang"
}
```

也可以绕过服务启动器，手工传 `--endpoint-config`。其格式是
`{"endpoints": {name: endpoint}, "roles": {role: name}, "models": {model: name}}`；endpoint
可包含 `base_url`、`backend`、`admin_url`、`wire_backend` 和 `extra_body`。

## 推理后端与 session/program 元数据

`--backend` 支持：

- `openai`：普通 OpenAI-compatible endpoint（Infini 默认用这个）；
- `sglang`、`vllm`；
- `continuum`：每个 OpenCode session 作为标量 `vllm_xargs.job_id`；首轮省略
  `last_func_call`，后续轮次携带该 session 上一次工具名；
- `thunderagent`：每个 SWE task 固定一个 `program_id`，结束时调用
  `/programs/release`；
- `ours`：每个 SWE task 在第一轮前调用一次 `/open_session`，主/子 agent 的每次请求都携带
  相同 `session_params.id`，并在 `finally` 中调用一次 `/close_session`。

在多 endpoint 配置中，生命周期粒度是“task × endpoint”：同一 task 发往同一推理实例的
所有主/子 agent 请求复用一个稳定 session/program，不同并发 task 永不共享；一个 task
跨两个推理实例时会分别打开并最终关闭两个生命周期。

例如：

```bash
opencode-agent-team ... \
  --backend ours \
  --backend-admin-url http://127.0.0.1:30000
```

若服务还需要额外 program/session 字段，可通过 `--request-metadata metadata.json` 把 JSON
对象合并到每个推理请求。生命周期字段在合并后写入，避免 metadata 意外覆盖实际 session。

## 轨迹回放

普通运行记录的 `trace.json` 可直接作为 `--replay-trace`。回放仍然请求真实推理后端，并采用
约束解码：

- SGLang / ours：精确 EBNF 与 `ignore_eos=true`；
- vLLM 新接口：`structured_outputs.grammar`；
- Continuum 旧接口：`guided_grammar` + xgrammar；
- 工具调用：单调用固定 `tool_choice` 并把目标参数写为 JSON Schema `const`；SGLang/Qwen
  的多个并行调用会一起写入精确 EBNF，并在校验后恢复源轨迹的独立 call id。

模型输出随后按规范化的 OpenAI assistant payload（`content`、
`reasoning_content`、工具名和 arguments）逐字节等价的 canonical JSON 比较；服务端随机生成
且不属于模型语义的 tool-call transport id 会被排除。不绕过 OpenCode 的正常工具执行和状态
推进。默认 mismatch 在响应交给 OpenCode 前立即失败，并结构化记录两侧 hash/prefix；任务
结束时还会检查每个角色的 replay lane 是否全部消费，避免 OpenCode 提前退出被误报为成功。

ThunderAgent 是包装层，回放时必须声明底层 wire format，例如：

```bash
opencode-agent-team ... --backend thunderagent \
  --replay-trace runs/original/instance/trace.json \
  --replay-wire-backend vllm
```

普通 `openai` endpoint 没有统一的约束解码协议，文本回放会快速失败；应选择实际的
SGLang/vLLM/Continuum wire format。这里的 raw contract 是代理可观测到的原始 assistant API
payload；后端在解析前生成但从不返回的隐藏 token 不可能被回放。

## 测试

```bash
pytest -q
```
