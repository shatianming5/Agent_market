# AGENTS.md — factor-lab 维护分支

> AI 协作 agent（Claude / Codex / opencode / hermes 等）进入本分支时先读这份文件。

## 1. 这个分支是什么

`factor-lab` 是 `Agent_market` 的瘦身维护分支，只维护 **Factor Lab 研究 CLI**：`scripts/factor_lab.py` + `src/agent_market/factor_lab/`。

完整旧仓库（`wq_brain`、`agent_flow`、`server/`、`web/`、`workspace/`、`ws_production/`、`configs/`、其余 scripts / tests / docs）保存在 `main`（`f2fc12c`）和本地注解 tag `archive/full-repo-f2fc12c`。需要那些功能时切过去，不要在本分支重新引入。

## 2. 文件地图

| 你想做的事 | 第一站 |
|---|---|
| 改 factor_lab 研究逻辑 | [`src/agent_market/factor_lab/`](src/agent_market/factor_lab/) |
| 找 CLI 子命令 | [`src/agent_market/factor_lab/cli/`](src/agent_market/factor_lab/cli/)（入口 [`scripts/factor_lab.py`](scripts/factor_lab.py)） |
| 看功能说明 | [`docs/features/factor_lab/README.md`](docs/features/factor_lab/README.md) |
| 改 FMZ 554997 篮子策略 / 数据包 / FMZ 回测 | [`src/agent_market/factor_lab/fmz_basket/`](src/agent_market/factor_lab/fmz_basket/)（说明 [`docs/features/factor_lab/fmz_basket.md`](docs/features/factor_lab/fmz_basket.md)；`strategy_source.py` 必须逐字节不变，数据包和带数据包的源码不提交） |
| 改 `mine` 的 REAL_TEST3 组合 gate（FMZ 云回测） | [`src/agent_market/factor_lab/fmz_gate.py`](src/agent_market/factor_lab/fmz_gate.py)（数据包 / 请求 / 判定）和 [`fmz_gate_strategy.py`](src/agent_market/factor_lab/fmz_gate_strategy.py)（发给 FMZ 的策略模板）；离线测试用 [`tests/fmz_fake.py`](tests/fmz_fake.py) 的假 FMZ |
| 改 `mine` 的 agent 通道 | [`src/agent_market/factor_lab/agent_miner.py`](src/agent_market/factor_lab/agent_miner.py)（`resolve_agent` / `run_agent`）。只有两个通道，都受限运行：`claude`（工具权限把文件工具限制在循环目录内，Bash 只放行 probe 命令，子进程环境是白名单）和 `openai`（没有任何工具）；这是权限限制，不是操作系统沙箱。做不到受限的通道直接删除，不留 opt-in 开关 |
| 改 tensor 因子（`--factor-kind tensor`） | [`tensor_factor.py`](src/agent_market/factor_lab/tensor_factor.py)（契约 / 算子 / AST 白名单 / 前缀 gate / 回看长度 W(f)）和 [`tensor_kernel.py`](src/agent_market/factor_lab/tensor_kernel.py)（批量打分）；agent 侧 probe 只看 TRAIN3（`agent_probe.search_view`） |
| 跑 pre-holdout 研究实验 | [`scripts/experiments/`](scripts/experiments/)（`preholdout_panel.py` 先把 opus2yr 数据截断到 2026-06-12 20:00 UTC 再建面板，exp 只读这份面板，产物写 `artifacts/tensor_proto/`，不碰 REAL_TEST3） |
| 人类入口 | [`README.md`](README.md) |

**仅因运行时依赖保留的子包**（不是维护对象；后续解耦再拆分，改动前先扫 import）：`src/agent_market/freqai/`、`factor_hub/`、`strategy_miner/`（仅 `__init__` / `_benchmark` / `agent_adapter` / `dtypes` / `knowledge_base` / `sandbox`）、`factor_compiler/`（仅 `api_models` + `prompts/`）、`microstructure/`（9 个文件：OHLCV 与 LOB / 成交特征模块，供 `scripts/micro_features.py` 使用）、`agents/`，以及 `src/runner_fsm/`。依赖闭包来自 `factor_lab/strategy_loop/` 在函数内 import `strategy_miner._benchmark` / `strategy_miner.dtypes` / `strategy_miner.agent_adapter`，`freqai/llm.py` → `agents.executor` / `factor_compiler.api_models`，`agents.executor` → `runner_fsm`（`runner_fsm/opencode/client.py` 以子进程启动同目录的 `llm_proxy.py`），`scripts/micro_features.py` → `microstructure` → `config.py`。闭包外的文件已删除，完整版在 `main`。

`src/agent_market/` 顶层 flat 模块共 7 个：`__init__`、`backtest_results`、`config`、`factor_memory`、`freqtrade_preflight`、`paths`、`utils`。

## 3. 主要命令

```bash
pip install -c constraints.txt -r requirements-dev.txt && pip install --no-deps -e .   # 或 make install
python scripts/factor_lab.py <subcommand>   # data | features | mine | validate | backtest | rank-export | rank-backtest | factor-pnl | shadow-step | shadow-reconcile | lsr-collect | lsr-ranking | consensus-brake | fmz-basket | strategy-loop* | rl | combo | deploy | hub
make test       # 全部测试（factor_lab + factor_hub）
make compile    # AST 编译检查
make cli-help   # factor_lab CLI --help
```

## 4. 环境变量

| 变量 | 用途 |
|---|---|
| `OPENAI_BASE_URL` / `OPENAI_API_KEY` / `OPENAI_MODEL` | LLM provider（OpenAI 兼容） |
| `LLM_BASE_URL` / `LLM_API_KEY` / `LLM_MODEL` | 兼容别名 |
| `COINGLASS_API_KEY` / `COINGLASS_BASE_URL` | Coinglass v4 / LSR 网关认证（`X-API-Key` 请求头，默认 `https://vip2.coinglass.site`） |
| `AGENT_MARKET_ARTIFACTS_ROOT` / `AGENT_MARKET_USER_DATA_ROOT` | 重定向 artifacts / user_data（测试隔离用） |

`.env` 是当前生效的本地配置，不提交；不要从 `.env.*.bak` 读凭据。

## 5. 不要碰的目录（运行时产出）

- `artifacts/`、`logs/`、`user_data/_pytest/`、`.pytest_cache/`、`.venv*/` — 运行产物和工具缓存。
- `freqtrade/` — vendored snapshot，只读。
- `user_data/` — Freqtrade 工作区（含真实 OHLCV / 回测产物）；改之前确认目的。

`.gitignore` 是权威清单。

## 6. 协作规约

- **真实数据 / 真实配置**：禁止用模拟 / 占位 / "默认配置" 替代真实路径与凭据。
- **简体中文**：用户对话默认用简体中文回答。
- **不生成总结文档**：不主动新建 README / 总结说明；本文件是 agent 入口契约，属例外。
