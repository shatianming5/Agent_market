# AGENTS.md — factor-lab 维护分支

> AI 协作 agent（Claude / Codex / opencode / hermes 等）进入本分支时先读这份文件。

## 1. 这个分支是什么

`factor-lab` 是 `Agent_market` 的瘦身维护分支，只维护 **Factor Lab 研究 CLI**：`scripts/factor_lab.py` + `src/agent_market/factor_lab/`。

完整旧仓库（`wq_brain`、`agent_flow`、`server/`、`web/`、`workspace/`、`ws_production/`、`configs/`、其余 scripts / tests / docs）保存在 `main`（`f2fc12c`）和本地注解 tag `archive/full-repo-f2fc12c`。需要那些功能时切过去，不要在本分支重新引入。

## 2. 文件地图

| 你想做的事 | 第一站 |
|---|---|
| 改 factor_lab 研究逻辑 | [`src/agent_market/factor_lab/`](src/agent_market/factor_lab/) |
| 找 CLI 子命令 | [`scripts/factor_lab.py`](scripts/factor_lab.py) |
| 看功能说明 | [`docs/features/factor_lab/README.md`](docs/features/factor_lab/README.md) |
| 人类入口 | [`README.md`](README.md) |

**仅因运行时依赖保留的子包**（不是维护对象；后续解耦再拆分，改动前先扫 import）：`src/agent_market/freqai/`、`factor_hub/`、`strategy_miner/`、`factor_compiler/`、`microstructure/`、`agents/`，以及 `src/runner_fsm/`。依赖闭包来自 `factor_lab/strategy_loop.py` 在函数内 import `strategy_miner._benchmark` / `strategy_miner.dtypes` / `strategy_miner.agent_adapter`，以及 `freqai/llm.py` → `agents.executor` / `factor_compiler` 这类链路；`agents.executor` 再 import `runner_fsm`，`strategy_miner.preflight` → `runtime_preflight.py` → `cli_args.py`，`strategy_miner._portfolio` → `portfolio_opt.py`，`microstructure` → `config.py`。`strategy_miner/__init__.py` 本身只 eager import `.dtypes` / `.knowledge_base`（`.runner` 经 `__getattr__` 懒加载）。

## 3. 主要命令

```bash
python scripts/factor_lab.py <subcommand>   # data | features | mine | validate | backtest | rank-export | rank-backtest | lean-* | strategy-loop* | rl | combo | deploy | hub
make test       # 12 个 factor_lab 测试
make compile    # AST 编译检查
make cli-help   # factor_lab CLI --help
```

## 4. 环境变量

| 变量 | 用途 |
|---|---|
| `OPENAI_BASE_URL` / `OPENAI_API_KEY` / `OPENAI_MODEL` | LLM provider（OpenAI 兼容） |
| `LLM_BASE_URL` / `LLM_API_KEY` / `LLM_MODEL` | 兼容别名 |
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
