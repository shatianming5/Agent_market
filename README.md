# Agent Market — factor-lab 维护分支

本分支 `factor-lab` 只维护 **Factor Lab 研究 CLI**（`scripts/factor_lab.py` + `src/agent_market/factor_lab/`）：数据、特征、因子挖掘、验证、回测、rank portfolio、LEAN 桥接、RL、组合搜索、deploy 和 Factor Hub。

> AI 协作 agent 先读 [`AGENTS.md`](AGENTS.md)。功能细节见 [`docs/features/factor_lab/README.md`](docs/features/factor_lab/README.md)。

## 完整旧仓库在哪里

完整仓库（`wq_brain`、`agent_flow`、`server/`、`web/`、`workspace/`、`ws_production/`、`configs/`、其余脚本 / 测试 / 文档等）**没有被删除**，只是不在本分支：

- 分支 `main`（`f2fc12c`）
- 本地注解 tag `archive/full-repo-f2fc12c`

```bash
git switch main                        # 或
git checkout archive/full-repo-f2fc12c
```

## 本分支保留了什么

| 路径 | 原因 |
|---|---|
| `src/agent_market/factor_lab/` | 维护对象 |
| `scripts/factor_lab.py` | 统一 CLI |
| `scripts/freqtrade_cli.py`、`scripts/train_pipeline.py`、`scripts/micro_features.py`、`scripts/_lib.py` | factor_lab 以子进程调用或 CLI 引用 |
| `src/agent_market/` 顶层 10 个模块（`config`、`paths`、`utils`、`cli_args`、`backtest_results`、`factor_memory`、`freqtrade_preflight`、`portfolio_opt`、`runtime_preflight`、`__init__`） | factor_lab 运行时 import 闭包 |
| `user_data/`（tracked 的 config / strategy / expression JSON） | factor_lab 运行时输入 |
| `benchmark_pack/` | `strategy-loop` 的 `--benchmark-suite` 基准包，`tests/test_strategy_loop_final_gates.py` 使用 |
| `.opencode.json` | `strategy_loop` 的 OpenCode 项目配置（`OPENCODE_CONFIG`） |
| `server/requirements.txt` | 仅因 `requirements-full.txt` 仍 `-r` 引用它；`server/` 其余代码已移除 |

**仅因运行时依赖而保留的子包**（不是本分支维护对象，后续再做解耦拆分）：

- `src/agent_market/freqai/`
- `src/agent_market/factor_hub/`
- `src/agent_market/strategy_miner/`（`strategy_loop.py` 在函数内 import `strategy_miner._benchmark` / `.dtypes` / `.agent_adapter`；`__init__` eager import 的只有 `.dtypes` / `.knowledge_base`，`.runner` 经 `__getattr__` 懒加载。`agent_adapter` → `agents.executor` → `runner_fsm`，`freqai/llm.py` → `agents` / `factor_compiler`）
- `src/agent_market/factor_compiler/`
- `src/agent_market/microstructure/`
- `src/agent_market/agents/`
- `src/runner_fsm/`

## 安装

```bash
python -m venv .venv && source .venv/bin/activate
pip install -c constraints.txt -r requirements-full.txt   # 完整研究 / 回测 / 训练
# 只跑测试：
pip install -c constraints.txt -r requirements-dev.txt
```

`freqtrade` 运行时（回测、`freqtrade_cli.py`）需要 vendored `freqtrade/` 或完整依赖；`rl_bc` 需要 `torch`。

## 常用命令

```bash
python scripts/factor_lab.py --help
python scripts/factor_lab.py data okx-futures
python scripts/factor_lab.py features all
python scripts/factor_lab.py mine --tag exp1 --rounds 50
python scripts/factor_lab.py validate user_data/freqai_expressions_exp1.json
python scripts/factor_lab.py rank-backtest --tag exp1 --venue okx --top-k 3 --gross-cap 10
```

## 测试

```bash
make test        # tests/ 下 12 个 factor_lab 测试文件
make compile     # AST 编译检查
make cli-help    # factor_lab CLI --help
```
