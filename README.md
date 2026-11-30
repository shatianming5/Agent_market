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
| `src/agent_market/` 顶层 7 个模块（`__init__`、`backtest_results`、`config`、`factor_memory`、`freqtrade_preflight`、`paths`、`utils`） | factor_lab 运行时 import 闭包 |
| `user_data/`（tracked 的 config / strategy / expression JSON） | factor_lab 运行时输入 |
| `benchmark_pack/` | `strategy-loop` 的 `--benchmark-suite` 基准包，`tests/test_strategy_loop_final_gates.py` 使用 |
| `.opencode.json` | `strategy_loop` 的 OpenCode 项目配置（`OPENCODE_CONFIG`） |

**仅因运行时依赖而保留的子包**（不是本分支维护对象，后续再做解耦拆分；只留下 import 闭包内的文件）：

- `src/agent_market/freqai/` — `factor_lab` 的 mining / features / rl / validation 等直接 import
- `src/agent_market/factor_hub/` — 因子注册表（SQLite），`factor_lab` 的 `deploy` / `hub` 子命令使用
- `src/agent_market/strategy_miner/`（仅 6 个文件：`__init__`、`_benchmark`、`agent_adapter`、`dtypes`、`knowledge_base`、`sandbox`）— `factor_lab/strategy_loop/` 在函数内 import `_benchmark` / `dtypes` / `agent_adapter`
- `src/agent_market/factor_compiler/`（仅 `api_models.py` + `prompts/`）— `freqai/llm.py` 使用
- `src/agent_market/microstructure/`（9 个文件：OHLCV 特征与 LOB / 成交（OFI、波动率等）特征模块）— `scripts/micro_features.py` 使用
- `src/agent_market/agents/` — `freqai/llm.py`、`strategy_miner/agent_adapter.py` 使用
- `src/runner_fsm/` — `agents/executor.py` 使用；`opencode/llm_proxy.py` 由 `opencode/client.py` 以子进程启动

## 安装

```bash
python -m venv .venv && source .venv/bin/activate
pip install -c constraints.txt -r requirements-full.txt   # 完整研究 / 回测 / 训练
# 只跑测试：
pip install -c constraints.txt -r requirements-dev.txt
# 两种情况都再装本仓库（src layout，之后不需要 PYTHONPATH=src）：
pip install --no-deps -e .
```

`pyproject.toml` 的运行时依赖直接读取 `requirements.txt`；`make install` / `make install-full` 包含上面两步。

`freqtrade` 运行时（回测、`freqtrade_cli.py`）需要 vendored `freqtrade/` 或完整依赖；`rl_bc` 需要 `torch`。

## 常用命令

```bash
python scripts/factor_lab.py --help
python scripts/factor_lab.py data okx-futures
python scripts/factor_lab.py data coinglass --timeframe 1h --exchange Binance   # Coinglass OI / funding / liquidation history
python scripts/factor_lab.py data coinglass --timeframe 4h --exchange Binance
python scripts/factor_lab.py data coinglass-pro --timeframe 4h                  # Coinglass Pro 历史（taker / 大户多空 / 聚合 OI 与爆仓 / 盘口）+ Coinbase premium
python scripts/factor_lab.py lsr-collect --mode trader                          # LSR 聪明钱/巨鲸自选池快照落盘
python scripts/factor_lab.py features all
python scripts/factor_lab.py features cg lsr                                    # 严格无前视合并 Coinglass (含4h MTF) 与 LSR 特征
python scripts/factor_lab.py mine --tag exp1 --rounds 5 --agent opencode --model <provider/model>   # 5 阶段 Agentic workflow（或 --agent claude 走本机 claude CLI）
python scripts/factor_lab.py mine --tag exp1 --rounds 5 --agent opencode --factor-kind tensor --stop-before-holdout   # agent 写受限 Python (T, N) 函数；停在 REAL_TEST3 之前
python scripts/factor_lab.py mine --tag exp1 --rounds 50 --legacy-loop   # 旧的进程内 LLM / 搜索循环
python scripts/factor_lab.py validate user_data/freqai_expressions_exp1.json
python scripts/factor_lab.py rank-backtest --tag exp1 --venue okx --top-k 3 --gross-cap 10
python scripts/factor_lab.py factor-pnl --expressions-file user_data/freqai_expressions_exp1.json --timeframe 4h   # 美元账单 + 单因子贡献
python scripts/factor_lab.py lsr-ranking --sort delta_30m_abs --limit 20        # 去噪 LSR 异动排行榜
python scripts/factor_lab.py consensus-brake --symbols BTC,ETH,SOL --with-funding-arb  # KOL 大周期风控刹车 + 费率套利扫描
python scripts/factor_lab.py shadow-step --shadow-id okx_4h_shadow --refresh-ohlcv --refresh-lsr --refresh-consensus-brake  # 16 币种 Arm 3 零实盘密钥影子盘推进
python scripts/factor_lab.py shadow-reconcile --shadow-id okx_4h_shadow --fail-on-drift  # 影子盘虚拟净值 vs factor-pnl 预期对账
```

`mine` 默认走 Agentic workflow，需要本机装有 `opencode` 或 `hermes`（或 `--agent openai`；`--agent claude` 用无头 `claude -p`，`auto` 不会选 claude，须显式指定，权限仅限循环目录内文件读写和 probe 命令），否则在加载数据前报错；REAL_TEST3 gate 不过时不导出、不同步 Factor Hub，退出码非 0。冻结前在 VAL3 上按美元账单剔除 `fee_vampire` / `loser` 因子（`--no-prune-vampires` 关闭），REAL_TEST3 美元账单（`workflow/holdout_factor_pnl.md`）只导出、不参与筛选。`--factor-kind tensor`（默认 `dsl`）让 agent 写 `candidates.py` 里的 (T, N) 函数，经 AST 白名单、前缀不变性 gate（`lookahead_violation`）和批量 kernel 后走同样的 gate；`--stop-before-holdout` 在 VAL3 剔除后写 `workflow/frozen_selection.json` 即停，不碰 REAL_TEST3。详见 [Factor Lab 说明](docs/features/factor_lab/README.md#agentic-mine-workflow)。

## 测试

```bash
make test        # tests/ 下 25 个测试文件（factor_lab + factor_hub，共 335 个用例）
make compile     # AST 编译检查
make cli-help    # factor_lab CLI --help
```
