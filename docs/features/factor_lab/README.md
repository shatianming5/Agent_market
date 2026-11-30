# Factor Lab 研究 CLI

[返回主 README](../../../README.md)

Factor Lab 是 crypto / Freqtrade 研究方向的统一 CLI，覆盖数据下载、特征合并、因子挖掘、验证、回测、rank portfolio、LEAN 桥接、RL、组合搜索和 Factor Hub。

## 代码入口

| 位置 | 用途 |
|---|---|
| `scripts/factor_lab.py` | 统一 CLI（实现在 `src/agent_market/factor_lab/cli/`） |
| `src/agent_market/factor_lab/` | 研究核心模块 |
| `user_data/freqai_expressions*.json` | 因子表达式库 |
| `artifacts/factor_lab/` | Factor Lab 状态和中间产物 |
| `artifacts/rank_portfolio/` | rank portfolio 输出 |

## 子命令分类

| 子命令 | 功能 |
|---|---|
| `data` | 下载 KuCoin / OKX / Bybit / Binance / funding（Binance Vision 月度归档 + Gate 近月 + OKX 原生 8h 结算费率）/ Coinglass（OI、资金费率、爆仓历史，`start_time`/`end_time` 闭合 K 线分页）/ Coinglass Pro（`coinglass-pro`，见下文）数据 |
| `features` | 合并 mtf4h、cross-sectional、pair、funding、micro、ohlcv_micro、cg（Coinglass 1h+4h 衍生品特征）、lsr（聪明钱快照特征） |
| `features-restore` | 恢复 feature feather 备份（含 `cg`、`lsr`） |
| `lsr-collect` | 批量拉取自选池 LSR 聪明钱/巨鲸快照并幂等追加至 `user_data/data/lsr/*.feather` |
| `lsr-ranking` | 分页拉取 LSR 异动榜并过滤小分母碎单与非加密/美股永续噪音 |
| `consensus-brake` | 计算 KOL 大周期共识净敞口风控刹车（`RiskBrakeDecision`）及跨所资金费率套利扫描 |
| `mine` | 默认：5 阶段 Agentic 因子挖掘 workflow（见下文）；`--factor-kind tensor`：agent 写受限 Python 的 (T, N) 函数；`--legacy-loop`：旧的 IC / 组合 / LLM / LEAN gate 迭代循环 |
| `mine-export` | 导出挖掘结果 Top-N |
| `mine-lean-gate` | 对挖掘候选做 LEAN gate |
| `factor-report` | 生成 IC / turnover / decay 诊断 |
| `exposure-report` | 因子收益 exposure attribution |
| `cache` | 查看或清理 Factor Lab cache |
| `memory-audit` | 审计 factor memory 覆盖、snoop 标签、重复和可交易性 |
| `validate` | 子区间稳定性、随机 baseline、相关性审计 |
| `backtest` | walk-forward 回测 |
| `rank-export` | 导出 rank portfolio 因子和 per-pair 信号 |
| `rank-backtest` | rank portfolio research backtest |
| `factor-pnl` | 因子组合美元账单（手续费 / 滑点 / 资金费）与单因子单独、留一贡献（见下文） |
| `shadow-step` | 零实盘密钥 `dry_run=true` 影子盘单步推进（逐 K 线驱动 `ELRankPortfolioLeverageStrategy` 内存合并特征与实时求值） |
| `shadow-reconcile` | 对比影子盘逐 K 线虚拟美元账本与全窗口批量 `factor-pnl` 回测预期净值，量化净值与仓位漂移 |
| `rank-sweep` | 扫 top-k、gross-cap 等配置 |
| `lean-export` / `lean-backtest` / `lean-compare` | 本地 LEAN 桥接验证 |
| `strategy-loop*` | agentic rank/factor strategy loop |
| `rl` | PPO / recurrent PPO / BC train/eval |
| `combo` | 因子组合搜索 |
| `deploy` | 因子库部署管理 |
| `hub` | Factor Hub 初始化、迁移、服务、UI |

## 常用命令

```bash
python scripts/factor_lab.py data okx-futures
python scripts/factor_lab.py features all
python scripts/factor_lab.py mine --tag exp1 --rounds 5 --agent opencode --model <provider/model>
python scripts/factor_lab.py mine --tag exp1 --rounds 5 --agent claude   # 无头 claude -p，须显式指定
python scripts/factor_lab.py mine --tag exp1 --rounds 50 --legacy-loop
python scripts/factor_lab.py mine-export --tag exp1 --n 30
python scripts/factor_lab.py validate user_data/freqai_expressions_exp1.json
python scripts/factor_lab.py backtest --tag exp1 --train-months 6
```

Rank portfolio：

```bash
python scripts/factor_lab.py rank-export --tag exp1 --n 50 --risk-profile aggressive
python scripts/factor_lab.py rank-backtest --tag exp1 --venue okx --top-k 3 --gross-cap 10
python scripts/factor_lab.py rank-sweep --tag exp1 --venue okx
python scripts/factor_lab.py factor-pnl --expressions-file user_data/freqai_expressions_exp1.json --timeframe 4h \
    --capital-usd 10000 --min-notional-usd 10 --start 2025-12-01 --end 2026-04-12
```

### 因子美元账单（factor-pnl）

`factor-pnl` 取 `--expressions-file` / `--candidate-state`（或 `--tag` 的 checkpoint / 导出文件）中前 `--n` 个因子，按文件顺序、不过 rank-export 的选择 gate，方向取 `neutralized_ic`（为 0 时取 `oos_ic`）的符号，权重按 `_factor_score` 归一。特征 / venue 解析、warm-up 与 `rank-export` 相同，周期支持 1m / 5m / 15m / 1h / 4h / 1d，venue 为 okx / bybit / binance。未给出的 `--top-k`、`--gross-cap`、`--net-cap`、`--single-pair-cap`、`--side-mode`、`--score-threshold`、`--hold-score-threshold`、`--hold-buffer-k`、`--stop-mode`、`--rebalance-hours`、`--rebalance-minutes`、`--leverage-cap` 沿用 `--risk-profile aggressive`，`--fee-rate` / `--slippage` 默认 0.0004 / 0.0003（每边）。输出 `artifacts/factor_lab/factor_pnl/<tag>/factor_pnl.json` 与中文 `factor_pnl.md`（或 `--out-dir`），终端打印紧凑表。

- **账本**：与 `rank-backtest` 同一套成交物理（下一根 open 进、再下一根 open 出，`--stop-mode {stateful,none}` 默认 `stateful` 触发 `rp_stop_pct` 止损后计入平仓手续费/滑点并空仓锁定至下次 `rp_rebalance`，`none` 关闭盘中止损以对齐纯调仓引擎，`--hold-score-threshold` / `--hold-buffer-k` 为已持仓标的提供滞回缓冲以压降换手，`rp_liq_distance` 强平，`AccountRiskController`），仓位按权益比例持有，所以 `--min-notional-usd 0` 时 `end_equity_usd / capital_usd` 与 `run_research_backtest` 的 `end_equity` 一致。每根 K 线 `净 = 毛收益 - 手续费 - 滑点 - 资金费`，期末 `net_pnl_usd = gross_pnl_usd - fee_usd - slippage_usd - funding_cost_usd`，只有权益被打穿到 0 时差额记入 `bankruptcy_truncation_usd`。
- **最小名义**：新开仓名义低于 `--min-notional-usd` 跳过；非平仓调仓的变动名义在 (0, 最小名义) 之间时保持原仓位；两者都计入 `min_notional_skips`。
- **资金费**：每个 UTC 00:00 / 08:00 / 16:00 结算点对上一根 K 线的仓位收取一次（任何周期都一样，1d 一根 K 线结算 3 次），费率来自 `user_data/data/funding/{SYM}_USDT-funding.feather`，缺失时用 `DEFAULT_FUNDING_8H`；费率为正时多头付、空头收，`funding_cost_usd` 为正表示支出。
- **单因子贡献**：每个因子的截面 z 分只算一次；组合用全部因子之和，`standalone_*` 只用该因子，`marginal_net_usd` = 组合净收益 - 去掉该因子后的净收益，共 2M+1 次账本（M=1 时 1 次，边际即组合净收益）。`pnl_verdict` 依次判定：`core_earner`（单独净 > 0 且边际 > 0）、`diversifier`（单独净 ≤ 0 且边际 > 0）、`redundant`（单独净 > 0 且边际 ≤ 0）、`fee_vampire`（单独毛 > 0、单独净 ≤ 0、边际 < 0）、`loser`（单独毛 ≤ 0 且边际 ≤ 0），其余（单独毛 > 0、单独净 ≤ 0、边际恰为 0）为 `inert`。

Deploy：

```bash
python scripts/factor_lab.py deploy list
python scripts/factor_lab.py deploy current
python scripts/factor_lab.py deploy switch freqai_expressions_exp1.json
python scripts/factor_lab.py deploy describe
```

## Agentic mine workflow

`python scripts/factor_lab.py mine` 默认运行 `src/agent_market/factor_lab/workflow.py` 的 5 阶段流程，状态在 `artifacts/factor_lab/mining/<tag>/`，可用 `--no-resume` 从头开始：

1. **准备**：检查 TRAIN3 / VAL3 / `val_windows` 均不晚于 `real_test3[0]`（否则 `ValueError`），解析 agent（`--agent auto` 依次找 `opencode`、`hermes`，都没有就报错并提示 `--agent claude` / `--agent openai` / `--legacy-loop`；`auto` 不会选 claude），然后才加载数据。OHLCV 目录（`<data>/<venue>/futures` 或 `<data>/<exchange>`）旁若有 `<data>/funding|coinglass|coinglass_pro|lsr/`，`mining.build_big` 与 rank gate / `factor-pnl` 用的 `load_feature_panel` 都调用影子盘同一个 `live_evaluator.enrich_pair_ohlcv_in_memory` 在内存里因果合并旁路特征（不写回 feather，面板缓存键含旁路文件指纹），所以挖出的列影子盘都能求值；没有这些目录时行为不变。写 `workflow/pre_holdout_panel.feather`：只保留 `date < real_test3[0] - embargo_bars × timeframe` 的行，且 forward label 的终点 `t + label_period` 落到 cut 之后的行把 label 置 NaN，因此 agent 能看到的面板里没有 REAL_TEST3 的价格或收益。
2. **Agent 搜索**：每轮写 `iterations/loop_XXXX/context/prepare.json` 和 `prompt.md`（特征字典、family 配额缺口、池内 elite、FactorMemory 的 `factor_cards` 与 `avoid_examples`、上一轮拒绝统计），在该目录下启动 `opencode` / `hermes` / `claude` CLI（或 `openai` 直接调用），输出存 `agent_response.txt`，候选写 `candidates.json`。Agent 用 `python -m agent_market.factor_lab.agent_probe --context context/prepare.json --expr="<expr>"` 自测，probe 只读截断后的面板。
3. **复核**：workflow 在进程内用同一 probe 重新评估每个候选（不信任 agent 自报指标）；拒绝原因全部属于 `high_exposure_r2` / `low_residual_ratio` / `nonpositive_fitness`、且 max(|raw IC|, |OOS IC|) 过 `ic_gate` 的 near-miss 候选，每轮挑一个按 `llm_miner_v2.build_refinement_prompt` 做一次定向修复（`loop_XXXX/repair/`）。被拒候选写入 FactorMemory failure card，下一轮作为 `avoid_examples` 注入。
4. **因子级 holdout 审计**（REAL_TEST3，pre-holdout 历史只作 warm-up，`real_test3[1]` 及之后的行与 label 终点越过它的 label 都被截掉）：先在 pre-holdout 面板上按 `--export-n` / `--export-corr-gate` 做 diverse export，得到的 `selected` 从此冻结，REAL_TEST3 结果不再剔除或重排其中任何因子，只决定整批通过与否：`selected` 非空且单因子通过比例 ≥ `--holdout-min-pass-rate`（默认 0.7，取值 (0, 1]）才算通过，否则 `factor_audit` 失败。单因子检查为：3 段符号稳定且与验证期同号、相对随机表达式 IC lift ≥ `holdout_min_lift`（1.5）、top/bottom 20% long-short 为正、exposure R² ≤ `pure_residual_exposure_r2_gate`（0.90），另记 turnover 和 lag 1/3/6/12/24 自相关。产物 `workflow/holdout_validation.json`、`holdout_factor_report.json`、`holdout_exposure_report.json`。冻结前，若 `prune_vampire_factors`（默认开，`--no-prune-vampires` 关闭）且 diverse export 多于 1 个因子，先在 pre-holdout 面板上（只含 cut 之前的行，从 `val3[0]` 开始交易，风控参数与 REAL_TEST3 rank gate 相同）跑美元账单，剔除 `fee_vampire` / `loser`，至少保留边际最好的一个，报告写 `workflow/val_factor_pnl.json` / `.md`。审计之后对冻结的 `selected` 在 REAL_TEST3（`real_test3[1]` 之前的行）跑同样的账单，写 `workflow/holdout_factor_pnl.json` / `.md`，只导出、不剔除也不重排。
5. **组合 gate**：全部 `selected` 写入 `workflow/holdout_candidates.json`，`--portfolio-gate both|rank|lean`（默认 `both`）在 REAL_TEST3 上跑 `rank-backtest` 和 / 或 `mine-lean-gate`，支持 `--lean-gate-stop-mode {stateful,none}` 与持仓缓冲 `--lean-gate-hold-score-threshold` / `--lean-gate-hold-buffer-k` 压降换手，阈值为 `lean_gate_min_final_equity`（1.0）、`lean_gate_max_drawdown_pct`（25）、`lean_gate_min_trades`（80），结果写 `workflow/portfolio_gate.json`；找不到 LEAN binary 视为失败。

全部通过才导出全部 `selected` 到 `user_data/freqai_expressions_<tag>.json`（含 hypothesis、orthogonality_claim、train / val / holdout IC、neutralized_ic、exposure_r2、turnover、family、sign_agree、origin，以及 REAL_TEST3 美元字段 `holdout_standalone_net_usd`、`holdout_marginal_net_usd`、`holdout_gross_usd`、`holdout_friction_usd`、`holdout_max_dd_usd`、`pnl_verdict`）、写 `gate_pass=True` 的 factor card（metrics 只含 TRAIN3 + VAL3 指标）并同步 Factor Hub；任一 gate 失败则只在本次 run 目录写诊断（`workflow/holdout_*.json`、`portfolio_gate.json`），不写 FactorMemory，`workflow_summary.json` 状态 `gate_failed`、以非 0 退出，不导出也不同步。两种情况都写 `workflow_summary.json` / `.md`，其中含 VAL3 / REAL_TEST3 美元账单摘要和 `val_pruned`；美元字段不进入 FactorMemory。

Agent 相关选项：`--agent {auto,opencode,hermes,claude,openai}`、`--model`、`--opencode-mode`、`--hermes-provider`、`--hermes-reasoning-effort`、`--hermes-toolsets`、`--hermes-yolo`、`--max-turns`、`--stale-timeout`；导出与审计选项 `--export-n`、`--export-corr-gate`、`--holdout-min-pass-rate`；美元账单选项 `--capital-usd`（10000）、`--min-notional-usd`（10）、`--no-prune-vampires`。`--agent auto` 下若 `opencode` 没有配置模型（既无 `--model` 也无 `OPENCODE_MODEL`）而 `hermes` 可用，则改用 `hermes`。`--agent claude` 只能显式指定：`claude -p --restricted --safe-mode --strict-mcp-config --permission-mode dontAsk`，禁用用户 / 项目的 settings、hook、插件、skills、CLAUDE.md 和 MCP，并将文件工具限制在循环目录内，工具仅 Read / Write / Edit / Glob / Grep 与单条 probe 命令前缀的 Bash（外加 Claude Code 自判只读的命令如 `echo`），其余一律拒绝；子进程环境只保留 `HOME` / `PATH` / `LANG` / `LC_*` / `PYTHONPATH` / `AGENT_MARKET_*`；`--model` 可选，`--max-turns` 原样传入，触达 `Reached max turns` 且尚未写出 `candidates.json` 时该轮记 0 候选继续后续轮次，其余非 0 退出码立即按失败中止。Workflow 固定使用 composite（TRAIN3 + VAL3）评估；`--purify-mode` 为 `off` 时自动改为 `neutralized`，显式的 `clean` / `blend` 保持不变。FactorMemory 只记录 Stage 2/3（搜索期）信息，读取时也会丢弃旧版本留下的 `stage == "holdout"` failure card。

`--stop-before-holdout`：Stage 3 之后照常做 diverse export 与 VAL3 美元账单剔除，然后把冻结的 `selected` 写入 `workflow/frozen_selection.json`（含 `val_pruned`、VAL3 账单摘要）并返回，不跑 REAL_TEST3 审计、REAL_TEST3 账单和组合 gate，不导出、不写 `workflow_summary.json`，也不产生任何 `holdout_*` / `portfolio_gate.json` 文件。

### Tensor 因子（`--factor-kind tensor`）

与 DSL 并列的第二种因子形式，默认关闭（`--factor-kind dsl`，行为与之前相同）。代码在 `tensor_factor.py`（契约、算子、AST 白名单、前缀不变性 gate、统一求值器）和 `tensor_kernel.py`（批量打分）。

- **形式**：agent 在循环目录写 `candidates.py`：若干顶层 `def name(raw, ops, **params)` 加一个 `CANDIDATES = [{"fn", "name", "family", "hypothesis", "orthogonality_claim", "params"}]` 字面量；`params` 为一个 dict 或 dict 列表，每个 dict 是一个变体 `<name>_<i>`。函数返回 (T, N) float64 矩阵（T = 日期，N = 币对）。`raw["<列>"]` 是面板任意数值列的 (T, N) 只读矩阵（无 K 线处为 NaN，列不写死，`__` 开头的标签列不暴露），另有 `raw["pairs"]` / `raw["btc_idx"]` / `raw["eth_idx"]` / `raw["dates"]`；`ops` 为因果算子（`roll_*`、`ewm`、`decay_linear`、`ts_z`、`robust_z`、`shift(n>=0)`、`diff`、`pct_change`、`event_ewm`、`xs_rank` / `xs_zscore` / `xs_demean` / `xs_median`、`btc_lead_resid`），`np` 只给白名单函数。
- **存储**：因子串为 `tensor:` + `{"function","params","source"}` 的紧凑 JSON；导出行（`freqai_expressions_<tag>.json`）额外带 `kind: "tensor"`、`function`、`params`、`source`。
- **Gate**（每个变体）：特征覆盖检查（按源码里的 `raw["col"]` 字面量）、AST 白名单（无 import / 属性赋值 / try / with / class / global / dunder / I/O）、30 s 墙钟上限（SIGALRM，须在主线程）、输出须为 (T, N) 浮点且无 inf、前缀不变性（在两个切点改写切点之后的行，切点之前的输出不得变化，否则 `lookahead_violation`），之后与 DSL 因子相同的 IC / 符号 / fitness / exposure / 池相关性 gate。AST 白名单只防误用，不是安全边界，只运行自己 agent 写的代码；前缀 gate 只测两个切点。
- **批量 probe**：`python -m agent_market.factor_lab.agent_probe --context <prepare.json> --tensor-file candidates.py` 一次评估整个文件，打印紧凑 JSON 表（每变体一行：passes、rejection_reasons、val_ic、train_ic、neutralized_ic、exposure_r2、sign_agree、turnover、active_frac、max_corr_to_pool、collision_expression）；文件不合法时打印 `{"error"}` 并以 2 退出。`--agent claude` 的工具白名单不变（同一 probe 命令前缀）。Tensor 变体不做 near-miss 定向修复。
- **批量 kernel**：`TensorKernel` 对面板只算一次 label、exposure、窗口等状态（可缓存到 `workflow/tensor_kernel_cache/`），对多个候选矩阵复现 `mining.eval_ic` 的 purified composite 路径（与参考实现误差 < 1e-9）；不支持的配置回落到参考路径（结果中 `kernel_path` 为 `reference`）。
- **统一求值**：`tensor_factor.factor_values` 是 DSL（逐币对）与 tensor（整面板一次）共用的求值器，`rank_portfolio_signals._eval_expression_by_pair` 调用它，因此 `factor-pnl`、`compute_ensemble_scores`、`live_evaluator` 与 `ELRankPortfolioLeverageStrategy` 都走同一路径；加载 tensor 记录时重新跑 AST 检查。
- **数据提示**：`cg_taker_buy_usd` / `cg_taker_sell_usd` 看起来按币计价而非 USD（未独立确认），prompt 要求只用无量纲形式如 `buy / (buy + sell)`。
- **实验**：`scripts/experiments/exp1_probe_bench.py` 在保存的 pre-holdout 面板上对比一次性批量 probe 与 Unix socket 常驻 daemon 原型（100 变体、冷启动 / 热延迟、抛异常 / 死循环 / 超大分配的表现），原始数据写 `artifacts/tensor_proto/exp1_probe_bench.json`。

## 数据和产物

`strategy-loop --formal`（及其他非 `single` 晋升路径）还必须显式设置
`--benchmark-suite <已有冻结基准目录或 manifest.json>`。控制器用实际
validation / blind Freqtrade summary 和执行命令对应的策略代码运行该 pack，
保存 `benchmark_verdict.json` 后才允许晋升；缺少 pack、summary、策略文件或
基准执行错误均为 `insufficient_evidence`，不替换为默认指标。基准阈值不变。
deepresearch 本地审计只运行一次，`context.json` 保留晋升决定之前的输入；
最终晋升结果写在 `final_blind_status.json`，不会反过来覆盖授权时的审计上下文。

| 路径 | 说明 |
|---|---|
| `user_data/data/kucoin/*.feather` | KuCoin spot OHLCV |
| `user_data/data/okx/futures/*-futures.feather` | OKX futures OHLCV |
| `user_data/data/coinglass/*-cg.feather` | Coinglass 历史持仓 / 资金费率 / 多空爆仓序列 |
| `user_data/data/coinglass_pro/<PAIR>-<tf>-cgpro.feather`、`coinbase_premium-<tf>.feather` | Coinglass Pro 历史（`data coinglass-pro`，见下文） |
| `user_data/data/lsr/*-lsr.feather` | LSR 批量自选池聪明钱与巨鲸历史累积快照 |
| `user_data/freqai_expressions.json` | 当前部署因子库 |
| `user_data/freqai_expressions_<tag>.json` | 因子库快照 |
| `artifacts/factor_lab/<subcmd>/` | 挖掘、验证、报告等产物 |
| `artifacts/rank_portfolio/<tag>/signals/` | rank portfolio per-pair 信号 |
| `artifacts/factor_lab/factor_pnl/<tag>/` | `factor-pnl` 美元账单 |
| `artifacts/factor_lab/shadow/<shadow_id>/` | `shadow-step` / `shadow-reconcile` 影子盘状态、逐 K 线信号与净值对账单 |
| `user_data/selected_factors_arm3_16coin_8h.json` | 16 币种 `4h` 降频平滑趋势因子冻结规格（`Arm 3: vol_adj_trend_42`） |
| `user_data/config_okx_futures_shadow_dryrun.json` | OKX 16 币种永续零密钥 `dry_run=true`（`$10,000` 虚拟资金、`8h` 调仓、`|z|>=1.1`、LSR 拥挤度衰减 + KOL 共识刹车）影子盘默认配置 |

### Coinglass Pro 历史（`data coinglass-pro`）

`python scripts/factor_lab.py data coinglass-pro --timeframe 4h [--pairs ...] [--start ...] [--end ...] [--data-dir ...]` 调用 `coinglass_history.download_coinglass_pro_history`，按币对增量写 `<PAIR>-<tf>-cgpro.feather`，并写全市场一份 `coinbase_premium-<tf>.feather`，目录默认 `default_coinglass_pro_dir()`（`user_data/data/coinglass_pro/`）；默认每请求间隔 6.3 s 以守住 Pro 的 10 次 / 60 s 限速。

- `CG_PRO_COLS`（16 列）：`cg_taker_buy_usd`、`cg_taker_sell_usd`、`cg_top_pos_long_pct`、`cg_top_pos_short_pct`、`cg_top_pos_ls_ratio`、`cg_top_acct_ls_ratio`、`cg_global_acct_ls_ratio`、`cg_agg_oi_open` / `high` / `low` / `close`、`cg_agg_liq_long_usd`、`cg_agg_liq_short_usd`、`cg_ob_bids_usd`、`cg_ob_asks_usd`。`cg_taker_buy_usd` / `cg_taker_sell_usd` 看起来按币计价而非 USD（未独立确认），只宜用无量纲形式如 `buy / (buy + sell)`。
- `CG_CB_PREMIUM_COLS`（2 列）：`cg_cb_premium`、`cg_cb_premium_rate`。
- `live_evaluator.enrich_pair_ohlcv_in_memory` 新增 `cg_pro_dir`（默认 `coinglass` 目录旁的 `coinglass_pro/`），`side_feature_dirs` 返回同名键；同周期因果合并（K 线 `date` 取该时刻开盘的 bar）Pro 列、Coinbase premium 列，以及 `*-cg.feather` 里的 `cg_oi_open/high/low`、`cg_funding_open/high/low`。目前磁盘上的 Pro 文件只有 4h，1h 面板没有 Pro 列。
- LSR 快照（`lsr_collector.parse_lsr_signal_row`）新增 `long_avg_entry`、`short_avg_entry`、`whale_long_avg_entry`、`whale_short_avg_entry`（平均开仓价，不是现价）。

### 实时逐 K 线自求值与零密钥影子盘（`live_evaluator` + `shadow_trading`）

- **策略双模自求值**：`user_data/strategies/ELRankPortfolioLeverageStrategy.py` 通过 `RP_SIGNAL_MODE=auto|live|static`（默认 `auto`）工作：静态信号覆盖当前 K 线时走原有 `signals/*.feather`；一旦进入新闭合 K 线或设为 `live`，自动调用 `live_evaluator.py` 在内存中因果合并 OHLCV 衍生特征、`data/funding/`、`data/coinglass/`（含 `1h` 下的 `4h` MTF）与 `data/lsr/` 旁路序列，求值 `freqai_expressions*.json` / `selected_factors.json`，并叠加可选 LSR 拥挤度衰减与 `consensus_overlay` 宏观风险刹车，绝不污染 6 列原始 OHLCV feather。
- **硬安全门禁与净值对账**：`shadow-step` 与 `scripts/freqtrade_cli.py trade` 均强制执行 `assert_zero_key_dry_run_config`（要求布尔 `dry_run=true` 且 `exchange.key/secret/password` 与相关环境变量全空）。`shadow-reconcile` 对已跑区间独立重跑全窗口批量 `factor-pnl` 账本，核验因果无前视条件下的净值漂移（`equity_drift_usd`）与仓位一致率（`position_match_rate`）。

## 依赖

Factor Lab 完整功能需要完整依赖；只安装本分支最小依赖 `requirements-dev.txt`（`make install`）时够跑测试和 `--help`，但会缺训练库（如 `torch`）或 backtest 运行时（freqtrade）。

```bash
pip install -c constraints.txt -r requirements-full.txt
pip install --no-deps -e .
```

## 验证

```bash
python scripts/factor_lab.py --help
pytest tests/test_rank_portfolio.py tests/test_factor_pnl.py -q
pytest tests/test_tensor_factor.py tests/test_tensor_kernel.py tests/test_tensor_workflow.py tests/test_tensor_downstream.py -q
```
