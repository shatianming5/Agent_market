# Factor Lab 研究 CLI

[返回主 README](../../../README.md)

Factor Lab 是 crypto / Freqtrade 研究方向的统一 CLI，覆盖数据下载、特征合并、因子挖掘、验证、rank portfolio 和 Factor Hub。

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
| `fmz-basket pull` / `build` / `backtest` | FMZ 策略 554997（山寨永续篮子）：按窗口拉原始数据、构建数据包和 FMZ 源码、跑 4 组 FMZ 云回测并算指标（见 [fmz_basket.md](fmz_basket.md)） |
| `mine` | 5 阶段 Agentic 因子挖掘 workflow（默认 `stop_before_holdout=True`、`Lean_K2` 中性化、结构化 `clean_knowledge_<tf>.json`；见下文） |
| `mine-export` | 导出挖掘结果 Top-N；Agentic workflow 挖过的 tag（`mining/<tag>/workflow/` 存在）不写 `freqai_expressions_<tag>.json`，直接报错（该文件只由 `mine` 在 gate 全过后写），`--diverse` 写自己的 `_diverse` 文件，除非该文件名正好是另一个 Agentic tag 的 gated 导出 |
| `factor-report` | 生成 IC / turnover / decay 诊断 |
| `exposure-report` | 因子收益 exposure attribution |
| `cache` | 查看或清理 Factor Lab cache |
| `memory-audit` | 审计 factor memory 覆盖、snoop 标签、重复和可交易性 |
| `validate` | 子区间稳定性、随机 baseline、相关性审计（须显式传 `--start` / `--end`） |
| `rank-export` | 导出 rank portfolio 因子和 per-pair 信号 |
| `rank-backtest` | rank portfolio research backtest |
| `factor-pnl` | 因子组合美元账单（手续费 / 滑点 / 资金费）与单因子单独、留一贡献（须显式传 `--start` / `--end`，支持 `--basis`/`--weighting`/`--ewma-lambda`/`--horizon-mode`，见下文） |
| `shadow-step` | 零实盘密钥 `dry_run=true` 影子盘单步推进（逐 K 线驱动 `ELRankPortfolioLeverageStrategy` 内存合并特征与实时求值） |
| `shadow-reconcile` | 对比影子盘逐 K 线虚拟美元账本与全窗口批量 `factor-pnl` 回测预期净值，量化净值与仓位漂移 |
| `rank-sweep` | 扫 top-k、gross-cap 等配置 |
| `deploy` | 因子库部署管理 |
| `hub` | Factor Hub 初始化、迁移、服务、UI |

## 常用命令

```bash
python scripts/factor_lab.py data okx-futures
python scripts/factor_lab.py features all
python scripts/factor_lab.py mine --tag exp1 --rounds 5                  # 默认 --agent auto = 本机 claude CLI（无头 claude -p），--stop-before-holdout=True
python scripts/factor_lab.py mine --tag exp1 --rounds 5 --agent openai   # OpenAI 兼容 API，单次调用，没有工具
python scripts/factor_lab.py validate user_data/freqai_expressions_exp1.json --start 2025-11-02 --end 2026-02-27
```

Rank portfolio：

```bash
python scripts/factor_lab.py rank-export --tag exp1 --n 50 --risk-profile aggressive
python scripts/factor_lab.py rank-backtest --tag exp1 --venue okx --top-k 3 --gross-cap 10 --start 2025-12-01 --end 2026-04-12
python scripts/factor_lab.py rank-sweep --tag exp1 --venue okx --start 2025-12-01 --end 2026-04-12
python scripts/factor_lab.py factor-pnl --expressions-file user_data/freqai_expressions_exp1.json --timeframe 4h \
    --capital-usd 10000 --min-notional-usd 10 --start 2025-12-01 --end 2026-04-12
```

### 因子美元账单（factor-pnl）

`factor-pnl` 取 `--expressions-file` / `--candidate-state`（或 `--tag` 的 checkpoint / 导出文件）中前 `--n` 个因子，按文件顺序、不过 rank-export 的选择 gate，方向由 `factor_direction` 给出：行里带 `frozen_direction`（agentic `mine` 冻结选择时写入导出文件）就用它；没有时，agentic `mine` 的候选（`origin` 以 `agent:` 开头；`--tag` 先读的 checkpoint survivors 就是这种，它们在冻结之前保存）取 `raw_ic`（为 0 时取 `oos_ic`）的符号，与 gate 冻结的方向相同，其他候选取 `neutralized_ic`（为 0 时取 `oos_ic`）的符号。`rank-export` 的 `select_factor_records`（`rank-backtest` 经它出信号）和影子盘 `live_evaluator` 在行里没有 `direction` 时也读这个函数，所以 `factor-pnl`、`rank-export`、`rank-backtest` 带不带 `--tag` 都与审计、账本和 gate 用同一个方向。权重按 `_factor_score` 归一。特征 / venue 解析、warm-up 与 `rank-export` 相同（`_warmup_start_for_rank_signals`：30 天风控列预热，与「rolling-IC edge 回看 + 入选表达式中最长的回看窗口」取大者；窗口由 `expression_lookback_bars` 从表达式里的常量窗口参数（字面量或 `24*7` 这类常量算式）读出，嵌套窗口相加，`ema` 按 IIR 尾部权重衰减到 `1e-12` 所需的根数计；预热报告写进 `factor_pnl.json`、`rank_export.json`、`rank-sweep` 的 `sweep.json`、agentic `mine` 的 `workflow/val_factor_pnl.json` / `holdout_factor_pnl.json` 和 FMZ gate 结果的 `signal_warmup`，其中 `panel_start` 是面板实际起点，`panel_covers_warmup` 为 `false` 表示面板没退到预热起点、最前面的 bar 历史不足），周期支持 1m / 5m / 15m / 1h / 4h / 1d，venue 为 okx / bybit / binance。未给出的 `--top-k`、`--gross-cap`、`--net-cap`、`--single-pair-cap`、`--side-mode`、`--score-threshold`、`--hold-score-threshold`、`--hold-buffer-k`、`--stop-mode`、`--rebalance-hours`、`--rebalance-minutes`、`--leverage-cap` 沿用 `--risk-profile aggressive`，`--fee-rate` / `--slippage` 默认 0.0004 / 0.0003（每边）。输出 `artifacts/factor_lab/factor_pnl/<tag>/factor_pnl.json` 与中文 `factor_pnl.md`（或 `--out-dir`），终端打印紧凑表。

- **账本**：与 `rank-backtest` 同一套成交物理（下一根 open 进、再下一根 open 出，`--stop-mode {stateful,none}` 默认 `stateful` 触发 `rp_stop_pct` 止损后计入平仓手续费/滑点并空仓锁定至下次 `rp_rebalance`，`none` 关闭盘中止损以对齐纯调仓引擎，`--hold-score-threshold` / `--hold-buffer-k` 为已持仓标的提供滞回缓冲以压降换手，`rp_liq_distance` 强平，`AccountRiskController`；经 Gate 3 Round-4 主人决定 `A1`（`2026-12-03T18:52:42-05:00`）确认，`RiskConfig.daily_loss_limit` 在全 profile（含 `aggressive` 与 `unified`/`phase2`）均默认设为 `1.0`，统一禁用旧 `-6%` 单日 `daily_halt` 以消除 `mine` / `rank-*` / `factor-pnl` / `fmz_gate` / `shadow-step` / `ELRankPortfolioLeverageStrategy` 之间的熔断分叉，并披露在 pre-cut 数据上 `1.0` 相比 `0.06` 会改变 `c1` 等旧 `aggressive` 账本输出）。`simulate_dollar_ledger` 返回字典记录 `"holding_mode": mode`，默认参数 `holding_mode=None` 读取环境变量 `AGENT_MARKET_HOLDING_MODE` 并回退 `"fixed_contracts"`（两次目标权重变化之间持仓固定合约张数不动，按 `Close[t]` 定张数并在 `Open[t+1]` 成交，与 FMZ / 实盘同口径）；`shadow_trading.py`、`workflow.py` 等生产非归档调用点显式传入 `holding_mode="fixed_contracts"` 以防止 `AGENT_MARKET_HOLDING_MODE` 泄漏。若需在不改动已锁定 SHA256 的 `scripts/experiments/` 归档脚本下复现 Phase 2 历史账本，须同时设置 `AGENT_MARKET_HOLDING_MODE=constant_weight RP_DAILY_LOSS_LIMIT=0.06`（原因：`phase2_pool_50c.py:963` 的 `Arm1` 基线与 `phase2_e3_203_reuse_16c.py:565` 使用了旧 `aggressive` profile，需同时加 `RP_DAILY_LOSS_LIMIT=0.06` 还原当时 `6%` 单日熔断；而 `verify_ledger_equivalence_50c` 在第 `903` 行显式传 `0.99`，仅受 `AGENT_MARKET_HOLDING_MODE` 影响），显式传入 `holding_mode="constant_weight"` 也可切回每根 K 线按权益比例重算仓位，此时 `--min-notional-usd 0` 的 `end_equity_usd / capital_usd` 与 `run_research_backtest` 的 `end_equity` 一致。所有统一权重路径默认采用 `rebalance_anchor="utc_epoch"`（锚定 `1970-01-01T00:00:00Z` 整周期格点，可选 `"window_start"`）。每根 K 线 `净 = 毛收益 - 手续费 - 滑点 - 资金费`，期末 `net_pnl_usd = gross_pnl_usd - fee_usd - slippage_usd - funding_cost_usd`，只有权益被打穿到 0 时差额记入 `bankruptcy_truncation_usd`。
- **最小名义**：新开仓名义低于 `--min-notional-usd` 跳过；非平仓调仓的变动名义在 (0, 最小名义) 之间时保持原仓位；两者都计入 `min_notional_skips`。
- **资金费**：支持 **8h**（UTC `00:00 / 08:00 / 16:00`）与 **4h**（UTC `00:00 / 04:00 / 08:00 / 12:00 / 16:00 / 20:00`，依据因果 PIT `inferred_funding_interval_hours` 及 `funding_rate_4h_cashflow` / `funding_rate_8h_equiv` 判定）结算周期，每个结算点只收一次，由结算时刻持有的仓位付：第 T 根 K 线定下的仓位从该交易对下一根 K 线的 open 持有到再下一根的 open（价格盈亏算的也是这一段），左闭右开，所以正好落在 K 线边界上的结算点归边界开出的那个仓位（任何周期、数据有缺口时都一样：15m 只在开盘时刻等于结算点的那根 K 线上收，1d 一个仓位付持有那天的 3 次（8h）或 6 次（4h），缺口里的结算点归跨过缺口的那个仓位；每个交易对最后两根 K 线定下的仓位没有完整的持有区间（最后一根没有进场价，倒数第二根在最后一根的 open 进场、数据里没有出场价），不记价格盈亏，也不收资金费；`rank-backtest` 的 `run_research_backtest` 用同一个 `_hold_spans` / `_settlements`），费率来自 `user_data/data/funding/{SYM}_USDT-funding.feather`（及 4h 序列 `funding_4h/`），缺失时用 `DEFAULT_FUNDING_8H`；费率为正时多头付、空头收，`funding_cost_usd` 为正表示支出。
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

1. **准备**：检查 TRAIN3 / VAL3 / `val_windows` 均不晚于 `real_test3[0]`（否则 `ValueError`），解析 agent（`--agent auto` 就是本机的 `claude` CLI，PATH 上没有就报错并列出可选项：`--agent openai`），然后才加载数据。OHLCV 目录（`<data>/<venue>/futures` 或 `<data>/<exchange>`）旁若有 `<data>/funding|coinglass|coinglass_pro|lsr/`，`mining.build_big`（组合 gate 的目标权重也在它的面板上算）与 `rank-backtest` / `factor-pnl` 用的 `load_feature_panel` 都调用影子盘同一个 `live_evaluator.enrich_pair_ohlcv_in_memory` 在内存里因果合并旁路特征（`side_feature_dirs` 还认 `<data>/coinglass_pro/`，见下文 Coinglass Pro 一节）（不写回 feather，面板缓存键含旁路文件指纹），所以挖出的列影子盘都能求值；没有这些目录时行为不变。写 `workflow/pre_holdout_panel.feather`：只保留 `date < real_test3[0] - embargo_bars × timeframe` 的行，且 forward label 的终点 `t + label_period` 落到 cut 之后的行把 label 置 NaN，因此 agent 能看到的面板里没有 REAL_TEST3 的价格或收益。
2. **Agent 搜索**：每轮写 `iterations/loop_XXXX/context/prepare.json` 与 `prompt.md`（特征字典、family 配额缺口、池内 elite、FactorMemory 的 `factor_cards` 与 `avoid_examples`、上一轮拒绝统计，以及 `clean_knowledge_<timeframe>.json` 的结构化 `Search-Train` 因果条目；受 `N8` 污染的 `knowledge.md` 文本注入已永久禁用），在该目录下启动 `claude` CLI（或 `openai` 直接调用），输出存 `agent_response.txt`，候选写 `candidates.json`。Agent 用 `python -m agent_market.factor_lab.agent_probe --context context/prepare.json --expr="<expr>"` 自测（`probe_basis="lean_k2"`、强制 `warmup_bars <= 360`、跨函数 `canonical_ast_body_key` 去重、`dup_corr < 0.85`、XS Newey-West `|t| >= 1.96` (`nw_maxlags=12`) + 符号一致、前缀因果性与 `reb=12, lam=0.0` 阻尼净收益门槛）。命令行 probe 只在 TRAIN3 上打分（`agent_probe.search_view`）：面板截到 `val3[0]` 减 embargo，label 越过该点的置 NaN，TRAIN3 后三分之一（前面先空出 `label_period + embargo_bars` 根）当验证窗口，输出里的 `validation` 就是这个窗口；VAL3 只由 workflow 在进程内看一次（第 3 步）。依据是 `scripts/experiments/exp3_preholdout_splits.py` 的 pre-holdout walk-forward：搜索阶段能看验证窗口时选出的因子在验证窗口赚、样本外亏。整个搜索都在这个视图上：搜索轮次、near-miss 修复、`prepare.json`（`feature_stats`、`panel_max_date`、`search_cut`，不含 run 配置和 VAL3 / REAL_TEST3 日期）、池内 elite、`avoid_examples`、上一轮拒绝统计和 FactorMemory 卡片上的指标都是 TRAIN3 数字。最后一轮之后 workflow 在进程内对 survivors 用完整 pre-holdout 面板（TRAIN3 + VAL3 composite）重新打分一次（`workflow/val3_filter.json`）：过同一套 probe gate 的才留下，VAL3 剪枝和冻结 `selected` 只在留下的因子上做。两个视图上 probe 都要求 `train_ic` 非 0 且 `|train_ic| >= 0.6 × ic_gate`（默认 0.015，否则 `low_train_ic`），并要求 `train_ic` 与验证窗口的 `oos_ic` 同号（否则 `train_oos_sign_flip`）：搜索视图上 train 是 TRAIN3 前三分之二、验证窗口是后三分之一，VAL3 过滤时分别是 TRAIN3 和 VAL3；这两条都不算 near-miss。续跑旧 checkpoint 时已存的 survivors 不会在搜索视图上按 `train_ic` 重判（VAL3 过滤照样判），要重判用 `--no-resume`。Probe 读的 run 配置来自准备阶段写的 `workflow/prepare.json`（agent 可写目录之外）。在搜索视图之前写下的 checkpoint 或轮次（`prepare.json` 没有 `search_view`）续跑时被拒绝，`factor_kind` 不同的也拒绝。Probe 不采信 context 里的 `panel_path`（context 文件 agent 自己能写）：它只读 `--context` 所在 run 目录（`<run>/iterations/loop_XXXX/context/` 往上三层）里准备阶段写的 `workflow/pre_holdout_panel.feather`；context 指向别的路径、该 run 目录下没有这个面板、或 probe 的工作目录不在这个 run 的 `iterations/` 之下（agent 的工作目录是自己那一轮的目录或其中的 `repair/`，Bash 白名单里没有 `cd`；别的 run 的面板可能盖到本 run 的 REAL_TEST3），就在 stderr 报错并以退出码 2 结束，不求值。probe 不给用到全样本统计的候选打分：`z(x)`、单参数 `zscore(x)`、`winsorize(x, p)`（均值 / 标准差 / 分位数取自整段样本，含未来 K 线）、截面函数 `rank_xs` / `zscore_xs` / `corr_xs` / `neutralize`（不论参数怎么写，在 probe 打分用的单交易对序列上都等于整段样本的排名或标准化）以及 `n` 不是正的整数值常量（`3`、`3.0` 都算）的 `pct_change(x, n)`，一律以 `lookahead` 拒绝，理由里给出替代写法 `ts_z(x, window)`；prompt 的函数列表也不列出这些函数，并写明它们会被拒绝。表达式引擎本身没变，已保存因子库里的这些写法照常求值。
3. **复核**：workflow 在进程内用同一 probe 重新评估每个候选（不信任 agent 自报指标）。probe 以 `ic_sign_flip` 拒绝 raw IC 和 neutralized IC 符号相反的候选：两个都是搜索视图上的值（VAL3 过滤时再用 TRAIN3 + VAL3 composite 的值判一次），都不为 0 且一正一负才算，任一个为 0 或没有量到不算。这种因子量到的 edge 在去掉暴露之后的残差里，方向和实际交易的原始序列相反，交易方向定不下来。`--purify-mode` 的 `neutralized`（默认；`off` 在这条流程里按它算）、`clean`、`blend` 都同时量这两个 IC，三种模式下规则都生效，没有开关（默认 `--purify-basis lean_k2`）。拒绝原因全部属于 `high_exposure_r2` / `low_residual_ratio` / `nonpositive_fitness` / `ic_sign_flip`、且 max(|raw IC|, |OOS IC|) 过 `ic_gate` 的 near-miss 候选，每轮挑一个按 `llm_miner_v2.build_refinement_prompt` 做一次定向修复（`loop_XXXX/repair/`）；`ic_sign_flip` 的修复提示写明两个 IC 的值、整体取负没有用（两个符号一起翻）、要去掉或中性化由暴露驱动的那一项，修复后的表达式照样过同一个 probe。被拒候选写入 FactorMemory failure card，下一轮作为 `avoid_examples` 注入：取同一 timeframe 里 `generated_at` 最近的 10 张（同一个候选再次被拒会刷新它的时间）。workflow 写的每张 failure card 都记 `search_cut`：写卡那次 run 的搜索截止时刻（`val3[0]` 减 `embargo_bars` 根 K 线，`holdout_audit.search_cut`）。被选中的 factor card 带搜索期（TRAIN3）指标，但“被选中”本身是 VAL3 的结果，所以它的 `search_cut` 记 pre-holdout 截止时刻（REAL_TEST3 起点减 embargo，即 `workflow_summary.json` 的 `pre_holdout_cut`）。组 prompt 时两种卡都只用 `search_cut` 不晚于本次 run 搜索截止时刻的：别的 tag 的数据可能盖到本次的 VAL3 或 REAL_TEST3。没有这一项的卡（本改动之前写的）不再进 prompt，但仍留在 FactorMemory 里，`memory-audit` 照样列出。续跑时，checkpoint 里 probe 现在按 look-ahead 拒绝的 survivor（旧版本存下的）在选择前丢掉，`workflow_summary.json` 的 `resume_dropped_lookahead` 和 `workflow_summary.md` 列出它们。checkpoint 里 raw IC 和 neutralized IC 符号相反的 survivor（这条规则之前存下的）同样在选择前丢掉，按 checkpoint 里存的这两个 IC 判断，不重新打分，列在 `resume_dropped_ic_sign_flip` 和 `workflow_summary.md` 里；checkpoint 文件只在这次续跑还要再跑搜索轮次时，才按丢掉之后的 survivors 重写。所以冻结的 `selected` 里没有这种因子。
4. **因子级 holdout 审计**（REAL_TEST3，pre-holdout 历史只作 warm-up，`real_test3[1]` 及之后的行与 label 终点越过它的 label 都被截掉）：先在 pre-holdout 面板上按 `--export-n` / `--export-corr-gate` 做 diverse export，得到的 `selected` 从此冻结，每个因子的方向同时定下（`holdout_audit.freeze_directions`：原始表达式验证期 IC 即 `raw_ic` 的符号，为 0 时取 `oos_ic`；写入 `frozen_direction`），之后的 VAL3 剪枝账单、REAL_TEST3 美元账单、FMZ gate 和导出都读这一个方向（holdout 审计按同一规则自己算，结果相同），REAL_TEST3 结果不再剔除或重排其中任何因子，只决定整批通过与否：`selected` 非空且单因子通过比例 ≥ `--holdout-min-pass-rate`（默认 0.7，取值 (0, 1]）才算通过，否则 `factor_audit` 失败。单因子检查为：3 段符号稳定且与冻结方向同号、相对随机表达式 IC lift ≥ `holdout_min_lift`（1.5；没有任何随机表达式算出可用 IC 时 lift 记 0、该项不通过）、top/bottom 20% long-short 为正、exposure R² ≤ `pure_residual_exposure_r2_gate`（0.90），另记 turnover 和 lag 1/3/6/12/24 自相关。产物 `workflow/holdout_validation.json`、`holdout_factor_report.json`、`holdout_exposure_report.json`。冻结前，若 `prune_vampire_factors`（默认开，`--no-prune-vampires` 关闭）且 diverse export 非空（只有 1 个因子也算），先在 pre-holdout 面板上（只含 cut 之前的行，从 `val3[0]` 开始交易，风控参数与 REAL_TEST3 组合 gate 相同）跑美元账单，剔除所有 `fee_vampire` / `loser`，报告写 `workflow/val_factor_pnl.json` / `.md`。剩下的因子组合在 VAL3 的净美元收益必须 > 0：有因子被剔除时，对剩下的组合按同样设置重新记一次组合账（`factor_pnl.mining_window_signals` + `simulate_dollar_ledger`，存进报告的 `kept_portfolio`），没剔除时直接用原组合账；全被剔除或净收益 ≤ 0 时 `selected` 清空，报告记 `val_net_pnl_failed: true`、`val_pruned` 列出全部因子，此时不写 factor card、不记 holdout look、不跑 REAL_TEST3 审计和账单、不调 FMZ。`frozen_selection.json` 和 `workflow_summary.json` 里的 `val_factor_pnl` 摘要取 `kept_portfolio`，没有它时取剔除前的组合账。Stage 4 的失败按先后只记一项：没有 survivor 记 `mining_no_survivors`，VAL3 过滤后为空记 `val3_filter`，剪枝后 `selected` 为空记 `val3_net_pnl`，其余审计不过记 `factor_audit`。审计之后对冻结的 `selected` 在 REAL_TEST3（`real_test3[1]` 之前的行）跑同样的账单，写 `workflow/holdout_factor_pnl.json` / `.md`，只导出、不剔除也不重排。
5. **组合 gate（FMZ 云回测）**：全部 `selected` 写入 `workflow/holdout_candidates.json`，然后做「权重回放」：目标权重在本地算，撮合和记账交给 FMZ 回测引擎（`src/agent_market/factor_lab/fmz_gate.py`）。
   - **权重**：和 `holdout_factor_pnl` 组合行同一份代码（`factor_pnl.mining_window_signals` → `build_rank_signals`），冻结的 `selected` 不过滤、不重排，风控参数和预热与美元账单相同（预热覆盖冻结表达式的最长回看窗口；面板起点晚于预热起点时，`result.signal_warmup.panel_covers_warmup` 为 `false`，gate 不因此失败，但窗口最前面的 bar 是在历史不足的情况下打分的），仍受 `--portfolio-gate-stop-mode {stateful,none}`、`--portfolio-gate-hold-score-threshold` / `--portfolio-gate-hold-buffer-k` 等 `--portfolio-gate-*` 选项控制。冻结集合里任一因子求值失败，gate 失败（本地账单会把它记 0 继续）。
   - **数据包**：只含 REAL_TEST3 内目标权重、stop_pct、强平距离三者任一相对上一根 bar 有变化的 bar，`{信号 bar 开盘毫秒: {币: [目标权重, stop_pct, liq_distance]}}`，外加调仓 bar 列表（`rp_rebalance`）、bar 周期、币种列表、日亏损 / 周亏损 / 回撤阈值、杠杆上限、最小名义额、stop_mode。下一根 bar 的开盘已到窗口末的信号 bar 不进包。
   - **策略**：模板 `src/agent_market/factor_lab/fmz_gate_strategy.py`，嵌入数据包后随 `run_backtest` 请求内联发送，不保存为 FMZ 策略。每根信号 bar 收盘后 30 秒醒来，每个币只取一次 K 线（同一次醒来里对同一个币再取一次，FMZ 的回测时钟会跳到该币的下一个 tick，之后的下单就晚了）。信号 bar 按 UTC 整周期开盘，和数据包的键一致：1m / 5m / 15m / 1h / 4h 直接取 FMZ 同周期 K 线（1h、4h 实测在 UTC 整周期开盘）；日线取 FMZ 的 1h K 线，在策略里按 UTC 日拼成日 bar（开盘取第一根、最高最低取全天、收盘取最后一根），因为 FMZ 自己的日 K 在 16:00 UTC（UTC+8 零点）开盘，和数据包的 00:00 UTC 对不上；FMZ 返回的 1h K 线如果从这一天开盘之后才开始，这根日 bar 按缺 bar 处理；列表开始得够早的，这一天里缺了哪几个小时（开头、中间或末尾）都不算缺 bar：开盘、收盘取拿到的第一根、最后一根，最高最低取拿到的那些小时，缺了哪几个小时不记录。某个币缺 bar 时（任何周期都一样），这一根对它不做止损和强平检查；只有这根 bar 上要调它的仓，才记入未执行目标并让 gate 失败。FMZ 有时晚交出某根 bar（实测 OKX、1h 引擎周期下有一根晚了 2.5 小时：那时 FMZ 自己的 OKX BTC 1h 和 4h K 线都停在更早的一根，而本地 OKX K 线连续、Binance 回测没有晚 bar，推断是 FMZ 的 OKX 数据在那几个小时没有 tick），这根 bar 的动作就跟着晚。醒来后依次：`LogProfit`；检查强平距离（触及就结束回放），`stop_mode != none` 时检查止损；数据包里有这根 bar 就更新目标；这根 bar 是调仓 bar 就解除止损后的同向禁入；账户级风控（与 `AccountRiskController` 同规则）；按「目标权重 × 当前权益」市价调仓，目标绝对值小的先做（先平后开）。结束时 `Log("FINAL_STATS=…")`（初始 / 期末权益、交易数、止损次数、强平次数、因 FMZ 缺币或缺 bar 没执行的目标数）。
   - **请求**：`begin` / `end` = REAL_TEST3；交易所取 `--portfolio-gate-venue`（`auto` 跟随 `--data-venue`），`okx` → `Futures_OKX`、`binance` → `Futures_Binance`，其他 venue 直接失败；信号周期不在策略的 `PERIODS` 表里（目前 `timeframe_minutes` 接受的 1m / 5m / 15m / 1h / 4h / 1d 都在）也直接失败，不调用 FMZ；初始资金 `--capital-usd`；maker / taker 费率 =（fee_rate + slippage）× 100（%），`slippage` 设 0；引擎周期取信号周期与 1h 中较小者；杠杆 = `leverage_cap` 向上取整。
   - **判定**：阈值是 `portfolio_gate_min_final_equity`（1.0，期末权益 / 初始权益须大于它）、`portfolio_gate_max_drawdown_pct`（25，按逐 bar 权益曲线算）、`portfolio_gate_min_trades`（80）。交易数取策略自己在 `FINAL_STATS` 里的计数，即从空仓开仓的次数（与本地 `simulate_dollar_ledger` 的 `trades` 同口径，翻仓和加减仓不计；FMZ 引擎的 `orders` 字段不可用）。下列任一情况 gate 失败、不导出：调用抛错（没有 `~/.config/fmz/mcp.json`、HTTP 错误、等不到空闲回测槽、引擎错误）；回测状态不是 `done` 或 `errors > 0`；日志里没有 `FINAL_STATS`；权益曲线没记到窗口末（末点距窗口结束超过 1.5 根信号 bar），或不是每根信号 bar 恰好一个点（跳过或重复了某根 bar；点在自己那根 bar 内记得晚不算，晚了多少秒记在结果的 `max_bar_lag_sec`），或点数与策略记的 bar 数不等（曲线开头缺点）；有持仓在一根 bar 内的不利幅度达到本地账单的强平距离（`rp_liq_distance`，本地账单在这里记强平并终止）；有目标因 FMZ 没有该币或该 bar 而未执行；回放的目标 bar 数与数据包不符；三个阈值任一不满足。
   - **产物**：`workflow/portfolio_gate.json`（`mode: "fmz"`，`gates.fmz` 含 status、reason、violations、thresholds 和 result：task_id、交易所、周期、费率、期末权益比、最大回撤 %、交易数、bar 内最大延迟秒数 `max_bar_lag_sec`、目标 bar 数、源码 sha256、耗时、`signal_warmup` 预热报告），权益曲线和 `FINAL_STATS` 写 `workflow/portfolio_gate_fmz_curve.json`。两个文件都不含凭据。

   与本地美元账单的已知差异（所以 gate 的数字不会和 `holdout_factor_pnl` 逐项相等）：

   | 项目 | FMZ gate | 本地账单 |
   |---|---|---|
   | 权重 / 撮合 | 权重本地算，撮合和记账在 FMZ（FMZ 不能求值因子 DSL，也读不到 Coinglass / LSR 数据） | 全部本地 |
   | 资金费 | FMZ 回测引擎自己的模型 | 本地 funding 数据 |
   | 止损 | bar 收盘时模拟：这根 bar 相对其开盘的不利幅度 ≥ stop_pct，收盘后市价平仓（成交价不是止损价）。stop_pct 逐 bar 取值、下一个调仓 bar 才解除同向禁入，这两点与本地相同 | bar 内按止损价成交 |
   | 强平 | 这根 bar 相对其开盘的不利幅度 ≥ `rp_liq_distance` 就结束回放，gate 失败；FMZ 引擎自己的保证金强平照常生效 | 按强平距离记亏损并终止账单，之后照常按阈值判定 |
   | 滑点 | 并入手续费 | 单独一项 |
   | 两次权重变化之间 | 持有固定合约张数 | 默认 `holding_mode=None` 回退 `AGENT_MARKET_HOLDING_MODE`（默认 `"fixed_contracts"`）同样持有固定合约张数，返回值记录 `"holding_mode"`；`shadow_trading.py` / `workflow.py` 等生产调用显式传入 `"fixed_contracts"` 防环境变量泄漏；复现 SHA256 锁定 Phase 2 归档脚本需同时设 `AGENT_MARKET_HOLDING_MODE=constant_weight RP_DAILY_LOSS_LIMIT=0.06`（`phase2_pool_50c.py:963` 与 `phase2_e3_203_reuse_16c.py:565` 用 `aggressive`，而 `verify_ledger_equivalence_50c:903` 显式传 `0.99` 仅受 `AGENT_MARKET_HOLDING_MODE` 影响） |
   | 运行条件 | 需要 `~/.config/fmz/mcp.json`（键 `mcp_url`、`secret_key`，只在调用时读取）和空闲回测槽（FMZ 一个账号同一时间只能跑一个回测，等不到就失败） | 无 |

   `rank-backtest` 仍是独立子命令，不是 `mine` 默认流程的一部分；`--portfolio-gate` 选项已删除。`--portfolio-gate-*` 选项和 `portfolio_gate_*` 配置字段原来叫 `--lean-gate-*` / `lean_gate_*`（LEAN 回测 gate 删除后留下的名字），只改了名字，取值和默认值不变。旧的 `--lean-gate-*` 写法没有别名，命令行解析时直接报错，旧脚本和旧命令行要改成新名字。

全部通过才导出全部 `selected` 到 `user_data/freqai_expressions_<tag>.json`（含 hypothesis、orthogonality_claim、train / val / holdout IC、neutralized_ic、exposure_r2、turnover、family、sign_agree、origin、frozen_direction，以及 REAL_TEST3 美元字段 `holdout_standalone_net_usd`、`holdout_marginal_net_usd`、`holdout_gross_usd`、`holdout_friction_usd`、`holdout_max_dd_usd`、`pnl_verdict`）并同步 Factor Hub；任一 gate 失败则只在本次 run 目录写诊断（`workflow/holdout_*.json`、`portfolio_gate.json`），`workflow_summary.json` 状态 `gate_failed`、以非 0 退出，不导出也不同步。两种情况都写 `workflow_summary.json` / `.md`，其中含 VAL3 / REAL_TEST3 美元账单摘要和 `val_pruned`；美元字段不进入 FactorMemory。

**结构化干净知识账本（clean knowledge ledger）**：替代原先受 `N8` 污染的 markdown `knowledge.md` 页面（`KNOWLEDGE_INJECTION_DISABLED = True`，不再读取、写入或向 prompt 注入 `BEGIN KNOWLEDGE PAGE`），代码在 `src/agent_market/factor_lab/knowledge.py`：

- **存储路径**：`artifacts/control_plane/factor_memory/knowledge/clean_knowledge_<timeframe>.json`（受 `AGENT_MARKET_GLOBAL_FACTOR_MEMORY_DIR` 控制）。`bootstrap_clean_ledger` 动态读取 `artifacts_root()/preholdout_phase2/clean_203_and_legs.json`；在没有该本地文件的干净 clone 上会返回空列表 `[]`。
- **准入与截断**：只记录经 `Search-Train` 验证的因果条目（含 `203` 因果父表达式与 `87` 原子 leg 的无污染 `Search-Train` 指标，不含任何 `Inner-OOS` 或 `N8` prose），每条记录均带 `search_cut`；每次 run 只读取 `search_cut <= holdout_audit.search_cut(cfg)` 且 `warmup_bars <= max_warmup_bars`（默认 `360`）的条目并放入 `context/prepare.json` 的 `clean_knowledge` 字段。

REAL_TEST3 与显式窗口的查看次数通过 `holdout_audit.record_window_look` 记录在 `artifacts/factor_lab/holdout_looks.jsonl`（由 `workflow._record_holdout_look`、`holdout_audit.audit_factors`、`validation.validate_panel` 等入口调用，内部子调用通过 `holdout_audit._suppress_sub_looks()` 避免重复记账；凡与 `SEALED_REAL_TEST3 = ("2026-06-15", "2026-10-23")` 重叠的窗口都会由 `resolve_window_role` 自动标为 `window_role="real_test3"`）。默认 `stop_before_holdout=True` 时在 VAL3 剪枝冻结后即停止，不读取 REAL_TEST3；调仓格点默认使用 `rebalance_anchor="utc_epoch"`（`1970-01-01T00:00:00Z`）。注：`src/agent_market/factor_lab/paths.py` 中的 `DEFAULT_TRAIN` / `DEFAULT_OOS` / `DEFAULT_TRAIN3` / `DEFAULT_VAL3` / `DEFAULT_REAL_TEST3`（`2025-12-01..2026-04-12`）为历史兼容常量（各评估入口均须显式传入 `--start`/`--end`），真实隔离的 `REAL_TEST3` holdout 窗口为 `SEALED_REAL_TEST3 = ("2026-06-15", "2026-10-23")`（pre-holdout 截断边界 `<= 2026-06-12 20:00:00+00:00`）。

同一个 tag 重跑（含默认的 resume）时，窗口和 agent 检查通过之后、加载数据之前，先把上一次 run 的 `user_data/freqai_expressions_<tag>.json`（`AGENT_MARKET_USER_DATA_ROOT` 指向的目录和仓库自己的 `user_data/` 两处都移：影子盘按 tag 取因子时两处都找，两次 run 的这个变量可能不同；两处都有时，仓库 `user_data/` 那份放进 `superseded/<UTC 时间>/repo_user_data/`，两份都保留）、`workflow_summary.json` / `.md` 移到 `artifacts/factor_lab/mining/<tag>/superseded/<UTC 时间>/`（保留，不删除），并把 Factor Hub 里名为 `mine_<tag>` 的部署改名为 `mine_<tag>.superseded_<UTC 时间>`、置为非激活（Hub 里的因子行不动）。加 `--no-resume` 时，上一次 run 的 checkpoint（`latest.json`、`state_*.json`）和 `iterations/` 也一起移过去，之后的 resume 不会再用到它们；`workflow/` 留在原处（其中的 `prepare.json` 记着这个 tag 的 `agent_sandboxed`）。默认的 resume 在移动任何文件、加载数据之前先核对：tag 下有 checkpoint 或 `iterations/` 时，checkpoint 里存的配置，以及写下这些轮次的那次 run 在 `workflow/prepare.json` 里存的配置，`train3`、`val3`、`val_windows`、`real_test3`、`embargo_bars`、`label_period`、`timeframe`、`pairs`、`data_venue`、`workflow_mode`、`factor_kind` 都必须和这次 run 一样（`workflow.RESUME_FIELDS`），且 `workflow/prepare.json` 的 `search_view` 必须是当前版本（`"train3_only_v1"`），没存配置也算不一样；不一样就报错并提示用 `--no-resume` 或换一个 `--tag`，因为别的窗口下打分的 survivors 和轮次可能看过这次 run 的 REAL_TEST3。这次 run 全部通过才写新的导出和新的 `mine_<tag>` 部署；失败或被中断时，该 tag 没有导出。影子盘按 tag 取因子（`live_evaluator.load_live_selected_factors`）时，Agentic tag 只读它的 gated 导出，没有就报错：不回退到 checkpoint 里没过 gate 的 survivors，也不读 `artifacts/rank_portfolio/<tag>/selected_factors.json`（`rank-export` / `rank-backtest` 从这些 survivors 里选出来的，同样没过 gate）。

Agent 相关选项：`--agent {auto,claude,openai}`、`--model`、`--max-turns`、`--stale-timeout`（`--llm` 与 `--llm-required` 死开关已移除，保留 `--llm-per-loop`）；导出与审计选项 `--export-n`、`--export-corr-gate`、`--holdout-min-pass-rate`；美元账单选项 `--capital-usd`（10000）、`--min-notional-usd`（10）、`--no-prune-vampires`。`mine` 能启动的 agent 都受限运行：`claude` 靠 Claude Code 的工具权限（文件工具限制在循环目录内，Bash 只放行 probe 命令，子进程环境是白名单），`openai` 是单次 API 调用，没有任何工具。`--agent auto` 只会解析成 `claude`。`--agent claude`：`claude -p --restricted --safe-mode --strict-mcp-config --permission-mode dontAsk`，禁用用户 / 项目的 settings、hook、插件、skills、CLAUDE.md 和 MCP，并将文件工具限制在循环目录内，工具仅 Read / Write / Edit / Glob / Grep 与单条 probe 命令前缀的 Bash（外加 Claude Code 自判只读的命令如 `echo`），其余一律拒绝；子进程环境只保留 `HOME` / `PATH` / `LANG` / `LC_*` / `PYTHONPATH` / `AGENT_MARKET_*`。Workflow 搜索阶段在 TRAIN3 搜索视图上用 composite 评估，最后一轮结束后在进程内用 TRAIN3 + VAL3 composite 过滤一次；`--purify-mode` 为 `off` 时自动改为 `neutralized`（`--purify-basis` 默认 `lean_k2`）。

`--stop-before-holdout`（默认 `True`，需显式传 `--run-holdout` / `--no-stop-before-holdout` 且必须同时显式传入 `--real-test3 START:END` 才执行 holdout）：Stage 3 之后照常做 diverse export 与 VAL3 美元账单剔除（含 VAL3 净美元 > 0 的要求，不满足时冻结的 `selected` 为空），然后把冻结的 `selected` 写入 `workflow/frozen_selection.json`（含 `val_pruned`、VAL3 账单摘要）并返回，不跑 REAL_TEST3 审计、REAL_TEST3 账单和组合 gate，不导出、不写 `workflow_summary.json`，也不产生任何 `holdout_*` / `portfolio_gate.json` 文件。

### Tensor 因子（`--factor-kind tensor`）

与 DSL 并列的第二种因子形式，默认关闭（`--factor-kind dsl`，行为与之前相同）。代码在 `tensor_factor.py`（契约、算子、AST 白名单、前缀不变性 gate、统一求值器）和 `tensor_kernel.py`（批量打分）。

- **形式**：agent 在循环目录写 `candidates.py`：若干顶层 `def name(raw, ops, **params)` 加一个 `CANDIDATES = [{"fn", "name", "family", "hypothesis", "orthogonality_claim", "params"}]` 字面量；`params` 为一个 dict 或 dict 列表，每个 dict 是一个变体 `<name>_<i>`。函数返回 (T, N) float64 矩阵（T = 日期，N = 币对）。`raw["<列>"]` 是面板任意数值列的 (T, N) 只读矩阵（无 K 线处为 NaN，列不写死，`__` 开头的标签列不暴露），另有 `raw["pairs"]` / `raw["btc_idx"]` / `raw["eth_idx"]` / `raw["dates"]`；`ops` 为因果算子（`roll_*`、`ewm`、`decay_linear`、`ts_z`、`robust_z`、`shift(n>=0)`、`diff`、`pct_change`、`event_ewm`、`xs_rank` / `xs_zscore` / `xs_demean` / `xs_median`、`btc_lead_resid`），`np` 只给白名单函数。
- **存储**：因子串为 `tensor:` + `{"function","params","source"}` 的紧凑 JSON；导出行（`freqai_expressions_<tag>.json`）额外带 `kind: "tensor"`、`function`、`params`、`source`。
- **Gate**（每个变体）：特征覆盖检查（`raw` 只能通过 `raw[key]` 或 `raw.get(key[, default])` 读取，且 `key` 只能是字符串字面量或函数内未改动的字符串 `params` 参数，给 `raw` 起别名、循环变量下标、拼接键等写法一律按 `unsafe_code` 拒绝；`referenced_columns`、`lookback_bars` 与 `factor_warmup_bars` 共用同一解析）、AST 白名单（无 import / 属性赋值 / try / with / class / global / dunder / I/O）、30 s 墙钟上限（SIGALRM，须在主线程）、输出须为 (T, N) 浮点且无 inf、前缀不变性（在 T/3、2T/3、0.9T 三个切点改写切点之后的行，切点之前的输出不得变化，否则 `lookahead_violation`；先在改写副本上跑，再跑全量），之后与 DSL 因子相同的 IC / 符号 / fitness / exposure / 池相关性 gate。函数参数不得有默认值（全部来自 `params`），`raw` 矩阵和切片都是只读副本，求值没有跨调用缓存，`.base` / `.flags` / `.setflags` / `.ctypes` / `.data` 属性被拒绝：这些都是前缀 gate 测不到的旁路。AST 白名单只防误用，不是安全边界，只运行自己 agent 写的代码；前缀 gate 只测三个切点。
- **批量 probe**：`python -m agent_market.factor_lab.agent_probe --context <prepare.json> --tensor-file candidates.py` 一次评估整个文件，打印紧凑 JSON 表（每变体一行：passes、rejection_reasons、val_ic、train_ic、neutralized_ic、exposure_r2、sign_agree、turnover、active_frac、max_corr_to_pool、collision_expression）；文件不合法时打印 `{"error"}` 并以 2 退出。`--agent claude` 的工具白名单不变（同一 probe 命令前缀）。Tensor 变体不做 near-miss 定向修复。
- **批量 kernel**：`TensorKernel` 对面板只算一次 label、exposure、窗口等状态（可缓存到 `workflow/tensor_kernel_cache/`），对多个候选矩阵复现 `mining.eval_ic` 的 purified composite 路径（与参考实现误差 < 1e-9）；不支持的配置回落到参考路径（结果中 `kernel_path` 为 `reference`）。
- **统一求值**：`tensor_factor.factor_values` 是 DSL（逐币对）与 tensor（整面板一次）共用的求值器，`rank_portfolio_signals._eval_expression_by_pair` 调用它，因此 `factor-pnl`、`compute_ensemble_scores`、`live_evaluator` 与 `ELRankPortfolioLeverageStrategy` 都走同一路径；加载 tensor 记录时重新跑 AST 检查。
- **回看长度 W(f)**：`tensor_factor.lookback_bars` 取两者较大值：在 16 币对、t(2) 厚尾、量级跨 1e-6..1e9 的合成探针面板上量出的输出与完整历史相差不超过 1e-9 所需的最少历史根数，以及按 AST 静态推出的上界（`roll_*` / `decay_linear` / `ts_z` / `robust_z` 为 w−1，`shift` / `diff` / `pct_change` 为 n，`ewm` / `event_ewm` 取 IIR 尾部衰减到 1e-12 的根数，`btc_lead_resid` 为 w−1+lag，嵌套相加）；`ops` 的 `roll_mean` / `roll_std` / `roll_sum` 按窗口精确计算（不用累计和），结果不随序列起点变化。`rank_portfolio_signals.expression_lookback_bars` 对 tensor 因子返回 W(f)，因此 `panel_warmup_report`（`factor-pnl`、VAL3 / holdout 美元账单、FMZ 组合 gate 的预热）都按它预热；DSL 的 `ema(x, n)` 同样按 IIR 尾部计。实盘从同一段 K 线现算派生列（`rv_72`、`rsi_14`、`feat_vwap_slope_40` 等），所以 `rank_portfolio_signals.factor_warmup_bars` = W(f) + 所读派生列最长的预热（列名的 `_<n>` 窗口；`vwap_slope` 为 `2n`，`stoch_` 为 `n+6`；ema / rsi / atr / adx / tema / dema / t3 / kama / macd / ppo / psar / mama / ht 等平滑或递归指标取各自 IIR 尾部；无窗口的列按 72 根；装有 TA-Lib / `pandas_ta` 时累积型 `feat_obv_delta_*` 的分母依赖窗口起点），`ELRankPortfolioLeverageStrategy` 的实盘预热用它（批量路径读的是已算好的特征面板，派生列已暖，仍按 `expression_lookback_bars`）；策略在非 static 信号模式下把 `startup_candle_count` 设为 `max(240, max factor_warmup_bars + 1, rp_volume_ratio 30 天窗口的根数 + 1)`。EWM 类算子和慢速平滑派生列的预热远大于名义窗口（如 span 40 约 690 根，`psar_ratio` 约 1368 根，`kama_pct_10` 约 6635 根；实盘引用这类超长预热列时 `startup_candle_count` 可能超过部分交易所 Freqtrade 单次拉取上限的 5 倍而被拒绝启动）。缓存版本 `CACHE_VERSION` 升到 3。
- **prompt 里的回看建议**：`render_tensor_prompt` 要 agent 把总回看控制在 360 根以内（嵌套窗口相加，`ewm` 算整段衰减尾部，约 14 × span；`event_ewm` 约 40 × halflife），免得预热吃掉 TRAIN3 的行；并避开 `feat_kama_pct_*`、`feat_psar_ratio`、`feat_obv_delta_*` 这类慢速递归或累积列，它们实盘要几千根预热，超过交易所单次拉 K 线的上限。这只是 prompt 里的建议，没有对应的 gate。
- **数据提示**：`cg_taker_buy_usd` / `cg_taker_sell_usd` 在 Coinglass Pro 文件里是币本位（BTC 每根 4h 中位数约 1e4，与价格水平几乎无关），`live_evaluator.enrich_pair_ohlcv_in_memory` 合并时乘以当根 `close` 换成 USD；`mining.build_big` 与实盘信号都走这个函数。只来自 Binance 一个交易所，prompt 仍建议用无量纲形式如 `buy / (buy + sell)`。
- **实验**：`scripts/experiments/preholdout_panel.py` 先把 opus2yr 数据目录里每个文件只保留 ≤ 2026-06-12 20:00 UTC 的行复制到 `artifacts/tensor_proto/preholdout/data/`，再用当前代码（cg_taker 已换成 USD）建 16 币对 4h pre-holdout 面板和 probe 所需的 run 目录。`exp1_probe_bench.py` 在这个面板的搜索视图上对比一次性批量 probe 与 Unix socket 常驻 daemon 原型（100 变体、冷启动 / 热延迟、抛异常 / 死循环 / 超大分配的表现），原始数据写 `artifacts/tensor_proto/exp1_probe_bench.json`。`exp2_dual_track.py` 在 VAL3 上对比单轨与双轨（事件 sleeve）准入。`exp3_preholdout_splits.py` 只用这个面板和截断后的资金费率文件，把 2024-12-25 之后切成 Search-Train / Hidden-Select / Inner-OOS，每个边界空出 `label_period + embargo_bars` 根；每段账本从空仓开始、最后一根空仓，close[t] 建的仓付 (dates[t]+4h, dates[t+1]+4h] 内结算的资金费。比较搜索时看不看验证窗口、回看上限 240 / 360 / 720（按 `factor_warmup_bars`，IC、方向、稳定性都在截短的 Search-Train 上重算）、单轨 / 双轨（1000 次周块符号翻转 placebo、Deflated Sharpe：trial 数不重复计入已在历史 run 里的候选，trial Sharpe 方差取搜索 + 选择窗口），`truncation` 子命令在 t0=2000 检查全部候选截到回看长度与完整历史的差，结果写 `artifacts/tensor_proto/exp3/`（严格 JSON），最多用 2 核。

## 数据和产物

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
| `artifacts/control_plane/factor_memory/knowledge/clean_knowledge_<timeframe>.json` | agentic `mine` 的 `Search-Train` 干净结构化知识账本 |
| `artifacts/factor_lab/shadow/<shadow_id>/` | `shadow-step` / `shadow-reconcile` 影子盘状态、逐 K 线信号与净值对账单 |
| `user_data/selected_factors_arm3_16coin_8h.json` | 16 币种 `4h` 降频平滑趋势因子冻结规格（`Arm 3: vol_adj_trend_42`） |
| `user_data/config_okx_futures_shadow_dryrun.json` | OKX 16 币种永续零密钥 `dry_run=true`（`$10,000` 虚拟资金、`48h` / `rebalance_bars=12` 调仓、`score_threshold=0.0`、`leverage_cap=1.0`、`lean_k2`、`top_k_2`、`mh_decay_roll_4h_12h_24h`、`strict_sidecar_failclosed=true`、KOL 共识刹车）影子盘默认配置 |

### Coinglass Pro 历史（`data coinglass-pro`）

`python scripts/factor_lab.py data coinglass-pro --timeframe 4h [--pairs ...] [--start ...] [--end ...] [--data-dir ...]` 调用 `coinglass_history.download_coinglass_pro_history`，按币对增量写 `<PAIR>-<tf>-cgpro.feather`，并写全市场一份 `coinbase_premium-<tf>.feather`，目录默认 `default_coinglass_pro_dir()`（`user_data/data/coinglass_pro/`）；默认每请求间隔 6.3 s 以守住 Pro 的 10 次 / 60 s 限速。

- `CG_PRO_COLS`（16 列）：`cg_taker_buy_usd`、`cg_taker_sell_usd`、`cg_top_pos_long_pct`、`cg_top_pos_short_pct`、`cg_top_pos_ls_ratio`、`cg_top_acct_ls_ratio`、`cg_global_acct_ls_ratio`、`cg_agg_oi_open` / `high` / `low` / `close`、`cg_agg_liq_long_usd`、`cg_agg_liq_short_usd`、`cg_ob_bids_usd`、`cg_ob_asks_usd`。`cg_taker_buy_usd` / `cg_taker_sell_usd` 文件里是币本位，合并时乘以 `close` 换成 USD（见上文「数据提示」）。
- `CG_CB_PREMIUM_COLS`（2 列）：`cg_cb_premium`、`cg_cb_premium_rate`。
- `live_evaluator.enrich_pair_ohlcv_in_memory` 新增 `cg_pro_dir`（默认 `coinglass` 目录旁的 `coinglass_pro/`），`side_feature_dirs` 返回同名键；同周期因果合并（K 线 `date` 取该时刻开盘的 bar）Pro 列、Coinbase premium 列，以及 `*-cg.feather` 里的 `cg_oi_open/high/low`、`cg_funding_open/high/low`。目前磁盘上的 Pro 文件只有 4h，1h 面板没有 Pro 列。
- LSR 快照（`lsr_collector.parse_lsr_signal_row`）新增 `long_avg_entry`、`short_avg_entry`、`whale_long_avg_entry`、`whale_short_avg_entry`（平均开仓价，不是现价）。合并时映射为 `lsr_long_avg_entry` 等 4 列（`_LIVE_EXTRA_LSR_MAP`，价格单位）。`enrich_pair_ohlcv_in_memory` 在实盘和 `mining.build_big` 里都合并它们，但现有 LSR 历史从 2026-11-29 才开始，没有 pre-holdout 行：挖掘面板里这 4 列（以及其余 `lsr_*` 列）在 pre-holdout 行上全是 NaN，覆盖率为 0，被 `llm_filter_low_coverage`（默认开）挡在 agent 的特征列表之外，tensor 因子引用它们也过不了特征覆盖检查。

### 实时逐 K 线自求值与零密钥影子盘（`live_evaluator` + `shadow_trading`）

- **策略双模自求值**：`user_data/strategies/ELRankPortfolioLeverageStrategy.py` 通过 `RP_SIGNAL_MODE=auto|live|static`（默认 `auto`）工作：静态信号覆盖当前 K 线时走原有 `signals/*.feather`；一旦进入新闭合 K 线或设为 `live`，自动调用 `live_evaluator.py` 在内存中因果合并 OHLCV 衍生特征、`data/funding/`、`data/coinglass/`（含 `1h` 下的 `4h` MTF）与 `data/lsr/` 旁路序列，求值 `freqai_expressions*.json` / `selected_factors.json`，并叠加 `consensus_overlay` 宏观风险刹车（单边 LSR 拥挤度衰减已永久禁用），绝不污染 6 列原始 OHLCV feather。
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
