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
| `data` | 下载 KuCoin / OKX / Bybit / Binance / funding 数据 |
| `features` | 合并 mtf4h、cross-sectional、pair、funding、micro、ohlcv_micro 特征 |
| `features-restore` | 恢复 feature feather 备份 |
| `mine` | 默认：5 阶段 Agentic 因子挖掘 workflow（见下文）；`--legacy-loop`：旧的 IC / 组合 / LLM / LEAN gate 迭代循环 |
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
```

Deploy：

```bash
python scripts/factor_lab.py deploy list
python scripts/factor_lab.py deploy current
python scripts/factor_lab.py deploy switch freqai_expressions_exp1.json
python scripts/factor_lab.py deploy describe
```

## Agentic mine workflow

`python scripts/factor_lab.py mine` 默认运行 `src/agent_market/factor_lab/workflow.py` 的 5 阶段流程，状态在 `artifacts/factor_lab/mining/<tag>/`，可用 `--no-resume` 从头开始：

1. **准备**：检查 TRAIN3 / VAL3 / `val_windows` 均不晚于 `real_test3[0]`（否则 `ValueError`），解析 agent（`--agent auto` 依次找 `opencode`、`hermes`，都没有就报错并提示 `--agent openai` / `--legacy-loop`），然后才加载数据。写 `workflow/pre_holdout_panel.feather`：只保留 `date < real_test3[0] - embargo_bars × timeframe` 的行，且 forward label 的终点 `t + label_period` 落到 cut 之后的行把 label 置 NaN，因此 agent 能看到的面板里没有 REAL_TEST3 的价格或收益。
2. **Agent 搜索**：每轮写 `iterations/loop_XXXX/context/prepare.json` 和 `prompt.md`（特征字典、family 配额缺口、池内 elite、FactorMemory 的 `factor_cards` 与 `avoid_examples`、上一轮拒绝统计），在该目录下启动 `opencode` / `hermes` CLI（或 `openai` 直接调用），输出存 `agent_response.txt`，候选写 `candidates.json`。Agent 用 `python -m agent_market.factor_lab.agent_probe --context context/prepare.json --expr "<expr>"` 自测，probe 只读截断后的面板。
3. **复核**：workflow 在进程内用同一 probe 重新评估每个候选（不信任 agent 自报指标）；拒绝原因全部属于 `high_exposure_r2` / `low_residual_ratio` / `nonpositive_fitness`、且 max(|raw IC|, |OOS IC|) 过 `ic_gate` 的 near-miss 候选，每轮挑一个按 `llm_miner_v2.build_refinement_prompt` 做一次定向修复（`loop_XXXX/repair/`）。被拒候选写入 FactorMemory failure card，下一轮作为 `avoid_examples` 注入。
4. **因子级 holdout 审计**（REAL_TEST3，pre-holdout 历史只作 warm-up，`real_test3[1]` 及之后的行与 label 终点越过它的 label 都被截掉）：先在 pre-holdout 面板上按 `--export-n` / `--export-corr-gate` 做 diverse export，得到的 `selected` 从此冻结，REAL_TEST3 结果不再剔除或重排其中任何因子，只决定整批通过与否：`selected` 非空且单因子通过比例 ≥ `--holdout-min-pass-rate`（默认 0.7，取值 (0, 1]）才算通过，否则 `factor_audit` 失败。单因子检查为：3 段符号稳定且与验证期同号、相对随机表达式 IC lift ≥ `holdout_min_lift`（1.5）、top/bottom 20% long-short 为正、exposure R² ≤ `pure_residual_exposure_r2_gate`（0.90），另记 turnover 和 lag 1/3/6/12/24 自相关。产物 `workflow/holdout_validation.json`、`holdout_factor_report.json`、`holdout_exposure_report.json`。
5. **组合 gate**：全部 `selected` 写入 `workflow/holdout_candidates.json`，`--portfolio-gate both|rank|lean`（默认 `both`）在 REAL_TEST3 上跑 `rank-backtest` 和 / 或 `mine-lean-gate`，阈值为 `lean_gate_min_final_equity`（1.0）、`lean_gate_max_drawdown_pct`（25）、`lean_gate_min_trades`（80），结果写 `workflow/portfolio_gate.json`；找不到 LEAN binary 视为失败。

全部通过才导出全部 `selected` 到 `user_data/freqai_expressions_<tag>.json`（含 hypothesis、orthogonality_claim、train / val / holdout IC、neutralized_ic、exposure_r2、turnover、family、sign_agree、origin）、写 `gate_pass=True` 的 factor card（metrics 只含 TRAIN3 + VAL3 指标）并同步 Factor Hub；任一 gate 失败则只在本次 run 目录写诊断（`workflow/holdout_*.json`、`portfolio_gate.json`），不写 FactorMemory，`workflow_summary.json` 状态 `gate_failed`、以非 0 退出，不导出也不同步。两种情况都写 `workflow_summary.json` / `.md`。

Agent 相关选项：`--agent {auto,opencode,hermes,openai}`、`--model`、`--opencode-mode`、`--hermes-provider`、`--hermes-reasoning-effort`、`--hermes-toolsets`、`--hermes-yolo`、`--max-turns`、`--stale-timeout`；导出与审计选项 `--export-n`、`--export-corr-gate`、`--holdout-min-pass-rate`。`--agent auto` 下若 `opencode` 没有配置模型（既无 `--model` 也无 `OPENCODE_MODEL`）而 `hermes` 可用，则改用 `hermes`。Workflow 固定使用 composite（TRAIN3 + VAL3）评估；`--purify-mode` 为 `off` 时自动改为 `neutralized`，显式的 `clean` / `blend` 保持不变。FactorMemory 只记录 Stage 2/3（搜索期）信息，读取时也会丢弃旧版本留下的 `stage == "holdout"` failure card。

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
| `user_data/freqai_expressions.json` | 当前部署因子库 |
| `user_data/freqai_expressions_<tag>.json` | 因子库快照 |
| `artifacts/factor_lab/<subcmd>/` | 挖掘、验证、报告等产物 |
| `artifacts/rank_portfolio/<tag>/signals/` | rank portfolio per-pair 信号 |

## 依赖

Factor Lab 完整功能需要完整依赖；只安装本分支最小依赖 `requirements-dev.txt`（`make install`）时够跑测试和 `--help`，但会缺训练库（如 `torch`）或 backtest 运行时（freqtrade）。

```bash
pip install -c constraints.txt -r requirements-full.txt
pip install --no-deps -e .
```

## 验证

```bash
python scripts/factor_lab.py --help
pytest tests/test_rank_portfolio.py -q
```
