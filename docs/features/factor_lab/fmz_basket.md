# FMZ 山寨永续篮子策略（FMZ 554997）

[返回 Factor Lab 说明](README.md)

FMZ 策略 554997（Coinglass + 多空比的山寨永续多空篮子，当前 v11.1）的代码、数据包构建和 FMZ 云回测流程。策略在 FMZ 上运行；本仓库管理它的源码、数据包的生成方法和回测口径，不在本地撮合。

> **样本内声明**：策略的规则和阈值是在 2026-09-01..2026-11-29 这个窗口上调出来的，这个窗口上的任何回测结果都是样本内结果，不能当作对未来收益的估计。评估要用另拉的窗口（`fmz-basket pull`）。
>
> **留出检验（2026-11-30）**：规则和参数不变，换到 2026-06-01..2026-08-31 跑同样的 4 组，4 组全部亏损。样本内窗口上的盈利不能当作这套规则能赚钱的证据；这段留出窗口已经用过，不能再拿来选版本。

## 代码位置

| 位置 | 用途 |
|---|---|
| `src/agent_market/factor_lab/fmz_basket/strategy_source.py` | FMZ 上运行的策略代码，数据包处是占位符。不被 import，只作为文本；必须逐字节不变（测试钉住了它的 sha256） |
| `src/agent_market/factor_lab/fmz_basket/pack.py` | 原始数据 → 数据包（`build_pack`）；数据包 + 每次回测的参数 → FMZ 源码（`build_source`） |
| `src/agent_market/factor_lab/fmz_basket/raw_pull.py` | 按时间窗口重拉原始数据（Coinglass 网关 + Binance 4h K 线） |
| `src/agent_market/factor_lab/fmz_basket/backtest.py` | FMZ MCP 客户端、等回测槽位、单次回测（`run_backtest`，`mine` 的 FMZ 组合 gate 也用它）、4 组回测、完整性检查、指标 |
| `src/agent_market/factor_lab/cli/commands_fmz_basket.py` | `fmz-basket` 子命令组 |
| `tests/test_fmz_basket.py` | 离线测试 |

`pack.py` 里的入场门槛决定哪些 4h K 线进入数据包，属于策略规则，改它等于改策略。`strategy_source.py` 里的 `FMZ_BT_DATA_END` 是用探测回测量出来的固定表（FMZ 回测行情对已下架币的截止时间），是数据，不要改写。

## 原始数据目录

一个 raw root 下有五个子目录，读取时按下面的顺序，第一个有非空 `{kind}_{sym}.json` 的目录生效：

```
<raw-root>/cg_v7/  cg_mainboard/  cg_extra/  cg_delisted/  raw_bt/
<raw-root>/bn_www_exinfo.json      # Binance 合约 exchangeInfo 快照（板块、上架时间、下架交割时间）
```

文件是 `{"code": ..., "data": [...]}`；`kind` 为 `px`（Binance 4h K 线）、`oi`、`gl`、`fu`、`top`、`topa`、`tk`、`sptk`、`lq`、`ob`，外加 `cg_v7/cb_premium.json` 和 `cg_v7/fear_greed.json`。篮子里的币 = `raw_bt`、`cg_mainboard`、`cg_delisted` 三个目录里有 `px_*.json` 的币。

原始数据、数据包、带数据包的源码都来自付费的 Coinglass 数据，**不提交**：输出默认写到 `artifacts/factor_lab/fmz_basket/`（已被 git 忽略），raw root 放在仓库外或被忽略的目录里。

## 命令

```bash
# 1. 为另一个窗口重拉原始数据：照着一个已有 raw root 的文件清单逐个重拉（约 10 次请求 / 60 秒，可断点续拉）
python scripts/factor_lab.py fmz-basket pull --like <已有 raw root> --out <新 raw root> \
    --begin 2026-02-20T00:00:00Z --end 2026-09-01T00:00:00Z [--dry-run]

# 2. 原始数据 → pack.b64 + strategy_with_pack.py（要保存到 FMZ 的源码），并打印两者的 sha256
python scripts/factor_lab.py fmz-basket build --raw-root <raw root> [--begin <回测窗口起点>]

# 3. 在 FMZ 上跑 4 组回测，输出曲线和指标到 JSON
python scripts/factor_lab.py fmz-basket backtest [--pack <pack.b64>] [--begin ...] [--end ...] [--groups std,stress]
```

- `pull` 需要 `.env` 里的 `COINGLASS_API_KEY`；`backtest` 需要 `~/.config/fmz/mcp.json`（键 `mcp_url`、`secret_key`）。两者都只在调用时读取，不打印、不写进结果文件。
- `pull` 不拉 `bn_www_exinfo.json`，新 raw root 沿用同一份快照（`build --exinfo` 可另指路径）。
- `backtest` 把源码随请求发给 FMZ，不保存到 FMZ 策略；把 `strategy_with_pack.py` 保存到 554997 是人工步骤。

## 4 组回测与判定

FMZ 一个账号同一时间只能跑一个回测，`backtest` 每组开始前先等槽位空出来，结束后释放。回测设置：`Futures_Binance` / `BTC_USDT`、15m、初始资金 10000、maker 费率 0.02%、延迟 200ms。

| 组 | 改动 |
|---|---|
| `std` | 默认参数，taker 费率 0.045%，滑点 2 |
| `stress` | taker 费率 0.06%，滑点 6（3 倍） |
| `strict` | 多 / 空入场分数线各 +0.03，单笔风险 ×0.85 |
| `loose` | 多 / 空入场分数线各 −0.03，单笔风险 ×1.15 |

**完整性检查**：FMZ 回测会在行情数据提前结束时静默早停，此时利润数字不可用。一次回测只有在权益记录间隔不超过 4.5 小时、最后一个点落在窗口终点前 1 小时内、且日志里没有 `BT_EOF_IN` 时才算有效；有一组无效时命令以非零退出。

**指标**：结果 JSON 每组含 `smoothness`（对数权益直线拟合 R²、K-ratio、日频 Sharpe / Sortino、最大回撤、水下天数、6 个 15 日分段）和 `daily_spread`（上涨 / 下跌 / 持平天数、最好 3 天占净利润的比例、去掉最好 3 天后的净利润、前半 / 后半窗口净利润、按周统计）。两处"最好 3 天占比"的日口径不同：`smoothness` 把权益插值到日网格，`daily_spread` 取每个 UTC 日最后一个权益点，数值会差一两个百分点。

## 字节一致性

- `strategy_source.py` + 原始数据包 = FMZ 554997 上保存的 v11.1 源码（sha256 前缀 `069b6428`）。
- `build_pack` 用原始的五个目录和窗口起点 2026-09-01，逐字节重建原数据包（sha256 前缀 `852abca4`）。

这两条和"指标与已存回测结果一致"由 `tests/test_fmz_basket.py` 检查；原始文件不在仓库里，测试在 `$FMZ_BASKET_HANDOFF_DIR`（默认 `<repo>/handoff`）下找不到时跳过。数据包的字节依赖 zlib 的压缩输出，已在 Python 3.11 / zlib 1.3 上核对。

## 已知限制

- 已下架币的停止时间 = min(交割时间, 最后一根有成交的 4h K 线的收盘时间)。对一个早于其下架日的窗口重拉后，这类币的停止时间就是所拉数据里最后一根 K 线的收盘时间。
- `bn_www_exinfo.json` 是参考 raw root 那个时点的快照：给更早的窗口建包时，纯币、Alpha 标签、板块都是事后信息（`exclude_alpha_long` 会按后来才有的标签挡掉多头候选）。
- `pull` 照着已有 raw root 的文件清单拉，仓库里没有币种清单；全新环境需要先有一份参考 raw root。
- 币池因此就是参考 raw root 的币池：往更早的窗口拉时，在参考窗口之前就已下架的币不在其中（幸存者偏差），当时还没上架的币拉回来是空的，记在 `<out>/pull_misses.txt`。
