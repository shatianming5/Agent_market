"""agent_market — LLM + 量化研究工作台业务核心（factor-lab 分支）。

子包导览（详见根 ``AGENTS.md``；除 ``factor_lab`` 外只保留其 import 闭包内的文件）：

  * ``factor_lab``     — 因子挖掘 / 回测 / 部署统一框架（维护对象）
  * ``factor_hub``     — 因子注册表 / 评估存储 / 部署 API
  * ``freqai``         — FreqAI 训练流水线 (gradient_boosting / RL / 外部特征)
  * ``strategy_miner`` — strategy-loop 用到的 benchmark / dtypes / agent adapter / sandbox
  * ``factor_compiler``— FactorSpec 数据模型（``api_models``）+ prompt 资源
  * ``microstructure`` — OHLCV 与 LOB / 成交特征模块（供 scripts/micro_features.py 使用）
  * ``agents``         — provider-agnostic agent executors

顶层 flat 模块（功能性，不构成 domain 子系统）：

  * ``paths``/``config``/``utils`` — 路径、配置、通用工具
  * ``factor_memory``       — 历史因子记忆
  * ``backtest_results``    — 回测结果数据结构
  * ``freqtrade_preflight`` — freqtrade 调用前的 OHLCV 预检
"""
