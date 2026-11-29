"""factor_compiler — 因子规格 (FactorSpec) 数据模型。

本分支只保留 ``api_models``（``freqai/llm.py`` 使用）与 ``prompts/`` 资源；
DSL 解析 / 检查 / 评分子包已移除（完整版见 ``main``）。

顶层导出 ``api_models`` 中的核心 dataclass：``FactorSpec``、``FactorMeta``、
``FactorConstraints``、``FactorTest``、``ExprNode`` + ``write_factor_spec_schema``。
"""
from __future__ import annotations

from .api_models import (
    ExprNode,
    FactorConstraints,
    FactorMeta,
    FactorSpec,
    FactorTest,
    write_factor_spec_schema,
)

__all__ = [
    "ExprNode",
    "FactorConstraints",
    "FactorMeta",
    "FactorSpec",
    "FactorTest",
    "write_factor_spec_schema",
]

