# -*- coding: utf-8 -*-
"""
t-closeness 计算模块。

论文方案二将传统表格匿名化中的 t-closeness 扩展到图像隐私属性。
核心思想：
每个等价类中的敏感属性分布，应当接近整个图像集合中的敏感属性分布。

对于类别属性，论文使用 Equal Distance 下的简化 EMD：

    EMD(P, Q) = 1/2 * sum_v |p_v - q_v|

其中：
- P 是某个等价类中的敏感属性分布；
- Q 是整个集合中的敏感属性分布；
- t 值越小，表示分布越接近，隐私保护越强。
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np

from .attributes import FaceAttributeConstraint


# =============================================================================
# 1. 分布计算
# =============================================================================

def categorical_distribution(values: Sequence[str], support: Sequence[str]) -> Dict[str, float]:
    """计算类别分布。"""
    counter = Counter(values)
    n = max(1, len(values))
    return {k: counter.get(k, 0) / n for k in support}


def simplified_emd(P: Mapping[str, float], Q: Mapping[str, float]) -> float:
    """类别属性下的简化 EMD。"""
    keys = sorted(set(P.keys()) | set(Q.keys()))
    return 0.5 * sum(abs(float(P.get(k, 0.0)) - float(Q.get(k, 0.0))) for k in keys)


# =============================================================================
# 2. 等价类划分
# =============================================================================

def group_by_quasi_identifiers(
    attrs: Sequence[FaceAttributeConstraint],
    quasi_identifiers: Sequence[str],
) -> Dict[Tuple[str, ...], List[int]]:
    """按照准标识符划分等价类。"""
    groups: Dict[Tuple[str, ...], List[int]] = defaultdict(list)
    for i, attr in enumerate(attrs):
        groups[attr.quasi_key(quasi_identifiers)].append(i)
    return dict(groups)


# =============================================================================
# 3. t-closeness 评估
# =============================================================================

def evaluate_t_closeness(
    attrs: Sequence[FaceAttributeConstraint],
    quasi_identifiers: Sequence[str],
    sensitive_attributes: Sequence[str],
    supports: Mapping[str, Sequence[str]],
) -> Dict[str, object]:
    """计算多个敏感属性的 t-closeness。

    返回：
    - max_t_by_sensitive_attr：每个敏感属性在所有等价类中的最大 EMD；
    - details：每个等价类的详细分布与 EMD。
    """
    groups = group_by_quasi_identifiers(attrs, quasi_identifiers)
    details: List[dict] = []
    max_t: Dict[str, float] = {s: 0.0 for s in sensitive_attributes}

    for s in sensitive_attributes:
        support = list(supports[s])
        global_values = [a.sensitive_value(s) for a in attrs]
        global_dist = categorical_distribution(global_values, support)

        for key, indices in groups.items():
            group_values = [attrs[i].sensitive_value(s) for i in indices]
            group_dist = categorical_distribution(group_values, support)
            emd = simplified_emd(group_dist, global_dist)
            max_t[s] = max(max_t[s], emd)
            details.append(
                {
                    "sensitive_attribute": s,
                    "quasi_key": "|".join(key),
                    "group_size": len(indices),
                    "emd": emd,
                    "group_distribution": group_dist,
                    "global_distribution": global_dist,
                    "indices": indices,
                }
            )

    return {
        "quasi_identifiers": list(quasi_identifiers),
        "sensitive_attributes": list(sensitive_attributes),
        "num_records": len(attrs),
        "num_equivalence_classes": len(groups),
        "max_t_by_sensitive_attr": max_t,
        "details": details,
    }


def flatten_t_details(details: Sequence[Mapping[str, object]]) -> List[dict]:
    """把 t-closeness 详情展开为 CSV 友好格式。"""
    rows: List[dict] = []
    for d in details:
        row = {
            "sensitive_attribute": d["sensitive_attribute"],
            "quasi_key": d["quasi_key"],
            "group_size": d["group_size"],
            "emd": d["emd"],
            "indices": ",".join(str(x) for x in d["indices"]),
        }
        group_dist = d["group_distribution"]
        global_dist = d["global_distribution"]
        for k, v in group_dist.items():
            row[f"group_{k}"] = v
        for k, v in global_dist.items():
            row[f"global_{k}"] = v
        rows.append(row)
    return rows
