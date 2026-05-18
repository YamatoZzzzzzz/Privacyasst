# -*- coding: utf-8 -*-
"""
通用工具模块。

本模块提供 PrivacyAsst 仿真实验中反复使用的基础能力：
1. 随机种子固定；
2. 目录创建；
3. JSON / CSV 保存；
4. 简单计时器；
5. 指标计算；
6. 日志输出。

说明：
本文实验不是复刻真实生产级隐私系统，而是给出一个可以在本地运行的
“协议级 + 算法级”仿真框架。为方便教学和复现，本模块尽量少依赖
外部包，只使用 Python 标准库和 numpy。
"""

from __future__ import annotations

import csv
import json
import os
import random
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping, Optional, Sequence, Tuple

import numpy as np


# =============================================================================
# 1. 随机性控制
# =============================================================================

def set_global_seed(seed: int = 42) -> None:
    """固定 Python 和 numpy 的随机种子。

    在论文复现实验中，随机性会影响：
    - 方案一中合成数据的生成；
    - 方案一中模型初始化；
    - 方案二中伪造属性采样；
    - 方案二中图像打乱顺序。

    参数
    ----
    seed:
        随机种子。相同种子通常会产生相同实验结果。
    """
    random.seed(seed)
    np.random.seed(seed)


# =============================================================================
# 2. 文件系统辅助函数
# =============================================================================

def ensure_dir(path: os.PathLike | str) -> Path:
    """创建目录并返回 Path 对象。"""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def write_json(path: os.PathLike | str, data: Mapping[str, Any], indent: int = 2) -> None:
    """保存 JSON 文件。"""
    p = Path(path)
    ensure_dir(p.parent)
    with p.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=indent)


def read_json(path: os.PathLike | str) -> Dict[str, Any]:
    """读取 JSON 文件。"""
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def write_csv(path: os.PathLike | str, rows: Sequence[Mapping[str, Any]], fieldnames: Optional[Sequence[str]] = None) -> None:
    """保存 CSV 文件。

    参数
    ----
    path:
        输出路径。
    rows:
        每一行是一个字典。
    fieldnames:
        CSV 表头。如果不提供，则从第一行中自动获取。
    """
    p = Path(path)
    ensure_dir(p.parent)
    if fieldnames is None:
        if not rows:
            fieldnames = []
        else:
            # 使用所有行字段的并集，避免某些行包含更多类别分布键时写入失败。
            merged = []
            seen = set()
            for row in rows:
                for k in row.keys():
                    if k not in seen:
                        seen.add(k)
                        merged.append(k)
            fieldnames = merged
    with p.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow(dict(row))


# =============================================================================
# 3. 计时器与日志
# =============================================================================

class Timer:
    """简单计时器。

    用法：
    >>> with Timer() as t:
    ...     run_something()
    >>> print(t.elapsed)
    """

    def __init__(self) -> None:
        self.start: float = 0.0
        self.end: float = 0.0
        self.elapsed: float = 0.0

    def __enter__(self) -> "Timer":
        self.start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.end = time.perf_counter()
        self.elapsed = self.end - self.start


def log(msg: str) -> None:
    """统一日志格式。"""
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}")


# =============================================================================
# 4. 机器学习基础函数
# =============================================================================

def one_hot(y: np.ndarray, num_classes: int) -> np.ndarray:
    """把类别标签转换为 one-hot 矩阵。"""
    y = y.astype(int)
    out = np.zeros((len(y), num_classes), dtype=np.float64)
    out[np.arange(len(y)), y] = 1.0
    return out


def softmax(logits: np.ndarray) -> np.ndarray:
    """稳定 softmax。

    注意：softmax 不适合直接在 CKKS 密文上执行。
    本函数只用于明文训练和用户解密后的本地后处理。
    """
    z = logits - np.max(logits, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)


def cross_entropy_from_logits(logits: np.ndarray, y: np.ndarray) -> float:
    """根据 logits 和整数标签计算交叉熵。"""
    probs = softmax(logits)
    eps = 1e-12
    return float(-np.mean(np.log(probs[np.arange(len(y)), y] + eps)))


def accuracy_from_logits(logits: np.ndarray, y: np.ndarray) -> float:
    """根据 logits 计算分类准确率。"""
    pred = np.argmax(logits, axis=1)
    return float(np.mean(pred == y))


def train_test_split_np(
    X: np.ndarray,
    y: np.ndarray,
    test_ratio: float = 0.25,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """numpy 版本的训练/测试集划分。"""
    rng = np.random.default_rng(seed)
    idx = np.arange(len(X))
    rng.shuffle(idx)
    n_test = int(round(len(X) * test_ratio))
    test_idx = idx[:n_test]
    train_idx = idx[n_test:]
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


def standardize_train_test(X_train: np.ndarray, X_test: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """标准化训练集和测试集。

    只用训练集均值和方差，避免测试集信息泄露。
    """
    mean = X_train.mean(axis=0, keepdims=True)
    std = X_train.std(axis=0, keepdims=True)
    std = np.where(std < 1e-8, 1.0, std)
    X_train2 = (X_train - mean) / std
    X_test2 = (X_test - mean) / std
    return X_train2, X_test2, {"mean": mean.tolist(), "std": std.tolist()}


# =============================================================================
# 5. 数据类
# =============================================================================

@dataclass
class ExperimentResult:
    """统一实验结果结构。"""

    name: str
    metrics: Dict[str, Any]
    output_dir: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RunConfig:
    """全局运行配置。"""

    seed: int = 42
    out_dir: str = "outputs/privacyasst_run"
    verbose: bool = True

    def output_path(self) -> Path:
        return ensure_dir(self.out_dir)


# =============================================================================
# 6. 文本格式化辅助函数
# =============================================================================

def markdown_table(rows: Sequence[Mapping[str, Any]]) -> str:
    """把字典列表转换为 Markdown 表格字符串。"""
    if not rows:
        return ""
    headers = list(rows[0].keys())
    lines = []
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(h, "")) for h in headers) + " |")
    return "\n".join(lines)


def flatten_dict(d: Mapping[str, Any], prefix: str = "") -> Dict[str, Any]:
    """把嵌套字典压平成一层，便于 CSV / 日志记录。"""
    out: Dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, Mapping):
            out.update(flatten_dict(v, key))
        else:
            out[key] = v
    return out


# =============================================================================
# 7. 合成数据生成：用于方案一的可控分类任务
# =============================================================================

def make_synthetic_classification(
    n_samples: int = 1200,
    n_features: int = 16,
    n_classes: int = 4,
    class_sep: float = 2.0,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """生成一个可控的多分类数据集。

    为什么不用真实 MNIST？
    - 本项目希望 zip 包在无网络环境下可运行；
    - 真实 MNIST 下载需要外部网络；
    - sklearn digits 有时可用，但不是所有环境都装 sklearn。

    因此这里提供一个稳定的合成分类数据作为默认实验。
    数据由多个高斯原型生成，可以用于验证：
    明文模型推理与密文模型推理是否一致。
    """
    rng = np.random.default_rng(seed)
    centers = rng.normal(0.0, class_sep, size=(n_classes, n_features))
    y = rng.integers(0, n_classes, size=n_samples)
    X = centers[y] + rng.normal(0.0, 1.0, size=(n_samples, n_features))
    return X.astype(np.float64), y.astype(np.int64)


def try_load_sklearn_digits(max_samples: int = 1500, seed: int = 42) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """尝试加载 sklearn digits 数据集。

    如果环境中安装了 sklearn，则可以使用内置 digits 数据集。
    该数据集比真实 MNIST 小，特征为 8x8=64 维，适合快速密文推理演示。
    如果 sklearn 不可用，则返回 None。
    """
    try:
        from sklearn.datasets import load_digits  # type: ignore
    except Exception:
        return None
    data = load_digits()
    X = data.data.astype(np.float64) / 16.0
    y = data.target.astype(np.int64)
    rng = np.random.default_rng(seed)
    idx = np.arange(len(X))
    rng.shuffle(idx)
    idx = idx[: min(max_samples, len(idx))]
    return X[idx], y[idx]


# =============================================================================
# 8. 小型数学工具
# =============================================================================

def safe_argmax(values: Sequence[float]) -> int:
    """返回最大值索引。"""
    arr = np.asarray(values, dtype=float)
    return int(np.argmax(arr))


def chunk_list(items: Sequence[Any], size: int) -> List[List[Any]]:
    """把列表分块。"""
    return [list(items[i : i + size]) for i in range(0, len(items), size)]


def percentage(x: float) -> str:
    """把浮点数转成百分比字符串。"""
    return f"{x * 100:.2f}%"


# 这一行用于测试模块是否成功加载。
MODULE_LOADED = True
