# -*- coding: utf-8 -*-
"""
真实公开数据集加载器：MNIST、Framingham Heart Study、CelebA、WIDER FACE。

使用目的：把原仿真代码中的 synthetic / pseudo face 数据替换为真实公开数据。
注意：本文件只负责“读取本地已下载的数据”，不会自动下载大数据集。
"""
from __future__ import annotations

import csv
import gzip
import os
import random
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from .attributes import FaceAttributeConstraint, PrivacyAttributeLibrary


# =============================================================================
# 1. MNIST：读取 Yann LeCun 官方 IDX gzip 格式
# =============================================================================

def _open_maybe_gzip(path: Path):
    """打开 .gz 或普通二进制文件。"""
    if path.suffix == ".gz":
        return gzip.open(path, "rb")
    return path.open("rb")


def _find_first(root: Path, names: Sequence[str]) -> Path:
    """在 root 下查找第一个存在的文件。"""
    for name in names:
        p = root / name
        if p.exists():
            return p
    raise FileNotFoundError(f"未找到文件，候选文件名：{names}，目录：{root}")


def read_mnist_images(path: str | os.PathLike) -> np.ndarray:
    """读取 MNIST 图像文件，返回形状 [N, 28, 28]，数值范围 [0,1]。"""
    p = Path(path)
    with _open_maybe_gzip(p) as f:
        magic, num, rows, cols = struct.unpack(">IIII", f.read(16))
        if magic != 2051:
            raise ValueError(f"MNIST 图像 magic number 错误：{magic}")
        data = np.frombuffer(f.read(), dtype=np.uint8)
    return data.reshape(num, rows, cols).astype(np.float64) / 255.0


def read_mnist_labels(path: str | os.PathLike) -> np.ndarray:
    """读取 MNIST 标签文件，返回形状 [N]。"""
    p = Path(path)
    with _open_maybe_gzip(p) as f:
        magic, num = struct.unpack(">II", f.read(8))
        if magic != 2049:
            raise ValueError(f"MNIST 标签 magic number 错误：{magic}")
        labels = np.frombuffer(f.read(), dtype=np.uint8)
    return labels.astype(np.int64)


def load_mnist_local(root: str | os.PathLike, max_train: Optional[int] = None, max_test: Optional[int] = None) -> Dict[str, np.ndarray]:
    """从本地 MNIST IDX 文件加载训练集和测试集。"""
    root = Path(root)
    train_img = _find_first(root, ["train-images-idx3-ubyte.gz", "train-images-idx3-ubyte"])
    train_lab = _find_first(root, ["train-labels-idx1-ubyte.gz", "train-labels-idx1-ubyte"])
    test_img = _find_first(root, ["t10k-images-idx3-ubyte.gz", "t10k-images-idx3-ubyte"])
    test_lab = _find_first(root, ["t10k-labels-idx1-ubyte.gz", "t10k-labels-idx1-ubyte"])

    X_train = read_mnist_images(train_img).reshape(-1, 28 * 28)
    y_train = read_mnist_labels(train_lab)
    X_test = read_mnist_images(test_img).reshape(-1, 28 * 28)
    y_test = read_mnist_labels(test_lab)

    if max_train is not None:
        X_train, y_train = X_train[:max_train], y_train[:max_train]
    if max_test is not None:
        X_test, y_test = X_test[:max_test], y_test[:max_test]

    return {"X_train": X_train, "y_train": y_train, "X_test": X_test, "y_test": y_test}


# =============================================================================
# 2. Framingham：读取 Kaggle CSV
# =============================================================================

def _to_float_or_nan(x: str) -> float:
    x = str(x).strip()
    if x == "" or x.lower() in {"na", "nan", "none", "null"}:
        return float("nan")
    return float(x)


def load_framingham_csv(csv_path: str | os.PathLike, drop_paper_columns: bool = True) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """读取 Framingham Heart Study CSV。

    目标列默认识别 TenYearCHD / tenYearCHD / TenYearCHD。返回 X, y, feature_names。
    """
    csv_path = Path(csv_path)
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        headers = reader.fieldnames or []

    target_candidates = ["TenYearCHD", "tenYearCHD", "TENYEARCHD", "TenYearCHD "]
    target_col = next((c for c in target_candidates if c in headers), None)
    if target_col is None:
        raise ValueError(f"未找到目标列 TenYearCHD/tenYearCHD，当前列：{headers}")

    paper_drop = {"education", "currentSmoker", "BPMeds", "diabetes", "BMI"}
    feature_cols = [c for c in headers if c != target_col]
    if drop_paper_columns:
        feature_cols = [c for c in feature_cols if c not in paper_drop]

    X_list, y_list = [], []
    for r in rows:
        yv = _to_float_or_nan(r[target_col])
        xs = [_to_float_or_nan(r[c]) for c in feature_cols]
        if np.isnan(yv) or any(np.isnan(v) for v in xs):
            continue
        X_list.append(xs)
        y_list.append(int(yv))

    if not X_list:
        raise ValueError("清洗缺失值后没有可用样本，请检查 CSV。")

    X = np.asarray(X_list, dtype=np.float64)
    y = np.asarray(y_list, dtype=np.int64)
    return X, y, feature_cols


# =============================================================================
# 3. CelebA：读取图像与 40 属性标签
# =============================================================================

@dataclass
class CelebARecord:
    image_path: str
    attrs: Dict[str, int]


def _find_celeba_image_dir(root: Path) -> Path:
    candidates = [
        root / "img_align_celeba",
        root / "img_align_celeba" / "img_align_celeba",
        root / "celeba" / "img_align_celeba",
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError("未找到 CelebA 图像目录 img_align_celeba。")


def load_celeba_records(root: str | os.PathLike, max_records: Optional[int] = None, seed: int = 42) -> List[CelebARecord]:
    """读取 CelebA 属性文件 list_attr_celeba.txt。"""
    root = Path(root)
    attr_path = root / "list_attr_celeba.txt"
    if not attr_path.exists():
        raise FileNotFoundError(f"未找到 CelebA 属性文件：{attr_path}")
    img_dir = _find_celeba_image_dir(root)

    lines = attr_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    attr_names = lines[1].split()
    records: List[CelebARecord] = []
    for line in lines[2:]:
        parts = line.split()
        if len(parts) < 1 + len(attr_names):
            continue
        filename = parts[0]
        values = [int(v) for v in parts[1:1 + len(attr_names)]]
        img_path = img_dir / filename
        if not img_path.exists():
            continue
        records.append(CelebARecord(str(img_path), dict(zip(attr_names, values))))

    rng = random.Random(seed)
    rng.shuffle(records)
    if max_records is not None:
        records = records[:max_records]
    return records


def celeba_record_to_face_attr(record: CelebARecord) -> FaceAttributeConstraint:
    """把 CelebA 40 属性粗略映射为本项目 FaceAttributeConstraint。

    注意：CelebA 没有 race / skin_color / eye_color 的可靠标签。
    这里将缺失属性记为 unknown。若论文级复现需要 race/skin_color，建议使用额外人工标注或属性分类器。
    """
    a = record.attrs
    gender = "male" if a.get("Male", -1) == 1 else "female"
    age_group = "young" if a.get("Young", -1) == 1 else "old-aged"
    if a.get("Black_Hair", -1) == 1:
        hair_color = "black"
    elif a.get("Blond_Hair", -1) == 1:
        hair_color = "blond"
    elif a.get("Brown_Hair", -1) == 1:
        hair_color = "brown"
    elif a.get("Gray_Hair", -1) == 1:
        hair_color = "grey"
    else:
        hair_color = "unknown"
    expression = "smiling" if a.get("Smiling", -1) == 1 else "neutral"
    return FaceAttributeConstraint(
        skin_color="unknown",
        gender=gender,
        hair_color=hair_color,
        race="unknown",
        age_group=age_group,
        eye_color="unknown",
        face_shape="unknown",
        expression=expression,
    )


def sample_celeba_private_image(root: str | os.PathLike, seed: int = 42) -> Tuple[str, FaceAttributeConstraint]:
    """从 CelebA 中抽一张真实人脸作为用户私有图像。"""
    records = load_celeba_records(root, max_records=1, seed=seed)
    if not records:
        raise RuntimeError("CelebA 中没有可用图像。")
    return records[0].image_path, celeba_record_to_face_attr(records[0])


# =============================================================================
# 4. WIDER FACE：读取真实人脸图像路径
# =============================================================================

def collect_wider_face_images(root: str | os.PathLike, split: str = "train", max_images: Optional[int] = None, seed: int = 42) -> List[str]:
    """收集 WIDER FACE 图像路径。

    预期目录可能是：
      WIDER_train/images/.../*.jpg
      WIDER_val/images/.../*.jpg
    WIDER FACE 本身主要提供人脸框标注，不提供 gender/race 等隐私属性。
    """
    root = Path(root)
    candidates = [
        root / f"WIDER_{split}" / "images",
        root / f"WIDER_{split}" / f"WIDER_{split}" / "images",
        root / "images",
    ]
    img_dir = next((p for p in candidates if p.exists()), None)
    if img_dir is None:
        raise FileNotFoundError(f"未找到 WIDER FACE {split} 图像目录，检查 root={root}")
    paths = [str(p) for p in img_dir.rglob("*.jpg")]
    rng = random.Random(seed)
    rng.shuffle(paths)
    if max_images is not None:
        paths = paths[:max_images]
    return paths


def sample_wider_private_image(root: str | os.PathLike, seed: int = 42, split: str = "train") -> Tuple[str, FaceAttributeConstraint]:
    """从 WIDER FACE 抽一张真实人脸图像作为用户私有图像。

    因为 WIDER FACE 不含性别/种族等属性标签，这里属性只能标为 unknown。
    """
    paths = collect_wider_face_images(root, split=split, max_images=1, seed=seed)
    if not paths:
        raise RuntimeError("WIDER FACE 中没有可用图像。")
    attr = FaceAttributeConstraint(
        skin_color="unknown",
        gender="unknown",
        hair_color="unknown",
        race="unknown",
        age_group="unknown",
        eye_color="unknown",
        face_shape="unknown",
        expression="unknown",
    )
    return paths[0], attr
