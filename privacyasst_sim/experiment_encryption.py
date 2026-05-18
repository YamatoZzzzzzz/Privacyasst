# -*- coding: utf-8 -*-
"""
方案一：加密式方案实验。

对应论文中的 Encryption-Based Solution。
实验目标：
1. 训练一个同态加密友好的模型；
2. 用明文推理得到 baseline；
3. 用 CKKS / TenSEAL 或 HE-MOCK 做密文推理；
4. 比较明文推理和密文推理的准确率与耗时。

本实现默认使用合成数据，也可以尝试加载 sklearn digits 数据。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from .common import (
    ExperimentResult,
    Timer,
    accuracy_from_logits,
    ensure_dir,
    log,
    make_synthetic_classification,
    percentage,
    standardize_train_test,
    train_test_split_np,
    try_load_sklearn_digits,
    write_json,
)
from .crypto_ckks import CKKSConfig, CKKSContextWrapper
from .real_datasets import load_framingham_csv, load_mnist_local
from .encrypted_mlp import EncryptedSquareMLPInference, SquareMLP, clip_model_parameters


# =============================================================================
# 1. 数据准备
# =============================================================================

def prepare_encryption_dataset(
    dataset: str = "synthetic",
    seed: int = 42,
    mnist_root: str = "data/mnist",
    mnist_max_train: int = 6000,
    mnist_max_test: int = 1000,
    framingham_csv: str = "data/framingham/framingham.csv",
) -> Dict[str, Any]:
    """准备方案一数据。

    参数
    ----
    dataset:
        synthetic、digits、mnist 或 framingham。
        synthetic：本地合成多分类数据；
        digits：如果 sklearn 可用，则使用 sklearn digits；
        mnist：读取本地 MNIST IDX 文件；
        framingham：读取本地 Framingham Heart Study CSV。
    mnist_root:
        MNIST 文件目录，需包含 train-images-idx3-ubyte.gz 等文件。
    framingham_csv:
        Framingham CSV 路径，目标列通常为 TenYearCHD 或 tenYearCHD。
    """
    if dataset == "mnist":
        loaded = load_mnist_local(
            mnist_root,
            max_train=mnist_max_train,
            max_test=mnist_max_test,
        )
        X_train = loaded["X_train"]
        y_train = loaded["y_train"]
        X_test = loaded["X_test"]
        y_test = loaded["y_test"]
        X_train, X_test, norm_stats = standardize_train_test(X_train, X_test)
        return {
            "dataset_name": "mnist",
            "X_train": X_train,
            "X_test": X_test,
            "y_train": y_train,
            "y_test": y_test,
            "norm_stats": norm_stats,
            "num_classes": 10,
            "input_dim": int(X_train.shape[1]),
            "data_note": "MNIST 输入为 28x28 像素展平后的 784 维向量。真实 CKKS 推理建议只评估少量样本。",
        }

    if dataset == "framingham":
        X, y, feature_names = load_framingham_csv(
            framingham_csv,
            drop_paper_columns=True,
        )
        X_train, X_test, y_train, y_test = train_test_split_np(X, y, test_ratio=0.25, seed=seed)
        X_train, X_test, norm_stats = standardize_train_test(X_train, X_test)
        return {
            "dataset_name": "framingham",
            "X_train": X_train,
            "X_test": X_test,
            "y_train": y_train,
            "y_test": y_test,
            "norm_stats": norm_stats,
            "num_classes": 2,
            "input_dim": int(X.shape[1]),
            "feature_names": feature_names,
            "data_note": "Framingham 目标为 TenYearCHD；缺失值行已丢弃，论文中高度不均衡字段默认剔除。",
        }

    if dataset == "digits":
        loaded = try_load_sklearn_digits(max_samples=1200, seed=seed)
        if loaded is None:
            log("未检测到 sklearn，自动回退到 synthetic 数据集。")
            X, y = make_synthetic_classification(n_samples=1200, n_features=16, n_classes=4, seed=seed)
            dataset_name = "synthetic_fallback"
        else:
            X, y = loaded
            dataset_name = "sklearn_digits"
    else:
        X, y = make_synthetic_classification(n_samples=1200, n_features=16, n_classes=4, seed=seed)
        dataset_name = "synthetic"

    X_train, X_test, y_train, y_test = train_test_split_np(X, y, test_ratio=0.25, seed=seed)
    X_train, X_test, norm_stats = standardize_train_test(X_train, X_test)

    return {
        "dataset_name": dataset_name,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "norm_stats": norm_stats,
        "num_classes": int(np.max(y) + 1),
        "input_dim": int(X.shape[1]),
    }


# =============================================================================
# 2. 实验主函数
# =============================================================================

def run_encryption_experiment(
    out_dir: str | Path,
    dataset: str = "synthetic",
    seed: int = 42,
    hidden_dim: int = 24,
    epochs: int = 120,
    lr: float = 0.02,
    real_he: bool = False,
    he_eval_samples: int = 120,
    verbose: bool = True,
    mnist_root: str = "data/mnist",
    mnist_max_train: int = 6000,
    mnist_max_test: int = 1000,
    framingham_csv: str = "data/framingham/framingham.csv",
) -> ExperimentResult:
    """运行方案一实验。"""
    out = ensure_dir(out_dir)
    log("[方案一] 准备数据集。")
    data = prepare_encryption_dataset(
        dataset=dataset,
        seed=seed,
        mnist_root=mnist_root,
        mnist_max_train=mnist_max_train,
        mnist_max_test=mnist_max_test,
        framingham_csv=framingham_csv,
    )
    X_train = data["X_train"]
    X_test = data["X_test"]
    y_train = data["y_train"]
    y_test = data["y_test"]
    input_dim = data["input_dim"]
    num_classes = data["num_classes"]

    log(f"[方案一] 数据集：{data['dataset_name']}，输入维度：{input_dim}，类别数：{num_classes}")

    # 训练 HE-friendly MLP。
    model = SquareMLP(input_dim=input_dim, hidden_dim=hidden_dim, num_classes=num_classes, seed=seed)
    with Timer() as train_timer:
        history = model.fit(X_train, y_train, epochs=epochs, lr=lr, batch_size=64, verbose=verbose)
    clip_model_parameters(model, max_abs=3.0)

    # 明文 baseline 推理。
    with Timer() as plain_timer:
        plain_metrics = model.evaluate(X_test, y_test)
        plain_logits, _ = model.forward(X_test)
        plain_pred = np.argmax(plain_logits, axis=1)

    # 构造 CKKS 上下文。
    # 如果 real_he=True 且安装 TenSEAL，则使用真实 CKKS；否则使用 HE-MOCK。
    ckks = CKKSContextWrapper(config=CKKSConfig(), real_he=real_he)
    inferencer = EncryptedSquareMLPInference(model.params)

    # 密文评估通常更慢，因此默认只评估 he_eval_samples 个样本。
    n_he = min(int(he_eval_samples), len(X_test))
    log(f"[方案一] 密文推理模式：{ckks.mode_name}，评估样本数：{n_he}")
    with Timer() as he_timer:
        he_pred, he_logits = inferencer.predict_many(X_test[:n_he], ckks=ckks, max_samples=n_he)
    he_acc = float(np.mean(he_pred == y_test[:n_he]))

    # 比较明文 logits 与密文解密 logits 的差异。
    plain_subset_logits = plain_logits[:n_he]
    mae = float(np.mean(np.abs(plain_subset_logits - he_logits)))
    max_abs_err = float(np.max(np.abs(plain_subset_logits - he_logits)))

    metrics: Dict[str, Any] = {
        "experiment": "encryption_based_solution",
        "dataset": data["dataset_name"],
        "model": "SquareMLP: Linear -> Square -> Linear",
        "train_seconds": train_timer.elapsed,
        "plaintext_accuracy": plain_metrics["accuracy"],
        "plaintext_loss": plain_metrics["loss"],
        "plaintext_inference_seconds_total": plain_timer.elapsed,
        "plaintext_inference_seconds_per_sample": plain_timer.elapsed / len(X_test),
        "he_mode": ckks.mode_name,
        "he_eval_samples": n_he,
        "he_accuracy": he_acc,
        "he_inference_seconds_total": he_timer.elapsed,
        "he_inference_seconds_per_sample": he_timer.elapsed / max(1, n_he),
        "logit_mae_plain_vs_he": mae,
        "logit_max_abs_error_plain_vs_he": max_abs_err,
        "ckks_context": ckks.public_context_description(),
    }

    # 保存结果。
    write_json(out / "metrics.json", metrics)
    write_json(out / "training_history.json", {"history": history})
    write_json(out / "model_params.json", model.params.to_dict())

    # 保存若干样本级预测，方便排查。
    sample_rows = []
    for i in range(n_he):
        sample_rows.append(
            {
                "index": i,
                "label": int(y_test[i]),
                "plain_pred": int(plain_pred[i]),
                "he_pred": int(he_pred[i]),
                "same": bool(plain_pred[i] == he_pred[i]),
                "plain_logits": [float(v) for v in plain_subset_logits[i]],
                "he_logits": [float(v) for v in he_logits[i]],
            }
        )
    write_json(out / "sample_predictions.json", {"samples": sample_rows})

    log(f"[方案一] 明文准确率：{percentage(metrics['plaintext_accuracy'])}")
    log(f"[方案一] 密文准确率：{percentage(metrics['he_accuracy'])}")
    log(f"[方案一] 结果已保存：{out}")

    return ExperimentResult(name="encryption_based_solution", metrics=metrics, output_dir=str(out))
