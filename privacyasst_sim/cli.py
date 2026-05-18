# -*- coding: utf-8 -*-
"""
命令行入口。

示例：
    python -m privacyasst_sim.cli --exp all
    python -m privacyasst_sim.cli --exp enc --real_he
    python -m privacyasst_sim.cli --exp enc --enc_dataset mnist --mnist_root data/mnist --real_he
    python -m privacyasst_sim.cli --exp enc --enc_dataset framingham --framingham_csv data/framingham/framingham.csv --real_he
    python -m privacyasst_sim.cli --exp shuffle --d 100 --real_face_source celeba --celeba_root data/celeba
    python -m privacyasst_sim.cli --exp shuffle --d 100 --real_face_source wider --wider_root data/widerface
"""

from __future__ import annotations

import argparse
from typing import Any, Dict

from .common import ensure_dir, log, set_global_seed, write_json
from .experiment_encryption import run_encryption_experiment
from .experiment_shuffle import run_shuffle_experiment


def build_parser() -> argparse.ArgumentParser:
    """构造命令行参数解析器。"""
    parser = argparse.ArgumentParser(description="PrivacyAsst 中文注释版仿真实验")
    parser.add_argument("--exp", choices=["all", "enc", "shuffle"], default="all", help="选择实验：all/enc/shuffle")
    parser.add_argument("--out", default="outputs/privacyasst_simulation_cn", help="输出目录")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")

    # 方案一参数。
    parser.add_argument(
        "--enc_dataset",
        choices=["synthetic", "digits", "mnist", "framingham"],
        default="synthetic",
        help="方案一数据集：synthetic/digits/mnist/framingham",
    )
    parser.add_argument("--mnist_root", default="data/mnist", help="MNIST 本地 IDX 文件目录")
    parser.add_argument("--mnist_max_train", type=int, default=6000, help="MNIST 训练样本上限，避免本地运行过慢")
    parser.add_argument("--mnist_max_test", type=int, default=1000, help="MNIST 测试样本上限，避免本地运行过慢")
    parser.add_argument("--framingham_csv", default="data/framingham/framingham.csv", help="Framingham Heart Study CSV 路径")
    parser.add_argument("--hidden_dim", type=int, default=24, help="SquareMLP 隐藏层维度")
    parser.add_argument("--epochs", type=int, default=120, help="训练轮数")
    parser.add_argument("--lr", type=float, default=0.02, help="学习率")
    parser.add_argument("--real_he", action="store_true", help="如果安装了 TenSEAL，则使用真实 CKKS")
    parser.add_argument("--he_eval_samples", type=int, default=120, help="密文评估样本数")

    # 方案二参数。
    parser.add_argument("--d", type=int, default=30, help="方案二伪造图像数量")
    parser.add_argument("--image_size", type=int, default=128, help="伪图像尺寸")
    parser.add_argument(
        "--real_face_source",
        choices=["pseudo", "celeba", "wider"],
        default="pseudo",
        help="方案二用户真实图像来源：pseudo/celeba/wider",
    )
    parser.add_argument("--celeba_root", default="data/celeba", help="CelebA 根目录，需包含 list_attr_celeba.txt 和 img_align_celeba")
    parser.add_argument("--wider_root", default="data/widerface", help="WIDER FACE 根目录，需包含 WIDER_train/images")
    parser.add_argument("--wider_split", choices=["train", "val"], default="train", help="WIDER FACE split")
    return parser


def main() -> None:
    """程序主入口。"""
    args = build_parser().parse_args()
    set_global_seed(args.seed)
    root = ensure_dir(args.out)
    results: Dict[str, Any] = {}

    if args.exp in ["all", "enc"]:
        log("开始运行方案一：加密式方案。")
        enc_result = run_encryption_experiment(
            out_dir=root / "experiment_1_encryption_based",
            dataset=args.enc_dataset,
            seed=args.seed,
            hidden_dim=args.hidden_dim,
            epochs=args.epochs,
            lr=args.lr,
            real_he=args.real_he,
            he_eval_samples=args.he_eval_samples,
            verbose=True,
            mnist_root=args.mnist_root,
            mnist_max_train=args.mnist_max_train,
            mnist_max_test=args.mnist_max_test,
            framingham_csv=args.framingham_csv,
        )
        results["encryption_based_solution"] = enc_result.to_dict()

    if args.exp in ["all", "shuffle"]:
        log("开始运行方案二：打乱式方案。")
        shuf_result = run_shuffle_experiment(
            out_dir=root / "experiment_2_shuffling_based",
            d=args.d,
            seed=args.seed,
            image_size=args.image_size,
            real_face_source=args.real_face_source,
            celeba_root=args.celeba_root,
            wider_root=args.wider_root,
            wider_split=args.wider_split,
        )
        results["shuffling_based_solution"] = shuf_result.to_dict()

    write_json(root / "summary_results.json", results)
    log(f"全部实验完成。输出目录：{root}")


if __name__ == "__main__":
    main()
