# -*- coding: utf-8 -*-
"""
方案二：打乱式方案实验。

对应论文中的 Shuffling-Based Solution。
实验目标：
1. Phase I：基于隐私属性库生成 d 张伪造图像；
2. 通过 DH + 对称加密模拟伪造图像安全返回给用户；
3. Phase II：用户把真实图像和 d 张伪造图像混合打乱；
4. 工具对 d+1 张图像全部执行分割；
5. 用户根据私有索引取回真实图像对应结果；
6. 计算 t-closeness，评估敏感属性分布相似度。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
from PIL import Image

from .attributes import (
    DEFAULT_QUASI_IDENTIFIERS,
    DEFAULT_SENSITIVE_ATTRIBUTES,
    FaceAttributeConstraint,
    PrivacyAttributeLibrary,
    PromptLLMSimulator,
    make_real_user_attribute,
)
from .common import ExperimentResult, Timer, ensure_dir, log, write_csv, write_json
from .fake_image_generator import draw_pseudo_face, generate_and_encrypt_forged_images
from .real_datasets import sample_celeba_private_image, sample_wider_private_image
from .segmentation_tool import run_segmentation_on_paths
from .t_closeness import evaluate_t_closeness, flatten_t_details
from .visualization import make_image_grid, make_overlay_grid


# =============================================================================
# 1. Phase I：属性约束生成和伪造图像生成
# =============================================================================

def phase_i_generate_forged_inputs(
    d: int,
    out_dir: Path,
    seed: int = 42,
    image_size: int = 128,
) -> Dict[str, Any]:
    """执行 Phase I。"""
    out = ensure_dir(out_dir)
    lib = PrivacyAttributeLibrary()
    attrs = lib.sample_many(d=d, seed=seed)
    llm = PromptLLMSimulator()
    prompts = llm.generate_prompts(attrs)

    # 保存属性约束和 prompt。
    rows = []
    for i, (attr, prompt) in enumerate(zip(attrs, prompts)):
        row = {"index": i, **attr.to_dict(), "prompt": prompt}
        rows.append(row)
    write_csv(out / "phase_i_attribute_constraints_and_prompts.csv", rows)
    write_json(out / "privacy_attribute_library.json", lib.to_dict())

    # 模拟“生成模型生成伪造图像 + 加密返回 + 用户解密”。
    encrypted_info = generate_and_encrypt_forged_images(attrs, out_dir=out, size=image_size, seed=seed)

    return {
        "library": lib,
        "attrs": attrs,
        "prompts": prompts,
        "forged_image_paths": encrypted_info["decrypted_image_paths"],
        "encrypted_info": encrypted_info,
    }


# =============================================================================
# 2. Phase II：打乱请求和工具执行
# =============================================================================

def phase_ii_shuffle_and_execute(
    forged_attrs: Sequence[FaceAttributeConstraint],
    forged_image_paths: Sequence[str],
    out_dir: Path,
    seed: int = 42,
    image_size: int = 128,
    real_face_source: str = "pseudo",
    celeba_root: str = "data/celeba",
    wider_root: str = "data/widerface",
    wider_split: str = "train",
) -> Dict[str, Any]:
    """执行 Phase II。"""
    out = ensure_dir(out_dir)
    rng = np.random.default_rng(seed + 999)

    # 构造用户真实图像。
    # pseudo：使用本地绘制伪人脸，便于无数据集时快速跑通；
    # celeba：从 CelebA 真实公开人脸中抽取一张作为用户私有输入；
    # wider：从 WIDER FACE 真实公开人脸图像中抽取一张作为用户私有输入。
    # 注意：CelebA / WIDER FACE 并不完整提供论文中所有隐私属性，缺失属性会标为 unknown。
    if real_face_source == "celeba":
        real_path_str, real_attr = sample_celeba_private_image(celeba_root, seed=seed + 7)
        real_path = out / "real_private_user_image.png"
        Image.open(real_path_str).convert("RGB").resize((image_size, image_size)).save(real_path)
    elif real_face_source == "wider":
        real_path_str, real_attr = sample_wider_private_image(wider_root, seed=seed + 7, split=wider_split)
        real_path = out / "real_private_user_image.png"
        Image.open(real_path_str).convert("RGB").resize((image_size, image_size)).save(real_path)
    else:
        # 真实论文中用户真实图像来自用户自己，不由系统生成。
        # 这里保留伪人脸作为无真实数据集时的默认教学模式。
        real_attr = make_real_user_attribute(seed=seed + 7)
        real_img = draw_pseudo_face(real_attr, size=image_size, seed_extra=777)
        real_path = out / "real_private_user_image.png"
        real_img.save(real_path)

    all_attrs = list(forged_attrs) + [real_attr]
    all_paths = list(forged_image_paths) + [str(real_path)]
    real_original_index = len(all_paths) - 1

    # 打乱 d+1 张图像。
    perm = np.arange(len(all_paths))
    rng.shuffle(perm)
    shuffled_paths = [all_paths[int(i)] for i in perm]
    shuffled_attrs = [all_attrs[int(i)] for i in perm]
    real_shuffled_index = int(np.where(perm == real_original_index)[0][0])

    # 保存提交给 LLM/工具的请求元数据。
    rows = []
    for j, (p, attr) in enumerate(zip(shuffled_paths, shuffled_attrs)):
        rows.append(
            {
                "shuffled_index": j,
                "image_path": p,
                "is_real_private_image_user_only": bool(j == real_shuffled_index),
                **attr.to_dict(),
            }
        )
    write_csv(out / "phase_ii_shuffled_request_metadata_user_view.csv", rows)

    # 这里模拟具体任务工具对所有图像执行分割。
    seg_rows = run_segmentation_on_paths(shuffled_paths, out_dir=out / "segmentation_outputs")
    write_csv(out / "phase_ii_tool_segmentation_results.csv", seg_rows)

    # 用户根据私有索引取回真实图像的结果。
    user_selected_result = seg_rows[real_shuffled_index]
    write_json(out / "user_selected_private_result.json", user_selected_result)

    return {
        "shuffled_paths": shuffled_paths,
        "shuffled_attrs": shuffled_attrs,
        "real_shuffled_index": real_shuffled_index,
        "segmentation_rows": seg_rows,
        "user_selected_result": user_selected_result,
        "real_face_source": real_face_source,
    }


# =============================================================================
# 3. 实验主函数
# =============================================================================

def run_shuffle_experiment(
    out_dir: str | Path,
    d: int = 30,
    seed: int = 42,
    image_size: int = 128,
    quasi_identifiers: Sequence[str] = DEFAULT_QUASI_IDENTIFIERS,
    sensitive_attributes: Sequence[str] = DEFAULT_SENSITIVE_ATTRIBUTES,
    real_face_source: str = "pseudo",
    celeba_root: str = "data/celeba",
    wider_root: str = "data/widerface",
    wider_split: str = "train",
) -> ExperimentResult:
    """运行方案二实验。"""
    out = ensure_dir(out_dir)
    log(f"[方案二] Phase I：生成 {d} 张伪造图像。")
    with Timer() as phase_i_timer:
        phase_i = phase_i_generate_forged_inputs(d=d, out_dir=out / "phase_i", seed=seed, image_size=image_size)

    log("[方案二] Phase II：真实图像与伪造图像混合打乱，并调用分割工具。")
    with Timer() as phase_ii_timer:
        phase_ii = phase_ii_shuffle_and_execute(
            forged_attrs=phase_i["attrs"],
            forged_image_paths=phase_i["forged_image_paths"],
            out_dir=out / "phase_ii",
            seed=seed,
            image_size=image_size,
            real_face_source=real_face_source,
            celeba_root=celeba_root,
            wider_root=wider_root,
            wider_split=wider_split,
        )

    # 计算 t-closeness。
    lib: PrivacyAttributeLibrary = phase_i["library"]
    # 支持集不能只来自属性库。真实数据集可能出现 unknown 或额外属性值；
    # 如果支持集遗漏 observed value，分布概率和会小于 1，t 值会失真。
    supports = {}
    for attr in sensitive_attributes:
        vals = set(lib.all_values(attr))
        vals.update(a.sensitive_value(attr) for a in phase_ii["shuffled_attrs"])
        supports[attr] = sorted(vals)
    t_eval = evaluate_t_closeness(
        attrs=phase_ii["shuffled_attrs"],
        quasi_identifiers=quasi_identifiers,
        sensitive_attributes=sensitive_attributes,
        supports=supports,
    )
    write_json(out / "t_closeness_summary.json", t_eval)
    write_csv(out / "t_closeness_details.csv", flatten_t_details(t_eval["details"]))

    # 可视化。
    submitted_grid = make_image_grid(
        phase_ii["shuffled_paths"],
        out_path=out / "submitted_images_grid_user_view.png",
        cols=6,
        cell_size=image_size,
        title="Shuffled d+1 images submitted to LLM/tools (red = user private image, user-only view)",
        highlight_index=phase_ii["real_shuffled_index"],
    )
    overlay_paths = [r["overlay_path"] for r in phase_ii["segmentation_rows"]]
    overlay_grid = make_overlay_grid(
        overlay_paths,
        out_path=out / "segmentation_overlay_grid_user_view.png",
        cols=6,
        cell_size=image_size,
        highlight_index=phase_ii["real_shuffled_index"],
    )

    metrics: Dict[str, Any] = {
        "experiment": "shuffling_based_solution",
        "d_forged_images": d,
        "total_images_submitted": d + 1,
        "real_face_source": real_face_source,
        "celeba_root": celeba_root if real_face_source == "celeba" else None,
        "wider_root": wider_root if real_face_source == "wider" else None,
        "wider_split": wider_split if real_face_source == "wider" else None,
        "phase_i_seconds": phase_i_timer.elapsed,
        "phase_ii_seconds": phase_ii_timer.elapsed,
        "quasi_identifiers": list(quasi_identifiers),
        "sensitive_attributes": list(sensitive_attributes),
        "max_t_by_sensitive_attr": t_eval["max_t_by_sensitive_attr"],
        "num_equivalence_classes": t_eval["num_equivalence_classes"],
        "real_shuffled_index_user_only": phase_ii["real_shuffled_index"],
        "submitted_grid_user_view": submitted_grid,
        "segmentation_overlay_grid_user_view": overlay_grid,
        "note": "红框标注仅为用户本地查看；真实协议中该索引不应暴露给 LLM 或工具。CelebA/WIDER 部分属性缺失时标为 unknown，t-closeness 仅能反映当前可用属性。",
    }
    write_json(out / "metrics.json", metrics)

    log(f"[方案二] 最大 t 值：{metrics['max_t_by_sensitive_attr']}")
    log(f"[方案二] 结果已保存：{out}")
    return ExperimentResult(name="shuffling_based_solution", metrics=metrics, output_dir=str(out))
