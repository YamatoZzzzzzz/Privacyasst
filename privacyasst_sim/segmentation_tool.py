# -*- coding: utf-8 -*-
"""
方案二中的具体任务工具：人脸分割工具模拟。

论文原实验使用 BiSeNet 进行人脸分割。
本地仿真实现一个简单的分割工具：
- 输入：一张 RGB 图像；
- 输出：一个 mask，粗略分割出脸部区域。

该模块的目标是复现协议逻辑：LLM/工具处理 d+1 张图像，用户取回真实图像对应结果。
不是为了达到真实 BiSeNet 精度。
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw

from .common import ensure_dir


# =============================================================================
# 1. 简单分割工具
# =============================================================================

def segment_tool_simple(image: Image.Image) -> Image.Image:
    """对伪人脸图像生成一个粗略人脸 mask。

    由于本地伪图像的脸部大致位于中心区域，因此这里使用椭圆 mask。
    真实复现时可替换为 BiSeNet / MediaPipe / SAM 等模型。
    """
    img = image.convert("RGB")
    w, h = img.size
    mask = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(mask)
    draw.ellipse((int(w * 0.27), int(h * 0.18), int(w * 0.73), int(h * 0.80)), fill=255)
    return mask


def apply_mask_overlay(image: Image.Image, mask: Image.Image) -> Image.Image:
    """将 mask 可视化叠加到原图上。"""
    img = image.convert("RGB")
    mask_arr = np.asarray(mask.convert("L")) / 255.0
    arr = np.asarray(img).astype(np.float32)
    overlay_color = np.array([255, 60, 60], dtype=np.float32)
    alpha = 0.35 * mask_arr[..., None]
    out = arr * (1 - alpha) + overlay_color * alpha
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def run_segmentation_on_paths(image_paths: Sequence[str], out_dir: Path) -> List[dict]:
    """对一组图片执行分割工具。"""
    out = ensure_dir(out_dir)
    rows: List[dict] = []
    for j, path in enumerate(image_paths):
        img = Image.open(path).convert("RGB")
        mask = segment_tool_simple(img)
        overlay = apply_mask_overlay(img, mask)
        mask_path = out / f"mask_{j:04d}.png"
        overlay_path = out / f"overlay_{j:04d}.png"
        mask.save(mask_path)
        overlay.save(overlay_path)
        rows.append(
            {
                "index": j,
                "image_path": str(path),
                "mask_path": str(mask_path),
                "overlay_path": str(overlay_path),
            }
        )
    return rows
