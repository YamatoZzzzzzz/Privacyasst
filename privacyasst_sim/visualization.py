# -*- coding: utf-8 -*-
"""
可视化模块。

用于保存方案二中的：
- 提交给 LLM/工具的 d+1 张图像网格；
- 工具返回的分割 mask/overlay 网格；
- 真实图像位置标注。
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import List, Optional, Sequence

from PIL import Image, ImageDraw, ImageFont

from .common import ensure_dir


# =============================================================================
# 1. 图像网格
# =============================================================================

def make_image_grid(
    image_paths: Sequence[str],
    out_path: Path,
    cols: int = 6,
    cell_size: int = 128,
    title: Optional[str] = None,
    highlight_index: Optional[int] = None,
) -> str:
    """把多张图像拼成网格。"""
    if not image_paths:
        raise ValueError("image_paths 不能为空")
    rows = int(math.ceil(len(image_paths) / cols))
    title_h = 30 if title else 0
    grid = Image.new("RGB", (cols * cell_size, rows * (cell_size + 22) + title_h), (255, 255, 255))
    draw = ImageDraw.Draw(grid)
    if title:
        draw.text((8, 8), title, fill=(0, 0, 0))
    for idx, path in enumerate(image_paths):
        img = Image.open(path).convert("RGB").resize((cell_size, cell_size))
        r = idx // cols
        c = idx % cols
        x = c * cell_size
        y = title_h + r * (cell_size + 22)
        grid.paste(img, (x, y))
        label = f"#{idx}"
        if highlight_index is not None and idx == highlight_index:
            # 用红框标注用户真实图像的位置；注意这只是给用户本地查看，不能发给 LLM/工具。
            draw.rectangle((x + 2, y + 2, x + cell_size - 2, y + cell_size - 2), outline=(255, 0, 0), width=4)
            label += " real"
        draw.text((x + 4, y + cell_size + 4), label, fill=(0, 0, 0))
    ensure_dir(out_path.parent)
    grid.save(out_path)
    return str(out_path)


def make_overlay_grid(
    overlay_paths: Sequence[str],
    out_path: Path,
    cols: int = 6,
    cell_size: int = 128,
    highlight_index: Optional[int] = None,
) -> str:
    return make_image_grid(
        overlay_paths,
        out_path=out_path,
        cols=cols,
        cell_size=cell_size,
        title="Segmentation results returned by the tool",
        highlight_index=highlight_index,
    )
