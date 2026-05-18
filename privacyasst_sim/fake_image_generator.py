# -*- coding: utf-8 -*-
"""
方案二中的伪造图像生成器。

论文中使用 Midjourney / Stable Diffusion 一类 text-to-image 模型生成伪造图像。
本地仿真为了不依赖云端 API，使用 PIL 绘制“伪人脸图像”。

该图像生成器不是为了生成逼真人脸，而是为了复现协议逻辑：
属性约束 -> 生成伪造图像 -> 与真实图像混合 -> 工具处理全部图像。
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .attributes import FaceAttributeConstraint
from .common import ensure_dir


# =============================================================================
# 1. 颜色映射
# =============================================================================

SKIN_RGB = {
    "white": (235, 203, 173),
    "yellow": (226, 190, 140),
    "brown": (160, 105, 72),
    "black": (92, 58, 44),
}

HAIR_RGB = {
    "black": (25, 22, 20),
    "grey": (145, 145, 145),
    "blond": (226, 196, 90),
    "brown": (92, 55, 32),
}

EYE_RGB = {
    "brown": (80, 45, 25),
    "black": (15, 15, 15),
    "hazel": (120, 90, 45),
    "blue": (65, 115, 190),
    "green": (65, 140, 90),
}

BG_RGB = {
    "Caucasian": (235, 239, 250),
    "Asian": (245, 238, 220),
    "Negroid": (230, 230, 225),
    "Latino": (238, 228, 215),
}


# =============================================================================
# 2. 简单对称加密模拟
# =============================================================================

class ToyStreamCipher:
    """教学用流加密模拟。

    真实论文中 Phase I 使用 DH 密钥交换得到共享密钥 s，随后用 s 加密伪造图像。
    这里为了避免引入 cryptography 依赖，使用哈希扩展产生伪随机字节流并 XOR。

    警告：此类仅用于教学，不可用于真实安全场景。
    """

    @staticmethod
    def _keystream(key: bytes, n: int) -> bytes:
        out = bytearray()
        counter = 0
        while len(out) < n:
            block = hashlib.sha256(key + counter.to_bytes(8, "big")).digest()
            out.extend(block)
            counter += 1
        return bytes(out[:n])

    @classmethod
    def encrypt(cls, data: bytes, key: bytes) -> bytes:
        ks = cls._keystream(key, len(data))
        return bytes([a ^ b for a, b in zip(data, ks)])

    @classmethod
    def decrypt(cls, data: bytes, key: bytes) -> bytes:
        # XOR 流加密的加密和解密相同。
        return cls.encrypt(data, key)


class DiffieHellmanToy:
    """教学用 DH 密钥交换模拟。

    这里选择小素数只是为了展示流程。
    真实系统必须使用标准安全曲线或大素数群。
    """

    p = 2_147_483_647
    g = 5

    def __init__(self, private: int):
        self.private = int(private)
        self.public = pow(self.g, self.private, self.p)

    def shared_key(self, other_public: int) -> bytes:
        shared = pow(int(other_public), self.private, self.p)
        return hashlib.sha256(str(shared).encode("utf-8")).digest()


# =============================================================================
# 3. 伪人脸生成
# =============================================================================

def _seed_from_attr(attr: FaceAttributeConstraint, extra: int = 0) -> int:
    text = "|".join(attr.to_dict().values()) + f"|{extra}"
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % (2**32 - 1)


def draw_pseudo_face(attr: FaceAttributeConstraint, size: int = 128, seed_extra: int = 0) -> Image.Image:
    """根据属性约束绘制一张伪人脸图像。

    这是对 Midjourney / Stable Diffusion 的本地替代。
    它让图像的肤色、发色、眼睛颜色等属性可控。
    """
    rng = np.random.default_rng(_seed_from_attr(attr, seed_extra))
    d = attr.to_dict()
    bg = BG_RGB.get(d["race"], (240, 240, 240))
    img = Image.new("RGB", (size, size), bg)
    draw = ImageDraw.Draw(img)

    # 背景纹理，避免所有图片完全相同。
    for _ in range(60):
        x = int(rng.integers(0, size))
        y = int(rng.integers(0, size))
        r = int(rng.integers(1, 4))
        color = tuple(int(max(0, min(255, c + rng.integers(-10, 11)))) for c in bg)
        draw.ellipse((x - r, y - r, x + r, y + r), fill=color)

    skin = SKIN_RGB.get(d["skin_color"], (220, 180, 140))
    hair = HAIR_RGB.get(d["hair_color"], (30, 25, 20))
    eye = EYE_RGB.get(d["eye_color"], (30, 30, 30))

    # 根据脸型设置椭圆。
    if d["face_shape"] == "round":
        face_box = (34, 30, 94, 98)
    elif d["face_shape"] == "long":
        face_box = (38, 20, 90, 104)
    elif d["face_shape"] == "square":
        face_box = (32, 28, 96, 100)
    else:
        face_box = (36, 26, 92, 100)

    # 头发：画在脸后面。
    draw.ellipse((28, 16, 100, 78), fill=hair)
    # 脸部。
    draw.ellipse(face_box, fill=skin, outline=(80, 60, 50), width=1)

    # 发际线。
    draw.arc((30, 12, 98, 74), 190, 350, fill=hair, width=8)

    # 眼睛。
    eye_y = 58
    left_eye = (50, eye_y)
    right_eye = (78, eye_y)
    for cx, cy in [left_eye, right_eye]:
        draw.ellipse((cx - 5, cy - 3, cx + 5, cy + 3), fill=(245, 245, 245), outline=(20, 20, 20))
        draw.ellipse((cx - 2, cy - 2, cx + 2, cy + 2), fill=eye)

    # 鼻子。
    draw.line((64, 62, 60, 76, 68, 76), fill=(120, 80, 65), width=2)

    # 嘴巴，根据表情调整。
    if d["expression"] == "smiling":
        draw.arc((52, 76, 76, 94), 10, 170, fill=(120, 35, 45), width=2)
    elif d["expression"] == "serious":
        draw.line((54, 87, 74, 87), fill=(120, 35, 45), width=2)
    else:
        draw.arc((54, 80, 74, 92), 20, 160, fill=(120, 35, 45), width=1)

    # 年龄效果。
    if d["age_group"] == "old-aged":
        for yy in [50, 53, 85]:
            draw.line((46, yy, 82, yy + int(rng.integers(-1, 2))), fill=(130, 100, 90), width=1)
    elif d["age_group"] == "child":
        draw.ellipse((42, 76, 50, 84), fill=tuple(min(255, c + 20) for c in skin))
        draw.ellipse((78, 76, 86, 84), fill=tuple(min(255, c + 20) for c in skin))

    # 性别模拟：女性画一点耳饰/头发长度，男性画一点眉毛/胡渣。
    if d["gender"] == "female":
        draw.ellipse((31, 64, 36, 70), fill=(220, 180, 60))
        draw.ellipse((92, 64, 97, 70), fill=(220, 180, 60))
        draw.rectangle((30, 78, 98, 115), fill=hair)
        draw.ellipse(face_box, fill=skin, outline=(80, 60, 50), width=1)
    else:
        for _ in range(18):
            x = int(rng.integers(52, 77))
            y = int(rng.integers(82, 94))
            draw.point((x, y), fill=(60, 45, 40))
        draw.line((45, 51, 57, 49), fill=(30, 25, 20), width=2)
        draw.line((71, 49, 83, 51), fill=(30, 25, 20), width=2)

    # 添加轻微模糊，使伪图更像“图像生成”的输出。
    img = img.filter(ImageFilter.SMOOTH)
    return img


def save_images(images: Sequence[Image.Image], out_dir: Path, prefix: str) -> List[str]:
    """保存图像并返回路径列表。"""
    ensure_dir(out_dir)
    paths: List[str] = []
    for i, img in enumerate(images):
        p = out_dir / f"{prefix}_{i:04d}.png"
        img.save(p)
        paths.append(str(p))
    return paths


# =============================================================================
# 4. Phase I：伪造图像生成 + 加密返回 + 用户解密
# =============================================================================

def generate_and_encrypt_forged_images(
    attrs: Sequence[FaceAttributeConstraint],
    out_dir: Path,
    size: int = 128,
    seed: int = 42,
) -> Dict[str, object]:
    """模拟 Phase I：生成 d 张伪造图像，并通过 DH + 对称加密返回。

    返回值中包含：
    - decrypted_image_paths：用户解密后得到的伪造图像路径；
    - encrypted_blob_paths：经过“加密”的图像字节文件；
    - public_key_A / public_key_B：模拟 DH 公钥；
    - note：安全说明。
    """
    out = ensure_dir(out_dir)
    img_dir = ensure_dir(out / "decrypted_forged_images")
    blob_dir = ensure_dir(out / "encrypted_blobs")

    # 用户和生成模型各自生成 DH 密钥。
    user_dh = DiffieHellmanToy(private=123456 + seed)
    model_dh = DiffieHellmanToy(private=987654 + seed)
    user_key = user_dh.shared_key(model_dh.public)
    model_key = model_dh.shared_key(user_dh.public)
    assert user_key == model_key

    decrypted_paths: List[str] = []
    encrypted_paths: List[str] = []
    for j, attr in enumerate(attrs):
        img = draw_pseudo_face(attr, size=size, seed_extra=j)
        # 先保存明文图像到内存字节，再加密为 blob。
        import io

        bio = io.BytesIO()
        img.save(bio, format="PNG")
        plain_bytes = bio.getvalue()
        encrypted_bytes = ToyStreamCipher.encrypt(plain_bytes, model_key)
        blob_path = blob_dir / f"forged_{j:04d}.bin"
        blob_path.write_bytes(encrypted_bytes)
        encrypted_paths.append(str(blob_path))

        # 用户端解密，恢复 PNG。
        recovered_bytes = ToyStreamCipher.decrypt(encrypted_bytes, user_key)
        img2 = Image.open(io.BytesIO(recovered_bytes)).convert("RGB")
        img_path = img_dir / f"forged_{j:04d}.png"
        img2.save(img_path)
        decrypted_paths.append(str(img_path))

    return {
        "decrypted_image_paths": decrypted_paths,
        "encrypted_blob_paths": encrypted_paths,
        "public_key_A_user": user_dh.public,
        "public_key_B_model": model_dh.public,
        "note": "Toy DH / Toy stream cipher 仅用于教学模拟，不提供真实安全性。",
    }
