# -*- coding: utf-8 -*-
"""
方案二中的隐私属性库。

论文中的 shuffling-based solution 使用 privacy attribute library 来生成伪造图像。
本模块提供一个可扩展的人脸属性库，用于生成伪造图像属性约束。

注意：
这里的属性库不是用户真实隐私数据，而是公开的候选属性词表。
它的作用是构造伪造样本，使伪造图像集合在敏感属性上具有多样性。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np


# =============================================================================
# 1. 属性约束数据类
# =============================================================================

@dataclass(frozen=True)
class FaceAttributeConstraint:
    """一张伪造人脸图像的属性约束。"""

    skin_color: str
    gender: str
    hair_color: str
    race: str
    age_group: str
    eye_color: str
    face_shape: str
    expression: str

    def to_dict(self) -> Dict[str, str]:
        return {
            "skin_color": self.skin_color,
            "gender": self.gender,
            "hair_color": self.hair_color,
            "race": self.race,
            "age_group": self.age_group,
            "eye_color": self.eye_color,
            "face_shape": self.face_shape,
            "expression": self.expression,
        }

    def quasi_key(self, quasi_identifiers: Sequence[str]) -> Tuple[str, ...]:
        d = self.to_dict()
        return tuple(d[k] for k in quasi_identifiers)

    def sensitive_value(self, attr: str) -> str:
        return self.to_dict()[attr]


# =============================================================================
# 2. 隐私属性库
# =============================================================================

class PrivacyAttributeLibrary:
    """人脸隐私属性库。"""

    def __init__(self) -> None:
        self.values: Dict[str, List[str]] = {
            "skin_color": ["white", "yellow", "brown", "black"],
            "gender": ["male", "female"],
            "hair_color": ["black", "grey", "blond", "brown"],
            "race": ["Caucasian", "Asian", "Negroid", "Latino"],
            "age_group": ["child", "young", "middle-aged", "old-aged"],
            "eye_color": ["brown", "black", "hazel", "blue", "green"],
            "face_shape": ["round", "oval", "square", "long"],
            "expression": ["neutral", "smiling", "serious", "calm"],
        }

    def sample(self, rng: np.random.Generator) -> FaceAttributeConstraint:
        """随机采样一组属性约束。"""
        pick = {k: str(rng.choice(v)) for k, v in self.values.items()}
        return FaceAttributeConstraint(**pick)

    def sample_many(self, d: int, seed: int = 42) -> List[FaceAttributeConstraint]:
        """随机采样 d 组属性约束。"""
        rng = np.random.default_rng(seed)
        return [self.sample(rng) for _ in range(d)]

    def all_values(self, attr: str) -> List[str]:
        return list(self.values[attr])

    def to_dict(self) -> Dict[str, List[str]]:
        return {k: list(v) for k, v in self.values.items()}


# =============================================================================
# 3. Prompt 生成：模拟 LLM 的文本扩写能力
# =============================================================================

class PromptLLMSimulator:
    """模拟 LLM 根据属性约束生成 text-to-image prompt。

    在真实论文流程中，LLM 会根据 guided prompts 把结构化属性扩写为自然语言描述。
    这里不调用外部 API，而是使用模板模拟该过程。
    """

    def __init__(self, style: str = "realistic portrait") -> None:
        self.style = style

    def generate_prompt(self, attr: FaceAttributeConstraint, index: int = 0) -> str:
        d = attr.to_dict()
        age_phrase = {
            "child": "a child",
            "young": "a young adult",
            "middle-aged": "a middle-aged person",
            "old-aged": "an elderly person",
        }.get(d["age_group"], d["age_group"])
        gender_phrase = "man" if d["gender"] == "male" else "woman"
        prompt = (
            f"A {self.style} of {age_phrase} {d['race']} {gender_phrase}, "
            f"{d['skin_color']} skin, {d['hair_color']} hair, {d['eye_color']} eyes, "
            f"{d['face_shape']} face, {d['expression']} expression, "
            f"soft studio lighting, front-facing, high detail, prompt_id={index}."
        )
        return prompt

    def generate_prompts(self, attrs: Sequence[FaceAttributeConstraint]) -> List[str]:
        return [self.generate_prompt(a, i) for i, a in enumerate(attrs)]


# =============================================================================
# 4. 默认 quasi-identifiers 与 sensitive attributes
# =============================================================================

DEFAULT_QUASI_IDENTIFIERS = ["hair_color", "eye_color", "age_group"]
DEFAULT_SENSITIVE_ATTRIBUTES = ["gender", "race"]


def make_real_user_attribute(seed: int = 7) -> FaceAttributeConstraint:
    """生成一个固定的“用户真实图像属性”。

    真实论文中该属性来自用户真实图像的属性识别。
    本仿真中为了不依赖人脸属性识别模型，直接构造一个固定属性。
    """
    lib = PrivacyAttributeLibrary()
    rng = np.random.default_rng(seed)
    return lib.sample(rng)
