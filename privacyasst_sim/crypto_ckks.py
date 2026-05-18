# -*- coding: utf-8 -*-
"""
CKKS / TenSEAL 封装模块。

论文方案一使用同态加密实现隐私保护推理：
用户加密输入 x -> 工具在密文 x* 上推理 -> 用户解密结果。

本模块提供两种运行模式：
1. 真实 CKKS 模式：如果安装了 TenSEAL，则使用 TenSEAL 的 ckks_vector；
2. 教学模拟模式：如果没有 TenSEAL，则使用 MockEncryptedVector。

重要声明：
MockEncryptedVector 只是为了让流程在任何 Python 环境下可运行。
它不是加密，不提供任何真实隐私保护。
论文意义上的隐私保护必须使用真实同态加密库，例如 TenSEAL / SEAL。
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any, Iterable, List, Optional, Sequence

import numpy as np


# =============================================================================
# 1. TenSEAL 检测
# =============================================================================

def tenseal_available() -> bool:
    """检测当前环境是否安装 TenSEAL。"""
    spec = importlib.util.find_spec("tenseal")
    return spec is not None


# =============================================================================
# 2. Mock 密文向量
# =============================================================================

class MockEncryptedVector:
    """教学模拟用的“密文向量”。

    这个类保留真实明文数值，但接口模仿 TenSEAL 的 ckks_vector：
    - 支持加法；
    - 支持乘法；
    - 支持矩阵乘法；
    - 支持 decrypt。

    因为它实际保存了明文，所以只适合教学调试。代码中会明确记录模式为 HE-MOCK。
    """

    def __init__(self, values: Sequence[float]):
        self.values = np.asarray(values, dtype=np.float64)

    def __add__(self, other: Any) -> "MockEncryptedVector":
        if isinstance(other, MockEncryptedVector):
            return MockEncryptedVector(self.values + other.values)
        return MockEncryptedVector(self.values + np.asarray(other, dtype=np.float64))

    def __radd__(self, other: Any) -> "MockEncryptedVector":
        return self.__add__(other)

    def __sub__(self, other: Any) -> "MockEncryptedVector":
        if isinstance(other, MockEncryptedVector):
            return MockEncryptedVector(self.values - other.values)
        return MockEncryptedVector(self.values - np.asarray(other, dtype=np.float64))

    def __rsub__(self, other: Any) -> "MockEncryptedVector":
        return MockEncryptedVector(np.asarray(other, dtype=np.float64) - self.values)

    def __mul__(self, other: Any) -> "MockEncryptedVector":
        if isinstance(other, MockEncryptedVector):
            return MockEncryptedVector(self.values * other.values)
        return MockEncryptedVector(self.values * np.asarray(other, dtype=np.float64))

    def __rmul__(self, other: Any) -> "MockEncryptedVector":
        return self.__mul__(other)

    def matmul(self, matrix: Sequence[Sequence[float]]) -> "MockEncryptedVector":
        """密文向量乘明文矩阵。

        输入向量形状为 (n,)，矩阵形状应为 (n, m)，输出为 (m,)。
        """
        W = np.asarray(matrix, dtype=np.float64)
        return MockEncryptedVector(self.values @ W)

    def dot(self, vector: Sequence[float]) -> "MockEncryptedVector":
        v = np.asarray(vector, dtype=np.float64)
        return MockEncryptedVector([float(self.values @ v)])

    def decrypt(self) -> List[float]:
        return self.values.astype(float).tolist()

    def serialize(self) -> bytes:
        """模拟序列化。真实 TenSEAL 中密文可序列化后传输。"""
        return self.values.tobytes()

    def __repr__(self) -> str:
        return f"MockEncryptedVector(shape={self.values.shape})"


# =============================================================================
# 3. CKKS 上下文封装
# =============================================================================

@dataclass
class CKKSConfig:
    """CKKS 参数。

    这些参数与 TenSEAL 常见示例一致，适合教学演示。
    真正生产部署应根据安全等级、乘法深度和精度需求重新选参。
    """

    # 真实 CKKS 推理默认使用较低 scale。
    # 原先教学模板常见的 2^40 + (60,40,40,60) 只适合非常浅的线性计算；
    # 本项目的密文网络包含“线性层 -> 平方激活 -> 线性层”，
    # 中间有密文乘法，若 scale 过大，TenSEAL 很容易报：ValueError: scale out of bounds。
    # 这里改成接近论文实现中提到的 26-bit 小数精度，并在 8192 阶多项式下
    # 使用总 bit 数约 218 的模数链，给两层线性和一次平方留下足够层数。
    poly_modulus_degree: int = 8192
    coeff_mod_bit_sizes: tuple = (31, 26, 26, 26, 26, 26, 26, 31)
    global_scale_power: int = 26
    generate_galois: bool = True
    generate_relin: bool = True

    @property
    def global_scale(self) -> float:
        return float(2 ** self.global_scale_power)


class CKKSContextWrapper:
    """TenSEAL CKKS context 的轻量封装。"""

    def __init__(self, config: Optional[CKKSConfig] = None, real_he: bool = False):
        self.config = config or CKKSConfig()
        self.real_he_requested = bool(real_he)
        self.real_he_enabled = False
        self.ts = None
        self.context = None
        if self.real_he_requested and tenseal_available():
            import tenseal as ts  # type: ignore
            self.ts = ts
            self.context = ts.context(
                ts.SCHEME_TYPE.CKKS,
                poly_modulus_degree=self.config.poly_modulus_degree,
                coeff_mod_bit_sizes=list(self.config.coeff_mod_bit_sizes),
            )
            self.context.global_scale = self.config.global_scale
            if self.config.generate_galois:
                self.context.generate_galois_keys()
            if self.config.generate_relin:
                try:
                    self.context.generate_relin_keys()
                except Exception:
                    # 部分 TenSEAL 版本不需要显式生成 relin keys。
                    pass
            self.real_he_enabled = True
        else:
            self.real_he_enabled = False

    @property
    def mode_name(self) -> str:
        return "CKKS-TenSEAL" if self.real_he_enabled else "HE-MOCK"

    def encrypt_vector(self, values: Sequence[float]):
        """加密一个实数向量。"""
        values_list = [float(v) for v in values]
        if self.real_he_enabled:
            return self.ts.ckks_vector(self.context, values_list)
        return MockEncryptedVector(values_list)

    def decrypt_vector(self, enc_vector: Any) -> List[float]:
        """解密一个密文向量。"""
        return [float(x) for x in enc_vector.decrypt()]

    def public_context_description(self) -> dict:
        """返回上下文描述，不包含私钥内容。"""
        return {
            "mode": self.mode_name,
            "poly_modulus_degree": self.config.poly_modulus_degree,
            "coeff_mod_bit_sizes": list(self.config.coeff_mod_bit_sizes),
            "global_scale_power": self.config.global_scale_power,
            "real_he_requested": self.real_he_requested,
            "real_he_enabled": self.real_he_enabled,
            "tenseal_available": tenseal_available(),
        }


# =============================================================================
# 4. 同态计算中的常见操作封装
# =============================================================================

def encrypted_square(enc_vector: Any) -> Any:
    """密文平方激活。

    对 CKKS 向量逐元素平方：h = h * h。
    这是 HE 友好的激活函数，因为它只需要乘法。
    """
    return enc_vector * enc_vector


def encrypted_linear(enc_vector: Any, W: np.ndarray, b: np.ndarray) -> Any:
    """密文全连接层。

    数学形式：
        y = xW + b

    这里 x 是密文向量，W 和 b 是明文模型参数。
    """
    return enc_vector.matmul(W.tolist()) + b.tolist()


# =============================================================================
# 5. 密钥与序列化的概念说明
# =============================================================================

KEY_USAGE_NOTE = """
在真实 CKKS / TenSEAL 系统中：
1. 用户本地创建 context 和私钥；
2. 用户把 public context 发送给工具端，使工具可以进行密文计算；
3. 用户绝不能把 secret key 发送给 LLM 或工具；
4. 工具返回密文结果；
5. 用户本地解密。

本教学代码为了简化运行，把 context wrapper 放在一个进程里。
如果要做分布式实现，需要显式区分 public_context 与 secret_context。
"""
