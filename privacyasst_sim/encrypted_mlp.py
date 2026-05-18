# -*- coding: utf-8 -*-
"""
同态加密友好的小型神经网络。

论文方案一强调：不是任意神经网络都适合密文推理。
同态加密主要擅长加法、乘法、点积、矩阵乘法、卷积等操作。
因此这里实现一个非常典型的 HE-friendly MLP：

    输入 x
    -> 线性层 h = xW1 + b1
    -> 平方激活 h = h^2
    -> 线性层 o = hW2 + b2
    -> 用户解密后本地 argmax 得到类别

这个模型既可以明文训练，也可以在推理时用 TenSEAL / Mock HE 执行。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .common import accuracy_from_logits, cross_entropy_from_logits, one_hot, softmax
from .crypto_ckks import CKKSContextWrapper, encrypted_linear, encrypted_square


# =============================================================================
# 1. 模型参数结构
# =============================================================================

@dataclass
class SquareMLPParams:
    """SquareMLP 的参数。"""

    W1: np.ndarray
    b1: np.ndarray
    W2: np.ndarray
    b2: np.ndarray

    def to_dict(self) -> Dict[str, List]:
        return {
            "W1": self.W1.tolist(),
            "b1": self.b1.tolist(),
            "W2": self.W2.tolist(),
            "b2": self.b2.tolist(),
        }

    @staticmethod
    def from_dict(d: Dict[str, List]) -> "SquareMLPParams":
        return SquareMLPParams(
            W1=np.asarray(d["W1"], dtype=np.float64),
            b1=np.asarray(d["b1"], dtype=np.float64),
            W2=np.asarray(d["W2"], dtype=np.float64),
            b2=np.asarray(d["b2"], dtype=np.float64),
        )


# =============================================================================
# 2. 明文模型
# =============================================================================

class SquareMLP:
    """两层平方激活 MLP。

    该模型用于方案一实验：
    - 明文训练阶段：普通 numpy 训练；
    - 密文推理阶段：把输入 x 加密后，工具端执行同构的密文运算。
    """

    def __init__(self, input_dim: int, hidden_dim: int, num_classes: int, seed: int = 42):
        rng = np.random.default_rng(seed)
        # Xavier 风格初始化，保证初始输出不过大。
        W1 = rng.normal(0.0, np.sqrt(2.0 / (input_dim + hidden_dim)), size=(input_dim, hidden_dim))
        b1 = np.zeros(hidden_dim, dtype=np.float64)
        W2 = rng.normal(0.0, np.sqrt(2.0 / (hidden_dim + num_classes)), size=(hidden_dim, num_classes))
        b2 = np.zeros(num_classes, dtype=np.float64)
        self.params = SquareMLPParams(W1=W1, b1=b1, W2=W2, b2=b2)
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes

    def forward(self, X: np.ndarray) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """前向传播。"""
        W1, b1, W2, b2 = self.params.W1, self.params.b1, self.params.W2, self.params.b2
        z1 = X @ W1 + b1
        h = z1 ** 2
        logits = h @ W2 + b2
        cache = {"X": X, "z1": z1, "h": h, "logits": logits}
        return logits, cache

    def predict(self, X: np.ndarray) -> np.ndarray:
        logits, _ = self.forward(X)
        return np.argmax(logits, axis=1)

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        logits, _ = self.forward(X)
        return {
            "loss": cross_entropy_from_logits(logits, y),
            "accuracy": accuracy_from_logits(logits, y),
        }

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        epochs: int = 120,
        lr: float = 0.02,
        batch_size: int = 64,
        l2: float = 1e-4,
        verbose: bool = True,
    ) -> List[Dict[str, float]]:
        """使用手写反向传播训练模型。

        为什么不用 PyTorch？
        - 降低依赖；
        - 让读者更清楚地看到模型只是加法/乘法构成；
        - 方便迁移到 HE 推理。
        """
        n = len(X)
        history: List[Dict[str, float]] = []
        y_onehot = one_hot(y, self.num_classes)
        rng = np.random.default_rng(12345)
        for epoch in range(1, epochs + 1):
            idx = np.arange(n)
            rng.shuffle(idx)
            for start in range(0, n, batch_size):
                batch_idx = idx[start : start + batch_size]
                xb = X[batch_idx]
                yb = y[batch_idx]
                yb_one = y_onehot[batch_idx]

                logits, cache = self.forward(xb)
                probs = softmax(logits)

                # dL/dlogits
                dlogits = (probs - yb_one) / len(xb)

                # 第二层梯度
                h = cache["h"]
                dW2 = h.T @ dlogits + l2 * self.params.W2
                db2 = dlogits.sum(axis=0)

                # 平方激活梯度：h = z1^2 -> dh/dz1 = 2z1
                dh = dlogits @ self.params.W2.T
                dz1 = dh * (2.0 * cache["z1"])

                # 第一层梯度
                dW1 = xb.T @ dz1 + l2 * self.params.W1
                db1 = dz1.sum(axis=0)

                # 参数更新
                self.params.W1 -= lr * dW1
                self.params.b1 -= lr * db1
                self.params.W2 -= lr * dW2
                self.params.b2 -= lr * db2

            if epoch == 1 or epoch % max(1, epochs // 10) == 0 or epoch == epochs:
                metrics = self.evaluate(X, y)
                metrics["epoch"] = epoch
                history.append(metrics)
                if verbose:
                    print(f"[SquareMLP] epoch={epoch:03d} loss={metrics['loss']:.4f} acc={metrics['accuracy']:.4f}")
        return history


# =============================================================================
# 3. 密文推理包装器
# =============================================================================

class EncryptedSquareMLPInference:
    """密文推理器。

    这个类模拟论文中的“工具端 encrypted counterpart”。
    工具端持有训练好的明文模型参数 W1,b1,W2,b2，但没有用户输入明文。
    用户输入已经被 CKKS 加密成 enc_x。
    """

    def __init__(self, params: SquareMLPParams):
        self.params = params

    def forward_encrypted(self, enc_x: Any) -> Any:
        """单样本密文前向传播。"""
        enc_h = encrypted_linear(enc_x, self.params.W1, self.params.b1)
        enc_h = encrypted_square(enc_h)
        enc_out = encrypted_linear(enc_h, self.params.W2, self.params.b2)
        return enc_out

    def predict_one(
        self,
        x_plain: np.ndarray,
        ckks: CKKSContextWrapper,
    ) -> Tuple[int, List[float]]:
        """用户加密单个样本，工具密文推理，用户解密输出。"""
        enc_x = ckks.encrypt_vector(x_plain.tolist())
        enc_out = self.forward_encrypted(enc_x)
        logits = ckks.decrypt_vector(enc_out)
        pred = int(np.argmax(np.asarray(logits)))
        return pred, logits

    def predict_many(
        self,
        X: np.ndarray,
        ckks: CKKSContextWrapper,
        max_samples: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """对多个样本做密文推理。

        注意：真实 CKKS 推理比明文推理慢很多。
        为了让实验可快速完成，可以用 max_samples 限制密文评估样本数。
        """
        if max_samples is not None:
            X = X[:max_samples]
        preds: List[int] = []
        logits_list: List[List[float]] = []
        for i, x in enumerate(X):
            pred, logits = self.predict_one(x, ckks)
            preds.append(pred)
            logits_list.append(logits)
        return np.asarray(preds, dtype=np.int64), np.asarray(logits_list, dtype=np.float64)


# =============================================================================
# 4. 模型参数缩放辅助
# =============================================================================

def clip_model_parameters(model: SquareMLP, max_abs: float = 3.0) -> None:
    """裁剪模型参数，避免密文计算中数值过大。

    CKKS 的近似计算对数值范围敏感。
    教学实验中可以适度裁剪权重，提升稳定性。
    """
    model.params.W1 = np.clip(model.params.W1, -max_abs, max_abs)
    model.params.b1 = np.clip(model.params.b1, -max_abs, max_abs)
    model.params.W2 = np.clip(model.params.W2, -max_abs, max_abs)
    model.params.b2 = np.clip(model.params.b2, -max_abs, max_abs)
