# -*- coding: utf-8 -*-
"""基础测试。"""

import numpy as np

from privacyasst_sim.common import make_synthetic_classification
from privacyasst_sim.t_closeness import simplified_emd


def test_synthetic_shape():
    X, y = make_synthetic_classification(n_samples=10, n_features=3, n_classes=2)
    assert X.shape == (10, 3)
    assert y.shape == (10,)


def test_simplified_emd():
    P = {"a": 1.0, "b": 0.0}
    Q = {"a": 0.5, "b": 0.5}
    assert abs(simplified_emd(P, Q) - 0.5) < 1e-9
