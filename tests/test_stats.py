from __future__ import annotations

import numpy as np

from mfpbench.stats import rank_correlation


def test_cosine_uses_all_configurations() -> None:
    # Ten matching entries and two opposite entries after normalization.
    values = np.array([[0, 1] * 6, [0, 1] * 5 + [1, 0]])
    expected = [[1, 2 / 3], [2 / 3, 1]]

    for x in (values, values[:, ::-1]):
        np.testing.assert_allclose(rank_correlation(x, method="cosine"), expected)
