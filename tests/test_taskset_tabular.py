from __future__ import annotations

import pytest

from mfpbench.taskset_tabular.benchmark import (
    TaskSetTabularBenchmark,
    _get_raw_taskset_space,
)


@pytest.mark.parametrize("optimizer", TaskSetTabularBenchmark.optimizers)
def test_taskset_space_matches_config(optimizer: str) -> None:
    space = _get_raw_taskset_space(name="test", optimizer=optimizer)
    config = TaskSetTabularBenchmark._optimizer_config_map[optimizer]
    assert set(space) == set(config.names())


def test_adam8p_lower_bounds() -> None:
    space = _get_raw_taskset_space(name="test", optimizer="adam8p_wide_grid_1k")
    assert space["learning_rate"].lower == 1e-8
    assert space["epsilon"].lower == 1e-10
    assert space["linear_decay"].lower == 1e-7
    assert space["l1"].lower == 1e-8
    assert space["l2"].lower == 1e-8
