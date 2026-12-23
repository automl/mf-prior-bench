from __future__ import annotations

import numpy as np
import pytest
from pytest_cases import fixture

from mfpbench.synthetic.hartmann import MFHartmann3BenchmarkGood

SEED = 1


@fixture(scope="module")
def bench() -> MFHartmann3BenchmarkGood:
    return MFHartmann3BenchmarkGood(seed=SEED)


def test_add(bench: MFHartmann3BenchmarkGood) -> None:
    samples = bench.sample(3)
    results = [bench.query(s) for s in samples]

    frame = bench.frame()
    for r in results:
        frame.add(r)

    assert len(frame) == 3


def test_extend(bench: MFHartmann3BenchmarkGood) -> None:
    samples = bench.sample(3)
    results = [bench.query(s) for s in samples]

    frame = bench.frame()
    for result in results:
        frame.add(result)

    assert len(frame) == 3


def test_getitem(bench: MFHartmann3BenchmarkGood) -> None:
    config1, config2 = bench.sample(2)

    result11 = bench.query(config1, at=bench.start)
    result12 = bench.query(config1, at=bench.start + 1)

    result21 = bench.query(config2, at=bench.start)
    result22 = bench.query(config2, at=bench.start + 1)

    frame = bench.frame()
    for result in [result11, result12, result21, result22]:
        frame.add(result)

    assert frame[bench.start + 1] == [result12, result22]
    assert frame[config1] == [result11, result12]


def test_delitem(bench: MFHartmann3BenchmarkGood) -> None:
    config1, config2 = bench.sample(2)

    result11 = bench.query(config1, at=bench.start)
    result12 = bench.query(config1, at=bench.start + 1)

    result21 = bench.query(config2, at=bench.start)
    result22 = bench.query(config2, at=bench.start + 1)

    rf = bench.frame()
    for result in [result11, result12, result21, result22]:
        rf.add(result)

    assert rf[bench.start + 1] == [result12, result22]
    assert rf[config1] == [result11, result12]


def test_correlations_partial_overlap(bench: MFHartmann3BenchmarkGood) -> None:
    a, b, c = bench.sample(3)
    frame = bench.frame()
    for config in (a, b, c):
        frame.add(bench.query(config, at=bench.start))
    for config in (b, a):
        frame.add(bench.query(config, at=bench.end))

    expected = bench.frame()
    for result in frame.results:
        if result.config != c:
            expected.add(result)

    np.testing.assert_allclose(frame.correlations(), expected.correlations())


def test_correlations_insufficient_overlap(bench: MFHartmann3BenchmarkGood) -> None:
    a, b = bench.sample(2)
    frame = bench.frame()
    frame.add(bench.query(a, at=bench.start))
    frame.add(bench.query(b, at=bench.end))

    with pytest.raises(ValueError, match="two fidelities"):
        frame.correlations(at=[bench.start])

    with pytest.raises(ValueError, match="common"):
        frame.correlations()
