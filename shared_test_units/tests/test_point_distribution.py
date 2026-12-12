"""Order, completeness and fixture ownership in the MPI accuracy checks."""

import numpy as np
import pytest

from shared_test_units.mpi_pytest import class_owners
from shared_test_units.projection_suites import (
    _collect_focused_native_rows,
    _native_array_digest,
)
from shared_test_units.row_evaluations import _join_row_jobs


@pytest.mark.parametrize("size", [1, 2, 18, 30])
def test_focused_native_order(size):
    """No 25-point row may be dropped or swapped on uneven rank counts."""
    precision = np.eye(3)
    vectors = np.arange(75.).reshape(25, 3)
    parts = []
    for rank in range(size):
        result = None
        if rank < len(vectors):
            result = (vectors[rank::size], 0.5, _native_array_digest(precision))
        parts.append((None, result))
    restored, seconds, actual = _collect_focused_native_rows(
        gathered=parts, count=len(vectors), precision=precision,
    )
    assert vectors.tobytes() == restored.tobytes()
    np.testing.assert_array_equal(actual, precision)
    assert 0.5 == seconds


def test_focused_native_failures():
    """A worker failure, missing row or different precision invalidates the trial."""
    precision = np.eye(2)
    good = (None, (np.ones((1, 2)), 1., _native_array_digest(precision)))
    for bad, error in (
        (("rank 1 failed", None), RuntimeError),
        ((None, None), ValueError),
        ((None, (np.ones((1, 2)), 1., "changed")), ValueError),
    ):
        with pytest.raises(error):
            _collect_focused_native_rows(
                gathered=[good, bad], count=2, precision=precision,
            )


def test_row_jobs():
    """Join the same numerical controls and the original timing pairs per row."""
    rows = list(range(25))
    vectors = np.arange(75.).reshape(25, 3)
    costs = np.arange(50.).reshape(25, 2)
    measured = []
    groups = []
    for rank in range(18):
        indices = rows[rank::18]
        groups.append((indices, rank))
        measured.append(dict(vectors=vectors[indices], costs=costs[indices],
                             mask=np.ones(3), precision=np.eye(3), readback="setting"))
    inputs = dict(jobs=[dict(rows=rows, target="test")], groups=[groups],
                  measured=measured)
    result, = _join_row_jobs(**inputs)
    np.testing.assert_array_equal(vectors, result["vectors"])
    np.testing.assert_array_equal(costs, result["costs"])
    measured[1]["readback"] = "changed"
    with pytest.raises(ValueError, match="readback"):
        _join_row_jobs(**inputs)


def test_fixture_ownership():
    """Each fixture has one owner, even for nonadjacent methods."""
    parents = list(range(23)) + [0, 4, 0, 12]
    owners = class_owners(parents=parents, size=18)
    assert set(owners) == set(range(18))
    for index, group in enumerate(parents):
        assert owners[index] == owners[parents.index(group)]
