import copy

import numpy as np
import pytest

from shared_test_units import projection_suites


def test_native_mpi_collection():
    families = {"shear": {}, "joint": {}}
    settings = [(7, 1, 1, 1), (0, 1, 1, 1), (0, 2, 2, 2)]
    records = []
    for task in range(6):
        family = list(families)[task // len(settings)]
        setting_index = task % len(settings)
        precision = None
        if 0 == setting_index:
            precision = np.eye(2)
        records.append({
            "task": task,
            "family": family,
            "setting_index": setting_index,
            "vectors": np.full((2, 2), task),
            "seconds": float(task + 1),
            "precision": precision,
            "precision_digest": "precision",
            "grid_digests": {1: ["grid"]},
            "controls": {},
        })
    gathered = [records[::2], records[1::2]]
    result = projection_suites._collect_native_mpi_trials(
        gathered=gathered,
        families=families,
        settings=settings,
    )
    for column, family in enumerate(families):
        means, times, precision, controls = result[family]
        for row in range(len(settings)):
            task = column * len(settings) + row
            np.testing.assert_array_equal(means[row], records[task]["vectors"])
            assert times[row] == records[task]["seconds"]
        np.testing.assert_array_equal(precision, np.eye(2))
        assert {} == controls
    for invalid in ([records[:-1]], [records + [records[0]]]):
        with pytest.raises(RuntimeError, match="Incomplete|Duplicate"):
            projection_suites._collect_native_mpi_trials(
                gathered=invalid,
                families=families,
                settings=settings,
            )
    for field in ("precision_digest", "grid_digests", "controls"):
        changed = copy.deepcopy(records)
        changed[1][field] = "different"
        with pytest.raises(RuntimeError, match="precision, CAMB grids or controls differ"):
            projection_suites._collect_native_mpi_trials(
                gathered=[changed],
                families=families,
                settings=settings,
            )


def test_native_mpi_array_digest():
    array = np.arange(12, dtype=np.float64).reshape(3, 4)
    digest = projection_suites._native_array_digest(array)
    assert digest == projection_suites._native_array_digest(np.asfortranarray(array))
    assert digest != projection_suites._native_array_digest(array.reshape(4, 3))
    assert digest != projection_suites._native_array_digest(array.astype(np.float32))
    changed = array.copy()
    changed[0, 0] = np.nextafter(changed[0, 0], 1.0)
    assert digest != projection_suites._native_array_digest(changed)
