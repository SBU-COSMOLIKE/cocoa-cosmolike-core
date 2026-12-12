"""Work distribution and numerical order of the MPI Fisher refinements."""

from collections import Counter

import numpy as np
import pytest

from shared_test_units import fisher


@pytest.mark.parametrize("size", [1, 3, 14, 18, 80])
def test_fisher_point_assignments(size):
    """Cover every offset once, including when ranks outnumber the points."""
    stages = ["higher", "highest", "top"]
    names = ["w0pwa", "H0", "omegam", "w", "As_1e9"]
    assignments = fisher._fisher_point_assignments(
        stages=stages,
        selected_names=names,
        size=size,
    )
    assert len(assignments) == size
    expected = [(None, 0)]
    for name in names:
        for multiple in (-2, -1, 1, 2):
            expected.append((name, multiple))
    for stage in stages:
        points = []
        for local in assignments:
            points.extend(local.get(stage, []))
        assert Counter(points) == Counter(expected)

    # Count the local fiducial needed before the first amplitude shift.
    # With 18 ranks, giving two top calls to a rank fills its allocation.
    if 18 == size:
        loads = []
        for local in assignments:
            calls = []
            for stage in reversed(stages):
                points = local.get(stage, [])
                count = len(points)
                if points and "As_1e9" == points[0][0]:
                    count += 1
                calls.append(count)
            loads.append(tuple(calls))
        assert Counter(loads) == {(2, 0, 0): 6, (1, 2, 2): 12}


def test_fisher_point_derivatives():
    """Compare out-of-order vector arrivals with the whole-column path."""
    from cosmolike_notebook_utils import fisher as cf

    center = {"x": 0.3, "y": -1.}
    steps = {"x": 0.0075, "y": 0.025}
    bounds = {"x": (0., 1.), "y": (-2., 0.)}

    def predict(point):
        x, y = point["x"], point["y"]
        return np.array([x*x*y, np.sin(x-y), 1.e9+x*y, 0.1])

    reference = predict(center)
    predictions = {(None, 0): reference}
    for name in reversed(center):
        for multiple in (2, -1, -2, 1):
            point = dict(center)
            point[name] += multiple * steps[name]
            predictions[name, multiple] = predict(point)
    results = fisher._assemble_fisher_points(
        predictions=predictions,
        selected_names=list(center),
        absolute_steps=steps,
    )
    for name in center:
        error, columns = fisher._evaluate_fisher_column(
            job=name,
            single_step=True,
            center=center,
            absolute_steps=steps,
            bounds=bounds,
            cache=cf.ExactMeanCache(lambda point: predict(point) - reference),
            row_support={},
        )
        assert error is None
        derivative, _, stencils = columns[name]
        assert results[name][0].tobytes() == derivative.tobytes()
        assert results[name][1][0].tobytes() == stencils[0].tobytes()


def test_fisher_points_refuse_incomplete_or_duplicate_results(tmp_path):
    """A failed rank cannot leave a partial noise estimate."""
    center = ({(None, 0): np.ones(2)}, (0., [], {}), 1, 0.)
    for results, reason in (([center, None], "Incomplete"), ([center]*2, "Duplicate")):
        with pytest.raises(ValueError, match=reason):
            fisher._save_fisher_points(
                output=tmp_path,
                baseline={},
                selected_names=["x"],
                results=results,
                times=[],
            )
        assert not list(tmp_path.iterdir())


def test_fisher_points_check_exact_columns(tmp_path):
    """A changed calibration provider invalidates the Default job list."""
    vectors = {(None, 0): np.ones(2)}
    for multiple in (-2, -1, 1, 2):
        vectors["x", multiple] = np.full(2, multiple)
    with pytest.raises(ValueError, match="Exact Fisher columns changed"):
        fisher._save_fisher_points(
            output=tmp_path,
            baseline={"analytic_names": np.array(["LSST_M1"])},
            selected_names=["x"],
            results=[(vectors, (0., [], {}), 5, 0.)],
            times=[],
        )
    assert not list(tmp_path.iterdir())
