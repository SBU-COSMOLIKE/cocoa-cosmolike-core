"""Small algebraic checks of 3x2pt calibration and bounded Fisher samples."""

import numpy as np
import pytest
from scipy.stats import truncnorm

from cosmolike_notebook_utils.fisher import (
    differentiate,
    sample_truncated_fisher,
    shear_calibration_derivatives_3x2pt,
)


def _calibrated_vector(calibration, probe, bins, baseline, source_offset):
    """Apply one or two source-leg factors to a toy optical data vector.

    Arguments:
      calibration = two source m_i values.
      probe = observable labels, one per row.
      bins = field IDs for the two legs of each row.
      baseline = uncalibrated data-vector values.
      source_offset = first source field ID.

    Returns:
      calibrated float array with the same shape as baseline.
    """
    vector = np.array(baseline, dtype=float, copy=True)
    for row, name in enumerate(probe):
        if name in ("xi_plus", "xi_minus", "EE"):
            first = bins[row, 0] - source_offset
            second = bins[row, 1] - source_offset
            vector[row] *= (1 + calibration[first]) * (1 + calibration[second])
        elif name in ("gamma_t", "gamma_t_gs", "gE", "ks"):
            second = bins[row, 1] - source_offset
            vector[row] *= 1 + calibration[second]
    return vector


@pytest.mark.parametrize("source_offset", [0, 18])
def test_3x2pt_calibration_matches_exact_five_point(source_offset):
    """Optical, cluster and CMB row labels share the same exact derivative.

    The model is quadratic in m_i. Its five-point derivative is exact to
    floating-point rounding, including the two legs of an auto-pair.
    """
    probe = np.array([
        "xi_plus", "xi_minus", "EE", "gamma_t", "gamma_t_gs",
        "gE", "ks", "w", "w_gg", "gk", "kk", "Y_cs",
    ])
    bins = np.array([
        [0, 0], [0, 1], [1, 1], [0, 1], [0, 0], [0, 1],
        [0, 1], [0, 0], [0, 0], [0, 0], [0, 0], [0, 1],
    ])
    if source_offset:
        for row, name in enumerate(probe):
            if name in ("xi_plus", "xi_minus", "EE"):
                bins[row] += source_offset
            elif name in ("gamma_t", "gamma_t_gs", "gE", "ks"):
                bins[row, 1] += source_offset
    baseline = np.arange(1., len(probe) + 1.)
    baseline[1] = 0.  # A masked shear row has no derivative.
    calibration = np.array([0.03, -0.02])

    def prediction(values):
        """Return the toy model at one pair of source calibrations."""
        return _calibrated_vector(
            calibration=values,
            probe=probe,
            bins=bins,
            baseline=baseline,
            source_offset=source_offset,
        )

    exact = shear_calibration_derivatives_3x2pt(
        vector=prediction(calibration),
        calibration=calibration,
        probe=probe,
        bins=bins,
        source_offset=source_offset,
    )
    assert exact.shape == (len(probe), len(calibration))
    assert np.array_equal(exact[7:], np.zeros((5, 2)))
    for source in range(2):
        step = 0.01
        displacement = np.eye(2)[source] * step
        numerical = (
            -prediction(calibration + 2 * displacement)
            + 8 * prediction(calibration + displacement)
            - 8 * prediction(calibration - displacement)
            + prediction(calibration - 2 * displacement)
        ) / (12 * step)
        np.testing.assert_allclose(
            exact[:, source], numerical, rtol=1e-12, atol=1e-12,
        )


def test_3x2pt_calibration_rejects_wrong_source_offset():
    """An optical shear row must identify a valid source field."""
    with pytest.raises(ValueError, match="source bins"):
        shear_calibration_derivatives_3x2pt(
            vector=[1.],
            calibration=[0.],
            probe=["xi_plus"],
            bins=[[0, 0]],
            source_offset=4,
        )


def test_one_dimensional_truncated_variance_and_repeatability():
    """A bounded Gaussian reproduces its analytic conditional variance."""
    arguments = dict(
        fisher=np.array([[1.]]),
        center=np.array([2.]),
        names=["x"],
        boxes={"x": (-0.2, 0.5)},
        seed=70,
        min_kept=10000,
    )
    first = sample_truncated_fisher(**arguments)
    second = sample_truncated_fisher(**arguments)
    np.testing.assert_array_equal(first["samples"], second["samples"])
    assert first["ranges"] == {"x": [-0.2, 0.5]}
    expected = truncnorm.var(a=-2.2, b=-1.5, loc=2., scale=1.)
    assert abs(np.var(first["samples"][:, 0]) - expected) < 0.002


def test_getdist_receives_hard_bounds():
    """GetDist receives the wall as a parameter range for its density fit."""
    pytest.importorskip("getdist")
    result = sample_truncated_fisher(
        fisher=np.array([[1.]]),
        center=[0.],
        names=["x"],
        boxes={"x": (-1., 1.)},
        min_kept=100,
        as_getdist=True,
    )
    assert result["getdist"].ranges.getLower("x") == -1.
    assert result["getdist"].ranges.getUpper("x") == 1.


def test_fiducial_mean_is_restored_after_stencil_evaluation():
    """A Fisher caller re-evaluates its baseline after displaced predictions.

    A stateful theory interface ends differentiation at the last stencil
    point. The explicit final baseline call restores its fiducial state and
    checks that the original prediction was reproduced.
    """
    class ToyPredictor:
        """Keep the most recent parameter point like a compiled interface."""

        def __init__(self):
            """Create a predictor with no evaluated state."""
            self.current = None

        def __call__(self, parameters):
            """Record the current point and return its two toy observables."""
            self.current = dict(parameters)
            value = parameters["x"]
            return np.array([value, value * value])

    predictor = ToyPredictor()
    parameters = {"x": 1.}
    initial = predictor(parameters)
    _, baseline, _, _ = differentiate(
        predict=predictor,
        parameters=parameters,
        steps={"x": 0.01},
    )
    assert predictor.current != parameters
    restored = predictor(parameters)
    assert predictor.current == parameters
    np.testing.assert_array_equal(initial, baseline)
    np.testing.assert_array_equal(initial, restored)


def _nonlinear_cut(columns):
    """Accept points on one side of a smooth toy prior boundary."""
    return columns["p1"] < 0.5


def _derived_difference(columns):
    """Return a difference analogous to wa = w0pwa - w."""
    return columns["p1"] - columns["p0"]


def test_full_29d_cuts_hidden_coordinate_before_projection():
    """A hidden bounded nuisance shifts a correlated shown parameter."""
    names = [f"p{index}" for index in range(29)]
    covariance = np.eye(29)
    covariance[0, 2] = 0.7
    covariance[2, 0] = 0.7
    fisher = np.linalg.inv(covariance)
    result = sample_truncated_fisher(
        fisher=fisher,
        center=np.zeros(29),
        names=names,
        boxes={"p2": (1., 2.)},
        constraints=(_nonlinear_cut,),
        derived={"wa": _derived_difference},
        show=("p0", "wa"),
        seed=42,
        min_kept=10000,
    )
    assert result["samples"].shape == (10000, 29)
    assert result["shown_samples"].shape == (10000, 2)
    assert result["shown_names"] == ["p0", "wa"]
    assert result["ranges"] == {}
    assert np.all((1. <= result["samples"][:, 2]) & (result["samples"][:, 2] <= 2.))
    assert np.all(result["samples"][:, 1] < 0.5)
    assert 0.8 < np.mean(result["samples"][:, 0]) < 1.1
    np.testing.assert_array_equal(
        result["shown_samples"][:, 1],
        result["samples"][:, 1] - result["samples"][:, 0],
    )


def test_low_acceptance_refuses_requested_sample_count():
    """An impossible nonlinear cut raises after bounded proposal work."""
    def impossible(columns):
        """Reject every otherwise valid sample."""
        return np.zeros(len(columns["x"]), dtype=bool)

    with pytest.raises(ValueError, match="Only 0 forecast samples survived"):
        sample_truncated_fisher(
            fisher=np.array([[1.]]),
            center=[0.],
            names=["x"],
            boxes={},
            constraints=(impossible,),
            min_kept=100,
        )
