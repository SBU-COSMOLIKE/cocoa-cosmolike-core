"""Regression checks for precision symmetry, Fisher names and cache result keys."""

import os
from pathlib import Path
import sys
import warnings

import numpy as np
import pytest

from cosmolike_notebook_utils import caches, fisher
from shared_test_units.worker_process import run_worker


@pytest.fixture
def precision_inputs():
    """A positive definite inverse with harmless asymmetry from roundoff."""
    precision = np.array([
        [2.0, 0.2, 0.1],
        [0.2 + 1.e-9, 3.0, 0.3],
        [0.1, 0.3, 4.0],
    ])
    derivatives = np.array([
        [1., 0.],
        [0., 1.],
        [1., 2.],
    ])
    symmetric = 0.5 * (precision + precision.T)
    return derivatives, precision, symmetric


def test_precision_tolerance_preserves_strict_covariance_checks(precision_inputs):
    """Roundoff in an inverse can be larger than that of a covariance."""
    derivatives, precision, symmetric = precision_inputs
    for values in (precision, symmetric):
        # A covariance inverse enters the same Fisher contraction.
        expected = derivatives.T @ (symmetric @ derivatives)
        expected = 0.5 * (expected + expected.T)
        np.testing.assert_array_equal(
            fisher.fisher_from_derivatives(derivatives, values),
            expected,
        )
        np.testing.assert_array_equal(
            fisher.fisher_matrix(
                derivatives=derivatives,
                names=["a", "b"],
                precision=values,
            ),
            expected,
        )

    with pytest.raises(ValueError, match="asymmetric.*invert_symmetric_positive"):
        fisher.symmetric_matrix(precision, name="Covariance")
    with pytest.raises(ValueError, match="asymmetric"):
        fisher.fisher_matrix(
            derivatives=derivatives,
            names=["a", "b"],
            covariance=precision,
        )
    with pytest.raises(ValueError, match="asymmetric"):
        fisher.resolved_fisher(precision, names=["a", "b", "c"])
    with pytest.raises(ValueError, match="asymmetric"):
        fisher.invert_symmetric_positive(precision)

    np.testing.assert_array_equal(
        fisher.symmetric_matrix(precision, name="Precision", tolerance=1.e-6),
        symmetric,
    )
    # The relaxed limit must still reject a materially misordered triangle.
    bad = precision.copy()
    bad[0, 1] += 0.1
    with pytest.raises(ValueError, match="asymmetric"):
        fisher.fisher_from_derivatives(derivatives, bad)


@pytest.mark.parametrize(
    "tolerance",
    [
        True,
        np.bool_(False),
        "0.01",
        1j,
        np.timedelta64(1, "s"),
        [],
        -1.,
        np.nan,
        np.inf,
        -np.inf,
        10**400,
    ],
)
def test_invalid_symmetry_tolerance(tolerance):
    """Reject invalid controls even for an exactly symmetric input."""
    with pytest.raises(ValueError, match="tolerance"):
        fisher.symmetric_matrix(np.eye(2), name="Matrix", tolerance=tolerance)


def test_zero_explicit_tolerance():
    """A zero tolerance requires exact symmetry, while None keeps the default."""
    matrix = np.array([[1., np.finfo(float).eps], [0., 1.]])
    fisher.symmetric_matrix(matrix, name="Matrix")
    with pytest.raises(ValueError, match="asymmetric"):
        fisher.symmetric_matrix(matrix, name="Matrix", tolerance=0.0)
    np.testing.assert_array_equal(
        fisher.symmetric_matrix(np.eye(2), name="Matrix", tolerance=0),
        np.eye(2),
    )
    # With unit diagonals, the scaled difference is the off-diagonal entry.
    epsilon = np.finfo(float).eps
    threshold = np.eye(2)
    threshold[0, 1] = 64 * epsilon
    fisher.symmetric_matrix(threshold, name="Matrix")
    threshold[0, 1] = 65 * epsilon
    with pytest.raises(ValueError, match="asymmetric"):
        fisher.symmetric_matrix(threshold, name="Matrix")


def test_legacy_fisher_and_information_accept_roundoff(precision_inputs):
    """Check each precision path against explicit symmetrization."""
    derivatives, precision, symmetric = precision_inputs

    def derivative(index, **options):
        """Use the fixed derivative columns without a model evaluation."""
        return derivatives[:, index]

    legacy = fisher.get_Fisher(
        ddv=derivative,
        CV=np.ones(2),
        invcov=precision,
    )
    np.testing.assert_array_equal(
        legacy,
        fisher.fisher_from_derivatives(derivatives, symmetric),
    )
    actual = fisher.compare_information(
        derivatives=derivatives,
        names=np.array(["a", "b"]),
        kind=["xip", "xim", "map3"],
        precision=precision,
    )
    expected = fisher.compare_information(
        derivatives=derivatives,
        names=["a", "b"],
        kind=["xip", "xim", "map3"],
        precision=symmetric,
    )
    for key, value in expected.items():
        np.testing.assert_array_equal(actual[key], value)


def test_stencil_noise_uses_the_symmetric_precision():
    """An accepted roundoff-scale asymmetry can make a null contraction negative."""
    epsilon = np.finfo(float).eps
    precision = np.array([
        [1., 1. + epsilon],
        [1. - epsilon / 2., 1.],
    ])
    fourth = np.array([1., -1.])
    symmetric = np.ones((2, 2))
    assert float(fourth @ (precision @ fourth)) < 0.0
    np.testing.assert_array_equal(
        fisher.symmetric_matrix(precision, name="Precision"),
        symmetric,
    )

    def dv(param, AccuracyBoost):
        """Give the fourth difference precisely the null vector."""
        if 2.0 == param[0]:
            return fourth.copy()
        return np.zeros_like(fourth)

    result = fisher.get_stencil_noise(
        dv=dv,
        CV=[0.0],
        h=1.0,
        invcov=precision,
    )
    assert result["sigma"] == 0.0
    assert result["a"] == 0.0
    exact = fisher.get_stencil_noise(dv=dv, CV=[0.0], h=1.0, invcov=symmetric)
    np.testing.assert_array_equal(result["ddv"], exact["ddv"])

    relaxed = precision.copy()
    relaxed[0, 1] += 1.e-9
    sym_relaxed = 0.5 * (relaxed + relaxed.T)
    # For an accepted, approximately symmetric positive definite precision,
    # use a non-null fourth difference and compare to its symmetric part.
    relaxed += np.eye(2)
    sym_relaxed += np.eye(2)
    noise = fisher.get_stencil_noise(dv=dv, CV=[0.0], h=1.0, invcov=relaxed)
    expected = fisher.get_stencil_noise(dv=dv, CV=[0.0], h=1.0, invcov=sym_relaxed)
    for key, value in expected.items():
        np.testing.assert_array_equal(noise[key], value)


def test_named_fisher_helpers_accept_numpy_names_and_iterators():
    """Each named helper matches the same parameter order for arrays and iterators."""
    names = np.array(["a", "b"])
    pair = np.array(["b", "a"])
    derivatives = np.array([
        [1., 0.],
        [0., 2.],
        [1., 1.],
    ])
    expected = fisher.fisher_matrix(
        derivatives,
        names=["a", "b"],
        covariance=np.eye(3),
        priors={"b": 0.5},
    )
    actual = fisher.fisher_matrix(
        derivatives,
        names=names,
        covariance=np.eye(3),
        priors={"b": 0.5},
    )
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(fisher.resolved_fisher(actual, names)[0], expected)
    np.testing.assert_array_equal(
        fisher.parameter_covariance(actual, names),
        fisher.parameter_covariance(expected, ["a", "b"]),
    )
    assert fisher.figure_of_merit(actual, names, pair) == fisher.figure_of_merit(
        expected,
        ["a", "b"],
        ["b", "a"],
    )
    assert fisher.marginalized_sigma(actual, names, pair) == fisher.marginalized_sigma(
        expected, ["a", "b"], ["b", "a"],
    )
    assert set(fisher.marginalized_sigma(actual, iter(names), iter(pair))) == {"a", "b"}

    shifts = (np.array([2., 1.]), pair)
    assert fisher.fisher_bias(actual, names, shifts) == fisher.fisher_bias(
        expected,
        ["a", "b"],
        (shifts[0], ["b", "a"]),
    )
    matrix, combined_names = fisher.combine(
        (np.diag([1., 2.]), iter(names)),
        (np.diag([3., 4.]), np.array(["b", "c"])),
    )
    np.testing.assert_array_equal(matrix, np.diag([1., 5., 4.]))
    assert combined_names == ["a", "b", "c"]
    assert type(combined_names[-1]) is str


    first = fisher.compare_information(
        derivatives,
        names=iter(names),
        kind=["xip", "xim", "map3"],
        covariance=np.eye(3),
    )
    second = fisher.compare_information(
        derivatives,
        names=["a", "b"],
        kind=["xip", "xim", "map3"],
        covariance=np.eye(3),
    )
    for key, value in second.items():
        np.testing.assert_array_equal(first[key], value)
    arrays, statuses = fisher.marginalized_errors(first, iter(names))
    assert statuses == {"two_point": "resolved", "joint": "resolved"}
    assert "sigma_joint" in arrays

    def predict(point):
        """Expose each parameter at its own column."""
        return np.array([point["a"], point["b"]])

    evaluate = fisher.make_offset_predictor(
        predict=predict,
        reference={"a": 1., "b": 2.},
        names=names,
    )
    np.testing.assert_array_equal(evaluate([0.5, -0.5]), [1.5, 1.5])


def test_fisher_bias_names_unknown_block_parameter():
    with pytest.raises(ValueError, match="missing") as error:
        fisher.fisher_bias(
            np.eye(2), ["a", "b"], (np.array([1.]), ["missing"]),
        )
    assert "a" in str(error.value) and "b" in str(error.value)


def test_truncated_draw_errors_use_both_callers(monkeypatch):
    class OutsideRng:
        def multivariate_normal(self, mean, covariance, size):
            return np.zeros((size, len(mean)))

    request = dict(
        rng=OutsideRng(), fisher=np.eye(1), indices=np.array([0]),
        mean=np.array([0.]), boxes={0: (1., 2.)},
        wanted=1, max_batches=0,
    )
    with pytest.raises(ValueError, match="accepted only") as error:
        fisher._draws_inside_boxes(**request)
    assert "plot_Fisher" not in str(error.value)

    monkeypatch.setattr(np.linalg, "slogdet", lambda matrix: (-1., 0.))
    with pytest.raises(ValueError, match="tilt covariance") as error:
        fisher._draws_inside_boxes(**request)
    assert "plot_Fisher" not in str(error.value)


@pytest.mark.parametrize(
    "names",
    ["ab", b"ab", {"a", "b"}, frozenset(("a", "b")), np.array("ab"),
     np.array([["a", "b"]]), 42],
)
def test_invalid_parameter_name_sequences(names):
    """Names must be ordered and a single name array must be one-dimensional."""
    with pytest.raises(ValueError, match="names"):
        fisher.fisher_matrix(np.eye(2), names=names, covariance=np.eye(2))
    with pytest.raises(ValueError, match="names"):
        fisher.figure_of_merit(np.eye(2), names, ["a", "b"])
    with pytest.raises(ValueError, match="names"):
        fisher.marginalized_sigma(np.eye(2), names, ["a"])


def test_invalid_pair_and_keep_names():
    """Selection arguments obey the same ordered-name contract."""
    for labels in ({"a", "b"}, np.array([["a", "b"]]), "ab"):
        with pytest.raises(ValueError, match="pair"):
            fisher.figure_of_merit(np.eye(2), ["a", "b"], labels)
        with pytest.raises(ValueError, match="keep"):
            fisher.marginalized_sigma(np.eye(2), ["a", "b"], labels)


def test_forecast_panels_shared_and_per_matrix_names():
    """Both name dispatch modes preserve each matrix's row order."""
    names = np.array(["a", "b"])
    fiducial = {"a": 0., "b": 0.}
    ranges = {"a": (-2., 2.), "b": (-2., 2.)}
    first = np.diag([1., 2.])
    second = np.diag([2., 1.])
    for labels in (
        np.array([["a", "b"], ["b", "a"]]),
        [np.array(["a", "b"]), np.array(["b", "a"])],
    ):
        covariances, center, _ = fisher._forecast_panels(
            F=[first, second],
            names=labels,
            fiducial=fiducial,
            shown=names,
            ranges=ranges,
            chain_names=None,
        )
        np.testing.assert_array_equal(covariances[0], covariances[1])
        np.testing.assert_array_equal(center, [0., 0.])
    for labels in (names, iter(names)):
        covariances, _, _ = fisher._forecast_panels(
            [first, first], labels, fiducial, names, ranges, None,
        )
        np.testing.assert_array_equal(covariances[0], covariances[1])
    for labels in ("ab", {"a", "b"}, np.array("a"), np.ones((2, 2, 2))):
        with pytest.raises(ValueError, match="names"):
            fisher._forecast_panels(
                [first, second], labels, fiducial, names, ranges, None,
            )


@pytest.mark.parametrize("per_matrix", [False, True])
def test_prior_walls_warn_only_for_skipped_walls(per_matrix):
    """Validate all walls before drawing or warning about their dimensions."""
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = np.array(["a", "b", "c"])
    params = np.array([["a", "b", "c"], ["c", "b", "a"]])
    fiducial = dict(a=0., b=0., c=0.)
    ranges = {name: (-2., 2.) for name in names}
    walls = [
        ({"a": 1.}, -0.5, None),
        ({"a": 1., "b": 1.}, None, 0.5),
        ({"a": 1., "b": 1., "c": 1.}, None, 1.),
    ]
    request = dict(fiducial=fiducial, ranges=ranges)
    if per_matrix:
        request.update(F=[np.eye(3), np.eye(3)], names=params, params=names)
    else:
        request.update(F=np.eye(3), names=list(names), params=list(names))
    with pytest.warns(UserWarning, match="Skipped wall") as record:
        fig, axes = fisher.plot_Fisher_prior_walls(**request, walls=walls)
    try:
        skipped = [entry for entry in record if "Skipped wall" in str(entry.message)]
        assert len(skipped) == 2
        assert all("boxes" in str(entry.message) for entry in skipped)
        assert axes.shape == (3, 3)
    finally:
        plt.close(fig)

    before = plt.get_fignums()
    invalid = [walls[0], ({"missing": 1.}, 0., None)]
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="not shown"):
            fisher.plot_Fisher_prior_walls(**request, walls=invalid)
    assert not [entry for entry in record if "Skipped wall" in str(entry.message)]
    assert plt.get_fignums() == before


def test_other_fisher_plots_accept_numpy_names():
    """The amplitude-cut and getdist helpers accept ordered array labels."""
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = np.array(["a", "b"])
    fig, axes = fisher.plot_Fisher_amplitude_cut(
        F=np.eye(2),
        names=names,
        fiducial={"a": 1., "b": 1.},
        amplitude="a",
        biases=iter(names[1:]),
        boxes={"a": (0.1, 2.), "b": (0.1, 2.)},
    )
    try:
        assert axes.shape == (2, 2)
    finally:
        plt.close(fig)

    pytest.importorskip("getdist")
    plotter = fisher.plot_Fisher(np.eye(2), [0., 0.], names=names)
    try:
        assert plotter.fig is not None
    finally:
        plt.close(plotter.fig)


def test_nested_numeric_cache_keys_and_original_result(tmp_path):
    """Numeric result keys convert recursively without changing inputs."""
    big = 10**400
    step = np.float32(0.02)
    table = np.array([1., 2.])
    label = np.str_("unchanged")
    result = {
        np.int64(7): {
            step: {"leaf": table},
            np.float64(0.5): 3,
        },
        big: {},
        label: 4,
    }
    key_before = list(result)
    nested_before = list(result[np.int64(7)])
    settings = {"tier": "final"}
    request = dict(name="numeric", settings=settings, folder=tmp_path)
    calls = []

    def build():
        """Return the same nested dictionary on a single computation."""
        calls.append(1)
        return result

    first = caches.read_or_build(build=build, **request)
    second = caches.read_or_build(build=build, **request)
    assert calls == [1]
    assert list(result) == key_before
    assert type(list(result)[-1]) is np.str_
    assert list(result[np.int64(7)]) == nested_before
    assert result[np.int64(7)][step]["leaf"] is table
    assert list(first) == ["7", str(big), "unchanged"]
    assert set(first["7"]) == {"0.02", "0.5"}
    np.testing.assert_array_equal(first["7"]["0.02"]["leaf"], table)
    np.testing.assert_array_equal(second["7"]["0.02"]["leaf"], table)
    assert first[str(big)] == {}
    assert first["7"]["0.5"] == 3


@pytest.mark.parametrize(
    "key",
    [True, np.bool_(False), np.nan, np.inf, -np.inf, np.float32(np.nan),
     np.timedelta64(3, "s"), 1j, (1, 2)],
)
def test_invalid_numeric_cache_keys(tmp_path, key):
    """Invalid key types and nonfinite values never publish a cache."""
    with pytest.raises(ValueError, match="cache result key"):
        caches.write_fisher_cache(
            result={"nested": {key: 1}},
            name="invalid",
            settings={},
            folder=tmp_path,
        )
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "nested",
    [{1: np.ones(2), "1": 2}, {0.02: 3, np.float32(0.02): 4}],
)
def test_cache_conversion_collisions_preserve_previous_result(tmp_path, nested):
    """Two names with identical converted text cannot replace a valid archive."""
    assert len(nested) == 2
    request = dict(name="existing", settings={}, folder=tmp_path)
    path = Path(caches.write_fisher_cache(result={"good": np.arange(3)}, **request))
    previous = path.read_bytes()
    with pytest.raises(ValueError, match="both become"):
        caches.write_fisher_cache(
            result={"nested": {"levels": nested}},
            overwrite=True,
            **request,
        )
    assert path.read_bytes() == previous
    assert len(nested) == 2
    assert not list(tmp_path.glob("*.partial"))


@pytest.mark.parametrize("mask, expected", [(0o022, 0o644), (0o027, 0o640)])
def test_fisher_cache_respects_process_umask(tmp_path, mask, expected):
    """Both publication routes keep the permissions of the staging file."""
    script = """
import os
from pathlib import Path
import stat
import sys
import numpy as np
from cosmolike_notebook_utils import caches

folder = Path(sys.argv[1])
os.umask(int(sys.argv[2], 8))
for overwrite in (False, True):
    matrix = np.eye(2) * (2 if overwrite else 1)
    path = Path(caches.write_fisher_cache(
        result={"matrix": matrix}, name="permissions", settings={},
        folder=folder, overwrite=overwrite,
    ))
    assert stat.S_IMODE(path.stat().st_mode) == int(sys.argv[3], 8)
    with np.load(path, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["matrix"], matrix)
assert not list(folder.glob("*.partial"))
"""
    root = Path(__file__).resolve().parents[2]
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join((str(root), env.get("PYTHONPATH", "")))
    run_worker(
        [sys.executable, "-c", script, str(tmp_path), oct(mask), oct(expected)],
        env=env, check=True, timeout=60,
    )


def test_numeric_settings_stay_invalid(tmp_path):
    """Result normalization must not alter the strict settings-key contract."""
    for key in (1, np.int64(2), True, 0.02):
        with pytest.raises(ValueError, match="setting key"):
            caches.write_fisher_cache(
                result={1: np.arange(2)},
                name="invalid_settings",
                settings={"steps": {key: 0.1}},
                folder=tmp_path,
            )
    assert not list(tmp_path.iterdir())
