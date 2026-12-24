"""Check named native settings and validation before a model reset."""

from fractions import Fraction

import numpy as np
import pytest

import cosmolike_core as cl


@pytest.mark.parametrize("settings, expected_ss", (
    ("mcmc", 0.0002), ("post", 0.0), ("fisher", 0.0),
))
def test_initialize_installs_named_settings(settings, expected_ss):
    cl.initialize(1, settings=settings)
    assert cl.raw.get_nonlimber_zmax() == cl.accuracy_settings(settings).nonlimber_zmax
    assert cl.accuracy_settings(settings).nonlimber_tolerance_ss == expected_ss
    assert cl.raw.get_nonlimber_tolerance_ss() == expected_ss
    assert cl.raw.get_adopt_limber_ss() == 0
    cl.raw.init_fastpt_refinement(cl.accuracy_settings(settings).fastpt_refinement)


def test_initialize_accepts_overrides_and_a_small_multipole_limit():
    cl.initialize(
        1, settings="post", lmax=100, lmax_nonlimber=80,
        nonlimber_zmax=5.0, nonlimber_tolerance_gg=0.0,
        nonlimber_tolerance_gs=0.0, nonlimber_tolerance_ss=0.0004,
        adopt_limber_ss=1,
        fastpt_refinement=1,
        integration_accuracy_cg=2.0, integration_accuracy_gk=2.0,
    )
    assert cl.raw.get_nonlimber_zmax() == 5.0
    assert cl.raw.get_nonlimber_tolerance_ss() == 0.0004 / 5
    assert cl.raw.get_adopt_limber_ss() == 1
    with pytest.raises(ValueError, match="init_lmax_nonlimber: invalid lmax = 101"):
        cl.raw.init_lmax_nonlimber(101)
    with pytest.raises(ValueError, match="init_ntable_lmax: lmax = 79 outside"):
        cl.raw.init_ntable_lmax(79)


def test_synthetic_mean_forwards_shear_controls():
    from dataclasses import replace
    from cosmolike_notebook_utils import _synthetic_optical as optical

    mean = optical.resolve_settings("mcmc")
    assert mean.adopt_limber_ss == 0
    assert mean.ss_tolerance == 0.0002
    selected = replace(mean, adopt_limber_ss=1, ss_tolerance=0.0004)
    optical.initialize_mean(1, selected)
    assert cl.raw.get_adopt_limber_ss() == 1
    assert cl.raw.get_nonlimber_tolerance_ss() == 0.0004
    for value in (-1, 2, True, 0.5):
        with pytest.raises(ValueError, match="adopt_limber_ss"):
            replace(mean, adopt_limber_ss=value)
    with pytest.raises(ValueError, match="ss_tolerance"):
        replace(mean, ss_tolerance=-0.1)


def test_explicit_none_keeps_native_fastpt_fraction_available():
    cl.initialize(1, internal_accuracyboost=None)
    cl.raw.init_fastpt_refinement(2)


@pytest.mark.parametrize("kwargs, error, match", (
    # The final grid has four nodes but its unrefined predecessor has two.
    ({"internal_accuracyboost": 0.0015, "fastpt_refinement": 2},
     ValueError, "FAST-PT"),
    ({"settings": "unknown"}, ValueError, "mcmc"),
    ({"settings": None}, TypeError, "settings"),
    ({"integration_accuracy_ms": 1}, TypeError, "integration_accuracy_ms"),
    ({"lmax": 31, "lmax_nonlimber": 32}, ValueError, "lmax"),
    ({"lmax": 100, "lmax_nonlimber": 101}, ValueError, "lmax_nonlimber"),
    ({"lmax": 2**31 - 1}, ValueError, "lmax"),
    ({"nonlimber_accuracyboost": 0.01}, ValueError, "nonlimber_accuracyboost"),
    ({"accuracy_boost": 1024, "nonlimber_accuracyboost": 2}, ValueError,
     "nonlimber_accuracyboost"),
    ({"nonlimber_zmax": 3.9}, ValueError, "nonlimber_zmax"),
    ({"nonlimber_zmax": 40.1}, ValueError, "nonlimber_zmax"),
    ({"nonlimber_tolerance_gg": -0.1}, ValueError, "nonlimber_tolerance_gg"),
    ({"nonlimber_tolerance_gs": float("nan")}, ValueError, "nonlimber_tolerance_gs"),
    ({"nonlimber_tolerance_ss": -0.1}, ValueError, "nonlimber_tolerance_ss"),
    ({"nonlimber_tolerance_ss": float("nan")}, ValueError, "nonlimber_tolerance_ss"),
    ({"nonlimber_tolerance_ss": float("inf")}, ValueError, "nonlimber_tolerance_ss"),
    ({"nonlimber_tolerance_ss": True}, ValueError, "nonlimber_tolerance_ss"),
    ({"adopt_limber_ss": -1}, ValueError, "adopt_limber_ss"),
    ({"adopt_limber_ss": 2}, ValueError, "adopt_limber_ss"),
    ({"adopt_limber_ss": True}, ValueError, "adopt_limber_ss"),
    ({"adopt_limber_ss": 0.5}, ValueError, "adopt_limber_ss"),
    ({"fastpt_refinement": 0}, ValueError, "fastpt_refinement"),
    ({"fastpt_refinement": 17}, ValueError, "fastpt_refinement"),
    ({"fastpt_refinement": 1.5}, ValueError, "fastpt_refinement"),
    ({"integration_accuracy_cc": 2**31 / 8192}, ValueError,
     "integration_accuracy_cc"),
    ({"internal_accuracyboost": Fraction(1, 10**400)}, ValueError,
     "internal_accuracyboost"),
    ({"n_threads": np.timedelta64(1, "s")}, ValueError, "n_threads"),
))
def test_invalid_settings_preserve_survey_and_threads(kwargs, error, match):
    cl.initialize(1)
    ell = np.array([30., 100., 350.])
    cl.raw.init_binning_fourier_ells(ell, 1500)
    with pytest.raises(error, match=match):
        cl.initialize(2, **kwargs) if "n_threads" not in kwargs else cl.initialize(**kwargs)
    assert cl.raw.threepcf.get_omp_threads() == 1
    np.testing.assert_array_equal(cl.raw.get_binning_fourier_space(), ell)


def test_native_fastpt_refinement_rejects_invalid_values():
    cl.initialize(1)
    for refinement in (0, 17):
        with pytest.raises(ValueError, match=f"init_fastpt_refinement: refinement = {refinement} "):
            cl.raw.init_fastpt_refinement(refinement)
    cl.raw.init_fastpt_refinement(2)
    cl.raw.init_fastpt_refinement(1)


@pytest.mark.parametrize("rejected_level", [0, 1])
def test_small_radial_grid_rejection_preserves_optical_sampling(rejected_level):
    from test_standalone_projection_ranges import cosmology_tables, optical_samples

    def evaluate(reject):
        optical_samples()
        raw = cl.raw
        raw.init_accuracy_boost(accuracy_boost=2.0, integration_accuracy=1)
        raw.init_nonlimber_accuracy_boost(nonlimber_boost=0.03125)
        if reject:
            with pytest.raises(ValueError, match="grid size"):
                raw.init_accuracy_boost(
                    accuracy_boost=1.0, integration_accuracy=rejected_level
                )
        raw.set_cosmology(**cosmology_tables())
        ee, _ = raw.C_ss_tomo_limber(l=[80.0, 120.0])
        return raw.get_shear_quadrature_nodes(), np.array(ee, copy=True)

    nodes, reference = evaluate(False)
    after_nodes, after = evaluate(True)
    assert after_nodes == nodes > 0
    np.testing.assert_array_equal(after, reference)


def test_raw_accuracy_boost_rejects_fastpt_grid_before_mutating_other_grids():
    raw = cl.raw
    raw.initial_setup()
    raw.init_fastpt_refinement(16)
    raw.init_nonlimber_tolerance_ss(0.1)
    tolerance = raw.get_nonlimber_tolerance_ss()

    with pytest.raises(ValueError, match="Invalid FAST-PT grid"):
        raw.init_accuracy_boost(accuracy_boost=1024)
    assert raw.get_nonlimber_tolerance_ss() == tolerance

    # A diagnostic grid replaces the visible fraction, but the next global
    # boost still uses the fraction captured by the preceding global boost.
    raw.initial_setup()
    raw.init_accuracy_boost(accuracy_boost=2)
    raw.init_cfastpt_diagnostic_grid(0.001, 16, 0)
    raw.init_nonlimber_tolerance_ss(0.1)
    tolerance = raw.get_nonlimber_tolerance_ss()

    with pytest.raises(ValueError, match="Invalid FAST-PT grid"):
        raw.init_accuracy_boost(accuracy_boost=1024)
    assert raw.get_nonlimber_tolerance_ss() == tolerance


def test_shear_controls_validate_read_back_and_reset():
    cl.initialize(1, settings="mcmc")
    assert cl.raw.get_adopt_limber_ss() == 0
    assert cl.raw.get_nonlimber_tolerance_ss() == 0.0002
    cl.raw.init_adopt_limber_ss(adopt_limber_ss=0)
    cl.raw.init_nonlimber_tolerance_ss(ss_tol=0.0)
    assert cl.raw.get_adopt_limber_ss() == 0
    assert cl.raw.get_nonlimber_tolerance_ss() == 0.0
    for flag in (-1, 2):
        with pytest.raises(ValueError, match=f"invalid adopt_limber_ss = {flag}"):
            cl.raw.init_adopt_limber_ss(adopt_limber_ss=flag)
        assert cl.raw.get_adopt_limber_ss() == 0
    for tolerance in (-0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="init_nonlimber_tolerance_ss: invalid ss_tol"):
            cl.raw.init_nonlimber_tolerance_ss(ss_tol=tolerance)
        assert cl.raw.get_nonlimber_tolerance_ss() == 0.0
    cl.raw.initial_setup()
    assert cl.raw.get_adopt_limber_ss() == 1
    assert cl.raw.get_nonlimber_tolerance_ss() == 0.0
    cl.initialize(1, settings="mcmc")
    assert cl.raw.get_nonlimber_tolerance_ss() == 0.0002
    assert cl.raw.get_adopt_limber_ss() == 0


def test_fisher_shear_tolerance_restored_after_exception():
    from cosmolike_notebook_utils.fisher import nonlimber_derivative_mode

    cl.initialize(1, settings="mcmc")
    raw = cl.raw
    with pytest.raises(ValueError, match="production_ss"):
        with nonlimber_derivative_mode(raw, 0.001, 0.0002):
            pytest.fail("The caller omitted a nonzero production tolerance")

    # Base tolerances must survive both a successful and a failed stencil.
    for fail in (False, True):
        try:
            with nonlimber_derivative_mode(
                raw, 0.001, 0.0002, production_ss=0.0002,
            ):
                assert raw.get_nonlimber_tolerance_ss() == 0.0
                if fail:
                    raise ArithmeticError("interrupted stencil")
        except ArithmeticError as error:
            assert fail and str(error) == "interrupted stencil"
        assert raw.get_nonlimber_tolerance_ss() == 0.0002
