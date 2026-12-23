"""Check named native settings and validation before a model reset."""

from fractions import Fraction

import numpy as np
import pytest

import cosmolike_core as cl


@pytest.mark.parametrize("settings", ("mcmc", "post", "fisher"))
def test_initialize_installs_named_settings(settings):
    cl.initialize(1, settings=settings)
    assert cl.raw.get_nonlimber_zmax() == cl.accuracy_settings(settings).nonlimber_zmax
    cl.raw.init_fastpt_refinement(cl.accuracy_settings(settings).fastpt_refinement)


def test_initialize_accepts_overrides_and_a_small_multipole_limit():
    cl.initialize(
        1, settings="post", lmax=100, lmax_nonlimber=80,
        nonlimber_zmax=5.0, nonlimber_tolerance_gg=0.0,
        nonlimber_tolerance_gs=0.0, fastpt_refinement=1,
        integration_accuracy_cg=2.0, integration_accuracy_gk=2.0,
    )
    assert cl.raw.get_nonlimber_zmax() == 5.0
    with pytest.raises(ValueError, match="non-Limber cap"):
        cl.raw.init_lmax_nonlimber(101)
    with pytest.raises(ValueError, match="multipole limit"):
        cl.raw.init_ntable_lmax(79)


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
        with pytest.raises(ValueError, match="FAST-PT"):
            cl.raw.init_fastpt_refinement(refinement)
    cl.raw.init_fastpt_refinement(2)
    cl.raw.init_fastpt_refinement(1)
