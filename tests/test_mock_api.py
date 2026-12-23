"""Public synthetic-survey mock API regression tests."""

import ast
import inspect
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

import cosmolike_core as cl
from cosmolike_notebook_utils import mock


def test_explicit_probe_signatures_and_positional_slots():
    assert mock.surveys() == ("lssty1", "romanreal", "romanfourier")
    assert tuple(inspect.signature(mock.xi).parameters)[:3] == (
        "ntheta", "theta_min_arcmin", "theta_max_arcmin")
    assert tuple(inspect.signature(mock.C_gg_tomo).parameters)[:2] == ("ell", "limber")
    assert inspect.signature(mock.xi).parameters["survey"].kind == inspect.Parameter.KEYWORD_ONLY
    with pytest.raises(TypeError):
        mock.xi(26, 2.5, 900., wrong_parameter=1)
    with pytest.raises(TypeError):
        mock.w_theta(A1=[1, 0])
    with pytest.raises(TypeError):
        mock.xi(galaxy_bias_b1=[1])
    signature = inspect.signature(mock.datavector)
    assert signature.parameters["survey"].kind == inspect.Parameter.POSITIONAL_OR_KEYWORD
    assert signature.parameters["survey"].default == "lssty1"
    assert all(parameter.kind == inspect.Parameter.KEYWORD_ONLY
               for name, parameter in signature.parameters.items() if name != "survey")
    assert len(signature.parameters) == 26
    assert not {"ntheta", "theta_min_arcmin", "theta_max_arcmin", "ell", "limber"} & set(signature.parameters)
    for name in ("covariance", "fisher"):
        assert inspect.signature(getattr(mock, name)).parameters["survey"].kind == inspect.Parameter.KEYWORD_ONLY


@pytest.mark.parametrize("call, error", [
    (lambda: mock.xi(survey="bad"), "survey"),
    (lambda: mock.xi(settings="bad"), "settings"),
    (lambda: mock.xi(theory="bad"), "theory"),
    (lambda: mock.xi(ntheta=0), "ntheta"),
    (lambda: mock.xi(theta_min_arcmin=0.), "theta_min_arcmin"),
    (lambda: mock.xi(As_1e9=2.1e-9), "1e-9"),
    (lambda: mock.xi(theta_max_arcmin=12000.), "theta_max_arcmin"),
    (lambda: mock.xi(survey="romanfourier"), "romanfourier"),
    (lambda: mock.xi(omegam=0.04, omegab=0.04), "positive cold matter"),
    (lambda: mock.xi(non_linear_emul=2.0), "non_linear_emul"),
    (lambda: mock.xi(baryon_sims="missing-1"), "baryon_sims"),
    (lambda: mock.xi(threads=True), "threads"),
    (lambda: mock.C_gg_tomo(ell=[30.], limber=2), "limber"),
    (lambda: mock.C_gg_tomo(ell=[0.]), "ell"),
    (lambda: mock.xi(BTA=True), "BTA"),
    (lambda: mock.xi(M=[0.]), "M"),
    (lambda: mock.w_theta(galaxy_bias_bk=[1., 0., 0., 0., 0.]), "requires nonzero galaxy_bias_b2"),
    (lambda: mock.w_theta(galaxy_bias_b3nl=[1., 0., 0., 0., 0.]), "requires nonzero galaxy_bias_b2"),
])
def test_validation_keeps_native_model(call, error):
    cl.initialize(n_threads=1)
    cl.raw.init_nonlimber_zmax(5.5)
    before = cl.raw.get_nonlimber_zmax()
    with pytest.raises(ValueError, match=error):
        call()
    assert cl.raw.get_nonlimber_zmax() == before


def test_emulator_dispatch_slot_preserves_native_model():
    cl.initialize(n_threads=1)
    cl.raw.init_nonlimber_zmax(5.5)
    with pytest.raises(ValueError, match="mnu"):
        mock.xi(theory="emulator", mnu=0.)
    assert cl.raw.get_nonlimber_zmax() == 5.5


def test_rejected_camb_cosmology_preserves_native_model_and_threads():
    from camb.baseconfig import CAMBError

    cl.initialize(n_threads=1)
    cl.raw.init_nonlimber_zmax(5.5)
    threads = cl.raw.threepcf.get_omp_threads()
    with pytest.raises(CAMBError):
        mock.xi(w=0.2, threads=2)
    assert cl.raw.get_nonlimber_zmax() == 5.5
    assert cl.raw.threepcf.get_omp_threads() == threads


def test_upper_theta_boundary_is_valid():
    edges = mock._binning(2, 2.5, 10800.0, (26, 2.5, 900.0))
    assert edges[-1] == 10800.0


@pytest.mark.parametrize("survey", mock.surveys())
def test_nz_is_extension_free_and_returns_independent_copies(survey, monkeypatch):
    from cosmolike_notebook_utils import _synthetic_optical as opt

    sample, _, _ = opt.inputs(survey)
    cl.initialize(n_threads=1)
    cl.raw.init_nonlimber_zmax(5.5)
    threads = cl.raw.threepcf.get_omp_threads()
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, "cosmolike_core", None)
        z, lens, sources = mock.nz(survey)
    np.testing.assert_array_equal(z, sample["lens"][:, 0])
    np.testing.assert_array_equal(lens, sample["lens"])
    np.testing.assert_array_equal(sources, sample["sources"])
    assert z.flags.writeable and lens.flags.writeable and sources.flags.writeable
    assert lens is not sources
    original = sources[0, 1]
    lens[0, 1] = original + 1
    assert sources[0, 1] == original
    assert cl.raw.get_nonlimber_zmax() == 5.5
    assert cl.raw.threepcf.get_omp_threads() == threads


def test_nz_refuses_unknown_survey_without_core(monkeypatch):
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, "cosmolike_core", None)
        with pytest.raises(ValueError, match="survey"):
            mock.nz("unknown")


@pytest.mark.parametrize("value", [True, np.bool_(False), np.timedelta64(1, "s"),
                                    "0.3", 0, np.inf, 10**400])
def test_pure_analytic_nz_rejects_invalid_factors_without_core(value, monkeypatch):
    from cosmolike_notebook_utils._analytic_nz import smail_tomographic_nz

    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, "cosmolike_core", None)
        with pytest.raises(ValueError, match="z0"):
            smail_tomographic_nz([0., .4, .8, 1.], value, .8, .1,
                                 bin_edges=[0., 1.])


def test_mean_settings_rejects_timedelta_real_bound():
    from dataclasses import replace
    from cosmolike_notebook_utils import _synthetic_optical as opt

    settings = opt.resolve_settings("mcmc")
    with pytest.raises(ValueError, match="accuracy_boost"):
        replace(settings, accuracy_boost=np.timedelta64(1, "s"))


def test_direct_calibration_and_positional_call():
    theta, plus, minus = mock.xi(3, 2.5, 30., M=np.zeros(5), threads=1)
    assert theta.shape == (3,)
    assert plus.shape[0] == minus.shape[0] == 3
    n_source = plus.shape[1]
    m = np.full(n_source, 0.02)
    _, calibrated, _ = mock.xi(3, 2.5, 30., M=m, threads=1)
    np.testing.assert_array_equal(calibrated, plus * 1.02**2)


def test_nla_zero_vectors_and_scalar_bta():
    _, base, _ = mock.xi(ntheta=3, theta_max_arcmin=30., threads=1)
    _, zero, _ = mock.xi(ntheta=3, theta_max_arcmin=30., A2=[0, 0], BTA=[0], threads=1)
    np.testing.assert_array_equal(base, zero)
    _, tatt, _ = mock.xi(ntheta=3, theta_max_arcmin=30., BTA=0.8, threads=1)
    assert tatt.shape == base.shape
    assert np.any(tatt != base)


def test_b3nl_switch_changes_clustering():
    from cosmolike_notebook_utils import _synthetic_optical as opt
    survey, _, _ = opt.inputs("lssty1")
    b2 = np.full(len(survey["bias"]), 0.5)
    b3 = np.full(len(b2), 1.0)
    _, baseline = mock.w_theta(ntheta=3, theta_max_arcmin=30.,
                               galaxy_bias_b2=b2, threads=1)
    _, changed = mock.w_theta(ntheta=3, theta_max_arcmin=30.,
                              galaxy_bias_b2=b2, galaxy_bias_b3nl=b3, threads=1)
    assert np.any(changed != baseline)


def test_state_reset_repeatability_and_builtin_baryons():
    from cosmolike_notebook_utils import _synthetic_optical as opt
    survey, _, _ = opt.inputs("lssty1")
    b1 = survey["bias"]
    kwargs = dict(ntheta=3, theta_max_arcmin=30., threads=1)
    _, a = mock.w_theta(**kwargs)
    _, b = mock.w_theta(**kwargs, galaxy_bias_b1=b1 * 1.01)
    _, again = mock.w_theta(**kwargs)
    assert np.any(a != b)
    np.testing.assert_array_equal(a, again)
    _, xi, _ = mock.xi(**kwargs)
    _, baryons, _ = mock.xi(**kwargs, baryon_sims="TNG100-1")
    _, reset, _ = mock.xi(**kwargs)
    assert np.any(baryons != xi)
    np.testing.assert_array_equal(xi, reset)


def test_fourier_defaults_and_limber():
    gs = mock.C_gs_tomo(survey="romanfourier", threads=1)
    assert cl.raw.get_binning_fourier_space().shape == (15,)
    assert gs.shape[0] == 15
    gg = mock.C_gg_tomo(limber=True, survey="romanfourier", threads=1)
    assert gg.shape[0] == 15
    with pytest.raises(ValueError, match="ell"):
        mock.C_gg_tomo()


def test_tatt_shear_spectra_are_exactly_symmetric():
    ee, bb = mock.C_ss_tomo_limber(
        survey="romanfourier", A2=[0.8, 0.0], BTA=[0.3], threads=1,
    )
    i, j = np.triu_indices(ee.shape[1], k=1)
    assert np.any(bb[:, i, j] != 0)
    np.testing.assert_array_equal(ee[:, j, i], ee[:, i, j])
    np.testing.assert_array_equal(bb[:, j, i], bb[:, i, j])


@pytest.mark.parametrize("survey, length", [
    ("lssty1", 1560), ("romanreal", 2115), ("romanfourier", 1485),
])
def test_datavector_matches_forecast_signal_bitwise(survey, length):
    from cosmolike_notebook_utils import _synthetic_optical as opt

    sample, excluded, edges = opt.inputs(survey)
    signal, _, _ = opt.prediction(1, sample, excluded, edges, settings="mcmc")
    expected = signal.ravel()
    assert expected.shape == (length,)
    actual = mock.datavector(survey, threads=1)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(
        actual, mock.covariance(survey=survey, threads=1)["signal"],
    )


def test_datavector_parameter_variation():
    baseline = mock.datavector(threads=1)
    varied = mock.datavector(omegam=0.32, threads=1)
    assert varied.shape == baseline.shape
    assert np.any(varied != baseline)


def test_datavector_emulator_route():
    if not os.environ.get("COCOA_EMULATORS_DATA"):
        pytest.skip("Set COCOA_EMULATORS_DATA for the trained-network test")
    emulated = mock.datavector(omegam=0.32, theory="emulator", threads=1)
    assert emulated.shape == (1560,)
    assert np.all(np.isfinite(emulated))


def test_base_package_imports_without_plot_extra():
    code = """\
import sys
sys.modules["matplotlib"] = None
import cosmolike_core
from cosmolike_notebook_utils import mock
assert len(mock.nz()) == 3
"""
    subprocess.run([sys.executable, "-B", "-c", code], check=True)


def test_isolated_core_import_in_subprocess():
    code = """\
import sys
sys.modules['cosmolike_core'] = None
from cosmolike_notebook_utils import mock
try:
    mock.xi()
except ImportError as exc:
    assert 'cosmolike_<project>_notebook_wrappers' in str(exc)
else:
    raise AssertionError('Expected standalone core guidance')
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("survey", ["lssty1", "romanreal"])
def test_real_prediction_matches_long_example(survey):
    from cosmolike_notebook_utils import _synthetic_optical as opt
    sample, excluded, edges = opt.inputs(survey)
    signal, scale, _ = opt.prediction(1, sample, excluded, edges, settings="mcmc")
    n_lens = sample["lens"].shape[1] - 1
    n_source = sample["sources"].shape[1] - 1
    n_pairs = n_source * (n_source + 1) // 2
    i, j = np.triu_indices(n_source)
    theta, plus, minus = mock.xi(survey=survey, threads=1)
    np.testing.assert_allclose(theta, scale, rtol=1e-14)
    np.testing.assert_array_equal(plus[:, i, j].T, signal[:n_pairs])
    np.testing.assert_array_equal(minus[:, i, j].T, signal[n_pairs:2*n_pairs])
    theta, gs = mock.gamma_t(survey=survey, threads=1)
    lens, source = np.asarray(cl.raw.gs_bins(), dtype=int).T
    np.testing.assert_array_equal(gs[:, lens, source].T,
                                  signal[2*n_pairs:2*n_pairs+len(lens)])
    theta, gg = mock.w_theta(survey=survey, threads=1)
    np.testing.assert_array_equal(gg[:, np.arange(n_lens), np.arange(n_lens)].T,
                                  signal[-n_lens:])


def test_fourier_prediction_matches_long_example():
    from cosmolike_notebook_utils import _synthetic_optical as opt
    sample, excluded, edges = opt.inputs("romanfourier")
    signal, scale, _ = opt.prediction(1, sample, excluded, edges, settings="mcmc")
    n_lens = sample["lens"].shape[1] - 1
    n_source = sample["sources"].shape[1] - 1
    n_pairs = n_source * (n_source + 1) // 2
    i, j = np.triu_indices(n_source)
    ee, bb = mock.C_ss_tomo_limber(survey="romanfourier", threads=1)
    np.testing.assert_array_equal(ee[:, i, j].T, signal[:n_pairs])
    gs = mock.C_gs_tomo(survey="romanfourier", threads=1)
    lens, source = np.asarray(cl.raw.gs_bins(), dtype=int).T
    np.testing.assert_array_equal(gs[:, lens, source].T,
                                  signal[n_pairs:n_pairs+len(lens)])
    gg = mock.C_gg_tomo(survey="romanfourier", threads=1)
    np.testing.assert_array_equal(gg[:, np.arange(n_lens), np.arange(n_lens)].T,
                                  signal[-n_lens:])


def test_cocoa_physics_signature_coverage():
    root = Path(__file__).resolve().parents[4]
    wrapper = root / "projects/lsst_y1/interface/cosmolike_lsst_y1_notebook_wrappers.py"
    if not wrapper.exists():
        pytest.skip("Cocoa wrapper is not present beside the standalone repository")
    tree = ast.parse(wrapper.read_text())
    allowed = {"PM", "AccuracyBoost", "kmax", "k_per_logint", "CAMBAccuracyBoost",
               "CLAccuracyBoost", "CLIntegrationAccuracy"}
    for name in ("xi", "gamma_t", "w_theta", "C_ss_tomo_limber",
                 "C_gs_tomo_limber", "C_gg_tomo"):
        node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
        cocoa = {arg.arg for arg in node.args.args} - allowed
        public = set(inspect.signature(getattr(mock, name)).parameters)
        assert cocoa <= public, (name, cocoa - public)
