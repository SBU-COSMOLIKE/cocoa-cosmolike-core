"""Run against an installed wheel outside the source tree.

Only the analytic samples shipped with the package are used. Exercise
both the Python boundary and the underlying numerical implementations.
"""
from importlib import import_module, metadata, util
from pathlib import Path
import os
import subprocess
import sys

import numpy as np
import pytest
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from scipy.integrate import trapezoid

import cosmolike_core as cl

raw = cl.raw
EXAMPLES = Path(__file__).resolve().parents[1] / "python" / "examples"


@pytest.fixture
def y1_fourier(monkeypatch):
    """Import the demonstration from the checkout and the library from the wheel."""
    monkeypatch.syspath_prepend(str(EXAMPLES))
    return import_module("lsst_y1_fourier_cl_and_fisher")


@pytest.fixture
def y1_3pcf(monkeypatch):
    """The three-point demonstration imports its Fourier sibling by name."""
    monkeypatch.syspath_prepend(str(EXAMPLES))
    return import_module("lsst_y1_cfastpt_and_3pcf")


@pytest.mark.parametrize("script", [
    "lsst_y1_fourier_cl_and_fisher.py",
    "lsst_y1_cfastpt_and_3pcf.py",
])
def test_example_script(
    tmp_path,  # working directory outside the checkout
    script,    # example to launch exactly as a user would
):
    """Check sibling imports without relying on the pytest process's search path."""
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.pop("ROOTDIR", None)
    result = subprocess.run(
        [
            sys.executable,
            str(EXAMPLES / script),
            "--help",
        ],
        env=env,
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "--threads" in result.stdout


def test_package_boundary():
    assert util.find_spec("cosmolike_core.examples") is None
    for name in ("IP", "DataVectorLayout", "compute_chi2", "covariance",
                 "compute_baryon_pcas", "production"):
        assert not hasattr(raw, name)
    assert not hasattr(raw.threepcf, "production")
    assert not any(name.startswith(("compute_data_vector", "init_data_", "compute_add_fpm"))
                   for name in dir(raw))
    assert callable(raw.threepcf.notebook.aperture_from_grid)
    assert callable(raw.covariance_gaussian_fourier)
    assert callable(raw.rept_spectra)


def test_supported_versions():
    # Read the built distribution. An edited source file alone cannot
    # establish which interpreters and libraries pip will accept.
    package = metadata.distribution("cosmolike-core")
    python = SpecifierSet(package.metadata["Requires-Python"])
    assert "3.10" in python and "3.12.1" in python
    assert "3.9" not in python and "3.13" not in python
    for spec in package.requires:
        requirement = Requirement(spec)
        assert any(rule.operator in ("<", "<=", "==") for rule in requirement.specifier)
        if requirement.name in ("numpy", "camb"):
            assert "2.0" not in requirement.specifier


@pytest.mark.parametrize("version", ["1.5", "1.5.0", "1.6.7", "1.6.7+local"])
def test_supported_camb_releases(version):
    """A local build of a supported release can provide the same tables."""
    cl._check_camb_version(version)


@pytest.mark.parametrize("version", [
    "1.4.9",
    "1.5.dev0",
    "1.5a1",
    "1.5b1",
    "1.5rc1",
    "1.5foo",
    "1.x",
    "2.0rc1",
    "2.0",
])
def test_unsupported_camb_versions(version):
    """Reject unsupported or malformed versions before requesting any tables."""
    with pytest.raises(RuntimeError, match=r"camb>=1[.]5,<2"):
        cl._check_camb_version(version)


@pytest.mark.parametrize("first", [True, False])
def test_independent_imports(tmp_path, first):
    # Keep the native NumPy allocation at module scope so its destructor runs
    # during interpreter shutdown. Check both native-library import orders.
    modules = ["numpy", "scipy", "h5py", "camb"]
    modules.insert(0 if first else len(modules), "cosmolike_core")
    script = "\n".join((
        "import " + ", ".join(modules),
        "cosmolike_core.initialize(1)",
        "rule = cosmolike_core.raw.covariance_integration_rule(64)",
        "assert isinstance(rule, numpy.ndarray)",
        "assert rule.shape == (2, 64)",
        "assert numpy.isfinite(rule).all()",
    ))
    env = {k: v for k, v in os.environ.items() if k not in ("ROOTDIR", "PYTHONPATH")}
    subprocess.run([sys.executable, "-I", "-c", script], env=env, cwd=tmp_path, check=True)


def test_installed_fastpt_plots_do_not_import_test_helpers(tmp_path):
    """Draw all three figures outside the checkout, without shared_test_units."""
    pytest.importorskip("matplotlib")
    script = """
import sys
import numpy as np
from matplotlib import pyplot as plt
from cosmolike_notebook_utils import plot_fastpt as plots

# The curves only need to exercise the axes, styles and residual panels.
k = np.geomspace(1.e-4, 20., 16)
power = {"k": k, "k_cutoff": 10.}
residuals = {}
for name in (*plots._IA_LABELS, *plots._BIAS_LABELS, "P_d2d2_subtracted"):
    power[name] = k**0.5
    residuals[name] = {"relative": k*0., "peak_normalized": k*0.}
table = dict(c=power, python=power, residuals=residuals,
             sigma4=dict(c=1., python=1., relative=0.))
comparison = dict(requested=dict(ia=table, bias=table, internal_boost=1.),
                  exact_internal=None, p13_kernels=None)
for plot, options, shape in (
    (plots.plot_ia_comparison, {}, (5, 2, 2)),
    (plots.plot_bias_comparison, {"subtract_sigma4": False}, (2, 3, 2)),
    (plots.plot_internal_boost_and_p13_kernels, {}, (2, 2)),
):
    figure, axes = plot(comparison, **options)
    assert axes.shape == shape
    plt.close(figure)
assert "shared_test_units" not in sys.modules
"""
    env = {key: value for key, value in os.environ.items()
           if key not in ("ROOTDIR", "PYTHONPATH")}
    env["MPLBACKEND"] = "Agg"
    subprocess.run(
        [sys.executable, "-I", "-c", script],
        env=env, cwd=tmp_path, check=True,
    )


def test_notebook_accuracy_forwards_internal_boost():
    """The native grid validator must see the notebook's FAST-PT fraction."""
    from cosmolike_notebook_utils import set_notebook_accuracy

    cl.initialize(1)
    # A positive fraction can still give fewer than three internal nodes.
    # Only the native grid check knows the output grid size. Dropping this
    # argument would silently install the default and accept the request.
    with pytest.raises(ValueError, match="Invalid internal FAST-PT resolution"):
        set_notebook_accuracy(
            raw, accuracy_boost=1., integration_accuracy=0,
            internal_accuracyboost=1.e-15,
        )
    set_notebook_accuracy(
        raw, accuracy_boost=1., integration_accuracy=0,
        internal_accuracyboost=1., integration_accuracy_ss=2.,
    )


def test_notebook_accuracy_rejects_unsupported_boost_before_setter():
    """DESI-like interfaces accept None and refuse a requested FAST-PT grid."""
    from cosmolike_notebook_utils import set_notebook_accuracy

    class Interface:
        def __init__(self):
            self.calls = []

        def init_accuracy_boost(self, *, accuracy_boost, integration_accuracy):
            self.calls.append((accuracy_boost, integration_accuracy))

    interface = Interface()
    with pytest.raises(TypeError, match="internal_accuracyboost"):
        set_notebook_accuracy(
            interface, accuracy_boost=1.0, integration_accuracy=0,
            internal_accuracyboost=1.0,
        )
    assert interface.calls == []
    set_notebook_accuracy(
        interface, accuracy_boost=1.0, integration_accuracy=0,
        internal_accuracyboost=None,
    )
    assert interface.calls == [(1.0, 0)]


def test_rejected_grid_preserves_the_survey_and_threads():
    """An invalid FFT grid must fail before resetting a notebook calculation."""
    cl.initialize(1)
    ell = [30., 100., 350.]
    raw.init_binning_fourier_ells(ell, 1500)
    from fractions import Fraction

    with pytest.raises(ValueError, match="integration_accuracy_ss"):
        cl.initialize(2, integration_accuracy_ss=Fraction(1, 10**400))
    for bad in (1.e-15, 1.e30):
        with pytest.raises(ValueError, match="FAST-PT"):
            cl.initialize(2, internal_accuracyboost=bad)
        assert raw.threepcf.get_omp_threads() == 1
        np.testing.assert_array_equal(raw.get_binning_fourier_space(), ell)
    for setting in ("n_threads", "integration_accuracy"):
        with pytest.raises(ValueError, match=setting):
            if setting == "n_threads":
                cl.initialize(np.timedelta64(1, "s"))
            else:
                cl.initialize(2, integration_accuracy=np.timedelta64(1, "s"))
        assert raw.threepcf.get_omp_threads() == 1
        np.testing.assert_array_equal(raw.get_binning_fourier_space(), ell)


@pytest.mark.parametrize("key", ["z_grid", "z0", "alpha", "sigma_z0", "bin_edges"])
def test_redshift_parameters_reject_boolean_and_text(key):
    """NumPy conversion must not turn a Boolean or text into a redshift."""
    inputs = dict(z_grid=[0., .4, .8, 1.], z0=.3, alpha=.8,
                  sigma_z0=.1, bin_edges=[0., 1.])
    for value in (False, np.bool_(True), "0.3", np.timedelta64(1, "s")):
        if key in ("z_grid", "bin_edges"):
            value = [value, .4, .8, 1.]
        with pytest.raises(ValueError, match=key):
            cl.analytic_nz.smail_tomographic_nz(**{**inputs, key: value})


def test_standalone_example_domains(
    y1_fourier,  # analytic LSST Y1 setup
    y1_3pcf,  # three-point example
):
    """Reject ambiguous dark energy, overflowing bands and massive neutrinos."""

    for value in (True, np.bool_(False), "0.0", np.inf,
                  np.timedelta64(1, "s"), 10**400):
        with pytest.raises(ValueError, match="wa"):
            cl.get_camb_cosmology(**{**y1_fourier.FIDUCIAL_COSMOLOGY, "wa": value})
    with pytest.raises(ValueError, match=r"w \+ wa"):
        cl.get_camb_cosmology(
            **{**y1_fourier.FIDUCIAL_COSMOLOGY, "w": 1.e308, "wa": 1.e308},
        )
    for name in ("w", "w0pwa"):
        for value in (None, np.timedelta64(1, "s"), 10**400):
            if "w0pwa" == name and value is None:
                continue
            with pytest.raises(ValueError, match=name):
                cl.get_camb_cosmology(**{**y1_fourier.FIDUCIAL_COSMOLOGY,
                                         name: value, "wa": 0.0})
    with pytest.raises(ValueError):
        y1_fourier.make_log_fourier_bands(ell_max=2**31 - 1)
    with pytest.raises(ValueError, match="at least one multipole"):
        y1_fourier.make_log_fourier_bands(2, 10, 10)
    for integers, unsigned in zip(y1_fourier.make_log_fourier_bands(2, 100, 4),
                                  y1_fourier.make_log_fourier_bands(2, 100, np.uint64(4)),
                                  strict=True):
        np.testing.assert_array_equal(integers, unsigned)
    for name in ("ell_min", "ell_max", "n_bands"):
        with pytest.raises(ValueError):
            y1_fourier.make_log_fourier_bands(**{name: np.timedelta64(4, "s")})
    with pytest.raises(ValueError, match="n_equal_bins"):
        cl.analytic_nz.smail_tomographic_nz(
            [0., .4, .8, 1.], z0=.3, alpha=.8, sigma_z0=.1,
            n_equal_bins=np.timedelta64(2, "s"),
        )
    with pytest.raises(ValueError, match="mnu"):
        y1_3pcf.make_threepcf_model(None, None, cosmology={"mnu": .06})
    with pytest.raises(ValueError, match="omegan2"):
        y1_3pcf.make_threepcf_model(None, {"omegan2": .001}, cosmology={})
    with pytest.raises(ValueError, match="mnu"):
        y1_3pcf.make_threepcf_model(None, None, cosmology={"mnu": False})
    with pytest.raises(ValueError, match="omegan2"):
        y1_3pcf.make_threepcf_model(None, {"omegan2": np.bool_(False)}, cosmology={})


def test_threepcf_model_uses_nonfiducial_cosmology(
    y1_fourier,  # analytic LSST Y1 setup
    y1_3pcf,  # three-point example
):
    """The owning model uses the matter fraction of its nonfiducial inputs."""

    cosmology = {**y1_fourier.FIDUCIAL_COSMOLOGY, "omegam": .29, "ns": .99}
    _, source_nz, camb_tables = y1_fourier.setup_lsst_y1_analytic(
        cosmology, n_threads=1,
    )
    model = y1_3pcf.make_threepcf_model(
        source_nz, camb_tables, n_threads=1, cosmology=cosmology,
    )
    triangles = np.array([[.1, .1, .1], [.5, .7, .8]])
    redshifts = np.array([.5, .5])
    bispectrum = model.matter_notebook(
        sides=triangles,
        redshifts=redshifts,
    )
    assert np.all(np.isfinite(bispectrum)) and np.all(bispectrum > 0)

    radial = model.radial()
    lens_distance = radial["chi"][20]
    source_z = source_nz[:, 0]
    source_density = source_nz[:, 1]
    chi = raw.chi(1.0 / (1.0 + source_z))
    source_distance = np.asarray(chi).ravel() * y1_3pcf.C_OVER_H0
    efficiency = np.where(
        source_distance > lens_distance,
        source_density * (1.0 - lens_distance / source_distance),
        0.0,
    )
    expected_lens = (
        1.5 * cosmology["omegam"] / y1_3pcf.C_OVER_H0**2
        * trapezoid(efficiency, source_z) / trapezoid(source_density, source_z)
    )
    np.testing.assert_allclose(radial["lens"][0, 20], expected_lens, rtol=1e-2)


def test_errors_leave_the_notebook_usable():
    cl.initialize(1)
    with pytest.raises(RuntimeError):
        raw.growfac(0.8)
    with pytest.raises(RuntimeError):
        raw.get_cfastpt_IA_table()
    with pytest.raises(ValueError):
        raw.init_accuracy_boost(internal_accuracyboost=1.e-15)
    with pytest.raises(ValueError):
        raw.init_cfastpt_diagnostic_grid(0.0, 1, 0)
    with pytest.raises(ValueError):
        raw.init_gg_cross_pairs([1, 1])
    with pytest.raises(ValueError):
        raw.set_distances([0, 1, 1, 3, 4], [0, 10, 20, 30, 40])
    with pytest.raises(ValueError):
        raw.set_distances(np.arange(5), [0, 10, np.nan, 30, 40])
    with pytest.raises(ValueError):
        raw.init_baryons_contamination("unknown")
    with pytest.raises(TypeError):
        cl.initialize(1, integration_accuracy_ms=1)
    raw.init_binning_fourier_ells([10., 80., 130.], 1000)
    np.testing.assert_array_equal(raw.get_binning_fourier_space(), [10., 80., 130.])


def test_covariance_refusal_then_success():
    with pytest.raises(ValueError, match="unsupported quadrature rule"):
        raw.covariance_integration_rule(100)
    rule = raw.covariance_integration_rule(64)
    assert rule.shape == (2, 64)
    assert np.isfinite(rule).all()


def test_covariance_checks_only_the_requested_fastpt_tables(y1_fourier):
    """The covariance switches determine which Python tables C will read."""
    y1_fourier.setup_lsst_y1_analytic(
        y1_fourier.FIDUCIAL_COSMOLOGY,
        n_threads=1,
        power_refinement=1,
    )
    args = dict(ell=[30., 100.], a_edges=[.22, .4, .5, .7, .8, .99],
                nquad=64, include_rsd=False)
    raw.init_IA(0, 3, 1)
    # NLA alone needs no Python IA table. Switching on the galaxy loops
    # requests the bias table even with the example's zero b2 amplitudes.
    nla = raw.covariance_spectra(**args, include_ia=True)["spectra"]
    with pytest.raises(RuntimeError, match="bias FAST-PT"):
        raw.covariance_spectra(**args, include_oneloop=True)
    np.testing.assert_array_equal(
        raw.covariance_spectra(**args, include_ia=True)["spectra"], nla,
    )
    # Changing the IA evolution law clears its amplitudes. Compare the
    # recovered spectra with the same IA-free calculation in each case.
    no_ia = raw.covariance_spectra(**args, include_ia=False)["spectra"]
    for evolution in (0, 3):
        raw.init_IA(1, evolution, 1)
        with pytest.raises(RuntimeError, match="IA FAST-PT"):
            raw.covariance_spectra(**args, include_ia=True)
        recovered = raw.covariance_spectra(**args, include_ia=False)
        assert recovered["b_spectra"] is None
        np.testing.assert_array_equal(recovered["spectra"], no_ia)


def test_covariance_rejects_unsupported_bias_and_incomplete_samples(y1_fourier):
    """Check the physical b3 at the sampled redshifts before entering C."""
    y1_fourier.setup_lsst_y1_analytic(
        y1_fourier.FIDUCIAL_COSMOLOGY,
        n_threads=1,
        power_refinement=1,
    )
    args = dict(ell=[30., 100.], a_edges=[.22, .4, .5, .7, .8, .99],
                nquad=64, include_rsd=False, include_ia=False, include_oneloop=True)
    zero = np.zeros(y1_fourier.NLENS)
    for b3, bk in ((zero + .1, zero), (zero, zero + .1)):
        raw.set_nuisance_bias(
            B1=zero + 1.,
            B2=zero + .1,
            B_MAG=zero,
            B3nl=b3,
            BK=bk,
        )
        with pytest.raises(ValueError, match="b3 = bK = 0"):
            raw.covariance_spectra(**args)

    # With b3 derived from b1, unit bias is allowed only if it remains
    # unity at every node. Switch on evolution without changing its pivot.
    raw.set_nuisance_bias(
        B1=zero + 1.,
        B2=zero + .1,
        B_MAG=zero,
        B3nl=zero,
        BK=zero,
    )
    raw.init_bias([1, 0, 0, 1, 0, 0])
    with pytest.raises(ValueError, match="b3 = bK = 0"):
        raw.covariance_spectra(**args)
    raw.init_bias([0, 0, 0, 1, 0, 0])
    assert np.isfinite(raw.covariance_spectra(**args)["spectra"]).all()

    raw.init_lens_sample_size(y1_fourier.NLENS - 1)
    with pytest.raises(RuntimeError, match="lens redshift sample"):
        raw.covariance_spectra(**args)
    raw.init_lens_sample_size(y1_fourier.NLENS)
    raw.init_source_sample_size(y1_fourier.NSOURCE - 1)
    with pytest.raises(RuntimeError, match="source redshift sample"):
        raw.covariance_spectra(**args)


def test_threepcf_refusal_then_success():
    coupling = raw.threepcf.notebook.legendre_coupling
    with pytest.raises(ValueError, match="rank"):
        coupling(
            psi=np.array([[0.1, 0.2]]),
            lmax=2,
            mmax=2,
            npsi=0,
        )
    result = coupling(
        psi=np.array([0.1, 0.2]),
        lmax=2,
        mmax=2,
        npsi=0,
    )
    assert result.size > 0
    assert np.isfinite(result).all()


def test_excluded_pairs_respect_the_two_sample_sizes():
    """A bad lens or source bin must raise before the native state changes."""
    cl.initialize(1)
    raw.init_lens_sample_size(2)
    raw.init_source_sample_size(3)
    raw.init_ggl_exclude([1, 2])
    for pair in ([-1, 0], [0, -1], [2, 0], [0, 3]):
        with pytest.raises(ValueError):
            raw.init_ggl_exclude(pair)
    raw.init_ggl_exclude([])
    with pytest.raises(ValueError, match=r"init_bias: .*7 \(>6\)"):
        raw.init_bias([0]*7)


def test_samples_and_owning_arrays():
    cl.initialize(1)
    z = np.linspace(0.01, 3., 300)
    nz = cl.analytic_nz.smail_tomographic_nz(z, 0.2, 0.8, 0.05, n_equal_bins=3)
    np.testing.assert_allclose(trapezoid(nz[:, 1:], z, axis=0), 1.)
    raw.init_photoz_conventions(1, 1)
    raw.init_lens_sample_size(3)
    raw.init_source_sample_size(3)
    lens = nz.tolist()
    sources = np.asfortranarray(nz)
    raw.set_lens_sample(lens)
    raw.set_source_sample(sources)
    raw.init_ntomo_powerspectra()
    raw.set_nuisance_clustering_photoz([0.] * 3)
    raw.set_nuisance_clustering_photoz([0.] * 3, [1.] * 3)
    with pytest.raises(ValueError):
        raw.set_nuisance_clustering_photoz([0.] * 3, [1., 0., 1.])
    with pytest.raises(ValueError):
        raw.set_source_sample(nz[::-1])
    with pytest.raises(ValueError):
        raw.set_source_sample(nz[:, :2])
    # Mutate the actual caller-owned buffers before requesting the means.
    sources[:] = 0.
    lens.clear()
    source_mean, lens_mean = raw.zmean_source(), raw.zmean_lens()
    assert np.all(np.diff(source_mean) > 0) and np.all(np.diff(lens_mean) > 0)
    cl.initialize(1)
    raw.init_photoz_conventions(1, 1)
    raw.init_lens_sample_size(3)
    raw.init_source_sample_size(3)
    raw.set_lens_sample(nz)
    raw.set_source_sample(nz)
    raw.init_ntomo_powerspectra()
    np.testing.assert_array_equal(source_mean, raw.zmean_source())
    np.testing.assert_array_equal(lens_mean, raw.zmean_lens())


@pytest.mark.parametrize("interpolation, akima", [(0, 0), (1, 0), (2, 0), (1, 1)])
def test_means_follow_the_shifted_distribution(interpolation, akima):
    """A uniform bin makes clipping and normalization analytically visible."""
    cl.initialize(1)
    raw.init_photoz_conventions(interpolation, 1)
    raw.init_photoz_histogram_akima(akima)
    nz = np.column_stack((np.linspace(.4, .6, 21), np.ones(21)))
    raw.init_lens_sample_size(1)
    raw.init_source_sample_size(1)
    raw.set_lens_sample(nz)
    raw.set_source_sample(nz)
    raw.set_nuisance_shear_photoz([.05])
    raw.set_nuisance_clustering_photoz([.05], [1.1])
    np.testing.assert_allclose(raw.zmean_lens(), [.55], atol=1.e-12, rtol=0.)
    np.testing.assert_allclose(raw.zmean_source(), [.55], atol=1.e-12, rtol=0.)
    # Shift the center to z = 0. Only the upper half remains. Akima
    # reconstructs the full cells, extending the last center by half a bin.
    raw.set_nuisance_clustering_photoz([-.5], [1.])
    expected = .0525 if akima else .05
    np.testing.assert_allclose(raw.zmean_lens(), [expected], atol=1.e-12, rtol=0.)
    raw.set_nuisance_shear_photoz([-1.])
    with pytest.raises(ValueError, match="Source bin has no finite mean"):
        raw.zmean_source()
    raw.set_nuisance_shear_photoz([0.])
    np.testing.assert_allclose(raw.zmean_source(), [.5], atol=1.e-12, rtol=0.)
    raw.set_nuisance_clustering_photoz([-1.])
    with pytest.raises(ValueError, match="no finite mean"):
        raw.zmean_lens()
    raw.set_nuisance_clustering_photoz([0.])
    np.testing.assert_allclose(raw.zmean_lens(), [.5], atol=1.e-12, rtol=0.)


def test_bias_requires_consistent_tidal_model():
    """Free and derived tidal bias are distinct parameterizations."""
    cl.initialize(1)
    raw.init_lens_sample_size(2)
    b1, b2, zero = [1.2, .8], [.5, .5], [0., 0.]
    for model in (3, 4):
        raw.init_bias([model, 0, 0, 1, 0, 0])
        raw.set_nuisance_bias(
            B1=b1,
            B2=zero,
            B_MAG=zero,
            B3nl=zero,
            BK=zero,
        )
        with pytest.raises(ValueError, match="bs2 code"):
            raw.set_nuisance_bias(
                B1=b1,
                B2=b2,
                B_MAG=zero,
                B3nl=zero,
                BK=zero,
            )
        raw.set_nuisance_bias_tidal(
            B1=b1,
            B2=b2,
            BS2=zero,
            B_MAG=zero,
            B3nl=zero,
            BK=zero,
        )
        raw.init_bias([model, 1, 0, 1, 0, 0])
        with pytest.raises(ValueError, match="bs2 code"):
            raw.set_nuisance_bias(
                B1=b1,
                B2=zero,
                B_MAG=zero,
                B3nl=zero,
                BK=zero,
            )
        raw.init_bias([model, 0, 1, 1, 0, 0])
        with pytest.raises(ValueError, match="per-bin tidal"):
            raw.set_nuisance_bias_tidal(
                B1=b1,
                B2=b2,
                BS2=zero,
                B_MAG=zero,
                B3nl=zero,
                BK=zero,
            )
        raw.set_nuisance_bias(
            B1=b1,
            B2=b2,
            B_MAG=zero,
            B3nl=zero,
            BK=zero,
        )


def test_power_law_bias_needs_both_parameters(y1_fourier):
    """One B1 slot cannot hold both the normalization and the exponent."""
    power_law = [4, 0, 1, 0, 0, 0]
    lens, _, _ = y1_fourier.setup_lsst_y1_analytic(
        y1_fourier.FIDUCIAL_COSMOLOGY, n_threads=1, power_refinement=1,
    )
    raw.init_lens_sample_size(1)
    raw.set_lens_sample(lens[:, :2])
    raw.init_ntomo_powerspectra()
    raw.set_nuisance_bias(
        B1=[1.5],
        B2=[0.],
        B_MAG=[0.],
        B3nl=[0.],
        BK=[0.],
    )
    ell = [50., 100.]
    expected = raw.C_gg_tomo_limber(ell)
    with pytest.raises(ValueError, match="amplitude and exponent"):
        raw.init_bias(power_law)
    np.testing.assert_array_equal(raw.C_gg_tomo_limber(ell), expected)

    cl.initialize(1)
    raw.init_bias(power_law)
    with pytest.raises(ValueError, match="amplitude and exponent"):
        raw.init_lens_sample_size(1)

    # A previous second bin must never supply the exponent implicitly.
    raw.init_lens_sample_size(2)
    zeros = [0., 0.]
    raw.set_nuisance_bias(
        B1=[1.5, 1.8],
        B2=zeros,
        B_MAG=zeros,
        B3nl=zeros,
        BK=zeros,
    )
    with pytest.raises(ValueError, match="amplitude and exponent"):
        raw.init_lens_sample_size(1)
    raw.set_nuisance_bias(
        B1=[1.5, 1.2],
        B2=zeros,
        B_MAG=zeros,
        B3nl=zeros,
        BK=zeros,
    )
    raw.init_bias([0] * 6)
    raw.init_lens_sample_size(1)
    with pytest.raises(ValueError, match="amplitude and exponent"):
        raw.init_bias(power_law)


def test_model_changes_recheck_the_tidal_law(y1_fourier):
    """Changing the order of setup must preserve physical bias choices."""
    y1_fourier.setup_lsst_y1_analytic(
        y1_fourier.FIDUCIAL_COSMOLOGY,
        n_threads=1,
        power_refinement=1,
    )
    ell = np.array([30., 100.])
    b1 = np.array(y1_fourier.FIDUCIAL_BIAS)
    zero = np.zeros_like(b1)
    b2 = np.full_like(b1, .3)

    def covariance_signal():
        """The optional covariance loop also needs a consistent tidal model."""
        return raw.covariance_spectra(
            ell=ell, a_edges=[.22, .4, .5, .7, .8, .99], nquad=64,
            include_rsd=False, include_ia=False, include_oneloop=True,
        )["spectra"]

    # NLA needs no IA table even with the Python FAST-PT backend enabled.
    expected = raw.C_ss_tomo_limber(ell)[0]
    raw.init_IA(0, 3, 1)
    np.testing.assert_array_equal(raw.C_ss_tomo_limber(ell)[0], expected)
    raw.C_gs_tomo_limber(ell)
    raw.init_IA(1, 0, 1)
    with pytest.raises(RuntimeError, match="IA FAST-PT"):
        raw.C_ss_tomo_limber(ell)
    raw.init_IA(0, 3, 0)

    for code in (3, 4):
        raw.init_bias([code, 0, 0, 0, 0, 0])
        raw.set_nuisance_bias(
            B1=b1,
            B2=zero,
            B_MAG=zero,
            B3nl=zero,
            BK=zero,
        )
        raw.C_gg_tomo_limber(ell)
        with pytest.raises(ValueError, match="bs2 code"):
            covariance_signal()

        raw.init_bias([code, 0, 1, 0, 0, 0])
        raw.set_nuisance_bias(
            B1=b1,
            B2=b2,
            B_MAG=zero,
            B3nl=zero,
            BK=zero,
        )
        raw.init_bias([0] * 6)
        restored = raw.C_gg_tomo_limber(ell)
        raw.set_nuisance_bias(
            B1=b1,
            B2=b2,
            B_MAG=zero,
            B3nl=zero,
            BK=zero,
        )
        np.testing.assert_array_equal(restored, raw.C_gg_tomo_limber(ell))

        raw.init_bias([code, 0, 0, 0, 0, 0])
        with pytest.raises(ValueError, match="bs2 code"):
            raw.C_gg_tomo_limber(ell)
        with pytest.raises(ValueError, match="bs2 code"):
            covariance_signal()
        # Deliberately supply the same amplitudes as the preceding per-bin
        # calculation. The free choice is meaningful even if the values match.
        raw.set_nuisance_bias_tidal(
            B1=b1,
            B2=b2,
            BS2=-4./7.*(b1-1.),
            B_MAG=zero,
            B3nl=zero,
            BK=zero,
        )
        free = raw.C_gg_tomo_limber(ell)
        assert np.isfinite(covariance_signal()).all()
        raw.init_bias([0] * 6)
        raw.init_bias([code, 0, 0, 0, 0, 0])
        np.testing.assert_array_equal(free, raw.C_gg_tomo_limber(ell))

    raw.init_bias([0, 1, 0, 0, 0, 0])
    raw.set_nuisance_bias_tidal(
        B1=b1,
        B2=zero,
        BS2=b2,
        B_MAG=zero,
        B3nl=zero,
        BK=zero,
    )
    raw.init_bias([0] * 6)
    with pytest.raises(ValueError, match="free bs2"):
        raw.C_gg_tomo_limber(ell)


def test_default_reader_rejects_irregular_histograms_and_mode_flip():
    """An uneven z grid fails at input and before a loaded mode switch."""
    cl.initialize(1)
    raw.init_lens_sample_size(1)
    raw.init_source_sample_size(1)
    regular = np.array([[0.0, 0.0], [0.1, 1.0],
                        [0.2, 1.0], [0.3, 0.0]])
    irregular = regular.copy()
    irregular[1, 0] = 0.05
    with pytest.raises(ValueError, match="uniform z rows"):
        raw.set_lens_sample(irregular)
    with pytest.raises(ValueError, match="uniform z rows"):
        raw.set_source_sample(irregular)
    raw.set_lens_sample(regular)
    raw.set_source_sample(regular)
    raw.init_photoz_histogram_akima(1, 3)
    raw.set_lens_sample(irregular)
    raw.set_source_sample(irregular)
    with pytest.raises(ValueError, match="uniform z rows"):
        raw.init_photoz_histogram_akima(0, 3)
    raw.set_lens_sample(irregular)
    raw.set_source_sample(irregular)


@pytest.mark.parametrize("bins", [4, 6])
@pytest.mark.parametrize("sample", ["source", "lens"])
def test_reader_change_requires_replacement_histogram(bins, sample):
    """The z row follows the five stored bins until new data arrive."""
    cl.initialize(1)
    size = getattr(raw, f"init_{sample}_sample_size")
    load = getattr(raw, f"set_{sample}_sample")
    size(5)
    raw.init_photoz_histogram_akima(1, 3)
    z = np.arange(8)*0.1
    density = np.array([0., 0.1, 0.3, 0.9, 0.8, 0.4, 0.1, 0.])
    load(np.column_stack([z] + [density]*5))
    size(bins)
    raw.init_photoz_histogram_akima(1, 3)
    with pytest.raises(ValueError, match="Load the new n"):
        raw.init_photoz_histogram_akima(0)
    with pytest.raises(ValueError, match="Load the new n"):
        raw.init_photoz_histogram_akima(1, 5)
    load(np.column_stack([z] + [density]*bins))
    raw.init_photoz_histogram_akima(0)
    cl.initialize(1)


def _setup_cluster_pair_model(
    y1_fourier,        # analytic LSST Y1 setup
    pairs,             # lens bin paired with each cluster bin
    *,
    install_mor=True,  # provide the mass-observable relation
):
    """Install real optical and cluster tables for the pair-map checks."""
    lens, _, _ = y1_fourier.setup_lsst_y1_analytic(
        y1_fourier.FIDUCIAL_COSMOLOGY, n_threads=1, power_refinement=1,
    )
    raw.init_probes_cluster("cg")
    raw.init_binning(2, 2., 250.)
    raw.init_cluster_model(
        mor_model=0, kernel_mode=1, selection_model=0, ytransform=0,
        include_ia=0, magnification=0.,
    )
    raw.init_cluster_richness_bins(lambda_min=[20.], lambda_max=[30.])
    cluster_nz = np.column_stack((lens[:, 0], lens[:, 1:4]))
    raw.set_cluster_zdist(
        nofz=cluster_nz, zbin_min=[.2, .4, .6],
        zbin_max=[.4, .6, .8], zmid_convention=1,
    )
    raw.init_cluster_pairs(cg_lens_bin=pairs)
    if install_mor:
        raw.set_nuisance_cluster_mor(MOR=[4.26, .943, .15, .207])
    return lens


def test_reset_cache_preserves_survey_and_cluster_pairs(y1_fourier):
    _setup_cluster_pair_model(y1_fourier, [0, -1, 2])
    pairs = raw.get_cg_redshift_bins()
    cluster_signal = raw.C_cg_tomo_limber([80.])
    shear_signal = raw.C_ss_tomo_limber([80.])[0]
    assert np.any(cluster_signal > 0.)

    raw.reset_cache()
    np.testing.assert_array_equal(raw.get_cg_redshift_bins(), pairs)
    np.testing.assert_array_equal(raw.C_cg_tomo_limber([80.]), cluster_signal)
    np.testing.assert_array_equal(raw.C_ss_tomo_limber([80.])[0], shear_signal)
    raw.init_cluster_pairs([-1, -1, -1])
    with pytest.raises(RuntimeError, match="init_cluster_pairs"):
        raw.C_cg_tomo_limber([80.])


@pytest.mark.parametrize("pairs", ([0, 3, 4], [2, 3, 4]))
def test_cluster_galaxy_rejects_shrunk_lens_bins(
    y1_fourier,  # analytic LSST Y1 setup
    pairs,  # cluster to lens mapping
):
    lens = _setup_cluster_pair_model(y1_fourier, pairs)
    raw.init_lens_sample_size(2)
    raw.set_lens_sample(lens[:, :3])
    raw.init_ntomo_powerspectra()
    for name, options in (("C_cg_tomo_limber", {"l": [80.]}),
                          ("w_cg_tomo", {"limber": 1})):
        with pytest.raises(RuntimeError, match="init_cluster_pairs"):
            getattr(raw, name)(**options)


def test_threepcf_shear_rows_checks_samples_and_ia(y1_fourier):
    _, sources, _ = y1_fourier.setup_lsst_y1_analytic(
        y1_fourier.FIDUCIAL_COSMOLOGY, n_threads=1, power_refinement=1,
    )
    ell = np.array([80.])
    pairs = np.array([[0, 0]], dtype=np.int32)
    raw.init_source_sample_size(4)
    with pytest.raises(RuntimeError, match="source redshift sample"):
        raw.C_gg_tomo_limber(ell)
    with pytest.raises(RuntimeError, match="source redshift sample"):
        raw.threepcf.shear_power_rows(ell, pairs)
    raw.set_source_sample(sources[:, :5])
    with pytest.raises(RuntimeError, match="Initialize tomographic power spectra"):
        raw.threepcf.shear_power_rows(ell, pairs)
    raw.init_ntomo_powerspectra()

    raw.init_IA(ia_model=1, ia_redshift_evolution=0, ia_code=1)
    with pytest.raises(RuntimeError, match="IA FAST-PT"):
        raw.threepcf.shear_power_rows(ell, pairs)
    raw.init_IA(ia_model=0, ia_redshift_evolution=3, ia_code=0)
    raw.init_include_halo_IA(1)
    with pytest.raises(RuntimeError, match="halo-model IA"):
        raw.threepcf.shear_power_rows(ell, pairs)
    raw.init_IA(ia_model=1, ia_redshift_evolution=0, ia_code=0)
    with pytest.raises(ValueError, match="requires NLA"):
        raw.threepcf.shear_power_rows(ell, pairs)
    raw.init_include_halo_IA(0)
    raw.init_IA(ia_model=0, ia_redshift_evolution=3, ia_code=0)
    restored = raw.threepcf.shear_power_rows(ell, pairs)[0]
    np.testing.assert_array_equal(restored[0], raw.C_ss_tomo_limber(ell)[0][:, 0, 0])


def test_cluster_covariance_requires_mass_observable_relation(y1_fourier):
    _setup_cluster_pair_model(y1_fourier, [0, 1, 2], install_mor=False)
    with pytest.raises(RuntimeError, match="set_nuisance_cluster_mor"):
        raw.covariance_cluster_nonlimber(
            a_edges=[.5, .7, .99], nquad=64, nwindow=8,
            include_rsd=False, nonlimber_lmax=3, nonlimber_nchi=65,
            nonlimber_chi_min=1.e-6,
        )


def test_covariance_zero_redshift_and_recovery(y1_fourier):
    """A photo-z shift or stretch can move a nonzero density onto the observer."""
    (
        _,
        sources,
        _,
    ) = y1_fourier.setup_lsst_y1_analytic(
        y1_fourier.FIDUCIAL_COSMOLOGY,
        n_threads=1,
        power_refinement=1,
    )
    # Place the first center half a bin above zero, at z = 0.0025.
    sources[:, 0] -= 0.0025
    raw.set_source_sample(nofz=sources)
    args = dict(
        ell=[30., 100.],
        a_edges=[.22, .4, .5, .7, .8, .99],
        nquad=64,
        include_rsd=False,
    )
    reference = raw.covariance_limber_spectra(**args)["spectra"].copy()
    assert np.isfinite(reference).all()

    source_shift = np.zeros(y1_fourier.NSOURCE)
    source_shift[0] = -0.02
    raw.set_nuisance_shear_photoz(bias=source_shift)
    with pytest.raises(ValueError, match=r"source bin 0 has n\(0\)=.+shift=-0\.02"):
        raw.covariance_limber_spectra(**args)
    raw.set_nuisance_shear_photoz(bias=np.zeros_like(source_shift))
    restored = raw.covariance_limber_spectra(**args)
    np.testing.assert_array_equal(restored["spectra"], reference)

    # Include the alias. A stretch alone can place galaxies at z = 0.
    for shift, stretch in [(-0.02, 1.), (0., 1.15)]:
        offsets = np.zeros(y1_fourier.NLENS)
        widths = np.ones(y1_fourier.NLENS)
        offsets[0] = shift
        widths[0] = stretch
        raw.set_nuisance_clustering_photoz(bias=offsets, stretch=widths)
        with pytest.raises(ValueError, match=r"lens bin 0 has n\(0\)=") as error:
            raw.covariance_spectra(**args)
        assert f"(shift={shift:g}, stretch={stretch:g})" in str(error.value)
        raw.set_nuisance_clustering_photoz(
            bias=np.zeros_like(offsets),
            stretch=np.ones_like(widths),
        )
        restored = raw.covariance_spectra(**args)
        np.testing.assert_array_equal(restored["spectra"], reference)


def test_cluster_zero_redshift_and_recovery(y1_fourier):
    """The cluster correction also integrates the sources down to the observer."""
    _setup_cluster_pair_model(y1_fourier, [0, 1, 2])
    args = dict(
        a_edges=[.22, .7, .99],
        nquad=64,
        nwindow=8,
        include_rsd=False,
        nonlimber_lmax=3,
        nonlimber_nchi=65,
        nonlimber_chi_min=1.e-6,
    )
    reference = raw.covariance_cluster_nonlimber(**args)["correction"].copy()
    assert np.isfinite(reference).all()
    shifts = np.zeros(y1_fourier.NSOURCE)
    shifts[1] = -0.02
    raw.set_nuisance_shear_photoz(bias=shifts)
    with pytest.raises(ValueError, match=r"source bin 1 has n\(0\)=.+shift=-0\.02"):
        raw.covariance_cluster_nonlimber(**args)
    raw.set_nuisance_shear_photoz(bias=np.zeros_like(shifts))
    restored = raw.covariance_cluster_nonlimber(**args)
    np.testing.assert_array_equal(restored["correction"], reference)


def test_covariance_far_edge_rejects_uncovered_sources(y1_fourier):
    y1_fourier.setup_lsst_y1_analytic(
        y1_fourier.FIDUCIAL_COSMOLOGY, n_threads=1, power_refinement=1,
    )
    options = dict(ell=[30., 100.], nquad=64, include_rsd=False)
    a_edges = [.22, .4, .5, .7, .8, .99]
    reference = raw.covariance_spectra(**options, a_edges=a_edges)["spectra"]
    with pytest.raises(ValueError, match=r"Covariance far edge: source bin .*z_far=.*zmax="):
        raw.covariance_spectra(**options, a_edges=[.26, .4, .5, .7, .8, .99])
    np.testing.assert_array_equal(
        raw.covariance_spectra(**options, a_edges=a_edges)["spectra"], reference,
    )


def test_covariance_far_edge_narrow_and_shifted_bins(y1_fourier):
    lens, source, _ = y1_fourier.setup_lsst_y1_analytic(
        y1_fourier.FIDUCIAL_COSMOLOGY, n_threads=1, power_refinement=1,
    )
    z = lens[:, 0]
    low = np.where((z > .2) & (z < .4), 1.0, 0.0)
    narrow = np.where((z > 1.01) & (z < 1.03), 1.0, 0.0)
    lens[:, 1:] = low[:, None]
    lens[:, 1] = narrow
    source[:, 1:] = low[:, None]
    source[:, 1] = low + .02*narrow
    raw.init_photoz_histogram_akima(1, 3)
    raw.set_lens_sample(lens)
    raw.set_source_sample(source)
    options = dict(ell=[30., 100.], nquad=64, nwindow=8193, include_rsd=False)
    a_edges = [1/2.04, .6, .8, .99]
    reference = raw.covariance_spectra(**options, a_edges=a_edges)["spectra"]
    assert np.isfinite(reference).all()
    with pytest.raises(ValueError, match="Covariance far edge: lens bin 0"):
        raw.covariance_spectra(**options, a_edges=[1/1.5, .8, .99])

    lens_shift = np.zeros(y1_fourier.NLENS)
    lens_stretch = np.ones(y1_fourier.NLENS)
    lens_shift[0] = .05
    raw.set_nuisance_clustering_photoz(bias=lens_shift, stretch=lens_stretch)
    with pytest.raises(ValueError, match="Covariance far edge: lens bin 0"):
        raw.covariance_spectra(**options, a_edges=a_edges)
    lens_shift[0] = 0.0
    lens_stretch[0] = 4.0
    raw.set_nuisance_clustering_photoz(bias=lens_shift, stretch=lens_stretch)
    with pytest.raises(ValueError, match="Covariance far edge: lens bin 0"):
        raw.covariance_spectra(**options, a_edges=a_edges)
    raw.set_nuisance_clustering_photoz(bias=lens_shift, stretch=np.ones_like(lens_stretch))

    source_shift = np.zeros(y1_fourier.NSOURCE)
    source_shift[0] = .05
    raw.set_nuisance_shear_photoz(bias=source_shift)
    with pytest.raises(ValueError, match="Covariance far edge: source bin 0"):
        raw.covariance_spectra(**options, a_edges=a_edges)
    raw.set_nuisance_shear_photoz(bias=np.zeros_like(source_shift))
    np.testing.assert_array_equal(
        raw.covariance_spectra(**options, a_edges=a_edges)["spectra"], reference,
    )
    source[:, 1] = low + .004*narrow
    raw.set_source_sample(source)
    raw.set_nuisance_shear_photoz(bias=source_shift)
    assert np.isfinite(raw.covariance_spectra(**options, a_edges=a_edges)["spectra"]).all()
    raw.set_nuisance_shear_photoz(bias=np.zeros_like(source_shift))


def test_covariance_cluster_far_edge_and_hod_refusal(y1_fourier):
    _setup_cluster_pair_model(y1_fourier, [0, 1, 2])
    options = dict(nquad=64, nwindow=8, include_rsd=False)
    hybrid = dict(nonlimber_lmax=3, nonlimber_nchi=65, nonlimber_chi_min=1.e-6)
    a_edges = [.22, .7, .99]
    reference = raw.covariance_cluster_nonlimber(
        **options, **hybrid, a_edges=a_edges,
    )["correction"]
    with pytest.raises(ValueError, match="Covariance far edge: source bin"):
        raw.covariance_cluster_nonlimber(**options, **hybrid, a_edges=[.26, .7, .99])

    spectra = raw.covariance_spectra(**options, a_edges=a_edges, ell=[30.])["spectra"]
    raw.init_include_HOD_GX(1)
    try:
        with pytest.raises(ValueError, match="include_HOD_GX"):
            raw.covariance_spectra(**options, a_edges=a_edges, ell=[30.])
        with pytest.raises(ValueError, match="include_HOD_GX"):
            raw.covariance_cluster_nonlimber(**options, **hybrid, a_edges=a_edges)
    finally:
        raw.init_include_HOD_GX(0)
    np.testing.assert_array_equal(
        raw.covariance_spectra(**options, a_edges=a_edges, ell=[30.])["spectra"], spectra,
    )
    np.testing.assert_array_equal(
        raw.covariance_cluster_nonlimber(**options, **hybrid, a_edges=a_edges)["correction"],
        reference,
    )


def test_covariance_rsd_checks_the_hybrid_lowest_multipole(y1_fourier):
    y1_fourier.setup_lsst_y1_analytic(
        y1_fourier.FIDUCIAL_COSMOLOGY, n_threads=1, power_refinement=1,
    )
    options = dict(a_edges=[1/13, .25, .5, .9999], nquad=64, nwindow=2049,
                   include_rsd=True, include_ia=False)
    with pytest.raises(ValueError, match=r"RSD.*distance table.*ell=2"):
        raw.covariance_spectra(**options, ell=[2., 10.])
    reference = raw.covariance_spectra(**options, ell=[100., 200.])["spectra"]
    assert np.isfinite(reference).all()
    with pytest.raises(ValueError, match=r"RSD.*distance table.*ell=2"):
        raw.covariance_spectra(**options, ell=[100., 200.], nonlimber_lmax=3)
    np.testing.assert_array_equal(
        raw.covariance_spectra(**options, ell=[100., 200.])["spectra"], reference,
    )


def test_more_than_twenty_tomographic_bins():
    cl.initialize(1)
    raw.init_probes("3x2pt")
    raw.init_photoz_conventions(1, 1)
    z = np.linspace(.01, 2., 300)
    density = z**2 * np.exp(-z/.4)
    sample = np.column_stack([z] + [density]*24)
    raw.init_lens_sample_size(24)
    raw.init_source_sample_size(24)
    raw.set_lens_sample(sample)
    raw.set_source_sample(sample)
    raw.init_ntomo_powerspectra()
    assert raw.gs_bins().shape == (24*24, 2)


def test_native_spectra_and_reset(y1_fourier):
    _, _, tables = y1_fourier.setup_lsst_y1_analytic(
        y1_fourier.FIDUCIAL_COSMOLOGY, ia_model="TATT", A2=0.4, B_TA=0.7,
        n_threads=2, power_refinement=1,
    )
    ell = np.geomspace(20., 2000., 38)[::2]
    ee, bb = raw.C_ss_tomo_limber(ell.tolist())
    for values in (ee, bb, raw.C_gg_tomo(ell), raw.C_gs_tomo_limber(ell)):
        assert values.shape == (19, 5, 5)
        assert np.all(np.isfinite(values))
    assert np.all(ee[:, 4, 4] > 0.)
    assert np.any(bb[:, 4, 4] != 0.)
    np.testing.assert_array_equal(ee, raw.C_ss_tomo_limber(ell)[0])
    raw.init_binning(8, 2., 250.)
    for result in (*raw.xi_pm_tomo(), raw.w_gg_tomo(), raw.w_gammat_tomo()):
        assert np.all(np.isfinite(result))
    # With 65536 modes the upper triangle no longer fits a signed 32-bit
    # count. I11 uses only the individual modes, so it remains computable.
    k = np.tile([[0., 110.]], (1, 32768))
    i11, pairs = raw.covariance_halo_moments(
        a=np.array([0.75]), k=k, lnm_edges=np.log([1.e8, 1.e15]),
        nquad=64, pair_moments=False,
    )
    assert pairs is None and i11.shape == k.shape and np.all(np.isfinite(i11))
    np.testing.assert_array_equal(i11, np.tile(i11[:, :2], (1, 32768)))

    original = ee.copy()
    # The 3PCF binding reads the same OpenMP runtime as the spectra.
    # Check the requested count too. Identical signals alone would
    # miss a setter that silently left every calculation serial.
    assert raw.threepcf.get_omp_threads() == 2
    cl.set_omp_threads(1)
    assert raw.threepcf.get_omp_threads() == 1
    first = raw.C_ss_tomo_limber(ell)[0]
    cl.set_omp_threads(4)
    assert raw.threepcf.get_omp_threads() == 4
    np.testing.assert_array_equal(first, raw.C_ss_tomo_limber(ell)[0])
    parameters = {k: y1_fourier.FIDUCIAL_COSMOLOGY[k] for k in ("omegam", "omegab", "H0")}
    with pytest.raises(ValueError):
        raw.set_cosmology(**parameters, **{**tables, "z_2D": tables["z_2D"][::-1]})
    np.testing.assert_array_equal(ee, raw.C_ss_tomo_limber(ell)[0])
    cl.initialize(1)
    np.testing.assert_array_equal(ee, original)
    with pytest.raises(RuntimeError):
        raw.C_ss_tomo_limber(ell)


def test_source_only_shear_and_scale_cut(y1_fourier):
    """Dropping every lens bin must leave the same shear calculation."""
    c = y1_fourier.FIDUCIAL_COSMOLOGY
    _, sources, tables = y1_fourier.setup_lsst_y1_analytic(
        c, n_threads=1, power_refinement=1,
    )
    ell = [20., 100., 350.]
    raw.init_binning_fourier_ells(ell, 1500)
    full = raw.C_ss_kwindow_tomo(.35)

    cl.initialize(1)
    raw.init_probes("xi")
    raw.init_cosmo_runmode(False)
    raw.init_binning_fourier_ells(ell, 1500)
    raw.init_photoz_conventions(1, 1)
    raw.init_source_sample_size(y1_fourier.NSOURCE)
    raw.set_source_sample(sources)
    raw.init_ntomo_powerspectra()
    raw.init_IA(0, 3, 0)
    raw.set_cosmology(**{k: c[k] for k in ("omegam", "omegab", "H0")}, **tables)
    raw.set_nuisance_ia([.5, 0.], [0., 0.], [0.])
    np.testing.assert_array_equal(full, raw.C_ss_kwindow_tomo(.35))
    high = raw.C_ss_kwindow_tomo(.35, 0)
    np.testing.assert_allclose(full + high, raw.C_ss_kwindow_tomo(0.), rtol=3.e-13)
    raw.init_probes("3x2pt")
    with pytest.raises(ValueError, match=r"init_ntomo_powerspectra: redshift\.clustering_nbin not set"):
        raw.init_ntomo_powerspectra()


@pytest.mark.parametrize("connected", [False, True])
def test_analytic_forecast(
    y1_fourier,  # analytic LSST Y1 setup
    connected,  # include the connected covariance
):
    # Six bands suffice for a smoke test of all ten derivative directions.
    # The example's command line uses the full multipole range.
    fisher, posterior, data = y1_fourier.run_lsst_y1_fisher(
        connected, n_threads=2, ell_max=60, n_bands=6,
    )
    assert fisher.shape == posterior.shape == (10, 10)
    for matrix in (fisher, posterior, data):
        assert np.all(np.isfinite(matrix))
        np.testing.assert_allclose(matrix, matrix.T, rtol=1.e-9, atol=1.e-24)
        np.linalg.cholesky(matrix)
    np.testing.assert_allclose(fisher @ posterior, np.eye(10), atol=1.e-6)


def test_bihalofit_and_threepcf(y1_3pcf):
    (
        diagnostics,
        matter,
        projected,
        real,
        imag,
        aperture,
    ) = y1_3pcf.run_lsst_y1_threepcf(n_threads=2)
    for name in ("ia_table", "bias_table"):
        table = diagnostics[name]
        assert np.all(np.diff(table["k"]) > 0)
        assert np.all(np.isfinite(table["P_lin"]))
    for value in (matter, projected, real, imag, aperture):
        assert np.all(np.isfinite(value))
        assert np.any(np.asarray(value) != 0.)


def test_baryons_reject_malformed_library_without_changing_power(tmp_path):
    import h5py

    cl.initialize(1)
    path = tmp_path / "test.h5"
    with h5py.File(path, "w") as library:
        group = library.create_group("owls_AGN")
        group.create_dataset("zBins", data=[1., 0.]).attrs["Na_bins"] = 2
        group.create_dataset("logkBins", data=[-2., 0.]).attrs["Nk_bins"] = 2
        group.create_dataset("logPkR/sim2", data=np.full((2, 2), np.log10(0.8)),
                             compression="gzip")
        group.create_dataset("logPkR/sim3", data=np.ones((2, 3)))
    raw.init_baryons_contamination("owls_AGN_T85", str(path))
    k = 2997.92458 * 0.1
    valid = raw.baryon_ratio(k, 0.75)
    np.testing.assert_allclose(valid, 0.8, rtol=1.e-6)
    for scenario in ("owls_AGN-3", "owls_AGN-bad", "missing-1"):
        with pytest.raises(ValueError):
            raw.init_baryons_contamination(scenario, str(path))
        assert raw.baryon_ratio(k, 0.75) == valid
    raw.reset_bary_struct()
    assert raw.baryon_ratio(k, 0.75) == 1.0
