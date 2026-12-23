"""Exercise CAMB's shared tables, user grids, boosts and native installation."""

from dataclasses import FrozenInstanceError
from types import MappingProxyType
import warnings

import numpy as np
import pytest

import cosmolike_core as cl
from cosmolike_notebook_utils import (
    CambRun, CambSettings, TableGrids, get_camb_cosmology, run_camb,
)
from cosmolike_notebook_utils.covariance.kernels import refine_power_tables


COSMOLOGY = dict(
    omegam=0.315,
    omegab=0.048,
    H0=68.0,
    ns=0.965,
    As_1e9=2.1,
    w=-1.0,
    wa=0.0,
    mnu=0.06,
)
SETTINGS = CambSettings(
    explicit_accuracy=True,
    want_cls=False,
    kmax=5.0,
    k_per_logint=0,
)


@pytest.fixture(scope="module")
def grids():
    """Small DES-style redshift and full wavenumber grids."""
    z = np.linspace(0.0, 3.1, 13)
    return TableGrids(
        z_1D=z,
        z_2D=z,
        z_camb=z,
        log10k_2D=np.linspace(-5.0, 3.0, 33),
    )


@pytest.fixture(scope="module")
def camb_run(grids):
    """One real CAMB run including exact linear powers and growth."""
    pytest.importorskip("camb")
    return run_camb(
        **COSMOLOGY,
        settings=SETTINGS,
        grids=grids,
        _include_unlogged_power=True,
    )


def test_grid_ownership():
    """Grid copies are immutable independently of the supplied arrays."""
    original = np.linspace(0.0, 3.1, 9)
    grids = TableGrids(z_1D=original, z_2D=original, z_camb=original)
    original[:] = -1.0
    for axis in (grids.z_1D, grids.z_2D, grids.z_camb):
        assert axis.flags.c_contiguous
        assert axis.dtype == np.float64
        assert not axis.flags.writeable
        np.testing.assert_array_equal(axis, np.linspace(0.0, 3.1, 9))
    with pytest.raises(FrozenInstanceError):
        grids.allow_narrow_k_range = True


@pytest.mark.parametrize(
    "name,value",
    [
        ("z_1D", np.zeros(5, dtype=bool)),
        ("z_1D", [False, 1., 2., 3., 4.]),
        ("z_1D", np.arange(5, dtype=complex)),
        ("z_1D", np.arange(5).astype("timedelta64[s]")),
        ("z_1D", np.arange(5, dtype=object)),
        ("z_1D", [1., 2., 3., 4., 5.]),
        ("z_1D", [0., 1., 2., 2., 3.]),
        ("z_1D", np.cumsum(np.arange(12.0))),
        ("z_2D", [0., 1., 2., 3., np.inf]),
        ("z_camb", np.linspace(0.0, 50.0, 257)),
        ("z_camb", np.linspace(0.0, 10.0, 5)),
        ("log10k_2D", [-5., -4., -1., 1., 3.]),
        ("log10k_2D", [-5., -4., -3., -2.]),
    ],
)
def test_invalid_user_grids(name, value):
    """Reject incompatible native grid types, shapes and endpoints."""
    with pytest.raises(ValueError, match=name):
        TableGrids(**{name: value})


@pytest.mark.parametrize(
    "overrides,match",
    [
        ({"As_1e9": True}, "As_1e9"),
        ({"mnu": np.timedelta64(1, "s")}, "mnu"),
        ({"wa": 10**400}, "wa"),
        ({"k_per_logint": True}, "k_per_logint"),
        ({"k_per_logint": -1}, "k_per_logint"),
        ({"growth_k": 0.}, "growth_k"),
        ({"boost_k_max": 1.0}, "boost"),
        ({"boost": object()}, "boost"),
        ({"boost": np.exp, "non_linear_emul": 1}, "boost"),
        ({"boost": np.exp, "boost_k_min": np.inf}, "boost_k_min"),
        ({"boost": np.exp, "boost_k_max": -np.inf}, "boost_k_max"),
        ({"boost": np.exp, "boost_z_max": np.nan}, "boost_z_max"),
        ({"boost": np.exp, "boost_k_max": 0.0}, "select"),
        ({"boost": np.exp, "boost_k_min": 2., "boost_k_max": 1.}, "boost_k_min"),
        ({"explicit_accuracy": True, "AccuracyBoost": 1.3}, "AccuracyBoost"),
        ({"extrap_kmax": 1.0}, "extrap_kmax"),
        ({"log10k_2D": np.linspace(-2., 1., 5)}, "log10k_2D"),
        ({"z_1D": np.linspace(0., 100., 5)}, "z_G"),
    ],
)
def test_invalid_input_before_camb(overrides, match):
    """Reject bad controls without starting the CAMB calculation."""
    options = dict(COSMOLOGY)
    options.update(overrides)
    with pytest.raises(ValueError, match=match):
        run_camb(**options)


def test_unknown_override():
    """Settings and grid overrides have a closed, disjoint field set."""
    with pytest.raises(TypeError, match="missing_field"):
        run_camb(**COSMOLOGY, missing_field=1.0)
    with pytest.raises(TypeError, match="settings"):
        run_camb(**COSMOLOGY, settings={"kmax": 5.0})
    with pytest.raises(TypeError, match="grids"):
        run_camb(**COSMOLOGY, grids={"z_2D": [0., 1.]})


def test_transfer_grid_conflicts():
    """A custom transfer axis must cover the power redshifts."""
    z = np.linspace(0., 51., 51)
    with pytest.raises(ValueError, match="z_camb"):
        TableGrids(z_2D=z, z_camb=np.linspace(0., 50., 50))
    with pytest.raises(ValueError, match="256-node CAMB grid"):
        run_camb(
            **COSMOLOGY,
            grids=TableGrids(z_2D=z, z_dense_intervals=221),
        )


def test_scalar_and_array_overrides(camb_run, grids):
    """Direct keyword overrides replace the corresponding dataclass field."""
    changed = run_camb(
        **COSMOLOGY,
        settings=CambSettings(k_per_logint=10),
        grids=grids,
        explicit_accuracy=True,
        want_cls=False,
        kmax=5.0,
        k_per_logint=0,
        log10k_2D=grids.log10k_2D,
    )
    for key, value in camb_run.tables.items():
        np.testing.assert_array_equal(changed.tables[key], value)


def test_hubble_aware_default_k_range(grids):
    """The default physical k limits are converted using the run's H0."""
    pytest.importorskip("camb")
    cosmology = dict(COSMOLOGY, H0=110.0, omegam=0.12, omegab=0.02)
    log10k = np.linspace(-4.99, 2.0, 33) - np.log10(1.1)
    run = cl.run_camb(
        **cosmology,
        settings=SETTINGS,
        grids=grids,
        log10k_2D=log10k,
    )
    np.testing.assert_array_equal(run.tables["log10k_2D"], log10k)
    cl.initialize(n_threads=2)
    cl.set_cosmology(run)


def test_run_tables(camb_run, grids):
    """The ten read-only arrays retain their units and redshift-fast layout."""
    assert isinstance(camb_run, CambRun)
    assert repr(camb_run) == "CambRun(omegam=0.315, omegab=0.048, H0=68.0)"
    assert isinstance(camb_run.tables, MappingProxyType)
    assert len(camb_run.tables) == 10
    for value in camb_run.tables.values():
        if isinstance(value, np.ndarray):
            assert value.dtype == np.float64
            assert value.ndim == 1
            assert not value.flags.writeable
    np.testing.assert_array_equal(camb_run.tables["log10k_2D"], grids.log10k_2D)
    np.testing.assert_array_equal(camb_run.tables["z_2D"], grids.z_2D)
    np.testing.assert_array_equal(camb_run.tables["z_1D"], grids.z_1D)
    assert camb_run.dz_dchi.shape == grids.z_1D.shape
    assert camb_run.omega_m_z.shape == grids.z_1D.shape
    assert not camb_run.dz_dchi.flags.writeable
    assert not camb_run.omega_m_z.flags.writeable
    assert camb_run.sigma8 > 0.0
    powers = camb_run._unlogged_power
    nk = grids.log10k_2D.size
    nz = grids.z_2D.size
    assert powers["p_linear0"].shape == (nk,)
    assert powers["p_nonlinear"].shape == (nz, nk)
    assert powers["growth"][0] == 1.0
    np.testing.assert_allclose(
        np.log(powers["p_nonlinear"]).ravel(order="F"),
        camb_run.tables["lnP_nonlinear"],
        atol=2.e-14,
        rtol=0.0,
    )
    G = camb_run.tables["G"]
    np.testing.assert_allclose(
        G/(1.0 + grids.z_1D)/G[0],
        powers["growth"],
        atol=0.0,
        rtol=1.e-14,
    )


def test_legacy_contract_and_refinement(camb_run, grids):
    """Shared tuple and standalone dict stay writable and refinement retains metadata."""
    old = get_camb_cosmology(**COSMOLOGY, settings=SETTINGS, grids=grids)
    assert isinstance(old, tuple)
    assert len(old) == 10
    for value, frozen in zip(old, camb_run.tables.values(), strict=True):
        np.testing.assert_array_equal(value, frozen)
        if isinstance(value, np.ndarray):
            assert value.flags.writeable
    flat = dict(camb_run.tables)
    dense = refine_power_tables(camb_run, refinement=2)
    assert isinstance(dense, CambRun)
    assert dense is not camb_run
    assert dense._unlogged_power is None
    assert dense.sigma8 == camb_run.sigma8
    np.testing.assert_array_equal(dense.dz_dchi, camb_run.dz_dchi)
    for key, value in refine_power_tables(flat, refinement=2).items():
        np.testing.assert_array_equal(dense.tables[key], value)
    np.testing.assert_array_equal(
        dense.tables["log10k_2D"][::2],
        camb_run.tables["log10k_2D"],
    )
    assert not dense.tables["lnP_linear"].flags.writeable
    assert isinstance(refine_power_tables(flat), dict)
    assert isinstance(refine_power_tables(camb_run, refinement=1), CambRun)


def test_boost_splice(camb_run, grids):
    """Only the specified rectangle is replaced, with active-edge diagnostics."""
    k = 10**grids.log10k_2D
    z = grids.z_2D
    expected_k = k[2:-2]
    expected_z = z[:5]

    def boost(k_sub, z_sub):
        """Return a ratio with deliberate splice jumps."""
        assert not k_sub.flags.writeable
        assert not z_sub.flags.writeable
        np.testing.assert_array_equal(k_sub, expected_k)
        np.testing.assert_array_equal(z_sub, expected_z)
        return np.full((k_sub.size, z_sub.size), 2.0)

    with pytest.warns(UserWarning, match=r"lower k=.*upper k=.*upper z=") as record:
        boosted = run_camb(
            **COSMOLOGY,
            settings=SETTINGS,
            grids=grids,
            boost=boost,
            boost_k_min=expected_k[0],
            boost_k_max=expected_k[-1],
            boost_z_max=expected_z[-1],
        )
    assert len(record) == 1
    linear = camb_run.tables["lnP_linear"].reshape(z.size, k.size, order="F")
    expected = camb_run.tables["lnP_nonlinear"].reshape(z.size, k.size, order="F").copy()
    expected[:5, 2:-2] = linear[:5, 2:-2] + np.log(2.0)
    np.testing.assert_array_equal(
        boosted.tables["lnP_nonlinear"],
        expected.ravel(order="F"),
    )


def test_full_boost_has_no_splice_warning(camb_run, grids):
    """A full-grid replacement has no edge where CAMB nonlinear power resumes."""
    def boost(k, z):
        """Return unit power ratios throughout the table."""
        return np.ones((k.size, z.size))

    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        boosted = run_camb(
            **COSMOLOGY,
            grids=grids,
            settings=SETTINGS,
            boost=boost,
            boost_k_max=np.inf,
            boost_z_max=np.inf,
        )
    assert not record
    np.testing.assert_array_equal(
        boosted.tables["lnP_nonlinear"],
        camb_run.tables["lnP_linear"],
    )


@pytest.mark.parametrize(
    "value",
    [np.nan, -1.0, False, 1j, "2", None],
)
def test_invalid_boost_result(grids, value):
    """Reject malformed callback results before exposing a run."""
    pytest.importorskip("camb")

    def boost(k, z):
        """Return a deliberately invalid table."""
        if value is None:
            return np.ones((z.size, k.size))
        return np.full((k.size, z.size), value)

    with pytest.raises(ValueError, match="boost"):
        run_camb(**COSMOLOGY, grids=grids, settings=SETTINGS, boost=boost)


def test_zero_k_sampling_and_extended_transfer_grid(grids):
    """Automatic transfer k sampling remains zero and z support can extend."""
    pytest.importorskip("camb")
    record = {}
    z = np.linspace(0.0, 51.0, 51)
    run = run_camb(
        **COSMOLOGY,
        grids=TableGrids(z_1D=z, z_2D=z, log10k_2D=grids.log10k_2D),
        want_cls=False,
        k_per_logint=0,
        kmax=5.0,
        AccuracyBoost=1.3,
        accuracy_record=record,
    )
    assert record["k_per_logint"] == 0
    assert set(record) == {
        "AccuracyBoost", "lAccuracyBoost", "k_per_logint", "kmax", "nnu",
        "halofit_version", "max_eta_k",
    }
    np.testing.assert_array_equal(run.tables["z_G"], z)


def test_native_install_and_thread_restoration(camb_run, grids):
    """Read the authoritative native team count and install only valid runs."""
    previous = cl.raw.threepcf.get_omp_threads()
    try:
        cl.initialize(n_threads=2)
        cl.raw.set_omp_threads(3)
        run = cl.run_camb(**COSMOLOGY, grids=grids, settings=SETTINGS)
        assert cl.raw.threepcf.get_omp_threads() == 3
        cl.set_cosmology(run)
        with pytest.raises(TypeError, match="CambRun"):
            cl.set_cosmology(dict(run.tables))
        with pytest.raises(ValueError, match="growth_k"):
            cl.get_camb_cosmology(**COSMOLOGY, growth_k=0.)
        assert cl.raw.threepcf.get_omp_threads() == 3
        tables = cl.get_camb_cosmology(**COSMOLOGY, grids=grids, settings=SETTINGS)
        for key, value in camb_run.tables.items():
            np.testing.assert_array_equal(tables[key], value)
        assert cl.raw.threepcf.get_omp_threads() == 3
        narrow = cl.run_camb(
            **COSMOLOGY,
            grids=TableGrids(
                z_1D=grids.z_1D,
                z_2D=grids.z_2D,
                z_camb=grids.z_camb,
                log10k_2D=np.linspace(-2., 1., 33),
                allow_narrow_k_range=True,
            ),
            settings=SETTINGS,
        )
        assert narrow.allow_narrow_k_range
        assert len(narrow.tables) == 10
        cl.set_cosmology(narrow)
    finally:
        cl.set_omp_threads(previous)
