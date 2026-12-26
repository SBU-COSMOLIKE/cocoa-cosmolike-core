"""Exercise projection boundaries with small, smooth input tables.

The last tests check the redshift-space distortion (RSD) switch of galaxy
clustering and the non-Limber projection at integer band centers. Run as a
script, this file is the child process of the first of them (the block at
the end).
"""

from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

import cosmolike_core as cl


raw = cl.raw


def cosmology_tables(
    power_end=45.,  # last power redshift
    distance_end=1100.,  # last background distance redshift
    growth_end=45.,  # last growth redshift
    *,
    H0=70.,  # Hubble parameter in km/s/Mpc
    logk=None,  # log10(k in h/Mpc)
):
    # These smooth analytic tables isolate input-domain checks. Their
    # predictions are used for exact repeatability checks within this test.
    z_power = np.linspace(0., power_end, 65)
    if logk is None:
        logk = np.linspace(-5., 3., 129)
    k = 10.**logk
    power0 = 1.e5*k**0.96/(1.+(k/.2)**2)**2
    log_power = np.log(power0[:, None]/(1.+z_power[None, :])**2)

    if 5. < distance_end:
        z_distance = np.concatenate((
            np.linspace(0., 5., 129),
            np.linspace(5., distance_end, 129)[1:],
        ))
    else:
        z_distance = np.linspace(0., distance_end, 129)
    chi = 2.*2997.92458*(1.-1./np.sqrt(1.+z_distance))
    z_growth = np.linspace(0., growth_end, 65)
    return dict(
        omegam=.3,
        omegab=.05,
        H0=H0,
        log10k_2D=logk,
        z_2D=z_power,
        lnP_linear=log_power,
        lnP_nonlinear=log_power,
        lnP_linear_cb=log_power,
        G=np.ones_like(z_growth),
        z_G=z_growth,
        z_1D=z_distance,
        chi=chi,
    )


def optical_samples():
    cl.initialize(n_threads=1)
    raw.init_probes(possible_probes="3x2pt")
    raw.init_photoz_conventions(interpolation_type=1, zmid_convention=1)
    z = np.linspace(.025, 1.975, 40)
    lens = np.maximum(0., 1.-np.abs(z-.5)/.3)
    source = np.maximum(0., 1.-np.abs(z-1.)/.4)
    raw.init_lens_sample_size(Ntomo=1)
    raw.init_source_sample_size(Ntomo=1)
    raw.set_lens_sample(nofz=np.column_stack((z, lens)))
    raw.set_source_sample(nofz=np.column_stack((z, source)))
    raw.init_ntomo_powerspectra()
    raw.init_IA(ia_model=0, ia_redshift_evolution=3, ia_code=0)
    raw.init_bias(bias_model=[0]*5)
    raw.set_nuisance_bias(B1=[1.4], B2=[0.], B_MAG=[0.], B3nl=[0.], BK=[0.])
    raw.set_nuisance_ia(A1=[0., 0.], A2=[0., 0.], B_TA=[0.])
    raw.init_lmax_nonlimber(lmax=32)
    raw.init_adopt_limber_gg(adopt_limber_gg=1)
    raw.init_adopt_limber_gs(adopt_limber_gs=1)
    return z, lens


def test_fkem_shear_binding_keeps_limber_bb_and_high_multipoles():
    optical_samples()
    raw.set_cosmology(**cosmology_tables())
    ells = np.array([2., 3., 10., 20., 31., 32., 40.])
    ee, bb = raw.C_ss_tomo(l=ells)
    limber_ee, limber_bb = raw.C_ss_tomo_limber(l=ells)
    assert ee.shape == bb.shape == (len(ells), 1, 1)
    assert np.isfinite(ee).all() and np.isfinite(bb).all()
    assert np.any(ee[ells < 31.] != limber_ee[ells < 31.])
    np.testing.assert_array_equal(bb, limber_bb)
    np.testing.assert_array_equal(ee[ells >= 31.], limber_ee[ells >= 31.])


@pytest.mark.parametrize("short_axis, match", [
    ("power_end", "power grid z_2D"),
    ("growth_end", "growth z_G"),
    ("distance_end", "Distance z_1D"),
])
def test_fkem_shear_checks_full_nonlimber_redshift_range(short_axis, match):
    optical_samples()
    raw.set_cosmology(**cosmology_tables(**{short_axis: 4.2}))
    with pytest.raises(ValueError, match=match):
        raw.C_ss_tomo(l=[2.])


def test_fkem_shear_rejects_halo_ia_before_native_exit():
    optical_samples()
    raw.set_cosmology(**cosmology_tables())
    raw.init_include_halo_IA(include_halo_IA=1)
    raw.init_adopt_limber_ss(adopt_limber_ss=0)
    with pytest.raises(ValueError, match="include_halo_IA=0"):
        raw.C_ss_tomo(l=[2.])
    with pytest.raises(ValueError, match="include_halo_IA=0"):
        raw.xi_pm_tomo()


def test_fkem_shear_rejects_source_support_past_nonlimber_zmax():
    optical_samples()
    raw.set_cosmology(**cosmology_tables())
    raw.set_nuisance_shear_photoz(bias=[4.0])
    with pytest.raises(ValueError, match="Shear support exceeds nonlimber_zmax"):
        raw.C_ss_tomo(l=[2.])


@pytest.mark.parametrize("source", [False, True])
def test_shifted_samples_must_fit_the_fkem_grid(source):
    optical_samples()
    raw.set_cosmology(**cosmology_tables())
    if source:
        raw.set_nuisance_shear_photoz(bias=[4.])
    else:
        raw.set_nuisance_clustering_photoz(bias=[4.], stretch=[1.])
    assert np.isfinite(raw.C_gs_tomo_limber(l=[20.])).all()
    if not source:
        assert np.isfinite(raw.C_gg_tomo_limber(l=[20.])).all()
        with pytest.raises(ValueError, match="Lens support exceeds nonlimber_zmax"):
            raw.C_gg_tomo(l=[20.])
    label = "Source" if source else "Lens"
    with pytest.raises(ValueError, match=label + " support exceeds nonlimber_zmax"):
        raw.C_gs_tomo(l=[20.])
    raw.init_nonlimber_zmax(7.)
    assert np.isfinite(raw.C_gs_tomo(l=[20.])).all()
    raw.init_nonlimber_zmax(4.)


def test_fkem_shear_preserves_tatt_b_modes_and_restores_xi():
    """Only linear E modes receive the radial correction, including with TATT."""
    optical_samples()
    raw.set_cosmology(**cosmology_tables())
    raw.init_binning(ntheta_bins=4, theta_min_arcmin=2., theta_max_arcmin=250.)
    ell = np.array([1., 2., 8., 15., 29.5, 30., 31., 32., 45.])
    raw.init_nonlimber_tolerance_ss(ss_tol=0.)

    # With both tidal terms zero, TATT must reduce to the NLA prediction.
    for model, a2, bta in ((0, 0., 0.), (1, 0., 0.), (1, 0.9, 1.)):
        raw.init_IA(ia_model=model, ia_redshift_evolution=3, ia_code=0)
        raw.set_nuisance_ia(A1=[1., 0.], A2=[a2, 0.], B_TA=[bta])
        raw.init_adopt_limber_ss(1)
        limber_xi = raw.xi_pm_tomo()
        limber_ee, limber_bb = raw.C_ss_tomo_limber(ell)
        nodes = raw.get_shear_quadrature_nodes()

        raw.init_adopt_limber_ss(0)
        ee, bb = raw.C_ss_tomo(ell)
        xi = raw.xi_pm_tomo()
        assert raw.get_shear_quadrature_nodes() == nodes > 0
        assert np.all(ee[0] == 0.) and np.all(bb[0] == 0.)
        assert np.isfinite(xi).all()
        assert np.any(ee != limber_ee)
        assert np.any(np.asarray(xi) != np.asarray(limber_xi))
        np.testing.assert_array_equal(bb, limber_bb)
        np.testing.assert_array_equal(ee[ell >= 31.], limber_ee[ell >= 31.])
        if model == 0:
            nla_ee, nla_xi = ee, xi
        elif a2 == 0.:
            np.testing.assert_array_equal(ee, nla_ee)
            np.testing.assert_array_equal(xi, nla_xi)
        else:
            assert np.any(bb[1:] != 0.)
            assert np.any(ee != nla_ee)

        raw.init_adopt_limber_ss(1)
        np.testing.assert_array_equal(limber_xi, raw.xi_pm_tomo())
        raw.init_adopt_limber_ss(0)
        np.testing.assert_array_equal(xi, raw.xi_pm_tomo())


def cluster_samples():
    z, lens = optical_samples()
    raw.init_probes_cluster(possible_probes="cg")
    raw.init_cluster_model(
        mor_model=0,
        kernel_mode=1,
        selection_model=0,
        ytransform=0,
        include_ia=0,
        magnification=0.,
    )
    raw.init_cluster_richness_bins(lambda_min=[20.], lambda_max=[30.])
    raw.set_cluster_zdist(
        nofz=np.column_stack((z, lens)),
        zbin_min=[.2],
        zbin_max=[.8],
        zmid_convention=1,
    )
    raw.init_cluster_pairs(cg_lens_bin=[0])
    raw.set_nuisance_cluster_mor(MOR=[4.26, .943, .15, .207])


@pytest.mark.parametrize("cluster", [False, True])
def test_nonlimber_chi_min_bounds(cluster):
    if cluster:
        cluster_samples()
        evaluate = raw.covariance_cluster_nonlimber
        name = "correction"
        extra = {}
    else:
        optical_samples()
        evaluate = raw.covariance_spectra
        name = "spectra"
        extra = dict(ell=[2., 3.], include_ia=False)

    raw.set_cosmology(**cosmology_tables())
    settings = dict(
        a_edges=[.3, .5, .8, .999],
        nquad=64,
        nwindow=32,
        include_rsd=False,
        nonlimber_lmax=3,
        nonlimber_nchi=65,
        **extra,
    )
    far_chi = raw.chi(settings["a_edges"][0])
    reference = evaluate(nonlimber_chi_min=1.e-3, **settings)[name]
    assert np.isfinite(reference).all()
    assert np.any(reference != 0.)
    # The lower distance must resolve a scale factor below one; a
    # positive subnormal distance alone does not meet that condition.
    for near_chi in (1.e-16, 1.e-300, far_chi, 2.*far_chi):
        with pytest.raises(ValueError, match="nonlimber_chi_min"):
            evaluate(nonlimber_chi_min=near_chi, **settings)
    np.testing.assert_array_equal(
        evaluate(nonlimber_chi_min=1.e-3, **settings)[name],
        reference,
    )
    if not cluster:
        # Limber-only spectra never use this near-distance coordinate.
        settings["nonlimber_lmax"] = 0
        reference_limber = evaluate(nonlimber_chi_min=1.e-3, **settings)[name]
        np.testing.assert_array_equal(
            evaluate(nonlimber_chi_min=2.*far_chi, **settings)[name],
            reference_limber,
        )


def test_tree_ratio_angle_domain_and_recovery():
    cl.initialize(n_threads=1)
    corner = np.array([.5, 1.5])
    # Equal Fourier legs K=Q give |K+Q|/K = sqrt(2*(1+cos(theta))).
    args = dict(
        k=np.array([[300.], [300.]]),
        pk=np.ones((2, 1)),
        corner=corner,
        weight=[.5, .5],
        a=.5,
        log10s=np.log10(np.sqrt(2.*corner))[None, :],
        shift=0.,
    )
    with pytest.raises(ValueError, match="initialize power tables"):
        raw.covariance_tree_averages_ratio(**args)
    raw.set_cosmology(**cosmology_tables())
    args["pk"] = np.full((2, 1), raw.p_lin(k=300., a=.5))
    reference = raw.covariance_tree_averages_ratio(**args)
    assert np.isfinite(reference).all()
    for name, value in (
        ("corner", [0., 1.5]),
        ("corner", [-.1, 1.5]),
        ("corner", [.5, 2.1]),
        ("weight", [0., 1.]),
        ("weight", [-.1, 1.1]),
    ):
        with pytest.raises(ValueError, match="corner.*positive weights"):
            raw.covariance_tree_averages_ratio(**{**args, name: value})
    with pytest.raises(ValueError, match="weights must sum to one"):
        raw.covariance_tree_averages_ratio(**{**args, "weight": [.4, .5]})

    huge = np.finfo(float).max
    with pytest.raises(ValueError, match="shifted log wavenumbers"):
        raw.covariance_tree_averages_ratio(
            **{**args, "log10s": np.full((1, 2), huge), "shift": huge},
        )
    np.testing.assert_array_equal(raw.covariance_tree_averages_ratio(**args), reference)


def test_mask_pair_area_requires_positive_finite_area():
    cl.initialize(n_threads=1)
    # A full-sky mask has only a monopole. The kernel's monopole term
    # makes the sum equal one for each correctly normalized angular bin.
    edges = np.array([.01, .02, .04])
    area_sr = 4.*np.pi
    kernel = np.full((2, 1), 1./area_sr)
    args = dict(
        edges_rad=edges,
        mask_cl=[area_sr],
        area_sr=area_sr,
        scalar_kernel=kernel,
    )
    expected = 8.*np.pi**2*(np.cos(edges[:-1])-np.cos(edges[1:]))
    reference = raw.covariance_mask_pair_area(**args)
    np.testing.assert_allclose(reference, expected, rtol=1.e-10)
    for bad_value in (0., -1., np.finfo(float).max):
        invalid = kernel.copy()
        invalid[-1, 0] = bad_value
        with pytest.raises(ValueError, match="Mask bin 1.*positive finite pair area"):
            raw.covariance_mask_pair_area(**{**args, "scalar_kernel": invalid})
    np.testing.assert_array_equal(raw.covariance_mask_pair_area(**args), reference)


def test_redshift_samples_do_not_require_cosmology():
    optical_samples()
    np.testing.assert_allclose(raw.zmean_lens(), [.5], atol=1.e-4)
    np.testing.assert_allclose(raw.zmean_source(), [1.], atol=1.e-4)


@pytest.mark.parametrize("axis", ["z_1D", "z_2D", "z_G"])
def test_cosmology_redshift_axes_start_at_zero(axis):
    cl.initialize(n_threads=1)
    tables = cosmology_tables()
    raw.set_cosmology(**tables)
    reference = raw.chi(a=.5)
    malformed = {**tables, axis: tables[axis]+.01}
    with pytest.raises(ValueError, match="starting at z = 0"):
        raw.set_cosmology(**malformed)
    assert raw.chi(a=.5) == reference


def install_distance_grid(z):
    cl.initialize(n_threads=1)
    tables = cosmology_tables()
    chi = 2.*2997.92458*(1.-1./np.sqrt(1.+z))
    raw.set_cosmology(**{**tables, "z_1D": z, "chi": chi})
    return chi / 2997.92458


def test_distance_readers_reject_gap_and_extrapolation():
    near = np.linspace(0., 50.01, 501)
    z = np.concatenate((near, [1070., 1080., 1090., 1100.]))
    distance = install_distance_grid(z)
    a = 1. / (1. + z)
    last_low = near.size - 1
    first_high = near.size

    for i in (last_low, first_high, first_high + 2):
        np.testing.assert_allclose(raw.chi(a=a[i]), distance[i], rtol=1.e-14)
        np.testing.assert_allclose(raw.a_chi(chi=distance[i]), a[i], rtol=1.e-12)
    np.testing.assert_allclose(raw.a_chi(chi=distance[-1]), a[-1], rtol=1.e-12)
    assert np.isfinite(raw.chi(a=a[-1]))

    for redshift in (100., 500.):
        scale = 1. / (1. + redshift)
        for query in (scale, [a[0], scale]):
            with pytest.raises(ValueError, match="gap"):
                raw.chi(a=query)
    gap_distance = .5 * (distance[last_low] + distance[first_high])
    for query in (gap_distance, [distance[0], gap_distance]):
        with pytest.raises(ValueError, match="gap"):
            raw.a_chi(chi=query)

    # The derivative uses a four-point stencil, including the two
    # samples immediately outside the gap.
    for redshift in (50., z[last_low], 100., z[first_high], 1075.):
        scale = 1. / (1. + redshift)
        for query in (scale, [a[0], scale]):
            with pytest.raises(ValueError, match="gap"):
                raw.hoverh0(a=query)
    for index in (last_low-1, first_high+1, first_high+2):
        assert np.isfinite(raw.hoverh0(a=a[index]))

    beyond = np.nextafter(a[-1], 0.)
    for evaluate in (raw.chi, raw.hoverh0):
        for query in (beyond, [a[0], beyond]):
            with pytest.raises(ValueError, match="outside"):
                evaluate(a=query)
    beyond = np.nextafter(distance[-1], np.inf)
    for query in (beyond, [distance[0], beyond]):
        with pytest.raises(ValueError, match="outside"):
            raw.a_chi(chi=query)


@pytest.mark.parametrize("z", [
    np.linspace(0., 4., 17),
    np.concatenate((np.linspace(0., 2., 9), [3., 4., 5.])),
    np.concatenate((np.linspace(0., 2., 9), [2.6, 3., 3.4, 3.8])),
])
def test_distance_readers_accept_smooth_segment_changes(z):
    distance = install_distance_grid(z)
    at = 2.3
    a = 1. / (1. + at)
    expected = np.interp(at, z, distance)
    np.testing.assert_allclose(raw.chi(a=a), expected, rtol=1.e-14)
    np.testing.assert_allclose(raw.a_chi(chi=expected), a, rtol=1.e-14)
    assert 0. < raw.hoverh0(a=a) < np.inf


def test_cosmology_power_range_units_and_opt_in():
    cl.initialize(n_threads=1)
    # The default coverage is specified in Mpc^-1 before converting to h/Mpc.
    # H0 > 100 tests the nontrivial sign of the conversion.
    h = 1.1
    logk = np.linspace(-4.99-np.log10(h), 2.-np.log10(h), 129)
    raw.set_cosmology(**cosmology_tables(H0=110., logk=logk))
    narrow = cosmology_tables(H0=110., logk=np.linspace(-2., 1., 129))
    with pytest.raises(ValueError, match="log10k_2D"):
        raw.set_cosmology(**narrow)
    raw.set_cosmology(**narrow, allow_narrow_k_range=True)
    assert np.isfinite(raw.p_lin(k=300., a=.5))
    positive = cosmology_tables(H0=110., logk=np.linspace(.01, 1., 129))
    with pytest.raises(ValueError, match="linear k instead of log10"):
        raw.set_cosmology(**positive)


@pytest.mark.parametrize(
    "short_axis, match",
    [
        ("power_end", "power grid z_2D"),
        ("distance_end", "Distance z_1D"),
        ("growth_end", "growth z_G"),
    ],
)
def test_optical_projection_redshift_coverage(short_axis, match):
    optical_samples()
    methods = [raw.C_ss_tomo_limber, raw.C_gs_tomo_limber, raw.C_gg_tomo_limber]
    raw.set_cosmology(**cosmology_tables(**{short_axis: .5}))
    for evaluate in methods:
        with pytest.raises(ValueError, match=match):
            evaluate(l=[20.])
    raw.set_cosmology(**cosmology_tables())
    for evaluate in methods:
        assert np.isfinite(evaluate(l=[20.])).all()


@pytest.mark.parametrize(
    "short_axis, match",
    [
        ("power_end", "power grid z_2D"),
        ("distance_end", "Distance z_1D"),
        ("growth_end", "growth z_G"),
    ],
)
def test_nonlimber_needs_grid_beyond_the_galaxy_sample(short_axis, match):
    optical_samples()
    raw.set_cosmology(**cosmology_tables(**{short_axis: 3.}))
    for evaluate in (raw.C_gg_tomo_limber, raw.C_gs_tomo_limber):
        assert np.isfinite(evaluate(l=[20.])).all()
    raw.init_adopt_limber_gg(adopt_limber_gg=0)
    raw.init_adopt_limber_gs(adopt_limber_gs=0)
    for evaluate in (raw.C_gg_tomo, raw.C_gs_tomo):
        with pytest.raises(ValueError, match=match):
            evaluate(l=[20.])
    raw.set_cosmology(**cosmology_tables())
    for evaluate in (raw.C_gg_tomo, raw.C_gs_tomo):
        assert np.isfinite(evaluate(l=[20.])).all()


def test_photoz_shift_and_stretch_extend_projection_support():
    optical_samples()
    raw.set_cosmology(**cosmology_tables(power_end=2.1))
    source_reference = raw.C_ss_tomo_limber(l=[20.])
    lens_reference = raw.C_gg_tomo_limber(l=[20.])
    raw.set_nuisance_shear_photoz(bias=[.3])
    with pytest.raises(ValueError, match="power grid z_2D"):
        raw.C_ss_tomo_limber(l=[20.])
    raw.set_nuisance_shear_photoz(bias=[0.])
    np.testing.assert_array_equal(raw.C_ss_tomo_limber(l=[20.]), source_reference)
    raw.set_nuisance_clustering_photoz(bias=[0.], stretch=[1.3])
    with pytest.raises(ValueError, match="power grid z_2D"):
        raw.C_gg_tomo_limber(l=[20.])
    raw.set_nuisance_clustering_photoz(bias=[0.], stretch=[1.])
    np.testing.assert_array_equal(raw.C_gg_tomo_limber(l=[20.]), lens_reference)


def test_cmb_power_and_distance_support():
    optical_samples()
    raw.set_cosmology(**cosmology_tables(distance_end=5.))
    with pytest.raises(RuntimeError, match="through z=1090"):
        raw.C_kk_limber(l=20.)
    raw.set_cosmology(**cosmology_tables(power_end=39.9))
    for evaluate, ell in (
        (raw.C_kk_limber, 20.),
        (raw.C_kk_limber, [20.]),
        (raw.C_kk_limber_table, [20.]),
    ):
        with pytest.raises(ValueError, match="power grid z_2D"):
            evaluate(l=ell)
    raw.set_cosmology(**cosmology_tables())
    expected = raw.C_kk_limber(l=20.)
    assert np.isfinite(expected)
    for argument in (20, np.int64(20), np.array(20)):
        assert raw.C_kk_limber(l=argument) == expected
    np.testing.assert_allclose(np.ravel(raw.C_kk_limber(l=[20])), [expected],
                               rtol=1.e-13, atol=0.)
    assert np.isfinite(raw.C_kk_limber_table(l=[20.])).all()


@pytest.mark.parametrize("short_axis", ["power_end", "growth_end"])
def test_cmb_cross_spectra_need_lens_and_source_support(short_axis):
    optical_samples()
    raw.set_cosmology(**cosmology_tables(**{short_axis: .5}))
    for evaluate in (raw.C_gk_tomo_limber, raw.C_ks_tomo_limber):
        with pytest.raises(ValueError, match="power grid z_2D|growth z_G"):
            evaluate(l=[20.])
    raw.set_cosmology(**cosmology_tables())
    for evaluate in (raw.C_gk_tomo_limber, raw.C_ks_tomo_limber):
        assert np.isfinite(evaluate(l=[20.])).all()


@pytest.mark.parametrize("end", [5., 15., 39.9, 40., 45.])
def test_halo_variance_respects_last_linear_redshift(end):
    cl.initialize(n_threads=1)
    raw.set_cosmology(**cosmology_tables(power_end=end))
    first = 1. / (1. + min(40., end))
    for evaluate in (
        lambda a: raw.sigma2(M=1.e13, a=a),
        lambda a: raw.sigma2(M=1.e13, a=a, field=1),
        lambda a: raw.sigma2_gauss(R=8., a=a),
        lambda a: raw.bias_norm(a=a),
    ):
        for a in (first, np.nextafter(first, 1.), .8):
            assert 0. < evaluate(a) < np.inf
        with pytest.raises(ValueError, match="power grid z_2D|minimum scale factor"):
            evaluate(np.nextafter(first, 0.))


def test_cmb_transition_range_and_cache():
    optical_samples()
    assert raw.get_cmb_kk_zmax() == 40.
    for bad in (0., -1., 1.e-7, 40.1, np.inf, np.nan):
        with pytest.raises(ValueError, match="zmax"):
            raw.init_cmb_kk_zmax(zmax=bad)
        assert raw.get_cmb_kk_zmax() == 40.
    raw.set_cosmology(**cosmology_tables(power_end=15.))
    ell = [2., 30., 200., 1500.]
    with pytest.raises(ValueError, match="power grid z_2D"):
        raw.C_kk_limber_table(l=ell)
    results = []
    for z in (15., 5., 15.):
        raw.init_cmb_kk_zmax(zmax=z)
        assert raw.get_cmb_kk_zmax() == z
        values = raw.C_kk_limber_table(l=ell)
        assert np.all(np.isfinite(values)) and np.all(values > 0.)
        results.append(np.array(values, copy=True))
    np.testing.assert_array_equal(results[0], results[2])
    assert not np.array_equal(results[0], results[1])
    cl.initialize(n_threads=1)
    assert raw.get_cmb_kk_zmax() == 40.


@pytest.mark.parametrize("short_axis", ["distance_end", "growth_end"])
def test_cluster_projection_redshift_support(short_axis):
    cluster_samples()
    raw.set_cosmology(**cosmology_tables(**{short_axis: .5}))
    for evaluate in (raw.C_cc_tomo_limber, raw.C_cg_tomo_limber, raw.C_cs_tomo_limber):
        with pytest.raises(ValueError, match="Distance z_1D|growth z_G"):
            evaluate(l=[20.])
    raw.set_cosmology(**cosmology_tables())
    assert np.isfinite(raw.C_cc_tomo_limber(l=[20.])).all()


def test_cluster_cross_spectra_check_the_optical_sample_separately():
    cluster_samples()
    # The short distance grid still covers the cluster selection. Only
    # the shifted optical sample extends past its last redshift.
    raw.set_cosmology(**cosmology_tables(distance_end=2.1))
    source_reference = raw.C_cs_tomo_limber(l=[20.])
    lens_reference = raw.C_cg_tomo_limber(l=[20.])
    raw.set_nuisance_shear_photoz(bias=[.3])
    with pytest.raises(ValueError, match="Distance z_1D"):
        raw.C_cs_tomo_limber(l=[20.])
    raw.set_nuisance_shear_photoz(bias=[0.])
    np.testing.assert_array_equal(raw.C_cs_tomo_limber(l=[20.]), source_reference)
    raw.set_nuisance_clustering_photoz(bias=[0.], stretch=[1.3])
    with pytest.raises(ValueError, match="Distance z_1D"):
        raw.C_cg_tomo_limber(l=[20.])
    raw.set_nuisance_clustering_photoz(bias=[0.], stretch=[1.])
    np.testing.assert_array_equal(raw.C_cg_tomo_limber(l=[20.]), lens_reference)


@pytest.mark.parametrize("term", [
    "b2", "b2 derived from b1", "bK", "free bs2", "per-bin b3nl",
])
def test_cluster_galaxy_rejects_unsupported_bias(term):
    cluster_samples()
    raw.set_cosmology(**cosmology_tables())
    raw.init_binning(ntheta_bins=2, theta_min_arcmin=10., theta_max_arcmin=30.)
    methods = (
        lambda: raw.C_cg_tomo_limber(l=20., nl=0, ni=0, ng=0),
        lambda: raw.C_cg_tomo_limber(l=[20., 30.]),
        lambda: raw.w_cg_tomo(limber=1),
    )
    reference = [evaluate() for evaluate in methods]
    assert all(np.isfinite(value).all() and np.any(value != 0.) for value in reference)

    amplitudes = dict(B1=[1.4], B2=[0.], B_MAG=[0.], B3nl=[0.], BK=[0.])
    if term == "b2 derived from b1":
        raw.init_bias(bias_model=[0, 1, 0, 0, 0])
    elif term == "free bs2":
        # Supply a free tidal bias with the one-loop model enabled,
        # then disable b2 without replacing its amplitudes.
        raw.init_bias(bias_model=[0, 1, 0, 0, 0])
        raw.set_nuisance_bias_tidal(**amplitudes, BS2=[.1])
        raw.init_bias(bias_model=[0, 0, 0, 0, 0])
    else:
        parameter = {"b2": "B2", "bK": "BK", "per-bin b3nl": "B3nl"}[term]
        raw.set_nuisance_bias(**{**amplitudes, parameter: [.8]})
    for evaluate in methods:
        with pytest.raises(ValueError, match=term):
            evaluate()

    raw.init_bias(bias_model=[0, 0, 0, 1, 0])
    raw.set_nuisance_bias(**amplitudes)
    for evaluate, expected in zip(methods, reference):
        np.testing.assert_array_equal(evaluate(), expected)


def test_pair_area_floor_uses_the_supplied_annulus():
    """A positive cancellation residual can be too small to count any pairs."""
    cl.initialize(n_threads=1)
    edges = np.array([0.01, 0.04, 0.041, 0.3])
    area = 4.*np.pi
    # A monopole-only mask makes the pair fraction exactly area * kernel.
    # Put the tiny residual in a narrow bin on an irregular grid.
    kernel = np.full((3, 1), 1./area)
    args = dict(
        edges_rad=edges,
        mask_cl=[area],
        area_sr=area,
        scalar_kernel=kernel,
    )
    kernel[1, 0] = 9.e-13/area
    with pytest.raises(ValueError, match="Mask bin 1.*1e-10"):
        raw.covariance_mask_pair_area(**args)
    kernel[1, 0] = 2.e-10/area
    actual = raw.covariance_mask_pair_area(**args).ravel()
    unmasked = 2.*np.pi*area*(np.cos(edges[:-1]) - np.cos(edges[1:]))
    np.testing.assert_allclose(
        actual / unmasked,
        [1., 2.e-10, 1.],
        rtol=1.e-10,
    )


def test_unresolved_white_noise_preserves_the_large_k_limit():
    """A fully open k window must leave the smaller clustering cuts alone."""
    optical_samples()
    raw.set_cosmology(**cosmology_tables())
    raw.set_nuisance_bias(B1=[1.4], B2=[1.2], B_MAG=[0.], B3nl=[0.], BK=[0.])
    raw.init_binning_fourier_ells(np.array([5., 10., 15., 20., 25.]))
    raw.init_adopt_limber_gg(adopt_limber_gg=0)
    raw.init_lowrank_nonlimber_gg(1, 5, 32)

    # With a quadratic bias, the sharp k window needs the white-noise
    # correction until its oscillations become too fast for the chi grid.
    full, _ = raw.C_gg_kwindow_tomo(-1., 1)
    cuts = np.array([.1, .3, .5])
    baseline = raw.gg_scale_cuts_tomo(cuts, .05)["lmax"]
    assert np.all(baseline == 25.)
    for high in (30., 100.):
        infrared, _ = raw.C_gg_kwindow_tomo(high, 1)
        np.testing.assert_allclose(infrared, full, rtol=1.e-6, atol=0.)
        extended = raw.gg_scale_cuts_tomo(np.append(cuts, high), .05)["lmax"]
        np.testing.assert_array_equal(extended[:, :len(cuts)], baseline)


def test_fftlog_padding_follows_the_convolution_grid():
    """Hold the internal grid fixed while changing the output sampling."""
    optical_samples()
    raw.set_cosmology(**cosmology_tables())
    # Both runs integrate on 8800 nodes. Every sixteenth output of
    # the finer run coincides with a node of the coarser output grid.
    for table, field in ((raw.get_cfastpt_IA_table, "ta_dE1"),
                         (raw.get_cfastpt_bias_table, "P_d1d2")):
        raw.init_cfastpt_diagnostic_grid(.5, 16, 0)
        fine = table()
        raw.init_cfastpt_diagnostic_grid(8., 1, 0)
        coarse = table()
        np.testing.assert_array_equal(fine["k"][::16], coarse["k"])
        np.testing.assert_allclose(
            fine[field][::16], coarse[field], rtol=1.e-9, atol=1.e-10,
        )

    # The raw node count fits in int, but the padded FFT length would not.
    with pytest.raises(ValueError, match="Invalid FAST-PT grid with"):
        raw.init_cfastpt_diagnostic_grid(20000., 16, 0)


def _rsd_samples(mode):
    """Set up a small clustering model on the path that mode names.

    The model has two overlapping lens bins with the cross pair (0, 1),
    one source bin, linear bias (b1 = 1.4 and 1.6), no magnification and
    the analytic tables of cosmology_tables. The non-Limber cap is 32.
    mode selects the clustering path:

    - "limber": init_adopt_limber_gg(1), so w_gg_tomo and C_gg_cross_tomo
      use Limber at every multipole;
    - "fkem": init_adopt_limber_gg(0) with the FKEM split below the cap;
    - "svd": init_adopt_limber_gg(0) with the low-rank engine (rank 5,
      its own cap 32).

    C_gg_tomo does not read init_adopt_limber_gg: it adds its non-Limber
    correction below the cap in every mode. cl.initialize restores the
    RSD switch to 1, which the first assert checks.
    """
    cl.initialize(n_threads=1)
    assert raw.get_include_RSD_GG() == 1
    raw.init_probes(possible_probes="3x2pt")
    raw.init_photoz_conventions(interpolation_type=1, zmid_convention=1)
    z = np.linspace(0.025, 1.975, 40)
    lens0 = np.maximum(0., 1. - np.abs(z - .50) / .35)
    lens1 = np.maximum(0., 1. - np.abs(z - .65) / .35)
    source = np.maximum(0., 1. - np.abs(z - 1.0) / .4)
    raw.init_lens_sample_size(Ntomo=2)
    raw.init_source_sample_size(Ntomo=1)
    raw.set_lens_sample(nofz=np.column_stack((z, lens0, lens1)))
    raw.set_source_sample(nofz=np.column_stack((z, source)))
    raw.init_ntomo_powerspectra()
    raw.init_gg_cross_pairs(pairs_flat=[0, 1])
    raw.init_IA(ia_model=0, ia_redshift_evolution=3, ia_code=0)
    raw.init_bias(bias_model=[0] * 5)
    raw.set_nuisance_bias(B1=[1.4, 1.6], B2=[0., 0.],
                          B_MAG=[0., 0.], B3nl=[0., 0.], BK=[0., 0.])
    raw.set_nuisance_ia(A1=[0., 0.], A2=[0., 0.], B_TA=[0.])
    raw.init_lmax_nonlimber(lmax=32)
    raw.init_ntable_lmax(lmax=80)
    raw.init_binning(ntheta_bins=2, theta_min_arcmin=10., theta_max_arcmin=40.)
    raw.init_adopt_limber_gg(adopt_limber_gg=int(mode == "limber"))
    if mode == "svd":
        raw.init_lowrank_nonlimber_gg(flag=1, nrank=5, lmax=32)

    raw.set_cosmology(**cosmology_tables())


def _rsd_predictions():
    """Return the four clustering outputs that read the RSD switch.

    real is w_gg_tomo [theta, lens, lens]; limber, fourier and cross are
    [ell, lens, lens] cubes of C_gg_tomo_limber (autos), C_gg_tomo (autos
    with the non-Limber correction) and C_gg_cross_tomo (autos and the
    pair). Four of the five multipoles lie below the non-Limber cap 32,
    the last one above it.
    """
    ell = np.array([5., 9., 17., 27., 40.])
    return dict(
        real=np.array(raw.w_gg_tomo()),
        limber=np.array(raw.C_gg_tomo_limber(l=ell)),
        fourier=np.array(raw.C_gg_tomo(l=ell)),
        cross=np.array(raw.C_gg_cross_tomo(l=ell)),
    )


@pytest.mark.parametrize("mode", ["limber", "fkem", "svd"])
def test_gg_rsd_toggle_matches_fresh_process(mode, tmp_path):
    """Each value of the RSD switch, set in one process, matches a new process.

    This process sets 1, then 0, then 1 again and records the outputs
    after each call. A child interpreter, which runs this file as a
    script (the block at the end), sets the same model up with one value
    from the start. Each recorded output must equal the child's output
    bit for bit, so no table built for the other value can survive a
    flip. The two values must also give different outputs, the cross
    pair included, so the switch reaches every output.

    In this package init_include_RSD_GG is a mutator: a call that succeeds
    also marks every cached table out of date. The test therefore checks
    the switch together with that invalidation, not the C cache keys
    alone.
    """
    _rsd_samples(mode)
    observed = {0: [], 1: []}
    for flag in (1, 0, 1):
        raw.init_include_RSD_GG(include_RSD_GG=flag)
        assert raw.get_include_RSD_GG() == flag
        observed[flag].append(_rsd_predictions())

    for flag in (0, 1):
        output = tmp_path / f"{mode}_{flag}.npz"
        # -I (isolated mode): the child ignores PYTHONPATH and does not
        # add the folder of this file to sys.path, so it imports the
        # installed package
        subprocess.run(
            [sys.executable, "-I", str(Path(__file__).resolve()),
             mode, str(flag), str(output)],
            check=True, cwd=tmp_path, timeout=180,
        )
        # Each child output is nonempty and finite; each in-process output
        # of the same value equals it bit for bit; the two values differ.
        with np.load(output, allow_pickle=False) as reference:
            for key, value in reference.items():
                assert value.size and np.isfinite(value).all()
                for result in observed[flag]:
                    np.testing.assert_array_equal(result[key], value)
                assert not np.array_equal(observed[0][0][key], observed[1][0][key])

    # The cross cube also holds the autos on its diagonal, so check the
    # pair entry (0, 1) alone: nonzero for both values and changed by the
    # switch.
    cross_on = observed[1][0]["cross"][:, 0, 1]
    cross_off = observed[0][0]["cross"][:, 0, 1]
    assert np.any(cross_on != 0.) and np.any(cross_off != 0.)
    assert np.any(cross_on != cross_off)


@pytest.mark.parametrize("mode", ["fkem", "svd"])
def test_integer_multipoles_preserve_recurrence(mode):
    """Integer band centers give the same spectra on dense and step-two grids.

    Below the non-Limber cap, an integer band center reads its own multipole
    alone. The run builder (nonlimber_ell_runs in cosmo2D_nonlimber.c) still
    projects the integer between two centers two apart, so that the run does
    not split. The dense grid ell = 2, 3, ..., 34 and its even entries then
    project the same runs, and every output at an even ell must agree bit
    for bit:

    - C_gg_tomo, through the FKEM cross-pair twin ("fkem"; the model has a
      cross pair) or the low-rank entry ("svd");
    - C_gg_cross_tomo, the autos and the pair (0, 1);
    - C_gs_tomo with its non-Limber correction, which starts at l = 2;
    - the white-noise correction of the k window, nonzero on the low-rank
      path with the quadratic biases b2 = 1.2 and 0.9 (checked below) and
      zero on the FKEM path.

    Every dense output must also be finite: a read at an integer that no run
    projected could bring in a NaN, even with weight zero. With cap 32 the
    corrected centers end at 30, the last integer below cap - 1 = 31; the
    centers 31 to 34 keep their Limber values on both grids.

    A skip that drops the integer between two centers fails this test. On the
    even grid every center would then start its own run. The gamma kernel
    rows of most centers would come from a direct evaluation there, but from
    the two-step recurrence on the dense grid. The two values agree only to
    rounding, so the exact comparison fails.
    """
    _rsd_samples(mode)
    raw.init_adopt_limber_gs(adopt_limber_gs=0)
    raw.set_nuisance_bias(B1=[1.4, 1.6], B2=[1.2, .9],
                          B_MAG=[0., 0.], B3nl=[0., 0.], BK=[0., 0.])

    def sample(ell):
        raw.init_binning_fourier_ells(ells=ell)
        gg = np.array(raw.C_gg_tomo(l=ell))
        cross = np.array(raw.C_gg_cross_tomo(l=ell))
        gs = np.array(raw.C_gs_tomo(l=ell))
        white, pairs = raw.C_gg_kwindow_white_noise(kmax=.04)
        if mode == "svd":
            assert np.any(white != 0.)
        return gg, cross, gs, white.T.copy(), pairs.T.copy()

    # At cap 32, 30 is the last integer below the interpolation boundary.
    dense = np.arange(2., 35.)
    full = sample(dense)
    sparse = sample(dense[::2])
    for every, even in zip(full, sparse, strict=True):
        assert np.isfinite(every).all()
        np.testing.assert_array_equal(even, every[::2])


def test_gg_rsd_validation_and_initial_setup_reset():
    """A value other than 0 or 1 raises ValueError and keeps the switch.

    The refused calls leave the switch at 0, the value of the last call
    that succeeded. initial_setup then restores the default 1.
    """
    cl.initialize(n_threads=1)
    assert raw.get_include_RSD_GG() == 1
    raw.init_include_RSD_GG(include_RSD_GG=0)
    assert raw.get_include_RSD_GG() == 0
    for value in (-1, 2):
        with pytest.raises(ValueError, match=f"invalid include_RSD_GG = {value} "):
            raw.init_include_RSD_GG(include_RSD_GG=value)
        assert raw.get_include_RSD_GG() == 0
    raw.initial_setup()
    assert raw.get_include_RSD_GG() == 1


if __name__ == "__main__":
    # The child process of test_gg_rsd_toggle_matches_fresh_process: set
    # the model up for one mode, set the RSD switch once and save the four
    # outputs of _rsd_predictions in an .npz archive.
    mode, flag, output = sys.argv[1:]
    _rsd_samples(mode)
    raw.init_include_RSD_GG(include_RSD_GG=int(flag))
    np.savez(output, **_rsd_predictions())
