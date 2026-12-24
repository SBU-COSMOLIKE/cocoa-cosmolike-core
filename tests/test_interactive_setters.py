"""Wheel regression checks for interactive setter failures.

Each case runs in a fresh interpreter: a remaining native ``exit(1)`` must
fail the test instead of terminating the pytest process. The package is
imported with ``-I`` so these checks exercise the installed wheel.
"""

import os
from pathlib import Path
import subprocess
import sys

import pytest


def _expect_value_error(call, fragment):
    try:
        call()
    except ValueError as error:
        assert fragment in str(error), str(error)
    else:
        raise AssertionError(f"Expected ValueError containing {fragment!r}")


def _cosmology_tables():
    import numpy as np

    z_power = np.linspace(0.0, 45.0, 65)
    logk = np.linspace(-5.0, 3.0, 129)
    k = 10.0 ** logk
    power = 1.0e5 * k**0.96 / (1.0 + (k / 0.2) ** 2) ** 2
    log_power = np.log(power[:, None] / (1.0 + z_power[None, :]) ** 2)
    z_distance = np.r_[np.linspace(0.0, 5.0, 129),
                       np.linspace(5.0, 1100.0, 129)[1:]]
    chi = 2.0 * 2997.92458 * (1.0 - 1.0 / np.sqrt(1.0 + z_distance))
    z_growth = np.linspace(0.0, 45.0, 65)
    return dict(omegam=0.3, omegab=0.05, H0=70.0,
                log10k_2D=logk, z_2D=z_power,
                lnP_linear=log_power, lnP_nonlinear=log_power,
                lnP_linear_cb=log_power, G=np.ones_like(z_growth),
                z_G=z_growth, z_1D=z_distance, chi=chi)


def _setup_optical(lens_bins=2):
    import numpy as np
    import cosmolike_core as cl

    cl.initialize(n_threads=1)
    raw = cl.raw
    raw.init_probes(possible_probes="3x2pt")
    raw.init_photoz_conventions(interpolation_type=1, zmid_convention=1)
    z = np.linspace(0.025, 1.975, 40)
    lenses = [np.maximum(0.0, 1.0 - np.abs(z - (0.4 + 0.08*i)) / 0.25)
              for i in range(lens_bins)]
    sources = [np.maximum(0.0, 1.0 - np.abs(z - center) / 0.35)
               for center in (1.0, 1.3)]
    raw.init_lens_sample_size(Ntomo=lens_bins)
    raw.init_source_sample_size(Ntomo=2)
    raw.set_lens_sample(nofz=np.column_stack((z, *lenses)))
    raw.set_source_sample(nofz=np.column_stack((z, *sources)))
    raw.init_ntomo_powerspectra()
    raw.set_cosmology(**_cosmology_tables())
    raw.init_IA(ia_model=0, ia_redshift_evolution=2, ia_code=0)
    raw.set_nuisance_ia(A1=[0.2, 0.3], A2=[0.0, 0.0], B_TA=[0.0, 0.0])
    raw.init_bias(bias_model=[0] * 6)
    raw.set_nuisance_bias(B1=[1.4] * lens_bins, B2=[0.0] * lens_bins,
                          B_MAG=[0.0] * lens_bins, B3nl=[0.0] * lens_bins,
                          BK=[0.0] * lens_bins)
    return raw


def _spectra(raw):
    import numpy as np

    ee, bb = raw.C_ss_tomo_limber(l=[80.0, 120.0])
    gg = raw.C_gg_tomo_limber(l=[80.0, 120.0])
    return tuple(np.array(x, copy=True) for x in (ee, bb, gg))


def _assert_same_spectra(raw, expected):
    import numpy as np

    for observed, original in zip(_spectra(raw), expected):
        np.testing.assert_array_equal(observed, original)


def _reject_without_change(call, observe, fragment=""):
    """Compare a science result or public readback around a rejected setter."""
    import numpy as np

    before = observe()
    _expect_value_error(call, fragment)
    after = observe()
    def compare(old, new):
        if isinstance(old, tuple):
            assert isinstance(new, tuple) and len(new) == len(old)
            for old_item, new_item in zip(old, new):
                compare(old_item, new_item)
        else:
            np.testing.assert_array_equal(new, old)

    compare(before, after)


def _case_optical_bad_inputs():
    """P2 scalar and sample setters must preserve a usable optical model."""
    import numpy as np

    raw = _setup_optical()
    raw.init_binning(3, 10., 120.)
    raw.init_binning_fourier_ells([8., 20., 35.])
    signal = lambda: _spectra(raw)
    means = lambda: (raw.zmean_source(), raw.zmean_lens())

    checks = (
        lambda: raw.init_survey_parameters("bad", 0., .3),
        lambda: raw.init_probes("unknown"),
        lambda: raw.init_binning(3, 100., 10.),
        lambda: raw.init_binning_fourier(nells=2, lmin=40, lmax=20),
        lambda: raw.init_binning_fourier_ells([8., 8., 35.]),
        lambda: raw.init_adopt_limber_gg(2),
        lambda: raw.init_include_RSD_GG(2),
        lambda: raw.init_adopt_limber_gs(2),
        lambda: raw.init_adopt_limber_ss(2),
        lambda: raw.init_nonlimber_zmax(3.),
        lambda: raw.init_ntable_lmax(1),
        lambda: raw.init_lmax_nonlimber(1),
        lambda: raw.init_nonlimber_tolerance(-1., .01),
        lambda: raw.init_nonlimber_tolerance_ss(-1.),
        lambda: raw.init_photoz_conventions(-1, 1),
        lambda: raw.init_photoz_histogram_akima(1, 4),
        lambda: raw.init_source_sample_size(0),
        lambda: raw.init_lens_sample_size(0),
        lambda: raw.init_ggl_exclude([0, 2]),
        lambda: raw.init_gg_cross_pairs([1, 0]),
        lambda: raw.init_include_halo_IA(2),
        lambda: raw.init_include_HOD_GX(2),
    )
    for call in checks:
        _reject_without_change(call, signal)

    _reject_without_change(lambda: raw.set_source_sample(
        np.column_stack((np.linspace(.1, .5, 5), np.ones(5)))), means)
    _reject_without_change(lambda: raw.set_lens_sample(
        np.column_stack((np.linspace(.1, .5, 5), np.ones(5)))), means)
    _reject_without_change(lambda: raw.set_nuisance_shear_photoz([.1, np.nan]),
                           means)
    _reject_without_change(lambda: raw.set_nuisance_clustering_photoz(
        [.1, .1], [1., 0.]), means)
    _reject_without_change(lambda: raw.set_nuisance_shear_calib([.1, np.nan]),
                           signal)

    for call, observe in (
        (lambda: raw.init_binning(2, 1., 1.), raw.get_binning_real_space),
        (lambda: raw.init_binning_fourier_ells([35., 20.]),
         raw.get_binning_fourier_space),
        (lambda: raw.init_include_RSD_GG(9), raw.get_include_RSD_GG),
        (lambda: raw.init_adopt_limber_ss(9), raw.get_adopt_limber_ss),
        (lambda: raw.init_nonlimber_zmax(3.), raw.get_nonlimber_zmax),
        (lambda: raw.init_nonlimber_tolerance_ss(-1.),
         raw.get_nonlimber_tolerance_ss),
    ):
        _reject_without_change(call, observe)


def _case_physics_bad_inputs():
    """Reject grid, accuracy, FAST-PT, and halo inputs before publication."""
    import numpy as np
    import cosmolike_core as cl

    raw = _setup_optical()
    signal = lambda: _spectra(raw)
    cosmology = _cosmology_tables()
    bad_grid = {**cosmology, "z_2D": cosmology["z_2D"][::-1]}
    for call in (
        lambda: raw.init_accuracy_boost(integration_accuracy_ss=0.),
        lambda: raw.init_nonlimber_accuracy_boost(.001),
        lambda: raw.init_fastpt_refinement(17),
        lambda: raw.set_cosmology(**bad_grid),
        lambda: raw.set_distances([0., 1., 1., 3., 4.],
                                  [0., 10., 20., 30., 40.]),
        lambda: raw.set_IA_PS(PS=np.zeros((12, 2)), kmin=1., kmax=.5,
                              cutoff=1., N=2),
        lambda: raw.set_bias_PS(PS=np.zeros((8, 2)), kmin=1., kmax=.5,
                                cutoff=1., sigma4=0., N=2),
        lambda: raw.init_baryons_contamination("unknown"),
        lambda: raw.init_IA(0, 1, 0),
        lambda: raw.init_bias([0, 9, 0, 0, 0, 0]),
        lambda: raw.set_nuisance_ia([.2, np.nan], [0., 0.], [0., 0.]),
        lambda: raw.set_nuisance_bias(
            B1=[1.4, 1.4], B2=[0., np.nan], B_MAG=[0., 0.],
            B3nl=[0., 0.], BK=[0., 0.]),
        lambda: raw.set_nuisance_bias_tidal(
            B1=[1.4, 1.4], B2=[0., 0.], BS2=[.1, .1],
            B_MAG=[0., 0.], B3nl=[0., 0.], BK=[0., 0.]),
        lambda: raw.set_HOD(5),
        lambda: raw.set_nuisance_hod(0, [12., 0., 13., 12., 1., .1], 1.),
        lambda: raw.set_nuisance_ia_halo(
            [.4, 1., 0.], [0., 1., 0., 1.], [12., 1., 13., 12., 1., .1]),
    ):
        _reject_without_change(call, signal)

    # Boolean mode flags have no invalid Boolean value. The three resets
    # take no arguments. Only Python can reject these malformed calls.
    for setter in (raw.init_cosmo_runmode, raw.reset_bary_struct,
                   raw.reset_cmb, raw.reset_cluster):
        baseline = _spectra(raw)
        with pytest.raises(TypeError):
            setter("invalid")
        _assert_same_spectra(raw, baseline)

    before = raw.get_cfastpt_bias_table()["k"].copy()
    _expect_value_error(lambda: raw.init_cfastpt_diagnostic_grid(0., 1, 0),
                        "grid")
    np.testing.assert_array_equal(raw.get_cfastpt_bias_table()["k"], before)

    threads = raw._requested_omp_threads()
    _expect_value_error(lambda: raw.set_omp_threads(0), "")
    assert raw._requested_omp_threads() == threads


def _case_cmb_cluster_bad_inputs():
    """Use cluster bin maps and CMB readback as state witnesses."""
    import numpy as np

    raw = _setup_optical()
    raw.init_binning(3, 10., 120.)
    raw.init_probes_cmb("3x2pt")
    raw.init_cmb_kk_zmax(10.)
    raw.init_cmb_cross_correlation(lmin=2, lmax=95, fwhm=7.,
                                   pixel_window=np.ones(97))
    cmb = lambda: (raw.get_cmb_kk_zmax(), _spectra(raw))
    for call in (
        lambda: raw.init_accuracy_boost_cmb(2., 0., 1.),
        lambda: raw.init_probes_cmb("unknown"),
        lambda: raw.init_cmb_kk_zmax(0.),
        lambda: raw.init_cmb_cross_correlation(lmin=10, lmax=2),
    ):
        _reject_without_change(call, cmb)

    raw.init_probes_cluster("cg")
    raw.init_survey_parameters("regression", 1000., .3)
    raw.init_cluster_model(mor_model=0, kernel_mode=1, selection_model=0,
                           ytransform=0, include_ia=0, magnification=0.)
    raw.init_cluster_richness_bins([20.], [30.])
    z = np.linspace(.025, 1.975, 40)
    density = np.maximum(0., 1. - np.abs(z - .6) / .4)
    raw.set_cluster_zdist(nofz=np.column_stack((z, density, density)),
                          zbin_min=[.2, .6], zbin_max=[.6, 1.],
                          zmid_convention=1)
    raw.init_cluster_pairs([0, 1])
    raw.set_nuisance_cluster_mor([4.26, .943, .15, .207])
    cluster = lambda: (raw.get_cg_redshift_bins(),
                       raw.get_cc_richness_bins(),
                       raw.C_cg_tomo_limber([80.]))
    for call in (
        lambda: raw.init_accuracy_boost_cluster(
            integration_accuracy_cg=2., integration_accuracy_cc=0.),
        lambda: raw.init_probes_cluster("unknown"),
        lambda: raw.init_cluster_probes(N=1, cs=1, cc=1, cg=2),
        lambda: raw.init_cluster_model(
            mor_model=0, kernel_mode=1, selection_model=0,
            ytransform=0, include_ia=0, magnification=np.nan),
        lambda: raw.init_cluster_hmf_alpha_mode(2),
        lambda: raw.init_cluster_adopt_limber(1, 2),
        lambda: raw.init_cluster_richness_bins([20.], [20.]),
        lambda: raw.set_cluster_zdist(
            nofz=np.column_stack((z, density, density)),
            zbin_min=[.2, .6], zbin_max=[.6, .6]),
        lambda: raw.init_cluster_pairs([0., .5]),
        lambda: raw.set_nuisance_cluster_selection([1., 2., 3.]),
    ):
        _reject_without_change(call, cluster)
    for call in (
        lambda: raw.set_cluster_area([[.2, 100.], [.1, 100.]]),
        lambda: raw.set_nuisance_cluster_mor([4.26, .943, 0., .207]),
    ):
        _reject_without_change(call, raw.N_cluster_tomo)

    raw.init_cluster_model(mor_model=0, kernel_mode=1, selection_model=2,
                           ytransform=0, include_ia=0, magnification=0.)
    raw.set_nuisance_cluster_selection([.1, .2, 20., 0.])
    _reject_without_change(
        lambda: raw.set_nuisance_cluster_selection([.1, .2, 0., 0.]),
        raw.get_cluster_selection_factor)


def _case_ntomo_preconditions():
    """The no-argument power-pair initializer can still reject missing bins."""
    import numpy as np
    import cosmolike_core as cl

    cl.initialize(n_threads=1)
    raw = cl.raw
    raw.init_probes("3x2pt")
    _expect_value_error(raw.init_ntomo_powerspectra,
                        "redshift.shear_nbin not set")
    raw.init_source_sample_size(1)
    _expect_value_error(raw.init_ntomo_powerspectra,
                        "redshift.clustering_nbin not set")
    raw.init_lens_sample_size(1)
    z = np.linspace(.025, 1.975, 40)
    source = np.column_stack((z, np.maximum(0., 1. - np.abs(z - 1.3)/.35)))
    lens = np.column_stack((z, np.maximum(0., 1. - np.abs(z - .4)/.25)))
    raw.set_source_sample(source)
    raw.set_lens_sample(lens)
    raw.init_ntomo_powerspectra()
    np.testing.assert_array_equal(raw.get_gs_redshift_bins(), [[0, 0]])


def _case_nuisance_and_models():
    """Failed later entries must leave earlier bins and model slots intact."""
    raw = _setup_optical()
    baseline = _spectra(raw)
    bad = float("nan")

    _expect_value_error(lambda: raw.init_IA(1, 2, 2),
                        "nuisance.IA_code = 2 not supported")
    _assert_same_spectra(raw, baseline)
    _expect_value_error(lambda: raw.init_bias([1, 9, 0, 0, 0, 0]),
                        "unsupported bias model 9 for row 1")
    _assert_same_spectra(raw, baseline)
    _expect_value_error(lambda: raw.set_nuisance_ia(
        A1=[0.8, bad], A2=[0.0, 0.0], B_TA=[0.0, 0.0]),
        "A1 must contain finite values")
    _assert_same_spectra(raw, baseline)
    _expect_value_error(lambda: raw.set_nuisance_bias(
        B1=[2.0, 2.0], B2=[0.0, bad], B_MAG=[0.0, 0.0],
        B3nl=[0.0, 0.0], BK=[0.0, 0.0]),
        "B2 must contain finite values")
    _assert_same_spectra(raw, baseline)
    _expect_value_error(lambda: raw.set_nuisance_shear_calib(M=[0.1, bad]),
                        "M must contain finite values")
    _assert_same_spectra(raw, baseline)
    _expect_value_error(lambda: raw.set_nuisance_shear_photoz(bias=[0.1, bad]),
                        "bias must contain finite values")
    _assert_same_spectra(raw, baseline)
    _expect_value_error(lambda: raw.set_nuisance_clustering_photoz(
        bias=[0.1, bad]), "bias must contain finite values")
    _assert_same_spectra(raw, baseline)

    # The rejected boost must leave the FKEM radial calculation unchanged.
    import numpy as np
    before = raw.C_ss_tomo(l=[2.0, 3.0])
    _expect_value_error(lambda: raw.init_nonlimber_accuracy_boost(0.0),
                        "nonlimber_boost must be positive")
    after = raw.C_ss_tomo(l=[2.0, 3.0])
    for old, new in zip(before, after):
        np.testing.assert_array_equal(new, old)


def _case_lowrank_and_hod_conflict():
    import cosmolike_core as cl

    cl.initialize(n_threads=1)
    raw = cl.raw
    for kwargs, fragment in (
        (dict(flag=0, nrank=0, lmax=32), "lowrank_DD_GG_nrank = 0"),
        (dict(flag=0, nrank=17, lmax=32), "lowrank_DD_GG_nrank = 17"),
        (dict(flag=0, nrank=5, lmax=31), "lowrank_DD_GG_lmax = 31"),
        (dict(flag=2, nrank=5, lmax=32), "use_lowrank_DD_GG = 2"),
    ):
        _expect_value_error(lambda kwargs=kwargs:
                            raw.init_lowrank_nonlimber_gg(**kwargs),
                            fragment)

    # Enabling HOD succeeds only if the rejected requests kept low-rank off.
    raw.init_include_HOD_GX(1)
    _expect_value_error(lambda: raw.init_lowrank_nonlimber_gg(1, 5, 32),
                        "low-rank clustering requires include_HOD_GX = 0")
    raw.init_include_HOD_GX(0)
    raw.init_lowrank_nonlimber_gg(1, 5, 32)
    _expect_value_error(lambda: raw.init_include_HOD_GX(1),
                        "include_HOD_GX = 1 requires use_lowrank_DD_GG = 0")
    # A rejected HOD switch did not prevent a valid low-rank update.
    raw.init_lowrank_nonlimber_gg(1, 6, 32)
    raw.init_lowrank_nonlimber_gg(0, 5, 32)
    raw.init_include_HOD_GX(1)


def _case_gg_cross_pairs():
    import cosmolike_core as cl

    cl.initialize(n_threads=1)
    raw = cl.raw
    raw.init_lens_sample_size(2)
    # Duplicates are valid in C; clearing an inactive list is also valid.
    raw.init_gg_cross_pairs(pairs_flat=[0, 1, 0, 1])
    _expect_value_error(lambda: raw.init_gg_cross_pairs([1, 0]),
                        "invalid gg cross pair 0")
    _expect_value_error(lambda: raw.init_gg_cross_pairs([0, 1] * 513),
                        "invalid gg cross pair count 513")
    # The installed (0,1) pair must still block shrinking to one lens bin.
    _expect_value_error(lambda: raw.init_lens_sample_size(1),
                        "Installed gg cross pair exceeds the new lens bin count")
    raw.init_gg_cross_pairs(pairs_flat=[])
    raw.init_lens_sample_size(1)


def _case_hod_bin_five():
    raw = _setup_optical(lens_bins=6)
    baseline = _spectra(raw)
    _expect_value_error(lambda: raw.set_HOD(5), "invalid lens bin ni = 5")
    _assert_same_spectra(raw, baseline)


def _case_response_dimensions():
    """Reject a large grid product before allocating the response cube."""
    import numpy as np

    raw = _setup_optical()
    raw.init_adopt_limber_gg(1)
    raw.init_adopt_limber_gs(1)
    raw.init_adopt_limber_ss(1)
    raw.init_binning(3, 10.0, 120.0)
    raw.init_binning_fourier_ells([8.0, 20.0, 35.0])
    raw.init_cmb_cross_correlation(lmin=2, lmax=95, fwhm=7.0,
                                   pixel_window=np.ones(97))
    baseline = _spectra(raw)

    # Both input vectors are small. Their Cartesian product exceeds INT_MAX.
    k = np.linspace(0.03, 0.45, 46341)
    ell = np.arange(1.0, 46342.0)
    _expect_value_error(lambda: raw.dlnC_ks_dlnk_tomo_limber(k, ell), "INT_MAX")
    _expect_value_error(lambda: raw.dlnC_ss_dlnk_tomo_limber(k, ell), "int range")

    for cuts in (raw.gg_scale_cuts_tomo, raw.gs_scale_cuts_tomo,
                 raw.ss_scale_cuts_tomo, raw.w_gg_scale_cuts_tomo):
        _expect_value_error(lambda: cuts([0.1, 0.1]), "kmax")
        _expect_value_error(lambda: cuts([0.1, 0.2], 1.0), "alpha")
    _assert_same_spectra(raw, baseline)


_QUADRATURE_PANELS = {
    "integration_accuracy_ss": 1,
    "integration_accuracy_gs": 2,
    "integration_accuracy_gg": 4,
    "integration_accuracy_cg": 2,
    "integration_accuracy_cc": 2,
    "integration_accuracy_cs": 2,
    "integration_accuracy_n": 1,
    "integration_accuracy_gk": 2,
    "integration_accuracy_ks": 1,
    "integration_accuracy_kk": 1,
}


def _quadrature_cap(name):
    return ((2**31 - 1) // _QUADRATURE_PANELS[name]) / 8192.0


def _setup_quadrature_probes():
    """Install small optical, CMB, and cluster observables before bad calls."""
    import numpy as np

    raw = _setup_optical()
    raw.init_binning(3, 10., 120.)
    raw.init_probes_cmb("6x2pt")
    raw.init_cmb_kk_zmax(10.)
    raw.init_probes_cluster("6x2pt_n")
    raw.init_survey_parameters("quadrature", 1000., .3)
    raw.init_cluster_model(mor_model=0, kernel_mode=1, selection_model=0,
                           ytransform=0, include_ia=0, magnification=0.)
    raw.init_cluster_richness_bins([20.], [30.])
    z = np.linspace(.025, 1.975, 40)
    density = np.maximum(0., 1. - np.abs(z - .6) / .4)
    raw.set_cluster_zdist(nofz=np.column_stack((z, density, density)),
                          zbin_min=[.2, .6], zbin_max=[.6, 1.])
    raw.init_cluster_pairs([0, 1])
    raw.set_nuisance_cluster_mor([4.26, .943, .15, .207])
    return raw


def _quadrature_prediction(raw, name):
    ell = [80.]
    return {
        "integration_accuracy_ss": lambda: raw.C_ss_tomo_limber(ell)[0],
        "integration_accuracy_gs": lambda: raw.C_gs_tomo_limber(ell),
        "integration_accuracy_gg": lambda: raw.C_gg_tomo_limber(ell),
        "integration_accuracy_cg": lambda: raw.C_cg_tomo_limber(ell),
        "integration_accuracy_cc": lambda: raw.C_cc_tomo_limber(ell),
        "integration_accuracy_cs": lambda: raw.C_cs_tomo_limber(ell),
        "integration_accuracy_n": raw.N_cluster_tomo,
        "integration_accuracy_gk": lambda: raw.C_gk_tomo_limber(ell),
        "integration_accuracy_ks": lambda: raw.C_ks_tomo_limber(ell),
        "integration_accuracy_kk": lambda: raw.C_kk_limber(ell),
    }[name]


def _case_quadrature_direct():
    """Standalone CMB and cluster setters reject over-cap factors atomically."""
    import numpy as np

    raw = _setup_quadrature_probes()
    for name in _QUADRATURE_PANELS:
        if name.endswith(("_ss", "_gs", "_gg")):
            continue  # optical factors enter through the global setter
        setter = (raw.init_accuracy_boost_cmb if name.endswith(("_gk", "_ks", "_kk"))
                  else raw.init_accuracy_boost_cluster)
        observe = _quadrature_prediction(raw, name)
        bad = np.nextafter(_quadrature_cap(name), np.inf)
        _reject_without_change(lambda: setter(**{name: bad}), observe,
                               "node limit")
    for name, bad in (("integration_accuracy_kk", 1e9),
                      ("integration_accuracy_gk", 200000.),
                      ("integration_accuracy_cc", 200000.),
                      ("integration_accuracy_n", 1e9)):
        setter = (raw.init_accuracy_boost_cmb if name.endswith(("_gk", "_ks", "_kk"))
                  else raw.init_accuracy_boost_cluster)
        _reject_without_change(lambda: setter(**{name: bad}),
                               _quadrature_prediction(raw, name), "node limit")


def _case_quadrature_global_and_python():
    """All ten panel caps guard global setters and Python initialization."""
    import numpy as np
    import cosmolike_core as cl

    raw = _setup_quadrature_probes()
    for name in _QUADRATURE_PANELS:
        bad = np.nextafter(_quadrature_cap(name), np.inf)
        observe = _quadrature_prediction(raw, name)
        _reject_without_change(lambda: raw.init_accuracy_boost(**{name: bad}),
                               observe, "node limit")
        threads = raw._requested_omp_threads()
        _reject_without_change(lambda: cl.initialize(n_threads=2, **{name: bad}),
                               observe, name)
        assert raw._requested_omp_threads() == threads
    _reject_without_change(
        lambda: raw.init_accuracy_boost(integration_accuracy_gg=100000.),
        _quadrature_prediction(raw, "integration_accuracy_gg"), "node limit")


def _case_quadrature_exact_caps():
    """Exact caps are accepted as settings; no spectrum is evaluated at them."""
    import cosmolike_core as cl

    cl.initialize(n_threads=1)
    raw = cl.raw
    for name in _QUADRATURE_PANELS:
        cap = _quadrature_cap(name)
        raw.init_accuracy_boost(**{name: cap})
        raw.init_accuracy_boost()
        cl.initialize(n_threads=1, **{name: cap})
        cl.initialize(n_threads=1)
        if name.endswith(("_gk", "_ks", "_kk")):
            raw.init_accuracy_boost_cmb(**{name: cap})
            raw.init_accuracy_boost_cmb()
        elif name.endswith(("_cg", "_cc", "_cs", "_n")):
            raw.init_accuracy_boost_cluster(**{name: cap})
            raw.init_accuracy_boost_cluster()


_CASES = {
    "quadrature_direct": _case_quadrature_direct,
    "quadrature_global_and_python": _case_quadrature_global_and_python,
    "quadrature_exact_caps": _case_quadrature_exact_caps,
    "optical_bad_inputs": _case_optical_bad_inputs,
    "physics_bad_inputs": _case_physics_bad_inputs,
    "cmb_cluster_bad_inputs": _case_cmb_cluster_bad_inputs,
    "ntomo_preconditions": _case_ntomo_preconditions,
    "response_dimensions": _case_response_dimensions,
    "nuisance_and_models": _case_nuisance_and_models,
    "lowrank_and_hod_conflict": _case_lowrank_and_hod_conflict,
    "gg_cross_pairs": _case_gg_cross_pairs,
    "hod_bin_five": _case_hod_bin_five,
}


@pytest.mark.parametrize("case", tuple(_CASES))
def test_interactive_setter_errors_in_child(case, tmp_path):
    env = {name: value for name, value in os.environ.items()
           if name not in ("ROOTDIR", "PYTHONPATH")}
    result = subprocess.run(
        [sys.executable, "-I", str(Path(__file__).resolve()), "--case", case],
        env=env, cwd=tmp_path, capture_output=True, text=True, timeout=180,
        check=False,
    )
    assert result.returncode == 0, (
        f"{case}: child exited {result.returncode}\n"
        f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "--case":
        raise SystemExit("usage: test_interactive_setters.py --case CASE")
    _CASES[sys.argv[2]]()
