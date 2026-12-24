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


def _case_nuisance_and_models():
    """Failed later entries must leave earlier bins and model slots intact."""
    raw = _setup_optical()
    baseline = _spectra(raw)
    bad = float("nan")

    _expect_value_error(lambda: raw.init_IA(1, 2, 2),
                        "Expected a switch of 0 or 1")
    _assert_same_spectra(raw, baseline)
    _expect_value_error(lambda: raw.init_bias([1, 9, 0, 0, 0, 0]),
                        "Invalid bias model switch")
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
    for kwargs in (dict(flag=0, nrank=0, lmax=32),
                   dict(flag=0, nrank=17, lmax=32),
                   dict(flag=0, nrank=5, lmax=31),
                   dict(flag=2, nrank=5, lmax=32)):
        _expect_value_error(lambda kwargs=kwargs:
                            raw.init_lowrank_nonlimber_gg(**kwargs),
                            "Invalid low-rank or HOD configuration"
                            if kwargs["flag"] != 2 else "Expected a switch of 0 or 1")

    # Enabling HOD succeeds only if the rejected requests kept low-rank off.
    raw.init_include_HOD_GX(1)
    _expect_value_error(lambda: raw.init_lowrank_nonlimber_gg(1, 5, 32),
                        "Invalid low-rank or HOD configuration")
    raw.init_include_HOD_GX(0)
    raw.init_lowrank_nonlimber_gg(1, 5, 32)
    _expect_value_error(lambda: raw.init_include_HOD_GX(1),
                        "Disable low-rank gg before HOD")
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
                        "gg pairs require lens bins i < j")
    _expect_value_error(lambda: raw.init_gg_cross_pairs([0, 1] * 513),
                        "Too many gg cross pairs")
    # The installed (0,1) pair must still block shrinking to one lens bin.
    _expect_value_error(lambda: raw.init_lens_sample_size(1),
                        "Installed gg cross pair exceeds the new lens bin count")
    raw.init_gg_cross_pairs(pairs_flat=[])
    raw.init_lens_sample_size(1)


def _case_hod_bin_five():
    raw = _setup_optical(lens_bins=6)
    baseline = _spectra(raw)
    _expect_value_error(lambda: raw.set_HOD(5), "bin")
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


_CASES = {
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
