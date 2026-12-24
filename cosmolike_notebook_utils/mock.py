"""Short synthetic-survey predictions for plotting.

Every prediction starts a fresh native model. These synthetic n(z) tables
reproduce example signal and error scales; they are not survey releases.
"""

from numbers import Integral, Real
import re

import numpy as np

_SURVEYS = ("lssty1", "romanreal", "romanfourier")
_SETTINGS = ("mcmc", "post", "fisher")
_THEORIES = ("camb", "emulator")
_BUILTIN_BARYONS = frozenset({
    "TNG100-1", "HzAGN-1", "mb2-1", "illustris-1", "eagle-1",
    "owls_AGN-1", "owls_AGN-2", "owls_AGN-3",
    "BAHAMAS-1", "BAHAMAS-2", "BAHAMAS-3",
})


def surveys():
    """Return the names of the bundled synthetic optical surveys."""
    return _SURVEYS


def nz(survey="lssty1"):
    """Return fresh redshift, lens n(z), and source n(z) arrays."""
    if survey not in _SURVEYS:
        raise ValueError(f"survey={survey!r}. Choose from {surveys()}.")
    from . import _synthetic_optical as opt
    sample, _, _ = opt.inputs(survey)
    lens = sample["lens"]
    sources = sample["sources"]
    return lens[:, 0].copy(), lens.copy(), sources.copy()


def _import_core():
    try:
        import cosmolike_core as cl
    except ModuleNotFoundError as exc:
        if exc.name not in ("cosmolike_core", "cosmolike_core._cosmolike_core"):
            raise
        raise ImportError(
            "mock requires the standalone cosmolike_core extension. In Cocoa, "
            "import your project's cosmolike_<project>_notebook_wrappers instead."
        ) from exc
    return cl


def _finite(value, name):
    if isinstance(value, (bool, np.bool_, np.timedelta64)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number.")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite real number.") from exc
    if not np.isfinite(number):
        raise ValueError(f"{name} must be a finite real number.")
    return number


def _vector(value, name, length, default):
    if value is None:
        value = default
    try:
        array = np.asarray(value)
        if array.ndim != 1 or array.shape != (length,) or array.dtype.kind not in "iuf":
            raise ValueError
        array = np.asarray(array, dtype=float)
        if not np.all(np.isfinite(array)):
            raise ValueError
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must have {length} finite real entries.") from exc
    return array


def _ia_vector(value, name, minimum, default):
    if value is None:
        value = default
    if isinstance(value, (bool, np.bool_)) or isinstance(value, str):
        raise ValueError(f"{name} must contain finite real numbers.")
    try:
        array = np.asarray(value)
        if array.ndim > 1 or array.dtype.kind not in "iuf":
            raise ValueError
        array = np.atleast_1d(np.asarray(array, dtype=float))
        if len(array) < minimum or not np.all(np.isfinite(array)) or np.any(array[minimum:] != 0):
            raise ValueError
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            f"{name} needs at least {minimum} finite entries and zero trailing entries."
        ) from exc
    return array


def _binning(ntheta, low, high, defaults):
    n0, low0, high0 = defaults
    n = n0 if ntheta is None else ntheta
    low = low0 if low is None else low
    high = high0 if high is None else high
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, Integral) or n <= 0:
        raise ValueError("ntheta must be a positive integer.")
    low = _finite(low, "theta_min_arcmin")
    high = _finite(high, "theta_max_arcmin")
    if not 0 < low < high:
        raise ValueError("Require 0 < theta_min_arcmin < theta_max_arcmin.")
    if high > 10800.0:
        raise ValueError("theta_max_arcmin must not exceed 10800 (180 degrees).")
    return np.geomspace(low, high, int(n) + 1)


def _ell(ell):
    if ell is None:
        return None
    try:
        array = np.asarray(ell)
        if array.ndim != 1 or not array.size or array.dtype.kind not in "iuf":
            raise ValueError
        array = np.asarray(array, dtype=float)
        if np.any(~np.isfinite(array)) or np.any(array <= 0):
            raise ValueError
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("ell must be a nonempty 1D array of finite positive multipoles.") from exc
    return array


def _validate_controls(survey, theory, settings, threads, mnu, non_linear_emul,
                       baryon_sims, allsims, limber):
    if survey not in _SURVEYS:
        raise ValueError(f"survey={survey!r}. Choose from {surveys()}.")
    if theory not in _THEORIES:
        raise ValueError(f"theory={theory!r}. Choose from {_THEORIES}.")
    if settings not in _SETTINGS:
        raise ValueError(f"settings={settings!r}. Choose from {_SETTINGS}.")
    if isinstance(threads, (bool, np.bool_)) or not isinstance(threads, Integral) or threads <= 0:
        raise ValueError("threads must be a positive integer.")
    if isinstance(limber, (bool, np.bool_)):
        limber = int(limber)
    if not isinstance(limber, Integral) or limber not in (0, 1):
        raise ValueError("limber must be 0 or 1.")
    if _finite(mnu, "mnu") < 0:
        raise ValueError("mnu must be nonnegative.")
    if (isinstance(non_linear_emul, (bool, np.bool_))
            or not isinstance(non_linear_emul, Integral) or non_linear_emul not in (1, 2)):
        raise ValueError("non_linear_emul must be 1 or 2.")
    if baryon_sims is not None:
        if not isinstance(baryon_sims, str) or not re.fullmatch(r"[A-Za-z0-9_]+-[0-9]+", baryon_sims):
            raise ValueError("baryon_sims must be a simulation name-tag label.")
        if allsims is None and baryon_sims not in _BUILTIN_BARYONS:
            raise ValueError(f"Unknown built-in baryon_sims {baryon_sims!r}.")
    if allsims is not None and (not isinstance(allsims, str) or not allsims):
        raise ValueError("allsims must be a nonempty HDF5 path.")
    if allsims is not None:
        from pathlib import Path
        if baryon_sims is None or not Path(allsims).is_file():
            raise ValueError("An external allsims file requires a simulation label and an existing file.")
    return int(limber)


def _predict(kind, *, survey, theory, settings, threads, mnu, non_linear_emul,
             allsims, ntheta=None, theta_min_arcmin=None, theta_max_arcmin=None,
             ell=None, limber=0, omegam=0.30, omegab=0.04, H0=67.32,
             ns=0.96605, As_1e9=2.1, w=-1., w0pwa=None,
             baryon_sims=None, A1=None, A2=None, BTA=None,
             shear_photoz_bias=None, M=None, lens_photoz_bias=None,
             galaxy_bias_b1=None, galaxy_bias_b2=None, galaxy_bias_bmag=None,
             galaxy_bias_b3nl=None, galaxy_bias_bk=None):
    """Validate all inputs, install one fresh model, and read one observable."""
    limber = _validate_controls(survey, theory, settings, threads, mnu,
                                non_linear_emul, baryon_sims, allsims, limber)
    real = ((survey != "romanfourier") if kind == "datavector"
            else kind in ("xi", "gamma_t", "w_theta"))
    if real and survey == "romanfourier":
        raise ValueError("romanfourier has no real-space bins; use romanreal or a Fourier function.")
    from cosmolike_notebook_utils.camb_cosmology import _resolve_dark_energy
    w, w0pwa = _resolve_dark_energy(w, w0pwa, None)
    for name, value in (("omegam", omegam), ("omegab", omegab), ("H0", H0),
                        ("ns", ns), ("As_1e9", As_1e9)):
        if _finite(value, name) <= 0:
            raise ValueError(f"{name} must be positive.")
    if As_1e9 < 0.01:
        raise ValueError(
            "As_1e9 is in units of 1e-9 (10^9 * A_s); supply a value of at least 0.01."
        )
    if (omegam - omegab)*(H0/100.)**2 <= mnu*(3.046/3)**0.75/94.0708:
        raise ValueError("omegam, omegab, H0 and mnu must imply positive cold matter density.")
    if not real:
        ell = _ell(ell)
        if ell is None and survey != "romanfourier" and kind != "datavector":
            raise ValueError("ell is required for real-space surveys; romanfourier uses its 15 band centers by default.")
    from . import _synthetic_optical as opt
    sample, excluded, survey_edges = opt.inputs(survey)
    edges = (_binning(ntheta, theta_min_arcmin, theta_max_arcmin,
                      (len(survey_edges) - 1, survey_edges[0], survey_edges[-1]))
             if real else None)
    cl = _import_core()
    n_lens = sample["lens"].shape[1] - 1
    n_source = sample["sources"].shape[1] - 1
    lens_zero = np.zeros(n_lens)
    source_zero = np.zeros(n_source)
    a1 = _ia_vector(A1, "A1", 2, sample["A1"])
    a2 = _ia_vector(A2, "A2", 2, np.zeros(2))
    bta = _ia_vector(BTA, "BTA", 1, np.zeros(1))
    m = _vector(M, "M", n_source, sample.get("calibration", source_zero))
    source_dz = _vector(shear_photoz_bias, "shear_photoz_bias", n_source,
                        sample.get("dz_source", source_zero))
    lens_dz = _vector(lens_photoz_bias, "lens_photoz_bias", n_lens,
                      sample.get("dz_lens", lens_zero))
    b1 = _vector(galaxy_bias_b1, "galaxy_bias_b1", n_lens, sample["bias"])
    b2 = _vector(galaxy_bias_b2, "galaxy_bias_b2", n_lens, lens_zero)
    bmag = _vector(galaxy_bias_bmag, "galaxy_bias_bmag", n_lens, lens_zero)
    b3 = _vector(galaxy_bias_b3nl, "galaxy_bias_b3nl", n_lens, lens_zero)
    bk = _vector(galaxy_bias_bk, "galaxy_bias_bk", n_lens, lens_zero)
    if not np.any(b2 != 0) and (np.any(bk != 0) or
                                 (galaxy_bias_b3nl is not None and np.any(b3 != 0))):
        raise ValueError("Nonzero galaxy_bias_bk or galaxy_bias_b3nl requires nonzero galaxy_bias_b2.")
    resolved = opt.resolve_settings(settings)
    cosmology = opt.prediction_camb_parameters(resolved)
    cosmology.pop("wa", None)
    cosmology.update(omegam=omegam, omegab=omegab, H0=H0, ns=ns,
                As_1e9=As_1e9, w=w, w0pwa=w0pwa, mnu=mnu,
                settings=settings, non_linear_emul=non_linear_emul)
    if theory == "emulator":
        # Reject out-of-domain points or missing networks before clearing
        # a native survey. A successful call starts from a fresh survey.
        run = cl.run_emulator(**cosmology)
    else:
        run = cl.run_camb(**cosmology)
    run = cl.covariance.refine_power_tables(run, refinement=resolved.pk_k_refinement)

    opt.prepare_prediction(threads, sample, excluded, edges, settings=resolved)
    raw = cl.raw
    raw.init_adopt_limber_gg(adopt_limber_gg=limber if kind == "C_gg_tomo" else 0)
    raw.init_adopt_limber_gs(adopt_limber_gs=limber if kind in ("C_gs_tomo", "C_gs_tomo_limber") else 0)
    if hasattr(raw, "init_adopt_limber_ss"):
        raw.init_adopt_limber_ss(
            adopt_limber_ss=1 if kind == "C_ss_tomo_limber" else resolved.adopt_limber_ss,
        )
    raw.init_IA(ia_model=int(np.any(a2 != 0) or np.any(bta != 0)),
                ia_redshift_evolution=3, ia_code=0)
    # The native B3_PER_BIN convention is b3 = (315/32) b3nl.
    # BK uses (c/H0)^2 units. With B3_FROM_B1, b3 = b1 - 1.
    if galaxy_bias_b3nl is not None:
        raw.init_bias(bias_model=[0, 0, 0, 0, 0, 0])
    if baryon_sims is not None:
        raw.init_baryons_contamination(baryon_sims, allsims)
    cl.set_cosmology(run)
    raw.set_nuisance_bias(B1=b1, B2=b2, B_MAG=bmag, B3nl=b3, BK=bk)
    raw.set_nuisance_ia(A1=a1, A2=a2, B_TA=bta)
    raw.set_nuisance_clustering_photoz(bias=lens_dz)
    raw.set_nuisance_shear_photoz(bias=source_dz)
    raw.set_nuisance_shear_calib(M=m)
    # Native predictions precede calibration. Apply each (1 + m) source leg
    # directly, matching the likelihood data vectors.
    if kind == "xi":
        plus, minus = raw.xi_pm_tomo()
        factor = np.outer(1 + m, 1 + m)
        return raw.get_binning_real_space(), plus * factor, minus * factor
    if kind == "gamma_t":
        return raw.get_binning_real_space(), raw.w_gammat_tomo() * (1 + m)
    if kind == "w_theta":
        return raw.get_binning_real_space(), raw.w_gg_tomo()
    if kind == "datavector":
        scale = None if real else np.asarray(raw.get_binning_fourier_space()).ravel()
        return opt.optical_blocks(m, scale).ravel()
    if ell is None:
        ell = np.asarray(raw.get_binning_fourier_space()).ravel()
    if kind == "C_ss_tomo_limber":
        ee, bb = raw.C_ss_tomo_limber(ell)
        factor = np.outer(1 + m, 1 + m)
        ee = ee * factor
        bb = bb * factor
        i, j = np.triu_indices(n_source, k=1)
        ee[:, j, i] = ee[:, i, j]
        bb[:, j, i] = bb[:, i, j]
        return ee, bb
    if kind == "C_gs_tomo_limber":
        return raw.C_gs_tomo_limber(ell) * (1 + m)
    if kind == "C_gs_tomo":
        return (raw.C_gs_tomo_limber(ell) if limber else raw.C_gs_tomo(ell)) * (1 + m)
    if kind == "C_gg_tomo":
        return raw.C_gg_tomo_limber(ell) if limber else raw.C_gg_tomo(ell)
    raise AssertionError(kind)


def xi(
    ntheta=None,  # number of angular bins
    theta_min_arcmin=None,  # lowest angular edge in arcmin
    theta_max_arcmin=None,  # highest angular edge in arcmin
    omegam=0.30,  # matter density today
    omegab=0.04,  # baryon density today
    H0=67.32,  # Hubble constant in km/s/Mpc
    ns=0.96605,  # scalar spectral tilt
    As_1e9=2.1,  # primordial amplitude times 10^9
    w=-1.,  # present dark-energy equation of state
    w0pwa=None,  # w + wa; None selects constant w and wa=0
    A1=None,  # NLA amplitude and redshift slope
    A2=None,  # TATT tidal-torquing amplitude and slope
    BTA=None,  # TATT density-weighting amplitude; a scalar is accepted
    shear_photoz_bias=None,  # source photo-z shifts
    M=None,  # source shear calibration, applied directly as 1+M
    baryon_sims=None,  # hydro simulation label or None
    *,
    survey="lssty1",  # synthetic survey name
    theory="camb",  # power-table backend
    settings="mcmc",  # named numerical accuracy preset
    threads=4,  # positive OpenMP thread count
    mnu=0.06,  # neutrino mass sum in eV
    non_linear_emul=2,  # nonlinear power option
    allsims=None,  # optional external baryon HDF5 path
):
    """Return (theta, xi_plus, xi_minus)."""
    return _predict("xi", **locals())


def gamma_t(
    ntheta=None,  # number of angular bins
    theta_min_arcmin=None,  # lowest angular edge in arcmin
    theta_max_arcmin=None,  # highest angular edge in arcmin
    omegam=0.30,  # matter density today
    omegab=0.04,  # baryon density today
    H0=67.32,  # Hubble constant in km/s/Mpc
    ns=0.96605,  # scalar spectral tilt
    As_1e9=2.1,  # primordial amplitude times 10^9
    w=-1.,  # present dark-energy equation of state
    w0pwa=None,  # w + wa; None selects constant w and wa=0
    A1=None,  # NLA amplitude and redshift slope
    A2=None,  # TATT tidal-torquing amplitude and slope
    BTA=None,  # TATT density-weighting amplitude; a scalar is accepted
    shear_photoz_bias=None,  # source photo-z shifts
    M=None,  # source shear calibration, applied directly as 1+M
    lens_photoz_bias=None,  # lens photo-z shifts
    galaxy_bias_b1=None,  # linear bias per lens bin
    galaxy_bias_b2=None,  # quadratic bias per lens bin
    galaxy_bias_bmag=None,  # magnification bias per lens bin
    galaxy_bias_b3nl=None,  # third-order nonlocal bias per lens bin
    galaxy_bias_bk=None,  # derivative bias per lens bin in (c/H0)^2 units
    baryon_sims=None,  # hydro simulation label or None
    *,
    survey="lssty1",  # synthetic survey name
    theory="camb",  # power-table backend
    settings="mcmc",  # named numerical accuracy preset
    threads=4,  # positive OpenMP thread count
    mnu=0.06,  # neutrino mass sum in eV
    non_linear_emul=2,  # nonlinear power option
    allsims=None,  # optional external baryon HDF5 path
):
    """Return (theta, tangential shear)."""
    return _predict("gamma_t", **locals())


def w_theta(
    ntheta=None,  # number of angular bins
    theta_min_arcmin=None,  # lowest angular edge in arcmin
    theta_max_arcmin=None,  # highest angular edge in arcmin
    omegam=0.30,  # matter density today
    omegab=0.04,  # baryon density today
    H0=67.32,  # Hubble constant in km/s/Mpc
    ns=0.96605,  # scalar spectral tilt
    As_1e9=2.1,  # primordial amplitude times 10^9
    w=-1.,  # present dark-energy equation of state
    w0pwa=None,  # w + wa; None selects constant w and wa=0
    lens_photoz_bias=None,  # lens photo-z shifts
    galaxy_bias_b1=None,  # linear bias per lens bin
    galaxy_bias_b2=None,  # quadratic bias per lens bin
    galaxy_bias_bmag=None,  # magnification bias per lens bin
    galaxy_bias_b3nl=None,  # third-order nonlocal bias per lens bin
    galaxy_bias_bk=None,  # derivative bias per lens bin in (c/H0)^2 units
    baryon_sims=None,  # hydro simulation label or None
    *,
    survey="lssty1",  # synthetic survey name
    theory="camb",  # power-table backend
    settings="mcmc",  # named numerical accuracy preset
    threads=4,  # positive OpenMP thread count
    mnu=0.06,  # neutrino mass sum in eV
    non_linear_emul=2,  # nonlinear power option
    allsims=None,  # optional external baryon HDF5 path
):
    """Return (theta, galaxy clustering)."""
    return _predict("w_theta", **locals())


def C_ss_tomo_limber(
    ell=None,  # multipoles; romanfourier defaults to 15 centers
    omegam=0.30,  # matter density today
    omegab=0.04,  # baryon density today
    H0=67.32,  # Hubble constant in km/s/Mpc
    ns=0.96605,  # scalar spectral tilt
    As_1e9=2.1,  # primordial amplitude times 10^9
    w=-1.,  # present dark-energy equation of state
    w0pwa=None,  # w + wa; None selects constant w and wa=0
    A1=None,  # NLA amplitude and redshift slope
    A2=None,  # TATT tidal-torquing amplitude and slope
    BTA=None,  # TATT density-weighting amplitude; a scalar is accepted
    shear_photoz_bias=None,  # source photo-z shifts
    M=None,  # source shear calibration, applied directly as 1+M
    baryon_sims=None,  # hydro simulation label or None
    *,
    survey="lssty1",  # synthetic survey name
    theory="camb",  # power-table backend
    settings="mcmc",  # named numerical accuracy preset
    threads=4,  # positive OpenMP thread count
    mnu=0.06,  # neutrino mass sum in eV
    non_linear_emul=2,  # nonlinear power option
    allsims=None,  # optional external baryon HDF5 path
):
    """Return (C_EE, C_BB)."""
    return _predict("C_ss_tomo_limber", **locals())


def C_gs_tomo_limber(
    ell=None,  # multipoles; romanfourier defaults to 15 centers
    omegam=0.30,  # matter density today
    omegab=0.04,  # baryon density today
    H0=67.32,  # Hubble constant in km/s/Mpc
    ns=0.96605,  # scalar spectral tilt
    As_1e9=2.1,  # primordial amplitude times 10^9
    w=-1.,  # present dark-energy equation of state
    w0pwa=None,  # w + wa; None selects constant w and wa=0
    A1=None,  # NLA amplitude and redshift slope
    A2=None,  # TATT tidal-torquing amplitude and slope
    BTA=None,  # TATT density-weighting amplitude; a scalar is accepted
    shear_photoz_bias=None,  # source photo-z shifts
    M=None,  # source shear calibration, applied directly as 1+M
    lens_photoz_bias=None,  # lens photo-z shifts
    galaxy_bias_b1=None,  # linear bias per lens bin
    galaxy_bias_b2=None,  # quadratic bias per lens bin
    galaxy_bias_bmag=None,  # magnification bias per lens bin
    galaxy_bias_b3nl=None,  # third-order nonlocal bias per lens bin
    galaxy_bias_bk=None,  # derivative bias per lens bin in (c/H0)^2 units
    baryon_sims=None,  # hydro simulation label or None
    *,
    survey="lssty1",  # synthetic survey name
    theory="camb",  # power-table backend
    settings="mcmc",  # named numerical accuracy preset
    threads=4,  # positive OpenMP thread count
    mnu=0.06,  # neutrino mass sum in eV
    non_linear_emul=2,  # nonlinear power option
    allsims=None,  # optional external baryon HDF5 path
):
    """Return the Limber galaxy-shear spectrum."""
    return _predict("C_gs_tomo_limber", limber=1, **locals())


def C_gs_tomo(
    ell=None,  # multipoles; romanfourier defaults to 15 centers
    limber=0,  # 0 non-Limber, 1 Limber
    omegam=0.30,  # matter density today
    omegab=0.04,  # baryon density today
    H0=67.32,  # Hubble constant in km/s/Mpc
    ns=0.96605,  # scalar spectral tilt
    As_1e9=2.1,  # primordial amplitude times 10^9
    w=-1.,  # present dark-energy equation of state
    w0pwa=None,  # w + wa; None selects constant w and wa=0
    A1=None,  # NLA amplitude and redshift slope
    A2=None,  # TATT tidal-torquing amplitude and slope
    BTA=None,  # TATT density-weighting amplitude; a scalar is accepted
    shear_photoz_bias=None,  # source photo-z shifts
    M=None,  # source shear calibration, applied directly as 1+M
    lens_photoz_bias=None,  # lens photo-z shifts
    galaxy_bias_b1=None,  # linear bias per lens bin
    galaxy_bias_b2=None,  # quadratic bias per lens bin
    galaxy_bias_bmag=None,  # magnification bias per lens bin
    galaxy_bias_b3nl=None,  # third-order nonlocal bias per lens bin
    galaxy_bias_bk=None,  # derivative bias per lens bin in (c/H0)^2 units
    baryon_sims=None,  # hydro simulation label or None
    *,
    survey="lssty1",  # synthetic survey name
    theory="camb",  # power-table backend
    settings="mcmc",  # named numerical accuracy preset
    threads=4,  # positive OpenMP thread count
    mnu=0.06,  # neutrino mass sum in eV
    non_linear_emul=2,  # nonlinear power option
    allsims=None,  # optional external baryon HDF5 path
):
    """Return the non-Limber or Limber galaxy-shear spectrum."""
    return _predict("C_gs_tomo", **locals())


def C_gg_tomo(
    ell=None,  # multipoles; romanfourier defaults to 15 centers
    limber=0,  # 0 non-Limber, 1 Limber
    omegam=0.30,  # matter density today
    omegab=0.04,  # baryon density today
    H0=67.32,  # Hubble constant in km/s/Mpc
    ns=0.96605,  # scalar spectral tilt
    As_1e9=2.1,  # primordial amplitude times 10^9
    w=-1.,  # present dark-energy equation of state
    w0pwa=None,  # w + wa; None selects constant w and wa=0
    lens_photoz_bias=None,  # lens photo-z shifts
    galaxy_bias_b1=None,  # linear bias per lens bin
    galaxy_bias_b2=None,  # quadratic bias per lens bin
    galaxy_bias_bmag=None,  # magnification bias per lens bin
    galaxy_bias_b3nl=None,  # third-order nonlocal bias per lens bin
    galaxy_bias_bk=None,  # derivative bias per lens bin in (c/H0)^2 units
    baryon_sims=None,  # hydro simulation label or None
    *,
    survey="lssty1",  # synthetic survey name
    theory="camb",  # power-table backend
    settings="mcmc",  # named numerical accuracy preset
    threads=4,  # positive OpenMP thread count
    mnu=0.06,  # neutrino mass sum in eV
    non_linear_emul=2,  # nonlinear power option
    allsims=None,  # optional external baryon HDF5 path
):
    """Return the non-Limber or Limber galaxy-clustering spectrum."""
    return _predict("C_gg_tomo", **locals())


def datavector(
    survey="lssty1",  # synthetic survey name
    *,
    omegam=0.30,  # matter density today
    omegab=0.04,  # baryon density today
    H0=67.32,  # Hubble constant in km/s/Mpc
    ns=0.96605,  # scalar spectral tilt
    As_1e9=2.1,  # primordial amplitude times 10^9
    w=-1.,  # present dark-energy equation of state
    w0pwa=None,  # w + wa; None selects constant w and wa=0
    A1=None,  # NLA amplitude and redshift slope
    A2=None,  # TATT tidal-torquing amplitude and slope
    BTA=None,  # TATT density-weighting amplitude
    shear_photoz_bias=None,  # source photo-z shifts
    M=None,  # source shear calibration
    lens_photoz_bias=None,  # lens photo-z shifts
    galaxy_bias_b1=None,  # linear bias per lens bin
    galaxy_bias_b2=None,  # quadratic bias per lens bin
    galaxy_bias_bmag=None,  # magnification bias per lens bin
    galaxy_bias_b3nl=None,  # third-order nonlocal bias per lens bin
    galaxy_bias_bk=None,  # derivative bias per lens bin
    baryon_sims=None,  # hydro simulation label or None
    theory="camb",  # power-table backend
    settings="mcmc",  # named numerical accuracy preset
    threads=4,  # positive OpenMP thread count
    mnu=0.06,  # neutrino mass sum in eV
    non_linear_emul=2,  # nonlinear power option
    allsims=None,  # optional external baryon HDF5 path
):
    """Return the full optical prediction in covariance row order."""
    return _predict("datavector", **locals())


def covariance(*, survey="lssty1", settings="mcmc", threads=4):
    """Return the full synthetic survey forecast archive."""
    _validate_controls(survey, "camb", settings, threads, 0.06, 2, None, None, 0)
    _import_core()
    from . import _synthetic_optical as opt
    return opt.covariance(survey, settings, threads)


def fisher(*, survey="lssty1", settings="mcmc", threads=4):
    """Return the full-space Fisher forecast and bounded draws."""
    _validate_controls(survey, "camb", settings, threads, 0.06, 2, None, None, 0)
    _import_core()
    from . import _synthetic_optical as opt
    return opt.fisher(survey, settings, threads)
