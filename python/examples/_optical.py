"""The LSST Y1 and Roman three-probe examples.

The project's MCMC settings govern the prediction. The covariance is a
separate calculation at a fixed fiducial model. They share the survey's
redshift samples, measurement order and bin boundaries.

The noise inputs (per-bin densities and shape dispersion)
come from one helper, _noise_inputs, so the covariance and the archive
hold the same values.

A survey is a dictionary that the script builds (roman_survey builds the
Roman ones). Its keys:
  name, area                = survey label and area in square degrees;
  sigma_e                   = shape dispersion per ellipticity component;
  lens, sources             = n(z) tables [n_z, n_bin + 1] with cell-center
                              redshifts in column 0;
  bias                      = linear galaxy bias b1 per lens bin; its length
                              sets the number of lens and source bins;
  A1                        = NLA [amplitude, redshift slope];
  lens_density,
  source_density            = total densities per square arcminute;
  cov_radial                = non-Limber radial boost of the covariance;
  zmax                      = largest redshift of the covariance integrals;
  lmax                      = largest multipole of the real-space sums;
  dz_lens, dz_source,
  calibration               = optional photo-z shifts and shear calibration
                              m per bin (zero when absent).

theta_edges selects the space: angular bin edges in arcminutes for real
space, or None for Fourier bandpowers.

How to read this module
-----------------------
The survey scripts write the stages out in compute(); the functions
here are the stages:
  1. the mean, at POINT with the settings of PredictionSettings
     (REAL_SPACE or FOURIER): prepare_prediction resets the native model,
     cl.run_camb(**prediction_camb_parameters(settings)) runs CAMB,
     cl.covariance.refine_power_tables adds pk_k_refinement log-k
     nodes, cl.set_cosmology installs the run, and
     prediction_observables reads the spectra or correlations;
  2. the covariance, at COSMOLOGY of _common.py: prepare_covariance
     resets the native model, cl.run_camb with the keywords of
     covariance_camb_parameters runs CAMB at the covariance sampling,
     refine_power_tables adds the covariance's power_refinement,
     cl.set_cosmology installs the run, and covariance_observables
     projects the Gaussian, SSC and cNG terms;
  3. package_archive joins both into the archive.
prediction and forecast_covariance run stage 1 or 2 in one call, and
three_probes runs all three. With --debug, a script records each run
between cl.set_cosmology and the observables (_common.record_comparison).

Run a script from the repository root, for example:

    python python/examples/lsst_y1_3x2pt.py --threads 4 --output lsst_y1.npz
"""

from dataclasses import asdict, dataclass, replace
from numbers import Integral, Real

import numpy as np
import cosmolike_core as cl
from cosmolike_notebook_utils.covariance.forecast import compute_forecast

from _common import (
    COSMOLOGY, covariance_camb_parameters, initialize_optical,
    mcmc_camb_parameters, set_optical_nuisance,
)


# The parameter point of the three projects' evaluation examples, where
# the MCMC model is evaluated (H0 in km/s/Mpc, mnu in eV, As_1e9 =
# 10^9 A_s). The synthetic histograms are generated locally.
POINT = dict(
    omegam=0.30,
    omegab=0.04,
    H0=67.32,
    ns=0.96605,
    As_1e9=2.1,
    mnu=0.06,
    w=-1.,
    wa=0.,
)


@dataclass(frozen=True, kw_only=True)
class PredictionSettings:
    """Numerical settings of the mean, as in the projects' MCMC likelihoods.

    frozen=True makes an instance read-only: dataclasses.replace returns
    a changed copy. kw_only=True requires every field by name.

    Fields:
      accuracy_boost       = global native grid multiplier in [1, 1024];
                             it is also CLAccuracyBoost of the CAMB
                             tables (k and redshift nodes).
      internal_accuracyboost = positive fraction of the internal FAST-PT
          grid, before the global scaling.
      integration_accuracy = signed native quadrature level in
                             [-126, 126]; the rules read its absolute
                             value.

      nonlimber_boost      = multiplier of the 512-node radial grid of
                             FKEM, the non-Limber galaxy calculation;
                             times accuracy_boost it must lie in
                             [32/512, 1024].
      nonlimber_zmax       = largest redshift of that grid, in [4, 40].
      nonlimber_lmax       = largest multipole that FKEM corrects, at
                             least 32 and in real space at most the
                             survey's lmax.
      gg_tolerance,
      gs_tolerance         = early-exit tolerances of the non-Limber
                             sums of clustering and galaxy-shear.

      pk_z_refinement      = positive integer multiplying the redshift
                             nodes of the power tables only.
      pk_k_refinement      = log-k intervals replacing each CAMB
                             interval (refine_power_tables); 1 keeps
                             the CAMB grid.
      kmax                 = largest CAMB wavenumber in 1/Mpc.

    REAL_SPACE, for LSST Y1 and Roman real space, keeps the defaults.
    FOURIER, for Roman Fourier, sets accuracy_boost = 2,
    nonlimber_boost = 4, nonlimber_zmax = 5, gg_tolerance = 0.002,
    gs_tolerance = 0.01, pk_z_refinement = 2 and kmax = 20.
    """

    accuracy_boost: float = 1.
    internal_accuracyboost: float = 1.
    integration_accuracy: int = 0
    nonlimber_boost: float = 1.
    nonlimber_zmax: float = 4.5
    nonlimber_lmax: int = 225
    gg_tolerance: float = 0.001
    gs_tolerance: float = 0.0002
    pk_z_refinement: int = 1
    pk_k_refinement: int = 1
    kmax: float = 10.

    def __post_init__(self):
        """Refuse a value outside the native range before any native call.

        The dataclass calls this method after it sets the fields. A bool
        and np.timedelta64 count as numbers in Python and NumPy, so the
        checks refuse them by name.

        Raises:
          ValueError naming the field, its value and the allowed range.
        """
        bounds = {
            "accuracy_boost": (1., 1024.),
            "internal_accuracyboost": (0., np.inf),
            "nonlimber_boost": (0., np.inf),
            "nonlimber_zmax": (4., 40.),
            "gg_tolerance": (0., np.inf),
            "gs_tolerance": (0., np.inf),
            "kmax": (0., np.inf),
        }
        for name, (lower, upper) in bounds.items():
            value = getattr(self, name)
            if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
                    or not np.isfinite(value) or not lower <= value <= upper):
                raise ValueError(
                    f"{name}={value!r} is out of range. "
                    f"Supply a finite real value in [{lower}, {upper}]."
                )
        integer_bounds = {
            "integration_accuracy": (-126, 126),
            "nonlimber_lmax": (32, 2**31-1),
            "pk_z_refinement": (1, 2**31-1),
            "pk_k_refinement": (1, 2**31-1),
        }
        for name, (lower, upper) in integer_bounds.items():
            value = getattr(self, name)
            if (isinstance(value, (bool, np.bool_, np.timedelta64))
                    or not isinstance(value, Integral) or not lower <= value <= upper):
                raise ValueError(
                    f"{name}={value!r} is invalid. "
                    f"Supply an integer from {lower} to {upper}."
                )
        factor = self.nonlimber_boost*self.accuracy_boost
        if not 32./512. <= factor <= 1024.:
            raise ValueError(
                f"nonlimber_boost * accuracy_boost = {factor} is out of range. "
                "Choose a total non-Limber boost from 32/512 to 1024."
            )
        for name in ("internal_accuracyboost", "kmax"):
            value = getattr(self, name)
            if not 0. < value:
                raise ValueError(f"{name}={value!r} must be positive.")


REAL_SPACE = PredictionSettings()
FOURIER = PredictionSettings(
    accuracy_boost=2.,
    nonlimber_boost=4.,
    nonlimber_zmax=5.,
    gg_tolerance=0.002,
    gs_tolerance=0.01,
    pk_z_refinement=2,
    kmax=20.,
)


def resolve_prediction_settings(
    theta_edges,  # real-space bin edges, or None for Fourier space
    settings=None,  # default selection by measurement space
    **overrides,  # explicit replacements for the selected settings
):
    """Return the mean's settings: the space default or a given set, with overrides.

    Arguments:
      theta_edges = real-space angular edges in arcminutes, or None for
                    Fourier space; it selects REAL_SPACE or FOURIER.
      settings    = PredictionSettings to use instead of that default
                    (default: None).
      overrides   = field values that replace those of the selected
                    settings, checked again by __post_init__.

    Returns:
      A PredictionSettings instance. REAL_SPACE and FOURIER never change.

    Raises:
      TypeError for settings of another type or an unknown field name;
      ValueError for an invalid value.
    """
    if settings is None:
        settings = FOURIER if theta_edges is None else REAL_SPACE
    if not isinstance(settings, PredictionSettings):
        raise TypeError(
            f"settings={settings!r} must be a PredictionSettings instance."
        )
    return replace(settings, **overrides)


def prediction_camb_parameters(settings):
    """Return the cl.run_camb keywords of the mean at POINT.

    Arguments:
      settings = PredictionSettings; accuracy_boost, pk_z_refinement and
                 kmax enter the CAMB call.

    Returns:
      The dictionary of _common.mcmc_camb_parameters for POINT.
    """
    return mcmc_camb_parameters(
        cosmology=POINT,
        accuracy_boost=settings.accuracy_boost,
        pk_z_refinement=settings.pk_z_refinement,
        kmax=settings.kmax,
    )


def roman_sample(
    z0,  # scale of the parent redshift distribution
    alpha,  # high-redshift cutoff exponent
    scatter,  # photometric redshift scatter
):
    """Split an analytic galaxy population into eight photo-z bins of equal counts.

    Arguments:
      z0      = positive scale redshift of the Smail parent distribution
                z^2 exp[-(z/z0)^alpha].
      alpha   = positive exponent of its high-redshift cutoff.
      scatter = photo-z scatter sigma_z0; the width at redshift z is
                sigma_z0 (1 + z).

    Returns:
      Array [400, 9]: the cell centers z = 0.005, 0.015, ..., 3.995, then
      eight n(z) columns, each normalized to integrate to one.
    """
    return cl.analytic_nz.smail_tomographic_nz(
        z_grid=np.arange(
            0.005,
            4.0,
            0.01,
        ),
        z0=z0,
        alpha=alpha,
        sigma_z0=scatter,
        n_equal_bins=8,
    )


def _left_edges(sample):
    """Convert cell-center redshifts to the left edges the likelihoods read.

    The analytic tables list each density at its cell center z_mid. The
    prediction reads n(z) as the project likelihoods do (zmid_convention
    0): the first column holds the left edge z_low of each cell, with the
    same density. The grid must be uniform and start at dz/2, so the left
    edges start at z = 0. The second check confirms that z_low + dz/2
    recovers every center.

    Arguments:
      sample = array [n_z, n_bin + 1] with cell centers in column 0.

    Returns:
      A copy with the same densities and the left edges in column 0.

    Raises:
      AssertionError when the spacing is not uniform to a relative 1e-11
      or the first center is not dz/2.
    """
    result = sample.copy()
    dz = np.diff(sample[:, 0])
    np.testing.assert_allclose(
        dz,
        dz[0],
        rtol=1.e-11,
    )
    result[:, 0] = np.arange(len(sample)) * dz[0]
    np.testing.assert_allclose(
        result[:, 0] + dz[0]/2,
        sample[:, 0],
        rtol=1.e-11,
    )
    return result


def prepare_prediction(
    threads,  # OpenMP worker count
    survey,  # redshift samples and survey parameters
    excluded=(),  # lens-source pairs absent from the measurement
    theta_edges=None,  # real-space bin edges, or None for Fourier space
    *,
    settings,  # mean-model numerical settings
):
    """Reset the native model and install the survey of the MCMC mean.

    This is the first step of the mean. The caller then runs
    cl.run_camb(**prediction_camb_parameters(settings)), refines the
    tables with settings.pk_k_refinement, installs them with
    cl.set_cosmology and calls prediction_observables.

    Arguments:
      threads     = positive OpenMP worker count.
      survey      = survey dictionary (module docstring).
      excluded    = (lens, source) pairs, counted from 0, left out of the
                    galaxy-shear rows.
      theta_edges = angular edges in arcminutes, or None for the Fourier
                    bands: 15 logarithmic bins from 30 to 4000.
      settings    = PredictionSettings of the mean.

    Raises:
      ValueError in real space when settings.nonlimber_lmax exceeds
      survey["lmax"], before the native model changes.

    Side effects:
      Clears the native model and installs the survey, binning,
      non-Limber settings, samples (as left cell edges), NLA and bias
      models. No cosmology is installed.
    """
    raw = cl.raw
    fourier = theta_edges is None
    if not fourier and settings.nonlimber_lmax > survey["lmax"]:
        raise ValueError(
            f"nonlimber_lmax={settings.nonlimber_lmax} exceeds the survey's "
            f"lmax={survey['lmax']}. Lower the non-Limber cap."
        )
    cl.initialize(
        n_threads=threads,
        accuracy_boost=settings.accuracy_boost,
        internal_accuracyboost=settings.internal_accuracyboost,
        integration_accuracy=settings.integration_accuracy,
    )
    raw.init_probes(possible_probes="3x2pt")
    raw.init_survey_parameters(
        surveyname=survey["name"],
        area=survey["area"],
        sigma_e=survey["sigma_e"],
    )
    raw.init_cosmo_runmode(is_linear=False)
    # Fourier space: 15 logarithmic multipole bins from 30 to 4000, with
    # the same upper limit for shear. Real space: logarithmic angular bins
    # and the largest multipole of the native Legendre sums.
    if fourier:
        raw.init_binning_fourier(
            nells=15,
            lmin=30,
            lmax=4000,
            lmax_shear=4000,
        )
    else:
        raw.init_binning(
            ntheta_bins=len(theta_edges)-1,
            theta_min_arcmin=theta_edges[0],
            theta_max_arcmin=theta_edges[-1],
        )
        raw.init_ntable_lmax(lmax=survey["lmax"])

    # Both galaxy probes use FKEM at low multipoles. The denser Roman
    # Fourier grid extends to z=5 and has no early exit in ell.
    raw.init_nonlimber_accuracy_boost(nonlimber_boost=settings.nonlimber_boost)
    raw.init_nonlimber_zmax(zmax=settings.nonlimber_zmax)
    raw.init_lmax_nonlimber(lmax=settings.nonlimber_lmax)
    raw.init_nonlimber_tolerance(
        gg_tol=settings.gg_tolerance,
        gs_tol=settings.gs_tolerance,
    )
    raw.init_adopt_limber_gg(adopt_limber_gg=0)
    raw.init_adopt_limber_gs(adopt_limber_gs=0)
    # The likelihoods read n(z) with a cubic spline (interpolation_type 0)
    # and left cell edges (zmid_convention 0); _left_edges converts the
    # analytic tables to that convention.
    raw.init_photoz_conventions(interpolation_type=0, zmid_convention=0)
    if excluded:
        # The native call takes the pairs flattened: lens, source, lens, ...
        excluded_pairs = np.asarray(excluded, dtype=np.int32).ravel()
        raw.init_ggl_exclude(excluded_pairs)
    bin_count = len(survey["bias"])
    raw.init_lens_sample_size(Ntomo=bin_count)
    raw.init_source_sample_size(Ntomo=bin_count)
    raw.set_lens_sample(nofz=_left_edges(survey["lens"]))
    raw.set_source_sample(nofz=_left_edges(survey["sources"]))
    raw.init_ntomo_powerspectra()
    # NLA (ia_model 0) with one power law in redshift for all source bins
    # (ia_redshift_evolution 3), evaluated with the C FAST-PT (ia_code 0).
    raw.init_IA(
        ia_model=0,
        ia_redshift_evolution=3,
        ia_code=0,
    )
    # One code per bias term: b1, b2, bs2, b3, magnification bias and bK.
    # Code 0 reads one value per lens bin; code 1 in the b3 slot derives
    # b3 = b1 - 1.
    raw.init_bias(bias_model=[
        0,
        0,
        0,
        1,
        0,
        0,
    ])


def prediction_observables(
    survey,  # redshift samples and survey parameters
    theta_edges=None,  # real-space bin edges, or None for Fourier space
):
    """Set the survey's nuisance values and read the mean in the MCMC row order.

    Call it after cl.set_cosmology. Shear calibration multiplies each
    source leg by (1 + m).

    Arguments:
      survey      = survey dictionary (module docstring).
      theta_edges = angular edges in arcminutes, or None for Fourier space.

    Returns:
      (signal, scale):
        signal = array [n_row, n_scale]: one row per spectrum, shear
                 pairs i <= j first (xi+ then xi- in real space), then
                 the measured (lens, source) pairs, then the lens autos;
                 dimensionless;
        scale  = array [n_scale]: the multipole band centers, or the
                 area-weighted angular bin centers in arcminutes.

    Side effects:
      Replaces the native bias, alignment, photo-z and calibration
      parameters.
    """
    raw = cl.raw
    fourier = theta_edges is None
    bin_count = len(survey["bias"])
    zero = np.zeros(bin_count)
    raw.set_nuisance_bias(
        B1=survey["bias"],
        B2=zero,
        B_MAG=zero,
        B3nl=zero,
        BK=zero,
    )
    raw.set_nuisance_ia(
        A1=survey["A1"],
        A2=np.zeros(2),
        B_TA=np.zeros(1),
    )
    # dict.get returns the zero array when the survey omits a shift or
    # calibration.
    raw.set_nuisance_clustering_photoz(bias=survey.get("dz_lens", zero))
    raw.set_nuisance_shear_photoz(bias=survey.get("dz_source", zero))
    calibration = survey.get("calibration", zero)
    raw.set_nuisance_shear_calib(M=calibration)

    # The raw spectra and angular correlations precede shear calibration.
    # Each source leg contributes one (1 + m) factor. Point masses vanish
    # at these parameter points.
    if fourier:
        scale = np.asarray(raw.get_binning_fourier_space()).ravel()
        shear = [raw.C_ss_tomo_limber(scale)[0]]
        galaxy_shear = raw.C_gs_tomo(scale)
        galaxy_clustering = raw.C_gg_tomo(scale)
    else:
        # Area-weighted center of each annulus: the mean angle over the
        # annulus area, (2/3)(t2^3 - t1^3)/(t2^2 - t1^2) for edges t1, t2.
        scale = (2./3.) * np.diff(theta_edges**3) / np.diff(theta_edges**2)
        shear = raw.xi_pm_tomo()
        galaxy_shear = raw.w_gammat_tomo()
        galaxy_clustering = raw.w_gg_tomo()
    # np.triu_indices lists the source pairs i <= j row by row, the order
    # of the shear rows. gs_bins lists the measured (lens, source) pairs
    # after the exclusions; .T splits its two columns.
    source_first, source_second = np.triu_indices(bin_count)
    lens_bin, source_bin = np.asarray(raw.gs_bins(), dtype=int).T
    galaxy_bin = np.arange(bin_count)
    # Indexing [:, first, second] picks one column per bin pair; .T then
    # makes one row per pair with the scale index running along the row.
    blocks = []
    for shear_spectrum in shear:
        blocks.append((shear_spectrum[:, source_first, source_second]
                       * ((1+calibration[source_first])
                          *(1+calibration[source_second]))).T)
    blocks.append((galaxy_shear[:, lens_bin, source_bin]
                   * (1+calibration[source_bin])).T)
    blocks.append(galaxy_clustering[:, galaxy_bin, galaxy_bin].T)
    return np.concatenate(blocks), scale


def prediction(
    threads,  # OpenMP worker count
    survey,  # redshift samples and survey parameters
    excluded=(),  # lens-source pairs absent from the measurement
    theta_edges=None,  # real-space bin edges, or None for Fourier space
    *,
    settings=None,  # real- or Fourier-space numerical settings
    **overrides,  # explicit replacements for the selected settings
):
    """Evaluate the real- or Fourier-space model in the MCMC row order.

    One call runs the whole mean: prepare_prediction, cl.run_camb,
    refine_power_tables, cl.set_cosmology and prediction_observables.

    Arguments:
      threads, survey, excluded and theta_edges as in prepare_prediction;
      settings and overrides as in resolve_prediction_settings.

    Returns:
      (signal, scale, tables): the two arrays of prediction_observables
      and run.tables, the read-only mapping of the ten installed CAMB
      tables after the k refinement.

    Side effects:
      Resets the native model and leaves the mean installed.
    """
    settings = resolve_prediction_settings(theta_edges, settings, **overrides)
    prepare_prediction(
        threads=threads,
        survey=survey,
        excluded=excluded,
        theta_edges=theta_edges,
        settings=settings,
    )
    run = cl.run_camb(**prediction_camb_parameters(settings))
    run = cl.covariance.refine_power_tables(run, refinement=settings.pk_k_refinement)
    cl.set_cosmology(run)
    signal, scale = prediction_observables(survey=survey, theta_edges=theta_edges)
    return signal, scale, run.tables


def _noise_inputs(survey):
    """Assign the same per-bin number densities to the covariance and archive.

    Each bin receives an equal share of the survey's total lens or
    source density, a simplification of these synthetic surveys, and every
    source bin has the survey's shape dispersion.

    Arguments:
      survey = survey dictionary (module docstring).

    Returns:
      (lens_density, source_density, sigma): three arrays [n_bin], the
      densities in galaxies per square arcminute and the shape dispersion
      per ellipticity component. n_bin = len(survey["bias"]) for both
      samples.
    """
    bin_count = len(survey["bias"])
    lens_density = np.full(bin_count, survey["lens_density"] / bin_count)
    source_density = np.full(bin_count, survey["source_density"] / bin_count)
    sigma = np.full(bin_count, survey["sigma_e"])
    return lens_density, source_density, sigma


def prepare_covariance(
    threads,  # OpenMP worker count
    survey,  # samples and noise settings for the fixed forecast
):
    """Reset the native model for the fixed covariance and return its resolution.

    The covariance is a separate model at COSMOLOGY: massless neutrinos,
    zero intrinsic alignment and the unshifted analytic samples. The
    caller then runs cl.run_camb(**covariance_camb_parameters(COSMOLOGY)),
    refines the tables with accuracy["power_refinement"], installs them
    with cl.set_cosmology and calls covariance_observables.

    Arguments:
      threads = positive OpenMP worker count.
      survey  = survey dictionary; cov_radial sets the non-Limber radial
                boost of the covariance.

    Returns:
      The dictionary of cl.covariance.covariance_accuracy.

    Side effects:
      Prints one progress line and calls _common.initialize_optical,
      which clears the native model.
    """
    lens, sources = survey["lens"], survey["sources"]
    # Reset the native state before the independent massless-neutrino,
    # zero-IA covariance calculation. The survey fixes the noise levels.
    print("Computing Gaussian, SSC and connected covariance terms", flush=True)
    accuracy = cl.covariance.covariance_accuracy(
        nonlimber_accuracyboost=survey["cov_radial"],
    )
    initialize_optical(
        threads=threads,
        name=survey["name"],
        area_deg2=survey["area"],
        sigma_e=survey["sigma_e"],
        lens_nz=lens,
        source_nz=sources,
    )
    return accuracy


def covariance_observables(
    survey,  # samples and noise settings for the fixed forecast
    accuracy,  # covariance resolution used to prepare the power tables
    excluded=(),  # omitted galaxy-shear pairs
    theta_edges=None,  # real-space bin edges, or None for Fourier space
):
    """Project the Gaussian, SSC and cNG covariance of the installed model.

    Call it after the covariance cosmology is installed. The Fourier
    bands are the integer intervals around the 15 band centers of the
    mean, from 30 to 4000; real space uses theta_edges.

    Arguments:
      survey      = survey dictionary (module docstring).
      accuracy    = dictionary of prepare_covariance.
      excluded    = (lens, source) pairs left out of galaxy-shear.
      theta_edges = angular edges in arcminutes, or None for Fourier space.

    Returns:
      The dictionary of compute_forecast: the matrices total, gaussian,
      ssc and cng in the row order of rows (kind, field A, field B), the
      signal of the covariance model, and band_edges in Fourier space.

    Side effects:
      Sets the covariance nuisance values: b1 only, no alignment.
    """
    set_optical_nuisance(
        bias=survey["bias"],
        nsource=survey["sources"].shape[1]-1,
        ia_amplitude=0.,
    )
    fourier = theta_edges is None
    if fourier:
        # The likelihood evaluates C_ell at logarithmic centers. The
        # variance counts all integer modes within each associated band.
        edges = np.rint(np.geomspace(
            30,
            4001,
            16,
        )).astype(np.int32)
        binning = dict(band_first=edges[:-1], band_last=edges[1:]-1)
    else:
        binning = dict(theta_edges_arcmin=theta_edges)
    (
        lens_density,
        source_density,
        sigma,
    ) = _noise_inputs(survey)
    # Boundaries of the radial integration panels of the halo terms, from
    # the survey's largest redshift down to z = 1e-5, just above the
    # observer. a_edges converts them to scale factors a = 1/(1+z).
    redshifts = np.array([
        survey["zmax"], 2., 1.5, 1., 0.7, 0.4, 0.2, 1.e-5,
    ])
    # The Gaussian term uses non-Limber galaxy spectra, no intrinsic
    # alignment and no redshift-space distortions.
    settings = dict(
        **accuracy,
        **binning,
        cosmology=COSMOLOGY,
        area_deg2=survey["area"],
        bias=survey["bias"],
        lens_density_arcmin2=lens_density,
        source_density_arcmin2=source_density,
        sigma_e_component=sigma,
        excluded_gammat=excluded,
        a_edges=1./(1.+redshifts),
        lnm_edges=cl.covariance.halo_mass_edges(),
        gaussian=dict(
            nonlimber=True,
            ia="none",
            rsd=False,
        ),
    )
    if fourier:
        space = "fourier"
    else:
        space = "real"
    result = compute_forecast(
        interface=cl.raw,
        settings=settings,
        space=space,
    )
    if fourier:
        result["band_edges"] = edges
    return result


def forecast_covariance(
    threads,  # OpenMP worker count
    survey,  # samples and noise settings for the fixed forecast
    excluded=(),  # omitted galaxy-shear pairs
    theta_edges=None,  # real-space bin edges, or None for Fourier space
):
    """Calculate the fixed massless-neutrino covariance for one survey.

    One call runs the whole covariance: prepare_covariance, cl.run_camb
    at the covariance sampling, refine_power_tables, cl.set_cosmology
    and covariance_observables.

    Arguments:
      threads, survey, excluded and theta_edges as in
      covariance_observables.

    Returns:
      The dictionary of covariance_observables.

    Side effects:
      Resets the native model and leaves the covariance model installed.
    """
    accuracy = prepare_covariance(threads=threads, survey=survey)
    run = cl.run_camb(**covariance_camb_parameters(COSMOLOGY))
    run = cl.covariance.refine_power_tables(run, refinement=accuracy["power_refinement"])
    cl.set_cosmology(run)
    return covariance_observables(
        survey=survey,
        accuracy=accuracy,
        excluded=excluded,
        theta_edges=theta_edges,
    )


def package_archive(
    survey,  # original samples and survey parameters
    signal,  # MCMC prediction in the forecast row order
    scale,  # multipole centers or real-space angular centers
    covariance_result,  # fixed forecast and row metadata
    theta_edges=None,  # real-space bin edges, or None for Fourier space
    *,
    mean_settings=None,  # numerical settings actually used for the mean
):
    """Combine the prediction and covariance in the saved archive schema.

    Arguments:
      survey            = survey dictionary (module docstring).
      signal            = array [n_row, n_scale] of prediction_observables.
      scale             = array [n_scale] of band centers or angles in
                          arcminutes.
      covariance_result = dictionary of covariance_observables; its
                          signal must have the shape of signal.
      theta_edges       = angular edges in arcminutes, or None for
                          Fourier space.
      mean_settings     = PredictionSettings of the mean; None records
                          the space default (default: None).

    Returns:
      The archive dictionary: signal, probe, bins and ell or
      theta_arcmin with one entry per measurement; the matrices
      covariance (the total), gaussian, ssc and cng; the survey inputs;
      POINT as cosmology_parameter and cosmology_value; and the COSMOLOGY
      values, in the key order of POINT, as covariance_cosmology_value.
      Every field of mean_settings is saved as a flat scalar
      mean_<field>, for example mean_accuracy_boost, so the archive
      records the settings of the mean.

    Raises:
      ValueError when the mean and the covariance have different
      layouts.
    """
    mean_settings = resolve_prediction_settings(theta_edges, mean_settings)
    result = covariance_result
    fourier = theta_edges is None
    bin_count = len(survey["bias"])
    lens, sources = survey["lens"], survey["sources"]
    (
        lens_density,
        source_density,
        sigma,
    ) = _noise_inputs(survey)
    rows = result["rows"]
    if signal.shape != result["signal"].shape:
        raise ValueError(
            f"MCMC and covariance layouts differ, with signal shapes "
            f"{signal.shape} and {result['signal'].shape}. Use the same "
            "tomographic pairs and scale bins for both calculations."
        )

    # One row denotes an entire spectrum. Scale runs fastest within a
    # row. Global source IDs start just after the n lens fields.
    # labels[code] names the probe code of a row: 0 shear, 1 xi_minus,
    # 2 galaxy-shear, 3 clustering. Fourier space has no code-1 rows, so
    # its slot 1 is an empty placeholder.
    if fourier:
        labels = [
            "EE",
            "",
            "gE",
            "gg",
        ]
    else:
        labels = [
            "xi_plus",
            "xi_minus",
            "gamma_t",
            "w",
        ]
    # np.repeat copies each row once per scale, giving one (probe, field
    # A, field B) triple per measurement. np.where maps a global source ID
    # back to its local source bin.
    pairs = np.repeat(
        rows,
        len(scale),
        axis=0,
    )
    fields = pairs[:, 1:]
    data = dict(
        signal=signal.ravel(),
        covariance=result["total"],
        gaussian=result["gaussian"],
        ssc=result["ssc"],
        cng=result["cng"],
        probe=np.asarray(labels)[pairs[:, 0]],
        bins=np.where(
            fields < bin_count,
            fields,
            fields-bin_count,
        ),
        lens_nz=lens,
        source_nz=sources,
        area_deg2=survey["area"],
        linear_galaxy_bias=survey["bias"],
        lens_density_arcmin2=lens_density,
        source_density_arcmin2=source_density,
        sigma_e_component=sigma,
        cosmology_parameter=np.array(list(POINT)),
        cosmology_value=np.array(list(POINT.values())),
        # The covariance fiducial, read in the key order of POINT.
        covariance_cosmology_value=np.array([COSMOLOGY[k] for k in POINT]),
        A1=survey["A1"],
        calibration=survey.get("calibration", np.zeros(bin_count)),
        dz_lens=survey.get("dz_lens", np.zeros(bin_count)),
        dz_source=survey.get("dz_source", np.zeros(bin_count)),
    )
    if fourier:
        data.update(
            ell=np.tile(scale, len(rows)),
            band_edges=result["band_edges"],
        )
    else:
        data.update(
            theta_arcmin=np.tile(scale, len(rows)),
            theta_edges_arcmin=theta_edges,
        )
    for name, value in asdict(mean_settings).items():
        data[f"mean_{name}"] = value
    return data


def three_probes(
    threads,  # OpenMP worker count
    survey,  # samples and survey parameters
    excluded=(),  # omitted galaxy-shear pairs
    theta_edges=None,  # real-space bin edges, or None for Fourier space
    *,
    settings=None,  # mean-model numerical settings
    **overrides,  # explicit replacements for the selected settings
):
    """Compose the prediction, covariance and archive in one call.

    The survey scripts write these stages out in compute(); this entry
    point runs prediction, forecast_covariance and package_archive.

    Arguments:
      threads, survey, excluded and theta_edges as in prepare_prediction;
      settings and overrides as in resolve_prediction_settings.

    Returns:
      (data, tables): the archive of package_archive, without a mask,
      and the CAMB tables of the mean.
    """
    mean_settings = resolve_prediction_settings(theta_edges, settings, **overrides)
    print("Computing the 3x2pt prediction at the MCMC settings", flush=True)
    (
        signal,
        scale,
        tables,
    ) = prediction(
        threads=threads,
        survey=survey,
        excluded=excluded,
        theta_edges=theta_edges,
        settings=mean_settings,
    )
    covariance_result = forecast_covariance(
        threads=threads,
        survey=survey,
        excluded=excluded,
        theta_edges=theta_edges,
    )
    data = package_archive(
        survey=survey,
        signal=signal,
        scale=scale,
        covariance_result=covariance_result,
        theta_edges=theta_edges,
        mean_settings=mean_settings,
    )
    return data, tables


def roman_survey(
    nz,  # galaxy redshift distribution shared by lenses and sources
    bias,  # linear galaxy bias by redshift bin
):
    """The same Roman galaxy population supplies both lens and source samples.

    Arguments:
      nz   = n(z) table [400, 9] of roman_sample, used for both samples.
      bias = eight linear galaxy biases, one per lens bin.

    Returns:
      Survey dictionary (module docstring) with the Roman settings: 2415
      square degrees, sigma_e = 0.30 per component, NLA amplitude 0.6 with
      redshift slope -1.5, a total of 41.3 galaxies per square arcminute in
      each sample, covariance non-Limber boost 2, zmax = 4 and lmax = 100000.
    """
    return dict(
        name="Synthetic Roman",
        area=2415.,
        sigma_e=0.30,
        lens=nz,
        sources=nz,
        bias=np.array(bias),
        A1=np.array([0.6, -1.5]),
        lens_density=41.3,
        source_density=41.3,
        cov_radial=2,
        zmax=4.,
        lmax=100000,
    )
