"""Synthetic optical samples, predictions and Fisher forecasts for standalone use.

This private module serves the short functions of mock.py and the three
optical example scripts in python/examples/ (lsst_y1_3x2pt.py,
roman_real_3x2pt.py and roman_fourier_3x2pt.py): the survey inputs, the
mean, the fixed covariance, the scale cuts and the optical 3x2pt Fisher
forecast. It imports cosmolike_core only inside its functions.

Start with inputs() to find the galaxy populations and angular bins.
three_probes() evaluates the mean and covariance with separate native
setups. covariance() applies the survey cuts. forecast() uses the same
row order for the derivatives and both axes of the covariance.

A survey is a dictionary built by lssty1_inputs or roman_survey. Its
keys:
  name, area      = survey label and area in square degrees;
  sigma_e         = shape dispersion per ellipticity component;
  lens, sources   = n(z) tables [n_z, n_bin + 1] with cell-center
                    redshifts in column 0;
  bias            = linear galaxy bias b1 per lens bin;
  A1              = NLA [amplitude, redshift slope];
  lens_density,
  source_density  = total densities per square arcminute;
  cov_radial      = non-Limber radial boost of the covariance;
  zmax            = largest redshift of the covariance integrals;
  dz_lens,
  dz_source,
  calibration     = optional photo-z shifts and shear calibration m per
                    bin (zero when absent).
theta_edges selects the space: angular bin edges in arcminutes for real
space, or None for the Fourier bands.

How to read this module
-----------------------
covariance(survey, settings, threads) runs three stages:
  1. the mean, at POINT with the MeanSettings of the named setting:
     prepare_prediction resets the native model,
     cl.run_camb(**prediction_camb_parameters(settings)) runs CAMB,
     cl.covariance.refine_power_tables adds pk_k_refinement log-k
     nodes, cl.set_cosmology installs the run, and
     prediction_observables reads the spectra or correlations;
  2. the covariance, at COSMOLOGY: prepare_covariance resets the native
     model, cl.run_camb with the keywords of covariance_camb_parameters
     runs CAMB at the covariance sampling, refine_power_tables adds the
     covariance's power_refinement, cl.set_cosmology installs the run,
     and covariance_observables projects the Gaussian, SSC and cNG
     terms;
  3. package_archive joins both into the archive, and _cut_lssty1,
     _cut_romanreal or _cut_romanfourier adds its mask.
prediction and forecast_covariance run stage 1 or 2 in one call, and
three_probes runs stages 1 to 3 without the mask. The record argument
lets the example scripts save each CAMB run for --debug, between
cl.set_cosmology and the observables.

mock.py runs stage 1 alone: prepare_prediction, then its own CAMB run
with the cosmology and nuisance values of the call.

fisher(survey, settings, threads) adds forecast() to covariance():
parameters lists the varied parameters, predictor evaluates the kept
optical rows at the fisher setting, and the derivatives use the fixed
covariance. The DES scripts reuse forecast() through the readers in
python/examples/_forecast.py.
"""

from dataclasses import asdict, dataclass, replace
from numbers import Integral, Real

import numpy as np
from scipy.integrate import trapezoid

from .covariance.forecast import compute_forecast


# Flat Lambda CDM. As_1e9 means 10^9 times the primordial scalar amplitude.
# The halo covariance in these examples assumes massless neutrinos.
COSMOLOGY = dict(
    omegam=0.30,
    omegab=0.048,
    H0=68.0,
    ns=0.965,
    As_1e9=2.1,
    mnu=0.0,
    w=-1.0,
    wa=0.0,
)

# Optical depth to reionization of the projects' evaluation yamls. The
# CAMB helper default is 0.06, so the MCMC runs pass this value instead.
TAU = 0.0697186

# The likelihood uses one massive species. The halo covariance code
# assumes massless neutrinos, so it receives its own fiducial tables.
# dict(COSMOLOGY, mnu=..., tau=...) copies COSMOLOGY and then replaces
# or adds the named keys; COSMOLOGY itself is unchanged.
MCMC_COSMOLOGY = dict(
    COSMOLOGY,
    mnu=0.06,
    tau=TAU,
)


def covariance_camb_parameters(cosmology):
    """Return the cl.run_camb keywords of the fixed covariance at one cosmology.

    The covariance has its own CAMB sampling, independent of the mean:
    power through kmax = 20/Mpc with 20 samples per logarithmic interval.
    Every other control keeps its cl.CambSettings default (scalar
    accuracy mode, AccuracyBoost = 1, HMCode2020 and tau = 0.06 when the
    cosmology has no tau). The caller then refines the k tables with
    the power_refinement of the covariance accuracy.

    Arguments:
      cosmology = mapping of cl.run_camb cosmology keywords: omegam,
                  omegab, H0 in km/s/Mpc, ns, As_1e9, mnu in eV, w, wa
                  and optionally tau.

    Returns:
      A new dictionary: the cosmology, kmax in 1/Mpc and k_per_logint.
    """
    import cosmolike_core as cl

    return dict(
        **cosmology,
        settings=cl.CambSettings(),
        kmax=20.,
        k_per_logint=20,
    )


@dataclass(frozen=True, kw_only=True)
class MeanSettings:
    """Resolved controls for one mean, including optional example overrides."""

    settings_key: str
    accuracy_boost: float
    internal_accuracyboost: float
    integration_accuracy: int
    integration_accuracy_ss: float
    integration_accuracy_gs: float
    lmax: int
    nonlimber_lmax: int
    nonlimber_boost: float
    nonlimber_zmax: float
    gg_tolerance: float
    gs_tolerance: float
    ss_tolerance: float
    adopt_limber_ss: int
    pk_z_refinement: int
    pk_k_refinement: int
    kmax: float
    cluster_magnification: float = -2.

    def __post_init__(self):
        """Refuse a value outside the native range before any native call.

        The dataclass calls this method after it sets the fields. A bool
        and np.timedelta64 count as numbers in Python and NumPy, so the
        checks refuse them by name.

        Raises:
          ValueError naming the field, its value and the allowed range.
        """
        import cosmolike_core as cl

        cl.accuracy_settings(self.settings_key)
        bounds = {
            "accuracy_boost": (1., 1024.),
            "internal_accuracyboost": (0., np.inf),
            "integration_accuracy_ss": (0., (2**31-1)/8192.),
            "integration_accuracy_gs": (0., (2**31-1)/8192.),
            "nonlimber_boost": (0., np.inf),
            "nonlimber_zmax": (4., 40.),
            "gg_tolerance": (0., np.inf),
            "gs_tolerance": (0., np.inf),
            "ss_tolerance": (0., np.inf),
            "cluster_magnification": (-np.inf, np.inf),
            "kmax": (0., np.inf),
        }
        for name, (lower, upper) in bounds.items():
            value = getattr(self, name)
            if (isinstance(value, (bool, np.bool_, np.timedelta64)) or not isinstance(value, Real)
                    or not np.isfinite(value) or not lower <= value <= upper):
                raise ValueError(
                    f"{name}={value!r} is invalid. "
                    f"Supply a finite real value in [{lower}, {upper}]."
                )
        for name in ("internal_accuracyboost", "integration_accuracy_ss",
                     "integration_accuracy_gs", "kmax"):
            value = getattr(self, name)
            if not 0. < value:
                raise ValueError(f"{name}={value!r} must be positive.")
        integer_bounds = {
            "integration_accuracy": (-126, 126),
            "adopt_limber_ss": (0, 1),
            "lmax": (32, 2**31-2),
            "nonlimber_lmax": (32, self.lmax),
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


def resolve_settings(settings=None, **overrides):
    """Start with the named table, then apply explicit per-call overrides."""
    import cosmolike_core as cl

    if isinstance(settings, MeanSettings):
        return replace(settings, **overrides)
    key = "mcmc" if settings is None else settings
    row = cl.accuracy_settings(key)
    mean = MeanSettings(
        settings_key=key,
        accuracy_boost=row.accuracy_boost,
        internal_accuracyboost=row.internal_accuracyboost,
        integration_accuracy=row.integration_accuracy,
        integration_accuracy_ss=row.integration_accuracy_ss,
        integration_accuracy_gs=row.integration_accuracy_gs,
        lmax=row.lmax,
        nonlimber_lmax=row.lmax_nonlimber,
        nonlimber_boost=row.nonlimber_accuracyboost,
        nonlimber_zmax=row.nonlimber_zmax,
        gg_tolerance=row.nonlimber_tolerance_gg,
        gs_tolerance=row.nonlimber_tolerance_gs,
        ss_tolerance=row.nonlimber_tolerance_ss,
        adopt_limber_ss=row.adopt_limber_ss,
        pk_z_refinement=row.pk_z_refinement,
        pk_k_refinement=row.pk_k_refinement,
        kmax=row.effective_kmax,
    )
    return replace(mean, **overrides) if overrides else mean


def initialize_mean(threads, mean):
    """The explicitly resolved controls include any changes made in a notebook."""
    import cosmolike_core as cl

    cl.initialize(
        n_threads=threads, settings=mean.settings_key,
        accuracy_boost=mean.accuracy_boost,
        internal_accuracyboost=mean.internal_accuracyboost,
        integration_accuracy=mean.integration_accuracy,
        integration_accuracy_ss=mean.integration_accuracy_ss,
        integration_accuracy_gs=mean.integration_accuracy_gs,
        lmax=mean.lmax, lmax_nonlimber=mean.nonlimber_lmax,
        nonlimber_accuracyboost=mean.nonlimber_boost,
        nonlimber_zmax=mean.nonlimber_zmax,
        nonlimber_tolerance_gg=mean.gg_tolerance,
        nonlimber_tolerance_gs=mean.gs_tolerance,
        nonlimber_tolerance_ss=mean.ss_tolerance,
        adopt_limber_ss=mean.adopt_limber_ss,
    )


def mean_metadata(mean):
    """Use the same flat, non-object archive fields for all six surveys."""
    import cosmolike_core as cl

    values = asdict(cl.accuracy_settings(mean.settings_key))
    values.update(asdict(mean))
    values.pop("cluster_magnification")
    for old, new in (
        ("nonlimber_lmax", "lmax_nonlimber"),
        ("nonlimber_boost", "nonlimber_accuracyboost"),
        ("gg_tolerance", "nonlimber_tolerance_gg"),
        ("gs_tolerance", "nonlimber_tolerance_gs"),
        ("ss_tolerance", "nonlimber_tolerance_ss"),
    ):
        values[new] = values.pop(old)
    values["CLAccuracyBoost"] = mean.accuracy_boost
    return {f"mean_{name}": value for name, value in values.items()}


def mean_parameters(cosmology, mean):
    """Use the selected transfer cutoff in 1/Mpc, including any explicit override."""
    return {"tau": TAU, **cosmology, "settings": mean.settings_key,
            "CLAccuracyBoost": mean.accuracy_boost,
            "pk_z_refinement": mean.pk_z_refinement, "kmax": mean.kmax}


def initialize_optical(
    threads,                # OpenMP workers
    name,                   # survey label
    area_deg2,              # observed area in square degrees
    sigma_e,                # shape dispersion per component
    lens_nz,                # z and lens densities by bin
    source_nz,              # z and source densities by bin
):
    """Reset the native model and install the optical survey of the covariance.

    prepare_covariance calls this before the covariance CAMB run. The
    samples are read as sample points (zmid_convention 1) with
    linear interpolation (interpolation_type 1). The model is NLA with
    one power law in redshift and per-bin bias values. Both native
    Limber flags are on; the covariance helper chooses its own Gaussian
    projection.

    Arguments:
      threads   = positive OpenMP worker count.
      name      = survey label for the native header.
      area_deg2 = survey area in square degrees.
      sigma_e   = shape dispersion per ellipticity component, a number
                  or one value per source bin.
      lens_nz   = array [n_z, n_lens + 1]: redshift, then one n(z) per
                  lens bin.
      source_nz = array [n_z, n_source + 1], laid out as lens_nz.

    Side effects:
      Clears the native model, sets the thread count and installs the
      survey, samples, intrinsic-alignment and bias models. No cosmology
      is installed: the caller runs cl.run_camb and cl.set_cosmology
      next, then set_optical_nuisance.
    """
    import cosmolike_core as cl

    # Reset first. The native library has one active survey per process.
    cl.initialize(n_threads=threads)
    raw = cl.raw
    # The survey header accepts a single rms. The covariance calculations
    # use the per-bin dispersions and densities of _noise_inputs.
    rms = float(np.sqrt(np.mean(np.square(sigma_e))))
    raw.init_survey_parameters(
        surveyname=name,
        area=area_deg2,
        sigma_e=rms,
    )
    raw.init_probes(possible_probes="3x2pt")
    raw.init_cosmo_runmode(is_linear=False)

    # The first column is the redshift at the center of each histogram bin.
    # Linear interpolation keeps the nonnegative samples nonnegative.
    nlens = lens_nz.shape[1] - 1
    nsource = source_nz.shape[1] - 1
    raw.init_photoz_conventions(interpolation_type=1, zmid_convention=1)
    raw.init_lens_sample_size(Ntomo=nlens)
    raw.set_lens_sample(nofz=lens_nz)
    raw.init_source_sample_size(Ntomo=nsource)
    raw.set_source_sample(nofz=source_nz)
    raw.init_ntomo_powerspectra()

    # A1 has a constant amplitude and zero redshift slope. The quadratic
    # tidal terms vanish. Set A1 to zero to switch off intrinsic alignments.
    # Native codes: ia_model 0 = NLA (1 = TATT); ia_redshift_evolution 3 =
    # one power law in (1+z) for all source bins, with A1 = [amplitude,
    # slope]; ia_code 0 = the C implementation of FAST-PT.
    raw.init_IA(
        ia_model=0,
        ia_redshift_evolution=3,
        ia_code=0,
    )
    # One code per bias term, in the order b1, b2, bs2, b3 and magnification
    # bias. Code 0 reads one value per lens bin. The sixth term (bK) is not
    # listed and keeps its current code.
    raw.init_bias(bias_model=np.zeros(5, dtype=np.int32))
    raw.init_adopt_limber_gg(adopt_limber_gg=1)
    raw.init_adopt_limber_gs(adopt_limber_gs=1)
    raw.init_adopt_limber_ss(adopt_limber_ss=1)


def set_optical_nuisance(
    bias,                 # linear bias per lens bin
    nsource,              # number of source bins
    *,
    ia_amplitude=0.5,     # NLA amplitude at the pivot
):
    """Set the bias and alignment terms for the installed optical sample.

    Only the linear bias b1 is nonzero. The NLA amplitude has zero
    redshift slope, the tidal-torque terms vanish, and the photo-z
    shifts and shear calibration are zero.

    Arguments:
      bias         = array [n_lens] of linear galaxy biases b1.
      nsource      = number of source bins.
      ia_amplitude = NLA amplitude A1 at the pivot; the covariance
                     passes 0.

    Side effects:
      Replaces the native bias, alignment, photo-z and calibration
      parameters.
    """
    import cosmolike_core as cl

    raw = cl.raw
    nlens = len(bias)
    zero = np.zeros(nlens)
    raw.set_nuisance_bias(
        B1=np.asarray(bias, dtype=float),
        B2=zero,
        B_MAG=zero,
        B3nl=zero,
        BK=zero,
    )
    raw.set_nuisance_ia(
        A1=np.array([ia_amplitude, 0.]),
        A2=np.zeros(2),
        B_TA=np.zeros(1),
    )

    # Photo-z scatter is already in the analytic samples. Do not shift them.
    raw.set_nuisance_clustering_photoz(bias=zero)
    raw.set_nuisance_shear_photoz(bias=np.zeros(nsource))
    raw.set_nuisance_shear_calib(M=np.zeros(nsource))


PredictionSettings = MeanSettings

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


def resolve_prediction_settings(theta_edges, settings=None, **overrides):
    """Resolve the mean independently of the angular or Fourier bin edges."""
    return resolve_settings(settings, **overrides)


def prediction_camb_parameters(settings):
    return mean_parameters(POINT, settings)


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
    from ._analytic_nz import smail_tomographic_nz

    return smail_tomographic_nz(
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
      ValueError for invalid settings before the native model changes.

    Side effects:
      Clears the native model and installs the survey, binning,
      non-Limber settings, samples (as left cell edges), NLA and bias
      models. No cosmology is installed.
    """
    import cosmolike_core as cl

    raw = cl.raw
    fourier = theta_edges is None
    initialize_mean(threads, settings)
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

    # At low multipoles both galaxy probes use FKEM.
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
    raw.init_lens_sample_size(Ntomo=survey["lens"].shape[1] - 1)
    raw.init_source_sample_size(Ntomo=survey["sources"].shape[1] - 1)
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
    import cosmolike_core as cl

    raw = cl.raw
    fourier = theta_edges is None
    zero = np.zeros(survey["lens"].shape[1] - 1)
    source_zero = np.zeros(survey["sources"].shape[1] - 1)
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
    raw.set_nuisance_shear_photoz(bias=survey.get("dz_source", source_zero))
    calibration = survey.get("calibration", source_zero)
    raw.set_nuisance_shear_calib(M=calibration)

    # The raw spectra and angular correlations precede shear calibration.
    # Each source leg contributes one (1 + m) factor. Point masses vanish
    # at these parameter points.
    if fourier:
        scale = np.asarray(raw.get_binning_fourier_space()).ravel()
    else:
        scale = raw.get_binning_real_space()
    return optical_blocks(calibration, scale if fourier else None), scale


def optical_blocks(calibration, ell=None):
    """Pack the native two-point predictions in spectrum then scale order."""
    import cosmolike_core as cl

    raw = cl.raw
    if ell is None:
        shear = raw.xi_pm_tomo()
        galaxy_shear = raw.w_gammat_tomo()
        galaxy_clustering = raw.w_gg_tomo()
    else:
        shear = [raw.C_ss_tomo_limber(ell)[0]]
        galaxy_shear = raw.C_gs_tomo(ell)
        galaxy_clustering = raw.C_gg_tomo(ell)
    # np.triu_indices lists the source pairs i <= j row by row, the order
    # of the shear rows. gs_bins lists the measured (lens, source) pairs
    # after the exclusions; .T splits its two columns.
    source_first, source_second = np.triu_indices(len(calibration))
    lens_bin, source_bin = np.asarray(raw.gs_bins(), dtype=int).T
    galaxy_bin = np.arange(galaxy_clustering.shape[1])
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
    return np.concatenate(blocks)


def prediction(
    threads,  # OpenMP worker count
    survey,  # redshift samples and survey parameters
    excluded=(),  # lens-source pairs absent from the measurement
    theta_edges=None,  # real-space bin edges, or None for Fourier space
    *,
    record=None,  # optional observer for the example CLI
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
    import cosmolike_core as cl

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
    if record is not None:
        record(run, "mean")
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
      Prints one progress line and calls initialize_optical, which
      clears the native model.
    """
    import cosmolike_core as cl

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
    import cosmolike_core as cl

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
    *,
    record=None,  # optional observer for the example CLI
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
    import cosmolike_core as cl

    accuracy = prepare_covariance(threads=threads, survey=survey)
    run = cl.run_camb(**covariance_camb_parameters(COSMOLOGY))
    run = cl.covariance.refine_power_tables(run, refinement=accuracy["power_refinement"])
    cl.set_cosmology(run)
    if record is not None:
        record(run, "covariance")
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
    data.update(mean_metadata(mean_settings))
    return data


def three_probes(
    threads,  # OpenMP worker count
    survey,  # samples and survey parameters
    excluded=(),  # omitted galaxy-shear pairs
    theta_edges=None,  # real-space bin edges, or None for Fourier space
    *,
    record=None,  # optional observer for the example CLI
    settings=None,  # mean-model numerical settings
    **overrides,  # explicit replacements for the selected settings
):
    """Compose the prediction, covariance and archive in one call.

    This entry point runs prediction, forecast_covariance and
    package_archive. covariance() calls it and then adds the survey's
    scale-cut mask.

    Arguments:
      threads, survey, excluded and theta_edges as in prepare_prediction;
      settings and overrides as in resolve_prediction_settings.

    Returns:
      (data, tables): the archive of package_archive, without a mask,
      and the CAMB tables of the mean.
    """
    mean_settings = resolve_prediction_settings(theta_edges, settings, **overrides)
    print(f"Computing the 3x2pt prediction at {mean_settings.settings_key}", flush=True)
    (
        signal,
        scale,
        tables,
    ) = prediction(
        record=record,
        threads=threads,
        survey=survey,
        excluded=excluded,
        theta_edges=theta_edges,
        settings=mean_settings,
    )
    covariance_result = forecast_covariance(
        record=record,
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
      each sample, covariance non-Limber boost 2, and zmax = 4.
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
    )


def lssty1_inputs():
    """Generate both catalogs and set the five-bin example parameter point.

    Returns:
      Survey dictionary: 12300 square degrees, sigma_e =
      0.26 per component, lens and source n(z) tables [700, 6], totals of
      18 lens and 10 source galaxies per square arcminute, and the values
      of the project's evaluation point: linear bias b1 per lens bin, NLA
      A1 = [amplitude, redshift slope], photo-z shifts dz_lens and
      dz_source, and shear calibration m per source bin. cov_radial and
      zmax set the covariance radial boost and its largest redshift.
    """
    from ._analytic_nz import smail_tomographic_nz

    # The first column contains cell centers. Both distributions have
    # equal-width true-z cells and distinct photometric scatter.
    # Lenses: five bins with photometric edges 0.2, 0.4, ..., 1.2.
    # Sources: five bins with equal galaxy counts.
    z = np.arange(
        0.0025,
        3.5,
        0.005,
    )
    lens = smail_tomographic_nz(
        z_grid=z,
        z0=0.26,
        alpha=0.94,
        sigma_z0=0.03,
        bin_edges=np.linspace(
            0.2,
            1.2,
            6,
        ),
    )
    sources = smail_tomographic_nz(
        z_grid=z,
        z0=0.13,
        alpha=0.78,
        sigma_z0=0.05,
        n_equal_bins=5,
    )
    return dict(
        name="Synthetic LSST Y1",
        area=12300.,
        sigma_e=0.26,
        lens=lens,
        sources=sources,
        lens_density=18.,
        source_density=10.,
        bias=np.array([
            1.72716,
            1.65168,
            1.61423,
            1.92886,
            2.11633,
        ]),
        A1=np.array([0.606102, -1.51541]),
        zmax=3.5,
        cov_radial=1,
        dz_lens=np.array([
            0.00457604,
            0.000309875,
            0.00855907,
            -0.00316269,
            -0.0146753,
        ]),
        dz_source=np.array([
            0.0414632,
            0.00147332,
            0.0237035,
            -0.0773436,
            -0.0000867127,
        ]),
        calibration=np.array([
            0.0191832,
            -0.0431752,
            -0.034961,
            -0.0158096,
            -0.0158096,
        ]),
    )


def _cut_lssty1(data, survey, tables):
    # Each pair has 26 angles, ordered from small to large. The M1
    # mask drops whole foreground source pairs as well as small angles.
    #   - xi_plus keeps every angle and xi_minus the angles from index 5;
    #   - w and gamma_t keep the angles from index first[lens bin];
    #   - gamma_t also needs a source bin at or above the first source bin
    #     allowed behind that lens bin.
    # Indexing a small array with lens_bin gives one value per entry.
    probe = data["probe"]
    lens_bin, source_bin = data["bins"].T
    angles = np.arange(len(probe)) % 26
    first = np.array([
        16,
        15,
        15,
        14,
        14,
    ])[lens_bin]
    behind = source_bin >= np.array([
        0,
        1,
        1,
        2,
        3,
    ])[lens_bin]
    data["mask"] = (
        ("xi_plus" == probe) | (("xi_minus" == probe) & (5 <= angles))
        | (("w" == probe) & (angles >= first))
        | (("gamma_t" == probe) & behind & (angles >= first))
    )
    return data


def romanreal_inputs():
    """Define the analytic sample, bias and measured lens-source pairs.

    Returns:
      (survey, excluded): the Roman survey dictionary of roman_survey,
      with eight linear biases, and the (lens, source) pairs, counted
      from 0, left out of the measured gamma_t rows because their
      sources sit mostly in front of the lenses.
    """
    nz = roman_sample(
        z0=0.181,
        alpha=0.740,
        scatter=0.059,
    )
    survey = roman_survey(
        nz=nz, bias=[
            1.18,
            1.40,
            1.55,
            1.71,
            1.90,
            2.15,
            2.52,
            2.44,
        ],
    )
    excluded = [
        (6, 0),
        (7, 0),
        (7, 1),
    ]
    return survey, excluded


def _cut_romanreal(data, survey, tables):
    # Convert each angle to a proper separation using the angular diameter
    # distance at the mean redshift of its lens sample. Keep all shear pairs.
    #   - mean_z: int z n(z) dz per lens bin (each n(z) integrates to one);
    #   - distance: D_A = chi/(1+z), with chi in Mpc/h interpolated from
    #     the CAMB distance table;
    #   - keep: D_A theta > 1.5 Mpc/h for gamma_t and w, theta in radians.
    nz = survey["lens"]
    z = nz[:, 0]
    mean_z = trapezoid(
        z[:, None] * nz[:, 1:],
        z,
        axis=0,
    )
    distance = np.interp(
        mean_z,
        tables["z_1D"],
        tables["chi"],
    ) / (1. + mean_z)
    galaxy = np.isin(data["probe"], ["gamma_t", "w"])
    lens = data["bins"][galaxy, 0]
    keep = np.ones(len(galaxy), dtype=bool)
    keep[galaxy] = 1.5 < distance[lens] * np.deg2rad(data["theta_arcmin"][galaxy] / 60.)
    return dict(
        **data,
        mask=keep,
        lens_distance_mpc_h=distance,
    )


def romanfourier_inputs():
    """Define the analytic sample, bias and measured lens-source pairs.

    Returns:
      (survey, excluded): the Roman survey dictionary of roman_survey,
      with eight linear biases, and the (lens, source) pairs, counted
      from 0, left out of the measured gE rows.
    """
    nz = roman_sample(
        z0=0.144,
        alpha=0.682,
        scatter=0.02,
    )
    survey = roman_survey(nz=nz, bias=[
        1.4,
        1.5,
        1.6,
        1.7,
        1.8,
        1.9,
        2.,
        2.1,
    ])

    # Omit the nine lens-source pairs absent from the MCMC measurement.
    excluded = [(4, 0), (5, 0), (6, 0), (6, 1), (6, 2),
                (7, 0), (7, 1), (7, 2), (7, 3)]
    return survey, excluded


def _cut_romanfourier(data, survey, tables):
    # Only probes containing galaxy positions have the ell < 2000 cut.
    data["mask"] = ("EE" == data["probe"]) | (2000 > data["ell"])
    return data

_CASES = {
    "lssty1": "lsst_y1_3x2pt",
    "romanreal": "roman_real_3x2pt",
    "romanfourier": "roman_fourier_3x2pt",
}


def inputs(survey):
    """Return fresh lens and source samples, excluded pairs and angular edges."""
    if survey == "lssty1":
        return lssty1_inputs(), (), np.geomspace(2.5, 900., 27)
    if survey == "romanreal":
        return *romanreal_inputs(), np.geomspace(2.5, 250., 16)
    if survey == "romanfourier":
        return *romanfourier_inputs(), None
    raise ValueError(f"Unknown survey {survey!r}. Choose from {tuple(_CASES)}.")


def covariance(survey, settings, threads, *, record=None):
    """Return the archive of one optical survey with its scale-cut mask.

    Arguments:
      survey   = "lssty1", "romanreal" or "romanfourier".
      settings = name of the setting of the mean; the covariance keeps
                 its own settings.
      threads  = positive OpenMP worker count.
      record   = optional observer that the example scripts use for
                 --debug, or None.

    Returns:
      The dictionary of package_archive with the boolean array mask,
      True for every measurement the survey keeps.

    Side effects:
      Resets the native model twice and leaves the covariance model
      installed.
    """
    sample, excluded, edges = inputs(survey)
    data, tables = three_probes(
        threads, sample, excluded, edges, settings=settings, record=record,
    )
    masks = {"lssty1": _cut_lssty1, "romanreal": _cut_romanreal,
             "romanfourier": _cut_romanfourier}
    return masks[survey](data, sample, tables)


def fisher(survey, settings, threads):
    """Compute the archive of covariance(), then its optical 3x2pt forecast.

    Returns:
      The fisher_* dictionary of forecast(). The archive itself is not
      returned.
    """
    data = covariance(survey, settings, threads)
    return forecast(_CASES[survey], data, threads)


COSMOLOGY_BOXES = {
    "As_1e9": (1., 3.5), "ns": (0.89, 1.04), "H0": (55., 85.),
    "omegab": (0.03, 0.07), "omegam": (0.2, 0.475),
    "w": (-2., -0.01), "w0pwa": (-3., -0.4),
}
COSMOLOGY_STEPS = (0.02, 0.005, 0.5, 0.001, 0.003, 0.01, 0.02)
OPTICAL = ("xi_plus", "xi_minus", "gamma_t", "gamma_t_gs", "w", "w_gg",
           "w_theta", "EE", "gE", "gg")
CLUSTER = "des_y3_6x2pt_n"
CMB = "des_y3_6x2pt_cmb"


def parameters(case, data):
    """Return ordered centers, absolute stencil steps, boxes and prior widths."""
    cosmology = dict(zip(data["cosmology_parameter"], data["cosmology_value"], strict=True))
    cosmology["w0pwa"] = cosmology["w"] + cosmology["wa"]
    center = {name: cosmology[name] for name in COSMOLOGY_BOXES}
    steps = dict(zip(center, COSMOLOGY_STEPS, strict=True))
    boxes = COSMOLOGY_BOXES.copy()
    widths = {}

    bias = data["linear_galaxy_bias"]
    if case == CMB:
        # The last two lens bins are absent from the optical mask.
        bias = bias[:4]
    for i, value in enumerate(bias, 1):
        name = f"b1_{i}"
        center[name] = value
        steps[name] = 0.01 * abs(value)
        boxes[name] = (0.4, 4.) if case == "roman_real_3x2pt" else (0.8, 3.)

    center["A1"], center["eta1"] = data.get("A1", data.get("ia_a1", (0., 0.)))
    steps.update(A1=0.05, eta1=0.05)
    boxes["A1"] = (-5., 5.)
    if case == CLUSTER:
        # With A1 = 0 the redshift slope drops out of the mean entirely.
        widths["eta1"] = 3.
    else:
        boxes["eta1"] = (-5., 5.)

    def add_group(prefix, values, sigmas, step):
        for i, (value, sigma) in enumerate(zip(values, sigmas, strict=True), 1):
            name = f"{prefix}_{i}"
            center[name] = value
            widths[name] = sigma
            steps[name] = step

    if case == CLUSTER:
        add_group("dz_l", data["lens_photoz_shift"],
                  (0.007, 0.011, 0.006, 0.006, 0.01, 0.01), 0.002)
        add_group("dz_s", data["source_photoz_shift"],
                  (0.018, 0.013, 0.006, 0.013), 0.002)
        add_group("m", np.zeros(4), (0.008, 0.013, 0.009, 0.012), 0.)
    elif case == CMB:
        add_group("dz_l", np.zeros(4), (0.007, 0.011, 0.006, 0.006), 0.002)
        add_group("dz_s", np.zeros(4), (0.018, 0.015, 0.011, 0.017), 0.002)
        add_group("m", np.zeros(4), (0.0091, 0.0078, 0.0076, 0.0076), 0.)
    elif case.startswith("roman_"):
        np.testing.assert_array_equal(data["dz_lens"], data["dz_source"])
        add_group("dz", data["dz_source"], [0.002] * 8, 0.002)
        add_group("m", data["calibration"], [0.005] * 8, 0.)
    elif case == "lsst_y1_3x2pt":
        add_group("dz_l", data["dz_lens"], [0.005] * 5, 0.002)
        add_group("dz_s", data["dz_source"], [0.002] * 5, 0.002)
        add_group("m", data["calibration"], [0.005] * 5, 0.)
    else:
        raise ValueError(f"{case} has no optical 3x2pt forecast")
    return center, steps, boxes, widths


def _optical_reader(case, data, mean, threads):
    short = next(key for key, value in _CASES.items() if value == case)
    survey, excluded, edges = inputs(short)
    prepare_prediction(threads, survey, excluded, edges, settings=mean)

    def predict(**values):
        return prediction_observables(dict(survey, **values), edges)[0].ravel()

    return POINT, predict


def predictor(case, data, threads, setup):
    """Vary the seven cosmological coordinates only when CAMB needs a new run."""
    mean = resolve_settings("fisher")
    point, read = setup(case, data, mean, threads)
    installed = None
    active = np.isin(data["probe"], OPTICAL)
    mask = data["mask"][active]
    source_count = data["source_nz"].shape[1] - 1
    lens_count = 4 if case == CMB else data["lens_nz"].shape[1] - 1

    def predict(values):
        import cosmolike_core as cl

        nonlocal installed
        key = tuple(values[name] for name in COSMOLOGY_BOXES)
        if key != installed:
            params = dict(point, **dict(zip(COSMOLOGY_BOXES, key, strict=True)))
            params["wa"] = params.pop("w0pwa") - params["w"]
            run = cl.run_camb(**mean_parameters(params, mean))
            cl.set_cosmology(cl.covariance.refine_power_tables(
                run, refinement=mean.pk_k_refinement,
            ))
            installed = key

        def group(name, count):
            return np.array([values[f"{name}_{i}"] for i in range(1, count + 1)])

        shared = case.startswith("roman_")
        vector = read(
            bias=group("b1", lens_count), A1=np.array([values["A1"], values["eta1"]]),
            dz_lens=group("dz" if shared else "dz_l", lens_count),
            dz_source=group("dz" if shared else "dz_s", source_count),
            calibration=group("m", source_count),
        )
        if vector.shape != mask.shape:
            raise ValueError("Optical forecast and survey row orders differ")
        return vector[mask]

    return predict


def forecast(case, data, threads, *, setup=_optical_reader):
    """Differentiate the kept optical rows at fixed covariance, then apply priors."""
    from . import fisher as fsh

    center, steps, boxes, widths = parameters(case, data)
    names = list(center)
    fiducial = np.asarray(list(center.values()))
    keep = data["mask"] & np.isin(data["probe"], OPTICAL)
    precision = fsh.invert_symmetric_positive(data["covariance"][np.ix_(keep, keep)])
    predict = predictor(case, data, threads, setup)
    reference = predict(center)
    if str(data["mean_settings_key"]) == "fisher":
        np.testing.assert_allclose(reference, data["signal"][keep], rtol=1e-12, atol=1e-25)

    # Never pay for CAMB twice at the center of a five-point stencil.
    def evaluate(*, param, AccuracyBoost):
        if np.array_equal(param, fiducial):
            return reference
        return predict(dict(zip(names, param, strict=True)))

    calibration = np.array([center[n] for n in names if n.startswith("m_")])
    offset = 0
    if case == CLUSTER:
        offset = data["lens_nz"].shape[1] - 1 + len(data["cluster_redshift_edges"][:-1]) * (
            len(data["richness_edges"]) - 1
        )
    analytic = fsh.shear_calibration_derivatives_3x2pt(
        reference, calibration, data["probe"][keep], data["bins"][keep],
        source_offset=offset,
    )
    derivatives = np.empty((len(reference), len(names)))
    noise = np.zeros(len(names))
    for index, name in enumerate(names):
        if name.startswith("m_"):
            derivatives[:, index] = analytic[:, int(name[2:]) - 1]
            continue
        # get_stencil_noise uses an absolute step when the center is zero.
        step = steps[name]
        if abs(center[name]) > 1e-12:
            step /= abs(center[name])
        print(f"Fisher derivative {index + 1} of {len(names)}   {name}", flush=True)
        column = fsh.get_stencil_noise(
            evaluate, index=index, h=step, CV=fiducial, invcov=precision,
        )
        derivatives[:, index] = column["ddv"]
        noise[index] = column["sigma"]
    np.testing.assert_array_equal(predict(center), reference)
    matrix = fsh.fisher_from_derivatives(derivatives, precision)
    priors = {names.index(name): (center[name], width) for name, width in widths.items()}
    matrix = fsh.add_gaussian_priors(matrix, priors)
    covariance = fsh.invert_symmetric_positive(matrix, name="Fisher matrix")
    # The physical baryon-density cut is nonlinear in the sampled coordinates.
    sample = fsh.sample_truncated_fisher(
        matrix, fiducial, names, boxes, seed=20261223,
        constraints=(lambda p: p["omegab"] * (p["H0"] / 100.)**2 < 0.035,),
        derived={"wa": lambda p: p["w0pwa"] - p["w"]},
        show=("As_1e9", "omegam", "w", "wa"),
    )
    dark = [names.index("w"), names.index("w0pwa")]
    # (w, w+wa) -> (w, wa) has unit determinant.
    fom = 1. / np.sqrt(np.linalg.det(covariance[np.ix_(dark, dark)]))
    print(f"Unbounded Gaussian FoM(w0, wa) = {fom:.6g}", flush=True)
    return dict(
        fisher_settings_key="fisher", fisher_names=np.array(names),
        fisher_center=fiducial, fisher_indices=np.flatnonzero(keep),
        fisher_vector=reference, fisher_derivatives=derivatives,
        fisher_stencil_noise=noise, fisher_matrix=matrix,
        fisher_covariance=covariance, fisher_fom_w0_wa=fom,
        fisher_plot_names=np.array(sample["shown_names"]),
        fisher_plot_samples=sample["shown_samples"],
        fisher_plot_ranges=np.array([
            sample["ranges"].get(n, (np.nan, np.nan)) for n in sample["shown_names"]
        ]),
    )
