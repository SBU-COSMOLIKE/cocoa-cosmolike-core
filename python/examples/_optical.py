"""The LSST Y1 and Roman three-probe examples.

The project's MCMC settings govern the prediction. The covariance is a
separate calculation at a fixed fiducial model. They share the survey's
redshift samples, measurement order and bin boundaries.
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


# EXAMPLE_EVALUATE2 in all three projects gives a point at which to
# evaluate the MCMC model. The synthetic histograms are generated locally.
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
    if settings is None:
        settings = FOURIER if theta_edges is None else REAL_SPACE
    if not isinstance(settings, PredictionSettings):
        raise TypeError(
            f"settings={settings!r} must be a PredictionSettings instance."
        )
    return replace(settings, **overrides)


def prediction_camb_parameters(settings):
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
    """Split an analytic galaxy population into eight equal photo-z bins."""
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
    """The project likelihoods expect left edges for the same bin heights."""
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
    raw.init_photoz_conventions(interpolation_type=0, zmid_convention=0)
    if excluded:
        excluded_pairs = np.asarray(excluded, dtype=np.int32).ravel()
        raw.init_ggl_exclude(excluded_pairs)
    bin_count = len(survey["bias"])
    raw.init_lens_sample_size(Ntomo=bin_count)
    raw.init_source_sample_size(Ntomo=bin_count)
    raw.set_lens_sample(nofz=_left_edges(survey["lens"]))
    raw.set_source_sample(nofz=_left_edges(survey["sources"]))
    raw.init_ntomo_powerspectra()
    raw.init_IA(
        ia_model=0,
        ia_redshift_evolution=3,
        ia_code=0,
    )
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
        scale = (2./3.) * np.diff(theta_edges**3) / np.diff(theta_edges**2)
        shear = raw.xi_pm_tomo()
        galaxy_shear = raw.w_gammat_tomo()
        galaxy_clustering = raw.w_gg_tomo()
    source_first, source_second = np.triu_indices(bin_count)
    lens_bin, source_bin = np.asarray(raw.gs_bins(), dtype=int).T
    galaxy_bin = np.arange(bin_count)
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
    """Evaluate the real- or Fourier-space model in the MCMC row order."""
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
    """Assign the same per-bin number densities to the covariance and archive."""
    bin_count = len(survey["bias"])
    lens_density = np.full(bin_count, survey["lens_density"] / bin_count)
    source_density = np.full(bin_count, survey["source_density"] / bin_count)
    sigma = np.full(bin_count, survey["sigma_e"])
    return lens_density, source_density, sigma


def prepare_covariance(
    threads,  # OpenMP worker count
    survey,  # samples and noise settings for the fixed forecast
):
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
    redshifts = np.array([
        survey["zmax"], 2., 1.5, 1., 0.7, 0.4, 0.2, 1.e-5,
    ])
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
    """Calculate the fixed massless-neutrino covariance for one survey."""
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
    """Combine the prediction and covariance in the saved archive schema."""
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
    """Compose the prediction, covariance and archive for existing callers."""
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
    """The same Roman galaxy population supplies both lens and source samples."""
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
