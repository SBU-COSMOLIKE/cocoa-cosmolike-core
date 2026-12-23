"""Shared physics and scale cuts for the two synthetic DES Y6-like cluster examples."""

from dataclasses import asdict, dataclass, replace
from numbers import Integral, Real

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.special import ndtr

import cosmolike_core as cl
from cosmolike_core import covariance as cov
from cosmolike_core.analytic_nz import smail_tomographic_nz
from cosmolike_notebook_utils.covariance.forecast_cluster import (
    compute_forecast, observable_layout,
)

from _common import covariance_camb_parameters, mcmc_camb_parameters


# DES cluster synthetic Y6-like likelihood fiducial and survey parameters.
MEAN_COSMOLOGY = dict(
    omegam=0.3,
    omegab=0.048,
    H0=69.0,
    ns=0.96859,
    As_1e9=2.19,
    mnu=0.06,
    w=-1.0,
    wa=0.0,
)
# The joint halo covariance currently supports massless neutrinos only.
COVARIANCE_COSMOLOGY = dict(MEAN_COSMOLOGY, mnu=0.0)

AREA_DEG2 = 4143.0
THETA_EDGES = np.geomspace(
    2.5,
    250.0,
    21,
)  # arcminutes
LENS_EDGES = np.array([
    0.2,
    0.4,
    0.55,
    0.7,
    0.85,
    0.95,
    1.05,
])
CLUSTER_EDGES = np.array([
    0.2,
    0.4,
    0.55,
    0.65,
])
RICHNESS_EDGES = np.array([
    20.,
    30.,
    45.,
    60.,
    500.,
])
MATCHED_LENS = np.array([
    0,
    1,
    2,
])
LENS_DENSITY = np.array([
    0.1380,
    0.1016,
    0.1071,
    0.1381,
    0.1054,
    0.1045,
])
SOURCE_DENSITY = np.array([
    2.1402,
    2.14455,
    2.1518,
    2.11845,
])
SIGMA_E = np.full(4, 0.384666/np.sqrt(2.0))  # per ellipticity component
GALAXY_BIAS = np.array([
    1.42,
    1.66,
    1.70,
    1.62,
    1.78,
    1.75,
])
GALAXY_MAGNIFICATION = np.array([
    -1.57,
    -1.70,
    -0.25,
    1.50,
    2.22,
    2.80,
])
LENS_SHIFT = np.array([
    0.005,
    0.003,
    0.001,
    -0.002,
    0.001,
    0.008,
])
SOURCE_SHIFT = np.array([
    0.034,
    0.028,
    0.011,
    -0.010,
])
# Lognormal MOR parameters in order ln(lambda0), mass slope, scatter,
# redshift slope. Selection parameters are b_s1, b_s2, r0 [Mpc/h], b_sz.
MASS_OBSERVABLE = np.array([
    4.26,
    0.943,
    0.15,
    0.207,
])
SELECTION = np.array([
    1.1,
    0.2,
    30.,
    0.,
])

# DES Y6 angular cuts in arcminutes, per unordered source pair
# (0,0), (0,1), ... (3,3), from the project's "8_6_0.5" cut table.
XIP_MIN = np.array([
    2.9697,
    4.7066,
    7.4595,
    7.4595,
    4.7066,
    9.3910,
    9.3910,
    18.7374,
    29.6968,
    18.7374,
])
XIM_MIN = np.array([
    23.5890,
    47.0663,
    74.5950,
    74.5950,
    47.0663,
    118.2251,
    118.2251,
    118.2251,
    148.8366,
    118.2251,
])
KIND_XI_PLUS = 0
KIND_XI_MINUS = 1
KIND_GAMMA_T = 2
KIND_CLUSTERING = 3


def analytic_catalogs():
    """Build galaxy n(z) and the absolute cluster assignment probabilities."""
    # The smallest true redshift must exceed the magnitude of the negative
    # fiducial source shift so each shifted distribution is zero at z=0.
    # The covariance's lensing-efficiency integral requires this endpoint.
    galaxy_redshifts = np.linspace(
        0.015,
        3.1,
        618,
    )
    # The parent distribution is z^2 exp[-(z/z0)^alpha]. Select photometric
    # bins with Gaussian scatter, then normalize each true-redshift shape.
    lens = smail_tomographic_nz(
        z_grid=galaxy_redshifts,
        z0=0.3,
        alpha=1.5,
        sigma_z0=0.035,
        bin_edges=LENS_EDGES,
    )
    source = smail_tomographic_nz(
        z_grid=galaxy_redshifts,
        z0=0.5,
        alpha=1.5,
        sigma_z0=0.06,
        n_equal_bins=4,
    )

    # A cluster has photometric redshift drawn from N(z, [0.006(1+z)]^2).
    # Integrate this Gaussian over each observed cluster redshift bin.
    # Truncate at six widths around the bin edges, as in the DES setup.
    cluster_redshifts = np.arange(
        0.15,
        0.721,
        0.0005,
    )
    lower_edges, upper_edges = CLUSTER_EDGES[:-1], CLUSTER_EDGES[1:]
    sigma = 0.006*(1 + cluster_redshifts[:, None])
    left = (lower_edges - cluster_redshifts[:, None])/sigma
    right = (upper_edges - cluster_redshifts[:, None])/sigma
    phi = np.where(
        0 < left,
        ndtr(-left) - ndtr(-right),
        ndtr(right) - ndtr(left),
    )
    support = ((cluster_redshifts[:, None]
                >= lower_edges - 6*0.006*(1 + lower_edges))
               & (cluster_redshifts[:, None]
                  <= upper_edges + 6*0.006*(1 + upper_edges)))
    phi = np.where(
        support,
        phi,
        0.0,
    )
    # Integrate the absolute selection with the halo abundance and volume.
    cluster = np.column_stack((cluster_redshifts, phi))
    return lens, source, cluster


@dataclass(frozen=True, kw_only=True)
class ClusterMeanSettings:
    accuracy_boost: float = 1.
    internal_accuracyboost: float = 1.
    integration_accuracy: int = 1
    integration_accuracy_ss: float = 1.
    integration_accuracy_gs: float = 1.
    lmax: int = 75000
    nonlimber_lmax: int = 150
    nonlimber_boost: float = 1.
    nonlimber_zmax: float = 4.
    gg_tolerance: float = 0.002
    gs_tolerance: float = 0.01
    cluster_magnification: float = -2.
    pk_z_refinement: int = 1
    pk_k_refinement: int = 1
    kmax: float = 10.

    def __post_init__(self):
        bounds = {
            "accuracy_boost": (1., 1024.),
            "internal_accuracyboost": (0., np.inf),
            "integration_accuracy_ss": (0., (2**31-1)/8192.),
            "integration_accuracy_gs": (0., (2**31-1)/8192.),
            "nonlimber_boost": (0., np.inf),
            "nonlimber_zmax": (4., 40.),
            "gg_tolerance": (0., np.inf),
            "gs_tolerance": (0., np.inf),
            "cluster_magnification": (-np.inf, np.inf),
            "kmax": (0., np.inf),
        }
        for name, (lower, upper) in bounds.items():
            value = getattr(self, name)
            if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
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


CLUSTER_4X2PT = ClusterMeanSettings()
CLUSTER_6X2PT = ClusterMeanSettings(
    integration_accuracy=2,
    integration_accuracy_ss=4.,
    integration_accuracy_gs=2.,
)


def resolve_mean_settings(
    n_probes,  # four or six two-point probes
    settings=None,  # mean-model numerical settings
    **overrides,  # explicit replacements for those settings
):
    if n_probes not in (4, 6):
        raise ValueError(
            f"n_probes={n_probes!r} is invalid. Select 4 or 6 for the cluster forecast."
        )
    if settings is None:
        settings = CLUSTER_4X2PT if 4 == n_probes else CLUSTER_6X2PT
    if not isinstance(settings, ClusterMeanSettings):
        raise TypeError(
            f"settings={settings!r} must be a ClusterMeanSettings instance."
        )
    return replace(settings, **overrides)


def mean_camb_parameters(settings):
    return mcmc_camb_parameters(
        cosmology=MEAN_COSMOLOGY,
        accuracy_boost=settings.accuracy_boost,
        pk_z_refinement=settings.pk_z_refinement,
        kmax=settings.kmax,
    )


def prepare_catalogs(
    threads,  # OpenMP worker count
    lens,  # lens redshift samples
    source,  # source redshift samples
    *,
    n_probes,  # four or six two-point probes
    settings,  # mean-model numerical settings
    covariance=False,  # use the independent massless covariance model
):
    raw = cl.raw
    cl.initialize(n_threads=threads)
    if not covariance:
        # Production data-vector quadrature: CL+GC uses level 1, while
        # CL+3x2pt uses level 2 with finer shear and galaxy-shear integrals.
        raw.init_ntable_lmax(lmax=settings.lmax)
        raw.init_accuracy_boost(
            accuracy_boost=settings.accuracy_boost,
            internal_accuracyboost=settings.internal_accuracyboost,
            integration_accuracy=settings.integration_accuracy,
            integration_accuracy_ss=settings.integration_accuracy_ss,
            integration_accuracy_gs=settings.integration_accuracy_gs,
        )
        raw.init_nonlimber_accuracy_boost(nonlimber_boost=settings.nonlimber_boost)
        raw.init_nonlimber_zmax(zmax=settings.nonlimber_zmax)
        raw.init_lmax_nonlimber(lmax=settings.nonlimber_lmax)
        raw.init_nonlimber_tolerance(
            gg_tol=settings.gg_tolerance,
            gs_tol=settings.gs_tolerance,
        )
        raw.init_lowrank_nonlimber_gg(
            flag=0,
            nrank=5,
            lmax=settings.nonlimber_lmax,
        )
    raw.init_cosmo_runmode(is_linear=False)
    raw.init_survey_parameters(
        surveyname="Synthetic DES Y6-like clusters",
        area=AREA_DEG2,
        sigma_e=float(SIGMA_E[0]),
    )
    if covariance:
        probes = "6x2pt_N"
        use_limber = 1
        galaxy_bias_evolution = 0
    else:
        probes = f"{n_probes}x2pt_N"
        use_limber = 0
        galaxy_bias_evolution = 1
    raw.init_probes_cluster(possible_probes=probes)
    raw.init_binning(
        ntheta_bins=len(THETA_EDGES)-1,
        theta_min_arcmin=THETA_EDGES[0],
        theta_max_arcmin=THETA_EDGES[-1],
    )

    # The analytic tables contain sample positions (Z_MID). The likelihood
    # files store left edges (Z_LOW), which locate the sample at a half-cell
    # offset. Both models use cubic interpolation.
    raw.init_photoz_histogram_akima(enabled=0)
    raw.init_photoz_conventions(interpolation_type=0, zmid_convention=1)
    raw.init_lens_sample_size(Ntomo=len(LENS_DENSITY))
    raw.set_lens_sample(nofz=lens)
    raw.init_source_sample_size(Ntomo=len(SOURCE_DENSITY))
    raw.set_source_sample(nofz=source)
    raw.init_ntomo_powerspectra()
    raw.init_adopt_limber_gg(adopt_limber_gg=use_limber)
    raw.init_adopt_limber_gs(adopt_limber_gs=1)
    raw.init_include_HOD_GX(include_HOD_GX=0)
    raw.init_include_halo_IA(include_halo_IA=0)
    raw.init_IA(
        ia_model=0,
        ia_redshift_evolution=3,
        ia_code=0,
    )
    raw.init_bias(bias_model=[
        0,
        0,
        0,
        galaxy_bias_evolution,
        0,
    ])



def finish_catalogs(
    cluster,  # cluster selection samples
    *,
    settings,  # mean-model numerical settings
    covariance=False,  # use the independent massless covariance model
):
    raw = cl.raw
    zero = np.zeros_like(GALAXY_BIAS)
    if covariance:
        magnification = zero
    else:
        magnification = GALAXY_MAGNIFICATION
    raw.set_nuisance_bias(
        B1=GALAXY_BIAS,
        B2=zero,
        B_MAG=magnification,
        B3nl=zero,
        BK=zero,
    )
    raw.set_nuisance_clustering_photoz(bias=LENS_SHIFT, stretch=np.ones_like(zero))
    raw.set_nuisance_shear_photoz(bias=SOURCE_SHIFT)
    # NLA has zero fiducial A1 and eta1. Fiducial shear calibration
    # and galaxy-shear point masses are also zero.
    raw.set_nuisance_ia(
        A1=np.zeros(4),
        A2=np.zeros(4),
        B_TA=[
            1.,
            0.,
            0.,
            0.,
        ],
    )
    raw.set_nuisance_shear_calib(M=np.zeros_like(SOURCE_DENSITY))

    # The mean uses the DES volume-only window, scale-dependent selection
    # correction and magnification. The joint covariance uses abundance-
    # weighted windows with zero selection and magnification.
    if covariance:
        selection_model = 0
        include_ia = 0
        cluster_magnification = 0.
    else:
        selection_model = 2
        include_ia = 1
        cluster_magnification = settings.cluster_magnification
    raw.init_cluster_model(
        mor_model=0,
        kernel_mode=int(covariance),
        selection_model=selection_model,
        ytransform=1,
        include_ia=include_ia,
        magnification=cluster_magnification,
    )
    raw.init_cluster_hmf_alpha_mode(hmf_alpha_mode=0)
    raw.init_cluster_richness_bins(lambda_min=RICHNESS_EDGES[:-1].copy(),
                                   lambda_max=RICHNESS_EDGES[1:].copy())
    raw.set_cluster_zdist(
        nofz=cluster,
        zbin_min=CLUSTER_EDGES[:-1].copy(),
        zbin_max=CLUSTER_EDGES[1:].copy(),
        zmid_convention=1,
    )
    raw.init_cluster_pairs(cg_lens_bin=MATCHED_LENS)
    raw.set_nuisance_cluster_mor(MOR=MASS_OBSERVABLE)
    if not covariance:
        raw.set_nuisance_cluster_selection(SEL=SELECTION)


def initialize_catalogs(
    threads,  # OpenMP worker count
    lens,  # lens redshift samples
    source,  # source redshift samples
    cluster,  # cluster selection samples
    *,
    n_probes,  # four or six two-point probes
    covariance=False,  # use the independent massless covariance model
    settings=None,  # mean-model numerical settings
    covariance_power_refinement=None,  # covariance k-grid subdivisions
    **overrides,  # explicit replacements for the mean settings
):
    """Install the chosen mean-model or halo-covariance physics and accuracy."""
    settings = resolve_mean_settings(n_probes, settings, **overrides)
    prepare_catalogs(
        threads=threads,
        lens=lens,
        source=source,
        n_probes=n_probes,
        settings=settings,
        covariance=covariance,
    )
    if covariance:
        run = cl.run_camb(**covariance_camb_parameters(COVARIANCE_COSMOLOGY))
        if covariance_power_refinement is None:
            covariance_power_refinement = cov.covariance_accuracy()["power_refinement"]
        refinement = covariance_power_refinement
    else:
        run = cl.run_camb(**mean_camb_parameters(settings))
        refinement = settings.pk_k_refinement
    run = cov.refine_power_tables(run, refinement=refinement)
    cl.set_cosmology(run)
    finish_catalogs(cluster=cluster, settings=settings, covariance=covariance)


def native_signal(
    layout,  # common observable row order
    n_probes,  # four or six two-point probes
):
    """Read the same native real-space observables as the MCMC likelihood."""
    if n_probes not in (4, 6):
        raise ValueError(f"n_probes={n_probes!r} must be 4 or 6")
    raw = cl.raw
    lens_count = len(LENS_DENSITY)
    richness_count = len(RICHNESS_EDGES)-1
    cluster_count = len(layout["count_positions"])
    angle_count = len(THETA_EDGES)-1
    signal = np.zeros(len(layout["two_point_positions"])+cluster_count)
    positions = layout["two_point_positions"].reshape(-1, angle_count)

    # Wrappers return arrays with angle first, then bin indices. The raw
    # cg and cc tables are uncalibrated: the likelihood applies the cluster
    # selection factor to cg and its square to cc. w_sigma includes the
    # Y transformation, selection and shear calibration already.
    galaxy_clustering = raw.w_gg_tomo()
    selection = raw.get_cluster_selection_factor()
    cluster_galaxy = raw.w_cg_tomo(limber=0)
    cluster_cluster = raw.w_cc_tomo(limber=0)
    cluster_shear = raw.w_sigma_cluster_tomo()
    if 6 == n_probes:
        shear_plus, shear_minus = raw.xi_pm_tomo()
        galaxy_shear = raw.w_gammat_tomo()
    first_source = lens_count + cluster_count
    end = first_source + len(SOURCE_DENSITY)
    for (kind, first_field, second_field), indices in zip(
        layout["rows"],
        positions,
        strict=True,
    ):
        # Both examples use the full covariance layout. Optical shear and
        # galaxy-shear rows are removed from the four-probe result below.
        if not (0 <= first_field < end and 0 <= second_field < end):
            raise ValueError(
                f"Field indices outside the catalog in row "
                f"{(kind, first_field, second_field)}. Check the field order "
                f"and choose indices from 0 to {end-1}."
            )
        if (KIND_CLUSTERING == kind and first_field < lens_count
                and second_field < lens_count):
            signal[indices] = galaxy_clustering[:, first_field, second_field]
        elif (KIND_GAMMA_T == kind and first_field < lens_count
              and second_field >= first_source):
            if 6 == n_probes:
                signal[indices] = galaxy_shear[
                    :, first_field, second_field-first_source,
                ]
        elif (kind in (KIND_XI_PLUS, KIND_XI_MINUS)
              and min(first_field, second_field) >= first_source):
            if 6 == n_probes:
                shear = shear_plus if KIND_XI_PLUS == kind else shear_minus
                signal[indices] = shear[
                    :, first_field-first_source, second_field-first_source,
                ]
        elif lens_count <= first_field < first_source:
            cluster_redshift_bin, richness_bin = divmod(
                first_field-lens_count, richness_count,
            )
            if KIND_GAMMA_T == kind and second_field >= first_source:
                signal[indices] = cluster_shear[
                    :, richness_bin, cluster_redshift_bin, second_field-first_source,
                ]
            elif KIND_CLUSTERING == kind and second_field < lens_count:
                signal[indices] = (selection[cluster_redshift_bin]
                                   *cluster_galaxy[
                                       :, richness_bin, cluster_redshift_bin,
                                       second_field,
                                   ])
            elif KIND_CLUSTERING == kind and lens_count <= second_field < first_source:
                other_redshift_bin, other_richness_bin = divmod(
                    second_field-lens_count, richness_count,
                )
                if other_redshift_bin != cluster_redshift_bin:
                    raise ValueError(
                        f"Cluster pair {(first_field, second_field)} "
                        "crosses redshift bins. Pair clusters in the same bin."
                    )
                signal[indices] = (
                    selection[cluster_redshift_bin]**2
                    *cluster_cluster[
                        :, richness_bin, other_richness_bin,
                        cluster_redshift_bin,
                    ]
                )
            else:
                raise ValueError(
                    f"Unexpected cluster row {(kind, first_field, second_field)}. "
                    "Use a cluster paired with a lens, cluster or source."
                )
        else:
            raise ValueError(
                f"Unexpected forecast row {(kind, first_field, second_field)}. "
                "Rebuild the layout with the same lens and source bins."
            )
    signal[layout["count_positions"]] = raw.N_cluster_tomo().T.ravel()
    return signal


def forecast_settings(cluster):
    """Use the independent production covariance resolution and halo model."""
    # Integrate each radial panel separately. Place boundaries at the
    # cluster bin edges and support edges to resolve the narrow selection.
    support = np.any(0 < cluster[:, 1:], axis=1)
    survey_edges = cluster[support, 0][[0, -1]]
    z_panels = np.sort(np.r_[1e-5, 0.1, survey_edges, CLUSTER_EDGES,
                             1.0, 1.5, 2.0, 3.2])[::-1]
    return {
        **cov.covariance_accuracy(),
        "cosmology": COVARIANCE_COSMOLOGY,
        "area_deg2": AREA_DEG2,
        "lens_density_arcmin2": LENS_DENSITY,
        "source_density_arcmin2": SOURCE_DENSITY,
        "sigma_e_component": SIGMA_E,
        "bias": GALAXY_BIAS,
        "theta_edges_arcmin": THETA_EDGES,
        "a_edges": 1/(1 + z_panels),
        "lnm_edges": cov.halo_mass_edges(),
        "gaussian": {"nonlimber": True, "rsd": True, "ia": "none"},
        "cg_lens_bin": MATCHED_LENS,
        "excluded_gammat": [],
        "cluster_lnm_bounds": np.log([1e12, 1e16]),  # Msun/h
        "cluster_ytransform": True,
    }


def mean_redshift(table):
    """Mean true redshift of each galaxy distribution on the uniform grid."""
    redshifts, density = table[:, 0], table[:, 1:]
    return (redshifts[:, None]*density).sum(axis=0)/density.sum(axis=0)


def mask_geometry(redshifts):
    """DES mask-generator fiducial geometry, with lengths in Mpc/h."""
    omega_m = MEAN_COSMOLOGY["omegam"]
    omega_gamma = 2.473e-5/(MEAN_COSMOLOGY["H0"]/100)**2

    def hubble(redshift_grid):
        return np.sqrt(omega_m*(1+redshift_grid)**3 + omega_gamma*(1+redshift_grid)**4 +
                       1-omega_m-omega_gamma)

    zfine = np.linspace(
        0.,
        np.max(redshifts),
        20001,
    )
    chi = 2997.92458*cumulative_trapezoid(
        1/hubble(zfine),
        x=zfine,
        initial=0.,
    )
    return np.interp(
        redshifts,
        zfine,
        chi,
    ), hubble(redshifts)


def scale_mask(
    layout,  # common observable row order
    lens,  # lens redshift samples
    source,  # source redshift samples
    cluster,  # cluster selection samples
):
    """Label all entries and apply the Y6 likelihood's physical scale cuts."""
    lens_count = lens.shape[1]-1
    source_count = source.shape[1]-1
    richness_count = len(RICHNESS_EDGES)-1
    cluster_count = (len(CLUSTER_EDGES)-1)*richness_count
    # The fixed analysis cuts use the unshifted n(z) and volume-weighted
    # mean redshift for clusters, with the mask generator's fiducial geometry.
    cluster_redshifts = cluster[:, 0]
    distance, expansion = mask_geometry(cluster_redshifts)
    volume_weight = distance**2/expansion
    volume_nz = np.column_stack(
        (cluster_redshifts, cluster[:, 1:]*volume_weight[:, None]),
    )
    lens_mean_z = mean_redshift(lens)
    source_mean_z = mean_redshift(source)
    cluster_mean_z = mean_redshift(volume_nz)
    lens_distance, _ = mask_geometry(lens_mean_z)
    cluster_distance, _ = mask_geometry(cluster_mean_z)
    # Use the area-weighted theta centers of DES real-space measurements.
    lo, hi = THETA_EDGES[:-1], THETA_EDGES[1:]
    theta = (2/3)*(hi**3 - lo**3)/(hi**2 - lo**2)
    theta_rad = theta*np.pi/10800

    ndata = len(layout["two_point_positions"])+len(layout["count_positions"])
    probe = np.full(
        ndata,
        "N",
        dtype="U12",
    )
    mask = np.ones(ndata, dtype=bool)
    coordinate = np.zeros(ndata)  # counts have no angular coordinate
    bins = np.full(
        (ndata, 2),
        -1,
        dtype=int,
    )
    angle_count = len(theta)
    positions = layout["two_point_positions"].reshape(-1, angle_count)
    source_first, source_second = np.triu_indices(source_count)
    pair_index = {}
    for index, (first, second) in enumerate(zip(source_first, source_second)):
        pair_index[(first, second)] = index
    # Convert an angular separation to a comoving length with chi*theta.
    # The lengths 6, 8, 16 and 2 below are all in Mpc/h.
    # Native forecast field IDs are [galaxies, clusters, sources].
    # Cluster category ID is redshift_bin * nr + richness_bin.
    for (kind, first_field, second_field), indices in zip(
        layout["rows"],
        positions,
        strict=True,
    ):
        coordinate[indices] = theta
        bins[indices] = (first_field, second_field)
        if kind in (KIND_XI_PLUS, KIND_XI_MINUS):
            probe[indices] = "xi_plus" if KIND_XI_PLUS == kind else "xi_minus"
            pair = pair_index[
                (first_field-lens_count-cluster_count,
                 second_field-lens_count-cluster_count)
            ]
            cut = (XIP_MIN if KIND_XI_PLUS == kind else XIM_MIN)[pair]
            mask[indices] = theta > cut
        elif KIND_GAMMA_T == kind and first_field < lens_count:
            probe[indices] = "gamma_t_gs"
            mask[indices] = 6 < theta_rad*lens_distance[first_field]
        elif KIND_CLUSTERING == kind and first_field < lens_count:
            probe[indices] = "w_gg"
            mask[indices] = 8 < theta_rad*lens_distance[first_field]
        elif KIND_CLUSTERING == kind and second_field < lens_count:
            probe[indices] = "w_cg"
            redshift = (first_field-lens_count)//richness_count
            mask[indices] = 8 < theta_rad*cluster_distance[redshift]
        elif KIND_CLUSTERING == kind:
            probe[indices] = "w_cc"
            redshift = (first_field-lens_count)//richness_count
            mask[indices] = 16 < theta_rad*cluster_distance[redshift]
        elif KIND_GAMMA_T == kind:
            # Y combines tangential shear values from this radius out to
            # the largest measured radius, removing sensitivity to the
            # mass profile inside the chosen scale cut.
            probe[indices] = "Y_cs"
            redshift = (first_field-lens_count)//richness_count
            source_bin = second_field-lens_count-cluster_count
            behind = source_mean_z[source_bin] > CLUSTER_EDGES[redshift+1]
            mask[indices] = behind & (2 < theta_rad*cluster_distance[redshift])
            # Y at R_max is identically zero and has zero variance.
            mask[indices[-1]] = False
        else:
            raise ValueError(
                f"Unexpected forecast row {(kind, first_field, second_field)}. "
                "Rebuild the layout with the same lens and source bins."
            )

    # Counts use one cluster field ID and no second field.
    bins[layout["count_positions"], 0] = lens_count + np.arange(cluster_count)
    return mask, probe, coordinate, bins


def build_observable_layout(
    lens,  # lens redshift samples
    source,  # source redshift samples
):
    """Build the common row order for the mean and covariance."""
    lens_count = lens.shape[1]-1
    source_count = source.shape[1]-1
    richness_count = len(RICHNESS_EDGES)-1
    cluster_redshift_count = len(CLUSTER_EDGES)-1
    return observable_layout(
        nlens=lens_count,
        nsource=source_count,
        ncluster_z=cluster_redshift_count,
        nrichness=richness_count,
        cg_lens_bin=MATCHED_LENS,
        nbin=len(THETA_EDGES)-1,
    )


def mean_prediction(
    threads,  # OpenMP worker count
    lens,  # lens redshift samples
    source,  # source redshift samples
    cluster,  # cluster selection samples
    layout,  # common observable row order
    n_probes,  # four or six two-point probes
    *,
    settings=None,  # mean-model numerical settings
    **overrides,  # explicit replacements for the selected settings
):
    """Calculate the cluster likelihood mean on the common row order."""
    initialize_catalogs(
        threads=threads,
        lens=lens,
        source=source,
        cluster=cluster,
        n_probes=n_probes,
        settings=settings,
        **overrides,
    )
    return native_signal(layout=layout, n_probes=n_probes)


def joint_covariance(
    threads,  # OpenMP worker count
    lens,  # lens redshift samples
    source,  # source redshift samples
    cluster,  # cluster selection samples
    layout,  # common observable row order
    mask,  # scale cuts for the full row order
    n_probes,  # four or six two-point probes
):
    """Calculate the independent joint halo covariance on the same rows."""
    # Reinitialize at the independent covariance accuracy and supported
    # physical model. The forecast supplies G, SSC and cNG for the same
    # angular observables, bin IDs and Y operator. Selection bias and
    # magnification of the mean have no matching joint halo covariance
    # implementation yet.
    settings = forecast_settings(cluster=cluster)
    initialize_catalogs(
        threads=threads,
        lens=lens,
        source=source,
        cluster=cluster,
        n_probes=n_probes,
        covariance=True,
        covariance_power_refinement=settings["power_refinement"],
    )
    return covariance_observables(layout=layout, mask=mask, settings=settings)


def covariance_observables(
    layout,  # common observable row order
    mask,  # scale cuts for the full row order
    settings,  # independent covariance settings
):
    def progress(
        stage,    # name of the covariance contribution
        elapsed,  # cumulative wall time in seconds
    ):
        if not stage.startswith("Matter shell"):
            print(f"{stage} in {elapsed:.1f} s (cumulative)", flush=True)

    joint = compute_forecast(
        interface=cl.raw,
        settings=settings,
        progress=progress,
    )
    for key in ("rows", "two_point_positions", "count_positions"):
        np.testing.assert_array_equal(layout[key], joint[key])
    valid = np.zeros(len(mask), dtype=bool)
    valid[joint["valid_indices"]] = True
    if np.any(mask & ~valid):
        invalid = np.count_nonzero(mask & ~valid)
        raise ValueError(
            f"Scale cuts kept {invalid} null Y modes. Exclude the last angular "
            "bin of each localized shear measurement before inversion."
        )
    return joint, settings


def package_archive(
    lens,  # lens redshift samples
    source,  # source redshift samples
    cluster,  # cluster selection samples
    signal,  # native likelihood prediction
    joint,  # joint covariance and row metadata
    settings,  # independent covariance settings
    mask,  # full-layout scale cuts
    probe,  # probe name for each full-layout entry
    theta,  # angular coordinate for each full-layout entry
    bins,  # field-bin indices for each full-layout entry
    n_probes,  # four or six two-point probes
    *,
    mean_settings=None,  # numerical settings actually used for the mean
):
    """Apply the probe selection and package the saved analysis arrays."""
    mean_settings = resolve_mean_settings(n_probes, mean_settings)
    lens_count = lens.shape[1]-1
    source_count = source.shape[1]-1
    richness_count = len(RICHNESS_EDGES)-1
    cluster_redshift_count = len(CLUSTER_EDGES)-1
    cluster_count = richness_count*cluster_redshift_count

    # CL+GC retains the three matched lens bins for w_gg. CL+3x2pt uses all
    # six lens bins and both optical shear observables.
    selected = slice(None)
    covariance_slice = np.s_[:, :]
    if 4 == n_probes:
        selected = np.isin(probe, [
            "w_cg",
            "w_cc",
            "Y_cs",
            "N",
        ])
        selected |= ("w_gg" == probe) & np.isin(bins[:, 0], MATCHED_LENS)
        covariance_slice = np.ix_(selected, selected)

    # Save field numbering and physical categories so each entry of
    # the vector and matrices can be traced to its native bin indices.
    data = dict(
        signal=signal[selected],
        covariance=joint["total"][covariance_slice],
        gaussian=joint["gaussian"][covariance_slice],
        ssc=joint["ssc"][covariance_slice],
        cng=joint["cng"][covariance_slice],
        mask=mask[selected],
        probe=probe[selected],
        theta_arcmin=theta[selected],
        bins=bins[selected],
        theta_edges_arcmin=THETA_EDGES,
        lens_nz=lens,
        source_nz=source,
        cluster_selection=cluster,
        cluster_redshift_edges=CLUSTER_EDGES,
        richness_edges=RICHNESS_EDGES,
        lens_photoz_edges=LENS_EDGES,
        cluster_mass_observable=MASS_OBSERVABLE,
        cluster_selection_parameters=SELECTION,
        galaxy_magnification=GALAXY_MAGNIFICATION,
        cluster_magnification=mean_settings.cluster_magnification,
        lens_photoz_shift=LENS_SHIFT,
        source_photoz_shift=SOURCE_SHIFT,
        cosmology_parameter=np.array(list(MEAN_COSMOLOGY)),
        cosmology_value=np.array(list(MEAN_COSMOLOGY.values())),
        covariance_cosmology_parameter=np.array(list(COVARIANCE_COSMOLOGY)),
        covariance_cosmology_value=np.array(list(COVARIANCE_COSMOLOGY.values())),
        covariance_cluster_kernel="abundance weighted",
        mean_cluster_kernel="volume only",
        mean_integration_accuracy=mean_settings.integration_accuracy,
        mean_integration_accuracy_ss=mean_settings.integration_accuracy_ss,
        mean_integration_accuracy_gs=mean_settings.integration_accuracy_gs,
        mean_lmax=mean_settings.lmax,
        mean_lmax_nonlimber=mean_settings.nonlimber_lmax,
        covariance_ell_max=settings["ell_max"],
        covariance_nonlimber_lmax=settings["nonlimber_lmax"],
        lens_density_arcmin2=LENS_DENSITY,
        source_density_arcmin2=SOURCE_DENSITY,
        sigma_e_component=SIGMA_E,
        linear_galaxy_bias=GALAXY_BIAS,
        area_deg2=AREA_DEG2,
        field_type=np.array(
            ["galaxy"]*lens_count + ["cluster"]*cluster_count
            + ["source"]*source_count,
        ),
        field_redshift_bin=np.r_[
            np.arange(lens_count),
            np.repeat(np.arange(cluster_redshift_count), richness_count),
            np.arange(source_count),
        ],
        field_richness_bin=np.r_[
            np.full(lens_count, -1),
            np.tile(np.arange(richness_count), cluster_redshift_count),
            np.full(source_count, -1),
        ],
        cluster_cng_model=joint["settings"]["cluster_cng_model"],
        count_cross_model=joint["settings"]["count_cross_model"],
        omitted_covariance_terms=np.array(joint["settings"]["omitted_terms"] + [
            "massive-neutrino effects",
            "galaxy and cluster magnification",
            "scale-dependent cluster selection correction",
            "volume-only cluster kernels",
        ]),
    )

    for name, value in asdict(mean_settings).items():
        key = f"mean_{name}"
        if name in ("cluster_magnification", "nonlimber_lmax"):
            continue
        if key not in data:
            data[key] = value
    return data


def joint_forecast(
    threads,  # OpenMP worker count
    n_probes,  # four or six two-point probes
    *,
    settings=None,  # mean-model numerical settings
    **overrides,  # explicit replacements for the selected settings
):
    """Compose the catalog, mean, covariance and archive stages."""
    mean_settings = resolve_mean_settings(n_probes, settings, **overrides)
    (
        lens,
        source,
        cluster,
    ) = analytic_catalogs()
    layout = build_observable_layout(lens=lens, source=source)
    (
        mask,
        probe,
        theta,
        bins,
    ) = scale_mask(
        layout=layout,
        lens=lens,
        source=source,
        cluster=cluster,
    )
    signal = mean_prediction(
        threads=threads,
        lens=lens,
        source=source,
        cluster=cluster,
        layout=layout,
        n_probes=n_probes,
        settings=mean_settings,
    )
    joint, settings = joint_covariance(
        threads=threads,
        lens=lens,
        source=source,
        cluster=cluster,
        layout=layout,
        mask=mask,
        n_probes=n_probes,
    )
    return package_archive(
        lens=lens,
        source=source,
        cluster=cluster,
        signal=signal,
        joint=joint,
        settings=settings,
        mask=mask,
        probe=probe,
        theta=theta,
        bins=bins,
        n_probes=n_probes,
        mean_settings=mean_settings,
    )
