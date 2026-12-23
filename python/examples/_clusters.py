"""Shared physics and scale cuts for the two synthetic DES Y6-like cluster examples.

The mean and the covariance are separate models:
  - the mean uses massive neutrinos (mnu = 0.06 eV), volume-only cluster
    kernels, the DES Y6 scale-dependent selection correction, and galaxy
    and cluster magnification;
  - the joint halo covariance uses massless neutrinos, cluster kernels
    weighted by the halo abundance, no selection correction and no
    magnification. The archive lists these omissions in
    omitted_covariance_terms.

Field IDs. The native forecast numbers the fields as [galaxies, clusters,
sources]: the 6 lens bins, then the 3 x 4 cluster categories (category =
redshift_bin * 4 + richness_bin), then the 4 source bins. Each layout row
is (kind, field A, field B) with a kind code KIND_* below.

How to read this module
-----------------------
The two cluster scripts write the stages out in compute(); the
functions here are the stages:
  1. analytic_catalogs, build_observable_layout and scale_mask: the
     samples, the common row order and the physical scale cuts;
  2. the mean, with ClusterMeanSettings (CLUSTER_4X2PT or CLUSTER_6X2PT)
     at MEAN_COSMOLOGY: prepare_catalogs resets the native model,
     cl.run_camb(**mean_camb_parameters(settings)) runs CAMB at the
     MCMC accuracy, refine_power_tables adds pk_k_refinement log-k
     nodes, cl.set_cosmology installs the run, finish_catalogs installs
     the cluster model and native_signal reads the mean;
  3. the covariance, at COVARIANCE_COSMOLOGY: prepare_catalogs and
     finish_catalogs with covariance=True around a second CAMB run at
     the covariance sampling (_common.covariance_camb_parameters),
     refined with the power_refinement of forecast_settings; then
     covariance_observables projects the joint matrix;
  4. package_archive selects the probes and collects the archive.
initialize_catalogs runs one model installation in one call,
mean_prediction and joint_covariance run stages 2 and 3, and
joint_forecast runs all four.

Run a script from the repository root, for example:

    python python/examples/des_y3_4x2pt_n.py --threads 4 --output des_4x2pt.npz
"""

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


# DES cluster synthetic Y6-like likelihood fiducial and survey parameters
# (H0 in km/s/Mpc, mnu in eV, As_1e9 = 10^9 A_s).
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
# The joint halo covariance accepts massless neutrinos only: the same
# point with mnu = 0.
COVARIANCE_COSMOLOGY = dict(MEAN_COSMOLOGY, mnu=0.0)

# Survey area in square degrees; 20 logarithmic angular bins from 2.5 to
# 250 arcminutes.
AREA_DEG2 = 4143.0
THETA_EDGES = np.geomspace(
    2.5,
    250.0,
    21,
)  # arcminutes
# Photometric redshift edges of the six lens bins and the three cluster
# redshift bins, and the edges of the four richness bins (lambda, the
# observed number of member galaxies). MATCHED_LENS is the lens bin paired
# with each cluster redshift bin in w_cg; CL+GC keeps w_gg only in these.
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
# Galaxy densities per square arcminute of each lens and source bin.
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
# 0.384666 is the dispersion of both ellipticity components together;
# dividing by sqrt(2) gives the value per component, about 0.272.
SIGMA_E = np.full(4, 0.384666/np.sqrt(2.0))  # per ellipticity component
# Linear bias and magnification-bias coefficient of each lens bin, and the
# fiducial photo-z shifts of each lens and source bin. The covariance
# keeps the shifts but sets the magnification to zero.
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
# The mean richness of a halo of mass M at redshift z is
#   <ln lambda> = ln(lambda0) + slope ln(M/M_piv) + z_slope ln((1+z)/1.45)
# with the native pivot M_piv = 5e14 Msun/h; the scatter adds to the
# Poisson term in quadrature. The DES Y6 selection correction multiplies
# each cluster leg of the w_cg and w_cc mean by
#   b_s1 + b_s2 exp(-theta chi(zbar)/r0),
# and b_sz, the power of (1+zbar)/1.45, is zero here.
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
# (0,0), (0,1), ... (3,3), from the cut table of the des_cluster project.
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
# Kind codes, the first column of each layout row: xi+, xi-, tangential
# shear (galaxy-galaxy lensing or cluster lensing) and clustering (w_gg,
# w_cg or w_cc). The field IDs of the row tell the probes of a kind apart.
KIND_XI_PLUS = 0
KIND_XI_MINUS = 1
KIND_GAMMA_T = 2
KIND_CLUSTERING = 3


def analytic_catalogs():
    """Build galaxy n(z) and the absolute cluster assignment probabilities.

    Returns:
      (lens, source, cluster):
        lens    = array [618, 7]: true redshift, then six normalized lens
                  n(z) selected with the photometric edges LENS_EDGES;
        source  = array [618, 5]: true redshift, then four normalized source
                  n(z) with equal galaxy counts;
        cluster = array [1142, 4]: true redshift from 0.15 to 0.7205, then
                  the probability that a cluster at that redshift is
                  observed in each of the three cluster redshift bins. These
                  columns are not normalized: the counts depend on them.
      Every redshift column holds sample positions (zmid_convention 1).
    """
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
    # [:, None] makes a column, so each array below has shape
    # [n_redshift, n_cluster_bin]: true redshift by observed bin.
    lower_edges, upper_edges = CLUSTER_EDGES[:-1], CLUSTER_EDGES[1:]
    sigma = 0.006*(1 + cluster_redshifts[:, None])
    left = (lower_edges - cluster_redshifts[:, None])/sigma
    right = (upper_edges - cluster_redshifts[:, None])/sigma
    # The probability is Phi(right) - Phi(left), with ndtr the Gaussian
    # cumulative distribution Phi. Below a bin (left > 0) both values are
    # close to 1 and the difference loses its digits; the equal form
    # Phi(-left) - Phi(-right) subtracts two small upper tails instead.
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
    """Numerical settings of the cluster mean, as in the des_cluster likelihood.

    frozen=True makes an instance read-only: dataclasses.replace returns
    a changed copy. kw_only=True requires every field by name. The
    covariance ignores these settings and keeps its own resolution.

    Fields:
      accuracy_boost       = global native grid multiplier in [1, 1024];
                             it is also CLAccuracyBoost of the CAMB
                             tables.
      internal_accuracyboost = positive fraction of the internal FAST-PT
          grid.
      integration_accuracy = signed native quadrature level in
                             [-126, 126].
      integration_accuracy_ss = positive node multiplier of the shear
          integrals; times 8192, the largest unscaled rule, it must fit
          a C int.
      integration_accuracy_gs = the same for the galaxy-shear integrals.
      lmax                 = largest multipole of the native tables.

      nonlimber_lmax       = largest multipole that FKEM corrects, from
                             32 to lmax.
      nonlimber_boost      = multiplier of the 512-node FKEM radial grid;
                             times accuracy_boost it must lie in
                             [32/512, 1024].
      nonlimber_zmax       = largest redshift of that grid, in [4, 40].
      gg_tolerance,
      gs_tolerance         = early-exit tolerances of the non-Limber
                             sums.

      cluster_magnification = magnification coefficient of the cluster
          sample in the mean; the covariance uses 0.

      pk_z_refinement      = positive integer multiplying the redshift
                             nodes of the power tables only.
      pk_k_refinement      = log-k intervals replacing each CAMB
                             interval; 1 keeps the CAMB grid.
      kmax                 = largest CAMB wavenumber in 1/Mpc.

    CLUSTER_4X2PT (CL+GC) keeps the defaults: quadrature level 1.
    CLUSTER_6X2PT (CL+3x2pt) uses level 2 with node multipliers 4 for
    shear and 2 for galaxy-shear.
    """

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
    """Return the mean's settings: the probe default or a given set, with overrides.

    Arguments:
      n_probes  = 4 selects CLUSTER_4X2PT, 6 selects CLUSTER_6X2PT.
      settings  = ClusterMeanSettings to use instead of that default
                  (default: None).
      overrides = field values that replace those of the selected
                  settings, checked again by __post_init__.

    Returns:
      A ClusterMeanSettings instance. The two defaults never change.

    Raises:
      ValueError for n_probes other than 4 or 6 or an invalid value;
      TypeError for settings of another type or an unknown field name.
    """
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
    """Return the cl.run_camb keywords of the mean at MEAN_COSMOLOGY.

    Arguments:
      settings = ClusterMeanSettings; accuracy_boost, pk_z_refinement and
                 kmax enter the CAMB call.

    Returns:
      The dictionary of _common.mcmc_camb_parameters for MEAN_COSMOLOGY.
    """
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
    """Reset the native model and install the galaxy part of one model.

    This is the first step of the mean or of the covariance. The caller
    then runs CAMB, installs the run with cl.set_cosmology and calls
    finish_catalogs with the same covariance flag.

    Arguments:
      threads    = positive OpenMP worker count.
      lens       = lens n(z) table [618, 7] of analytic_catalogs.
      source     = source n(z) table [618, 5].
      n_probes   = 4 or 6; the covariance always installs all six.
      settings   = ClusterMeanSettings of the mean; with covariance=True
                   the native defaults stay and settings is not read.
      covariance = False for the mean, True for the halo covariance:
                   Limber galaxy clustering and per-bin b3 values of
                   zero.

    Side effects:
      Clears the native model and installs the survey, probes, binning,
      samples, intrinsic-alignment and bias models, and for the mean
      its accuracy and non-Limber settings. No cosmology is installed.
    """
    raw = cl.raw
    cl.initialize(n_threads=threads)
    if not covariance:
        # Production data-vector quadrature: CL+GC uses level 1, while
        # CL+3x2pt uses level 2 with finer shear and galaxy-shear integrals.
        # settings.lmax is the largest multipole of the native tables. FKEM
        # corrects the clustering spectra below settings.nonlimber_lmax, up
        # to z = settings.nonlimber_zmax. Flag 0 switches low-rank FKEM off.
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
    # The covariance always installs all six probes, because both scripts
    # project the same joint covariance. galaxy_bias_evolution is the code
    # of the b3 slot of init_bias below: 1 derives b3 = b1 - 1 for the
    # mean, 0 reads the per-bin zeros.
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
    # offset. Both models use cubic interpolation (interpolation_type 0)
    # of the sample points, without the histogram and Akima reader.
    raw.init_photoz_histogram_akima(enabled=0)
    raw.init_photoz_conventions(interpolation_type=0, zmid_convention=1)
    raw.init_lens_sample_size(Ntomo=len(LENS_DENSITY))
    raw.set_lens_sample(nofz=lens)
    raw.init_source_sample_size(Ntomo=len(SOURCE_DENSITY))
    raw.set_source_sample(nofz=source)
    raw.init_ntomo_powerspectra()
    raw.init_adopt_limber_gg(adopt_limber_gg=use_limber)
    raw.init_adopt_limber_gs(adopt_limber_gs=1)
    # Perturbative galaxy bias (no HOD galaxy power) and no halo-model
    # alignment term. NLA with one power law in redshift, evaluated with
    # the C FAST-PT. Bias codes: b1, b2, bs2, b3 and magnification bias,
    # 0 reading one value per lens bin.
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
    """Install the nuisance values and the cluster model after the cosmology.

    Call it after cl.set_cosmology, with the covariance flag of
    prepare_catalogs.

    Arguments:
      cluster    = cluster selection table [1142, 4] of analytic_catalogs.
      settings   = ClusterMeanSettings; the mean reads its
                   cluster_magnification.
      covariance = False for the mean, True for the halo covariance:
                   abundance-weighted kernels, no selection correction,
                   no intrinsic shapes in cluster lensing and zero galaxy
                   and cluster magnification.

    Side effects:
      Replaces the native galaxy nuisance values and installs the
      cluster model, richness bins, cluster redshift selection, matched
      lens bins and mass-observable parameters, plus the selection
      parameters for the mean.
    """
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
    # Native codes of init_cluster_model:
    #   - mor_model 0: the lognormal mass-observable relation;
    #   - kernel_mode 0 volume only, 1 abundance weighted (int(True) = 1);
    #   - selection_model 0 none, 2 the DES Y6 correction of SELECTION;
    #   - ytransform 1: cluster lensing as the localized Y statistic;
    #   - include_ia 1: intrinsic shapes in the two-halo cluster lensing,
    #     with the optical NLA amplitude A1 (0 leaves them out);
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
    # hmf_alpha_mode 0 fixes the amplitude of the Tinker et al. (2010) mass
    # function at 0.368, as in the DES cluster analyses. Each slice of edges
    # is copied (.copy()), so the native calls receive owned contiguous
    # arrays rather than views of the module constants. The cluster table
    # holds sample positions (zmid_convention 1).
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
    """Install the chosen mean-model or halo-covariance physics and accuracy.

    One call runs one model installation: prepare_catalogs, cl.run_camb,
    refine_power_tables, cl.set_cosmology and finish_catalogs. The mean
    runs CAMB at MEAN_COSMOLOGY with mean_camb_parameters and refines
    the k tables by settings.pk_k_refinement. The covariance runs it at
    COVARIANCE_COSMOLOGY with _common.covariance_camb_parameters and
    refines them by covariance_power_refinement.

    Arguments:
      threads, lens, source and n_probes as in prepare_catalogs.
      cluster             = cluster selection table [1142, 4].
      covariance          = False for the mean, True for the covariance.
      settings, overrides = as in resolve_mean_settings.
      covariance_power_refinement = log-k intervals per CAMB interval for
          the covariance; None reads power_refinement of
          cov.covariance_accuracy() (default: None).

    Side effects:
      Resets the native model and leaves the chosen model installed.
    """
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
    """Read the same native real-space observables as the MCMC likelihood.

    Each layout row is filled from the native wrapper of its probe, found
    from the kind code and the two field IDs. The counts go to the count
    positions. With four probes the shear and galaxy-shear rows stay zero;
    package_archive removes them.

    Arguments:
      layout   = dictionary of build_observable_layout.
      n_probes = 4 or 6.

    Returns:
      Array [n_data], n_data = n_row x 20 angles + 12 counts: the mean in
      the layout order. Correlations are dimensionless; Y_cs is the
      localized cluster lensing; counts are absolute expected numbers.

    shape flow:
      w_gg_tomo  [n_theta, n_lens, n_lens]            -> lens autos
      w_cg_tomo  [n_theta, n_richness, n_cluster_z, n_lens]
                 x selection [n_cluster_z, n_theta]
      w_cc_tomo  [n_theta, n_richness, n_richness, n_cluster_z]
                 x selection^2
      w_sigma_cluster_tomo [n_theta, n_richness, n_cluster_z, n_source]
      xi_pm_tomo, w_gammat_tomo (six probes only)
      N_cluster_tomo [n_richness, n_cluster_z] -> transposed and flattened
          to [n_cluster_z * n_richness], richness fastest

    legend: n_theta = 20 angular bins, n_lens = 6, n_source = 4,
            n_cluster_z = 3 cluster redshift bins, n_richness = 4.

    Raises:
      ValueError for n_probes other than 4 or 6, a field ID outside the
      catalog, a cluster pair across redshift bins or an unknown row.
    """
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
    # N_cluster_tomo is [richness, cluster redshift]. The transpose makes it
    # [cluster redshift, richness], and ravel lists it row by row, so entry
    # redshift_bin * 4 + richness_bin matches the cluster category order.
    signal[layout["count_positions"]] = raw.N_cluster_tomo().T.ravel()
    return signal


def forecast_settings(cluster):
    """Use the independent production covariance resolution and halo model.

    Arguments:
      cluster = cluster selection table [1142, 4] of analytic_catalogs.

    Returns:
      The settings dictionary of the cluster compute_forecast: the
      resolution of cov.covariance_accuracy, the massless covariance
      cosmology, the area, the noise inputs (densities per square arcminute
      and shape dispersion per component), the lens bias, the angular edges
      in arcminutes, the radial panels a_edges, the halo-mass edges, the
      Gaussian model (non-Limber, with redshift-space distortions, no
      intrinsic alignment), the matched lens bins, no excluded galaxy-shear
      pair, the cluster halo-mass range (ln M for M from 1e12 to 1e16
      Msun/h), and the localized Y statistic for cluster lensing.
    """
    # Integrate each radial panel separately. Place boundaries at the
    # cluster bin edges and support edges to resolve the narrow selection.
    # support marks redshifts with a positive selection in any bin; [[0, -1]]
    # takes its first and last redshift. np.r_ joins the numbers and arrays
    # into one array, and [::-1] orders the panels from high to low z.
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
    """Mean true redshift of each galaxy distribution on the uniform grid.

    On a uniform grid the integral ratio int z n(z) dz / int n(z) dz
    reduces to a ratio of sums, so the grid spacing cancels.

    Arguments:
      table = array [n_z, n_bin + 1]: redshift, then one n(z) per bin.

    Returns:
      Array [n_bin] of mean redshifts.
    """
    redshifts, density = table[:, 0], table[:, 1:]
    return (redshifts[:, None]*density).sum(axis=0)/density.sum(axis=0)


def mask_geometry(redshifts):
    """DES mask-generator fiducial geometry, with lengths in Mpc/h.

    The scale cuts are a fixed analysis choice. The DES mask generator
    computes them once in a flat model with matter, photons and a
    cosmological constant at the fiducial point. This function repeats
    that calculation instead of calling CAMB or CosmoLike, so the cuts
    stay the same whatever cosmology the model is evaluated at.

    Arguments:
      redshifts = array of nonnegative redshifts.

    Returns:
      (chi, E): the comoving distance in Mpc/h and the dimensionless
      expansion rate E(z) = H(z)/H0, each with the shape of redshifts.
    """
    omega_m = MEAN_COSMOLOGY["omegam"]
    # Photon density today, Omega_gamma h^2 = 2.473e-5.
    omega_gamma = 2.473e-5/(MEAN_COSMOLOGY["H0"]/100)**2

    def hubble(redshift_grid):
        """E(z) of the flat model; the cosmological constant fills the rest."""
        return np.sqrt(omega_m*(1+redshift_grid)**3 + omega_gamma*(1+redshift_grid)**4 +
                       1-omega_m-omega_gamma)

    # chi(z) = (c/H0) int_0^z dz'/E(z'), with c/H0 = 2997.92458 Mpc/h, by
    # the trapezoid rule on 20001 points; initial=0 makes chi(0) = 0.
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
    """Label all entries and apply the Y6 likelihood's physical scale cuts.

    Most cuts convert an angle to a comoving separation, chi(zbar) theta,
    at the mean redshift zbar of the sample. An entry is kept when
      - xi+ and xi-: theta exceeds the angle of XIP_MIN or XIM_MIN for its
        source pair;
      - galaxy-galaxy lensing: chi theta > 6 Mpc/h at the lens bin;
      - w_gg and w_cg: chi theta > 8 Mpc/h at the lens or cluster bin;
      - w_cc: chi theta > 16 Mpc/h at the cluster bin;
      - cluster lensing Y_cs: the source bin lies behind the cluster bin
        (mean source redshift above its upper edge) and chi theta > 2
        Mpc/h; the last angle, where Y is zero by construction, is always
        removed;
      - counts: always.
    The cluster mean redshift weights the selection by the comoving volume,
    chi^2/E(z) per unit redshift.

    Arguments:
      layout  = dictionary of build_observable_layout.
      lens    = lens n(z) table [618, 7].
      source  = source n(z) table [618, 5].
      cluster = cluster selection table [1142, 4].

    Returns:
      (mask, probe, coordinate, bins), one entry per data-vector element:
        mask       = boolean [n_data]; True keeps the entry;
        probe      = names [n_data]: xi_plus, xi_minus, gamma_t_gs, w_gg,
                     w_cg, w_cc, Y_cs or N;
        coordinate = area-weighted angular bin centers in arcminutes, 0 for
                     counts;
        bins       = int [n_data, 2]: the two global field IDs; a count has
                     its cluster field ID and -1.
    """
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
    # pi/10800 = pi/(180 x 60) converts arcminutes to radians.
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
    # Map each source pair (i, j), i <= j, to its position in XIP_MIN and
    # XIM_MIN; np.triu_indices lists the pairs in that order.
    source_first, source_second = np.triu_indices(source_count)
    pair_index = {}
    for index, (first, second) in enumerate(zip(source_first, source_second)):
        pair_index[(first, second)] = index
    # Convert an angular separation to a comoving length with chi*theta.
    # The lengths 6, 8, 16 and 2 below are all in Mpc/h.
    # Native forecast field IDs are [galaxies, clusters, sources].
    # Cluster category ID is redshift_bin * richness_count + richness_bin.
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
    """Build the common row order for the mean and covariance.

    Arguments:
      lens   = lens n(z) table [618, 7]; its columns set the lens count.
      source = source n(z) table [618, 5]; its columns set the source count.

    Returns:
      The observable_layout dictionary of cosmolike_notebook_utils: rows
      int32 [n_row, 3] (kind, field A, field B), two_point_positions
      [n_row x 20], the positions of the 12 counts and of the cluster
      lensing rows. Positions refer to the full data vector, counts
      included.
    """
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
    """Calculate the cluster likelihood mean on the common row order.

    Arguments:
      threads, lens, source, cluster and n_probes as in
      initialize_catalogs; layout as in native_signal; settings and
      overrides as in resolve_mean_settings.

    Returns:
      The array [n_data] of native_signal.

    Side effects:
      Resets the native model and leaves the mean installed.
    """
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
    """Calculate the independent joint halo covariance on the same rows.

    Arguments:
      threads, lens, source, cluster and n_probes as in
      initialize_catalogs; layout and mask as in covariance_observables.

    Returns:
      (joint, settings) of covariance_observables.

    Side effects:
      Resets the native model, leaves the covariance model installed and
      prints the cumulative time of each covariance stage.
    """
    # Reinitialize at the independent covariance accuracy and with the
    # physical model the joint halo covariance implements. The forecast
    # supplies G, SSC and cNG for the same angular observables, bin IDs
    # and Y operator. The covariance has no terms for the selection
    # correction and the magnification of the mean.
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
    """Project the joint G, SSC and cNG matrices of the installed covariance model.

    Call it after the covariance model is installed (finish_catalogs
    with covariance=True).

    Arguments:
      layout   = dictionary of build_observable_layout; the forecast must
                 return the same rows and positions.
      mask     = boolean [n_data] scale cuts of scale_mask.
      settings = dictionary of forecast_settings.

    Returns:
      (joint, settings): the dictionary of compute_forecast (total,
      gaussian, ssc, cng, valid_indices and its settings record) and the
      settings it received.

    Raises:
      AssertionError when the forecast layout differs from layout;
      ValueError when mask keeps one of the null Y entries.

    Side effects:
      Prints the cumulative time of each covariance stage.
    """
    def progress(
        stage,    # name of the covariance contribution
        elapsed,  # cumulative wall time in seconds
    ):
        """Print one covariance stage; the many matter-shell steps stay silent."""
        if not stage.startswith("Matter shell"):
            print(f"{stage} in {elapsed:.1f} s (cumulative)", flush=True)

    joint = compute_forecast(
        interface=cl.raw,
        settings=settings,
        progress=progress,
    )
    for key in ("rows", "two_point_positions", "count_positions"):
        np.testing.assert_array_equal(layout[key], joint[key])
    # valid_indices leaves out the last angle of each Y row, where Y and its
    # variance are zero; a kept entry there would make the matrix singular.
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
    """Apply the probe selection and package the saved analysis arrays.

    Arguments:
      lens, source,
      cluster         = the tables of analytic_catalogs.
      signal          = array [n_data] of native_signal.
      joint, settings = the pair of covariance_observables.
      mask, probe,
      theta, bins     = the four arrays of scale_mask.
      n_probes        = 4 keeps the CL+GC rows: w_cg, w_cc, Y_cs, N and
                        w_gg of the matched lens bins; 6 keeps every row.
      mean_settings   = ClusterMeanSettings of the mean; None records the
                        probe default (default: None).

    Returns:
      The archive dictionary: signal, mask, probe, theta_arcmin and bins
      with one entry per measurement of the selected probes; the
      matrices covariance (the total), gaussian, ssc and cng on the same
      measurements; the catalogs, bin edges,
      nuisance values and both cosmologies; the field decoding arrays;
      the covariance approximations in omitted_covariance_terms; and the
      numerical settings of the mean as flat scalars: mean_lmax,
      mean_lmax_nonlimber, cluster_magnification and one
      mean_<field> per other field of mean_settings, for example
      mean_accuracy_boost.
    """
    mean_settings = resolve_mean_settings(n_probes, mean_settings)
    lens_count = lens.shape[1]-1
    source_count = source.shape[1]-1
    richness_count = len(RICHNESS_EDGES)-1
    cluster_redshift_count = len(CLUSTER_EDGES)-1
    cluster_count = richness_count*cluster_redshift_count

    # CL+GC retains the three matched lens bins for w_gg. CL+3x2pt uses all
    # six lens bins and both optical shear observables.
    # slice(None) is the index [:] and np.s_[:, :] the index [:, :]: with
    # six probes every row and both matrix axes are kept. np.ix_ selects
    # the same rows on both axes.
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

    # asdict lists every field of the settings. Two fields already have
    # archive keys (cluster_magnification and mean_lmax_nonlimber), and
    # the integration levels and lmax were saved above.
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
    """Compose the catalog, mean, covariance and archive stages in one call.

    The cluster scripts write these stages out in compute(); this entry
    point runs analytic_catalogs, build_observable_layout, scale_mask,
    mean_prediction, joint_covariance and package_archive.

    Arguments:
      threads   = positive OpenMP worker count.
      n_probes  = 4 for CL+GC or 6 for CL+3x2pt.
      settings,
      overrides = as in resolve_mean_settings.

    Returns:
      The archive dictionary of package_archive.
    """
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
