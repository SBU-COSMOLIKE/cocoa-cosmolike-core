"""DES Y3-like optical and CMB-lensing 6x2pt data vector and Gaussian covariance.

The optical probes are xi+, xi-, galaxy-galaxy lensing and galaxy
clustering in real space. Galaxy-CMB convergence and shear-CMB convergence
are also in real space. CMB convergence auto-power is measured in Fourier
bands. All catalog redshift distributions and CMB reconstruction noise
are synthetic. The tomographic bin counts, angular binning and scale
cuts match the DES Y3 x Planck PR4 baseline. The number densities are
rounded DES Y3 values. The CMB pixel window and bandpower response
are synthetic approximations with the project's multipole support.

The mean follows the numerical model of desy1xplanck EXAMPLE_MCMC4:
HMCode-2020 matter power, NLA with power-law redshift evolution,
perturbative galaxy bias and magnification, FKEM for clustering and
Limber for the other probes.
The synthetic fiducial uses zero point-mass and calibration offsets.
The Gaussian covariance assumes a common footprint (f_sky approximation).
The optical covariance uses analytic white pair noise. The CMB map has
colored reconstruction noise and its two cross probes use a filtered
map. The example omits connected non-Gaussian and super-sample covariance.
The native CMB auto projection integrates matter fluctuations to z=40
and adds a 16-node Gauss-Legendre tail for the rest, up to the
last-scattering surface.
The mean takes its largest multipole from the named setting of
--settings: 100000 for mcmc and fisher, 200000 for post. The covariance
installation keeps its own native controls, with lmax 75000. The
covariance sums the integer multipoles from 2 through 100000 and uses
independent CMB factors (2, 2, 4). The synthetic CMB noise uses no
measured map or covariance.
The scale-cut covariance is the matrix intended for inversion.

compute() runs redshift_distributions and initialize_model, then the four
numbered stages of its body:
  1. the measurement operators: bin-averaged real-space operators, the
     CMB pixel and beam windows and band operator (cmb_windows), and the
     filtered cross-correlation operators (cmb_operators);
  2. signal_prediction: the mean of all seven probes;
  3. the covariance spectra (optical_spectra, cmb_spectra and
     joint_spectra) at the covariance accuracy;
  4. the covariance: the native optical Gaussian block, then every block
     with a CMB observable (joint_covariance).
scale_cuts then labels each entry and applies the cuts. Field IDs count
the 6 lens bins, then the 4 source bins, then the CMB convergence kappa
(CMB_FIELD = 10).

The script installs two models, both at MCMC_COSMOLOGY. First,
initialize_model resets the native model, installs the survey and runs
CAMB for the mean at the named setting (mean_parameters). Stage 3 calls
initialize_model again with covariance=True: it resets the native model,
installs the survey with the covariance's own native controls and runs
CAMB at the covariance sampling (covariance_camb_parameters), with 8
log-k intervals per CAMB interval. --fisher adds a Fisher forecast from
the optical 3x2pt rows of lens bins 1 to 4 (_forecast.py) to the
archive. --debug [FILE.npz] saves both runs (labels mean and covariance)
in a separate archive.

Run from the repository root:

    python python/examples/des_y3_6x2pt_cmb.py --threads 4 --output des_cmb.npz

Add --plots DIRECTORY to draw the figures; --help lists every option.
"""

import numpy as np

import cosmolike_core as cl
from cosmolike_core import covariance as cov
from cosmolike_core.analytic_nz import smail_tomographic_nz
from cosmolike_notebook_utils.covariance.kernels import (
    correlation_pair_area,
    observed_spectra,
)

from _common import (
    MCMC_COSMOLOGY, Y3_LENS_DENSITY, Y3_SIGMA_E, Y3_SOURCE_DENSITY,
    covariance_camb_parameters,
    initialize_mean, mean_parameters, mean_metadata, resolve_settings,
    record_comparison,
    run_example,
)


raw = cl.raw
# The survey: 6 lens and 4 source bins over 4143 square degrees, linear
# bias and magnification-bias coefficient per lens bin, NLA [amplitude,
# redshift slope], and 30 logarithmic angular bins from 0.25 to 250
# arcminutes.
#   - the mean takes the largest multipole of its native tables from the
#     named setting; the archive keeps it as signal_lmax;
#   - COVARIANCE_ELL_MAX: the covariance sums the integer multipoles from
#     2 to this value;
#   - COVARIANCE_NQUAD: quadrature nodes of the bin average of each
#     real-space operator.
# The CMB measurement:
#   - CMB_CROSS_ELL_MIN, CMB_CROSS_ELL_MAX: multipoles kept in the filtered
#     map of the two cross-correlations;
#   - CMB_ELL_MIN, CMB_ELL_MAX: the multipole grid of the CMB blocks;
#   - CMB_NSIDE: HEALPix resolution of the pixel window;
#   - CMB_BAND_FIRST, CMB_BAND_LAST: the nine PR4 bands of the kappa auto
#     power, from 8 to 400;
#   - CMB_FWHM_ARCMIN: full width at half maximum of the Gaussian beam;
#   - CMB_FIELD: the field ID of kappa, after the lens and source bins.
NLENS = 6
NSOURCE = 4
AREA_DEG2 = 4143.0
LENS_BIAS = np.array([
    1.5,
    1.6,
    1.7,
    1.8,
    2.0,
    2.2,
])
THETA_EDGES_ARCMIN = np.geomspace(
    0.25,
    250.0,
    31,
)
COVARIANCE_ELL_MAX = 100_000
COVARIANCE_NQUAD = 96
MAGNIFICATION_BIAS = np.array([
    0.43,
    0.30,
    1.75,
    1.94,
    1.56,
    2.96,
])
IA_A1 = np.array([0.7, -1.7])
CMB_CROSS_ELL_MIN = 8
CMB_CROSS_ELL_MAX = 2048
CMB_ELL_MIN = 2
CMB_ELL_MAX = 2500
CMB_NSIDE = 1024
CMB_BAND_FIRST = np.array([
    8,
    41,
    85,
    130,
    175,
    220,
    265,
    310,
    355,
])
CMB_BAND_LAST = np.array([
    40,
    84,
    129,
    174,
    219,
    264,
    309,
    354,
    400,
])
CMB_FWHM_ARCMIN = 7.0
CMB_FIELD = NLENS + NSOURCE


def redshift_distributions():
    """Generate true-redshift densities from analytic photometric samples.

    Returns:
      (lens_nz, source_nz): arrays [700, 7] and [700, 5], redshift at each
      sample point, then one normalized n(z) per bin. The lenses use the
      photometric edges of the six MagLim bins; the sources have equal
      counts.
    """
    z = np.linspace(
        0.005,
        3.5,
        700,
    )
    lens_nz = smail_tomographic_nz(
        z_grid=z,
        z0=0.38,
        alpha=1.5,
        sigma_z0=0.025,
        bin_edges=[
            0.20,
            0.40,
            0.55,
            0.70,
            0.85,
            0.95,
            1.05,
        ],
    )
    source_nz = smail_tomographic_nz(
        z_grid=z,
        z0=0.49,
        alpha=1.5,
        sigma_z0=0.055,
        n_equal_bins=NSOURCE,
    )
    return lens_nz, source_nz


def initialize_model(
    threads,                # OpenMP workers
    lens_nz,                # z and lens densities by bin
    source_nz,              # z and source densities by bin
    *,
    debug=None,             # optional archive of CAMB inputs
    settings="mcmc",
    covariance=False,
    cosmology=None,
):
    """Install the model of the mean or of the covariance on the analytic samples.

    Arguments:
      threads    = positive OpenMP worker count.
      lens_nz    = array [700, 7] of redshift_distributions.
      source_nz  = array [700, 5] of redshift_distributions.
      debug      = dictionary of _common.debug_archive, or None.
      settings   = name or MeanSettings of the mean (default "mcmc").
      covariance = False for the mean; True for the covariance, with its
                   own native controls and CAMB sampling.
      cosmology  = cl.run_camb cosmology keywords of the mean, or None
                   for MCMC_COSMOLOGY; the covariance always uses
                   MCMC_COSMOLOGY.

    Side effects:
      Clears the native model, installs the survey, the 6x2pt probes,
      the samples and the models, runs CAMB at the setting of the mean
      or at the covariance sampling, installs the run with
      cl.set_cosmology and sets the nuisance values. With debug,
      records the run under the label mean or covariance.
    """
    mean = resolve_settings(settings, adopt_limber_ss=1)
    if covariance:
        # Keep the covariance independent even after a high-resolution mean.
        cl.initialize(
            n_threads=threads, lmax=75_000, lmax_nonlimber=150,
            nonlimber_zmax=4., nonlimber_tolerance_gg=0.002,
            nonlimber_tolerance_gs=0.01,
        )
    else:
        initialize_mean(threads, mean)
    raw.init_survey_parameters(
        surveyname="DES_Y3_analytic",
        area=AREA_DEG2,
        sigma_e=float(np.sqrt(np.mean(Y3_SIGMA_E**2))),
    )
    raw.init_probes_cmb(possible_probes="6x2pt")
    raw.init_cosmo_runmode(is_linear=False)
    raw.init_binning(
        ntheta_bins=30,
        theta_min_arcmin=0.25,
        theta_max_arcmin=250.,
    )
    raw.init_adopt_limber_gs(adopt_limber_gs=1)
    raw.init_adopt_limber_gg(adopt_limber_gg=0)
    raw.init_adopt_limber_ss(adopt_limber_ss=1)

    # The analytic samples supply densities at z_mid, unlike the
    # project's histograms in Z_LOW. Use its cubic spline interpolation.
    raw.init_photoz_conventions(interpolation_type=0, zmid_convention=1)
    raw.init_lens_sample_size(Ntomo=NLENS)
    raw.set_lens_sample(nofz=lens_nz)
    raw.init_source_sample_size(Ntomo=NSOURCE)
    raw.set_source_sample(nofz=source_nz)
    raw.init_ntomo_powerspectra()

    # NLA (ia_model 0) with one power law in redshift (ia_redshift_evolution
    # 3) and the C FAST-PT (ia_code 0). Bias codes, in the order b1, b2,
    # bs2, b3 and magnification bias: 0 reads one value per lens bin and 1
    # in the b3 slot derives b3 = b1 - 1.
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
    ])
    if covariance:
        run = cl.run_camb(**covariance_camb_parameters(MCMC_COSMOLOGY))
        refinement = 8
    else:
        point = MCMC_COSMOLOGY if cosmology is None else cosmology
        run = cl.run_camb(**mean_parameters(point, mean))
        refinement = mean.pk_k_refinement
    run = cl.covariance.refine_power_tables(run, refinement=refinement)
    cl.set_cosmology(run)
    record_comparison(debug, run, "covariance" if covariance else "mean")
    set_nuisance()


def set_nuisance(*, bias=LENS_BIAS, ia=IA_A1, dz_lens=None, dz_source=None,
                 calibration=None):
    """Install the parameters varied by the optical forecast."""
    # A1 is the amplitude at the IA pivot and eta is its redshift slope.
    raw.set_nuisance_ia(
        A1=ia,
        A2=np.zeros(2),
        B_TA=np.zeros(1),
    )
    zero = np.zeros(NLENS)
    raw.set_nuisance_bias(
        B1=bias,
        B2=zero,
        B_MAG=MAGNIFICATION_BIAS,
        B3nl=zero,
        BK=zero,
    )
    raw.set_nuisance_clustering_photoz(
        bias=zero if dz_lens is None else dz_lens, stretch=np.ones(NLENS),
    )
    raw.set_nuisance_shear_photoz(
        bias=np.zeros(NSOURCE) if dz_source is None else dz_source,
    )
    raw.set_nuisance_shear_calib(
        M=np.zeros(NSOURCE) if calibration is None else calibration,
    )


def optical_spectra(ell):
    """Return every optical field pair, including unmeasured lens crosses.

    Arguments:
      ell = float array [n_ell] of multipoles >= 2.

    Returns:
      Array [n_ell, 10, 10] of dimensionless spectra between the 10
      optical fields (lens bins first, then source bins), symmetric in the
      two field indices, with the extra factor of observed_spectra on each
      source leg.

    Side effects:
      Registers every lens cross pair with the native library.
    """
    # The measured vector contains lens autos only. Wick contractions
    # nonetheless require all lens crosses. Evaluate those with the native
    # FKEM/Limber hybrid, which includes magnification and RSD.
    # The native call takes the lens pairs i < j flattened: i, j, i, j, ...
    cross_pairs = []
    for first in range(NLENS):
        for second in range(first + 1, NLENS):
            cross_pairs.extend((first, second))
    raw.init_gg_cross_pairs(pairs_flat=cross_pairs)
    gg = raw.C_gg_cross_tomo(ell)
    gs = raw.C_gs_tomo_limber(ell)
    ss, _ = raw.C_ss_tomo_limber(ell)
    # Native ss fills only the upper triangle. Mirror its off-diagonal
    # entries to obtain the symmetric field matrix.
    ss = ss + ss.transpose(
        0,
        2,
        1,
    )
    diagonal = np.arange(NSOURCE)
    ss[:, diagonal, diagonal] *= 0.5
    spectra = np.empty((len(ell), CMB_FIELD, CMB_FIELD))
    spectra[:, :NLENS, :NLENS] = gg
    spectra[:, :NLENS, NLENS:] = gs
    spectra[:, NLENS:, :NLENS] = gs.transpose(
        0,
        2,
        1,
    )
    spectra[:, NLENS:, NLENS:] = ss
    # NLA has no BB signal. White B-mode shape noise is handled by the
    # native Gaussian covariance's real-space pair-noise terms.
    return observed_spectra(
        spectra=spectra,
        ell=ell,
        nlens=NLENS,
    )


def cmb_spectra(ell):
    """Read the native CMB convergence spectra, before the map filters.

    Arguments:
      ell = float array [n_ell] of multipoles >= 2.

    Returns:
      (gk, ks, kk): Limber spectra [n_ell, 6] of galaxy-kappa, [n_ell, 4]
      of kappa-shear and [n_ell] of the kappa auto power, dimensionless.
    """
    gk = raw.C_gk_tomo_limber(ell)
    ks = raw.C_ks_tomo_limber(ell)
    kk = np.asarray(raw.C_kk_limber(ell)).reshape(-1)
    # Same conversion as observed_spectra, on the single shear leg of ks:
    # one factor R = sqrt((ell-1)(ell+2)/(ell(ell+1))), the extra factor
    # that the core's real-space kernels contain per source leg.
    source_factor = np.sqrt((ell-1)*(ell+2)/(ell*(ell+1)))
    return gk, ks*source_factor[:, None], kk


def joint_spectra(
    ell,                    # multipoles on the CMB grid
    optical,                # optical spectra by multipole and field pair
):
    """Pack the CMB and optical spectra into a single symmetric field matrix.

    Arguments:
      ell     = float array [n_ell] of the CMB multipole grid.
      optical = array [n_ell, 10, 10] of optical_spectra on the same grid.

    Returns:
      Array [n_ell, 11, 11]: the optical block, then kappa as field 10.
    """
    (
        gk,
        ks,
        kk,
    ) = cmb_spectra(ell)
    spectra = np.empty((len(ell), CMB_FIELD+1, CMB_FIELD+1))
    spectra[:, :CMB_FIELD, :CMB_FIELD] = optical
    spectra[:, :NLENS, CMB_FIELD] = gk
    spectra[:, CMB_FIELD, :NLENS] = gk
    spectra[:, NLENS:CMB_FIELD, CMB_FIELD] = ks
    spectra[:, CMB_FIELD, NLENS:CMB_FIELD] = ks
    spectra[:, CMB_FIELD, CMB_FIELD] = kk
    return spectra


def cmb_reconstruction_noise(ell):
    """Illustrative convergence noise power, dimensionless C_ell units.

    Arguments:
      ell = float array of multipoles > 0.

    Returns:
      N_ell^kk with the shape of ell.
    """
    # A broad minimum on intermediate scales and rising noise at high ell.
    # This analytic curve stands in for a reconstructed map's N_ell^kk.
    return 1.5e-7 * ((ell/100.0)**(-0.25) + (ell/750.0)**2)


# Each row below is one observable and two field IDs. The order matches
# the native optical kernels, followed by the three CMB observables.
NAMES = np.array([
    "xi_plus",
    "xi_minus",
    "gamma_t",
    "w_theta",
    "gk",
    "ks",
    "kk",
])


def measured_pairs():
    """Keep all three sets of cross-correlations with the optical survey.

    Returns:
      (optical, rows): the optical rows of observable_rows and the rows of
      all seven probes, int32 [n_row, 3] (kind, field A, field B). Kinds
      index NAMES: 4 galaxy-kappa, 5 kappa-shear, 6 kappa-kappa. The rows
      add one gk row per lens bin, one ks row per source bin and one kk.
    """
    # Field IDs first count lens bins, then source bins, then kappa.
    optical = cov.observable_rows(nlens=NLENS, nsource=NSOURCE)
    gk = [(4, lens, CMB_FIELD) for lens in range(NLENS)]
    ks = [(5, CMB_FIELD, NLENS + source) for source in range(NSOURCE)]
    kk = [(6, CMB_FIELD, CMB_FIELD)]
    return optical, np.vstack((optical, gk, ks, kk)).astype(np.int32)


def scale_cuts(
    rows,                   # observable code and two field IDs per row
    band_centers,           # mode-weighted CMB multipoles
):
    """Assign a physical scale and a pair of catalog bins to each entry.

    Arguments:
      rows         = int32 [n_row, 3] of measured_pairs; the last row is kk.
      band_centers = float [9] mode-weighted centers of the kk bands.

    Returns:
      Dictionary with one entry per measurement: probe (NAMES), bins
      [n_data, 2] (local lens or source bins, -1 for kappa), mask (True
      keeps the entry; every kk band is kept), theta_arcmin (NaN for the
      bands) and ell (NaN for the angular entries).
    """
    theta = np.asarray(raw.get_binning_real_space()).reshape(-1)
    # The zero-based first retained angular bin per lens bin reproduces
    # the mask of the DES Y3 x Planck PR4 6x2pt MagLim baseline exactly.
    # A first bin of 30 removes the entire lens bin. Kappa-shear keeps the
    # bins from 18, and xi+ and xi- the bins from 10.
    galaxy_cuts = {
        "gamma_t": [
            20,
            19,
            17,
            16,
            30,
            30,
        ],
        "w_theta": [
            21,
            20,
            18,
            18,
            30,
            30,
        ],
        "gk":      [
            20,
            19,
            18,
            17,
            30,
            30,
        ],
    }
    minimum = []
    for kind, first, _ in rows[:-1]:  # kk uses multipole bands
        name = NAMES[kind]
        if name in galaxy_cuts:
            minimum.append(galaxy_cuts[name][first])
        elif "ks" == name:
            minimum.append(18)
        else:
            minimum.append(10)
    # Broadcasting [1, n_theta] against [n_row - 1, 1] compares every angle
    # index with the first kept bin of every angular row.
    angular_mask = np.arange(len(theta))[None, :] >= np.asarray(minimum)[:, None]

    # Repeat each pair for all its scales. Record local bin numbers and
    # use -1 for kappa, which has no tomographic bin. NaN in a coordinate
    # means the measurement lives in the other space.
    nband = len(band_centers)
    angular_rows = np.repeat(
        rows[:-1],
        len(theta),
        axis=0,
    )
    band_rows = np.repeat(
        rows[-1:],
        nband,
        axis=0,
    )
    entries = np.vstack((angular_rows, band_rows))
    local_id = np.r_[np.arange(NLENS), np.arange(NSOURCE), -1]
    return dict(
        probe=NAMES[entries[:, 0]],
        bins=local_id[entries[:, 1:]],
        mask=np.r_[angular_mask.ravel(), np.ones(nband, dtype=bool)],
        theta_arcmin=np.r_[np.tile(theta, len(minimum)), np.full(nband, np.nan)],
        ell=np.r_[np.full(angular_mask.size, np.nan), band_centers],
    )


def cmb_windows(cmb_ell):
    """Set up the synthetic measurement response for the CMB probes.

    Arguments:
      cmb_ell = float array [n_cmb_ell] of the multipoles 2 to 2500.

    Returns:
      (pixel_window, cross_filter, bands, offsets):
        pixel_window = [n_cmb_ell] Gaussian approximation of the HEALPix
                       pixel response;
        cross_filter = [n_cmb_ell] pixel window times the beam, zero outside
                       multipoles 8 to 2048;
        bands        = [9, n_cmb_ell] mode-weighted band operator;
        offsets      = [9] additive band corrections, zero here.
    """
    # Approximate the HEALPix pixel window by a Gaussian with the same
    # small-angle second moment as a square pixel of area 4pi/(12 Nside^2).
    pixel_area = 4*np.pi / (12*CMB_NSIDE**2)
    pixel_sigma = np.sqrt(pixel_area/12)
    pixel_window = np.exp(-0.5*cmb_ell*(cmb_ell+1)*pixel_sigma**2)

    # Synthetic mode-weighted bands have the exact PR4 band boundaries.
    # They use no measured primary-CMB corrections or band offsets.
    bands = raw.covariance_bandpower_operator(
        first=CMB_BAND_FIRST,
        last=CMB_BAND_LAST,
        ell_min=CMB_ELL_MIN,
        nell=len(cmb_ell),
    )
    offsets = np.zeros(len(CMB_BAND_FIRST))
    beam_sigma = np.deg2rad(CMB_FWHM_ARCMIN/60)/np.sqrt(8*np.log(2))
    cross_filter = pixel_window * np.exp(-0.5*cmb_ell*(cmb_ell+1)*beam_sigma**2)
    cross_filter *= (cmb_ell >= CMB_CROSS_ELL_MIN) & (cmb_ell <= CMB_CROSS_ELL_MAX)

    return pixel_window, cross_filter, bands, offsets


def cmb_operators(
    operators,              # spin-dependent angular projection matrices
    cross_filter,           # map filter on the CMB leg
):
    """Apply the single-map filter once to each angular cross-correlation.

    The real-space operators are ordered xi+, xi-, gamma_t, w. Galaxy-kappa
    pairs two spin-0 fields and uses the w operator; kappa-shear pairs a
    spin-0 field with a spin-2 field and uses the gamma_t operator.

    Arguments:
      operators    = array [4, n_theta, n_cmb_ell] of real-space operators.
      cross_filter = array [n_cmb_ell] of cmb_windows.

    Returns:
      (gk_operator, ks_operator), each [n_theta, n_cmb_ell].
    """
    gk_operator = operators[3] * cross_filter
    ks_operator = operators[2] * cross_filter
    return gk_operator, ks_operator


def signal_prediction(
    rows,                   # observable code and two field IDs per row
    bands,                  # response of each CMB auto-power band
    offsets,                # additive CMB band corrections
    cmb_ell,                # multipoles of the synthetic CMB map
    pixel_window,           # dimensionless pixel response per multipole
    *, calibration=None,
):
    """Evaluate the native configuration's unmasked six-probe mean.

    Arguments:
      rows         = int32 [n_row, 3] of measured_pairs.
      bands        = [9, n_cmb_ell] band operator of cmb_windows.
      offsets      = [9] additive band corrections.
      cmb_ell      = float [n_cmb_ell] multipoles 2 to 2500.
      pixel_window = [n_cmb_ell] pixel response of cmb_windows.

    Returns:
      Array [n_data]: 30 angles for each angular row, then the nine kk
      bands, in the order of rows; dimensionless.

    Side effects:
      Installs the CMB cross-correlation filter in the native library.
    """
    raw.init_cmb_cross_correlation(
        lmin=CMB_CROSS_ELL_MIN,
        lmax=CMB_CROSS_ELL_MAX,
        fwhm=CMB_FWHM_ARCMIN,
        pixel_window=np.r_[np.ones(CMB_ELL_MIN), pixel_window],
    )
    # Native real-space calls use the Legendre sums, interpolation tables
    # and gg's per-bin non-Limber early-exit tolerance of the named
    # setting of the mean.
    xi_plus, xi_minus = raw.xi_pm_tomo()
    gamma_t = raw.w_gammat_tomo()
    w_theta = raw.w_gg_tomo()
    gk = np.asarray(raw.w_gk_tomo())
    ks = np.asarray(raw.w_ks_tomo())
    kk = np.asarray(raw.C_kk_limber_table(cmb_ell)).reshape(-1)
    # Match Cocoa: accumulate in increasing ell before subtracting each
    # band offset, which is zero for these synthetic bands.
    kk = np.add.accumulate(bands*kk, axis=1)[:, -1] - offsets

    # kind indexes NAMES. For xi+ and xi- (kind 0 or 1) the tuple picks the
    # matching table; subtracting NLENS turns a source field ID into its
    # source bin.
    factor = np.ones(NSOURCE)
    if calibration is not None:
        factor += np.asarray(calibration, dtype=float)
    signals = []
    for kind, first, second in rows:
        if 2 > kind:
            i, j = first - NLENS, second - NLENS
            signals.append((xi_plus, xi_minus)[kind][:, i, j] * (factor[i] * factor[j]))
        elif 2 == kind:
            signals.append(gamma_t[:, first, second-NLENS] * factor[second-NLENS])
        elif 3 == kind:
            signals.append(w_theta[:, first, second])
        elif 4 == kind:
            signals.append(gk[:, first])
        elif 5 == kind:
            signals.append(ks[:, second-NLENS] * factor[second-NLENS])
        else:
            signals.append(kk)
    return np.concatenate(signals)


def joint_covariance(
    rows,                   # observable code and two field IDs per row
    kernels,                # one projection operator per row
    optical_cov,            # optical Gaussian covariance
    full_spectra,           # joint field spectra on the CMB grid
    cmb_ell,                # multipoles of the synthetic CMB map
    noise,                  # white optical noise per field
    cmb_noise,              # CMB reconstruction noise per multipole
):
    """Complete the optical covariance with every CMB cross-block.

    Arguments:
      rows         = int32 [n_row, 3] of measured_pairs.
      kernels      = one projection operator per row, [n_scale_row,
                     n_cmb_ell] (30 angles, or 9 bands for kk).
      optical_cov  = native Gaussian covariance of the optical rows.
      full_spectra = [n_cmb_ell, 11, 11] of joint_spectra.
      cmb_ell      = float [n_cmb_ell] multipoles 2 to 2500.
      noise        = [10] white noise power per optical field, steradians.
      cmb_noise    = [n_cmb_ell] reconstruction noise of kappa.

    Returns:
      Symmetric array [n_data, n_data] in the order of the mean.
    """
    # All remaining blocks have at least one CMB observable. Only its
    # finite multipole range contributes. Include colored and optical white
    # noise in the spectra used for both Wick contractions. No CMB noise
    # is present in the optical-only block.
    total = full_spectra.copy()
    for field in range(CMB_FIELD):
        total[:, field, field] += noise[field]
    total[:, CMB_FIELD, CMB_FIELD] += cmb_noise

    # Each real-space block spans 30 angles. Only kk uses nine bands.
    sizes = [len(op) for op in kernels]
    offsets = np.r_[0, np.cumsum(sizes)]
    cmb_start = np.flatnonzero(4 == rows[:, 0])[0]
    covariance = np.empty((offsets[-1], offsets[-1]))
    optical_end = offsets[cmb_start]
    covariance[:optical_end, :optical_end] = optical_cov

    # Number of modes per multipole on the footprint: (2 ell + 1) f_sky.
    # Only the blocks with a CMB row are computed here; each block fills
    # both of its mirror positions.
    modes = (2*cmb_ell+1) * cov.footprint_area(AREA_DEG2)/(4*np.pi)
    for right in range(cmb_start, len(rows)):
        (
            _,
            c,
            d,
        ) = rows[right]
        right_slice = slice(offsets[right], offsets[right+1])
        for left in range(right+1):
            (
                _,
                a,
                b,
            ) = rows[left]
            left_slice = slice(offsets[left], offsets[left+1])
            # Cov(C_AB,C_CD) = ((C_AC+N_AC)(C_BD+N_BD)
            #                  + (C_AD+N_AD)(C_BC+N_BC))/N_modes.
            wick = (total[:, a, c]*total[:, b, d] + total[:, a, d]*total[:, b, c])/modes
            # Project the multipole covariance with the two operators:
            # [n_left, n_ell] x [n_ell] -> [n_left, n_ell], then
            # @ [n_ell, n_right] -> [n_left, n_right]. A diagonal block is
            # symmetrized against rounding.
            block = (kernels[left]*wick) @ kernels[right].T
            if left == right:
                block = (block + block.T)/2
            covariance[left_slice, right_slice] = block
            covariance[right_slice, left_slice] = block.T

    return covariance


def compute(
    threads=4,   # OpenMP workers
    *,
    debug=None,  # optional archive of CAMB inputs
    settings="mcmc",
):
    """Project the mean and covariance with the same filters and bins.

    Arguments:
      threads  = positive OpenMP worker count.
      debug    = dictionary of _common.debug_archive, or None.
      settings = name of the setting of the mean: "mcmc", "post" or
                 "fisher". The covariance keeps its own settings.

    Returns:
      The archive dictionary: signal and covariance, the entries of
      scale_cuts, the CMB windows and noise, the catalogs, the noise
      inputs, the parameter point and the mean's settings as flat
      mean_* scalars.

    Side effects:
      Resets the native model twice, installs two CAMB runs and, with
      debug, adds the arrays of both CAMB runs to it.
    """
    mean = resolve_settings(settings, adopt_limber_ss=1)
    lens_nz, source_nz = redshift_distributions()
    initialize_model(
        settings=mean,
        threads=threads,
        lens_nz=lens_nz,
        source_nz=source_nz,
        debug=debug,
    )

    # 1. Measurement operators. The optical covariance sums the integer
    # multipoles up to COVARIANCE_ELL_MAX, independent of the lmax of the
    # mean. CMB cross-correlations are limited to ell=8..2048, while the
    # auto-band operator spans 2..2500.
    ell = np.arange(
        2,
        COVARIANCE_ELL_MAX+1,
        dtype=float,
    )
    cmb_range = (ell >= CMB_ELL_MIN) & (ell <= CMB_ELL_MAX)
    cmb_ell = ell[cmb_range]
    theta_edges = np.deg2rad(THETA_EDGES_ARCMIN/60)
    full_operators = raw.covariance_realspace_operator(
        edges_rad=theta_edges,
        ell_max=COVARIANCE_ELL_MAX,
        nquad=COVARIANCE_NQUAD,
    )
    # Drop the columns of ell = 0 and 1, so the operators start at 2 like
    # ell; del frees the full array at once.
    operators = np.ascontiguousarray(full_operators[:, :, 2:])
    del full_operators
    (
        pixel_window,
        cross_filter,
        bands,
        offsets,
    ) = cmb_windows(cmb_ell)
    gk, ks = cmb_operators(
        operators=operators[:, :, cmb_range],
        cross_filter=cross_filter,
    )
    optical_rows, rows = measured_pairs()

    # 2. Compute the mean at the named setting of --settings.
    signal = signal_prediction(
        rows=rows,
        bands=bands,
        offsets=offsets,
        cmb_ell=cmb_ell,
        pixel_window=pixel_window,
    )

    # 3. Covariance spectra. The covariance retains its independent
    # multipole range, angular quadrature and CMB integration controls.
    initialize_model(
        threads=threads, lens_nz=lens_nz, source_nz=source_nz, debug=debug,
        covariance=True,
    )
    raw.init_cmb_cross_correlation(
        lmin=CMB_CROSS_ELL_MIN, lmax=CMB_CROSS_ELL_MAX,
        fwhm=CMB_FWHM_ARCMIN, pixel_window=np.r_[np.ones(CMB_ELL_MIN), pixel_window],
    )
    raw.init_accuracy_boost_cmb(
        integration_accuracy_gk=2.,
        integration_accuracy_ks=2.,
        integration_accuracy_kk=4.,
    )
    optical = optical_spectra(ell)
    full_spectra = joint_spectra(ell=cmb_ell, optical=optical[cmb_range])

    area_sr = cov.footprint_area(AREA_DEG2)
    noise = cov.noise_powers(
        lens_density=Y3_LENS_DENSITY,
        source_density=Y3_SOURCE_DENSITY,
        sigma_component=Y3_SIGMA_E,
    )
    # Assume uniform pair availability across the common footprint.
    pair_area = correlation_pair_area(
        area_sr=area_sr,
        edges_rad=theta_edges,
        correlation=np.ones(len(theta_edges)-1),
    )

    # 4. Project the covariance with the same measurement windows.
    # The native optical calculation includes the white pair-noise tail
    # for both E and B. The CMB-containing blocks use the overlap of the
    # corresponding measurement windows on ell=2..2500.
    optical_cov = raw.covariance_gaussian_real(
        spectra=optical,
        noise=noise,
        rows=optical_rows,
        operators=operators,
        ell_min=2,
        area_sr=area_sr,
        pair_area_sr2=pair_area,
    )
    # overlap[kind] is the operator of each kind on the CMB grid: the four
    # real-space operators, then gk, ks and the kk bands. kernels lists
    # the operator of every row.
    overlap = list(operators[:, :, cmb_range])
    overlap.extend((gk, ks, bands))
    kernels = [overlap[kind] for kind in rows[:, 0]]
    cmb_noise = cmb_reconstruction_noise(cmb_ell)
    covariance = joint_covariance(
        rows=rows,
        kernels=kernels,
        optical_cov=optical_cov,
        full_spectra=full_spectra,
        cmb_ell=cmb_ell,
        noise=noise,
        cmb_noise=cmb_noise,
    )
    # Label each band by its nominal mode-weighted multipole.
    band_centers = []
    for first, last in zip(CMB_BAND_FIRST, CMB_BAND_LAST):
        band_ell = np.arange(first, last+1)
        band_centers.append(np.average(band_ell, weights=2*band_ell+1))
    band_centers = np.asarray(band_centers)
    return {
        "signal": signal,
        "covariance": covariance,
        **scale_cuts(rows=rows, band_centers=band_centers),
        "theta_edges_arcmin": THETA_EDGES_ARCMIN,
        "cmb_ell": cmb_ell,
        "cmb_noise": cmb_noise,
        "cmb_field_spectra": full_spectra,
        "cmb_band_first": CMB_BAND_FIRST,
        "cmb_band_last": CMB_BAND_LAST,
        "cmb_pixel_window": pixel_window,
        "cmb_cross_filter": cross_filter,
        "cmb_band_operator": bands,
        "cmb_band_offset": offsets,
        "lens_nz": lens_nz,
        "source_nz": source_nz,
        "lens_density_arcmin2": Y3_LENS_DENSITY,
        "source_density_arcmin2": Y3_SOURCE_DENSITY,
        "sigma_e_component": Y3_SIGMA_E,
        "area_deg2": AREA_DEG2,
        "linear_galaxy_bias": LENS_BIAS,
        "magnification_bias": MAGNIFICATION_BIAS,
        "ia_a1": IA_A1,
        "signal_lmax": mean.lmax,
        **mean_metadata(mean),
        "covariance_lmax": COVARIANCE_ELL_MAX,
        "cosmology_parameter": np.array(list(MCMC_COSMOLOGY)),
        "cosmology_value": np.array(list(MCMC_COSMOLOGY.values())),
    }


if __name__ == "__main__":
    run_example(compute=compute, description=__doc__)
