"""Standalone LSST Y1 Fourier spectra and fixed-covariance Fisher forecast.

The analytic Smail catalogs approximate the DESC SRD Y1 redshift samples,
with independently specified per-bin densities. The forecast uses linear
galaxy bias, NLA, massless neutrinos, a circular survey footprint and
illustrative multipole cuts. The SSC/cNG model uses matter halo terms
with zero IA and linear galaxy bias. The Gaussian signal includes IA and
can use non-Limber corrections. No survey files or external priors are
needed.

How to read this module
-----------------------
  - setup_lsst_y1_analytic: install the analytic survey and its samples
    (prepare_lsst_catalogs), one CAMB cosmology (_set_cosmology: the
    short path cl.run_camb, refine_power_tables, cl.set_cosmology), the
    bias and alignment values (_set_bias_ia) and zero redshift shifts
    and shear calibration (set_zero_offsets). _set_cosmology and
    _set_bias_ia also replace one part of that state on their own.
  - run_lsst_y1_spectra: direct native spectra at 40 multipoles
    (--mode spectra).
  - make_log_fourier_bands, _all_pair_spectra and pack_fourier_3x2pt: the
    bandpowers of the forecast, computed with the covariance's own signal
    settings.
  - run_lsst_y1_fisher: the covariance, five-point derivatives of ten
    parameters, the Fisher matrix and the dark-energy figure of merit
    (--mode gaussian or --mode full). When a derivative fails, the
    fiducial cosmology, bias and IA are installed again before the error
    reaches the caller.
  - main: the command line.
This is a Fourier-space demonstration. lsst_y1_3x2pt.py evaluates the
real-space observable of the project's MCMC likelihood.

--debug [FILE.npz] saves the CAMB tables of the fiducial cosmology
(label fiducial) and their comparison with CosmoLike in a separate
archive. A Fisher run records the fiducial run only: the CAMB runs of
the derivative stencil and of the final restore are not saved.

Run from the repository root, one mode at a time:

    python python/examples/lsst_y1_fourier_cl_and_fisher.py --mode spectra
    python python/examples/lsst_y1_fourier_cl_and_fisher.py --mode gaussian
    python python/examples/lsst_y1_fourier_cl_and_fisher.py --mode full

Full covariance includes G, SSC and cNG and can be computationally
expensive.
"""

import argparse

import numpy as np

import cosmolike_core as cl
from cosmolike_core import covariance as cov, fisher as fsh
from cosmolike_core.analytic_nz import smail_tomographic_nz
from cosmolike_notebook_utils.covariance.kernels import limber_spectra

from _common import (
    add_debug_argument,
    debug_archive,
    record_comparison,
    save_debug,
)

raw = cl.raw
# H0 is km/s/Mpc, mnu is eV, and As_1e9 means 1e9 times A_s.
FIDUCIAL_COSMOLOGY = {
    "omegam": 0.3156,
    "omegab": 0.0492,
    "H0": 67.27,
    "ns": 0.9645,
    "As_1e9": 2.1,
    "w": -1.0,
    "wa": 0.0,
    "mnu": 0.0,
}
FIDUCIAL_BIAS = (1.56, 1.73, 1.91, 2.10, 2.29)  # dimensionless b1
FIDUCIAL_A1 = 0.5  # dimensionless NLA amplitude
NLENS = 5  # number of lens redshift bins
NSOURCE = 5  # number of source redshift bins
AREA_DEG2 = 12300.0  # square degrees
SIGMA_E = 0.26  # dimensionless ellipticity dispersion per component


def _set_cosmology(
    cosmo_params,  # cosmological parameters used by CAMB and the native core
    accuracy_boost,  # CAMB sampling multiplier
    power_refinement,  # subintervals per CAMB log-k interval
    n_threads,  # native OpenMP thread count
    *,
    debug=None,  # optional record of the fiducial cosmology
):
    """Install one CAMB cosmology and refined power tables in the core.

    The short path: cl.run_camb, cl.covariance.refine_power_tables and
    cl.set_cosmology.

    Arguments:
        cosmo_params     = cosmology mapping with the fiducial key set.
        accuracy_boost   = AccuracyBoost of cl.run_camb in scalar mode: it
                           raises the CAMB boost by a third of its excess
                           over 1 and multiplies the CosmoLike grids.
        power_refinement = number of log-k subintervals per CAMB interval.
        n_threads        = native OpenMP thread count.
        debug            = dictionary of _common.debug_archive, or None;
                           the run is recorded under the label fiducial.

    Returns:
        run.tables, the read-only mapping of the installed tables after
        the log-k refinement; powers keep (Mpc/h)^3 units and
        wavenumbers h/Mpc units.

    Side effects:
        Replaces the active native cosmology and clears the cached
        tables. Sets the thread count before CAMB; cl.run_camb restores
        that count after CAMB, which can change the OpenMP state.
    """
    cl.set_omp_threads(n_threads)
    run = cl.run_camb(**cosmo_params, AccuracyBoost=accuracy_boost)
    run = cov.refine_power_tables(run, refinement=power_refinement)
    cl.set_cosmology(run)
    record_comparison(debug, run, "fiducial")
    return run.tables


def _set_bias_ia(
    b1,  # linear galaxy bias in each lens bin
    A1,  # linear tidal-alignment amplitude
    eta1=0.0,  # linear tidal-alignment redshift slope
    A2=0.0,  # tidal-torque amplitude
    eta2=0.0,  # tidal-torque redshift slope
    B_TA=0.0,  # TATT density-weighting amplitude
):
    """Install lens bias and intrinsic-alignment nuisance parameters.

    Arguments:
        b1       = five dimensionless linear galaxy biases.
        A1, eta1 = linear tidal-alignment amplitude and redshift slope.
        A2, eta2 = tidal-torque amplitude and redshift slope.
        B_TA     = density-weighting amplitude b_TA of TATT.

    Returns:
        None.

    Side effects:
        Replaces the active native bias and IA state. Other bias terms
        are zero in this worked linear-bias model.
    """
    lens_zero = np.zeros(NLENS)
    raw.set_nuisance_bias(
        B1=np.ascontiguousarray(b1, dtype=np.float64),
        B2=lens_zero,
        B_MAG=lens_zero,
        B3nl=lens_zero,
        BK=lens_zero,
    )
    raw.set_nuisance_ia(
        A1=np.array([A1, eta1]),
        A2=np.array([A2, eta2]),
        B_TA=np.array([B_TA]),
    )


def prepare_lsst_catalogs(
    n_threads,          # OpenMP workers
    accuracy_boost,     # native table resolution multiplier
    ia_model,           # NLA or TATT
    use_nonlimber_gg,   # use FKEM at low galaxy multipoles
):
    """Install the two analytic samples and select their projection models.

    lsst_y1_cfastpt_and_3pcf.py imports this function too. The caller
    then installs a cosmology (cl.run_camb and cl.set_cosmology) and
    the nuisance values.

    Arguments:
        n_threads        = positive OpenMP worker count.
        accuracy_boost   = native table multiplier of cl.initialize.
        ia_model         = "NLA" or "TATT".
        use_nonlimber_gg = True uses FKEM for galaxy clustering.

    Returns:
        (lens_nz, source_nz): arrays [700, 6], redshift at each sample
        point, then five normalized n(z).

    Side effects:
        Clears the native model and installs the survey, probes, samples,
        intrinsic-alignment, bias and Limber settings. No cosmology is
        installed.
    """
    z = np.linspace(
        0.005,
        3.5,
        700,
    )
    lens_nz = smail_tomographic_nz(
        z_grid=z,
        z0=0.26,
        alpha=0.94,
        sigma_z0=0.03,
        bin_edges=np.linspace(
            0.2,
            1.2,
            NLENS + 1,
        ),
    )
    source_nz = smail_tomographic_nz(
        z_grid=z,
        z0=0.13,
        alpha=0.78,
        sigma_z0=0.05,
        n_equal_bins=NSOURCE,
    )

    # Native setup order: (1) reset/accuracy, (2) survey, (3) probes,
    # (4) run mode, (5) photo-z convention, (6-7) lens count/sample,
    # (8-9) source count/sample, (10) tomography, (11) IA model,
    # (12) bias model, (13) projection choices, (14) cosmology and nuisance,
    # which the caller installs.
    cl.initialize(
        n_threads=n_threads,
        accuracy_boost=accuracy_boost,
        integration_accuracy=0,
    )
    raw.init_survey_parameters(
        surveyname="LSST_Y1_analytic",
        area=AREA_DEG2,
        sigma_e=SIGMA_E,
    )
    raw.init_probes(possible_probes="3x2pt")
    raw.init_cosmo_runmode(is_linear=False)
    # Linear interpolation of redshift sample points preserves positivity.
    raw.init_photoz_conventions(interpolation_type=1, zmid_convention=1)
    raw.init_lens_sample_size(Ntomo=NLENS)
    raw.set_lens_sample(nofz=lens_nz)
    raw.init_source_sample_size(Ntomo=NSOURCE)
    raw.set_source_sample(nofz=source_nz)
    raw.init_ntomo_powerspectra()

    # IA_REDSHIFT_EVOLUTION = 3 installs the power-law coefficients.
    ia_model_code = 0
    if "TATT" == ia_model:
        ia_model_code = 1
    raw.init_IA(
        ia_model=ia_model_code,
        ia_redshift_evolution=3,
        ia_code=0,
    )
    # Each code selects the evolution of one bias term, in the order
    # b1, b2, bs2, b3, magnification bias and bK. Zero selects per-bin
    # values. The number of lens bins sets the size of each value array.
    raw.init_bias(bias_model=np.zeros(6, dtype=np.int32))
    if use_nonlimber_gg:
        raw.init_adopt_limber_gg(adopt_limber_gg=0)
    else:
        raw.init_adopt_limber_gg(adopt_limber_gg=1)
    raw.init_adopt_limber_gs(adopt_limber_gs=1)
    return lens_nz, source_nz


def set_zero_offsets():
    """Leave the fiducial redshift samples and shear calibration unchanged.

    Side effects:
        Sets zero photo-z shifts for every lens and source bin and zero
        shear calibration m for every source bin.
    """
    raw.set_nuisance_shear_photoz(bias=np.zeros(NSOURCE))
    raw.set_nuisance_clustering_photoz(bias=np.zeros(NLENS))
    raw.set_nuisance_shear_calib(M=np.zeros(NSOURCE))


def setup_lsst_y1_analytic(
    cosmo_params,  # cosmology overrides relative to the fiducial model
    b1=None,  # linear galaxy bias in each lens bin
    A1=FIDUCIAL_A1,  # linear tidal-alignment amplitude
    eta1=0.0,  # linear tidal-alignment redshift slope
    use_nonlimber_gg=True,  # use FKEM for galaxy clustering
    accuracy_boost=1.0,  # CAMB and native sampling multiplier
    n_threads=4,  # native OpenMP thread count
    *,
    ia_model="NLA",  # NLA or TATT intrinsic alignments
    A2=0.0,  # tidal-torque amplitude
    eta2=0.0,  # tidal-torque redshift slope
    B_TA=0.0,  # TATT density-weighting amplitude
    power_refinement=8,  # subintervals per CAMB log-k interval
    debug=None,  # optional record of the fiducial cosmology
):
    """Install the analytic LSST Y1 model and return n(z) and CAMB tables.

    Arguments:
        cosmo_params     = mapping overriding fiducial cosmology keys.
        b1               = five lens biases; None selects FIDUCIAL_BIAS.
        A1, eta1         = tidal-alignment amplitude and redshift slope.
        use_nonlimber_gg = True enables FKEM for direct galaxy spectra.
        accuracy_boost   = native and CAMB sampling multiplier.
        n_threads        = native OpenMP thread count.

        ia_model         = "NLA" or "TATT" alignment model.
        A2, eta2, B_TA   = additional TATT amplitudes and slope.
        power_refinement = number of subintervals in each CAMB log-k cell.
        debug            = dictionary of _common.debug_archive, or None;
                           the CAMB run is recorded under the label
                           fiducial.

    Returns:
        (lens_nz, source_nz, camb_tables): the two n(z) arrays, each
        (700, 6) with redshift in column 0, and the refined CAMB table
        mapping of _set_cosmology.

    Raises:
        ValueError for an unknown ia_model or invalid bias or IA values,
        before the native model changes.

    Side effects:
        Resets and initializes all native survey, sample, power, bias,
        and IA state for this process.
    """
    cosmo_params = {**FIDUCIAL_COSMOLOGY, **cosmo_params}
    if ia_model not in ("NLA", "TATT"):
        raise ValueError(
            f"ia_model={ia_model!r} is unsupported. Choose NLA or TATT."
        )
    b1 = np.array(FIDUCIAL_BIAS if b1 is None else b1, dtype=np.float64)
    nonfinite_bias = np.count_nonzero(~np.isfinite(b1))
    if b1.shape != (NLENS,) or nonfinite_bias:
        raise ValueError(
            f"b1 has shape {b1.shape} and {nonfinite_bias} nonfinite values. "
            f"Supply {NLENS} finite linear galaxy biases, one per lens bin."
        )
    ia_values = [
        A1,
        eta1,
        A2,
        eta2,
        B_TA,
    ]
    nonfinite_ia = np.count_nonzero(~np.isfinite(ia_values))
    if nonfinite_ia:
        raise ValueError(
            f"IA parameters contain {nonfinite_ia} nonfinite values. "
            "Supply finite A1, eta1, A2, eta2, and B_TA values."
        )
    lens_nz, source_nz = prepare_lsst_catalogs(
        n_threads=n_threads,
        accuracy_boost=accuracy_boost,
        ia_model=ia_model,
        use_nonlimber_gg=use_nonlimber_gg,
    )
    camb_tables = _set_cosmology(
        cosmo_params=cosmo_params,
        accuracy_boost=accuracy_boost,
        power_refinement=power_refinement,
        n_threads=n_threads,
        debug=debug,
    )
    _set_bias_ia(
        b1=b1,
        A1=A1,
        eta1=eta1,
        A2=A2,
        eta2=eta2,
        B_TA=B_TA,
    )
    set_zero_offsets()
    return lens_nz, source_nz, camb_tables


def run_lsst_y1_spectra(
    n_threads=4,  # native OpenMP thread count
    *,
    ia_model="NLA",  # NLA or TATT intrinsic alignments
    use_nonlimber_gg=True,  # use FKEM for galaxy clustering
    debug=None,  # optional record of the fiducial cosmology
):
    """Evaluate direct native angular spectra at 40 multipoles.

    Arguments:
        n_threads        = native OpenMP threads.
        ia_model         = "NLA" or "TATT".
        use_nonlimber_gg = True uses FKEM for galaxy clustering.
        debug            = dictionary of _common.debug_archive, or None.

    Returns:
        (ell, ee, bb, gs, gg): the 40 multipoles and the E-mode shear,
        B-mode shear, galaxy-shear and galaxy-galaxy C_ell arrays, each
        [40, bin, bin]. C_ell is dimensionless.

    Side effects:
        Installs the fiducial analytic survey and cosmology.
    """
    tidal_torque_amplitude = 0.0
    mixed_alignment_amplitude = 0.0
    if "TATT" == ia_model:
        tidal_torque_amplitude = 0.3
        mixed_alignment_amplitude = 1.0
    setup_lsst_y1_analytic(
        cosmo_params=FIDUCIAL_COSMOLOGY,
        n_threads=n_threads,
        ia_model=ia_model,
        A2=tidal_torque_amplitude,
        B_TA=mixed_alignment_amplitude,
        use_nonlimber_gg=use_nonlimber_gg,
        debug=debug,
    )
    ell = np.geomspace(
        20.0,
        3000.0,
        40,
    )
    ee, bb = raw.C_ss_tomo_limber(ell)
    gs = raw.C_gs_tomo_limber(ell)
    if use_nonlimber_gg:
        gg = raw.C_gg_tomo(ell)
    else:
        gg = raw.C_gg_tomo_limber(ell)
    return ell, ee, bb, gs, gg


def make_log_fourier_bands(
    ell_min=20,  # first inclusive multipole
    ell_max=3000,  # last inclusive multipole
    n_bands=20,  # number of logarithmic bands
):
    """Construct contiguous inclusive integer multipole bands.

    Arguments:
        ell_min, ell_max = first and last dimensionless multipoles.
        n_bands          = number of logarithmically spaced bands.

    Returns:
        First and last int32 multipoles per band and their geometric
        centers. Adjacent bands share a boundary only as last+1=first.

    Raises:
        ValueError for invalid bounds or duplicate rounded boundaries.
    """
    for name, value in (
        ("ell_min", ell_min),
        ("ell_max", ell_max),
        ("n_bands", n_bands),
    ):
        # bool is a subclass of int and np.timedelta64 a subclass of
        # np.signedinteger, so both would pass the integer test; they are
        # refused first, with np.bool_.
        if isinstance(value, (bool, np.bool_, np.timedelta64)) or not isinstance(
            value, (int, np.integer),
        ):
            raise ValueError(
                f"{name}={value!r} is not an integer. Supply integer "
                "2 <= ell_min <= ell_max and n_bands >= 1."
            )
    if not 2 <= ell_min <= ell_max or 1 > n_bands:
        raise ValueError(
            f"Invalid Fourier bands ell_min={ell_min}, ell_max={ell_max}, "
            f"n_bands={n_bands}. Supply 2 <= ell_min <= ell_max "
            "and n_bands >= 1."
        )
    # Use Python integers for sums, including when NumPy supplied uint64.
    ell_min = int(ell_min)
    ell_max = int(ell_max)
    n_bands = int(n_bands)
    if n_bands > ell_max - ell_min + 1:
        raise ValueError(
            f"n_bands={n_bands} exceeds {ell_max - ell_min + 1} available "
            "multipoles. Reduce n_bands so each band contains at least "
            "one multipole."
        )
    # The last exclusive edge ell_max+1 must fit in a signed 32-bit int.
    if ell_max > np.iinfo(np.int32).max - 1:
        raise ValueError(
            f"ell_max={ell_max} exceeds the int32 band-edge limit "
            f"{np.iinfo(np.int32).max - 1}. Lower ell_max."
        )
    edges = np.rint(
        np.geomspace(
            ell_min,
            ell_max + 1,
            n_bands + 1,
        )
    ).astype(np.int32)
    if np.any(0 >= np.diff(edges)):
        raise ValueError(
            f"n_bands={n_bands} gives duplicate integer multipole "
            "boundaries. Reduce n_bands or widen the multipole range."
        )
    first, last = edges[:-1], edges[1:] - 1
    centers = np.sqrt(first.astype(float) * last)
    return first, last, centers


def _all_pair_spectra(settings):
    """Compute all field-pair C_ell with the covariance's signal settings.

    Arguments:
        settings = resolved covariance accuracy and Gaussian-model mapping.

    Returns:
        Dimensionless spectra with shape (nell, nfield, nfield), including
        cross pairs absent from the measured data vector.
    """
    ell = np.arange(
        2,
        int(np.max(settings["band_last"])) + 1,
        dtype=float,
    )
    # The Limber quadrature uses limber_nquad when the settings define it,
    # and the radial node count otherwise.
    args = {
        "a_edges": settings["a_edges"],
        "nquad": settings.get("limber_nquad", settings["radial_nquad"]),
        "nwindow": settings["nwindow"],
        "include_ia": True,
        "include_rsd": False,
        "linear": False,
    }
    spectra = limber_spectra(
        interface=raw,
        ell=ell,
        **args,
    )["spectra"]
    # Below the non-Limber cap the all-pairs non-Limber spectra replace the
    # Limber values.
    if settings["gaussian"]["nonlimber"]:
        cutoff = min(settings["nonlimber_lmax"], int(ell[-1]))
        selected = ell <= cutoff
        low = raw.covariance_spectra(
            ell=ell[selected],
            nonlimber_lmax=cutoff,
            nonlimber_nchi=settings["nonlimber_nchi"],
            **args,
        )
        spectra[selected] = low["spectra"]
    return spectra


def pack_fourier_3x2pt(
    spectra,  # field-pair spectra indexed by multipole
    rows,  # covariance-ordered observable field pairs
    band_operators,  # weights for each Fourier band
):
    """Average pair spectra into covariance-ordered Fourier bandpowers.

    Arguments:
        spectra        = all field-pair C_ell, shape (nell, nfield, nfield).
        rows           = observable rows with (probe, field A, field B).
        band_operators = mode weights with shape (nband, nell).

    Returns:
        One dimensionless vector with consecutive bands per observable.
    """
    first, second = rows[:, 1:].T
    # Advanced pair indexing selects every row's fields; transpose makes
    # (nrow, nell), which covariance_project expects.
    power = np.ascontiguousarray(spectra[:, first, second].T)
    return raw.covariance_project(
        left=power,
        right=band_operators,
        weight=np.ones(power.shape[1]),
    ).reshape(-1)


def run_lsst_y1_fisher(
    include_ssc_cng=True,  # include SSC and connected non-Gaussian covariance
    n_threads=4,  # native OpenMP thread count
    *,
    ell_min=20,  # first inclusive Fourier multipole
    ell_max=3000,  # last inclusive Fourier multipole
    n_bands=20,  # number of Fourier bands
    use_nonlimber=True,  # correct low-ell galaxy spectra
    accuracy_boost=1,  # covariance and CAMB sampling multiplier
    h=0.01,  # five-point derivative step
    progress=None,  # callback for full-covariance stages
    debug=None,  # optional record of the fiducial cosmology
):
    """Forecast ten parameters with a fixed Gaussian or G+SSC+cNG covariance.

    Entries are measured C_EE, C_gE and C_gg auto-bandpowers with weights
    proportional to 2*ell+1. Keep only bands ending at ell <= 300 for
    galaxy observables. All shear E-mode bands are retained. Derivatives
    use exactly the same radial quadrature, power interpolation,
    non-Limber correction and measurement operator as the covariance's
    signal. For this forecast non-Limber corrects gg/gs, using the
    all-pairs covariance implementation. The direct spectra above use the
    native gg FKEM wrapper.

    Arguments:
        include_ssc_cng = True adds super-sample and connected
                          non-Gaussian terms.
        n_threads       = native OpenMP threads.

        ell_min, ell_max,
        n_bands         = inclusive dimensionless band range and count.
        use_nonlimber   = True corrects the low-ell galaxy signal.
        accuracy_boost  = resolved covariance and native sampling
                          multiplier.
        h               = fractional five-point derivative step; absolute
                          for wa = 0.

        progress        = optional callback receiving a stage and elapsed
                          seconds.
        debug           = dictionary of _common.debug_archive, or None. It
                          records the fiducial run only, under the label
                          fiducial; the stencil runs are not saved.

    Returns:
        (F, param_cov, cov_kept): the 10x10 Fisher matrix, the
        marginalized parameter covariance and the retained bandpower
        covariance. Singular matrices raise an error.

    Side effects:
        Installs successive cosmologies and nuisances, prints the errors,
        then restores the fiducial state. Vary h and accuracy_boost to
        assess numerical convergence for a scientific analysis.
    """
    # --- 1. BANDS, COVARIANCE SETTINGS AND SCALE CUTS ---

    (
        first,
        last,
        _,
    ) = make_log_fourier_bands(
        ell_min=ell_min,
        ell_max=ell_max,
        n_bands=n_bands,
    )
    numerical = cov.covariance_accuracy(accuracy_boost=accuracy_boost)
    # a_edges: boundaries of the radial integration panels of the halo
    # terms, from z = 3.5 down to z = 1e-5, as scale factors a = 1/(1+z).
    settings = {
        **numerical,
        "area_sr": cov.footprint_area(AREA_DEG2),
        "mnu": 0.0,
        "band_first": first,
        "band_last": last,
        "a_edges": 1.0 / (
            1.0 + np.array([
                3.5,
                2.0,
                1.5,
                1.0,
                0.7,
                0.4,
                0.2,
                1e-5,
            ])
        ),
        "lnm_edges": cov.halo_mass_edges(),
        "gaussian": {
            "nonlimber": use_nonlimber,
            "rsd": False,
            "ia": "NLA",
        },
    }
    # Covariance reads bias and IA amplitudes from active raw state. The
    # gaussian mapping selects their model and projection options only.
    rows = cov.observable_rows(nlens=NLENS, nsource=NSOURCE)
    # Probe codes: 0=E-mode shear, 1=B-mode shear, 2=galaxy-shear,
    # 3=galaxy density. The worked vector excludes B-mode shear.
    rows = np.ascontiguousarray(rows[1 != rows[:, 0]])
    # Broadcasting yields (nrow, nband): retain every shear band and
    # galaxy-involving bands whose inclusive upper edge is at most 300.
    keep = ((0 == rows[:, 0, None]) | (300 >= last[None, :])).ravel()
    if not np.any(300 >= last) or 10 > np.count_nonzero(keep):
        raise ValueError(
            f"Fourier cuts retain {np.count_nonzero(keep)} bandpowers. "
            "The forecast needs at least ten including galaxy bands "
            "ending by ell=300. Widen the range or reduce n_bands."
        )
    # White noise: 18 lens and 10 source galaxies per square arcminute in
    # total, an equal share per bin, and SIGMA_E per component.
    noise = cov.noise_powers(
        lens_density=np.full(NLENS, 18.0/NLENS),
        source_density=np.full(NSOURCE, 10.0/NSOURCE),
        sigma_component=np.full(NSOURCE, SIGMA_E),
    )

    # --- 2. FIDUCIAL MODEL, SIGNAL AND COVARIANCE ---

    setup_lsst_y1_analytic(
        cosmo_params=FIDUCIAL_COSMOLOGY,
        n_threads=n_threads,
        use_nonlimber_gg=use_nonlimber,
        accuracy_boost=settings["core_accuracyboost"],
        power_refinement=settings["power_refinement"],
        debug=debug,
    )
    operators = raw.covariance_bandpower_operator(
        first=first,
        last=last,
        ell_min=2,
        nell=int(last[-1]) - 1,
    )
    spectra = _all_pair_spectra(settings)
    fiducial_signal = pack_fourier_3x2pt(
        spectra,
        rows,
        operators,
    )
    gaussian = raw.covariance_gaussian_fourier(
        spectra=spectra,
        noise=noise,
        pairs=np.ascontiguousarray(rows[:, 1:]),
        operators=operators,
        ell_min=2,
        area_sr=settings["area_sr"],
    )
    data_cov = gaussian
    if include_ssc_cng:
        result = cov.fourier_covariance(
            interface=raw,
            settings=settings,
            rows=rows,
            noise=noise,
            progress=progress,
        )
        # Confirm that the direct mean and Gaussian calculation use the
        # same signal and ordering as the full covariance assembler.
        np.testing.assert_allclose(
            result["signal"].ravel(),
            fiducial_signal,
            rtol=1e-9,
            atol=1e-20,
        )
        np.testing.assert_allclose(
            result["gaussian"],
            gaussian,
            rtol=1e-9,
            atol=1e-30,
        )
        data_cov = result["total"]
    cov_kept = data_cov[np.ix_(keep, keep)]
    # Cholesky fails if a retained covariance is not positive definite.
    np.linalg.cholesky(cov_kept)

    # --- 3. FIVE-POINT DERIVATIVES AND THE FISHER MATRIX ---

    # NLA amplitude and all five biases are varied jointly with four
    # cosmological parameters. The mean uses no noise contribution.
    cosmology_names = [
        "omegam",
        "As_1e9",
        "w",
        "wa",
    ]
    names = cosmology_names + ["A1"] + [f"b1_{i}" for i in range(NLENS)]
    fiducial_cosmo = [FIDUCIAL_COSMOLOGY[name] for name in cosmology_names]
    # The * unpacks each sequence in place: four cosmology values, A1,
    # then the five biases.
    fiducial = np.array([
        *fiducial_cosmo,
        FIDUCIAL_A1,
        *FIDUCIAL_BIAS,
    ])
    # last_cosmo records the cosmology installed in the native library.
    fiducial_cosmo_key = tuple(fiducial_cosmo)
    last_cosmo = fiducial_cosmo_key

    def dv(
        param,  # four cosmology values, A1, and five lens biases
        AccuracyBoost,  # CAMB sampling multiplier supplied by Fisher helper
    ):
        """Return retained mean bands at one ten-parameter stencil point.

        Arguments:
            param         = four cosmology values, A1, then five lens biases.
            AccuracyBoost = CAMB accuracy passed through the Fisher helper.

        Returns:
            Dimensionless retained bandpower vector.

        Side effects:
            Changes active cosmology only when its four varied values
            change; always installs the current bias and IA values.
        """
        # nonlocal lets the nested function update the enclosing cache.
        # Without it, assignment would create a new local last_cosmo.
        nonlocal last_cosmo
        raw.reset_cache()
        key = tuple(param[:4])
        # A step in A1 or a bias keeps the cosmology, so CAMB runs only when
        # one of the four cosmology values changes. zip pairs each varied
        # name with its value; strict=True raises if the lengths differ.
        if key != last_cosmo:
            parameters = {
                **FIDUCIAL_COSMOLOGY,
                **dict(zip(
                    cosmology_names,
                    key,
                    strict=True,
                )),
            }
            _set_cosmology(
                cosmo_params=parameters,
                accuracy_boost=AccuracyBoost,
                power_refinement=settings["power_refinement"],
                n_threads=n_threads,
            )
            last_cosmo = key
        _set_bias_ia(b1=param[5:], A1=param[4])
        spectrum = _all_pair_spectra(settings)
        packed = pack_fourier_3x2pt(
            spectra=spectrum,
            rows=rows,
            band_operators=operators,
        )
        return packed[keep]

    # get_ddv evaluates +/-h and +/-2h and uses the five-point weights.
    # wa has fiducial zero, so h=0.01 is an absolute wa step.
    # The try block holds every step that changes the native state or can
    # fail after it changed. Its finally block always restores the state.
    try:
        derivative_columns = []
        for index in range(len(names)):
            column = fsh.get_ddv(
                dv=dv,
                index=index,
                CV=fiducial,
                h=h,
                AccuracyBoost=settings["core_accuracyboost"],
            )
            derivative_columns.append(column)
        derivatives = np.column_stack(derivative_columns)
        F = fsh.fisher_matrix(
            derivatives,
            names,
            covariance=cov_kept,
        )
        param_cov = fsh.parameter_covariance(F, names)
        # Check positive definiteness of the marginalized parameter matrix.
        np.linalg.cholesky(param_cov)
        fom = fsh.figure_of_merit(
            F,
            names,
            ("w", "wa"),
        )

        print("Marginalized 1-sigma forecast errors:")
        for name, value, sigma in zip(
            names,
            fiducial,
            np.sqrt(np.diag(param_cov)),
            strict=True,
        ):
            print(f"  {name:8s} = {value:8.4f} +/- {sigma:.4f}")
        print(f"Dark energy FoM (w, wa) = {fom:.2f}")
    finally:
        # --- 4. RESTORE THE FIDUCIAL STATE ---

        # The cosmology is installed again only if a derivative changed it.
        # The inner finally restores bias and IA even when that CAMB run
        # fails.
        try:
            if last_cosmo != fiducial_cosmo_key:
                _set_cosmology(
                    cosmo_params=FIDUCIAL_COSMOLOGY,
                    accuracy_boost=settings["core_accuracyboost"],
                    power_refinement=settings["power_refinement"],
                    n_threads=n_threads,
                )
                last_cosmo = fiducial_cosmo_key
        finally:
            _set_bias_ia(b1=FIDUCIAL_BIAS, A1=FIDUCIAL_A1)

    # --- 5. CHECK THE RESTORED MEAN ---

    # Verify the normal path after restoration; an earlier error propagates.
    restored = dv(fiducial, AccuracyBoost=settings["core_accuracyboost"])
    np.testing.assert_allclose(
        restored,
        fiducial_signal[keep],
        rtol=1e-9,
        atol=1e-20,
    )
    return F, param_cov, cov_kept


def main():
    """Parse command-line options and run one example mode.

    Options: --mode spectra, gaussian or full; --threads; --ia NLA or
    TATT (spectra mode only); --limber; --ell-max and --bands (forecast
    modes only); --debug [FILE.npz]. The --debug path is checked before
    any calculation and written after it.

    Arguments:
        None. Options come from the process command line.

    Returns:
        None. Spectra mode prints four spectra at one multipole. Forecast
        modes print parameter errors and a dark-energy figure of merit.

    Side effects:
        Initializes native state and writes diagnostic output; with
        --debug, writes the separate comparison archive.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("spectra", "gaussian", "full"),
        default="spectra",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=4,
    )
    parser.add_argument(
        "--ia",
        choices=("NLA", "TATT"),
        default="NLA",
        help="spectra mode only",
    )
    parser.add_argument(
        "--limber",
        action="store_true",
        help="Use Limber spectra throughout",
    )
    parser.add_argument(
        "--ell-max",
        type=int,
        default=3000,
        help="forecast mode only",
    )
    parser.add_argument(
        "--bands",
        type=int,
        default=20,
        help="forecast mode only",
    )
    add_debug_argument(parser)
    args = parser.parse_args()
    debug = debug_archive(parser, args)
    if "spectra" == args.mode:
        (
            ell,
            ee,
            bb,
            gs,
            gg,
        ) = run_lsst_y1_spectra(
            n_threads=args.threads,
            debug=debug,
            ia_model=args.ia,
            use_nonlimber_gg=not args.limber,
        )
        ell_index = np.argmin(np.abs(ell-100.0))
        print(f"ell = {ell[ell_index]:.1f}")
        print(f"C_ss_EE(bin 4x4) = {ee[ell_index, 4, 4]:.6g}")
        print(f"C_ss_BB(bin 4x4) = {bb[ell_index, 4, 4]:.6g}")
        print(f"C_gs(lens 0, source 4) = {gs[ell_index, 0, 4]:.6g}")
        print(f"C_gg(bin 0x0) = {gg[ell_index, 0, 0]:.6g}")
    else:
        if "NLA" != args.ia:
            parser.error(
                f"IA mode {args.ia!r} is unsupported for the Fisher "
                "forecast. Choose NLA or run spectra mode."
            )
        run_lsst_y1_fisher(
            include_ssc_cng="full" == args.mode,
            n_threads=args.threads,
            debug=debug,
            ell_max=args.ell_max,
            n_bands=args.bands,
            use_nonlimber=not args.limber,
            progress=_print_progress,
        )
    save_debug(args.debug, debug)


def _print_progress(
    step,  # completed covariance stage
    elapsed,  # elapsed wall time in seconds
):
    """Print the full-covariance stage and its elapsed wall time.

    Arguments:
        step    = name of the completed covariance stage.
        elapsed = wall time in seconds.

    Returns:
        None.
    """
    print(f"{step}: {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
