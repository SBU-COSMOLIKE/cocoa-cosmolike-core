"""Standalone LSST Y1 Fourier spectra and fixed-covariance Fisher forecast.

The analytic Smail catalogs approximate the DESC SRD Y1 redshift samples,
with independently specified per-bin densities. The forecast uses linear
galaxy bias, NLA, massless neutrinos, a circular survey footprint and
illustrative multipole cuts. The SSC/cNG model uses matter halo terms
with zero IA and linear galaxy bias. The Gaussian signal includes IA and
can use non-Limber corrections. No survey files or external priors are
needed.

Run with `python -m cosmolike_core.examples.lsst_y1_fourier_cl_and_fisher
--mode spectra` (or `--mode gaussian` or `--mode full`). Full covariance
includes G, SSC and cNG and can be computationally expensive.
"""

import argparse

import numpy as np

import cosmolike_core as cl
from cosmolike_core import covariance as cov, fisher as fsh
from cosmolike_core.analytic_nz import smail_tomographic_nz
from cosmolike_notebook_utils.covariance.kernels import limber_spectra

raw = cl.raw
# H0 is km/s/Mpc, mnu is eV, and As_1e9 means 1e9 times A_s.
FIDUCIAL_COSMOLOGY = {
    "omegam": 0.3156, "omegab": 0.0492, "H0": 67.27, "ns": 0.9645,
    "As_1e9": 2.1, "w": -1.0, "wa": 0.0, "mnu": 0.0,
}
FIDUCIAL_BIAS = (1.56, 1.73, 1.91, 2.10, 2.29)  # dimensionless b1
NLENS = NSOURCE = 5  # numbers of lens and source redshift bins
AREA_DEG2 = 12300.0  # square degrees
SIGMA_E = 0.26  # dimensionless ellipticity dispersion per component


def _set_cosmology(cosmo_params, accuracy_boost, power_refinement, n_threads):
    """Install one CAMB cosmology and refined power tables in the core.

    Arguments:
        cosmo_params: Cosmology mapping with the fiducial key set.
        accuracy_boost: CAMB accuracy multiplier.
        power_refinement: Number of log-k subintervals per CAMB interval.
        n_threads: Native OpenMP thread count.

    Returns:
        CAMB table mapping after log-k interpolation; powers retain
        (Mpc/h)^3 units and wavenumbers retain h/Mpc units.

    Side effects:
        Replaces the active native cosmology. Set the thread count both
        before CAMB and after it, because CAMB can change OpenMP state.
    """
    cl.set_omp_threads(n_threads)
    tables = cov.refine_power_tables(
        cl.get_camb_cosmology(**cosmo_params, AccuracyBoost=accuracy_boost),
        refinement=power_refinement,
    )
    cl.set_omp_threads(n_threads)
    raw.set_cosmology(
        omegam=cosmo_params["omegam"], omegab=cosmo_params["omegab"],
        H0=cosmo_params["H0"], **tables,
    )
    return tables


def _set_bias_ia(b1, A1, eta1=0.0, A2=0.0, eta2=0.0, B_TA=0.0):
    """Install lens bias and intrinsic-alignment nuisance parameters.

    Arguments:
        b1: Five dimensionless linear galaxy biases.
        A1, eta1: Linear tidal-alignment amplitude and redshift slope.
        A2, eta2: Tidal-torque amplitude and redshift slope.
        B_TA: Mixed tidal-alignment amplitude.

    Returns:
        None.

    Side effects:
        Replaces the active native bias and IA state. Other bias terms
        are zero in this worked linear-bias model.
    """
    lens_zero = np.zeros(NLENS)
    raw.set_nuisance_bias(
        B1=np.ascontiguousarray(b1, dtype=np.float64),
        B2=lens_zero, B_MAG=lens_zero, B3nl=lens_zero, BK=lens_zero,
    )
    raw.set_nuisance_ia(
        A1=np.array([A1, eta1]), A2=np.array([A2, eta2]), B_TA=np.array([B_TA]),
    )


def setup_lsst_y1_analytic(
    cosmo_params,
    b1=None,
    A1=0.5,
    eta1=0.0,
    use_nonlimber_gg=True,
    accuracy_boost=1.0,
    n_threads=4,
    *,
    ia_model="NLA",
    A2=0.0,
    eta2=0.0,
    B_TA=0.0,
    power_refinement=8,
):
    """Install the analytic LSST Y1 model and return n(z) and CAMB tables.

    Arguments:
        cosmo_params: Mapping overriding fiducial cosmology keys.
        b1: Five lens biases; None selects FIDUCIAL_BIAS.
        A1, eta1: Tidal-alignment amplitude and redshift slope.
        use_nonlimber_gg: Enable FKEM for direct galaxy spectra.
        accuracy_boost: Native and CAMB sampling multiplier.
        n_threads: Native OpenMP thread count.
        ia_model: ``NLA`` or ``TATT`` alignment model.
        A2, eta2, B_TA: Additional TATT amplitudes and slope.
        power_refinement: Number of subintervals in each CAMB log-k cell.

    Returns:
        Lens and source n(z) arrays, each (700, 6) with redshift in
        column 0, followed by the refined CAMB table mapping.

    Side effects:
        Resets and initializes all native survey, sample, power, bias,
        and IA state for this process.
    """
    cosmo_params = {**FIDUCIAL_COSMOLOGY, **cosmo_params}
    if ia_model not in ("NLA", "TATT"):
        raise ValueError("ia_model must be NLA or TATT")
    b1 = np.array(FIDUCIAL_BIAS if b1 is None else b1, dtype=np.float64)
    if b1.shape != (NLENS,) or not np.all(np.isfinite(b1)):
        raise ValueError("Supply five finite linear galaxy biases")
    if not np.all(np.isfinite([A1, eta1, A2, eta2, B_TA])):
        raise ValueError("IA amplitudes and slopes must be finite")
    z = np.linspace(0.005, 3.5, 700)
    lens_nz = smail_tomographic_nz(
        z, z0=0.26, alpha=0.94, sigma_z0=0.03,
        bin_edges=np.linspace(0.2, 1.2, NLENS + 1),
    )
    source_nz = smail_tomographic_nz(
        z, z0=0.13, alpha=0.78, sigma_z0=0.05, n_equal_bins=NSOURCE,
    )

    # Native setup order: (1) reset/accuracy, (2) survey, (3) probes,
    # (4) run mode, (5) photo-z convention, (6-7) lens count/sample,
    # (8-9) source count/sample, (10) tomography, (11) IA model,
    # (12) bias model, (13) projection choices, (14) cosmology and nuisance.
    cl.initialize(
        n_threads=n_threads, accuracy_boost=accuracy_boost,
        integration_accuracy=0,
    )
    raw.init_survey_parameters(
        surveyname="LSST_Y1_analytic", area=AREA_DEG2, sigma_e=SIGMA_E,
    )
    raw.init_probes(possible_probes="3x2pt")
    raw.init_cosmo_runmode(is_linear=False)
    # Linear interpolation of redshift sample points preserves positivity.
    raw.init_photoz_conventions(interpolation_type=1, zmid_convention=1)
    raw.init_lens_sample_size(NLENS)
    raw.set_lens_sample(lens_nz)
    raw.init_source_sample_size(NSOURCE)
    raw.set_source_sample(source_nz)
    raw.init_ntomo_powerspectra()

    # IA_REDSHIFT_EVOLUTION = 3 installs the power-law coefficients.
    raw.init_IA(
        ia_model=int(ia_model == "TATT"), ia_redshift_evolution=3,
        ia_code=0,
    )
    # Each code selects the evolution of one bias term, in the order
    # b1, b2, bs2, b3, magnification bias and bK. Zero selects per-bin
    # values. The number of lens bins sets the size of each value array.
    raw.init_bias(bias_model=np.zeros(6, dtype=np.int32))
    raw.init_adopt_limber_gg(0 if use_nonlimber_gg else 1)
    raw.init_adopt_limber_gs(1)
    camb_tables = _set_cosmology(
        cosmo_params, accuracy_boost, power_refinement, n_threads,
    )
    _set_bias_ia(b1, A1, eta1, A2, eta2, B_TA)
    raw.set_nuisance_shear_photoz(bias=np.zeros(NSOURCE))
    raw.set_nuisance_clustering_photoz(bias=np.zeros(NLENS))
    raw.set_nuisance_shear_calib(M=np.zeros(NSOURCE))
    return lens_nz, source_nz, camb_tables


def run_lsst_y1_spectra(n_threads=4, *, ia_model="NLA", use_nonlimber_gg=True):
    """Evaluate direct native angular spectra at 40 multipoles.

    Arguments:
        n_threads: Native OpenMP threads.
        ia_model: ``NLA`` or ``TATT``.
        use_nonlimber_gg: Use FKEM for galaxy clustering when true.

    Returns:
        Multipoles and E-mode shear, B-mode shear, galaxy-shear,
        and galaxy-galaxy C_ell arrays. C_ell is dimensionless.

    Side effects:
        Installs the fiducial analytic survey and cosmology.
    """
    setup_lsst_y1_analytic(
        FIDUCIAL_COSMOLOGY, n_threads=n_threads, ia_model=ia_model,
        A2=0.3 if ia_model == "TATT" else 0.0,
        B_TA=1.0 if ia_model == "TATT" else 0.0,
        use_nonlimber_gg=use_nonlimber_gg,
    )
    ell = np.geomspace(20.0, 3000.0, 40)
    ee, bb = raw.C_ss_tomo_limber(ell)
    gs = raw.C_gs_tomo_limber(ell)
    gg = raw.C_gg_tomo(ell) if use_nonlimber_gg else raw.C_gg_tomo_limber(ell)
    return ell, ee, bb, gs, gg


def make_log_fourier_bands(ell_min=20, ell_max=3000, n_bands=20):
    """Construct contiguous inclusive integer multipole bands.

    Arguments:
        ell_min, ell_max: First and last dimensionless multipoles.
        n_bands: Number of logarithmically spaced bands.

    Returns:
        First and last int32 multipoles per band and their geometric
        centers. Adjacent bands share a boundary only as last+1=first.

    Raises:
        ValueError for invalid bounds or duplicate rounded boundaries.
    """
    if (any(
            isinstance(v, (bool, np.bool_, np.timedelta64))
            or not isinstance(v, (int, np.integer))
            for v in (ell_min, ell_max, n_bands))
            or not 2 <= ell_min <= ell_max or n_bands < 1):
        raise ValueError(
            "Supply integer 2 <= ell_min <= ell_max and n_bands >= 1"
        )
    # Use Python integers for sums, including when NumPy supplied uint64.
    ell_min = int(ell_min)
    ell_max = int(ell_max)
    n_bands = int(n_bands)
    if n_bands > ell_max - ell_min + 1:
        raise ValueError("Each band needs at least one multipole")
    # The last exclusive edge ell_max+1 must fit in a signed 32-bit int.
    if ell_max > np.iinfo(np.int32).max - 1:
        raise ValueError("ell_max exceeds the int32 band-edge limit")
    edges = np.rint(
        np.geomspace(ell_min, ell_max + 1, n_bands + 1)
    ).astype(np.int32)
    if np.any(np.diff(edges) <= 0):
        raise ValueError(
            "Too many bands for distinct integer multipole boundaries"
        )
    first, last = edges[:-1], edges[1:] - 1
    centers = np.sqrt(first.astype(float) * last)
    return first, last, centers


def _all_pair_spectra(settings):
    """Compute all field-pair C_ell with the covariance's signal settings.

    Arguments:
        settings: Resolved covariance accuracy and Gaussian-model mapping.

    Returns:
        Dimensionless spectra with shape (nell, nfield, nfield), including
        cross pairs absent from the measured data vector.
    """
    ell = np.arange(2, int(np.max(settings["band_last"])) + 1, dtype=float)
    args = {
        "a_edges": settings["a_edges"],
        "nquad": settings.get("limber_nquad", settings["radial_nquad"]),
        "nwindow": settings["nwindow"],
        "include_ia": True,
        "include_rsd": False,
        "linear": False,
    }
    spectra = limber_spectra(interface=raw, ell=ell, **args)["spectra"]
    if settings["gaussian"]["nonlimber"]:
        cutoff = min(settings["nonlimber_lmax"], int(ell[-1]))
        selected = ell <= cutoff
        low = raw.covariance_spectra(
            ell=ell[selected], nonlimber_lmax=cutoff,
            nonlimber_nchi=settings["nonlimber_nchi"], **args,
        )
        spectra[selected] = low["spectra"]
    return spectra


def pack_fourier_3x2pt(spectra, rows, band_operators):
    """Average pair spectra into covariance-ordered Fourier bandpowers.

    Arguments:
        spectra: All field-pair C_ell, shape (nell, nfield, nfield).
        rows: Observable rows with (probe, field A, field B).
        band_operators: Mode weights with shape (nband, nell).

    Returns:
        One dimensionless vector with consecutive bands per observable.
    """
    first, second = rows[:, 1:].T
    # Advanced pair indexing selects every row's fields; transpose makes
    # (nrow, nell), which covariance_project expects.
    power = np.ascontiguousarray(spectra[:, first, second].T)
    return raw.covariance_project(
        left=power, right=band_operators, weight=np.ones(power.shape[1]),
    ).reshape(-1)


def run_lsst_y1_fisher(
    include_ssc_cng=True,
    n_threads=4,
    *,
    ell_min=20,
    ell_max=3000,
    n_bands=20,
    use_nonlimber=True,
    accuracy_boost=1,
    h=0.01,
    progress=None,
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
        include_ssc_cng: Add super-sample and connected non-Gaussian terms.
        n_threads: Native OpenMP threads.
        ell_min, ell_max, n_bands: Inclusive dimensionless band range/count.
        use_nonlimber: Correct the low-ell galaxy signal.
        accuracy_boost: Resolved covariance and native sampling multiplier.
        h: Fractional five-point derivative step; absolute for wa=0.
        progress: Optional callback receiving a stage and elapsed seconds.

    Returns:
        10x10 Fisher matrix, marginalized parameter covariance, and
        retained bandpower covariance. Singular matrices raise an error.

    Side effects:
        Installs successive cosmologies and nuisances, prints the errors,
        then restores the fiducial state. Vary h and accuracy_boost to
        assess numerical convergence for a scientific analysis.
    """
    first, last, _ = make_log_fourier_bands(ell_min, ell_max, n_bands)
    numerical = cov.covariance_accuracy(accuracy_boost=accuracy_boost)
    settings = {
        **numerical,
        "area_sr": cov.footprint_area(AREA_DEG2),
        "mnu": 0.0,
        "band_first": first, "band_last": last,
        "a_edges": 1.0 / (
            1.0 + np.array([3.5, 2.0, 1.5, 1.0, 0.7, 0.4, 0.2, 1e-5])
        ),
        "lnm_edges": cov.halo_mass_edges(),
        "gaussian": {
            "nonlimber": use_nonlimber, "rsd": False, "ia": "NLA",
        },
    }
    # Covariance reads bias and IA amplitudes from active raw state. The
    # gaussian mapping selects their model and projection options only.
    rows = cov.observable_rows(nlens=NLENS, nsource=NSOURCE)
    # Probe codes: 0=E-mode shear, 1=B-mode shear, 2=galaxy-shear,
    # 3=galaxy density. The worked vector excludes B-mode shear.
    rows = np.ascontiguousarray(rows[rows[:, 0] != 1])
    # Broadcasting yields (nrow, nband): retain every shear band and
    # galaxy-involving bands whose inclusive upper edge is at most 300.
    keep = ((rows[:, 0, None] == 0) | (last[None, :] <= 300)).ravel()
    if not np.any(last <= 300) or np.count_nonzero(keep) < 10:
        raise ValueError(
            "Forecast needs retained shear, galaxy and cross bandpowers"
        )
    noise = cov.noise_powers(
        lens_density=np.full(NLENS, 18.0/NLENS),
        source_density=np.full(NSOURCE, 10.0/NSOURCE),
        sigma_component=np.full(NSOURCE, SIGMA_E),
    )

    setup_lsst_y1_analytic(
        FIDUCIAL_COSMOLOGY, n_threads=n_threads, use_nonlimber_gg=use_nonlimber,
        accuracy_boost=settings["core_accuracyboost"],
        power_refinement=settings["power_refinement"],
    )
    operators = raw.covariance_bandpower_operator(
        first=first, last=last, ell_min=2, nell=int(last[-1]) - 1,
    )
    spectra = _all_pair_spectra(settings)
    fiducial_signal = pack_fourier_3x2pt(spectra, rows, operators)
    gaussian = raw.covariance_gaussian_fourier(
        spectra=spectra, noise=noise, pairs=np.ascontiguousarray(rows[:, 1:]),
        operators=operators, ell_min=2, area_sr=settings["area_sr"],
    )
    data_cov = gaussian
    if include_ssc_cng:
        result = cov.fourier_covariance(
            interface=raw, settings=settings, rows=rows, noise=noise,
            progress=progress,
        )
        # Confirm that our direct mean and Gaussian calculation use the
        # same signal and ordering as the full covariance assembler.
        np.testing.assert_allclose(
            result["signal"].ravel(), fiducial_signal, rtol=1e-9, atol=1e-20,
        )
        np.testing.assert_allclose(
            result["gaussian"], gaussian, rtol=1e-9, atol=1e-30,
        )
        data_cov = result["total"]
    cov_kept = data_cov[np.ix_(keep, keep)]
    # Cholesky fails if a retained covariance is not positive definite.
    np.linalg.cholesky(cov_kept)

    # NLA amplitude and all five biases are varied jointly with four
    # cosmological parameters. The mean uses no noise contribution.
    cosmology_names = ["omegam", "As_1e9", "w", "wa"]
    names = cosmology_names + ["A1"] + [f"b1_{i}" for i in range(NLENS)]
    fiducial_cosmo = [FIDUCIAL_COSMOLOGY[name] for name in cosmology_names]
    fiducial = np.array([*fiducial_cosmo, 0.5, *FIDUCIAL_BIAS])
    last_cosmo = tuple(fiducial_cosmo)

    def dv(param, AccuracyBoost):
        """Return retained mean bands at one ten-parameter stencil point.

        Arguments:
            param: Four cosmology values, A1, then five lens biases.
            AccuracyBoost: CAMB accuracy passed through the Fisher helper.

        Returns:
            Dimensionless retained bandpower vector.

        Side effects:
            Changes active cosmology only when its four varied values
            change; always installs the current bias and IA values.
        """
        # nonlocal lets the nested function update the enclosing cache.
        # Without it, assignment would create a new local last_cosmo.
        nonlocal last_cosmo
        key = tuple(param[:4])
        if key != last_cosmo:
            parameters = {
                **FIDUCIAL_COSMOLOGY,
                **dict(zip(cosmology_names, key, strict=True)),
            }
            _set_cosmology(
                parameters, AccuracyBoost, settings["power_refinement"],
                n_threads,
            )
            last_cosmo = key
        _set_bias_ia(param[5:], param[4])
        spectrum = _all_pair_spectra(settings)
        packed = pack_fourier_3x2pt(spectrum, rows, operators)
        return packed[keep]

    # get_ddv evaluates +/-h and +/-2h and uses the five-point weights.
    # wa has fiducial zero, so h=0.01 is an absolute wa step.
    derivative_columns = []
    for index in range(len(names)):
        column = fsh.get_ddv(
            dv=dv, index=index, CV=fiducial, h=h,
            AccuracyBoost=settings["core_accuracyboost"],
        )
        derivative_columns.append(column)
    derivatives = np.column_stack(derivative_columns)
    F = fsh.fisher_matrix(derivatives, names, covariance=cov_kept)
    param_cov = fsh.parameter_covariance(F, names)
    # Check positive definiteness of the marginalized parameter matrix.
    np.linalg.cholesky(param_cov)
    fom = fsh.figure_of_merit(F, names, ("w", "wa"))

    print("Marginalized 1-sigma forecast errors:")
    for name, value, sigma in zip(names, fiducial, np.sqrt(np.diag(param_cov))):
        print(f"  {name:8s} = {value:8.4f} +/- {sigma:.4f}")
    print(f"Dark energy FoM (w, wa) = {fom:.2f}")
    # Restore the fiducial instead of leaving the final stencil point.
    restored = dv(fiducial, AccuracyBoost=settings["core_accuracyboost"])
    np.testing.assert_allclose(
        restored, fiducial_signal[keep], rtol=1e-9, atol=1e-20,
    )
    return F, param_cov, cov_kept


def main():
    """Parse command-line options and run one installed example mode.

    Arguments:
        None. Options come from the process command line.

    Returns:
        None. Spectra mode prints four spectra at one multipole. Forecast
        modes print parameter errors and a dark-energy figure of merit.

    Side effects:
        Initializes native state and writes diagnostic output.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=("spectra", "gaussian", "full"),
        default="spectra",
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--ia", choices=("NLA", "TATT"), default="NLA",
        help="spectra mode only",
    )
    parser.add_argument(
        "--limber", action="store_true", help="Use Limber spectra throughout",
    )
    parser.add_argument(
        "--ell-max", type=int, default=3000, help="forecast mode only",
    )
    parser.add_argument(
        "--bands", type=int, default=20, help="forecast mode only",
    )
    args = parser.parse_args()
    if args.mode == "spectra":
        ell, ee, bb, gs, gg = run_lsst_y1_spectra(
            args.threads, ia_model=args.ia, use_nonlimber_gg=not args.limber,
        )
        i = np.argmin(np.abs(ell-100.0))
        print(f"ell = {ell[i]:.1f}")
        print(f"C_ss_EE(bin 4x4) = {ee[i, 4, 4]:.6g}")
        print(f"C_ss_BB(bin 4x4) = {bb[i, 4, 4]:.6g}")
        print(f"C_gs(lens 0, source 4) = {gs[i, 0, 4]:.6g}")
        print(f"C_gg(bin 0x0) = {gg[i, 0, 0]:.6g}")
    else:
        if args.ia != "NLA":
            parser.error("The worked Fisher forecast uses NLA")
        run_lsst_y1_fisher(
            args.mode == "full", args.threads, ell_max=args.ell_max,
            n_bands=args.bands, use_nonlimber=not args.limber,
            progress=_print_progress,
        )


def _print_progress(step, elapsed):
    """Print the full-covariance stage and its elapsed wall time.

    Arguments:
        step: Name of the completed covariance stage.
        elapsed: Wall time in seconds.

    Returns:
        None.
    """
    print(f"{step}: {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
