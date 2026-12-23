"""Shared physics setup and the last step of each synthetic survey.

How to read this module
-----------------------
Read the survey script first. Each script builds its forecast in a
function compute(threads) and passes that function to run_example, which
owns the command line, the final checks, the archive and the figures.
Come here to see:
  - COSMOLOGY, MCMC_COSMOLOGY and TAU: the fiducial parameters of the
    covariance and of the likelihood mean;
  - Y3_LENS_DENSITY, Y3_SOURCE_DENSITY and Y3_SIGMA_E: the shared noise
    inputs of the two DES Y3-like scripts (CMB lensing and aperture mass);
  - apply_mask: one scale cut applied to the vector and both matrix axes;
  - run_example: parse the options, compute or reload a forecast, check
    it, then save the archive and draw the figures.

The scripts import this module; it does not run on its own. Run a
script from the repository root, for example:

    python python/examples/roman_fourier_3x2pt.py --threads 4 --output roman.npz
"""

import argparse
from pathlib import Path
import sys

import numpy as np

import cosmolike_core as cl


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

# Shared noise inputs of the DES Y3-like scripts: rounded DES Y3 MagLim
# lens and source densities per square arcminute, and the shape
# dispersion per ellipticity component of each source bin.
#   - des_y3_6x2pt_cmb.py builds its white noise from all three;
#   - des_3pcf.py records the source values in its archive.
# Each normalized n_i(z) fixes a shape. These numbers set the amount of
# noise.
Y3_LENS_DENSITY = np.array([
    0.150,
    0.107,
    0.109,
    0.146,
    0.106,
    0.100,
])
Y3_SOURCE_DENSITY = np.array([
    1.476,
    1.479,
    1.484,
    1.461,
])
Y3_SIGMA_E = np.array([
    0.244,
    0.262,
    0.259,
    0.310,
])  # per component


def covariance_camb_parameters(cosmology):
    """Use the power sampling of the independent halo covariance."""
    return dict(
        **cosmology,
        kmax=20.,
        k_per_logint=20,
    )


def mcmc_camb_parameters(
    cosmology,              # parameters for the likelihood mean
    *,
    accuracy_boost=1.,      # native table resolution multiplier
    pk_z_refinement=1,      # redshift refinement of the power grid
    kmax=10.,               # maximum CAMB wavenumber in 1/Mpc
):
    """Keep the CAMB hierarchy independent of the projection tables."""
    # In a dict literal a later key wins, so a tau in cosmology replaces TAU.
    parameters = {"tau": TAU, **cosmology}
    return dict(
        **parameters,
        explicit_accuracy=True,
        CAMBAccuracyBoost=1.05,
        lAccuracyBoost=1.,
        lens_potential_accuracy=1.,
        CLAccuracyBoost=accuracy_boost,
        pk_z_refinement=pk_z_refinement,
        kmax=kmax,
        k_per_logint=10,
        halofit_version="mead2020",
    )


def initialize_optical(
    threads,                # OpenMP workers
    name,                   # survey label
    area_deg2,              # observed area in square degrees
    sigma_e,                # shape dispersion per component
    lens_nz,                # z and lens densities by bin
    source_nz,              # z and source densities by bin
):
    """Set up both optical catalogs before installing their cosmology."""
    # Reset first. The native library has one active survey per process.
    cl.initialize(n_threads=threads)
    raw = cl.raw
    # The survey header accepts a single rms. The covariance calculations
    # use the per-bin dispersions and densities in the individual scripts.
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


def set_optical_nuisance(
    bias,                 # linear bias per lens bin
    nsource,              # number of source bins
    *,
    ia_amplitude=0.5,     # NLA amplitude at the pivot
):
    """Set the bias and alignment terms for the installed optical sample."""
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


def apply_mask(
    signal,                 # full prediction
    covariance,             # matrix in signal order
    mask,                   # True for measurements kept
):
    """Keep the same measurements in the prediction and both matrix axes.

    Arguments:
      signal     = 1D array [n_data], the full prediction.
      covariance = 2D array [n_data, n_data] in the order of signal.
      mask       = boolean array [n_data]; True keeps a measurement.

    Returns:
      (signal[mask], covariance[mask][:, mask]) as new arrays of sizes
      [n_kept] and [n_kept, n_kept], in the original row order.
    """
    # np.ix_ selects every pair of retained rows. Indexing C[mask, mask]
    # instead would pick only the diagonal and discard the correlations.
    return signal[mask], covariance[np.ix_(mask, mask)]


def add_debug_argument(parser):
    """With no filename, use a separate archive named after the example."""
    parser.add_argument(
        "--debug",
        nargs="?",
        type=Path,
        const=Path(Path(sys.argv[0]).stem + "_debug.npz"),
        metavar="FILE.npz",
        help="Compare CAMB with CosmoLike and save the input tables separately.",
    )


def debug_archive(
    parser,  # caller's command-line parser
    args,    # parsed survey options
):
    """Validate the destination before running CAMB or changing the survey."""
    path = args.debug
    if path is None:
        return None
    if getattr(args, "from_npz", None) is not None:
        parser.error("--debug requires a new CAMB calculation. Omit --from-npz.")
    if ".npz" != path.suffix or path.exists() or path.is_symlink():
        parser.error(f"--debug needs a new .npz file. Choose a path other than {path}.")
    output = getattr(args, "output", None)
    if output is not None and path.resolve() == output.resolve():
        parser.error("--debug and --output need two different .npz files.")
    return {}


def save_debug(
    path,   # requested .npz path, or None
    debug,  # flat collection of arrays for each CAMB run
):
    if debug is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        np.savez(stream, **debug)
    print(f"Saved CAMB comparison to {path}")


def record_comparison(
    debug,        # optional dictionary of arrays for the separate archive
    run,          # one CAMB cosmology and its tabulated predictions
    label,        # mean, covariance or fiducial
    *,
    radial=None,  # DES 3PCF reads distances on its own line-of-sight grid
):
    """Compare dimensionless growth and distance in Mpc/h at shared redshifts."""
    if debug is None:
        return
    prefix = label + "_"
    for key, value in run.tables.items():
        debug[prefix + key] = value
    for name in ("omegam", "omegab", "H0", "dz_dchi", "omega_m_z", "sigma8"):
        debug[prefix + name] = getattr(run, name)

    # G is proportional to D(z) * (1 + z). Normalize the growth at z = 0.
    tables = run.tables
    growth_z = tables["z_G"]
    growth = tables["G"] / (tables["G"][0] * (1. + growth_z))
    if radial is None:
        z = growth_z
        scale = 1. / (1. + z)
        native_growth = np.asarray(cl.raw.growfac(scale)).ravel()
        native_chi = np.asarray(cl.raw.chi(scale)).ravel() * 2997.92458
        debug[prefix + "D_cosmolike"] = native_growth
        camb_chi = np.interp(
            z,
            tables["z_1D"],
            tables["chi"],
        )
    else:
        # DES uses 129 quadrature nodes between the 125 CAMB redshifts.
        # Evaluate the same natural boundary conditions independently in SciPy.
        from scipy.interpolate import CubicSpline

        z = np.asarray(radial["z"]).ravel()
        native_chi = np.asarray(radial["chi"]).ravel()
        distance_spline = CubicSpline(
            tables["z_1D"],
            tables["chi"],
            bc_type="natural",
            extrapolate=False,
        )
        growth_spline = CubicSpline(
            growth_z,
            growth,
            bc_type="natural",
            extrapolate=False,
        )
        camb_chi = distance_spline(z)
        growth = growth_spline(z)
    debug[prefix + "D_camb"] = growth
    debug[prefix + "comparison_z"] = z
    debug[prefix + "chi_camb"] = camb_chi
    debug[prefix + "chi_cosmolike"] = native_chi
    print(f"{label} distances in Mpc/h")
    for redshift in (0.25, 0.5, 1.0):
        index = np.argmin(np.abs(z - redshift))
        if radial is None:
            growth_pair = (
                f"D(z) CAMB {growth[index]:.8g} CosmoLike {native_growth[index]:.8g}"
            )
        else:
            growth_pair = f"D(z) CAMB {growth[index]:.8g}"
        print(
            f"z={z[index]:.5g}  {growth_pair}  chi(z) CAMB {camb_chi[index]:.8g} "
            f"CosmoLike {native_chi[index]:.8g}"
        )


def run_example(
    compute,                # survey calculation taking a thread count
    description,            # help text for the command line
    case=None,              # survey script name without its extension
):
    """Calculate a forecast or redraw a saved one with the notebook plotters."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--threads",
        type=int,
        default=4,
        help="OpenMP workers",
    )
    archive = parser.add_mutually_exclusive_group()
    archive.add_argument(
        "--output",
        type=Path,
        help="new .npz file for the full calculation",
    )
    archive.add_argument(
        "--from-npz",
        type=Path,
        help="redraw a saved forecast without CAMB",
    )
    parser.add_argument(
        "--plots",
        type=Path,
        help="directory for the survey figures",
    )
    parser.add_argument(
        "--plot-format",
        choices=["png", "pdf"],
        default="png",
    )
    add_debug_argument(parser)
    args = parser.parse_args()
    debug = debug_archive(parser, args)
    # The survey scripts pass no case, so the name of the running file is
    # used (sys.argv[0] without its folder and .py, e.g. lsst_y1_3x2pt).
    # Another caller can name the survey explicitly.
    if case is None:
        case = Path(sys.argv[0]).stem
    if 1 > args.threads:
        parser.error(f"--threads={args.threads} is invalid. Choose at least one worker.")
    if args.output and (".npz" != args.output.suffix or args.output.exists()):
        parser.error(f"--output {args.output} needs a new .npz file. Choose a free path.")
    if args.from_npz and not args.plots:
        parser.error("--from-npz requires --plots DIRECTORY")
    if args.from_npz and (".npz" != args.from_npz.suffix or not args.from_npz.is_file()):
        parser.error(f"--from-npz {args.from_npz} needs an existing .npz forecast.")

    # Keep the default numerical run independent of Matplotlib. Check
    # plotting support before starting the expensive native calculation.
    if args.plots:
        try:
            import matplotlib
            matplotlib.use("Agg")
            from _plots import SURVEYS, save_figures
        except ModuleNotFoundError as error:
            if "matplotlib" != error.name:
                raise
            parser.error("plotting needs the 'cosmolike-core[plot]' extra")
        if case not in SURVEYS:
            parser.error(
                f"Unknown plot layout {case!r}. Choose a survey in _plots.SURVEYS."
            )
        existing = args.plots.glob(f"{case}_*.{args.plot_format}")
        if args.plots.is_file() or any(existing):
            parser.error("choose a directory without existing plots for this survey")

    if args.from_npz:
        # allow_pickle=False refuses object arrays, so loading an archive
        # never runs code stored in the file. dict() reads every array.
        with np.load(args.from_npz, allow_pickle=False) as saved:
            result = dict(saved)
        # LSST Y1 and Roman Real share probe names but use different bins.
        if str(result.get("survey_script", case)) != case:
            parser.error(
                f"{args.from_npz} belongs to {result['survey_script']}. "
                f"Load a {case} forecast or run its own survey script."
            )
        if case in ("lsst_y1_3x2pt", "roman_real_3x2pt"):
            expected = 5 if "lsst_y1_3x2pt" == case else 8
            sources = result.get("source_nz")
            if sources is None or 2 != sources.ndim or expected + 1 != sources.shape[1]:
                parser.error(
                    f"Invalid source_nz in {args.from_npz}. Run {case} again "
                    f"to save redshift and {expected} source density columns."
                )
        # dict.fromkeys keeps the first occurrence of each probe name in
        # order, which gives the probe sequence of the archive.
        probes = list(dict.fromkeys(result.get("probe", [])))
        expected_probes = SURVEYS[case][1].split()
        if probes != expected_probes:
            parser.error(
                f"{args.from_npz} has probes {probes}. "
                f"Load a {case} forecast with {expected_probes} in this order."
            )
        print(f"Redrawing {args.from_npz}", flush=True)
    else:
        print(description.splitlines()[0], flush=True)
        if debug is None:
            result = compute(args.threads)
        else:
            result = compute(args.threads, debug=debug)
    signal = result["signal"]
    mask = result["mask"]
    probe = result["probe"]
    if 1 != signal.ndim or mask.shape != signal.shape or probe.shape != signal.shape:
        raise ValueError(
            f"Signal, mask and probe shapes {signal.shape}, {mask.shape}, {probe.shape} "
            "must agree. Supply one value per measurement in each vector."
        )
    if mask.dtype != np.bool_ or not mask.any():
        raise ValueError(
            f"Invalid mask with dtype {mask.dtype} and {np.count_nonzero(mask)} kept. "
            "Provide a boolean mask retaining at least one measurement."
        )
    if not np.isfinite(signal).all():
        raise ValueError(
            f"{case} contains nonfinite predictions. Check the input tables "
            "and regenerate the forecast with finite signals."
        )
    print(f"Kept {mask.sum()} of {signal.size} measurements")
    for name in dict.fromkeys(probe):
        rows = probe == name
        print(f"  {name:12s}  {np.count_nonzero(rows & mask):5d} of {rows.sum():5d}")

    # The DES triangle selection defines a different statistic from the
    # full-aperture Gaussian forecast. Its example supplies the mean alone.
    if "des_3pcf" == case:
        if "finite_sas" != str(result.get("aperture_estimator")):
            parser.error("DES 3PCF requires a finite-SAS archive. Run the example again.")
        print(f"First retained signal {signal[mask][0]:.6g}")
    else:
        covariance = result["covariance"]
        expected_shape = (signal.size, signal.size)
        if covariance.shape != expected_shape or not np.isfinite(covariance).all():
            raise ValueError(
                f"Invalid {case} covariance of shape {covariance.shape}. "
                f"Regenerate a finite {expected_shape} matrix before scale cuts."
            )
        # The matrix must equal its transpose to a relative 1e-10.
        np.testing.assert_allclose(
            covariance,
            covariance.T,
            rtol=1.e-10,
            atol=0.,
        )
        # Some measurements can be redundant before cuts. Check precisely
        # the submatrix a likelihood would use, without a diagonal offset.
        # The Cholesky factorization raises LinAlgError unless that
        # submatrix is positive definite.
        kept, cov_kept = apply_mask(
            signal=signal,
            covariance=covariance,
            mask=mask,
        )
        np.linalg.cholesky(cov_kept)
        print(f"First retained signal {kept[0]:.6g} +/- {np.sqrt(cov_kept[0, 0]):.6g}")
        print(f"Positive definite covariance {kept.size} x {kept.size}")

    save_debug(args.debug, debug)

    # Save the uncut arrays. This lets a student try another selection
    # without recomputing CAMB or projecting the covariance a second time.
    # COSMOLOGY is recorded only for a forecast that saved no parameters.
    # Mode "xb" creates the file and fails if it exists.
    if args.output:
        result["survey_script"] = case
        if "cosmology_parameter" not in result:
            result["cosmology_parameter"] = np.array(list(COSMOLOGY))
            result["cosmology_value"] = np.array(list(COSMOLOGY.values()))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("xb") as stream:
            np.savez(stream, **result)
        print(f"Saved {args.output}")

    if args.plots:
        save_figures(
            data=result,
            case=case,
            directory=args.plots,
            extension=args.plot_format,
        )
