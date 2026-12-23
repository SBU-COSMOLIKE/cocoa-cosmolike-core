"""Command line, final checks and archive of each synthetic survey script.

How to read this module
-----------------------
Read the survey script first. Each script builds its forecast in a
function compute(threads, *, debug=None, settings="mcmc") and passes
that function to run_example, which owns the command line, the final
checks, the archive and the figures; des_3pcf.py takes no settings.
The three optical scripts (lsst_y1_3x2pt.py, roman_real_3x2pt.py and
roman_fourier_3x2pt.py) keep a short compute(): it calls covariance of
cosmolike_notebook_utils/_synthetic_optical.py, which holds their survey
inputs, the mean, the covariance, the scale cuts and the optical Fisher
forecast. This module imports the first three items below from
_synthetic_optical.py, and the DES scripts import them from here. Come
here to see:
  - COSMOLOGY, MCMC_COSMOLOGY and TAU: the fiducial parameters of the
    covariance and of the likelihood mean;
  - MeanSettings, resolve_settings, initialize_mean, mean_parameters and
    mean_metadata: the named setting of the mean, its native controls,
    its cl.run_camb keywords and its flat mean_* archive fields;
  - covariance_camb_parameters: the cl.run_camb keywords of the
    covariance;
  - Y3_LENS_DENSITY, Y3_SOURCE_DENSITY and Y3_SIGMA_E: the shared noise
    inputs of the two DES Y3-like scripts (CMB lensing and aperture mass);
  - apply_mask: one scale cut applied to the vector and both matrix axes;
  - add_debug_argument, debug_archive, record_comparison and save_debug:
    the optional --debug archive of CAMB tables and comparisons;
  - run_example: parse the options, compute or reload a forecast, add
    the optional Fisher forecast of _forecast.py, check the result,
    then save the archive and draw the figures.

Two model installations. In the six survey scripts with a covariance, the
mean and the covariance are separate calculations, each with its own
cosmology and CAMB sampling. Each installation takes the same short path:
  1. reset the native model and install the survey (cl.initialize and
     the cl.raw setters);
  2. run = cl.run_camb(**parameters): one CAMB run, returned as a
     read-only cl.CambRun with the power, distance and growth tables;
  3. cl.covariance.refine_power_tables(run, refinement=...): optional
     extra log-k nodes, with refinement 1 keeping the CAMB grid;
  4. cl.set_cosmology(run): install the tables in the native model,
     which also clears the cached native tables;
  5. set the nuisance parameters and read the observables.
The second installation replaces the first one, so a script reads all
the observables of the mean before it starts the covariance. The CMB
script also installs its survey again for the covariance, with the
covariance's own native controls; both of its CAMB runs use the same
cosmology.
des_3pcf.py has no covariance: it hands its one CAMB run to a native
three-point model that owns its tables.

The --debug archive. --debug [FILE.npz] writes a separate .npz file,
by default <script name>_debug.npz in the current folder. It holds the
CAMB tables of each installation and a comparison of CAMB and CosmoLike
at the same redshifts: comoving distances in Mpc/h and the growth
factor D(z) normalized to one at z = 0. The forecast archive of
--output never contains these arrays. --debug needs a new CAMB
calculation, so it cannot be combined with --from-npz, which redraws a
saved forecast without CAMB.

The scripts import this module; it does not run on its own. Run a
script from the repository root, for example:

    python python/examples/roman_fourier_3x2pt.py --threads 4 --output roman.npz
"""

import argparse
from pathlib import Path
import sys

import numpy as np

import cosmolike_core as cl

from cosmolike_notebook_utils._synthetic_optical import (
    COSMOLOGY, MCMC_COSMOLOGY, TAU, MeanSettings, covariance_camb_parameters,
    initialize_mean, mean_metadata, mean_parameters, resolve_settings,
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
    """Add the optional --debug [FILE.npz] option to a command-line parser.

    nargs="?" gives the option three states: absent, the value None (no
    comparison); given alone, the const value <script name>_debug.npz
    in the current folder, where the script name is sys.argv[0] without
    its folder and .py; given with a path, that path.

    Arguments:
      parser = argparse.ArgumentParser of a survey script or LSST
               demonstration.

    Side effects:
      Adds the option to parser.
    """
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
    """Validate the destination before running CAMB or changing the survey.

    The checks run before any calculation, so a refused request leaves
    every file untouched. parser.error prints the message and exits
    with status 2 when:
      - --from-npz is also given: a redraw runs no CAMB, so there are no
        tables to compare;
      - the path does not end in .npz, or a file or symbolic link
        already has that name (an archive is never overwritten);
      - the path is the --output file.

    Arguments:
      parser = the parser that read args, used to report an error.
      args   = parsed options with the debug attribute of
               add_debug_argument.

    Returns:
      None when --debug is absent, otherwise a new empty dictionary.
      compute fills it through record_comparison and save_debug writes
      it.
    """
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
    """Write the collected CAMB tables and comparisons to their own archive.

    Arguments:
      path  = new .npz path checked by debug_archive, or None.
      debug = dictionary of debug_archive filled by record_comparison,
              or None.

    Side effects:
      With debug None, does nothing. Otherwise creates the parent
      folders and the file (mode "xb" fails if the file exists), writes
      one array per key and prints the path.
    """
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
    """Compare dimensionless growth and distance in Mpc/h at shared redshifts.

    Call it right after cl.set_cosmology(run): the CosmoLike values are
    read back from the installed native model. Growth is the linear
    growth factor D(z) normalized to D(0) = 1. Distances are comoving,
    in Mpc/h.

    Two comparison grids:
      - radial None (every script but DES 3PCF): the growth redshifts
        z_G of the run. CAMB gives D(z) from its G table; CosmoLike
        gives raw.growfac(a) and raw.chi(a) at a = 1/(1+z).
      - radial given (DES 3PCF): the 129 line-of-sight nodes of the
        native three-point model, which owns its radial model and
        reports its own distances. Independent natural cubic splines
        through the CAMB distances and D(z) on the CAMB redshifts give
        the CAMB values at each node. The radial model holds no growth,
        so only the CAMB D(z) is saved.

    Keys added to debug, each prefixed by label and "_":
      - the ten table keys of run.tables (log10k_2D, z_2D, lnP_linear,
        lnP_nonlinear, G, z_G, z_1D, chi, omegan2, lnP_linear_cb);
      - omegam, omegab, H0, dz_dchi [n_z1D] in h/Mpc, omega_m_z [n_z1D]
        and sigma8;
      - comparison_z, D_camb, chi_camb and chi_cosmolike on the
        comparison grid, plus D_cosmolike when radial is None.

    Arguments:
      debug  = dictionary of debug_archive, or None to do nothing.
      run    = cl.CambRun of the installation being recorded.
      label  = "mean", "covariance" or "fiducial".
      radial = None, or the dictionary of model.radial() with the node
               redshifts "z" and distances "chi" in Mpc/h.

    Side effects:
      Adds arrays to debug and prints CAMB and CosmoLike values at the
      grid nodes nearest to z = 0.25, 0.5 and 1.
    """
    if debug is None:
        return
    prefix = label + "_"
    for key, value in run.tables.items():
        debug[prefix + key] = value
    for name in ("omegam", "omegab", "H0", "dz_dchi", "omega_m_z", "sigma8"):
        debug[prefix + name] = getattr(run, name)

    # G is proportional to D(z) * (1 + z). Dividing by G[0] (1 + z), with
    # z_G[0] = 0, gives D(z) normalized to one at z = 0, as CosmoLike
    # normalizes it. chi(a) of the core is in c/H0; c/H0 = 2997.92458
    # Mpc/h converts it.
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
        # Evaluate the same natural boundary conditions (zero second
        # derivative at both ends) independently in SciPy; the native
        # model gives its own distances on those nodes.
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
    """Calculate a forecast or redraw a saved one with the notebook plotters.

    Command-line options: --threads N (default 4), --output FILE.npz for
    a new archive or --from-npz FILE.npz to redraw a saved one (not
    both), --plots DIRECTORY with --plot-format png or pdf, and --debug
    [FILE.npz] (add_debug_argument). Every script but DES 3PCF also
    takes --settings mcmc, post or fisher, the named setting of the
    mean; every script but DES 3PCF and DES 4x2pt + N also takes
    --fisher. --from-npz refuses both. Every option is checked before
    the calculation. Then the steps are:
      1. compute(threads, debug=debug, settings=name), with debug None
         unless --debug is given and name "mcmc" unless --settings is
         given (DES 3PCF: compute(threads, debug=debug)); with --fisher,
         the dictionary of _forecast.forecast is added to the result.
         --from-npz reads the saved arrays instead;
      2. checks of the result: one signal, mask and probe entry per
         measurement, a mask keeping at least one entry, finite signals
         and, except for DES 3PCF, a finite symmetric covariance whose
         retained submatrix has a Cholesky factor;
      3. the --debug archive (save_debug), then the --output archive
         with survey_script and, when compute saved none, the
         parameters of COSMOLOGY;
      4. the figures of _plots.py.

    Arguments:
      compute     = the survey calculation; it returns the archive
                    dictionary with at least signal, mask, probe and,
                    except for DES 3PCF, covariance.
      description = the script's module docstring: the help text, whose
                    first line is printed when a calculation starts.
      case        = survey script name without .py, the key of
                    _plots.SURVEYS; None uses the running file's name.

    Raises:
      ValueError for inconsistent shapes, an empty mask or nonfinite
      values; AssertionError for a covariance that is not symmetric to a
      relative 1e-10; numpy.linalg.LinAlgError when the retained
      covariance is not positive definite. An invalid option exits with
      status 2.

    Side effects:
      Reads sys.argv, prints a summary, and writes the requested
      archives and figures. A file that exists is never replaced.
    """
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
    if case is None:
        case = Path(sys.argv[0]).stem
    if case != "des_3pcf":
        parser.add_argument("--settings", choices=tuple(cl.ACCURACY_SETTINGS))
        if case != "des_y3_4x2pt_n":
            parser.add_argument("--fisher", action="store_true",
                                help="forecast the optical 3x2pt parameters")
    add_debug_argument(parser)
    args = parser.parse_args()
    debug = debug_archive(parser, args)
    if args.from_npz and (getattr(args, "settings", None) or getattr(args, "fisher", False)):
        parser.error("--from-npz redraws the stored calculation. Omit --settings and --fisher.")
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
        if case == "des_3pcf":
            result = compute(args.threads, debug=debug)
        else:
            result = compute(args.threads, debug=debug, settings=args.settings or "mcmc")
            if getattr(args, "fisher", False):
                from _forecast import forecast

                result.update(forecast(case, result, args.threads))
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
