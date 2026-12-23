"""Shared physics setup and the last step of each synthetic survey.

How to read this module
-----------------------
Read the survey script first. Each script builds its forecast in a
function compute(threads, *, debug=None) and passes that function to
run_example, which owns the command line, the final checks, the archive
and the figures. Come here to see:
  - COSMOLOGY, MCMC_COSMOLOGY and TAU: the fiducial parameters of the
    covariance and of the likelihood mean;
  - covariance_camb_parameters and mcmc_camb_parameters: the keywords
    that a script passes to cl.run_camb for the covariance and for the
    mean;
  - initialize_optical and set_optical_nuisance: the native survey and
    the nuisance values of the optical covariance;
  - Y3_LENS_DENSITY, Y3_SOURCE_DENSITY and Y3_SIGMA_E: the shared noise
    inputs of the two DES Y3-like scripts (CMB lensing and aperture mass);
  - apply_mask: one scale cut applied to the vector and both matrix axes;
  - add_debug_argument, debug_archive, record_comparison and save_debug:
    the optional --debug archive of CAMB tables and comparisons;
  - run_example: parse the options, compute or reload a forecast, check
    it, then save the archive and draw the figures.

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
script keeps the survey of the mean and repeats steps 2 to 4 only.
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
from dataclasses import asdict, dataclass, replace
from numbers import Integral, Real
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


def resolve_settings(settings=None, **overrides):
    """Start with the named table, then apply explicit per-call overrides."""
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
        pk_z_refinement=row.pk_z_refinement,
        pk_k_refinement=row.pk_k_refinement,
        kmax=row.effective_kmax,
    )
    return replace(mean, **overrides) if overrides else mean


def initialize_mean(threads, mean):
    """The explicitly resolved controls include any changes made in a notebook."""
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
    )


def mean_metadata(mean):
    """Use the same flat, non-object archive fields for all six surveys."""
    values = asdict(cl.accuracy_settings(mean.settings_key))
    values.update(asdict(mean))
    values.pop("cluster_magnification")
    for old, new in (
        ("nonlimber_lmax", "lmax_nonlimber"),
        ("nonlimber_boost", "nonlimber_accuracyboost"),
        ("gg_tolerance", "nonlimber_tolerance_gg"),
        ("gs_tolerance", "nonlimber_tolerance_gs"),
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

    _optical.prepare_covariance calls this before the covariance CAMB
    run. The samples are read as sample points (zmid_convention 1) with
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
    [FILE.npz] (add_debug_argument). Every option is checked before the
    calculation. Then the steps are:
      1. compute(threads), or compute(threads, debug=dictionary) with
         --debug, or the arrays of --from-npz;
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
