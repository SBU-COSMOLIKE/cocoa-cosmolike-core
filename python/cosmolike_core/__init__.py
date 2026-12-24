"""Standalone CosmoLike calculations for Python and notebooks.

The package runs the native CosmoLike kernels of Cocoa without a Cocoa
project, Cobaya or start_cocoa.sh. The user supplies the cosmology, the
redshift samples and the numerical settings. The native code returns
spectra, correlation functions, analytic covariances and three-point
statistics as numpy arrays. It computes theory for one cosmology at a
time. The likelihoods, samplers, survey data and covariance files of an
MCMC analysis stay in the Cocoa projects.

How to read this module:
  raw                = the compiled extension _cosmolike_core. Its setters
                       install the survey, cosmology and nuisance state;
                       its functions compute from that state.
  initialize         = check the requested accuracy, then start a new
                       native model (_state.py).
  set_omp_threads    = change the OpenMP thread count of the current model.
  run_camb           = run CAMB once and return a read-only CambRun.
  run_emulator       = the same CambRun from the EMUL2 neural networks
                       instead of CAMB. It needs the separate
                       cocoa-emulators package and its data files.
  set_cosmology      = install the tables of a CambRun in the native model.
  CambSettings       = CAMB physics and accuracy controls, with defaults.
  TableGrids         = redshift and wavenumber grids of the tables.
  CambRun            = cosmology, the ten native tables and background
                       quantities (dz/dchi, Omega_m(z), sigma8).
  get_camb_cosmology = the same ten tables as a dictionary, for the manual
                       path through raw.set_cosmology.
  get_emulator_cosmology = the ten tables of run_emulator as a dictionary,
                       for the same manual path.
  analytic_nz        = Smail redshift distributions selected in Gaussian
                       photo-z bins (smail_tomographic_nz).
  covariance, fisher = the cosmolike_notebook_utils modules of these names.
  theory             = a subpackage, imported on its own, with the
                       BiHalofit and BACCO bispectrum code.

The short path from a cosmology to the native tables is

    run = run_camb(omegam=0.3156, omegab=0.0492, H0=67.27,
                   ns=0.9645, As_1e9=2.1, mnu=0.0)
    set_cosmology(run)

CambSettings, TableGrids and CambRun come from
cosmolike_notebook_utils.camb_cosmology, the CAMB calculation shared with
the Cocoa notebooks. Its docstrings give every setting, default, unit and
array layout.

The raw extension uses one active, process-global cosmology,
redshift configuration, nuisance model and numerical settings for its
two-point, halo and analytic covariance calculations. Initialize the
state before evaluating these quantities and complete one configuration
before installing another. Separate Python threads must not install
or change the active state while a calculation is running. OpenMP
parallelism inside native kernels is controlled by set_omp_threads.

Threads: set_omp_threads and initialize(n_threads=...) record a request
in the native module. Each native call runs its OpenMP loops with that
many threads and restores the OpenMP settings it found when it returns,
also after an error, so NumPy, CAMB and other libraries keep their own.
At import the request is the first level of OMP_NUM_THREADS, when that
variable holds a valid list of positive counts. Otherwise there is no
request, and native calls leave the OpenMP runtime as it is. run_camb
and get_camb_cosmology apply the request again after CAMB, and
run_emulator and get_emulator_cosmology after the networks.

Caches: a raw setter (init_*, set_*, reset_*) that changes the shared
model or survey and returns without an error marks the cached tables
out of date, as raw.reset_cache does, and the next calculation rebuilds
what it needs. A setter that raises leaves the caches as they were.
The following controls change neither, so they keep the caches:
  - the logging controls raw.set_log_level_info and
    raw.set_log_level_debug;
  - the OpenMP requests set_omp_threads, raw.set_omp_threads and
    raw.threepcf.set_omp_threads;
  - raw.threepcf.init_3pcf_accuracy, which only checks the three-point
    accuracy controls and returns them as a dictionary.
The nuisance parameters belong to the shared model, so a change of one
nuisance parameter rebuilds the cached tables too. The Cocoa
project interfaces refresh only the tables that depend on the changed
input, which keeps the many nuisance steps of an MCMC chain fast.

The three-point PhysicsModel and ProjectionGrid objects in
raw.threepcf own their physical tables and are independent of subsequent
changes to the active cosmology. Build a new model when its physical
inputs change. Reusable transform plans own their FFT scratch.

The worked examples are scripts in python/examples/ of the source
repository. They run from a checkout and are not part of the wheel.
"""

import os
import sys

# The wheel installs cosmolike_notebook_utils beside this package. Its
# camb_cosmology module holds the CAMB calculation shared with the Cocoa
# notebooks. The leading underscores keep its two functions out of the
# public names: the wrappers below restore the thread request after CAMB,
# and get_camb_cosmology below returns a dictionary instead of a tuple.
# _check_camb_version stays reachable as cosmolike_core._check_camb_version.
from cosmolike_notebook_utils import covariance, fisher
from cosmolike_notebook_utils.camb_cosmology import (
    CambRun,
    CambSettings,
    TableGrids,
    _CAMB_TABLE_KEYS,
    _check_camb_version,
    get_camb_cosmology as _get_camb_tables,
    run_camb as _run_camb,
)
from .accuracy import ACCURACY_SETTINGS, AccuracySettings, accuracy_settings, camb_settings


def _load_extension():
    """Import the compiled extension, hiding an invalid OMP_NUM_THREADS.

    Returns:
      The module object of _cosmolike_core.

    Side effects:
      Loads the native libraries. OMP_NUM_THREADS is the same afterwards.
    """
    # OpenBLAS can initialize OpenMP while the dynamic loader resolves the
    # extension, before the C++ module can validate OMP_NUM_THREADS. An
    # overflowing count can terminate Python during that initialization.
    # Each comma-separated token is the count of one nesting level. A token
    # is valid when, without spaces and leading zeros, it is a decimal
    # number of at most 10 digits and at most 2**31 - 1. "0", an empty token
    # and any other text are invalid: the variable is then removed for the
    # import only, so the native module reads no request, and the finally
    # block puts the original text back.
    setting = os.environ.get("OMP_NUM_THREADS")
    if setting is not None:
        for token in setting.split(","):
            digits = token.strip().lstrip("0")
            if (not digits.isascii() or not digits.isdecimal()
                    or 10 < len(digits) or 2**31 - 1 < int(digits)):
                del os.environ["OMP_NUM_THREADS"]
                try:
                    from . import _cosmolike_core
                    return _cosmolike_core
                finally:
                    os.environ["OMP_NUM_THREADS"] = setting
    from . import _cosmolike_core
    return _cosmolike_core


# _state reads raw when it is imported.
raw = _load_extension()
from . import analytic_nz
from ._state import _current_requested_threads, initialize, set_omp_threads

# Python checks sys.modules before loading a module. These two entries
# make "import cosmolike_core.covariance" (and .fisher) return the module
# objects of cosmolike_notebook_utils, with no second copy. Only these two
# names are registered: a nested module imported through them, such as
# cosmolike_core.covariance.kernels, loads as a separate copy. Import a
# nested module from cosmolike_notebook_utils instead.
sys.modules[f"{__name__}.covariance"] = covariance
sys.modules[f"{__name__}.fisher"] = fisher

__all__ = [
    "raw",
    "covariance",
    "fisher",
    "analytic_nz",
    "initialize",
    "set_omp_threads",
    "get_camb_cosmology",
    "run_camb",
    "run_emulator",
    "get_emulator_cosmology",
    "set_cosmology",
    "CambRun",
    "CambSettings",
    "AccuracySettings",
    "ACCURACY_SETTINGS",
    "accuracy_settings",
    "camb_settings",
    "TableGrids",
]


def _named_camb_settings(settings):
    """Resolve a named setting while retaining CAMB's ordinary default path."""
    if isinstance(settings, str):
        return camb_settings(settings)
    if settings is None or isinstance(settings, CambSettings):
        return settings
    raise TypeError(
        f"settings={settings!r}. Supply None, a CambSettings instance, "
        f"or one of {tuple(ACCURACY_SETTINGS)}."
    )


def _call_camb(
    function,  # shared CAMB calculation
    **options,  # settings and cosmology
):
    """Restore the selected native team size even when CAMB raises.

    CAMB runs its own OpenMP code in this process. When a thread request
    exists, set_omp_threads applies it again after CAMB returns or raises:
    the native module keeps the same count and again limits OpenBLAS to
    one thread (_state.set_omp_threads).

    Arguments:
      function = run_camb or get_camb_cosmology of
                 cosmolike_notebook_utils.camb_cosmology.
      options  = their keyword arguments, passed on unchanged.

    Returns:
      What function returns.
    """
    # Read the authoritative target, including calls made through raw since
    # initialize or set_omp_threads. A zero target means no explicit request.
    requested = _current_requested_threads()
    try:
        return function(**options)
    finally:
        if requested is not None:
            set_omp_threads(requested)


def get_camb_cosmology(
    omegam,  # present matter density fraction
    omegab,  # present baryon density fraction
    H0,  # Hubble constant in km/s/Mpc
    ns,  # scalar spectral index
    As_1e9,  # primordial amplitude times 10^9
    w=-1.0,
    w0pwa=None,
    mnu=0.06,
    *,
    wa=None,
    settings=None,
    grids=None,
    accuracy_record=None,
    boost=None,
    boost_k_min=None,
    boost_k_max=None,
    boost_z_max=None,
    **overrides,
):
    """Return writable native table arrays and the neutrino density in a dictionary.

    This is the manual path. Pass the dictionary, with the cosmology, to
    raw.set_cosmology(omegam=..., omegab=..., H0=..., **tables). The two
    asterisks match each key to a named native argument. run_camb and
    set_cosmology do the same in two calls and keep the arrays read-only.

    The function of the same name in cosmolike_notebook_utils.camb_cosmology
    computes the tables and returns a tuple in the order of
    _CAMB_TABLE_KEYS. This wrapper names each entry after its keyword in
    raw.set_cosmology and restores the thread request (_call_camb).

    Arguments:
      omegam          = present total matter density fraction Omega_m
                        (cold dark matter, baryons and massive neutrinos).
      omegab          = present baryon density fraction Omega_b.
      H0              = Hubble constant in km/s/Mpc.
      ns              = scalar spectral index.
      As_1e9          = 10^9 times the primordial scalar amplitude A_s
                        (about 2.1).
      w               = w0, the dark energy equation of state today, in the
                        CPL model w(a) = w + wa (1 - a).
      w0pwa           = the sum w + wa, the equation of state at a = 0, or
                        None to derive it from w and wa.
      mnu             = summed neutrino mass in eV, carried by one massive
                        state.
      wa              = keyword-only CPL slope, or None. Giving neither wa
                        nor w0pwa selects constant w. Giving both requires
                        w0pwa = w + wa within 1e-12.

      settings        = CambSettings, a named accuracy setting, or None for
                        the ordinary CambSettings defaults.
      grids           = TableGrids, or None for its defaults.
      overrides       = any CambSettings or TableGrids field by name, such
                        as AccuracyBoost=1.3. It replaces that field.
      boost, boost_k_min, boost_k_max, boost_z_max = optional user boost of
          the nonlinear power and its bounds, as in run_camb.
      accuracy_record = optional empty dict, filled with the settings CAMB
                        applied.

    Returns:
      A dictionary of one-dimensional float64 arrays and one float:
        log10k_2D     [nk]    = log10 of k in h/Mpc, uniformly spaced.
        z_2D          [nz]    = redshifts of the power spectra.
        lnP_linear    [nk*nz] = natural log of the linear total-matter power
                                in (Mpc/h)^3. Redshift varies fastest:
                                reshape((nk, nz)) gives [k, z].
        lnP_nonlinear [nk*nz] = the same for the nonlinear power.
        G             [ng]    = growth table G(z) = D_*(z) (1 + z).
        z_G           [ng]    = redshifts of G, at most z_2D[-1].
        z_1D          [nd]    = redshifts of the distances.
        chi           [nd]    = comoving distances in Mpc/h.
        omegan2               = float Omega_nu h^2 of the massive neutrinos.
        lnP_linear_cb [nk*nz] = natural log of the linear power of cold dark
                                matter plus baryons, laid out as lnP_linear.
      D_*(z) = sqrt(P_lin(k_*, z)/P_lin(k_*, 0)) is read at the sub-horizon
      scale k_* = growth_k (0.05/Mpc by default). G is divided by its value
      at z_2D[-1]. The native code divides by G at z = 0, so D(0) = 1 for
      any such constant. Halo calculations need omegan2 and lnP_linear_cb.

    Raises:
      ValueError for invalid inputs, TypeError for an unknown setting or a
      settings object of the wrong class, ModuleNotFoundError without the
      camb extra, and RuntimeError for an unsupported CAMB version.
    """
    values = _call_camb(
        _get_camb_tables,
        omegam=omegam,
        omegab=omegab,
        H0=H0,
        ns=ns,
        As_1e9=As_1e9,
        w=w,
        w0pwa=w0pwa,
        mnu=mnu,
        wa=wa,
        settings=_named_camb_settings(settings),
        grids=grids,
        accuracy_record=accuracy_record,
        boost=boost,
        boost_k_min=boost_k_min,
        boost_k_max=boost_k_max,
        boost_z_max=boost_z_max,
        **overrides,
    )
    return dict(zip(_CAMB_TABLE_KEYS, values, strict=True))


def run_camb(
    omegam,  # present matter density fraction
    omegab,  # present baryon density fraction
    H0,  # Hubble constant in km/s/Mpc
    ns,  # scalar spectral index
    As_1e9,  # primordial amplitude times 10^9
    w=-1.0,
    w0pwa=None,
    mnu=0.06,
    *,
    wa=None,
    settings=None,
    grids=None,
    accuracy_record=None,
    boost=None,
    boost_k_min=None,
    boost_k_max=None,
    boost_z_max=None,
    _include_unlogged_power=False,
    **overrides,
):
    """Return a CambRun containing power, distance, growth and background tables.

    run_camb and set_cosmology form the short path from a cosmology to the
    native tables (see the module docstring). The calculation is run_camb
    of cosmolike_notebook_utils.camb_cosmology. Its docstring and those of
    CambSettings, TableGrids and CambRun give every setting, default, unit
    and array layout. This wrapper restores the thread request after CAMB
    (_call_camb).

    Arguments:
      omegam, omegab, H0, ns, As_1e9, w, w0pwa, mnu, wa = the cosmology, as
          in get_camb_cosmology.
      settings, grids, overrides, accuracy_record = the numerical controls,
          as in get_camb_cosmology.

      boost           = optional callable boost(k, z) that returns the ratio
                        P_nonlinear/P_linear. It receives read-only float64
                        arrays k [nk] in h/Mpc and z [nz], the selected table
                        nodes, and returns finite positive values of shape
                        (nk, nz). It needs non_linear_emul = 2.
      boost_k_min, boost_k_max = inclusive k range in h/Mpc where the boost
          replaces the CAMB nonlinear power (default: 0 and inf).
      boost_z_max     = inclusive largest redshift of that region
                        (default: inf). Outside the region the CAMB
                        nonlinear power stays.

      _include_unlogged_power = private switch for the DES three-point
          example: also keep P and D without logarithms.

    Returns:
      A read-only CambRun: omegam, omegab, H0, tables (the ten entries of
      get_camb_cosmology), dz_dchi and omega_m_z on z_1D, and sigma8.

    Raises:
      The errors of get_camb_cosmology.

    Side effects:
      A UserWarning when the boosted power leaves a step above a fraction
      1e-6 at an edge of the boost region.
    """
    return _call_camb(
        _run_camb,
        omegam=omegam,
        omegab=omegab,
        H0=H0,
        ns=ns,
        As_1e9=As_1e9,
        w=w,
        w0pwa=w0pwa,
        mnu=mnu,
        wa=wa,
        settings=_named_camb_settings(settings),
        grids=grids,
        accuracy_record=accuracy_record,
        boost=boost,
        boost_k_min=boost_k_min,
        boost_k_max=boost_k_max,
        boost_z_max=boost_z_max,
        _include_unlogged_power=_include_unlogged_power,
        **overrides,
    )


def run_emulator(
    omegam, omegab, H0, ns, As_1e9, w=-1.0, w0pwa=None, mnu=0.06,
    *, wa=None, settings=None, grids=None, data_dir=None, **overrides,
):
    """Compute the ten EMUL2 tables and background values for set_cosmology."""
    from cosmolike_notebook_utils.emulator_cosmology import run_emulator as compute

    return _call_camb(
        compute, omegam=omegam, omegab=omegab, H0=H0, ns=ns, As_1e9=As_1e9,
        w=w, w0pwa=w0pwa, mnu=mnu, wa=wa, settings=_named_camb_settings(settings),
        grids=grids, data_dir=data_dir, **overrides,
    )


def get_emulator_cosmology(
    omegam, omegab, H0, ns, As_1e9, w=-1.0, w0pwa=None, mnu=0.06,
    *, wa=None, settings=None, grids=None, data_dir=None, **overrides,
):
    """Return a dictionary of EMUL2 tables for the native cosmology setter."""
    run = run_emulator(
        omegam, omegab, H0, ns, As_1e9, w, w0pwa, mnu, wa=wa, settings=settings,
        grids=grids, data_dir=data_dir, **overrides,
    )
    return dict(run.tables)


def set_cosmology(run):
    """Install the cosmology and tables from one CambRun in the native state.

    The call passes omegam, omegab, H0 and the ten tables of the run to
    raw.set_cosmology, with allow_narrow_k_range=True when the run used a
    narrow k grid (TableGrids). raw.set_cosmology checks the tables before
    it replaces the previous cosmology, so a refused run leaves that
    cosmology in place.

    A successful raw.set_cosmology already marks the cached tables out of
    date; reset_cache repeats that. The next calculation rebuilds the
    tables it needs.

    Arguments:
      run = CambRun from run_camb.

    Raises:
      TypeError if run is not a CambRun: use raw.set_cosmology for tables
      made another way. ValueError from raw.set_cosmology for tables it
      refuses.

    Side effects:
      Replaces the native cosmology, power, growth and distance tables, and
      marks the cached tables out of date.
    """
    if not isinstance(run, CambRun):
        raise TypeError(
            f"set_cosmology received {type(run).__name__}. Require a CambRun. "
            "Create it with run_camb or use raw.set_cosmology for manual tables."
        )
    # dict() makes a plain, changeable copy of the read-only mapping, so the
    # flag can be added. ** below passes each entry as a keyword argument.
    options = dict(run.tables)
    if run.allow_narrow_k_range:
        options["allow_narrow_k_range"] = True
    raw.set_cosmology(
        omegam=run.omegam,
        omegab=run.omegab,
        H0=run.H0,
        **options,
    )
    raw.reset_cache()
