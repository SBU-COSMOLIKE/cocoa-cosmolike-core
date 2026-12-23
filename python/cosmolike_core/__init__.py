"""Standalone CosmoLike calculations for Python and notebooks.

The package runs the native CosmoLike kernels of Cocoa without a Cocoa
project, Cobaya or start_cocoa.sh. The user supplies the cosmology, the
redshift samples and the numerical settings. The native code returns
spectra, correlation functions, analytic covariances and three-point
statistics as numpy arrays.

The raw extension uses one active, process-global cosmology,
redshift configuration, nuisance model and numerical settings for its
two-point, halo and analytic covariance calculations. Initialize the
state before evaluating these quantities and complete one configuration
before installing another. Separate Python threads must not install
or change the active state while a calculation is running. OpenMP
parallelism inside native kernels is controlled by set_omp_threads.

The three-point PhysicsModel and ProjectionGrid objects in
raw.threepcf own their physical tables and are independent of subsequent
changes to the active cosmology. Build a new model when its physical
inputs change. Reusable transform plans own their FFT scratch.

The worked examples are scripts in python/examples/ of the source
repository. They run from a checkout and are not part of the wheel.
"""

import os
import sys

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


def _load_extension():
    # OpenBLAS can initialize OpenMP while the dynamic loader resolves the
    # extension, before the C++ module can validate OMP_NUM_THREADS. An
    # overflowing count can terminate Python during that initialization.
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
    "set_cosmology",
    "CambRun",
    "CambSettings",
    "TableGrids",
]


def _call_camb(
    function,  # shared CAMB calculation
    **options,  # settings and cosmology
):
    """Restore the selected native team size even when CAMB raises."""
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
    """Return writable native table arrays and the neutrino density in a dictionary."""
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
        settings=settings,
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
    """Return a CambRun containing power, distance, growth and background tables."""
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
        settings=settings,
        grids=grids,
        accuracy_record=accuracy_record,
        boost=boost,
        boost_k_min=boost_k_min,
        boost_k_max=boost_k_max,
        boost_z_max=boost_z_max,
        _include_unlogged_power=_include_unlogged_power,
        **overrides,
    )


def set_cosmology(run):
    """Install the cosmology and tables from one CambRun in the native state."""
    if not isinstance(run, CambRun):
        raise TypeError(
            f"set_cosmology received {type(run).__name__}. Require a CambRun. "
            "Create it with run_camb or use raw.set_cosmology for manual tables."
        )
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
