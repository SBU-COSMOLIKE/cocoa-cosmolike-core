"""Prepare the single active native model and set its OpenMP worker count.

Validate requests before resetting the model. A bad notebook cell should
leave the previous survey, cosmology and thread count available for use.

How to read this module:
  initialize       = check every setting, then reset the native model
                     (raw.initial_setup) and install the accuracy settings
                     (raw.init_accuracy_boost).
  set_omp_threads  = change the OpenMP thread count without a reset.
  _current_requested_threads = read the thread request back from the
      native module, for run_camb and get_camb_cosmology.
  _thread_count    = check a thread count against the native signed int.
  _positive_factor = check a finite positive multiplier. analytic_nz.py
                     uses it for its distribution parameters too.

The thread count is a request stored in the native module. Each native
call sets its OpenMP team to the request and restores the caller's
OpenMP settings when it returns (see set_omp_threads).
"""

from math import isfinite
from numbers import Integral, Real

import numpy as np

from . import raw


# The two letters name the fields being correlated. The symbols are
# s = source shear, g = lens galaxies, c = clusters and k = CMB convergence.
# The single n is the count of clusters in a redshift and richness bin.
# These ten names are the per-probe keywords of raw.init_accuracy_boost.
# A frozenset is a set that cannot change after it is built.
_PROBE_FACTORS = frozenset((
    "integration_accuracy_ss",  # shear auto-spectrum
    "integration_accuracy_gs",  # galaxy-shear cross-spectrum
    "integration_accuracy_gg",  # galaxy auto-spectrum
    "integration_accuracy_cg",  # cluster-galaxy cross-spectrum
    "integration_accuracy_cc",  # cluster pairs
    "integration_accuracy_cs",  # cluster-shear cross-spectrum
    "integration_accuracy_n",  # cluster counts
    "integration_accuracy_gk",  # galaxy-CMB cross-spectrum
    "integration_accuracy_ks",  # CMB-shear cross-spectrum
    "integration_accuracy_kk",  # CMB auto-spectrum
))
# The largest 32-bit C int: the native type of thread and node counts.
_INT_MAX = 2**31 - 1
# The last thread request seen from Python, or None without a request.
# _current_requested_threads refreshes it from the native module, which
# setters of raw can change directly.
_requested_threads: int | None = None


def _thread_count(n_threads):
    """Return a positive count representable by the native signed int.

    Python counts True as the integer one. A Boolean switch would silently
    select one OpenMP worker, so refuse it explicitly. NumPy registers
    np.timedelta64 as an integer type, so a time interval is refused too.

    Arguments:
      n_threads = candidate OpenMP thread count.

    Returns:
      The count as a Python int in [1, 2**31 - 1].

    Raises:
      ValueError if the count is not an integer or is out of range.
    """
    if isinstance(n_threads, (bool, np.bool_, np.timedelta64)) or not isinstance(
        n_threads, Integral,
    ):
        raise ValueError(
            f"n_threads={n_threads!r} is not an integer. Supply a positive "
            "OpenMP thread count."
        )
    n_threads = int(n_threads)
    # A chained comparison lo <= x <= hi holds when both bounds hold.
    if not 1 <= n_threads <= _INT_MAX:
        raise ValueError(
            f"n_threads={n_threads} is outside [1, {_INT_MAX}]. "
            "Choose a count representable by the native signed int."
        )
    return n_threads


def _positive_factor(
    value,  # candidate numerical multiplier
    name,   # setting to identify in an error
):
    """Convert a positive real multiplier to the native double precision.

    Reject Boolean switches and nonfinite values before computing any sizes.
    The type test refuses bool and np.timedelta64 for the reasons given in
    _thread_count. float() raises OverflowError for an integer beyond the
    double range.

    Arguments:
      value = candidate multiplier, dimensionless.
      name  = setting printed in an error.

    Returns:
      The multiplier as a finite positive Python float.

    Raises:
      ValueError if the value is not a finite positive real number.
    """
    if isinstance(value, (bool, np.bool_, np.timedelta64)) or not isinstance(
        value, Real,
    ):
        raise ValueError(
            f"{name}={value!r} is not a real multiplier. "
            "Supply a finite positive number."
        )
    try:
        factor = float(value)
    except OverflowError as exc:
        raise ValueError(
            f"{name}={value!r} exceeds the native floating-point range. "
            "Supply a finite positive number."
        ) from exc
    if not isfinite(factor) or 0 >= factor:
        raise ValueError(
            f"{name}={factor!r} is not finite and positive. "
            "Supply a finite positive number."
        )
    return factor


def set_omp_threads(n_threads):
    """Set the OpenMP workers for subsequent native calculations in this process.

    The current model, cosmology and tables stay in place. initialize with
    n_threads also sets the count, but it resets the model first.

    The count is a request stored in the native module, not a change of
    the process-wide OpenMP setting. Each later native call sets its
    OpenMP team to the request, with dynamic adjustment off, and restores
    the previous settings when it returns, also after an error. NumPy,
    CAMB and other libraries keep their own thread settings. The native
    setter also asks OpenBLAS, when it is loaded, to use one thread:
    CosmoLike parallelizes its own loops instead. Cached tables stay valid.

    Arguments:
      n_threads = positive integer thread count.

    Raises:
      ValueError if the count is not an integer in [1, 2**31 - 1].

    Side effects:
      Sets the OpenMP thread count of later native calculations, records
      it in _requested_threads, and limits OpenBLAS to one thread.
    """
    # global lets the function assign the module-level name.
    global _requested_threads
    requested = _thread_count(n_threads)
    raw.set_omp_threads(requested)
    _requested_threads = requested


def _current_requested_threads():
    """Synchronize the Python thread request with the native setters.

    raw.set_omp_threads, raw.threepcf.set_omp_threads and the value read
    from OMP_NUM_THREADS at import change the native request without
    passing through this module. The native value is therefore the
    authority: this function reads it and copies it to _requested_threads.

    Returns:
      The requested count, or None when the native value is zero (no
      request: native calls leave OpenMP as it is).

    Side effects:
      Overwrites _requested_threads.
    """
    global _requested_threads
    requested = raw._requested_omp_threads()
    _requested_threads = requested if 0 < requested else None
    return _requested_threads


def initialize(
    n_threads=None,  # OpenMP workers, or keep the current count
    *,
    accuracy_boost=1.0,  # global sampling factor
    integration_accuracy=0,  # signed quadrature level
    **accuracy,  # optional per-probe factors and internal_accuracyboost
):
    """Start a new native model after checking the requested resolution.

    This clears the active survey, cosmology, nuisance parameters and derived
    tables, including the cluster, CMB, one-loop and three-point bridge state.
    An owning three-point PhysicsModel retains its own tables. Install fresh
    samples and cosmology through raw before evaluating the new model.

    Every check below runs before raw.initial_setup, so a request refused
    here leaves the previous model, cosmology and thread count in place.

    Arguments:
      n_threads            = positive integer, or None to leave the team size
                             unchanged.
      accuracy_boost       = global grid multiplier between 1 and 1024, the
                             range that raw.init_accuracy_boost accepts.
      integration_accuracy = integer quadrature level from -126 to 126. The
                             native quadratures read its absolute value, so
                             -1 and 1 select the same rules. Most rules reach
                             their 8192-node cap at level 7. The galaxy
                             cross-bin pair rule grows by 64 nodes per level
                             and reaches it at 126.
      accuracy             = optional keywords, each checked before use.
                             integration_accuracy_<probe> multiplies the
                             node count of one probe: ss, gs, gg, cg, cc, cs,
                             n, gk, ks or kk (see _PROBE_FACTORS). The factor
                             times 8192, the largest unscaled rule, must fit
                             in a C int. internal_accuracyboost sets the
                             internal FAST-PT grid fraction before global
                             scaling. None preserves the native default.

    Raises:
      TypeError for an unknown setting or ValueError for an invalid size.

    Side effects:
      Resets the native model, sets the thread count when n_threads is
      given, and installs the accuracy settings.
    """
    if n_threads is not None:
        n_threads = _thread_count(n_threads)
    accuracy_boost = _positive_factor(accuracy_boost, "accuracy_boost")
    # Refuse bool and np.timedelta64 for the reasons given in _thread_count.
    invalid_type = isinstance(
        integration_accuracy, (bool, np.bool_, np.timedelta64),
    )
    if invalid_type or not isinstance(integration_accuracy, Integral):
        raise ValueError(
            f"integration_accuracy={integration_accuracy!r} is not an integer. "
            "Supply a signed quadrature level from -126 to 126."
        )
    integration_accuracy = int(integration_accuracy)
    # The bounds of raw.init_accuracy_boost, checked before the reset below.
    if not 1.0 <= accuracy_boost <= 1024.0 or not -126 <= integration_accuracy <= 126:
        raise ValueError(
            f"accuracy_boost={accuracy_boost} or integration_accuracy="
            f"{integration_accuracy} is out of range. Choose accuracy_boost "
            "in [1,1024] and integration_accuracy in [-126,126]."
        )
    validated_accuracy = {}
    for name, value in accuracy.items():
        if name in _PROBE_FACTORS:
            # The largest unscaled rule has 8192 nodes. Even the scaled
            # count must fit in the signed integer passed to C.
            factor = _positive_factor(value, name)
            if factor > _INT_MAX / 8192.0:
                raise ValueError(
                    f"{name}={factor} exceeds {_INT_MAX / 8192.0} per-probe "
                    "factor. Lower it so the 8192-node rule fits the native int."
                )
            validated_accuracy[name] = factor
        elif "internal_accuracyboost" == name:
            # raw.init_accuracy_boost reads None as "keep the native default".
            if value is None:
                validated_accuracy[name] = None
                continue
            factor = _positive_factor(value, name)
            # Reuse the native size checks, including FFT padding. A fresh
            # setup has refinement one, regardless of the model being replaced.
            # The FAST-PT output grid has 1100 + 200 boost nodes, with boost
            # the whole units of accuracy_boost above one. int() truncates
            # toward zero like the C cast in raw.init_accuracy_boost, and the
            # fraction is scaled by accuracy_boost there too.
            if not raw._valid_fpt_grid(
                fraction=factor * accuracy_boost,
                boost=int(accuracy_boost - 1.0),
                refinement=1,
            ):
                raise ValueError(
                    f"Invalid FAST-PT grid for internal_accuracyboost={value} "
                    f"and accuracy_boost={accuracy_boost}. Choose a fraction "
                    "that gives at least three internal nodes and fits the padded FFT."
                )
            validated_accuracy[name] = factor
        else:
            # Python raises TypeError for an unexpected keyword argument too.
            raise TypeError(
                f"Unknown accuracy control {name!r}. Use a supported "
                "integration_accuracy_<probe> or internal_accuracyboost name."
            )

    # Every check has passed. From here on the previous model is replaced.
    raw.initial_setup()
    if n_threads is not None:
        set_omp_threads(n_threads)
    # ** passes each validated entry as a keyword argument.
    raw.init_accuracy_boost(
        accuracy_boost=accuracy_boost,
        integration_accuracy=integration_accuracy,
        **validated_accuracy,
    )
