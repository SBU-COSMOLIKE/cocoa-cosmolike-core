"""Prepare the single active native model and set its OpenMP worker count.

Validate requests before resetting the model. A bad notebook cell should
leave the previous survey, cosmology and thread count available for use.

How to read this module:
  initialize       = check every setting, then reset the native model
                     (raw.initial_setup) and install the accuracy settings
                     and projection limits.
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
# A single angular integral can span several radial panels. The largest
# grid must fit an int after summing the nodes of all its panels.
_PROBE_PANELS = {
    "integration_accuracy_ss": 1,  # shear auto-spectrum
    "integration_accuracy_gs": 2,  # galaxy-shear cross-spectrum
    "integration_accuracy_gg": 4,  # galaxy auto-spectrum
    "integration_accuracy_cg": 2,  # cluster-galaxy cross-spectrum
    "integration_accuracy_cc": 2,  # cluster pairs
    "integration_accuracy_cs": 2,  # cluster-shear cross-spectrum
    "integration_accuracy_n": 1,  # cluster counts
    "integration_accuracy_gk": 2,  # galaxy-CMB cross-spectrum
    "integration_accuracy_ks": 1,  # CMB-shear cross-spectrum
    "integration_accuracy_kk": 1,  # CMB auto-spectrum
}
_PROBE_FACTORS = frozenset(_PROBE_PANELS)
# The largest 32-bit C int: the native type of thread and node counts.
_INT_MAX = 2**31 - 1
_UNSET = object()
_NATIVE_FIELDS = frozenset((
    "internal_accuracyboost", "lmax", "lmax_nonlimber",
    "nonlimber_accuracyboost", "nonlimber_zmax",
    "nonlimber_tolerance_gg", "nonlimber_tolerance_gs",
    "nonlimber_tolerance_ss", "adopt_limber_ss",
    "fastpt_refinement",
)) | _PROBE_FACTORS
_ACCURACY_KWARGS = frozenset((
    "accuracy_boost", "integration_accuracy", "internal_accuracyboost",
)) | _PROBE_FACTORS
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


def _integer_setting(value, name, minimum, maximum):
    if isinstance(value, (bool, np.bool_, np.timedelta64)) or not isinstance(
        value, Integral,
    ):
        raise ValueError(f"{name}={value!r} must be an integer in [{minimum}, {maximum}].")
    result = int(value)
    if not minimum <= result <= maximum:
        raise ValueError(f"{name}={result} must be in [{minimum}, {maximum}].")
    return result


def _nonnegative_factor(value, name):
    if isinstance(value, (bool, np.bool_, np.timedelta64)) or not isinstance(
        value, Real,
    ):
        raise ValueError(f"{name}={value!r} must be finite and nonnegative.")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name}={value!r} must be finite and nonnegative.") from exc
    if not isfinite(result) or result < 0.0:
        raise ValueError(f"{name}={result!r} must be finite and nonnegative.")
    return result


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
    settings="mcmc",
    accuracy_boost=_UNSET,
    integration_accuracy=_UNSET,
    **accuracy,
):
    """Start a new native model after checking the requested resolution.

    This clears the active survey, cosmology, nuisance parameters and derived
    tables, including the cluster, CMB, one-loop and three-point bridge state.
    An owning three-point PhysicsModel retains its own tables. Install fresh
    samples and cosmology through raw before evaluating the new model.

    Every check below runs before raw.initial_setup, so a request refused
    here leaves the previous model, cosmology and thread count in place.

    ``settings`` selects the Roman real-space ``mcmc``, ``post`` or ``fisher``
    native controls. Every native control can be overridden by keyword,
    including per-probe quadrature factors for clusters and CMB. The preset
    does not select CAMB settings; pass those to run_camb explicitly.

    The global boost lies in [1, 1024] and the signed quadrature level in
    [-126, 126]. Per-probe factors must keep the largest 8192-node rule in
    a native signed int. ``internal_accuracyboost=None`` retains the native
    FAST-PT fraction of a fresh setup. The multipole cap, non-Limber grid,
    tolerances and FAST-PT refinement are checked against the native guards.

    ``n_threads`` is a positive integer or None to retain the current count.
    Unknown controls raise TypeError. Invalid values raise ValueError.
    """
    from .accuracy import accuracy_settings

    preset = accuracy_settings(settings)
    if n_threads is not None:
        n_threads = _thread_count(n_threads)
    unknown = accuracy.keys() - _NATIVE_FIELDS
    if unknown:
        raise TypeError(f"Unknown accuracy control {sorted(unknown)[0]!r}.")
    if accuracy_boost is not _UNSET:
        accuracy["accuracy_boost"] = accuracy_boost
    if integration_accuracy is not _UNSET:
        accuracy["integration_accuracy"] = integration_accuracy
    native = {name: getattr(preset, name) for name in (
        "accuracy_boost", "integration_accuracy", "internal_accuracyboost",
        "lmax", "lmax_nonlimber", "nonlimber_accuracyboost", "nonlimber_zmax",
        "nonlimber_tolerance_gg", "nonlimber_tolerance_gs",
        "nonlimber_tolerance_ss", "adopt_limber_ss", "fastpt_refinement",
        "integration_accuracy_ss", "integration_accuracy_gs", "integration_accuracy_gg",
    )}
    native.update({name: 1.0 for name in _PROBE_FACTORS - native.keys()})
    native.update(accuracy)

    native["accuracy_boost"] = _positive_factor(native["accuracy_boost"], "accuracy_boost")
    if not 1.0 <= native["accuracy_boost"] <= 1024.0:
        raise ValueError("accuracy_boost must be in [1, 1024].")
    native["integration_accuracy"] = _integer_setting(
        native["integration_accuracy"], "integration_accuracy", -126, 126,
    )
    for name, panels in _PROBE_PANELS.items():
        factor = _positive_factor(value=native[name], name=name)
        limit = (_INT_MAX // panels) / 8192.0
        if limit < factor:
            raise ValueError(f"{name} exceeds the native quadrature node limit.")
        native[name] = factor
    internal = native["internal_accuracyboost"]
    if internal is not None:
        internal = _positive_factor(internal, "internal_accuracyboost")
        native["internal_accuracyboost"] = internal

    native["lmax"] = _integer_setting(native["lmax"], "lmax", 32, _INT_MAX - 1)
    native["lmax_nonlimber"] = _integer_setting(
        native["lmax_nonlimber"], "lmax_nonlimber", 32, native["lmax"],
    )
    native["nonlimber_accuracyboost"] = _positive_factor(
        native["nonlimber_accuracyboost"], "nonlimber_accuracyboost",
    )
    radial_factor = native["nonlimber_accuracyboost"] * native["accuracy_boost"]
    if not 32.0 / 512.0 <= radial_factor <= 1024.0:
        raise ValueError("nonlimber_accuracyboost * accuracy_boost gives an invalid grid size.")
    native["nonlimber_zmax"] = _positive_factor(native["nonlimber_zmax"], "nonlimber_zmax")
    if not 4.0 <= native["nonlimber_zmax"] <= 40.0:
        raise ValueError("nonlimber_zmax must be in [4, 40].")
    for name in ("nonlimber_tolerance_gg", "nonlimber_tolerance_gs",
                 "nonlimber_tolerance_ss"):
        native[name] = _nonnegative_factor(native[name], name)
    native["adopt_limber_ss"] = _integer_setting(
        native["adopt_limber_ss"], "adopt_limber_ss", 0, 1,
    )
    native["fastpt_refinement"] = _integer_setting(
        native["fastpt_refinement"], "fastpt_refinement", 1, 16,
    )
    fraction = (0.5 if internal is None else internal) * native["accuracy_boost"]
    # The global boost installs the unrefined grid first. Validate that
    # intermediate state too, before clearing the caller's active model.
    for refinement in {1, native["fastpt_refinement"]}:
        if not raw._valid_fpt_grid(
            fraction=fraction,
            boost=int(native["accuracy_boost"] - 1.0),
            refinement=refinement,
        ):
            raise ValueError(
                f"Invalid FAST-PT grid at refinement {refinement}. "
                "Check the global boost and internal fraction."
            )

    raw.initial_setup()
    raw.init_adopt_limber_ss(native["adopt_limber_ss"])
    raw.init_accuracy_boost(
        **{name: native[name] for name in _ACCURACY_KWARGS},
    )
    # A fresh setup has a cap of 150; lower it first for a smaller lmax.
    if native["lmax"] < 150:
        raw.init_lmax_nonlimber(native["lmax_nonlimber"])
    raw.init_ntable_lmax(native["lmax"])
    raw.init_lmax_nonlimber(native["lmax_nonlimber"])
    raw.init_nonlimber_accuracy_boost(native["nonlimber_accuracyboost"])
    raw.init_nonlimber_zmax(native["nonlimber_zmax"])
    raw.init_nonlimber_tolerance(
        native["nonlimber_tolerance_gg"], native["nonlimber_tolerance_gs"],
    )
    raw.init_nonlimber_tolerance_ss(native["nonlimber_tolerance_ss"])
    raw.init_fastpt_refinement(native["fastpt_refinement"])
    if n_threads is not None:
        set_omp_threads(n_threads)
