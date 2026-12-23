"""Prepare the single active native model and set its OpenMP worker count.

Validate requests before resetting the model. A bad notebook cell should
leave the previous survey, cosmology and thread count available for use.
"""

from math import isfinite
from numbers import Integral, Real

import numpy as np

from . import raw


# The two letters name the fields being correlated. The symbols are
# s = source shear, g = lens galaxies, c = clusters and k = CMB convergence.
# The single n is the count of clusters in a redshift and richness bin.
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
_INT_MAX = 2**31 - 1
_requested_threads: int | None = None


def _thread_count(n_threads):
    """Return a positive count representable by the native signed int.

    Python counts True as the integer one. A Boolean switch would silently
    select one OpenMP worker, so refuse it explicitly.
    """
    if isinstance(n_threads, (bool, np.bool_, np.timedelta64)) or not isinstance(
        n_threads, Integral,
    ):
        raise ValueError(
            f"n_threads={n_threads!r} is not an integer. Supply a positive "
            "OpenMP thread count."
        )
    n_threads = int(n_threads)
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
    """Set the OpenMP workers for subsequent native calculations in this process."""
    global _requested_threads
    requested = _thread_count(n_threads)
    raw.set_omp_threads(requested)
    _requested_threads = requested


def _current_requested_threads():
    """Synchronize the Python thread request with the native setters."""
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

    Arguments:
      n_threads = positive integer, or None to leave the team size unchanged.
      accuracy_boost = global grid multiplier between 1 and 1024.
      integration_accuracy = integer level from -126 to 126. The sign is passed
          to the native integrators, which choose the rule for each probe.
      accuracy = integration_accuracy_<probe> multiplies that probe's node
          count. internal_accuracyboost sets the internal FAST-PT grid fraction
          before global scaling. None preserves the native default.

    Raises:
      TypeError for an unknown setting or ValueError for an invalid size.
    """
    if n_threads is not None:
        n_threads = _thread_count(n_threads)
    accuracy_boost = _positive_factor(accuracy_boost, "accuracy_boost")
    invalid_type = isinstance(
        integration_accuracy, (bool, np.bool_, np.timedelta64),
    )
    if invalid_type or not isinstance(integration_accuracy, Integral):
        raise ValueError(
            f"integration_accuracy={integration_accuracy!r} is not an integer. "
            "Supply a signed quadrature level from -126 to 126."
        )
    integration_accuracy = int(integration_accuracy)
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
            if value is None:
                validated_accuracy[name] = None
                continue
            factor = _positive_factor(value, name)
            # Reuse the native size checks, including FFT padding. A fresh
            # setup has refinement one, regardless of the model being replaced.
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
            raise TypeError(
                f"Unknown accuracy control {name!r}. Use a supported "
                "integration_accuracy_<probe> or internal_accuracyboost name."
            )

    raw.initial_setup()
    if n_threads is not None:
        set_omp_threads(n_threads)
    raw.init_accuracy_boost(
        accuracy_boost=accuracy_boost,
        integration_accuracy=integration_accuracy,
        **validated_accuracy,
    )
