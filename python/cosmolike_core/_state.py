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
_PROBE_FACTORS = {f"integration_accuracy_{probe}" for probe in (
    "ss", "gs", "gg",  # shear, galaxy-shear, galaxy clustering
    "cg", "cc", "cs", "n",  # cluster-galaxy, cluster pairs, cluster-shear, counts
    "gk", "ks", "kk",  # galaxy-CMB, CMB-shear, CMB auto-spectrum
)}
_INT_MAX = 2**31 - 1


def _thread_count(n_threads):
    """Return a positive count representable by the native signed int.

    Python counts True as the integer one. A Boolean switch would silently
    select one OpenMP worker, so refuse it explicitly.
    """
    if isinstance(n_threads, (bool, np.timedelta64)) or not isinstance(n_threads, Integral):
        raise ValueError("n_threads must be a positive integer")
    n_threads = int(n_threads)
    if not 1 <= n_threads <= _INT_MAX:
        raise ValueError("n_threads must be between 1 and INT_MAX")
    return n_threads


def _positive_factor(value, name):
    """Convert a positive real multiplier to the native double precision.

    Reject Boolean switches and nonfinite values before computing any sizes.
    """
    if isinstance(value, (bool, np.bool_, np.timedelta64)) or not isinstance(value, Real):
        raise ValueError(f"{name}={value!r} is invalid. Use a finite positive number.")
    try:
        factor = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} exceeds the native floating-point range") from exc
    if not isfinite(factor) or factor <= 0:
        raise ValueError(f"{name}={factor} is invalid. Use a finite positive number.")
    return factor


def set_omp_threads(n_threads):
    """Set the OpenMP workers for subsequent native calculations in this process."""
    raw.set_omp_threads(_thread_count(n_threads))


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
    if isinstance(integration_accuracy, (bool, np.timedelta64)) or not isinstance(
        integration_accuracy, Integral,
    ):
        raise ValueError("integration_accuracy must be an integer")
    integration_accuracy = int(integration_accuracy)
    if not 1.0 <= accuracy_boost <= 1024.0 or not -126 <= integration_accuracy <= 126:
        raise ValueError(
            "Require accuracy_boost in [1,1024] and integration_accuracy in [-126,126]"
        )
    for name, value in accuracy.items():
        if name in _PROBE_FACTORS:
            # The largest unscaled rule has 8192 nodes. Even the scaled
            # count must fit in the signed integer passed to C.
            accuracy[name] = _positive_factor(value, name)
            if accuracy[name] > _INT_MAX / 8192.0:
                raise ValueError(f"{name} exceeds the quadrature node limit")
        elif name == "internal_accuracyboost":
            if value is None:
                continue
            accuracy[name] = _positive_factor(value, name)
            # Reuse the native size checks, including FFT padding. A fresh
            # setup has refinement one, regardless of the model being replaced.
            if not raw._valid_fpt_grid(
                fraction=accuracy[name] * accuracy_boost,
                boost=int(accuracy_boost - 1.0),
                refinement=1,
            ):
                raise ValueError(
                    f"Invalid FAST-PT grid for internal_accuracyboost={value} "
                    f"and accuracy_boost={accuracy_boost}. Choose a fraction "
                    "that gives at least three internal nodes and fits the padded FFT."
                )
        else:
            raise TypeError(f"Unknown accuracy control {name!r}")

    raw.initial_setup()
    if n_threads is not None:
        raw.set_omp_threads(n_threads)
    raw.init_accuracy_boost(
        accuracy_boost=accuracy_boost,
        integration_accuracy=integration_accuracy,
        **accuracy,
    )
