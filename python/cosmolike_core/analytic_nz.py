"""Build a true-redshift distribution for every photometric selection.

A Smail curve gives the parent population. Integrating the measurement
error over a photometric bin gives the chance that a galaxy at true
redshift z enters the bin. Their product gives the selected population.
"""

from numbers import Real

import numpy as np
from scipy.integrate import trapezoid
from scipy.optimize import brentq
from scipy.special import ndtr

from ._state import _positive_factor


def _redshifts(
    values,  # candidate dimensionless redshift vector
    name,  # field name used in validation errors
    minimum,  # minimum number of sample points
):
    """Read an increasing real vector without interpreting True as z = 1."""
    # A mixed list such as [False, 0.5, 1.] loses the Boolean type when
    # NumPy infers a common numeric dtype. Inspect its entries first.
    if isinstance(values, np.ndarray) and values.dtype.kind in "Mm":
        raise ValueError(
            f"{name} has date/time dtype {values.dtype}. Supply dimensionless real "
            "redshifts instead."
        )
    items = np.asarray(values, dtype=object)
    if 1 != items.ndim or items.size < minimum:
        raise ValueError(
            f"{name} has shape {items.shape}. Supply at least {minimum} redshifts "
            "in a single vector."
        )
    for index, value in enumerate(items):
        if isinstance(value, (bool, np.bool_, np.timedelta64)) or not isinstance(
            value, Real,
        ):
            raise ValueError(
                f"{name}[{index}]={value!r} is not a real redshift. "
                "Supply numbers without Boolean switches or strings."
            )
    try:
        z = np.asarray(values, dtype=np.float64)
    except OverflowError as exc:
        raise ValueError(
            f"{name} contains a value outside the float64 range. "
            "Supply finite, representable redshifts."
        ) from exc
    nonfinite_count = np.count_nonzero(~np.isfinite(z))
    if nonfinite_count:
        raise ValueError(
            f"{name} contains {nonfinite_count} nonfinite redshifts. "
            "Replace them with finite values."
        )
    if np.any(0 >= np.diff(z)):
        raise ValueError(
            f"{name} is not strictly increasing. Remove duplicate or "
            "decreasing redshifts and check the ordering."
        )
    return z


def smail_tomographic_nz(
    z_grid,  # true-redshift samples
    z0,  # characteristic redshift of the parent population
    alpha,  # exponent of the high-redshift cutoff
    sigma_z0,  # redshift scatter at z = 0
    bin_edges=None,  # explicit photometric redshift boundaries
    n_equal_bins=None,  # alternatively, divide the expected counts equally
):
    """Return normalized true-redshift distributions selected in photo-z.

    The parent density is proportional to z**2 exp(-(z/z0)**alpha).
    At true redshift z the measured photo-z is Gaussian with mean z and
    standard deviation sigma_z0 * (1 + z).

    Arguments:
      z_grid = increasing nonnegative true redshifts covering the population.
      z0, alpha, sigma_z0 = positive real parameters of the two distributions.
      bin_edges = increasing measured-redshift boundaries, or None.
      n_equal_bins = positive integer in place of bin_edges. Equalize counts
          after scattering, within 0 <= photo-z <= z_grid[-1].

    Returns:
      A C-contiguous float64 array of shape (N_z, N_bin + 1). Column zero
      holds z. Each subsequent column integrates to one on z_grid. Supply
      the surface number density separately. For the native sample setters,
      declare the bin count first. Use zmid_convention=1 for these sample
      points and a uniform grid with the default reader (Akima disabled).

    Raises:
      ValueError for invalid inputs or insufficient sampling of a bin.
    """
    z = _redshifts(
        values=z_grid,
        name="z_grid",
        minimum=3,
    )
    if 0 > z[0]:
        raise ValueError(f"z_grid begins at {z[0]}. Start at a nonnegative redshift.")
    z0 = _positive_factor(z0, "z0")
    alpha = _positive_factor(alpha, "alpha")
    sigma_z0 = _positive_factor(sigma_z0, "sigma_z0")
    if bin_edges is None and n_equal_bins is None:
        raise ValueError(
            "bin_edges and n_equal_bins are both None. Supply one "
            "photometric-bin definition."
        )
    if bin_edges is not None and n_equal_bins is not None:
        raise ValueError(
            "bin_edges and n_equal_bins were both supplied. Choose "
            "one photometric-bin definition."
        )

    parent = z**2 * np.exp(-((z/z0)**alpha))
    area = trapezoid(parent, z)
    if not np.isfinite(area) or 0 >= area:
        raise ValueError(
            f"z_grid gives parent-distribution area {area!r}. "
            "Supply a wider or finer redshift grid with positive finite area."
        )
    parent /= area
    sigma = sigma_z0 * (1 + z)

    def window(
        lo,  # lower photometric redshift
        hi,  # upper photometric redshift
    ):
        """Probability of measuring a photo-z between lo and hi at each true z."""
        left = (lo - z)/sigma
        right = (hi - z)/sigma
        # ndtr gives the cumulative standard normal probability. If both
        # edges are above the mean, reflect them into the lower tail before
        # subtracting. Below or across the mean, use the original edges.
        return np.where(
            0 < left,
            ndtr(-left)-ndtr(-right),
            ndtr(right)-ndtr(left),
        )

    if bin_edges is None:
        if (isinstance(n_equal_bins, (bool, np.bool_, np.timedelta64))
                or not isinstance(n_equal_bins, (int, np.integer))
                or 1 > n_equal_bins):
            raise ValueError(
                f"n_equal_bins={n_equal_bins!r} is not a positive integer. "
                "Supply a positive bin count or use bin_edges."
            )
        last = z[-1]
        selected = trapezoid(parent * window(0.0, last), z)
        edges = [0.0]
        for fraction in np.arange(1, n_equal_bins)/n_equal_bins:
            target = fraction * selected

            def residual(edge):
                """Count below this trial edge minus the requested cumulative count."""
                return trapezoid(parent * window(0.0, edge), z) - target

            # The residual changes sign between the ends of the catalog.
            # brentq narrows this interval until the enclosed root is found.
            edges.append(brentq(
                residual,
                0.0,
                last,
            ))
        edges.append(last)
        bin_edges = edges

    edges = _redshifts(
        values=bin_edges,
        name="bin_edges",
        minimum=2,
    )
    table = np.empty((z.size, edges.size), dtype=np.float64)
    table[:, 0] = z
    for index, (lo, hi) in enumerate(zip(edges[:-1], edges[1:]), start=1):
        # Keep roundoff in a nearly empty tail from giving negative counts.
        values = np.maximum(parent * window(lo, hi), 0.0)
        area = trapezoid(values, z)
        if not np.isfinite(area) or 0 >= area:
            raise ValueError(
                f"Photo-z bin {index-1} has area {area!r}. Widen its "
                "edges or refine z_grid until its density is resolved."
            )
        values /= area
        # The native reader needs two separated points above roughly
        # 1e-8 of the peak to define a nonzero interval for integration.
        if 2 > np.count_nonzero(values > 1e-8*values.max()):
            raise ValueError(
                f"Photo-z bin {index-1} has fewer than two supported "
                "samples. Use a finer redshift grid."
            )
        table[:, index] = values
    return table
