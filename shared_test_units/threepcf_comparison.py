"""Joint-covariance checks for two aperture-transform routes.

The caller supplies vectors in the same row order and the covariance after
the survey's row selection. This module does not prepare theory inputs.
"""

import numpy as np


def compare_routes(table, fft, covariance, map_rows, kept_rows=None, limit=1.0e-12):
    """Score the complete retained difference and report all Map3 rows.

    ``map_rows`` indexes the full theory vector. ``kept_rows`` selects its
    retained rows in covariance order. Masked Map3 rows remain in the
    relative-difference report but never enter the chi-square score.
    The threshold tests agreement between algebraically equivalent transforms.
    """
    table = np.asarray(table, dtype=np.float64)
    fft = np.asarray(fft, dtype=np.float64)
    covariance = np.asarray(covariance, dtype=np.float64)
    map_rows = np.asarray(map_rows, dtype=np.intp)
    if kept_rows is None:
        kept_rows = np.arange(table.size)
    kept_rows = np.asarray(kept_rows, dtype=np.intp)
    if table.ndim != 1 or fft.shape != table.shape:
        raise ValueError("Both predictions must be matching one-dimensional vectors.")
    if covariance.shape != (kept_rows.size, kept_rows.size):
        raise ValueError("The covariance must match the prediction row order.")
    if not np.isfinite(table).all() or not np.isfinite(fft).all():
        raise ValueError("Both predictions must be finite.")
    xi_rows = np.ones(table.size, dtype=bool)
    xi_rows[map_rows] = False
    np.testing.assert_array_equal(
        table[xi_rows].view(np.uint64), fft[xi_rows].view(np.uint64),
        err_msg="The xi rows changed between aperture methods.",
    )
    difference = table - fft
    scale = np.sqrt(np.diag(covariance))
    if not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("The covariance needs finite positive diagonal entries.")
    whitened = difference[kept_rows] / scale
    correlation = covariance / np.outer(scale, scale)
    factor = np.linalg.cholesky(correlation)
    solved = np.linalg.solve(factor, whitened)
    delta_chi2 = float(solved @ solved)
    relative = np.abs(difference[map_rows]) / np.maximum(
        np.abs(fft[map_rows]), np.finfo(np.float64).tiny,
    )
    largest_relative = float(np.max(relative, initial=0.0))
    if not delta_chi2 < limit:
        raise AssertionError(
            f"table versus fft delta chi2 = {delta_chi2:.17g} >= {limit:.17g}"
        )
    return delta_chi2, largest_relative
