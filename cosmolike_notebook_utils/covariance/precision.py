"""Correct an analytic joint precision using independent simulation vectors.

The precision-matrix expansion of Friedrich and Eifler (2018),
arXiv:1703.07786, expands around an analytic covariance M. Only M needs
inversion; the sample covariance can be singular. The second-order
Wishart expression subtracts the bias caused by multiplying a noisy
sample covariance by itself. Its expectation is the truncated expansion,
not the exact inverse of the unknown true covariance.

This module uses the entire joint sample covariance. Subtracting a
two-point block and treating the remainder as Wishart is not valid: a
matrix with zero variance and nonzero cross-covariance is not a covariance.
Correlated sky patches are not independent samples. The caller must
establish the independent realization count before using this estimator.

Inversion and zero modes are separate requirements. M is factored by
Cholesky, M = L L^T, so it must be positive definite. A sample covariance
is never inverted. From N realizations it has rank at most N - 1, so it
has zero modes (eigenvalue 0) when N - 1 is below the data size; it needs
only to be positive semidefinite.

Each sample covariance, and the modeled B_m of the component expansion,
is tested before whitening. Every variance is divided out (the
correlation matrix, an invertible change of units that keeps the sign of
every mode). A mode below -n eps lambda_max then fails: n is the size of
the tested matrix after rows of zero variance are removed, eps the
double-precision machine epsilon (about 2.2e-16) and lambda_max the
largest correlation eigenvalue. A zero variance is allowed only when its
whole row and column are zero. The known part A = M - B_m may vanish, so
it is scaled by the variances of M instead, with lambda_max taken from
the correlation matrix of M.

The last two functions check a covariance in a notebook without changing
it: covariance_modes reports the eigenvalues of the matrix and of its
correlation matrix, and compare_covariances measures the variance change
in every direction relative to a reference matrix.

How to read this module
-----------------------

Read the expansion first, then the two notebook checks.

  1. Precision expansion
       whiten_covariance             L^-1 C L^-T with two triangular solves
       precision_expansion           first- or second-order joint precision
       split_precision_expansion     the same from independent sample groups
       component_precision_expansion Eq. 12 applied to a simulated covariance
       _restore_precision            back to the measurement units
       _check_positive_semidefinite  refuse a negative sample mode, allow zero
       _check_known_component        the same for A = M - B_m, in M units
       _scaled_eigenvalues           eigenvalues after dividing out variances
  2. Notebook checks of a covariance
       covariance_modes              covariance and correlation eigenvalues
       compare_covariances           variance change in every direction
       _symmetric_matrix             validate and symmetrize the input
"""

import numpy as np
from scipy.linalg import eigh, solve_triangular

from ..fisher import symmetric_matrix


def whiten_covariance(
    covariance,  # finite symmetric [ndata,ndata] covariance
    factor,  # lower Cholesky factor of the analytic covariance
):
    """Apply L^-1 C L^-T using two triangular solves.

    Arguments:
      covariance = finite symmetric [ndata,ndata] covariance.
      factor     = lower Cholesky factor of the analytic covariance.

    Returns:
      dimensionless symmetric covariance in analytic-whitened coordinates.

    Raises:
      ValueError for different shapes, an asymmetric covariance, or an
      invalid lower-triangular factor.
    """
    covariance = symmetric_matrix(covariance, name="Whitened input covariance")
    factor = np.asarray(factor, dtype=float)
    if (2 != factor.ndim or factor.shape != covariance.shape
            or not np.all(np.isfinite(factor))
            or np.any(0.0 >= np.diag(factor))
            or not np.allclose(factor, np.tril(factor), rtol=0.0, atol=0.0)):
        raise ValueError(
            f"factor has shape {factor.shape}; expected a finite lower "
            f"triangular {covariance.shape} Cholesky factor with positive "
            "diagonal: recompute it from the analytic covariance",
        )
    left = solve_triangular(
        factor,
        covariance,
        lower=True,
    )
    result = solve_triangular(
        factor,
        left.T,
        lower=True,
    ).T
    return 0.5 * (result + result.T)


def _restore_precision(
    whitened,  # symmetric precision in the coordinates L^-1 d
    factor,  # lower Cholesky factor of analytic covariance M=L L^T
):
    """Map a dimensionless precision back to the original measurement units.

    Arguments:
      whitened = symmetric precision in the coordinates L^-1 d.
      factor   = lower Cholesky factor of analytic covariance M=L L^T.

    Returns:
      L^-T whitened L^-1; no eigenvalue repair is performed.
    """
    left = solve_triangular(
        factor.T,
        whitened,
        lower=False,
    )
    result = solve_triangular(
        factor.T,
        left.T,
        lower=False,
    ).T
    return 0.5 * (result + result.T)


def _scaled_eigenvalues(
    matrix,   # covariance or difference of covariance components
    inv_std,  # inverse rms of the quantities used to set the scale
    message,  # diagnostic naming the component
):
    """Scale each axis separately to keep small and large variances comparable.

    The scaled matrix is D matrix D with D = diag(inv_std), a congruence:
    it keeps the number of positive, zero and negative modes. Each axis is
    multiplied in turn, so the product of two very small or very large
    variances is never formed.

    Arguments:
      matrix  = symmetric [n,n] matrix in measurement units.
      inv_std = float [n] inverse standard deviations that set the scale.
      message = ValueError text for a scaled entry that is not finite.

    Returns:
      Ascending eigenvalues [n] of the symmetrized scaled matrix.

    Raises:
      ValueError(message) when a scaled entry overflows or is not finite.
    """
    with np.errstate(over="ignore", invalid="ignore"):
        scaled = (matrix * inv_std[:, None]) * inv_std[None, :]
    if not np.isfinite(scaled).all():
        raise ValueError(message)
    # The products can round differently on the two sides of the diagonal.
    symmetric = 0.5 * scaled + 0.5 * scaled.T
    return np.linalg.eigvalsh(symmetric)


def _check_positive_semidefinite(
    matrix,   # unwhitened covariance, possibly of lower rank than the model
    message,  # diagnostic naming the component
):
    """Allow zero modes in a sample covariance before applying the model inverse.

    A sample covariance is never inverted, so it may be singular; it must
    only be positive semidefinite. The test runs in correlation units: a
    mode below -n eps lambda_max fails, with n the size of the tested
    block, eps the machine epsilon and lambda_max its largest eigenvalue.

    Arguments:
      matrix  = symmetric [n,n] covariance in measurement units, possibly
                of lower rank than the model.
      message = ValueError text naming the component.

    Returns:
      None.

    Raises:
      ValueError(message) for a negative variance, a nonzero entry in the
      row or column of a zero variance (Cauchy-Schwarz then forces a
      negative mode), an overflowing scaled entry, or a mode below the
      tolerance. A zero matrix passes.
    """
    diagonal = np.diag(matrix)
    if np.any(0.0 > diagonal):
        raise ValueError(message)
    zero = 0.0 == diagonal
    if np.any(zero):
        # Cauchy-Schwarz forces every entry in a zero-variance row to vanish.
        if np.any(0.0 != matrix[zero, :]) or np.any(0.0 != matrix[:, zero]):
            raise ValueError(message)
        if np.all(zero):
            return
        matrix = matrix[np.ix_(~zero, ~zero)]
        diagonal = diagonal[~zero]
    modes = _scaled_eigenvalues(
        matrix=matrix,
        inv_std=1.0 / np.sqrt(diagonal),
        message=message,
    )
    tolerance = len(modes) * np.finfo(np.float64).eps * modes[-1]
    if -tolerance > modes[0]:
        raise ValueError(message)


def _check_known_component(
    model,     # positive definite M = A + B_m
    baseline,  # modeled component B_m
):
    """Require the known component A = M - B_m to be positive semidefinite.

    A can be exactly zero (B_m = M), so it is not divided by its own
    variances. Both M and A are scaled by the standard deviations of M,
    and the tolerance n eps lambda_max uses the largest eigenvalue of the
    correlation matrix of M, not of A.

    Arguments:
      model    = positive definite [n,n] model covariance M.
      baseline = modeled component B_m, of the same shape.

    Returns:
      None.

    Raises:
      ValueError when a scaled entry is not finite or the scaled A has a
      mode below -n eps lambda_max.
    """
    # A can vanish exactly. Use M to scale the subtraction and its rounding
    # error, even when the variances of A would be too small to divide by.
    message = "Known A covariance must be positive semidefinite."
    inv_std = 1.0 / np.sqrt(np.diag(model))
    model_modes = _scaled_eigenvalues(
        matrix=model,
        inv_std=inv_std,
        message=message,
    )
    modes = _scaled_eigenvalues(
        matrix=model - baseline,
        inv_std=inv_std,
        message=message,
    )
    tolerance = len(modes) * np.finfo(np.float64).eps * model_modes[-1]
    if -tolerance > modes[0]:
        raise ValueError(message)


def precision_expansion(
    analytic,  # positive definite joint model covariance, fixed independently
    sample,  # unbiased full sample covariance from independent realizations
    independent_count,  # number of independent Gaussian summary vectors >2
    order=2,  # 1 or 2, the expansion truncation order
):
    """Estimate the first- or second-order joint precision expansion.

    With S=L^-1 sample L^-T and nu=N-1, the unbiased estimate of
    (E[S])^2 is Q=(nu^2 S^2-nu S tr(S))/(nu^2+nu-2).
    The first-order polynomial is 2I-S; the second is 3I-3S+Q.
    Here M = L L^T is the analytic covariance and S = I + X. The
    polynomials are the series (I + X)^-1 = I - X + X^2 - ... cut at
    first and second order. The series converges only when every
    eigenvalue of E[X] lies strictly in (-1, 1). Q replaces S^2 because
    the average of S^2 over noisy samples is not the square of the
    average of S.
    Their realization can be indefinite and is returned for diagnosis;
    a Fisher calculation separately requires a positive precision.

    Arguments:
      analytic          = positive definite joint model covariance, fixed
                          independently.
      sample            = unbiased full sample covariance from independent
                          realizations. It is never inverted and may be
                          singular: zero modes are allowed.
      independent_count = number of independent Gaussian summary vectors >2.
      order             = 1 or 2, the expansion truncation order.

    Returns:
      precision, diagnostics containing residual spectral radius and
      the minimum eigenvalue of the whitened precision polynomial.

    Raises:
      ValueError for invalid matrices, count or order, an analytic matrix
      that is not positive definite, or a sample mode below the rounding
      tolerance of _check_positive_semidefinite (a zero mode passes).
    """
    model = symmetric_matrix(
        analytic,
        name="Analytic covariance",
        positive=True,
    )
    measured = symmetric_matrix(sample, name="Sample covariance")
    if measured.shape != model.shape:
        raise ValueError(
            f"Sample covariance has shape {measured.shape}. "
            f"The analytic covariance requires {model.shape}."
        )
    if (isinstance(independent_count, bool)
            or int(independent_count) != independent_count or 2 >= independent_count):
        raise ValueError("Wishart correction requires an integer independent count >2.")
    if isinstance(order, (bool, np.bool_)) or order not in (1, 2):
        raise ValueError("Precision expansion order must be 1 or 2.")
    _check_positive_semidefinite(
        matrix=measured,
        message="Sample covariance has a negative mode. Check its construction.",
    )
    factor = np.linalg.cholesky(model)
    normalized = whiten_covariance(covariance=measured, factor=factor)
    # The residual diagnostic still measures the whitened matrix.
    eigenvalues = np.linalg.eigvalsh(normalized)
    identity = np.eye(model.shape[0])
    polynomial = 2.0 * identity - normalized
    if 2 == order:
        nu = float(independent_count - 1)
        quadratic = nu**2 * (normalized @ normalized)
        quadratic -= nu * normalized * np.trace(normalized)
        quadratic /= nu**2 + nu - 2.0
        polynomial = 3.0 * identity - 3.0 * normalized + quadratic
    # Roundoff in the matrix product can leave the triangles a few ulps apart.
    # Use the same symmetric polynomial for the spectrum and the returned solve.
    polynomial = 0.5 * (polynomial + polynomial.T)
    diagnostics = {
        "estimated_residual_spectral_radius": float(np.max(np.abs(eigenvalues - 1.0))),
        "minimum_polynomial_eigenvalue": float(np.linalg.eigvalsh(polynomial)[0]),
        "independent_count": int(independent_count),
        "order": int(order),
    }
    precision = _restore_precision(whitened=polynomial, factor=factor)
    return precision, diagnostics


def split_precision_expansion(
    analytic,  # positive definite model fixed independently of both groups
    sample_first,  # unbiased covariance of the first independent group
    sample_second,  # unbiased covariance of the second independent group
):
    """Use independent sample groups for an unbiased quadratic product.

    Independence gives E[(S1 S2+S2 S1)/2]=(E[S])^2 even when the
    summary vectors are not Gaussian. Each group's covariance must still
    be unbiased for the same physical covariance. This removes the
    Wishart assumption for this expectation, not the truncation error.

    Arguments:
      analytic      = positive definite model fixed independently of both
                      groups.
      sample_first  = unbiased covariance of the first independent group.
      sample_second = unbiased covariance of the second independent group.

    Returns:
      second-order precision estimate, which can be indefinite.

    Raises:
      ValueError for invalid shapes, symmetry, analytic positivity or a
      sample-covariance mode below the rounding tolerance of
      _check_positive_semidefinite. Rank deficiency is allowed.
    """
    model = symmetric_matrix(
        analytic,
        name="Analytic covariance",
        positive=True,
    )
    first = symmetric_matrix(sample_first, name="First sample covariance")
    second = symmetric_matrix(sample_second, name="Second sample covariance")
    for name, sample in (("First", first), ("Second", second)):
        if sample.shape != model.shape:
            raise ValueError(
                f"{name} sample covariance has shape {sample.shape}. "
                f"The analytic covariance requires {model.shape}."
            )
        _check_positive_semidefinite(
            matrix=sample,
            message=f"{name} sample covariance has a negative mode. "
                    "Check its construction.",
        )
    factor = np.linalg.cholesky(model)
    first = whiten_covariance(covariance=first, factor=factor)
    second = whiten_covariance(covariance=second, factor=factor)
    average = 0.5 * (first + second)
    quadratic = 0.5 * (first @ second + second @ first)
    polynomial = 3.0 * np.eye(model.shape[0]) - 3.0 * average + quadratic
    return _restore_precision(whitened=polynomial, factor=factor)


def component_precision_expansion(
    analytic,  # positive definite model M[ndata,ndata]
    component_model,  # positive semidefinite Bm with A=M-Bm also positive semidefinite
    component_sample,  # unbiased Bhat from independent Gaussian B-only summary vectors
    independent_count,  # integer number of B-only realizations, greater than 2
    order=2,  # 1 or 2, the Taylor truncation order
):
    """Apply Friedrich and Eifler (2018), Eq. 12, to a simulated covariance B.

    The physical decomposition is C=A+B, with known covariance A and model
    M=A+Bm. A and Bm must be positive semidefinite covariance components;
    they are not the two-point and three-point blocks of C. Simulations
    supply Bhat directly with the A-generating random contribution absent.
    Subtracting a deterministic A from a full sample covariance does not
    create a Wishart Bhat and must not be used with this estimator.

    Whiten by M=L L.T. Write S=L^-1 Bhat L^-T and T=L^-1 Bm L^-T.
    The first polynomial is I-S+T. At second order add
    Q-S T-T S+T T, where Q is unbiased for (E[S]) squared. Keeping both
    multiplication orders matters: these matrices need not commute.

    Arguments:
      analytic          = positive definite model M[ndata,ndata], fixed
                          independently of the simulation group used to
                          estimate component_sample.
      component_model   = positive semidefinite Bm with A=M-Bm also positive
                          semidefinite; the remainder can be zero.
      component_sample  = unbiased Bhat from independent Gaussian B-only
                          summary vectors. A singular sample covariance is
                          permitted.
      independent_count = integer number of B-only realizations, greater
                          than 2.
      order             = 1 or 2, the Taylor truncation order.

    Returns:
      Precision and diagnostics. No noisy matrix is inverted and no negative
      precision eigenvalue is repaired. The expectation equals the truncated
      expansion, which is generally different from the exact true precision.

    Raises:
      ValueError for invalid components, shapes, sample count or order: M
      must be positive definite; B_m, Bhat and A = M - B_m must be positive
      semidefinite, within the rounding tolerance described in the module
      guide.
    """
    model = symmetric_matrix(
        values=analytic,
        name="Analytic covariance",
        positive=True,
    )
    baseline = symmetric_matrix(
        values=component_model, name="Modeled B covariance",
    )
    measured = symmetric_matrix(
        values=component_sample, name="Sample B covariance",
    )
    if (isinstance(independent_count, bool)
            or int(independent_count) != independent_count
            or 2 >= independent_count):
        raise ValueError("Component PME needs integer independent count >2.")
    if isinstance(order, (bool, np.bool_)) or order not in (1, 2):
        raise ValueError("Precision expansion order must be 1 or 2.")
    if baseline.shape != model.shape or measured.shape != model.shape:
        raise ValueError("Every covariance component must have the M shape.")
    _check_positive_semidefinite(
        matrix=baseline,
        message="Modeled B covariance must be positive semidefinite.",
    )
    _check_positive_semidefinite(
        matrix=measured,
        message="Sample B covariance must be positive semidefinite.",
    )
    _check_known_component(model=model, baseline=baseline)
    factor = np.linalg.cholesky(model)
    baseline = whiten_covariance(covariance=baseline, factor=factor)
    measured = whiten_covariance(covariance=measured, factor=factor)
    identity = np.eye(model.shape[0])
    residual = measured - baseline
    polynomial = identity - residual
    if 2 == order:
        nu = float(independent_count - 1)
        quadratic = nu**2 * (measured @ measured)
        quadratic -= nu * measured * np.trace(measured)
        quadratic /= nu**2 + nu - 2.0
        polynomial += quadratic - measured @ baseline
        polynomial -= baseline @ measured
        polynomial += baseline @ baseline
    polynomial = 0.5 * (polynomial + polynomial.T)
    diagnostics = {
        "estimated_residual_spectral_radius": float(
            np.max(np.abs(np.linalg.eigvalsh(residual))),
        ),
        "minimum_polynomial_eigenvalue": float(
            np.linalg.eigvalsh(polynomial)[0]
        ),
        "independent_count": int(independent_count),
        "order": int(order),
        "sample_scope": "separately_simulated_B_covariance",
    }
    precision = _restore_precision(whitened=polynomial, factor=factor)
    return precision, diagnostics


# Covariance positivity and numerical-refinement checks for notebooks.
#
# No eigenvalue is clipped and no diagonal regularization is added. A failed
# positivity check is information about the supplied matrix, not a request
# to silently repair it. Covariance refinement is distinct from the
# data-vector delta-chi-squared test.


def _symmetric_matrix(matrix):
    """Validate and symmetrize a covariance before its eigenproblem.

    Arguments:
        matrix: array-like [ndata,ndata] covariance.

    Returns:
        An owned symmetric float matrix. ValueError is raised for a
        non-square, empty, nonfinite or asymmetric input.
    """
    # Each entry is checked against its own diagonal scale, so counts cannot
    # mask an asymmetric shear block in a joint covariance.
    return symmetric_matrix(matrix, name="Covariance")


def covariance_modes(matrix):
    """Report covariance and correlation eigenvalues without changing the input.

    Arguments:
        matrix: finite symmetric [ndata,ndata] total or component covariance.

    Returns:
        dict with minimum_diagonal (float), positive_diagonal (bool),
        eigenvalues (ascending [ndata], in the units of matrix),
        correlation_eigenvalues (ascending [ndata], dimensionless) and
        positive_definite (bool).

        Correlation eigenvalues are available only when every diagonal is
        positive; otherwise that field is None and positive_definite is
        False, because a nonpositive variance already excludes positive
        definiteness.

        A negative individual cNG contribution need not be a failure, but
        a total covariance must give nonnegative variance to every linear
        combination. An invertible total must be positive definite. Raw
        largest eigenvalues do not rank cosmological information.

        positive_definite uses the correlation matrix when all variances
        are positive. Dividing each observable by its standard deviation
        is an invertible change of units: it preserves the number of
        positive and negative modes. It also prevents a large-variance
        block from setting the numerical error scale of tiny raw
        eigenvalues.

        positive_definite tests invertibility, so a mode of rounding size
        does not count as positive: the smallest correlation eigenvalue
        must exceed n eps lambda_max, with n the matrix size, eps the
        machine epsilon and lambda_max the largest correlation eigenvalue.
        A duplicated row is singular, yet rounding can leave its zero mode
        slightly positive; it then gives False. This is stricter than the
        positive semidefinite test of a sample covariance in the precision
        expansion, which accepts zero modes because it never inverts.

        Raw eigenvalues are still returned, unchanged, as diagnostics.
        No negative mode is clipped and no regularization is performed.
    """
    values = _symmetric_matrix(matrix=matrix)
    diagonal = np.diag(v=values)
    eigenvalues = np.linalg.eigvalsh(a=values)
    correlation_eigenvalues = None
    positive_definite = False
    if np.all(0.0 < diagonal):
        # C = D R D, with D the positive standard deviations. The quadratic
        # forms v^T C v and (D v)^T R (D v) have identical possible signs.
        # Normalize one axis at a time so the product of two very small or
        # very large variances cannot underflow or overflow before its root.
        deviation = np.sqrt(diagonal)
        correlation = (values/deviation[:, None])/deviation[None, :]
        correlation = 0.5 * (correlation + correlation.T)
        correlation_eigenvalues = np.linalg.eigvalsh(a=correlation)
        # A duplicated row can give a positive eigenvalue of rounding size.
        tolerance = len(correlation_eigenvalues) * np.finfo(np.float64).eps
        threshold = tolerance * correlation_eigenvalues[-1]
        positive_definite = bool(threshold < correlation_eigenvalues[0])
    return {
        "minimum_diagonal": float(np.min(diagonal)),
        "positive_diagonal": bool(np.all(0.0 < diagonal)),
        "eigenvalues": eigenvalues,
        "correlation_eigenvalues": correlation_eigenvalues,
        "positive_definite": positive_definite,
    }


def compare_covariances(
    matrix,  # covariance matrix being tested
    reference,  # reference covariance on the same entries
):
    """Measure variance changes in every direction relative to a reference.

    Arguments:
        matrix, reference: matching symmetric covariance matrices.
        The reference must be positive definite.

    Returns:
        dict with generalized_eigenvalues, the ascending [ndata] lambda of
        matrix v = lambda reference v, and maximum_fractional_variance_change
        = max|lambda-1|. For any vector v, these eigenvalues bound the ratio
        (v.T matrix v)/(v.T reference v). They avoid ranking modes solely
        by dimensionful covariance eigenvalues.

    Raises:
        ValueError for invalid or mismatched matrices; LinAlgError when the
        reference is not positive definite.

    This is a numerical refinement diagnostic. Parameter errors and Fisher
    Figures of Merit still require derivatives of the predicted data vector;
    use the shared Fisher helpers with those derivatives and each covariance.
    """
    values = _symmetric_matrix(matrix=matrix)
    baseline = _symmetric_matrix(matrix=reference)
    if values.shape != baseline.shape:
        raise ValueError("matrix and reference must have the same dimensions")

    # With b given, scipy's eigh solves matrix v = lambda reference v. It
    # first takes a Cholesky factor of reference, which is where a
    # reference that is not positive definite raises LinAlgError.
    eigenvalues = eigh(
        a=values,
        b=baseline,
        eigvals_only=True,
    )
    return {
        "generalized_eigenvalues": eigenvalues,
        "maximum_fractional_variance_change": float(
            np.max(np.abs(eigenvalues-1.0))
        ),
    }
