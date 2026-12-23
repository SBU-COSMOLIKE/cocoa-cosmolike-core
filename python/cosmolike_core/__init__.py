"""Standalone CosmoLike calculations for Python and notebooks.

The :data:`raw` extension uses one active, process-global cosmology,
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
"""

import math
from numbers import Real
import os
import sys

import numpy as np

from cosmolike_notebook_utils import covariance, fisher
from cosmolike_notebook_utils.camb_cosmology import get_camb_cosmology as _get_camb_tables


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
from ._state import initialize, set_omp_threads

# Python checks sys.modules before loading a module. The two public names
# below refer to the same objects as the Cocoa helpers. These aliases do
# not register every nested module under both names.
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
]

_CAMB_TABLE_KEYS = (
    "log10k_2D",
    "z_2D",
    "lnP_linear",
    "lnP_nonlinear",
    "G",
    "z_G",
    "z_1D",
    "chi",
    "omegan2",
    "lnP_linear_cb",
)


def _finite_dark_energy(
    value,  # candidate CPL parameter
    name,  # parameter name used in validation errors
):
    """Return a finite CPL parameter in CAMB's double precision."""
    if isinstance(value, (bool, np.bool_, np.timedelta64)) or not isinstance(
        value, Real,
    ):
        raise ValueError(
            f"{name}={value!r} is not a real CPL parameter. "
            "Supply a finite real number."
        )
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            f"{name}={value!r} cannot be represented as a finite double. "
            "Supply a finite real number."
        ) from exc
    if not math.isfinite(number):
        raise ValueError(
            f"{name}={value!r} is not finite. Supply a finite real number."
        )
    return number


def _check_camb_version(version):
    """Require a released CAMB version in the same range as the pip extra.

    A release candidate such as 1.5rc1 precedes 1.5. Comparing only the
    first two numbers would also admit malformed suffixes such as 1.5foo.

    Arguments:
      version = the version string from the imported CAMB module.

    Raises:
      RuntimeError if the version is malformed or unsupported.
    """
    from packaging.specifiers import SpecifierSet
    from packaging.version import InvalidVersion, Version

    required = SpecifierSet(">=1.5,<2", prereleases=False)
    try:
        installed = Version(version)
    except (InvalidVersion, TypeError) as error:
        raise RuntimeError(
            f"CAMB version {version!r} is malformed. Install a release of "
            "camb>=1.5,<2."
        ) from error
    if installed not in required:
        raise RuntimeError(
            f"CAMB version {version!r} is unsupported. Install a release of "
            "camb>=1.5,<2."
        )


def get_camb_cosmology(
    omegam,  # present matter density fraction
    omegab,  # present baryon density fraction
    H0,  # Hubble constant in km/s/Mpc
    ns,  # scalar spectral index
    As_1e9,  # primordial scalar amplitude times 10^9
    w=-1.0,  # w0, the dark energy equation of state today
    w0pwa=None,  # sum w0 + wa
    mnu=0.06,  # summed neutrino mass in eV
    *,
    wa=None,  # coefficient of (1 - a) in the flat CPL model
    **options,  # extra settings of the shared CAMB calculation
):
    """Compute the tables expected by raw.set_cosmology for a flat universe.

    Pass the returned dictionary as **tables together with omegam, omegab
    and H0. The two asterisks match each key to a named native argument.

    Arguments:
      omegam, omegab = present matter and baryon density fractions.
      H0 = Hubble constant in km/s/Mpc.
      ns, As_1e9 = spectral index and 10^9 times the primordial amplitude As.
      w, wa, w0pwa = w(a) = w + wa (1 - a), with w0pwa = w + wa. Giving
          neither wa nor w0pwa selects constant w.
      mnu = total neutrino mass in eV.
      options = CAMB helper controls, including halofit_version, which
          defaults to mead2020 (HMCode 2020).

    Returns:
      A dictionary of one-dimensional float64 arrays and one float.
      log10k_2D [nk] gives log10 of k in h/Mpc. z_2D [nz] gives redshift.
      lnP_linear and lnP_nonlinear [nk*nz] contain the natural log of
      total matter power in (Mpc/h)^3. lnP_linear_cb has the same shape
      and units for cold dark matter plus baryons. Redshift varies fastest.
      G and z_G [ng] hold the scaled growth D(z)(1+z) and its redshifts.
      z_1D and chi [nd] give the redshifts and comoving distances in Mpc/h.
      omegan2 is the scalar neutrino density Omega_nu h^2.

    Raises:
      ValueError for invalid inputs or inconsistent dark energy parameters.
      ModuleNotFoundError if the CAMB extra is missing, or RuntimeError
      for an unsupported CAMB version.
    """
    w = _finite_dark_energy(w, "w")
    if wa is not None:
        wa = _finite_dark_energy(wa, "wa")
    if w0pwa is not None:
        w0pwa = _finite_dark_energy(w0pwa, "w0pwa")
    if w0pwa is None:
        w0pwa = w if wa is None else w + wa
        if not math.isfinite(w0pwa):
            raise ValueError(
                f"w + wa={w0pwa!r} is not finite. Supply finite dark "
                "energy parameters whose sum fits a native double."
            )
    elif wa is not None and not math.isclose(
        w0pwa,
        w + wa,
        abs_tol=1e-12,
        rel_tol=1e-12,
    ):
        raise ValueError(
            f"w0pwa={w0pwa} conflicts with w + wa={w + wa}. "
            "Supply values satisfying w0pwa = w + wa within 1e-12."
        )
    try:
        import camb
        _check_camb_version(camb.__version__)
        values = _get_camb_tables(
            omegam=omegam,
            omegab=omegab,
            H0=H0,
            ns=ns,
            As_1e9=As_1e9,
            w=w,
            w0pwa=w0pwa,
            mnu=mnu,
            **options,
        )
    except ModuleNotFoundError as exc:
        if exc.name in ("camb", "packaging"):
            raise ModuleNotFoundError(
                f"Missing {exc.name} for get_camb_cosmology. "
                "Install 'cosmolike-core[camb]' with pip.",
                name=exc.name,
            ) from exc
        raise
    # strict=True reports a missing or extra table instead of silently
    # truncating the longer sequence at the last available pair.
    return dict(zip(
        _CAMB_TABLE_KEYS,
        values,
        strict=True,
    ))
