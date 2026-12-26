"""One CAMB run packaged into the tables set_cosmology consumes.

How to read this module
-----------------------
The module computes, from one CAMB run, every cosmology table a notebook
hands to the compiled cosmolike interface through ci.set_cosmology: the
matter power spectra, the growth factor and the comoving distances. Read
it in this order:
  - CambSettings and TableGrids: the two frozen settings classes.
    CambSettings holds the CAMB physics and accuracy controls, TableGrids
    the redshift and wavenumber grids of the tables. Every field has a
    default, and any field can also be passed by name to the entry points.
  - get_camb_cosmology and run_camb: the two public entry points.
    get_camb_cosmology returns the ten tables as a tuple, the form the
    Cocoa notebooks unpack. run_camb returns the same tables in a
    read-only CambRun, with background quantities, for the pip package.
    The common calculation, _compute_camb_cosmology, runs in steps:
    check the inputs, split the accuracy boost between CAMB and
    cosmolike, build the redshift and k grids, run CAMB, fill the power
    tables (with the optional EuclidEmulator2 or user boost), then fill
    the growth table and the distances.
  - _boost_selection, _user_ln_boost, _warn_splice and _apply_ln_boost:
    a user boost(k, z) that replaces the nonlinear power in a chosen
    rectangle of the (k, z) table.
  - _camb_accuracy_values and _validate_explicit_camb_accuracy: read the
    applied settings back from CAMB, refuse a mismatch when
    explicit_accuracy=True, and fill accuracy_record.

Every EXAMPLE_EVALUATE notebook needs the same thing before it can
call the compiled cosmolike interface: linear and nonlinear matter
power spectra on a (z, k) grid, the growth factor, and comoving
distances, all in the h units cosmolike expects.

This module holds the one function that produces them, together with
the two massive-neutrino inputs of the halo model: omega_nu h^2 and the
linear power spectrum of cold dark matter + baryons (P_cb, CAMB's
delta_nonu), which cosmolike reads when the halo field is cb.

It talks only to CAMB (and, optionally, to the EuclidEmulator2 boost);
it never imports a project's compiled cosmolike interface, so every
project shares it.

The interpolation grids have the construction of the likelihoods
(likelihood/_cosmolike_prototype_base.py of each project), with one
difference in the default last power-table redshift:
  - TableGrids ends the power tables at z = 49.99, with 34 tail
    intervals above z = 5;
  - the survey likelihoods end them at pk_zmax_camb = 15 with CAMB (8
    tail intervals, 184 nodes at unit boost and refinement) and at
    pk_zmax_emulator = 8 with the hybrid emulator (3 tail intervals,
    179 nodes).
Pass z_power_max and z_tail_intervals to match a survey table.

The 2D z grid is the nested dyadic grid: raising the accuracy boost
multiplies its interval count by a power of 2, the factor m, with the
same block endpoints. A boost increase then keeps every old node and
adds new ones between them, a true refinement of the previous grid. A
grid with shifted nodes would only move the linear-interpolation error
around (re-phase it).

The 1D distance grid uses the likelihoods' redshift intervals. In the
scalar mode (the default, explicit_accuracy=False, where the one number
AccuracyBoost scales every setting) the CAMB boost sets its node count.
With explicit_accuracy=True the CosmoLike boost sets that count, as in
the likelihood.

The tables live on three redshift grids:
  - The power spectra use the 2D grid z_interp_2D (210 nodes at unit
    boost and refinement with the default z_power_max = 49.99, and
    dz = 1/35 below z = 5). CAMB supplies the same 210 redshifts at
    every refinement of the internal power grid.
  - The distances use the dense 1D grid z_interp_1D (dz about 0.003
    below z = 5 at boost 1, rounded up to 1667 intervals).
  - The growth table uses the same 1D grid up to the last 2D node
    (z_growth).

CosmoLike reads the growth table linearly in z, and on the 2D grid that
linear read would miss the growth factor D(z) by up to 9e-5. As in the
likelihoods, the growth table is divided by its value at the last 2D
node, z_interp_2D[-1], and goes to set_cosmology as G together with its
z grid as z_G.

Units handed back (cosmolike conventions):
  k          in h/Mpc (log10 grid)
  P(k)       in (Mpc/h)^3 (natural log of it)
  distances  in Mpc/h

The default k grid is uniform in log10 of the physical k, from 10^-4.99
to 10^2 1/Mpc. The returned axis subtracts log10(h), so it holds
log10(k [h/Mpc]) and its ends depend on H0. A grid supplied as
TableGrids.log10k_2D is already log10(k [h/Mpc]) and comes back
unchanged. The flattened power tables have redshift varying fastest.
"""

from dataclasses import dataclass, field, fields, replace
from math import isclose
from numbers import Integral, Real
from types import MappingProxyType
import warnings

import numpy as np


@dataclass(frozen=True, kw_only=True)
class CambSettings:
    """Scalar physics and accuracy controls for CAMB.

    frozen=True makes an instance read-only: dataclasses.replace(settings,
    kmax=5.0) returns a changed copy. kw_only=True requires field names in
    the constructor, as in CambSettings(AccuracyBoost=1.3). Every field can
    also be passed by name to run_camb or get_camb_cosmology, where it
    replaces the value of the settings object. The values are checked when
    CAMB runs (_compute_camb_cosmology), not here.

    Physics:
      n_eff             = effective number of neutrino species, CAMB's nnu
                          and standard_neutrino_neff (default: 3.046).
      num_massive_neutrinos = number of massive states that carry mnu
          (default: 1).
      tau               = optical depth to reionization. No returned table
                          depends on it (default: 0.06).
      growth_k          = k_* in 1/Mpc of the growth factor
                          D_*(z) = sqrt(P(k_*, z)/P(k_*, 0)) (default: 0.05).
      halofit_version   = CAMB halofit flavor for the nonlinear P(k)
                          (default: mead2020, HMCode 2020).
      non_linear_emul   = 1 replaces the z < 10 nonlinear spectrum with the
                          EuclidEmulator2 boost, P_nonlinear/P_linear, on
                          top of the linear one. ln(boost) is set to zero
                          below k = 8.73e-3 h/Mpc and extrapolated linearly
                          in log10(k) above 9.4 h/Mpc; at z >= 10 the table
                          switches to CAMB's halofit without blending. 2
                          keeps CAMB's halofit everywhere (default: 2).

    Accuracy:
      AccuracyBoost     = overall accuracy control, so one number raises the
                          whole pipeline. A third of its excess over 1 goes
                          to the CAMB side,
                          CAMB boost = CAMBAccuracyBoost*(1 + (AccuracyBoost - 1)/3),
                          and it multiplies CLAccuracyBoost for the cosmolike
                          grids. In scalar mode the resulting CAMB boost is
                          also the table boost, which scales the node count
                          of the distance grid (default: 1).
      CAMBAccuracyBoost = CAMB-only boost multiplier (default: 1).
      CLAccuracyBoost   = cosmolike-only boost multiplier. With AccuracyBoost
                          it sets the dyadic z-grid factor m and the number
                          of k nodes (default: 1).
      lAccuracyBoost    = CAMB angular hierarchy accuracy, independent of k
                          (default: 1).
      camb_grid_reference_boost = CAMB boost at which kmax and k_per_logint
          have their supplied values. Increasing the effective CAMB boost
          above it refines the transfer k grid (default: 1).
      explicit_accuracy = True supplies CAMB's final boost, lensing accuracy
                          and transfer k sampling directly, with
                          AccuracyBoost=1. CLAccuracyBoost is then the table
                          boost and sets the distance and power grids as in
                          the project likelihood. False
                          is the scalar mode, where AccuracyBoost scales
                          every setting (default: False).
      lens_potential_accuracy = CAMB lensing accuracy. Scalar mode multiplies
          this value by the CAMB boost. With explicit_accuracy=True CAMB uses
          the supplied value (default: 1).
      kmax              = CAMB maximum k in 1/Mpc before the boost scaling
                          (default: 10).
      k_per_logint      = CAMB k samples per log interval before the boost
                          scaling. 0 keeps CAMB's own sampling and is not
                          scaled (default: 10).
      extrap_kmax       = largest k in 1/Mpc of CAMB's extrapolated P(k).
                          None selects 250 times the table boost, raised to
                          1.01 times the last k node of an explicit grid
                          (default: None).
      pk_z_refinement   = positive integer multiplying the power-table
                          redshift resolution after the global boost. Other
                          grids stay unchanged (default: 1).

    CMB part of the CAMB run (no returned table uses the CMB spectra):
      want_cls          = compute the CMB spectra (default: True).
      lmax              = largest CMB multipole. 10 keeps that part of the
                          run small (default: 10).
      lens_margin, k_eta_fac, lens_k_eta_reference = inputs of CAMB's rule
          for the largest k eta of the CMB sources,
          max((lmax + lens_margin) k_eta_fac,
              lens_k_eta_reference lens_potential_accuracy),
          with CAMB's own defaults (defaults: 150, 2.5 and 18000).
    """

    n_eff: float = 3.046
    growth_k: float = 0.05  # 1/Mpc
    pk_z_refinement: int = 1
    AccuracyBoost: float = 1.0
    CAMBAccuracyBoost: float = 1.0
    CLAccuracyBoost: float = 1.0
    lAccuracyBoost: float = 1.0
    camb_grid_reference_boost: float = 1.0
    explicit_accuracy: bool = False
    lens_potential_accuracy: float = 1.0
    kmax: float = 10.0  # 1/Mpc
    k_per_logint: int = 10
    non_linear_emul: int = 2
    halofit_version: str = "mead2020"
    tau: float = 0.06
    want_cls: bool = True
    extrap_kmax: float | None = None  # 1/Mpc
    lmax: int = 10
    num_massive_neutrinos: int = 1
    lens_margin: int = 150
    k_eta_fac: float = 2.5
    lens_k_eta_reference: float = 18000.0


def _finite_real(
    value,  # candidate scalar
    name,  # setting name
):
    """Represent a finite real number as a native double.

    Python counts True as the integer one, and NumPy registers
    np.timedelta64 as an integer type. Both would pass as Real numbers, so
    they are refused first. float() can still overflow for a large integer.

    Arguments:
      value = candidate scalar.
      name  = setting printed in an error.

    Returns:
      The value as a finite Python float.

    Raises:
      ValueError if the value is not a finite real number.
    """
    if isinstance(value, (bool, np.bool_, np.timedelta64)) or not isinstance(
        value, Real,
    ):
        raise ValueError(f"{name}={value!r}. Supply a finite real number.")
    try:
        number = float(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f"{name}={value!r}. Supply a finite real number.") from exc
    if not np.isfinite(number):
        raise ValueError(f"{name}={value!r}. Supply a finite real number.")
    return number


def _integer(
    value,  # candidate count
    name,  # setting name
    minimum,  # inclusive minimum
):
    """Require an integer representable by the native signed int.

    Arguments:
      value   = candidate count. A float with an integer value, such as
                4.0, is accepted.
      name    = setting printed in an error.
      minimum = smallest accepted value.

    Returns:
      The count as a Python int in [minimum, 2**31 - 1].

    Raises:
      ValueError for any other value.
    """
    number = _finite_real(value, name)
    if int(number) != number or not minimum <= number <= 2**31 - 1:
        raise ValueError(
            f"{name}={value!r}. Supply an integer in [{minimum}, {2**31 - 1}]."
        )
    return int(number)


def _grid_array(
    value,  # array-like coordinate
    name,  # coordinate name
    min_nodes,  # minimum length
    max_pieces,  # maximum number of piecewise-uniform spacings, or None
):
    """Copy and validate a real, increasing tabulation axis.

    The native interpolators index piecewise-uniform grids directly, so an
    axis may have at most max_pieces distinct spacings. Two steps count as
    one spacing when they agree to a relative 1e-9, the tolerance of the
    native check. Every redshift axis starts at z = 0; log10k_2D may start
    anywhere.

    Arguments:
      value      = array-like coordinates.
      name       = axis name: z_1D, z_2D, z_camb or log10k_2D.
      min_nodes  = smallest accepted length.
      max_pieces = largest number of distinct spacings, or None for no
                   limit.

    Returns:
      A read-only, C-contiguous float64 copy of the axis.

    Raises:
      ValueError for a dtype that is not a real number, a Boolean or time
      entry, a wrong shape or length, nonfinite values, an axis that does
      not increase, a redshift axis that does not start at zero, or too
      many spacings.
    """
    try:
        data = np.asarray(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a one-dimensional real numeric array.") from exc
    # The kinds i, u and f are signed integers, unsigned integers and
    # floats. Boolean, complex, time and object arrays are refused.
    if data.dtype.kind not in "iuf":
        raise ValueError(
            f"{name} has dtype {data.dtype}. Supply a real numeric array."
        )
    # NumPy converts a list such as [0.0, True, 2.0] to a float array, so
    # the list entries themselves are checked for Booleans and intervals.
    if isinstance(value, (list, tuple)):
        for entry in value:
            if isinstance(entry, (bool, np.bool_, np.timedelta64)):
                raise ValueError(
                    f"{name} contains {entry!r}. Supply real numeric coordinates."
                )
    with np.errstate(over="ignore", invalid="ignore"):
        axis = np.array(data, dtype=np.float64, copy=True, order="C")
    if axis.ndim != 1 or axis.size < min_nodes or not np.all(np.isfinite(axis)):
        raise ValueError(
            f"{name} has shape {axis.shape}. Supply at least {min_nodes} "
            "finite nodes in a one-dimensional array."
        )
    # The reciprocal of each step must be finite too: the native code
    # divides by the spacing. errstate silences the warnings of this
    # test, whose result is checked explicitly.
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        steps = np.diff(axis)
        valid_steps = np.all(np.isfinite(steps)) and np.all(np.isfinite(1.0 / steps))
    if np.any(steps <= 0.0) or not valid_steps:
        raise ValueError(f"{name} must increase strictly with finite spacing.")
    if name != "log10k_2D" and 0.0 != axis[0]:
        raise ValueError(f"{name}[0]={axis[0]}. Start the redshift grid at zero.")
    if max_pieces is not None:
        # Match the segments used by the native arithmetic interpolator.
        pieces = 1
        step = steps[0]
        for delta in steps[1:]:
            if abs(delta - step) > 1.e-9 * step:
                pieces += 1
                step = delta
            if max_pieces < pieces:
                raise ValueError(
                    f"{name} has more than {max_pieces} distinct spacings. "
                    "Supply a piecewise-uniform grid."
                )
    axis.flags.writeable = False
    return axis


@dataclass(frozen=True, kw_only=True, eq=False)
class TableGrids:
    """Power, distance and CAMB transfer axes and their default sampling.

    Without explicit axes, _build_redshift_grids and _compute_camb_cosmology
    build the grids from the counts below and the accuracy boosts. At unit
    boost and the default fields the power tables have 210 redshifts and
    1500 wavenumbers, and the distances 2292 redshifts up to z = 1100.

    frozen=True makes an instance read-only, and kw_only=True requires
    field names, as in TableGrids(z_2D=z). eq=False keeps comparison by
    identity: an automatic == would compare the array fields element by
    element, which has no single truth value.

    Power-table redshifts (z_2D) and CAMB transfer redshifts (z_camb):
      z_dense_max          = end of the dense block, in the distance grid
                             too (default: 5).
      z_power_max          = last power-table redshift, at least
                             z_dense_max (default: 49.99). When the two
                             are equal, the power grid is the dense block
                             alone, with its end node, and
                             z_tail_intervals is not used.
      z_dense_intervals    = intervals below z_dense_max at m = 1, so
                             dz = 5/175 = 1/35 (default: 175).
      z_tail_intervals     = intervals from z_dense_max to z_power_max at
                             m = 1 (default: 34). Setting z_power_max alone
                             keeps this count; the survey tables use 8 to
                             z = 15 and 3 to z = 8.
      max_dyadic_refinement = largest power-of-two factor m that the boost
          can select; pk_z_refinement multiplies it (default: 16).

    Distance redshifts (z_1D), three blocks:
      z_distance_base, z_distance_boost_nodes = reference node count
          base + boost_nodes x table boost (defaults: 1000 and 250).
      z_distance_dense_fraction, z_distance_mid_fraction,
      z_distance_cmb_fraction = shares of that count given to the dense,
          middle and CMB blocks (defaults: 0.80, 0.40 and 0.10).
      z_distance_reference = redshift span of the dense share. The dense
                             block keeps that spacing up to z_dense_max
                             (default: 3).
      z_distance_mid_max   = end of the middle block, which starts at
                             z_dense_max (default: 50.1).
      z_cmb_min, z_cmb_max = ends of the block around last scattering,
                             for the CMB lensing kernel (defaults: 1070
                             and 1100).
      z_distance_min_intervals = smallest node count of the dense
          reference and of the middle block (default: 100).
      z_distance_cmb_min_nodes = smallest node count of the CMB block
          (default: 50).

    Wavenumbers (log10k_2D):
      log10k_min_mpc, log10k_max_mpc = ends of the default grid in
          log10(k [1/Mpc]) (defaults: -4.99 and 2).
      k_base_nodes, k_boost_nodes = node count
          k_base_nodes + k_boost_nodes x CLAccuracyBoost x AccuracyBoost
          (defaults: 1250 and 250).

    Explicit axes (None builds the axis from the fields above):
      z_1D, z_2D           = distance and power redshifts. At least five
                             nodes from z = 0, at most 10 distinct
                             spacings.
      z_camb               = CAMB transfer redshifts, from z = 0 through
                             the last power redshift. At most 256 nodes,
                             the CAMB limit.
      log10k_2D            = log10(k [h/Mpc]), uniform, at least five
                             nodes.
      allow_narrow_k_range = False requires log10k_2D to cover the default
                             physical range, 10^-4.99 to 100 1/Mpc, for
                             the H0 of the run. True accepts a narrower
                             grid; set_cosmology of cosmolike_core then
                             passes the same flag to the native code
                             (default: False).
    """

    z_dense_max: float = 5.0
    z_power_max: float = 49.99
    z_distance_mid_max: float = 50.1
    z_cmb_min: float = 1070.0
    z_cmb_max: float = 1100.0
    z_dense_intervals: int = 175
    z_tail_intervals: int = 34
    z_distance_base: int = 1000
    z_distance_boost_nodes: int = 250
    z_distance_reference: float = 3.0
    z_distance_dense_fraction: float = 0.80
    z_distance_mid_fraction: float = 0.40
    z_distance_cmb_fraction: float = 0.10
    z_distance_min_intervals: int = 100
    z_distance_cmb_min_nodes: int = 50
    max_dyadic_refinement: int = 16
    log10k_min_mpc: float = -4.99
    log10k_max_mpc: float = 2.0
    k_base_nodes: int = 1250
    k_boost_nodes: int = 250
    z_1D: np.ndarray | None = field(default=None, repr=False)
    z_2D: np.ndarray | None = field(default=None, repr=False)
    z_camb: np.ndarray | None = field(default=None, repr=False)
    log10k_2D: np.ndarray | None = field(default=None, repr=False)
    allow_narrow_k_range: bool = False

    def __post_init__(self):
        """Validate the controls and retain private read-only copies of axes.

        A frozen dataclass refuses normal assignment, so the validated values
        are stored with object.__setattr__. Each axis is a copy: a later
        change of the caller's array does not reach the grids.

        Raises:
          ValueError for an invalid field, naming the field.
        """
        # Each entry: axis, smallest node count, largest number of distinct
        # spacings. The native interpolators accept at most 10 uniform pieces
        # on a redshift axis and one on the k axis; z_camb only feeds CAMB.
        for name, minimum, max_pieces in (
            ("z_1D", 5, 10),
            ("z_2D", 5, 10),
            ("z_camb", 1, None),
            ("log10k_2D", 5, 1),
        ):
            value = getattr(self, name)
            if value is not None:
                axis = _grid_array(value, name, minimum, max_pieces)
                object.__setattr__(self, name, axis)

        if not isinstance(self.allow_narrow_k_range, (bool, np.bool_)):
            raise ValueError(
                f"allow_narrow_k_range={self.allow_narrow_k_range!r}. "
                "Supply a Boolean."
            )
        for name in (
            "z_dense_max",
            "z_power_max",
            "z_distance_mid_max",
            "z_cmb_min",
            "z_cmb_max",
            "z_distance_reference",
            "z_distance_dense_fraction",
            "z_distance_mid_fraction",
            "z_distance_cmb_fraction",
        ):
            value = _finite_real(getattr(self, name), name)
            if value <= 0.0:
                raise ValueError(f"{name}={value}. Supply a positive number.")
            object.__setattr__(self, name, value)
        if self.z_dense_max > self.z_power_max:
            raise ValueError(
                "z_dense_max must not exceed z_power_max. Adjust the endpoints."
            )
        if not (
            self.z_dense_max < self.z_distance_mid_max
            < self.z_cmb_min < self.z_cmb_max
        ):
            raise ValueError(
                "Distance block endpoints must increase strictly. Adjust "
                "z_dense_max, z_distance_mid_max, z_cmb_min and z_cmb_max."
            )
        for name, minimum in (
            ("z_dense_intervals", 1),
            ("z_tail_intervals", 1),
            ("z_distance_base", 1),
            ("z_distance_boost_nodes", 0),
            ("z_distance_min_intervals", 1),
            ("z_distance_cmb_min_nodes", 2),
            ("max_dyadic_refinement", 1),
            ("k_base_nodes", 5),
            ("k_boost_nodes", 0),
        ):
            value = _integer(getattr(self, name), name, minimum)
            object.__setattr__(self, name, value)
        dyadic = self.max_dyadic_refinement
        # A power of two has one set bit. dyadic - 1 clears it and sets the
        # bits below, so the bitwise AND is zero only for a power of two.
        if dyadic & (dyadic - 1):
            raise ValueError(
                f"max_dyadic_refinement={dyadic}. Supply a positive power of two."
            )
        # CAMB stores at most 256 transfer redshifts.
        tail = 0 if self.z_dense_max == self.z_power_max else self.z_tail_intervals
        if self.z_camb is None and 256 < self.z_dense_intervals + tail + 1:
            raise ValueError(
                "The default CAMB transfer grid exceeds 256 nodes. Reduce "
                "z_dense_intervals or z_tail_intervals."
            )
        lower = _finite_real(self.log10k_min_mpc, "log10k_min_mpc")
        upper = _finite_real(self.log10k_max_mpc, "log10k_max_mpc")
        if not lower < upper:
            raise ValueError("log10k_min_mpc must be below log10k_max_mpc. Adjust them.")
        object.__setattr__(self, "log10k_min_mpc", lower)
        object.__setattr__(self, "log10k_max_mpc", upper)

        if self.z_camb is not None:
            if 256 < self.z_camb.size:
                raise ValueError(
                    f"z_camb has {self.z_camb.size} nodes. CAMB allows at most "
                    "256 transfer redshifts. Supply a smaller grid."
                )
            z_end = self.z_power_max if self.z_2D is None else self.z_2D[-1]
            if self.z_camb[-1] < z_end:
                raise ValueError(
                    f"z_camb ends at {self.z_camb[-1]}, z_2D at {z_end}. "
                    "Extend z_camb through the last power-table redshift."
                )



# The field names of the two settings classes. A keyword override goes to
# the class that has its name, so no name may belong to both classes.
_CAMB_SETTINGS_FIELDS = frozenset(item.name for item in fields(CambSettings))
_TABLE_GRIDS_FIELDS = frozenset(item.name for item in fields(TableGrids))
assert _CAMB_SETTINGS_FIELDS.isdisjoint(_TABLE_GRIDS_FIELDS)

# The order of the tuple returned by get_camb_cosmology. Each name is a
# keyword of raw.set_cosmology and a key of CambRun.tables.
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


def _readonly_array(value):
    """Copy an array into read-only storage."""
    result = np.array(value, dtype=np.float64, copy=True, order="C")
    result.flags.writeable = False
    return result


@dataclass(frozen=True, kw_only=True, eq=False)
class CambRun:
    """Cosmology, native interchange tables and background from one CAMB run.

    run_camb builds it, and set_cosmology of cosmolike_core installs it.
    Every array is a read-only float64 copy, so a run can be kept and
    installed again later. repr shows only omegam, omegab and H0. eq=False
    keeps comparison by identity.

    Attributes:
      omegam, omegab       = present total matter and baryon density
                             fractions.
      H0                   = Hubble constant in km/s/Mpc.
      tables               = read-only mapping (MappingProxyType, a view
                             of a dictionary that refuses changes) with
                             the ten entries of get_camb_cosmology, keyed
                             by their raw.set_cosmology keywords
                             (_CAMB_TABLE_KEYS).
      dz_dchi              = dz/dchi = H(z)/(c h) on z_1D, in h/Mpc.
      omega_m_z            = Omega_m(z) on z_1D: baryons, cold dark matter
                             and massive neutrinos, dimensionless.
      sigma8               = rms linear total-matter fluctuation in spheres
                             of radius 8 Mpc/h at z = 0.
      allow_narrow_k_range = True when the run used a k grid narrower than
                             the default physical range (TableGrids).
      _unlogged_power      = private: P(k) and D(z) without logarithms,
                             kept only on request for the DES three-point
                             example (run_camb).
    """

    omegam: float
    omegab: float
    H0: float
    tables: MappingProxyType = field(repr=False)
    dz_dchi: np.ndarray = field(repr=False)
    omega_m_z: np.ndarray = field(repr=False)
    sigma8: float = field(repr=False)
    allow_narrow_k_range: bool = field(default=False, repr=False)
    _unlogged_power: MappingProxyType | None = field(default=None, repr=False)

    def __post_init__(self):
        """Own the table arrays, exposing them through an immutable mapping.

        omegan2 stays a float. Every other table, dz_dchi and omega_m_z
        become read-only copies.

        Raises:
          ValueError unless tables holds exactly the ten keys.
        """
        if set(self.tables) != set(_CAMB_TABLE_KEYS):
            raise ValueError(
                "CambRun.tables requires exactly the ten native CAMB table keys. "
                "Construct the run with run_camb."
            )
        tables = dict(self.tables)
        for key in _CAMB_TABLE_KEYS:
            if key != "omegan2":
                tables[key] = _readonly_array(tables[key])
        object.__setattr__(self, "tables", MappingProxyType(tables))
        object.__setattr__(self, "dz_dchi", _readonly_array(self.dz_dchi))
        object.__setattr__(self, "omega_m_z", _readonly_array(self.omega_m_z))
        if self._unlogged_power is not None:
            values = {}
            for key, value in self._unlogged_power.items():
                values[key] = _readonly_array(value)
            object.__setattr__(self, "_unlogged_power", MappingProxyType(values))


def _resolve_dark_energy(
    w,  # present equation of state
    w0pwa,  # sum w + wa
    wa,  # CPL slope
):
    """Check the CPL parameters and resolve the sum and slope.

    CPL is the Chevallier-Polarski-Linder dark energy model
    w(a) = w + wa (1 - a). Its value at a = 0 is w0pwa = w + wa.

    Arguments:
      w     = equation of state today.
      w0pwa = the sum w + wa, or None to derive it from w and wa.
      wa    = the slope, or None. Giving neither wa nor w0pwa selects
              constant w. Giving both requires w0pwa = w + wa within 1e-12.

    Returns:
      (w, w0pwa) as finite Python floats. The caller derives wa = w0pwa - w.

    Raises:
      ValueError for a nonfinite value or two forms that disagree.
    """
    w = _finite_real(w, "w")
    if wa is not None:
        wa = _finite_real(wa, "wa")
    if w0pwa is not None:
        w0pwa = _finite_real(w0pwa, "w0pwa")
    if w0pwa is None:
        # Constant w when wa is also None. Two finite doubles can still add
        # up to an infinity, so check the sum.
        w0pwa = w if wa is None else w + wa
        if not np.isfinite(w0pwa):
            raise ValueError(f"w + wa={w0pwa!r}. Supply finite CPL parameters.")
    # With both wa and w0pwa, the two forms must describe one CPL model. The
    # tolerance allows for the roundoff of a sum computed in another order.
    elif wa is not None and not isclose(w0pwa, w + wa, abs_tol=1e-12, rel_tol=1e-12):
        raise ValueError(
            f"w0pwa={w0pwa} conflicts with w + wa={w + wa}. Supply matching values."
        )
    slope = w0pwa - w
    if not np.isfinite(slope):
        raise ValueError(f"w0pwa - w={slope}. Supply finite CPL parameters.")
    return w, w0pwa


def _resolve_settings(
    settings,  # optional scalar controls
    grids,  # optional grid controls
    overrides,  # direct keyword overrides
):
    """Route named overrides to the two disjoint settings classes.

    dataclasses.replace returns a copy of a frozen instance with the named
    fields changed. For TableGrids the copy runs __post_init__ again, so an
    override is checked like a constructor argument.

    Arguments:
      settings  = CambSettings, or None for the defaults.
      grids     = TableGrids, or None for the defaults.
      overrides = dictionary of field names and values.

    Returns:
      (settings, grids) with the overrides applied.

    Raises:
      TypeError for a settings object of the wrong class or an unknown name.
    """
    if settings is None:
        settings = CambSettings()
    if grids is None:
        grids = TableGrids()
    if not isinstance(settings, CambSettings):
        raise TypeError(f"settings={settings!r}. Supply a CambSettings instance.")
    if not isinstance(grids, TableGrids):
        raise TypeError(f"grids={grids!r}. Supply a TableGrids instance.")
    camb_overrides = {}
    grid_overrides = {}
    for name, value in overrides.items():
        if name in _CAMB_SETTINGS_FIELDS:
            camb_overrides[name] = value
        elif name in _TABLE_GRIDS_FIELDS:
            grid_overrides[name] = value
        else:
            raise TypeError(
                f"Unknown CAMB override {name!r}. Use a CambSettings or TableGrids "
                "field. Correct its spelling or remove the override."
            )
    if camb_overrides:
        settings = replace(settings, **camb_overrides)
    if grid_overrides:
        grids = replace(grids, **grid_overrides)
    return settings, grids


# get_camb_cosmology accepts these controls as positional arguments after
# mnu, in this order, for callers that pass them that way. Names (or a
# CambSettings) are clearer. accuracy_record is not a CambSettings field.
_LEGACY_CONTROLS = (
    "AccuracyBoost",
    "kmax",
    "k_per_logint",
    "CAMBAccuracyBoost",
    "CLAccuracyBoost",
    "non_linear_emul",
    "lens_potential_accuracy",
    "halofit_version",
    "camb_grid_reference_boost",
    "explicit_accuracy",
    "pk_z_refinement",
    "accuracy_record",
    "lAccuracyBoost",
    "tau",
)


def get_camb_cosmology(
    omegam,  # total matter fraction
    omegab,  # baryon fraction
    H0,  # km/s/Mpc
    ns,  # scalar spectral index
    As_1e9,  # primordial amplitude times 10^9
    w=-1.0,
    w0pwa=None,
    mnu=0.06,
    *legacy_controls,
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
    """Run CAMB once and package the cosmology for ci.set_cosmology.

    The notebooks call this through thin wrappers that add their
    project's nuisance parameters; the cosmology itself is generic.
    CambSettings and TableGrids list every accuracy control and grid, with
    its default. run_camb computes the same tables and returns them in a
    CambRun.

    Arguments:
      omegam            = total matter density parameter Omega_m (cold dark
                          matter + baryons + massive neutrinos).
      omegab            = baryon density parameter Omega_b.
      H0                = Hubble constant in km/s/Mpc.
      ns                = scalar spectral index.
      As_1e9            = 10^9 x A_s (primordial amplitude, so ~2.1).
      w                 = dark-energy equation of state today.
      w0pwa             = w0 + wa. wa is reconstructed as w0pwa - w.
      mnu               = sum of neutrino masses in eV (one massive state).
      legacy_controls   = optional positional controls after mnu, in the
                          order of _LEGACY_CONTROLS (AccuracyBoost, kmax,
                          k_per_logint, ...). Names are clearer.
      wa                = CPL slope, equivalent to specifying w0pwa = w + wa.

      settings, grids   = optional CambSettings and TableGrids objects
                          (default: None, the class defaults).
      overrides         = any CambSettings or TableGrids field by name, such
                          as AccuracyBoost=1.3 or z_2D=...; it replaces the
                          value in settings or grids.
      boost             = optional callable boost(k, z) that returns the
                          ratio P_nonlinear/P_linear (see run_camb).
      boost_k_min, boost_k_max, boost_z_max = inclusive callback bounds,
          k in h/Mpc (default: None, the whole table).
      accuracy_record   = optional empty dictionary. Fill it from results.Params
                          and verify the requested controls in explicit mode.

    Returns:
      (log10k_interp_2D, z_interp_2D, lnPL, lnPNL, G_growth, z_growth,
       z_interp_1D, chi, omegan2, lnPL_cb): what ci.set_cosmology
      consumes, as the keywords log10k_2D, z_2D, lnP_linear,
      lnP_nonlinear, G, z_G, z_1D, chi, omegan2 and lnP_linear_cb.
      omegan2 is a float, every other entry a 1D float64 array:
        log10k_interp_2D = log10 of k in h/Mpc, n_k nodes.
        z_interp_2D      = z nodes of the power spectra, n_z2D nodes.
        lnPL, lnPNL      = ln of the linear and nonlinear P(k) in
                           (Mpc/h)^3: the (n_z2D, n_k) tables flattened
                           in Fortran (column) order, the layout the
                           compiled interface expects.
        G_growth         = G(z) = D_*(z) (1 + z) on z_growth, divided
                           by its value at z_interp_2D[-1]. n_zG
                           entries. D_*(z) = sqrt(P(k_*, z)/P(k_*, 0))
                           is the growth factor read off the
                           total-matter linear power at the one fixed
                           sub-horizon scale k_* = growth_k (0.05/Mpc by
                           default). cosmolike
                           renormalizes to D(z = 0) = 1 on its side,
                           so D_*(z) = G(z)/[(1 + z) G(0)]. Applying
                           this one scalar table at every scale is an
                           approximation wherever growth depends on k,
                           as with massive neutrinos. The full k
                           dependence stays in the P(k) tables.
        z_growth         = z nodes of G_growth: the z_interp_1D nodes
                           up to z_interp_2D[-1]. n_zG nodes.
        z_interp_1D      = z nodes of chi, n_z1D nodes.
        chi              = comoving distance in Mpc/h, n_z1D entries.
        omegan2          = omega_nu h^2 of the massive neutrinos, as
                           CAMB computed it (pars.omnuh2).
        lnPL_cb          = ln of the linear P_cb (cold dark matter +
                           baryons) in (Mpc/h)^3, laid out as lnPL.
      Halo statistics require both of the last two quantities.
      G_growth is not on the z_2D nodes: it must go to set_cosmology
      together with z_G = z_growth (set_cosmology without z_G pairs G
      with z_2D, and the size mismatch aborts the process).

    Raises:
      ValueError for an unknown nonlinear prescription, invalid sampling
      controls or disagreement with the requested explicit CAMB settings.
      TypeError for an unknown or repeated control, too many positional
      controls, or a settings object of the wrong class.
      ModuleNotFoundError without camb or packaging, and RuntimeError for
      a CAMB release outside >=1.5,<2.

    Side effects:
      Fills accuracy_record when given. A user boost can issue a
      UserWarning (see run_camb).
    """
    if len(legacy_controls) > len(_LEGACY_CONTROLS):
        raise TypeError("Too many positional CAMB controls. Use named settings.")
    # zip stops at the shorter sequence: each positional control is paired
    # with its name, and the remaining names are skipped.
    for name, value in zip(_LEGACY_CONTROLS, legacy_controls):
        if name == "accuracy_record":
            if accuracy_record is not None:
                raise TypeError("accuracy_record supplied twice. Pass it once.")
            accuracy_record = value
        elif name in overrides:
            raise TypeError(f"{name} supplied twice. Pass it once.")
        else:
            overrides[name] = value
    return _compute_camb_cosmology(
        omegam=omegam,
        omegab=omegab,
        H0=H0,
        ns=ns,
        As_1e9=As_1e9,
        w=w,
        w0pwa=w0pwa,
        wa=wa,
        mnu=mnu,
        settings=settings,
        grids=grids,
        accuracy_record=accuracy_record,
        boost=boost,
        boost_k_min=boost_k_min,
        boost_k_max=boost_k_max,
        boost_z_max=boost_z_max,
        include_background=False,
        include_unlogged_power=False,
        overrides=overrides,
    )


def run_camb(
    omegam,  # total matter fraction
    omegab,  # baryon fraction
    H0,  # km/s/Mpc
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
    """Return a read-only CambRun including background tables from one CAMB run.

    The cosmology and numerical arguments match get_camb_cosmology, but
    every control after mnu is keyword-only. CambRun.tables holds the ten
    tables of get_camb_cosmology under their raw.set_cosmology keywords.
    The arrays dz_dchi and omega_m_z use the distance redshifts z_1D.
    dz_dchi has units h/Mpc. omega_m_z is the sum of baryon, CDM and
    massive-neutrino density fractions. sigma8 is the total matter
    fluctuation at redshift zero.

    A user boost replaces CAMB's nonlinear power in one rectangle of the
    (k, z) table: the nodes with boost_k_min <= k <= boost_k_max, k in
    h/Mpc, and z <= boost_z_max. Unset bounds are 0, inf and inf, the whole
    table. boost(k, z) receives read-only float64 copies of the selected
    nodes, k [nk] in h/Mpc and z [nz], both increasing, and returns finite
    positive ratios P_nonlinear/P_linear of shape (nk, nz). On those nodes
    lnP_nonlinear = lnP_linear + ln(boost); elsewhere the CAMB nonlinear
    prediction stays. A boost requires non_linear_emul = 2. When the
    boosted power at an edge of the rectangle differs from the CAMB value
    it replaces by more than a fraction 1e-6, one UserWarning lists every
    active edge, its coordinate and its largest jump.

    Arguments:
      omegam, omegab, H0, ns, As_1e9, w, w0pwa, mnu, wa = the cosmology,
          as in get_camb_cosmology.
      settings, grids, overrides, accuracy_record = the numerical
          controls, as in get_camb_cosmology.
      boost, boost_k_min, boost_k_max, boost_z_max = the user boost and
          its inclusive bounds (see above).
      _include_unlogged_power = private switch for the DES three-point
          example. It also keeps, without logarithms, the linear P(k) at
          z = 0 [nk] and the nonlinear P(k, z) [nz, nk] in (Mpc/h)^3, and
          D(z) on z_G with D(0) = 1, in CambRun._unlogged_power. It
          requires non_linear_emul = 2 and no boost (default: False).

    Returns:
      A CambRun with read-only arrays.

    Raises:
      The errors of get_camb_cosmology.

    Side effects:
      Fills accuracy_record when given; can issue the UserWarning above.
    """
    return _compute_camb_cosmology(
        omegam=omegam,
        omegab=omegab,
        H0=H0,
        ns=ns,
        As_1e9=As_1e9,
        w=w,
        w0pwa=w0pwa,
        wa=wa,
        mnu=mnu,
        settings=settings,
        grids=grids,
        accuracy_record=accuracy_record,
        boost=boost,
        boost_k_min=boost_k_min,
        boost_k_max=boost_k_max,
        boost_z_max=boost_z_max,
        include_background=True,
        include_unlogged_power=_include_unlogged_power,
        overrides=overrides,
    )


def _boost_selection(
    boost,  # user nonlinear-to-linear ratio
    k,  # power wavenumbers in h/Mpc
    z,  # power redshifts
    k_min,  # inclusive lower wavenumber
    k_max,  # inclusive upper wavenumber
    z_max,  # inclusive redshift bound
    non_linear_emul,  # nonlinear prescription
):
    """Check the custom boost and select its inclusive rectangular support.

    It runs before CAMB, so a malformed request costs no CAMB time.

    Arguments:
      boost           = user callable, or None.
      k               = table wavenumbers in h/Mpc, increasing.
      z               = power-table redshifts, increasing from z = 0.
      k_min, k_max    = inclusive k bounds in h/Mpc, or None for 0 and inf.
      z_max           = inclusive largest redshift, or None for inf.
      non_linear_emul = nonlinear prescription. A boost requires 2.

    Returns:
      None without a boost. Otherwise (ik, iz), the integer indices of the
      selected k and z nodes. Each set is consecutive, and iz starts at the
      first redshift.

    Raises:
      ValueError for bounds without a boost, a boost with the emulator, a
      negative, nonfinite or misordered bound, or an empty selection.
    """
    if boost is None:
        if any(value is not None for value in (k_min, k_max, z_max)):
            raise ValueError("Boost bounds require boost(k, z). Supply a callable.")
        return None
    if not callable(boost) or 1 == non_linear_emul:
        raise ValueError(
            "boost must be callable and use non_linear_emul=2. "
            "Remove the conflicting nonlinear prescription or user boost."
        )
    bounds = []
    for name, value, default in (
        ("boost_k_min", k_min, 0.0),
        ("boost_k_max", k_max, np.inf),
        ("boost_z_max", z_max, np.inf),
    ):
        if value is None:
            value = default
        # +inf is a valid upper bound. _finite_real below refuses it, so it
        # is accepted here first. A lower bound must be finite.
        if (name != "boost_k_min" and isinstance(value, Real)
                and not isinstance(value, (bool, np.bool_, np.timedelta64))
                and value == np.inf):
            bounds.append(np.inf)
            continue
        value = _finite_real(value, name)
        if value < 0.0:
            raise ValueError(f"{name}={value}. Supply a nonnegative bound.")
        bounds.append(value)
    lower, upper, z_upper = bounds
    if upper < lower:
        raise ValueError("boost_k_min exceeds boost_k_max. Order the bounds.")
    # np.flatnonzero returns the indices of the True entries.
    ik = np.flatnonzero((lower <= k) & (k <= upper))
    iz = np.flatnonzero(z <= z_upper)
    if 0 == ik.size or 0 == iz.size:
        raise ValueError(
            f"Boost bounds select {ik.size} k nodes and {iz.size} z nodes. "
            "Extend the bounds to select at least one of each."
        )
    return ik, iz


def _user_ln_boost(boost, k_sub, z_sub):
    """Evaluate a positive nonlinear-to-linear ratio on a grid in h/Mpc.

    Arguments:
      boost = user callable boost(k, z).
      k_sub = selected wavenumbers in h/Mpc [nk].
      z_sub = selected redshifts [nz].

    Returns:
      ln(boost) transposed to [nz, nk], the layout of the power tables
      after reshape((nz, nk), order="F").

    Raises:
      ValueError for a result that is not a real array of shape (nk, nz)
      with finite positive entries.
    """
    # Read-only copies: the callable cannot change the tables.
    value = boost(_readonly_array(k_sub), _readonly_array(z_sub))
    try:
        result = np.asarray(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError("boost must return a real rectangular ratio array.") from exc
    if result.dtype.kind not in "iuf":
        raise ValueError(
            f"boost returned dtype {result.dtype}. Supply positive real ratios."
        )
    if result.shape != (k_sub.size, z_sub.size):
        raise ValueError(
            f"boost returned shape {result.shape}, require "
            f"({k_sub.size}, {z_sub.size}). Return one ratio per (k, z) pair."
        )
    with np.errstate(over="ignore", invalid="ignore"):
        result = np.asarray(result, dtype=np.float64)
    if not np.all(np.isfinite(result)) or np.any(result <= 0.0):
        raise ValueError("boost returned nonfinite or nonpositive ratios. Correct them.")
    return np.log(result).T


def _check_ee2_redshift_count(count):
    # EuclidEmulator::Bvec has 10 * nz rows with nz = 101 (emulator.h).
    if count > 1010:
        raise ValueError(
            f"EuclidEmulator2 received {count:,} redshifts. "
            "EuclidEmulator::Bvec holds at most 1,010 redshifts. "
            "Reduce the power-table redshift refinement.",
        )


def _euclidemu2_ln_boost(params, z, log10k):
    """Read EE2 ratios and extrapolate their logarithms onto the table grid.

    The emulator ratio is sampled at nk wavenumbers from 10^-2.0589 to
    10^0.973 h/Mpc. Its natural log is interpolated linearly in log10(k),
    extrapolated linearly above that range and set to zero (ratio one,
    the linear power) below 8.73e-3 h/Mpc.

    Arguments:
      params = EE2 cosmology: Omm, As, Omb, ns, h, mnu, w and wa.
      z      = power-table redshifts below 10, the range of the emulator.
      log10k = log10(k [h/Mpc]) of the power table [nk].

    Returns:
      ln(ratio) [nz, nk].
    """
    _check_ee2_redshift_count(np.size(z))
    import euclidemu2
    from scipy.interpolate import interp1d

    kbt, tmp_bt = euclidemu2.get_boost(
        params,
        z,
        10**np.linspace(-2.0589, 0.973, log10k.size),
    )
    bt = np.array(tmp_bt, dtype="float64")
    result = interp1d(
        np.log10(kbt),
        np.log(bt),
        axis=1,
        kind="linear",
        fill_value="extrapolate",
        assume_sorted=True,
    )(log10k)
    result[:, 8.73e-3 > 10**log10k] = 0.0
    return result


def _apply_ln_boost(lnPL, lnPNL, nz, nk, ik, iz, ln_boost):
    """Replace the supported nonlinear nodes, preserving Fortran layout.

    reshape((nz, nk), order="F") views a flat table with redshift varying
    fastest as a [nz, nk] matrix, without a copy. np.ix_(iz, ik) pairs
    every selected row with every selected column, so the assignment
    changes the whole rectangle.

    Arguments:
      lnPL, lnPNL = flat linear and nonlinear ln P tables [nz*nk].
      nz, nk      = numbers of power redshifts and wavenumbers.
      ik, iz      = indices of the selected wavenumbers and redshifts.
      ln_boost    = ln(P_nonlinear/P_linear) on the selection
                    [len(iz), len(ik)].

    Returns:
      The flat nonlinear table, redshift varying fastest.

    Side effects:
      Writes into lnPNL, whose memory the returned array shares.
    """
    linear = lnPL.reshape((nz, nk), order="F")
    nonlinear = lnPNL.reshape((nz, nk), order="F")
    nonlinear[np.ix_(iz, ik)] = linear[np.ix_(iz, ik)] + ln_boost
    return nonlinear.ravel(order="F")


def _warn_splice(lnPL, lnPNL, k, z, ik, iz, ln_boost):
    """Report a discontinuity relative to CAMB at an active splice edge.

    An edge is active when CAMB's nonlinear power continues beyond it. On
    the outermost replaced row or column, the boosted power is compared
    with the CAMB value it replaces. The fractional difference
    |exp(delta) - 1|, with delta = lnP_linear + ln(boost) - lnP_nonlinear,
    is the step left beside the untouched neighbors. The call comes before
    _apply_ln_boost, while lnPNL still holds the CAMB values.

    Arguments:
      lnPL, lnPNL = flat linear and CAMB nonlinear ln P tables.
      k, z        = table wavenumbers in h/Mpc and redshifts.
      ik, iz      = indices of the selected nodes.
      ln_boost    = ln(boost) on the selection [len(iz), len(ik)].

    Side effects:
      When a jump exceeds 1e-6, one UserWarning lists every active edge
      with its largest jump.
    """
    # ik and iz select consecutive rows and columns. Only the outermost
    # replaced nodes can touch a region still using CAMB nonlinear power.
    # iz always starts at the first redshift, so no lower-z edge exists.
    edges = []
    if 0 < ik[0]:
        edges.append(("lower k", k[ik[0]], (iz, ik[0]), ln_boost[:, 0]))
    if ik[-1] < k.size - 1:
        edges.append(("upper k", k[ik[-1]], (iz, ik[-1]), ln_boost[:, -1]))
    if iz[-1] < z.size - 1:
        edges.append(("upper z", z[iz[-1]], (iz[-1], ik), ln_boost[-1, :]))
    if not edges:
        return

    linear = lnPL.reshape((z.size, k.size), order="F")
    nonlinear = lnPNL.reshape((z.size, k.size), order="F")
    messages = []
    warn = False
    for name, coordinate, index, ratio in edges:
        delta = linear[index] + ratio - nonlinear[index]
        # expm1(x) = exp(x) - 1 keeps full precision for small x.
        with np.errstate(over="ignore"):
            maximum = float(np.max(np.abs(np.expm1(delta))))
        messages.append(
            f"{name}={coordinate:g} has maximum fractional jump {maximum:g}"
        )
        if 1.e-6 < maximum:
            warn = True
    if warn:
        warnings.warn(
            "Nonlinear boost splice at " + ", ".join(messages),
            UserWarning,
            stacklevel=4,
        )


def _check_camb_version(version):
    """Require a released CAMB version in the same range as the pip extra.

    A release candidate such as 1.5rc1 precedes 1.5. Comparing only the
    first two numbers would also admit malformed suffixes such as 1.5foo.
    The packaging library parses versions by the same rules as pip. It is
    part of the optional camb extra, so it is imported here and not at the
    top of the file: `import cosmolike_core` and the notebook utilities
    work without it.

    Arguments:
      version = the version string from the imported CAMB module.

    Raises:
      RuntimeError if the version is malformed or unsupported.
      ModuleNotFoundError if packaging is not installed.
    """
    from packaging.specifiers import SpecifierSet
    from packaging.version import InvalidVersion, Version

    # prereleases=False refuses development, alpha, beta and candidate
    # releases. A local build label, as in 1.6.7+local, is accepted.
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


def _camb_accuracy_values(pars):
    """Read the applied transfer and matter settings from a CAMBparams object.

    Arguments:
      pars = CAMBparams, before the run or as results.Params after it.

    Returns:
      Dictionary of the seven settings that explicit_accuracy checks and
      accuracy_record stores. max_eta_k is the largest k eta of the CMB
      sources.
    """
    return {
        'AccuracyBoost': float(pars.Accuracy.AccuracyBoost),
        'lAccuracyBoost': float(pars.Accuracy.lAccuracyBoost),
        'k_per_logint': int(pars.Transfer.k_per_logint),
        'kmax': float(pars.Transfer.kmax),
        'nnu': float(pars.N_eff),
        'halofit_version': pars.NonLinearModel.halofit_version,
        'max_eta_k': float(pars.max_eta_k),
    }


def _validate_explicit_camb_accuracy(
    actual,  # values read from CAMB
    expected,  # requested transfer and matter controls
    source,  # parameter object checked before or after evaluation
):
    """Refuse a change of settings while building the transfer functions.

    Arguments:
      actual   = settings read with _camb_accuracy_values.
      expected = requested settings with the same names.
      source   = "parameters" or "results.Params", printed in an error.

    Raises:
      ValueError for the first setting that differs: a text that is not
      equal or a number off by more than a relative 1e-12.
    """
    for setting, required in expected.items():
        observed = actual[setting]
        if isinstance(required, str):
            matches = observed == required
        else:
            matches = np.isclose(observed, required, rtol=1e-12, atol=0.0)
        if not matches:
            raise ValueError(
                f"CAMB {source} {setting} = {observed!r}. explicit_accuracy "
                f"requires {required!r}. Check the supplied CAMB settings."
            )


def _build_redshift_grids(
    grids,  # table and transfer redshift settings
    table_boost,  # distance-grid multiplier
    power_boost,  # dyadic power-grid multiplier
    pk_z_refinement,  # power-table-only integer refinement
):
    """Build or copy the distance, internal power and CAMB transfer grids.

    An explicit axis of grids is copied. Otherwise, at unit boosts and the
    TableGrids defaults:
      z_1D   = 1667 nodes with dz = 5/1667 below z = 5, 500 from 5 to 50.1,
               and 125 from 1070 to 1100: 2292 nodes.
      z_2D   = 175 intervals of dz = 1/35 below z = 5 and 34 up to 49.99:
               210 nodes. m, the dyadic boost factor times
               pk_z_refinement, multiplies both interval counts.
      z_camb = the same 210 nodes at every m.
    With z_power_max = z_dense_max there is no tail: z_2D has 175 m + 1
    nodes from 0 to z_dense_max, and z_camb has 176. Either way the node
    at z_dense_max appears once.

    Arguments:
      grids           = TableGrids with the counts and any explicit axes.
      table_boost     = multiplier of the distance node count.
      power_boost     = boost that selects the dyadic factor m of z_2D.
      pk_z_refinement = integer factor of m for the power tables only.

    Returns:
      (z_1D, z_2D, z_camb, z_growth) as float64 arrays. z_growth holds the
      z_1D nodes up to z_2D[-1], the redshifts of the growth table G.

    Raises:
      ValueError for a node count outside the native int range, a z_2D
      beyond a full 256-node CAMB grid, or fewer than five z_growth nodes.
    """
    if grids.z_1D is None:
        # Keep dz about 0.003 through the galaxy kernels at boost one.
        count = grids.z_distance_base + grids.z_distance_boost_nodes*table_boost
        if not np.isfinite(count) or count > 2**31 - 1:
            raise ValueError(f"Distance grid count {count} overflows. Reduce the boost.")
        tmp = int(count)
        dense_count = grids.z_distance_dense_fraction * tmp
        mid_count = grids.z_distance_mid_fraction * tmp
        cmb_count = grids.z_distance_cmb_fraction * tmp
        for node_count in (dense_count, mid_count, cmb_count):
            if not np.isfinite(node_count) or node_count > 2**31 - 1:
                raise ValueError(
                    f"Distance block has {node_count} nodes. Reduce its multiplier."
                )
        # dense_reference intervals span z_distance_reference = 3. The dense
        # block keeps that spacing up to z_dense_max: ceil(5 x 1000/3) = 1667
        # intervals at boost one.
        dense_reference = max(grids.z_distance_min_intervals, int(dense_count))
        dense_intervals = np.ceil(
            grids.z_dense_max * dense_reference / grids.z_distance_reference,
        )
        mid_count = max(grids.z_distance_min_intervals, int(mid_count))
        cmb_count = max(grids.z_distance_cmb_min_nodes, int(cmb_count))
        count = dense_intervals + mid_count + cmb_count
        if not np.isfinite(count) or not 5 <= count <= 2**31 - 1:
            raise ValueError(
                f"Distance grid has {count} nodes. Adjust the boost or node counts."
            )
        z_1D = np.concatenate(
            (
                np.linspace(
                    0.0,
                    grids.z_dense_max,
                    int(dense_intervals),
                    endpoint=False,
                ),
                np.linspace(
                    grids.z_dense_max,
                    grids.z_distance_mid_max,
                    mid_count,
                    endpoint=False,
                ),
                np.linspace(grids.z_cmb_min, grids.z_cmb_max, cmb_count),
            ),
            axis=0,
        )
    else:
        z_1D = grids.z_1D.copy()

    def power_nodes(m):
        # The join belongs to the tail, or to the dense grid when there is
        # no tail. A repeated redshift would make interpolation singular.
        dense = grids.z_dense_intervals * m
        tail = (0 if grids.z_dense_max == grids.z_power_max
                else grids.z_tail_intervals * m)
        count = dense + tail + 1
        if not 5 <= count <= 2**31 - 1:
            raise ValueError(
                f"Power redshift grid has {count} nodes. Adjust its refinement."
            )
        if not tail:
            return np.linspace(0., grids.z_power_max, dense + 1)
        return np.concatenate((
            np.linspace(0., grids.z_dense_max, dense, endpoint=False),
            np.linspace(grids.z_dense_max, grids.z_power_max, tail + 1),
        ))

    if grids.z_2D is None:
        m = int(min(
            2**np.ceil(np.log2(max(1.0, power_boost))),
            grids.max_dyadic_refinement,
        ))
        z_2D = power_nodes(m * pk_z_refinement)
    else:
        z_2D = grids.z_2D.copy()

    if grids.z_camb is not None:
        z_camb = grids.z_camb.copy()
    else:
        # Only the internal table refines. CAMB keeps its base sampling.
        z_camb = power_nodes(1)
        # A user z_2D beyond the default range gets a uniform tail of CAMB
        # redshifts, up to the CAMB limit of 256 transfer redshifts.
        if z_2D[-1] > z_camb[-1]:
            remaining = 256 - z_camb.size
            if remaining == 0:
                raise ValueError(
                    "z_2D extends beyond the 256-node CAMB grid. "
                    "Supply z_camb covering the power table."
                )
            tail = np.linspace(z_camb[-1], z_2D[-1], remaining + 1)[1:]
            # Rounding can duplicate the last node for a short extension.
            z_camb = np.unique(np.concatenate((z_camb, tail)))

    z_growth = z_1D[z_1D <= z_2D[-1]]
    if z_growth.size < 5:
        raise ValueError(
            f"z_G contains {z_growth.size} nodes. Use distance and power "
            "grids with at least five shared-range distance nodes."
        )
    return z_1D, z_2D, z_camb, z_growth


def _power_grid(grids, h, CLAccuracyBoost, AccuracyBoost, len_z_interp_2D):
    """Return the exact log10 k coordinate and both physical k conventions."""
    # Preserve the physical-k grid for the default evaluation and shift only
    # its output coordinate. An explicit grid already uses h/Mpc.
    #   default : log10_k [1/Mpc] uniform from log10k_min_mpc to
    #             log10k_max_mpc (-4.99 to 2), with k_base_nodes +
    #             k_boost_nodes x CLAccuracyBoost x AccuracyBoost nodes
    #             (1500 at unit boost). CAMB is evaluated at these k, and
    #             the returned axis is log10_k - log10(h), in h/Mpc.
    #   explicit: log10k_2D is log10(k [h/Mpc]). CAMB is evaluated at
    #             k x h in 1/Mpc, and the axis comes back unchanged.
    log10h = np.log10(h)
    if grids.log10k_2D is None:
        node_count = (
            grids.k_base_nodes + grids.k_boost_nodes*CLAccuracyBoost*AccuracyBoost
        )
        if not np.isfinite(node_count) or not 5 <= node_count <= 2**31 - 1:
            raise ValueError(
                f"k grid node count {node_count}. Reduce the boost or counts."
            )
        if int(node_count) * len_z_interp_2D > 2**31 - 1:
            raise ValueError(
                "Power-table size exceeds the native int. Reduce the counts."
            )
        log10k_mpc = np.linspace(
            grids.log10k_min_mpc,
            grids.log10k_max_mpc,
            int(node_count),
        )
        log10k_interp_2D = log10k_mpc - log10h
        with np.errstate(over="ignore", under="ignore"):
            k_grid = np.power(10.0, log10k_mpc)
    else:
        log10k_interp_2D = grids.log10k_2D.copy()
        with np.errstate(over="ignore", under="ignore"):
            k_grid = np.power(10.0, log10k_interp_2D) * h
    with np.errstate(over="ignore", under="ignore"):
        k_grid_hmpc = 10**log10k_interp_2D
    len_log10k_interp_2D = len(log10k_interp_2D)
    if len_z_interp_2D * len_log10k_interp_2D > 2**31 - 1:
        raise ValueError("Power-table size exceeds the native int. Reduce the counts.")
    for axis in (k_grid, k_grid_hmpc):
        if (not np.all(np.isfinite(axis)) or np.any(axis <= 0.0)
                or np.any(np.diff(axis) <= 0.0)):
            raise ValueError(
                "log10k_2D produces nonfinite, nonpositive or repeated k nodes. "
                "Correct the range or spacing."
            )
    # Unless a narrow grid is allowed, the axis must cover the default
    # physical range, 10^-4.99 to 100 1/Mpc, written in h/Mpc for this H0.
    # The 1e-12 margin absorbs the roundoff of the shift by log10(h).
    if not grids.allow_narrow_k_range and (
        log10k_interp_2D[0] > -4.99 - log10h + 1.e-12
        or log10k_interp_2D[-1] < 2.0 - log10h - 1.e-12
    ):
        raise ValueError(
            f"log10k_2D spans [{log10k_interp_2D[0]}, {log10k_interp_2D[-1]}]. "
            "Require the default physical-k range from 10^-4.99 to 100 1/Mpc. "
            "Supply log10(k [h/Mpc]) or set allow_narrow_k_range=True."
        )
    return log10k_interp_2D, k_grid, k_grid_hmpc


def _compute_camb_cosmology(
    *,
    omegam,
    omegab,
    H0,
    ns,
    As_1e9,
    w,
    w0pwa,
    wa,
    mnu,
    settings,
    grids,
    accuracy_record,
    boost,
    boost_k_min,
    boost_k_max,
    boost_z_max,
    include_background,
    include_unlogged_power,
    overrides,
):
    """Compute the shared CAMB power, distance and growth tables.

    get_camb_cosmology and run_camb both call this function. The arguments
    are checked before CAMB is imported, so an invalid request costs no
    CAMB time; only the result of a user boost is checked after the run.
    The steps: resolve the settings, check the cosmology, split the
    accuracy boost, build the grids, select a user boost, run CAMB, fill the
    power tables, apply a boost, then fill the growth and distance tables.

    Arguments:
      omegam, omegab, H0, ns, As_1e9, w, w0pwa, wa, mnu = the cosmology, as
          in run_camb.
      settings, grids, accuracy_record = the numerical controls, as in
          run_camb.
      boost, boost_k_min, boost_k_max, boost_z_max = the user boost and its
          bounds, as in run_camb.
      include_background = True returns a CambRun with dz_dchi, omega_m_z
                           and sigma8. False returns the tuple of
                           get_camb_cosmology.
      include_unlogged_power = keep P and D without logarithms in
          CambRun._unlogged_power.
      overrides          = dictionary of CambSettings and TableGrids fields
                           by name.

    Returns:
      The ten-entry tuple of get_camb_cosmology, or a CambRun.

    Raises:
      The errors listed in get_camb_cosmology.

    Side effects:
      Fills accuracy_record when given; a user boost can issue a
      UserWarning (_warn_splice).
    """
    settings, grids = _resolve_settings(settings, grids, overrides)
    w, w0pwa = _resolve_dark_energy(w, w0pwa, wa)
    omegam = _finite_real(omegam, "omegam")
    omegab = _finite_real(omegab, "omegab")
    H0 = _finite_real(H0, "H0")
    ns = _finite_real(ns, "ns")
    As_1e9 = _finite_real(As_1e9, "As_1e9")
    mnu = _finite_real(mnu, "mnu")
    tau = _finite_real(settings.tau, "tau")
    n_eff = _finite_real(settings.n_eff, "n_eff")
    growth_k = _finite_real(settings.growth_k, "growth_k")
    k_eta_fac = _finite_real(settings.k_eta_fac, "k_eta_fac")
    lens_k_eta_reference = _finite_real(
        settings.lens_k_eta_reference, "lens_k_eta_reference",
    )
    lmax = _integer(settings.lmax, "lmax", 2)
    lens_margin = _integer(settings.lens_margin, "lens_margin", 0)
    num_massive_neutrinos = _integer(
        settings.num_massive_neutrinos, "num_massive_neutrinos", 0,
    )
    if lmax + lens_margin > 2**31 - 1:
        raise ValueError("lmax + lens_margin exceeds the signed int. Reduce the counts.")
    if n_eff < 0.0 or growth_k <= 0.0 or k_eta_fac <= 0.0 or lens_k_eta_reference <= 0.0:
        raise ValueError(
            "Require n_eff >= 0 and positive growth_k, k_eta_fac and "
            "lens_k_eta_reference. Correct the CAMB settings."
        )
    if mnu > 0.0 and (num_massive_neutrinos == 0 or n_eff == 0.0):
        raise ValueError(
            "Positive mnu requires positive n_eff and num_massive_neutrinos. "
            "Supply consistent neutrino settings."
        )
    for name in ("explicit_accuracy", "want_cls"):
        value = getattr(settings, name)
        if not isinstance(value, (bool, np.bool_)):
            raise ValueError(f"{name}={value!r}. Supply a Boolean.")
    halofit_version = settings.halofit_version
    if not isinstance(halofit_version, str) or not halofit_version:
        raise ValueError("halofit_version must name a CAMB nonlinear model. Supply text.")
    explicit_accuracy = settings.explicit_accuracy
    non_linear_emul = settings.non_linear_emul
    if include_unlogged_power and (non_linear_emul != 2 or boost is not None):
        raise ValueError("Unlogged powers require CAMB nonlinear mode without a boost.")
    lens_potential_accuracy = _finite_real(
        settings.lens_potential_accuracy, "lens_potential_accuracy",
    )
    AccuracyBoost = _finite_real(settings.AccuracyBoost, "AccuracyBoost")
    CAMBAccuracyBoost = _finite_real(settings.CAMBAccuracyBoost, "CAMBAccuracyBoost")
    lAccuracyBoost = _finite_real(settings.lAccuracyBoost, "lAccuracyBoost")
    CLAccuracyBoost = _finite_real(settings.CLAccuracyBoost, "CLAccuracyBoost")
    kmax = _finite_real(settings.kmax, "kmax")
    camb_grid_reference_boost = _finite_real(
        settings.camb_grid_reference_boost, "camb_grid_reference_boost",
    )
    k_per_logint = _integer(settings.k_per_logint, "k_per_logint", 0)
    pk_z_refinement = _integer(settings.pk_z_refinement, "pk_z_refinement", 1)
    if not 0 < omegab < omegam:
        raise ValueError(
            f"Matter densities omegab={omegab!r}, omegam={omegam!r}. Require "
            "0 < omegab < omegam. Correct the cosmology input."
        )
    for label, value in (("H0", H0), ("ns", ns), ("As_1e9", As_1e9)):
        if value <= 0:
            raise ValueError(
                f"Invalid {label}={value!r}. Require a positive value. "
                "Correct the cosmology input."
            )
    if H0 < 1.0:
        raise ValueError(f"H0={H0}. Supply at least 1 km/s/Mpc.")
    if tau < 0:
        raise ValueError("The optical depth tau must be nonnegative.")
    if mnu < 0:
        raise ValueError(
            f"Invalid mnu={mnu!r}. Require nonnegative neutrino mass. "
            "Correct the cosmology input."
        )
    if lens_potential_accuracy < 0:
        raise ValueError(
            f"Invalid lens_potential_accuracy={lens_potential_accuracy!r}. "
            "Require a finite nonnegative value. Correct the CAMB setting."
        )
    if (isinstance(non_linear_emul, bool) or not isinstance(non_linear_emul, Integral)
            or non_linear_emul not in (1, 2)):
        raise ValueError(
            f"Unknown non_linear_emul={non_linear_emul!r}. "
            "Use integer 1 for EuclidEmulator2 or 2 for CAMB."
        )
    for label, value in (
        ("AccuracyBoost", AccuracyBoost),
        ("CAMBAccuracyBoost", CAMBAccuracyBoost),
        ("lAccuracyBoost", lAccuracyBoost),
        ("CLAccuracyBoost", CLAccuracyBoost),
        ("kmax", kmax),
        ("camb_grid_reference_boost", camb_grid_reference_boost),
    ):
        if 0 >= value:
            raise ValueError(f"Invalid {label}={value!r}. Use a positive finite value.")
    if accuracy_record is not None:
        if type(accuracy_record) is not dict or accuracy_record:
            raise ValueError(
                "accuracy_record must be a fresh empty dict. Pass {} to "
                "record the CAMB settings from results.Params."
            )
    # Checking the controls is independent of whether the notebook saves them.
    # max_eta_k below repeats CAMB's own rule (CambSettings, CMB part).
    if explicit_accuracy:
        expected_settings = {
            "AccuracyBoost": CAMBAccuracyBoost,
            "lAccuracyBoost": lAccuracyBoost,
            "k_per_logint": k_per_logint,
            "kmax": kmax,
            "nnu": n_eff,
            "halofit_version": halofit_version,
            "max_eta_k": max(
                (lmax + lens_margin) * k_eta_fac,
                lens_k_eta_reference * lens_potential_accuracy,
            ),
        }

    h = H0/100.0
    As = 1e-9*As_1e9
    wa = w0pwa - w
    try:
        omegabh2 = omegab*h**2
        # Massive-neutrino share at the specified N_eff, in omega_nu h^2.
        neutrino_h2 = (mnu*(n_eff/3)**0.75)/94.0708
        omegach2 = (omegam - omegab)*h**2 - neutrino_h2
    except OverflowError as exc:
        raise ValueError(
            f"H0={H0} or densities produce overflowing physical densities. "
            "Supply finite physical density parameters."
        ) from exc
    if not np.isfinite(omegabh2) or not np.isfinite(omegach2) or omegach2 <= 0:
        raise ValueError(
            f"Cold-matter density omega_c h^2={omegach2!r}. Require a positive "
            "finite value. Reduce mnu or increase omegam."
        )

    # the overall boost hands one third of its excess over 1 to the
    # CAMB side (AccuracyBoost = 4 doubles it). the CAMB-side settings
    # then scale together
    if explicit_accuracy:
        if 1.0 != AccuracyBoost:
            raise ValueError("Explicit CAMB settings require AccuracyBoost=1.")
        table_boost = CLAccuracyBoost
    else:
        CAMBAccuracyBoost = CAMBAccuracyBoost*(1.0 + (AccuracyBoost-1.0)/3.0)
        lens_potential_accuracy = lens_potential_accuracy*CAMBAccuracyBoost
        grid_boost_delta = CAMBAccuracyBoost - camb_grid_reference_boost
        if not np.isfinite(30*grid_boost_delta):
            raise ValueError("Scaled CAMB grid boost overflows. Reduce AccuracyBoost.")
        kmax = kmax*(1.0 + 3*grid_boost_delta)
        if k_per_logint > 0:
            k_per_logint = int(k_per_logint) + int(30*grid_boost_delta)
            if not 1 <= k_per_logint <= 2**31 - 1:
                raise ValueError(
                    f"Scaled k_per_logint={k_per_logint}. Choose a positive "
                    "integer sampling count within the signed int range."
                )
        table_boost = CAMBAccuracyBoost
        if 0 >= kmax or not np.isfinite(kmax):
            raise ValueError(
                f"Scaled CAMB grid has kmax={kmax} and k_per_logint={k_per_logint}. "
                "Increase CAMBAccuracyBoost or supply positive explicit settings."
            )

    if not np.isfinite(lens_potential_accuracy):
        raise ValueError("Scaled lens_potential_accuracy overflows. Reduce the boost.")
    if table_boost < 0.4 or not np.isfinite(table_boost):
        raise ValueError(
            f"CosmoLike table boost={table_boost!r}. Require at least 0.4 "
            "for the redshift and k grids. Increase the accuracy boost."
        )

    power_boost = CLAccuracyBoost*AccuracyBoost
    if not np.isfinite(power_boost):
        raise ValueError("Scaled power grid boost overflows. Reduce the boost factors.")
    (
        z_interp_1D,
        z_interp_2D,
        z_interp_2D_camb,
        z_growth,
    ) = _build_redshift_grids(
        grids=grids,
        table_boost=table_boost,
        power_boost=power_boost,
        pk_z_refinement=pk_z_refinement,
    )
    if non_linear_emul == 1:
        _check_ee2_redshift_count(np.count_nonzero(z_interp_2D < 10.0))
    len_z_interp_2D = len(z_interp_2D)

    log10k_interp_2D, k_grid, k_grid_hmpc = _power_grid(
        grids, h, CLAccuracyBoost, AccuracyBoost, len_z_interp_2D,
    )
    len_log10k_interp_2D = len(log10k_interp_2D)
    # CAMB extrapolates P(k) beyond its computed range up to extrap_kmax in
    # 1/Mpc. It must cover the last physical k node and growth_k.
    if settings.extrap_kmax is None:
        extrap_kmax = 2.5e2*table_boost
        if grids.log10k_2D is not None:
            extrap_kmax = max(extrap_kmax, 1.01*k_grid[-1])
    else:
        extrap_kmax = _finite_real(settings.extrap_kmax, "extrap_kmax")
    if not np.isfinite(extrap_kmax) or extrap_kmax < max(k_grid[-1], growth_k):
        raise ValueError(
            f"extrap_kmax={extrap_kmax}. Extend to cover the last physical k "
            f"node {k_grid[-1]} and growth_k={growth_k}."
        )
    boost_selection = _boost_selection(
        boost=boost,
        k=k_grid_hmpc,
        z=z_interp_2D,
        k_min=boost_k_min,
        k_max=boost_k_max,
        z_max=boost_z_max,
        non_linear_emul=non_linear_emul,
    )

    # CAMB belongs to the optional camb extra of the pip package. Importing
    # it here, and not at the top of the file, keeps `import cosmolike_core`
    # working without it.
    try:
        import camb
        from camb import model
        _check_camb_version(getattr(camb, "__version__", None))
    except ModuleNotFoundError as exc:
        # exc.name is the module that failed to import. Only a missing
        # optional extra gets the install hint. The bare raise below passes
        # any other missing module on unchanged.
        if exc.name in ("camb", "packaging"):
            raise ModuleNotFoundError(
                f"Missing {exc.name} for CAMB calculation. "
                "Install 'cosmolike-core[camb]' with pip.",
                name=exc.name,
            ) from exc
        raise

    # only P(k), distances, the growth factor and, for run_camb, H(z),
    # Omega(z) and sigma8 are read from this run: the default lmax = 10
    # keeps the CMB part minimal and tau (reionization) enters none of
    # them. nnu = standard_neutrino_neff = n_eff (3.046 by default: all
    # standard neutrinos, no extra radiation) with num_massive_neutrinos
    # states (one by default) is the neutrino content omegach2 assumes.
    # CAMB converts mnu with its own constants, so pars.omnuh2 differs
    # slightly from that share
    pars = camb.set_params(
        H0=H0,
        ombh2=omegabh2,
        omch2=omegach2,
        mnu=mnu,
        omk=0,
        tau=tau,
        As=As,
        ns=ns,
        halofit_version=halofit_version,
        lmax=lmax,
        AccuracyBoost=CAMBAccuracyBoost,
        lens_potential_accuracy=lens_potential_accuracy,
        num_massive_neutrinos=num_massive_neutrinos,
        nnu=n_eff,
        standard_neutrino_neff=n_eff,
        accurate_massive_neutrino_transfers=False,
        neutrino_hierarchy="degenerate",
        MassiveNuMethod="Nu_best",
        meffsterile=0.0,
        TCMB=2.7255,
        bbn_predictor="PRIMAT_Yp_DH_ErrorMC_2021.dat",
        Alens=1.0,
        recombination_model="Recfast",
        reionization_model="TanhReionization",
        initial_power_model="InitialPowerLaw",
        lSampleBoost=1.0,
        lAccuracyBoost=lAccuracyBoost,
        DoLateRadTruncation=True,
        lens_margin=lens_margin,
        k_eta_fac=k_eta_fac,
        lens_k_eta_reference=lens_k_eta_reference,
        k_per_logint=k_per_logint,
        kmax=kmax,
        WantCls=settings.want_cls,
    )
    # CAMB 1.6.5 sends an explicit non_linear_model to the NonLinear
    # switch. Its default Halofit class already accepts halofit_version.
    if not isinstance(pars.NonLinearModel, camb.nonlinear.Halofit):
        raise RuntimeError("CosmoLike requires CAMB's Halofit nonlinear model")
    # PPF dark-energy perturbations stay stable when w(a) crosses -1
    pars.set_dark_energy(
        w=w,
        wa=wa,
        dark_energy_model='ppf',
    )
    pars.NonLinear = model.NonLinear_both
    # set_matter_power resets k_per_logint to its own default unless it
    # is passed again here
    pars.set_matter_power(
        redshifts=z_interp_2D_camb,
        kmax=kmax,
        k_per_logint=k_per_logint,
        silent=True,
    )

    if explicit_accuracy:
        _validate_explicit_camb_accuracy(
            actual=_camb_accuracy_values(pars),
            expected=expected_settings,
            source="parameters",
        )

    results = camb.get_results(pars)

    if explicit_accuracy or accuracy_record is not None:
        resolved_settings = _camb_accuracy_values(results.Params)
        if explicit_accuracy:
            _validate_explicit_camb_accuracy(
                actual=resolved_settings,
                expected=expected_settings,
                source="results.Params",
            )

    # hubble_units=False and k_hunit=False: the interpolators take k
    # in 1/Mpc and return P in Mpc^3. the h conversions happen when
    # the tables are filled
    PKL  = results.get_matter_power_interpolator(
        var1="delta_tot",
        var2="delta_tot",
        nonlinear=False,
        extrap_kmax=extrap_kmax,
        hubble_units = False,
        k_hunit = False,
    )
    # the matter without the massive neutrinos, which free-stream out
    # of halos: sigma(M) of the cb halo field integrates this spectrum
    PKL_cb = results.get_matter_power_interpolator(
        var1="delta_nonu",
        var2="delta_nonu",
        nonlinear=False,
        extrap_kmax=extrap_kmax,
        hubble_units=False,
        k_hunit=False,
    )
    PKNL = results.get_matter_power_interpolator(
        var1="delta_tot",
        var2="delta_tot",
        nonlinear=True,
        extrap_kmax=extrap_kmax,
        hubble_units=False,
        k_hunit=False,
    )

    # PKL.P(z, k) evaluates the interpolator on the full z x k grid at
    # once and returns a 2D table. flatten(order='F') serializes it
    # column by column (Fortran order), the memory layout the compiled
    # interface expects. The added log((H0/100)^3) converts P(k) from
    # Mpc^3 to (Mpc/h)^3.
    lnPL = np.log(PKL.P(z_interp_2D, k_grid).flatten(order="F")) + np.log(
        (H0/100.0)**3,
    )
    lnPL_cb = np.log(PKL_cb.P(z_interp_2D, k_grid).flatten(order="F"))
    lnPL_cb = lnPL_cb + np.log((H0/100.0)**3)
    nonlinear_power = PKNL.P(z_interp_2D, k_grid)
    lnPNL = np.log(nonlinear_power.flatten(order="F")) + np.log((H0/100.0)**3)
    if not include_unlogged_power:
        del nonlinear_power

    # EuclidEmulator2 covers z < 10; above it the CAMB nonlinear power
    # stays. A user boost replaces only its selected rectangle.
    if 1 == non_linear_emul:
        params = {
            "Omm": omegam,
            "As": As,
            "Omb": omegab,
            "ns": ns,
            "h": H0/100.,
            "mnu": mnu,
            "w": w,
            "wa": wa,
        }
        iz = np.flatnonzero(10.0 > z_interp_2D)
        ik = np.arange(len_log10k_interp_2D)
        ln_boost = _euclidemu2_ln_boost(params, z_interp_2D[iz], log10k_interp_2D)
    elif boost_selection is not None:
        ik, iz = boost_selection
        ln_boost = _user_ln_boost(boost, k_grid_hmpc[ik], z_interp_2D[iz])
        _warn_splice(lnPL, lnPNL, k_grid_hmpc, z_interp_2D, ik, iz, ln_boost)

    if 1 == non_linear_emul or boost_selection is not None:
        lnPNL = _apply_ln_boost(
            lnPL,
            lnPNL,
            len_z_interp_2D,
            len_log10k_interp_2D,
            ik,
            iz,
            ln_boost,
        )

    # growth factor G(z) = D_*(z) (1 + z), with
    # D_*(z) = sqrt(P(k_*, z)/P(k_*, 0)) read off the total-matter
    # linear P at the one fixed sub-horizon scale k_* = 0.05/Mpc, where
    # P grows as D^2. Same expression as the likelihoods
    # (likelihood/_cosmolike_prototype_base.py).
    #
    # k_* lies well inside the horizon on purpose: at 5e-4/Mpc, about
    # 2 H0/c, CAMB's dark-energy perturbations change the growth at
    # w != -1 (see the likelihoods' comment).
    #
    # One scalar growth table applied at every scale is an approximation
    # wherever growth depends on k (massive neutrinos suppress it below
    # their free-streaming scale). The halo statistics of the cb field
    # read the separate P_cb table instead of rescaling this one.
    #
    # The table is sampled on the dense 1D grid, cut where the 2D grid
    # (the z range of PKL) ends. Cosmolike reads G linearly in z. On the
    # 2D grid (dz ~ 0.03) that read would miss D by up to 9e-5 and the
    # growth rate (the slope of the table) by 1%. PKL is a spline in z
    # through CAMB's transfer redshifts, so the extra nodes ask CAMB for
    # no extra redshifts.
    power_ratio = PKL.P(z_growth, growth_k)/PKL.P(0, growth_k)
    growth = np.sqrt(power_ratio)
    G_growth = growth*(1 + z_growth)
    # the table is divided by G at the last 2D node, z_interp_2D[-1]
    # (49.99 by default), at or just above the last z_growth node.
    # cosmolike divides by G(z = 0) on its side, so D(z = 0) = 1
    # whatever this constant is
    z_norm = z_interp_2D[-1]
    power_ratio_norm = PKL.P(z_norm, growth_k)/PKL.P(0, growth_k)
    G_growth = G_growth/(np.sqrt(power_ratio_norm)*(1 + z_norm))

    # CAMB returns Mpc. multiplying by h gives Mpc/h
    chi = results.comoving_radial_distance(z_interp_1D) * (H0/100.)

    # omega_nu h^2 as CAMB set it from mnu (one massive state)
    omegan2 = float(pars.omnuh2)

    values = (
        log10k_interp_2D,
        z_interp_2D,
        lnPL,
        lnPNL,
        G_growth,
        z_growth,
        z_interp_1D,
        chi,
        omegan2,
        lnPL_cb,
    )

    if not include_background:
        if accuracy_record is not None:
            accuracy_record.update(resolved_settings)
        return values

    # H(z) in km/s/Mpc over c h, with c in km/s, gives dz/dchi in h/Mpc.
    # Omega_m(z) sums baryons, cold dark matter and massive neutrinos.
    dz_dchi = results.hubble_parameter(z_interp_1D) / (299792.458 * h)
    omega_m_z = np.zeros_like(z_interp_1D)
    for species in ("baryon", "cdm", "nu"):
        omega_m_z += results.get_Omega(species, z_interp_1D)

    unlogged_power = None
    if include_unlogged_power:
        # The three-point constructor consumes P rather than ln P, and D
        # normalized at the first distance node rather than G.
        growth_power = PKL.P(z_growth, growth_k)
        unlogged_power = dict(
            p_linear0=PKL.P(0.0, k_grid) * h**3,
            p_nonlinear=nonlinear_power * h**3,
            growth=np.sqrt(growth_power / growth_power[0]),
        )
    run = CambRun(
        omegam=omegam,
        omegab=omegab,
        H0=H0,
        tables=dict(zip(_CAMB_TABLE_KEYS, values, strict=True)),
        dz_dchi=dz_dchi,
        omega_m_z=omega_m_z,
        sigma8=float(results.get_sigma8_0()),
        allow_narrow_k_range=grids.allow_narrow_k_range,
        _unlogged_power=unlogged_power,
    )
    if accuracy_record is not None:
        accuracy_record.update(resolved_settings)
    return run
