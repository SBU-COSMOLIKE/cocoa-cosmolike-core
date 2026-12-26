"""Check direct BiHalofit point queries through the installed standalone wheel.

The Python fit supplies the reference value at each triangle and redshift.
Its prepared one-dimensional curves enter the native model through the same
dictionary a Cobaya producer returns. Small analytic inputs keep this a
pointwise regression check rather than a survey calculation.
"""

from decimal import Decimal, localcontext
from types import SimpleNamespace

import numpy as np
import pytest

import cosmolike_core as cl
from cosmolike_core.theory.bihalofit.model import (
    BiHalofit,
    BiHalofitProducer,
    _linear_power_gap,
)


@pytest.fixture
def notebook():
    """Expose the copying three-point model interface of the installed wheel."""
    cl.initialize(1)
    return cl.raw.threepcf.notebook


def _case(amplitude=1.0):
    """Prepare one reference fit and its matching native model inputs.

    Arguments:
      amplitude = multiplier of the present-day linear power spectrum.

    Returns:
      (reference, inputs) = Python BiHalofit model and native keyword inputs.
    """
    redshift = np.linspace(start=0.0, stop=1.0, num=9)
    wave = np.geomspace(start=1.0e-5, stop=1.0e3, num=65)
    linear = amplitude * 2.0e4 * wave / (1.0 + (wave / 0.15)**2)**1.8
    growth = 1.0 / (1.0 + redshift)
    matter = np.full(shape=redshift.shape, fill_value=0.3)
    fit_z = np.linspace(start=0.0, stop=1.0, num=9)
    variance = {
        "z": fit_z,
        "rnl": 3.0 - 0.6 * fit_z,
        "neff": -2.0 + 0.1 * fit_z,
        "sigma8": 0.8 / (1.0 + fit_z),
    }
    tables = {
        "k": wave,
        "p_linear0": linear,
        "z": redshift,
        "growth": growth,
        "omega_m_z": matter,
        "ns": 0.965,
        "sigma8": 0.8,
    }
    reference = BiHalofit(
        **tables,
        variance=variance,
        table_boost=2,
    )
    producer = BiHalofitProducer(
        z=np.linspace(start=0.0, stop=1.0, num=4),
        logk=np.linspace(start=-16.0, stop=12.0, num=4),
        logu=np.linspace(start=-24.5, stop=0.0, num=4),
        v=np.linspace(start=0.0, stop=1.0, num=4),
        boost=1,
        baseline_mode="fit",
        use_native_table=False,
    )
    baseline = producer.prepare(
        tables=tables,
        variance=variance,
        table_boost=2,
        native_input_hash=False,
    )["native"]
    inputs = {
        "k": wave,
        "p_linear0": linear,
        "z": redshift,
        "p_nonlinear": growth[:, None]**2 * linear[None, :],
        "chi": 2000.0 * redshift,
        "dz_dchi": np.full(shape=redshift.shape, fill_value=1.0 / 2000.0),
        "growth": growth,
        "sources": (redshift * (1.0 - redshift))[None, :],
        "omega_m": 0.3,
        "sigma8": 0.8,
        "baseline": baseline,
        "omega_m_z": matter,
        "los_zmin": 0.02,
        "nlos": 8,
        "kernel_nz": 16,
        "table_boost": 1,
    }
    return reference, inputs


def _compare(reference, owner):
    """Compare arbitrary redshifts, squeezed shapes and both power tails.

    Arguments:
      reference = Python fit built from the supplied one-dimensional curves.
      owner     = native model holding its own copy of those curves.

    Returns:
      actual = 1D native B values in (Mpc/h)^6, one per test triangle.
    """
    ratio = np.exp(-24.0)
    cases = (
        (1.0e-6, 1.0, 0.0, 0.0),
        (0.1, ratio, 0.0, 0.17),
        (0.1, ratio, 0.7, 0.5),
        (1.0, 0.03, 1.0, 0.83),
        (1.0e4, 1.0, 0.0, 1.0),
    )
    sides = np.empty(shape=(len(cases), 3), dtype=np.float64)
    redshifts = np.empty(shape=len(cases), dtype=np.float64)
    for index, (middle, side_ratio, gap_ratio, redshift) in enumerate(cases):
        short = middle * side_ratio
        sides[index] = (short, middle, middle + gap_ratio * short)
        redshifts[index] = redshift
    expected = reference.evaluate(
        k1=sides[:, 0],
        k2=sides[:, 1],
        k3=sides[:, 2],
        z=redshifts,
    )
    actual = owner.matter_notebook(sides=sides, redshifts=redshifts)
    np.testing.assert_allclose(actual, expected, rtol=1.0e-9, atol=0.0)
    return actual


def test_fit_matches_python_and_keeps_two_models_independent(notebook):
    """A second fit owner cannot replace the first model's prepared curves."""
    first_reference, first_inputs = _case(amplitude=1.0)
    second_reference, second_inputs = _case(amplitude=1.2)
    first = notebook.PhysicsModelWithBispectrum(**first_inputs)
    first_values = _compare(first_reference, first)
    second = notebook.PhysicsModelWithBispectrum(**second_inputs)
    second_values = _compare(second_reference, second)
    assert np.any(first_values != second_values)
    np.testing.assert_array_equal(_compare(first_reference, first), first_values)


def test_fit_domain_error_and_clamp(notebook):
    """The stored domain refuses outside points or evaluates at its edge."""
    reference, inputs = _case()
    short_axis = np.linspace(start=0.0, stop=0.8, num=4)
    baseline = {**inputs["baseline"], "z": short_axis, "clamp": 0}
    owner = notebook.PhysicsModelWithBispectrum(
        **{**inputs, "baseline": baseline},
    )
    with pytest.raises(ValueError, match="declared table domain"):
        owner.matter_notebook(sides=[[0.2, 0.2, 0.2]], redshifts=[0.9])
    clamped = notebook.PhysicsModelWithBispectrum(
        **{**inputs, "baseline": {**baseline, "clamp": 1}},
    )
    actual = clamped.matter_notebook(sides=[[0.2, 0.2, 0.2]], redshifts=[0.9])
    expected = reference.evaluate(k1=0.2, k2=0.2, k3=0.2, z=0.8)
    np.testing.assert_allclose(actual, [expected], rtol=1.0e-9, atol=0.0)


@pytest.mark.parametrize(
    "problem, match",
    [
        ("missing", "fit fields"),
        ("mode", "fit fields"),
        ("axis", "uniform"),
        ("radius", "positive radius"),
        ("slope", "finite"),
        ("length", "fit curves"),
    ],
)
def test_fit_rejects_malformed_native_dictionary(notebook, problem, match):
    """Malformed curves fail at construction before any matter query."""
    unused, inputs = _case()
    baseline = dict(inputs["baseline"])
    if "missing" == problem:
        del baseline["linear_logp"]
    elif "mode" == problem:
        baseline["mode"] = "table"
    elif "axis" == problem:
        fit_z = baseline["fit_z"].copy()
        fit_z[1] += 0.01
        baseline["fit_z"] = fit_z
    elif "radius" == problem:
        radius = baseline["radius"].copy()
        radius[1] = 0.0
        baseline["radius"] = radius
    elif "slope" == problem:
        baseline["low_slope"] = np.inf
    else:
        baseline["growth"] = baseline["growth"][:-1].copy()
    with pytest.raises(ValueError, match=match):
        notebook.PhysicsModelWithBispectrum(
            **{**inputs, "baseline": baseline},
        )


@pytest.mark.parametrize("signed", [0, 1])
def test_prepared_fit_reports_finite_nonpositive_baseline(notebook, signed):
    """Finite zero B rejects a projected grid with either baseline convention."""
    _, inputs = _case()
    baseline = inputs["baseline"]
    # Large q suppresses both halo terms when the linear powers underflow.
    baseline["radius"] = np.full_like(baseline["radius"], 1.0e100)
    baseline["linear_logp"] = np.full_like(baseline["linear_logp"], -1000.0)
    baseline["low_slope"] = baseline["high_slope"] = 0.0
    owner = notebook.PhysicsModelWithBispectrum(**inputs)
    with pytest.raises(ValueError, match="non-positive projected baseline") as error:
        owner.projection_grid_notebook(
            bins=[0, 0, 0],
            settings=dict(ell_min=20.0, ell_max=40.0, epmu=0.005, nr=4, nu=4,
                          nv=5, np=4, signed_baseline=signed,
                          prepare_multipoles=0),
        )
    assert "BiHalofit matter bispectrum" in str(error.value)
    assert "signed_baseline=1" not in str(error.value)


def _decimal_piecewise_power(
    curve,  # log-k knots, log-power samples and exterior slopes
    wave,  # one binary64 wavenumber whose exact value enters the reference
):
    """Evaluate the declared log-linear spectrum with Decimal arithmetic.

    Arguments:
      curve = knot coordinates, samples and distinct exterior slopes.
      wave  = positive binary64 k in h/Mpc.

    Returns:
      power = high-precision P(k) on the same piecewise log-linear curve.
    """
    knots = []
    values = []
    for knot in curve.x:
        knots.append(Decimal.from_float(float(knot)))
    for value in curve.y:
        values.append(Decimal.from_float(float(value)))
    log_wave = Decimal.from_float(float(wave)).ln()
    if log_wave < knots[0]:
        slope = Decimal.from_float(float(curve.low_slope))
        log_power = values[0] + slope * (log_wave - knots[0])
    elif log_wave > knots[-1]:
        slope = Decimal.from_float(float(curve.high_slope))
        log_power = values[-1] + slope * (log_wave - knots[-1])
    else:
        for index in range(len(knots) - 1):
            if log_wave <= knots[index + 1]:
                slope = (values[index + 1] - values[index]) / (
                    knots[index + 1] - knots[index]
                )
                log_power = values[index] + slope * (log_wave - knots[index])
                break
    return log_power.exp()


def test_linear_power_gap_against_decimal_piecewise_reference():
    """Resolved tiny gaps use the correct slope on each side of every knot."""
    curve = SimpleNamespace(
        x=np.array([-1.0, 0.0, 1.0]),
        y=np.array([0.0, 0.3, 0.1]),
        low_slope=-0.7,
        high_slope=0.8,
    )
    ratio = float(np.exp(-24.0))
    near_low = np.exp(-1.0) * (1.0 - 0.25 * ratio)
    near_middle = 1.0 - 0.25 * ratio
    near_high = np.exp(1.0) * (1.0 - 0.25 * ratio)
    middle = np.array([
        1.0,
        np.exp(-2.0),
        np.exp(2.0),
        near_low,
        near_middle,
        near_high,
    ])
    long = middle * (1.0 + ratio)
    long[0] = middle[0]
    with localcontext() as context:
        context.prec = 70
        power = []
        expected = []
        for first, second in zip(middle, long):
            first_power = _decimal_piecewise_power(curve=curve, wave=first)
            second_power = _decimal_piecewise_power(curve=curve, wave=second)
            power.append(float(first_power))
            expected.append(float(first_power - second_power))
    actual = _linear_power_gap(
        curve=curve,
        k=middle,
        long=long,
        power=np.asarray(power),
    )
    np.testing.assert_array_equal(actual[0], 0.0)
    np.testing.assert_allclose(actual[1:], expected[1:], rtol=1.0e-9, atol=0.0)
