"""Check how the emulator comparison and the N-models check choose points.

The tests use toy models and toy configurations (no CAMB, no compiled
interface), so they run in seconds:
  - test_window_draws_keep_failures: the sigma8 window keeps the first
    n_models candidates inside it, counts the others as discarded, and
    keeps a point whose evaluation failed (nonfinite likelihood or
    sigma8, an exception), so the scoring run records the failure;
  - test_window_draws_cap: a window no candidate enters stops after
    20 n_models candidates;
  - test_focused_redraws_stay_inside: Gaussian redraws of focused points
    lie inside the prior box, omegabh2 < 0.035 and the emulator support
    cuts written as prior lambdas;
  - test_nmodels_box_override_skips_unsampled: a box override for a
    parameter the example fixes, or gives a Gaussian prior, is skipped,
    and the overridden box is the one drawn from;
  - test_nmodels_current_info_keeps_example_settings: the ordinary side
    of the current-prior N-models check is the example as its samplers
    run it (its CAMB settings and its IA model); only the pushed side
    adds the high-accuracy settings, never lowering a CAMB control.

Run this file with pytest from the activated Cocoa environment.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from cobaya.yaml import yaml_dump

from shared_test_units import (
    CocoaTestHarness,
    _inside_sigma8_window,
    _matter_emulator_focused_redraws,
    _matter_emulator_window_draws,
)

WINDOW = (0.6, 1.0)


class ToyModel:
    """A stand-in for a Cobaya model whose point carries its own result.

    The point's "s8" entry is the sigma8 the evaluation reports, "loglike"
    (default 0) its log-likelihood; "fail" makes the evaluation raise, and
    "no_derived" returns no derived values, as Cobaya does at a point
    outside the prior.
    """

    parameterization = SimpleNamespace(derived_params=lambda: {"sigma8": None})

    def logposterior(
        self,
        params_values,  # sampled parameter values
        cached,  # allow use of the previous Cobaya result
    ):
        if params_values.get("fail"):
            raise RuntimeError("toy evaluation failure")
        derived = [] if params_values.get("no_derived") else [params_values["s8"]]
        return SimpleNamespace(loglike=params_values.get("loglike", 0.0), derived=derived)


def test_window_draws_keep_failures():
    """Kept: inside points and failures; discarded: finite points outside."""
    model = ToyModel()
    candidates = [
        {"s8": 0.5},
        {"s8": 0.7},
        {"s8": np.nan},
        {"s8": 1.2},
        {"s8": 0.8, "loglike": -np.inf},
    ]
    extra = {
        5: {"s8": 1.01},
        6: {"s8": 0.9, "fail": True},
        7: {"s8": 0.0, "no_derived": True},
        8: {"s8": 0.6},
    }
    kept, discarded = _matter_emulator_window_draws(
        candidates,
        lambda index: extra[index],
        lambda point: _inside_sigma8_window(
            model,
            point,
            WINDOW,
        ),
        n_models=6,
    )
    assert 0.7 == kept[0]["s8"]
    assert np.isnan(kept[1]["s8"])
    assert kept[2]["loglike"] == -np.inf
    assert kept[3].get("fail") and kept[4].get("no_derived")
    assert 0.6 == kept[5]["s8"]
    assert 3 == discarded


def test_window_draws_cap():
    """No candidate inside the window: ValueError after 20 n_models draws."""
    calls = []

    def draw(index):
        calls.append(index)
        return {"s8": 2.0}

    with pytest.raises(
        ValueError,
        match="random draws have CAMB sigma8 inside the window",
    ):
        _matter_emulator_window_draws(
            [],
            draw,
            lambda point: _inside_sigma8_window(
                ToyModel(),
                point,
                WINDOW,
            ),
            n_models=2,
        )
    assert 40 == len(calls)


def test_focused_redraws_stay_inside():
    """Every redraw is inside the box, omegabh2 < 0.035 and the support cuts."""
    info = {"params": {
        "omegab": {"prior": {"min": 0.03, "max": 0.07}},
        "H0": {"prior": {"min": 55.0, "max": 85.0}},
        "w": {"prior": {"min": -2.0, "max": -0.01}},
        "w0pwa": {"prior": {"min": -3.0, "max": -0.4}},
    }}
    example = {"prior": {
        "emulator_w_cap": "lambda w: 0.0 if w >= -1.35 else -np.inf",
        "emulator_w0pwa_cap": "lambda w0pwa: 0.0 if w0pwa <= -0.7 else -np.inf",
    }}
    columns = [
        "omegab",
        "H0",
        "w",
        "w0pwa",
    ]
    # The mean sits on the support edges, so many draws are rejected.
    mean = [
        0.06,
        80.0,
        -1.35,
        -0.7,
    ]
    covariance = np.diag([
        0.01,
        5.0,
        0.3,
        0.3,
    ]) ** 2
    base_point = {
        "omegab": 0.05,
        "H0": 67.0,
        "w": -1.0,
        "w0pwa": -1.0,
        "ns": 0.97,
    }
    kept, draws = _matter_emulator_focused_redraws(
        [],
        40,
        columns,
        mean,
        covariance,
        base_point,
        {},
        info,
        example,
        lambda point: True,
        np.random.default_rng([137, 2]),
    )
    assert 40 == len(kept)
    assert 40 < draws
    for point in kept:
        for name in columns:
            prior = info["params"][name]["prior"]
            assert prior["min"] <= point[name] <= prior["max"]
        assert 0.035 > point["omegab"] * (point["H0"] / 100) ** 2
        assert -1.35 <= point["w"] and -0.7 >= point["w0pwa"]
        assert 0.97 == point["ns"]


class ToyHarness(CocoaTestHarness):
    """A harness whose frozen configuration is a small dictionary."""

    def __init__(
        self,
        info,  # Cobaya configuration returned to the test
        point,  # sampled cosmological values of the test
    ):
        self.info = info
        self.point = point

    def load_frozen_info(
        self,
        example,  # configuration key in the project examples
        tatt=False,  # activate the tidal-alignment and tidal-torquing model
        **kwargs,  # additional options of the model configuration
    ):
        return self.info

    def load_frozen_point(self, example):
        return dict(self.point)


def test_nmodels_box_override_skips_unsampled():
    """Overrides for a fixed or Gaussian-prior parameter are skipped."""
    info = {"params": {
        "x": {"prior": {"min": 0.0, "max": 1.0}},
        "z": {"prior": {
            "dist": "norm",
            "loc": 0.1,
            "scale": 0.01,
        }},
        "y": 0.3,
    }}
    harness = ToyHarness(info, {"x": 0.5, "z": 0.1})
    points, _ = harness.nmodels_points(
        "toy",
        box_overrides={
            "x": (0.2, 0.3),
            "y": (0.0, 1.0),
            "z": (0.0, 1.0),
        },
        n_models=20,
        seed=7,
    )
    assert all(0.2 <= point["x"] <= 0.3 for point in points)
    assert all(0.1 == point["z"] for point in points)
    assert all("y" not in point for point in points)
    with pytest.raises(ValueError, match="inside the frozen box"):
        harness.nmodels_points(
            "toy",
            box_overrides={"x": (0.5, 1.5)},
            n_models=1,
        )


# A survey likelihood class the toy example names, so Cobaya's
# update_info resolves the example's options without a compiled
# interface. The module name is unique to this file.
TOY_LIKELIHOOD_MODULE = """from cobaya.likelihood import Likelihood


class Survey(Likelihood):
    \"\"\"Toy survey likelihood: only its options are read.\"\"\"

    accuracyboost = 1.0
    integration_accuracy = 0
    IA_model = 0
    print_datavector = True

    def logp(self, **params_values):
        return 0.0
"""


def test_nmodels_current_info_keeps_example_settings(tmp_path):
    """The ordinary N-models side is the example's own CAMB and IA model.

    The toy example is a TATT case (IA_model 1) with CAMB settings no
    shared baseline uses (AccuracyBoost 1.1, k_per_logint 50, kmax 60).
    The ordinary configuration must keep all four; the pushed one keeps
    the IA model, raises the likelihood to the project's
    HIGH_ACCURACY_LIKELIHOOD and each numerical CAMB control to the
    larger of the example's and HIGH_ACCURACY_CAMB_EXTRA_ARGS's value
    (kmax stays 60, above the pushed 50).
    """
    from shared_test_units import HIGH_ACCURACY_CAMB_EXTRA_ARGS
    from shared_test_units.suites import nmodels_current_info

    project = tmp_path / "toy_project"
    (project / "tests").mkdir(parents=True)
    (project / "nmodels_toy_likelihood.py").write_text(TOY_LIKELIHOOD_MODULE)
    example_camb = {
        "AccuracyBoost": 1.1,
        "k_per_logint": 50,
        "kmax": 60.0,
        "halofit_version": "mead2020",
        "nnu": 3.046,
        "standard_neutrino_neff": 3.046,
    }
    (project / "EXAMPLE_EVALUATE2.yaml").write_text(
        yaml_dump(
            {
                "likelihood": {"toy.survey": {
                    "class": "nmodels_toy_likelihood.Survey",
                    "python_path": str(project),
                    "IA_model": 1,
                    "print_datavector": True,
                }},
                "theory": {"camb"
                    : {"path": "example/camb", "extra_args": dict(example_camb)}},
                "params": {"H0": {"prior": {"min": 60.0, "max": 80.0}}},
                "sampler": {"evaluate": {"override": {"H0": 67.0}}},
                "output": "chains/toy",
            },
        ),
    )
    # the project's cocoa_test_utils module, reduced to what the function reads
    u = SimpleNamespace(
        TESTS_DIR=str(project / "tests"),
        EXAMPLES={"example2": {
            "provenance": "EXAMPLE_EVALUATE2.yaml",
            "likelihood": "toy.survey",
        }},
        HIGH_ACCURACY_LIKELIHOOD={"accuracyboost": 3.0, "integration_accuracy": 4},
    )

    ordinary, fiducial = nmodels_current_info(u=u, example="example2")
    assert fiducial == {"H0": 67.0}
    camb = ordinary["theory"]["camb"]["extra_args"]
    for key, value in example_camb.items():
        assert camb[key] == value, f"ordinary CAMB {key} = {camb[key]}, example {value}"
    options = ordinary["likelihood"]["toy.survey"]
    assert 1 == options["IA_model"], "the ordinary side must keep the example's TATT"
    assert 1.0 == options["accuracyboost"] and 0 == options["integration_accuracy"]
    assert options["print_datavector"] is False

    pushed, _ = nmodels_current_info(
        u=u,
        example="example2",
        high_accuracy=True,
    )
    camb = pushed["theory"]["camb"]["extra_args"]
    expected = dict(HIGH_ACCURACY_CAMB_EXTRA_ARGS)
    expected["kmax"] = 60.0
    for key, value in expected.items():
        assert camb[key] == value, f"pushed CAMB {key} = {camb[key]}, expected {value}"
    options = pushed["likelihood"]["toy.survey"]
    assert 1 == options["IA_model"], "the pushed side must keep the example's TATT model"
    assert 3.0 == options["accuracyboost"] and 4 == options["integration_accuracy"]


def test_analysis_prior_and_focused_draw_boundaries(tmp_path):
    """Apply the new matter and tilt bounds before drawing or taking stencils."""
    from shared_test_units.emulator import (
        _matter_emulator_configuration,
        draw_matter_emulator_focused_points,
    )

    fiducial = {
        "omegam": 0.3,
        "ns": 0.96,
        "As_1e9": 2.1,
        "H0": 70.0,
    }
    source = tmp_path / "benchmark.yaml"
    source.write_text(yaml_dump({
        "sampler": {"evaluate": {"override": fiducial}},
        "params": {
            "omegam": {"prior": {"min": 0.1, "max": 0.5}},
            "ns": {"prior": {"min": 0.87, "max": 1.07}},
            "As_1e9": {"prior": {"min": 1.01, "max": 3.5}},
            "H0": {"prior": {"min": 60, "max": 82}},
            "omegab": 0.049,
            "w": -1.0,
        },
        "likelihood": {"survey": {}},
    }))
    _, _, bounds, _, _ = _matter_emulator_configuration(source)
    inside = np.nextafter(0.475, -np.inf)
    assert bounds["omegam"][1] == inside
    assert bounds["ns"] == (0.89, 1.04)

    # The two ns endpoints are admissible. Adjacent floats outside either
    # endpoint and the exact upper Omega_m bound are inadmissible.
    values = np.array([
        [inside, 0.89],
        [0.3, 1.04],
        [0.475, 0.97],
        [0.3, np.nextafter(0.89, -np.inf)],
        [0.3, np.nextafter(1.04, np.inf)],
    ])
    np.savez(
        file=tmp_path / "bounded_samples.npz",
        names=["omegam", "ns"],
        lower=[0.1, 0.87],
        upper=[0.5, 1.07],
        weights=np.ones(len(values)),
        values=values,
        sampling_valid=True,
    )
    path = draw_matter_emulator_focused_points(output=tmp_path, n_models=2, seed=137)
    first = path.read_bytes()
    points = np.loadtxt(path)
    assert sorted(points.tolist()) == sorted(values[:2].tolist())
    draw_matter_emulator_focused_points(output=tmp_path, n_models=2, seed=137)
    assert first == path.read_bytes()


@pytest.mark.parametrize(
    "change, message",
    [
        ("digest", "has changed"),
        ("upper_matter", "outside Omega_m or ns"),
        ("upper_tilt", "outside Omega_m or ns"),
        ("lower_tilt", "outside Omega_m or ns"),
        ("external", "outside the current prior"),
        ("held", "changed a held parameter"),
        ("source", "source record"),
        ("seed", "source record"),
    ],
)
def test_independent_stress_point_table(tmp_path, change, message):
    """Refuse corrupted coordinates, source records and changed held rows."""
    from shared_test_units.common import sha256_of
    from shared_test_units.suites import _nmodels_table_points

    slots = np.arange(50)
    values = np.tile([0.3, 0.89, 2.], (50, 1))
    values[0] = [np.nextafter(0.475, -np.inf), 1.04, 1.6]
    values[2, 0] = 0.15  # The project controls the lower matter-density bound.
    info = {"params": {
        "omegam": {"prior": {"min": 0.1, "max": 0.5}},
        "ns": {"prior": {"min": 0.87, "max": 1.07}},
        "bias": {"prior": {"min": 0., "max": 3.}},
    }, "prior": {"bias_cut": "lambda bias: 0. if bias < 2.5 else -np.inf"}}
    record = {
        "names": ["omegam", "ns", "bias"],
        "values": values,
        "held": slots % 2 == 1,
        "source_rows": slots,
        "original_seeds": 137 + slots,
        "seeds": 137 + slots,
        "replacement": slots == 0,
        "source_sha256": "a" * 64,
        "source_revision": "b" * 40,
    }
    record["seeds"][0] = 187
    path = tmp_path / "points.npz"
    np.savez(file=path, **record)
    args = {
        "path": path,
        "expected_hash": sha256_of(path),
        "info": info,
        "fiducial": {"omegam": 0.3, "ns": 0.96, "bias": 2.},
        "hold": ("bias",),
        "amplitude_cut": None,
    }
    points, held = _nmodels_table_points(**args)
    assert len(points) == 50 and sum(held) == 25
    if change == "digest":
        record["proposal"] = "altered source description"
    elif change == "upper_matter":
        values[0, 0] = 0.475
    elif change == "upper_tilt":
        values[0, 1] = np.nextafter(1.04, np.inf)
    elif change == "lower_tilt":
        values[0, 1] = np.nextafter(0.89, -np.inf)
    elif change == "external":
        values[0, 2] = 2.5
    elif change == "held":
        values[1, 2] = 1.99
    elif change == "source":
        record["source_revision"] = "pending"
    elif change == "seed":
        record["seeds"][0] = 138
    np.savez(file=path, **record)
    if change != "digest":
        args["expected_hash"] = sha256_of(path)
    with pytest.raises(ValueError, match=message):
        _nmodels_table_points(**args)
