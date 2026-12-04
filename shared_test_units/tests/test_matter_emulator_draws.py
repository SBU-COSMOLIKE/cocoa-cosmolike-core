"""Check how the emulator comparison and the N-models check choose points.

The tests use toy models and toy configurations (no CAMB, no compiled
interface), so they run in seconds:
  - test_window_draws_keep_failures: the sigma8 window keeps the first
    n_models candidates inside it, counts the others as discarded, and
    keeps a point whose evaluation failed (nonfinite likelihood or
    sigma8, an exception), so the scoring run records the failure;
  - test_window_draws_cap: a window no candidate enters stops after
    20 n_models candidates;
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
import json

import numpy as np
import pytest
from cobaya.yaml import yaml_dump

from shared_test_units import (
    CocoaTestHarness,
    _inside_sigma8_window,
    _matter_emulator_window_draws,
)
from shared_test_units.emulator import (
    _matter_emulator_emul2_example,
    _matter_emulator_reference_complete,
    _matter_emulator_score_counts,
    draw_matter_emulator_focused_points,
)

WINDOW = (0.6, 1.0)


def test_excluded_finite_row_cannot_inflate_e5_pass_count():
    """An unsupported row stays excluded and leaves the reference incomplete."""
    distances = np.array([0.1, 0.01, 2.0, np.nan])
    scored = np.array([True, False, True, True])
    counts = _matter_emulator_score_counts(distances, scored, limit=1.0)
    assert counts["scored"] == 3
    assert counts["passed"] == 1
    assert counts["below"][0.2] == 1
    assert counts["at_least_four"] == 0
    complete = _matter_emulator_reference_complete(
        scored,
        finite_reference=np.array([True, True, True, False]),
        camb_sigma8=np.array([0.8, 0.8, 0.9, np.nan]),
        sigma8_window=WINDOW,
    )
    assert complete.tolist() == [True, False, True, False]
    assert not complete.all()


def test_unknown_dark_energy_model_has_no_implicit_emul2_match(tmp_path):
    """A non-CPL expansion needs a declared support adapter."""
    info = {
        "params": {},
        "theory": {"camb": {"extra_args": {"dark_energy_model": "oscillatory"}}},
    }
    with pytest.raises(ValueError, match="explicit support adapter"):
        _matter_emulator_emul2_example(tmp_path, info, "toy.survey")


def test_focused_draw_filters_matched_support_before_selection(tmp_path):
    """A broad Fisher box retains joint nuisance rows only inside EMUL2 caps."""
    fisher = tmp_path / "fisher"
    fisher.mkdir()
    names = np.array(["omegam", "ns", "As_1e9", "w", "w0pwa", "nuisance"])
    values = np.array([
        [0.30, 0.96, 2.1, -1.0, -1.0, 10.0],
        [0.31, 0.96, 2.1, -1.6, -1.0, 11.0],
        [0.32, 0.96, 2.1, -1.1, -0.8, 12.0],
        [0.33, 0.96, 2.1, -1.0, -0.5, 13.0],
        [0.34, 0.96, 2.1, -1.3, -1.2, 14.0],
        [0.35, 0.96, 2.1, -1.2, -1.1, 15.0],
    ])
    np.savez(
        fisher / "bounded_samples.npz",
        names=names,
        values=values,
        weights=np.array([1.0, 1.0, 1000.0, 1.0, 1.0, 1.0]),
        lower=np.array([0.2, 0.89, 1.0, -2.0, -2.0, -np.inf]),
        upper=np.array([0.475, 1.04, 3.5, -0.01, -0.4, np.inf]),
        sampling_valid=True,
    )
    example = {"prior": {
        "emulator_w_cap": "lambda w: 0.0 if w >= -1.35 else -np.inf",
        "emulator_w0pwa_cap": (
            "lambda w0pwa: 0.0 if w0pwa <= -0.7 else -np.inf"
        ),
    }}
    base = {name: float(value) for name, value in zip(names, values[0])}
    base["fixed"] = 7.0
    info = {"params": {name: {"value": value} for name, value in base.items()}}
    first = draw_matter_emulator_focused_points(
        fisher,
        n_models=3,
        seed=10137,
        base_point=base,
        support_example=example,
        support_info=info,
        destination=tmp_path / "first",
        window_check=lambda point: point["nuisance"] != 12.0,
        window_label="toy sigma8 in [0.6, 1.0]",
    )
    second = draw_matter_emulator_focused_points(
        fisher,
        n_models=3,
        seed=10137,
        base_point=base,
        support_example=example,
        support_info=info,
        destination=tmp_path / "second",
        window_check=lambda point: point["nuisance"] != 12.0,
        window_label="toy sigma8 in [0.6, 1.0]",
    )
    assert first.read_bytes() == second.read_bytes()
    rows = np.genfromtxt(first, names=True)
    assert rows.shape == (3,)
    assert all(rows["w"] >= -1.35)
    assert all(rows["w0pwa"] <= -0.7)
    assert {10.0, 14.0, 15.0} == set(rows["nuisance"])
    assert set(rows["fixed"]) == {7.0}
    selection = json.loads((tmp_path / "first/focused_selection.json").read_text())
    assert selection["rejected_emul2_support"] == 2
    assert selection["rejected_camb_sigma8_window"] == 1
    assert selection["eligible_before_sigma8"] == 4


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
        [inside, 0.89, -0.02],
        [0.3, 1.04, 0.03],
        [0.475, 0.97, 0.01],
        [0.3, np.nextafter(0.89, -np.inf), 0.01],
        [0.3, np.nextafter(1.04, np.inf), 0.01],
    ])
    np.savez(
        file=tmp_path / "bounded_samples.npz",
        names=["omegam", "ns", "DZ_source"],
        lower=[0.1, 0.87, -0.1],
        upper=[0.5, 1.07, 0.1],
        weights=np.ones(len(values)),
        values=values,
        sampling_valid=True,
    )
    path = draw_matter_emulator_focused_points(output=tmp_path, n_models=2, seed=137)
    first = path.read_bytes()
    points = np.loadtxt(path)
    # Dropping the nuisance column would break the joint draw and its
    # correlation with cosmology, even if both cosmological rows survived.
    assert "DZ_source" in path.read_text().splitlines()[0]
    assert sorted(points.tolist()) == sorted(values[:2].tolist())
    draw_matter_emulator_focused_points(output=tmp_path, n_models=2, seed=137)
    assert first == path.read_bytes()
    base = {"ns": 0.96, "omegam": 0.3, "DZ_source": 0.0, "TATT_only": 0.05}
    path = draw_matter_emulator_focused_points(
        output=tmp_path,
        n_models=2,
        seed=137,
        base_point=base,
    )
    full = np.genfromtxt(path, names=True)
    assert set(full.dtype.names) == set(base)
    assert np.all(full["TATT_only"] == 0.05)
    np.testing.assert_array_equal(full["DZ_source"], points[:, 2])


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
