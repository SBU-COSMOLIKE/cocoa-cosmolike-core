"""Regression checks for FKEM shear settings without native evaluations."""

from argparse import Namespace
from copy import deepcopy

import numpy as np
import pytest

from shared_test_units.accuracy_and_grid import _is_lower_stricter, _settings
from shared_test_units.fourier_scans import score_components
from shared_test_units.nonlimber_checks import (
    compared_keys,
    effective_nonlimber_cap,
    joint_cap_plan,
    resolve_settings,
    selected_split,
)
from shared_test_units.suites import common_sequences
from shared_test_units.nonlimber_scans import LimberScan, limber_observables


def test_reference_controls_tighten_in_the_right_direction():
    high = Namespace(HIGH_ACCURACY_LIKELIHOOD={
        "accuracyboost": 3.0,
        "adopt_limber_ss": 0,
        "adopt_limber_gg": 1,
        "nonlimber_tolerance_ss": 0.0,
        "nonlimber_lowrank_gg": 0,
    })
    info = {
        "likelihood": {"survey": {
            "accuracyboost": 1.0,
            "adopt_limber_ss": 1,
            "adopt_limber_gg": 0,
            "nonlimber_tolerance_ss": 0.0002,
            "nonlimber_lowrank_gg": 1,
        }},
        "theory": {"camb": {"extra_args": {
            "AccuracyBoost": 1.0, "k_per_logint": 10,
            "kmax": 5.0, "lAccuracyBoost": 1.0,
        }}},
    }
    original = deepcopy(info)
    cases = _settings(high, info, "survey", {}, native=("post", {}))
    assert info == original
    reference = cases["reference"]["likelihood"]
    assert reference["adopt_limber_ss"] == 0
    assert reference["adopt_limber_gg"] == 0
    assert reference["nonlimber_tolerance_ss"] == 0.0
    assert reference["nonlimber_lowrank_gg"] == 1
    assert cases["post + likelihood.adopt_limber_ss=0"]["likelihood"]["adopt_limber_ss"] == 0
    assert cases["post + raised other controls"]["likelihood"]["nonlimber_tolerance_ss"] == 0.0
    assert not _is_lower_stricter("nonlimber_lowrank_gg")

    accepted = _settings(high, info, "survey", {
        "likelihood": {"adopt_limber_ss": 0, "nonlimber_tolerance_ss": 0.0},
    })
    assert accepted["reference"]["likelihood"]["adopt_limber_ss"] == 0
    for key, value in (
        ("adopt_limber_ss", 2),
        ("adopt_limber_ss", 0.0),
        ("adopt_limber_ss", float("nan")),
        ("nonlimber_tolerance_ss", -1.0),
        ("nonlimber_tolerance_ss", 0.0003),
    ):
        with pytest.raises(ValueError):
            _settings(high, info, "survey", {"likelihood": {key: value}})


def test_cap_plan_uses_only_measured_nonlimber_probes():
    controls = {
        "lmax_nonlimber": 225,
        "adopt_limber_ss": 0,
        "adopt_limber_gs": 1,
        "adopt_limber_gg": 1,
        "nonlimber_lowrank_gg": 0,
        "integration_accuracy": 0,
        "nonlimber_tolerance_gg": 0.002,
        "nonlimber_tolerance_gs": 0.01,
        "nonlimber_tolerance_ss": 0.0002,
        "nonlimber_accuracyboost": 1.0,
    }
    assert selected_split(controls) == ("ss",)
    assert joint_cap_plan(controls, active_probes=("ss",))[0] == 400
    assert resolve_settings(controls, active_probes=("ss",))["l7_b1_c400"]["ss_tol"] == 0.0

    two_by_two = dict(controls, adopt_limber_ss=0,
                      adopt_limber_gs=0, adopt_limber_gg=0)
    assert selected_split(two_by_two) == ("ss", "gs", "gg")
    assert selected_split(two_by_two, active_probes=("gs", "gg")) == ("gs", "gg")
    assert joint_cap_plan(two_by_two, active_probes=("gs", "gg"))[0] == 400
    keys, notes = compared_keys("real", controls, active_probes=("gs", "gg"))
    assert "nonlimber_tolerance_ss" not in keys
    assert any("no shear block" in note for note in notes)
    with pytest.raises(ValueError, match="no effect"):
        joint_cap_plan(controls, active_probes=("gs", "gg"))
    with pytest.raises(ValueError, match="higher reference"):
        joint_cap_plan(dict(controls, lmax_nonlimber=400), active_probes=("ss",))
    assert joint_cap_plan(dict(controls, lmax_nonlimber=400),
                          adaptive_caps=True, active_probes=("ss",))[0] == 800
    with pytest.raises(ValueError, match="verified reference"):
        joint_cap_plan(dict(controls, lmax_nonlimber=800),
                       adaptive_caps=True, active_probes=("ss",))

    gg_svd = dict(controls, adopt_limber_gg=0,
                  nonlimber_lowrank_gg=1, nonlimber_lowrank_lmax=180)
    assert effective_nonlimber_cap(gg_svd, refine_svd_cap=True,
                                   active_probes=("ss", "gg")) == 225


def test_fourier_scores_include_shear_and_signed_cross_terms():
    precision = np.array([
        [2.0, -0.25, 0.5],
        [-0.25, 3.0, -0.2],
        [0.5, -0.2, 4.0],
    ])
    differences = np.array([[[1.0, 2.0, 3.0]]])
    scores = score_components(differences, precision, (1, 1, 1), shear_active=True)
    assert scores.shape == (1, 1, 5)
    assert scores[0, 0, 3] == pytest.approx(2.0)
    assert scores[0, 0, 4] == pytest.approx(
        2.0 * (-0.25 * 1 * 2 + 0.5 * 1 * 3 - 0.2 * 2 * 3))
    assert scores[0, 0, 0] == pytest.approx(sum(scores[0, 0, 1:]))
    with pytest.raises(AssertionError, match="cosmic shear"):
        score_components(differences, precision, (1, 1, 1))

    legacy = score_components(np.array([[[0.0, 2.0, 3.0]]]),
                              precision, (1, 1, 1))
    assert legacy.shape == (1, 1, 4)


def test_shear_setting_sequences_are_separate_from_galaxy_sequences():
    options = dict(space="real", shear_example="cosmic_shear",
                   lens_example="combo_3x2pt", nsource=2, nlens=2)
    ordinary = {item["name"]: item for item in common_sequences(**options)}
    enabled = {item["name"]: item for item in common_sequences(
        **options, nonlimber_shear=True)}
    assert all(enabled[name] == item for name, item in ordinary.items())
    assert set(enabled) - set(ordinary) == {
        "S_limber_ss_round_trip", "S_shear_tolerance_round_trip",
    }
    assert all(enabled[name]["base"] == "cosmic_shear"
               for name in set(enabled) - set(ordinary))
    assert enabled["S_shear_tolerance_round_trip"]["overrides"] == {
        "adopt_limber_ss": 0, "nonlimber_tolerance_ss": 0.0002,
    }


@pytest.mark.parametrize("probe, expected", [
    ("cosmic_shear", ("ss",)),
    ("combo_2x2pt", ("gs", "gg")),
    ("combo_3x2pt", ("gs", "gg", "ss")),
    ("combo_6x2pt_N", ("gs", "gg", "ss")),
    ("combo_4x2pt_N", ("gg",)),
    ("combo_xi_gg", ("gg", "ss")),
    ("combo_xi_ggl", ("gs", "ss")),
])
def test_only_scan_observables_that_change_the_vector(probe, expected):
    observables = limber_observables(probe)
    assert tuple(key.split("_")[-1] for key, _ in observables) == expected
    scan = LimberScan(Namespace(DELTA_CHI2_LIMIT=0.2), "test", "", "")
    scan.observables = observables
    decision = {key: 0 for key, _ in observables}
    assert scan.parse_selection(scan.format_selection(decision)) == decision


def test_combined_projection_rejects_a_bad_point_even_when_one_switch_passes():
    scan = LimberScan(Namespace(DELTA_CHI2_LIMIT=0.2), "test", "", "")
    scan.observables = limber_observables("combo_3x2pt")
    selected = scan.parse_selection(
        "adopt_limber_gs 1, adopt_limber_gg 0, adopt_limber_ss 1")
    scores = {i: {"joint": {(0, 0, 0): 0.01, (1, 0, 1): 0.18}}
              for i in range(25)}
    assert len(scan.joint_scores(scores, selected, "focused")) == 25
    scores[6]["joint"][1, 0, 1] = 0.2
    with pytest.raises(AssertionError, match="focused point 7: combined"):
        scan.joint_scores(scores, selected, "focused")
    scores[6]["joint"][1, 0, 1] = 0.19
    scores[13]["joint"][0, 0, 0] = 0.21
    with pytest.raises(AssertionError, match="focused point 14: FKEM"):
        scan.joint_scores(scores, selected, "focused")
