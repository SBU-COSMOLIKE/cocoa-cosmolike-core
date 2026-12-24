"""Small checks of the shear controls in accuracy references and score rows."""

from argparse import Namespace
from copy import deepcopy
import importlib.util
import json
from pathlib import Path

import pytest

from shared_test_units.accuracy_and_grid import _settings
from shared_test_units.suites import NONLIMBER_ENDPOINT_OVERRIDES
from shared_test_units.w0wa_accuracy import W0waAccuracyCore
from shared_test_units.w0wa_scoring import W0waAccuracyDriver, table1_setting


def test_table1_selected_row_can_change_shear_projection(tmp_path):
    folder = tmp_path / "shear"
    folder.mkdir()
    selected = {"accuracyboost": 3, "adopt_limber_ss": 1,
                "nonlimber_tolerance_ss": 0.0002}
    (folder / "cosmolike_postprocessing.json").write_text(json.dumps({
        "post_label": "selected shear", "post_controls": {"likelihood": selected},
    }))
    high = {"likelihood": {"accuracyboost": 3, "kmax_boltzmann": 40,
                           "adopt_limber_ss": 0, "nonlimber_tolerance_ss": 0.0},
            "camb": {}}
    setting, label = table1_setting("shear", [("high", high)], tmp_path)
    assert label == "selected shear"
    assert setting["likelihood"]["adopt_limber_ss"] == 1
    assert setting["likelihood"]["nonlimber_tolerance_ss"] == 0.0002
    assert high["likelihood"]["adopt_limber_ss"] == 0
    assert high["likelihood"]["nonlimber_tolerance_ss"] == 0.0


def _accuracy_inputs():
    ordinary = {"accuracyboost": 1.0, "adopt_limber_ss": 1,
                "nonlimber_tolerance_ss": 0.0002}
    info = {"likelihood": {"survey.cosmic_shear": ordinary},
            "theory": {"camb": {"extra_args": {
                "AccuracyBoost": 1.0, "lAccuracyBoost": 1.0,
                "k_per_logint": 10, "kmax": 5.0,
            }}}}
    high = {"accuracyboost": 3.0, "adopt_limber_ss": 0,
            "nonlimber_tolerance_ss": 0.0}
    return info, high


@pytest.mark.parametrize("key,loose", [
    ("adopt_limber_ss", 1),
    ("nonlimber_tolerance_ss", 0.0002),
])
def test_shear_accuracy_reference_rejects_loose_high_and_override(key, loose):
    info, high = _accuracy_inputs()
    for source in ("high", "override"):
        supplied = deepcopy(high)
        overrides = {}
        if source == "high":
            supplied[key] = loose
        else:
            overrides = {"likelihood": {key: loose}}
        with pytest.raises(ValueError, match=key):
            _settings(Namespace(HIGH_ACCURACY_LIKELIHOOD=supplied),
                      info, "survey.cosmic_shear", overrides)


def test_accuracy_2x2pt_keeps_its_projection_controls():
    info, high = _accuracy_inputs()
    info["likelihood"]["survey.combo_2x2pt"] = info["likelihood"].pop(
        "survey.cosmic_shear")
    high["adopt_limber_ss"] = 1
    high["nonlimber_tolerance_ss"] = 0.0002
    result = _settings(Namespace(HIGH_ACCURACY_LIKELIHOOD=high), info,
                       "survey.combo_2x2pt", {})
    assert result["reference"]["likelihood"]["adopt_limber_ss"] == 1


class _LocalAccuracy(W0waAccuracyCore):
    LMAX_BY_PROBE = {"shear": 75000, "3x2pt": 100000}
    LCDM_CAMB = {"AccuracyBoost": 1.05, "lAccuracyBoost": 1.0,
                 "k_per_logint": 10, "kmax": 10.0}

    def lcdm_start_controls(self, probe, path=None):
        return {"adopt_limber_ss": self.start_shear,
                "nonlimber_tolerance_ss": 0.0002,
                "nonlimber_tolerance_gg": 0.0002,
                "nonlimber_tolerance_gs": 0.0002}


@pytest.mark.parametrize("probe", ["shear", "3x2pt"])
@pytest.mark.parametrize("start_shear", [0, 1])
def test_w0wa_shear_rung_precedes_early_exit(probe, start_shear):
    driver = _LocalAccuracy()
    driver.start_shear = start_shear
    info = {"likelihood": {"survey": {"lmax_nonlimber": 225,
                                      "kmax_boltzmann": 10}},
            "theory": {"camb": {"extra_args": {}}}}
    original = deepcopy(info)
    ladder, _ = driver.candidates(info, "survey", probe)
    rows = dict(ladder)
    names = list(rows)
    assert info == original
    if start_shear == 1:
        assert names[:4] == ["base", "nonlimber_ss", "zero_early_exit", "cap400"]
        shear = rows["nonlimber_ss"]["likelihood"]
        assert shear["adopt_limber_ss"] == 0
        assert shear["nonlimber_tolerance_ss"] == 0.0002
        assert shear["nonlimber_tolerance_gg"] == 0.0002
        assert shear["nonlimber_tolerance_gs"] == 0.0002
    else:
        assert names[:3] == ["base", "zero_early_exit", "cap400"]
        assert "nonlimber_ss" not in rows
    early = rows["zero_early_exit"]["likelihood"]
    assert early["adopt_limber_ss"] == 0
    assert early["nonlimber_tolerance_ss"] == 0.0
    if probe == "3x2pt":
        assert early["nonlimber_tolerance_gg"] == 0.0
        assert early["nonlimber_tolerance_gs"] == 0.0
    else:
        assert early["nonlimber_tolerance_gg"] == 0.0002
        assert early["nonlimber_tolerance_gs"] == 0.0002


def test_plot_label_and_endpoint_include_shear_controls():
    native = {"accuracyboost": 3, "internal_accuracyboost": 2,
              "integration_accuracy": 10, "lmax": 200000,
              "kmax_boltzmann": 40, "integration_accuracy_ss": 1,
              "integration_accuracy_gs": 1, "integration_accuracy_gg": 1,
              "lmax_nonlimber": 400, "nonlimber_tolerance_gg": 0.0,
              "nonlimber_tolerance_gs": 0.0, "adopt_limber_ss": 0,
              "nonlimber_tolerance_ss": 0.0002}
    camb = {"AccuracyBoost": 2, "k_per_logint": 50, "kmax": 50}
    record = {"selected_controls": {"likelihood": native, "camb": camb}}
    label = W0waAccuracyDriver().control_label(record, "selected")
    assert "limber_ss/tol_ss=" in label
    assert label.endswith("(1, 1, 1, 400, 0.0, 0.0, 0, 0.0002)")
    assert NONLIMBER_ENDPOINT_OVERRIDES["nonlimber_tolerance_ss"] == 0.0
    del native["adopt_limber_ss"]
    del native["nonlimber_tolerance_ss"]
    legacy = W0waAccuracyDriver().control_label(record, "selected")
    assert legacy.endswith("'unrecorded', 'unrecorded')")


@pytest.mark.parametrize("probe", ["shear", "3x2pt"])
@pytest.mark.parametrize("initial_cap", [225, 900])
def test_roman_table1_reference_covers_shear_and_joint_caps(probe, initial_cap):
    cocoa = Path(__file__).resolve().parents[5]
    wrapper = cocoa / "projects/roman_real/tests/data_vector/test_w0wa_accuracy.py"
    if not wrapper.is_file():
        pytest.skip("roman_real project is not installed")
    spec = importlib.util.spec_from_file_location("roman_accuracy_controls", wrapper)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    class LocalRoman(module.ProjectW0waAccuracy):
        def lcdm_start_controls(self, probe, path=None):
            return {"adopt_limber_ss": 1,
                    "nonlimber_tolerance_ss": 0.0002,
                    "nonlimber_tolerance_gg": 0.0002,
                    "nonlimber_tolerance_gs": 0.0002}

    info = {"likelihood": {"survey": {"lmax_nonlimber": initial_cap,
                                      "kmax_boltzmann": 10}},
            "theory": {"camb": {"extra_args": {}}}}
    ladder, finer = LocalRoman().candidates(info, "survey", probe)
    assert dict(ladder)["high"]["likelihood"]["lmax_nonlimber"] == max(
        400, initial_cap)
    assert finer["likelihood"]["lmax_nonlimber"] == max(800, initial_cap)
