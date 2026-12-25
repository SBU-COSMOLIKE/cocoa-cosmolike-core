"""Check broad reference stability and radial sampling for w0wa forecasts."""

from copy import deepcopy
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from shared_test_units.w0wa_scoring import W0waAccuracyDriver
from shared_test_units import readme_tables_w0wa_native as tables


class Driver(W0waAccuracyDriver):
    LIMIT = 0.2


def test_effective_nested_grid_floor():
    driver = Driver()
    floor = {"accuracyboost": 1.0, "nonlimber_accuracyboost": 8.0}
    same_m = {"accuracyboost": 3.0, "nonlimber_accuracyboost": 2.0}
    lower_m = {"accuracyboost": 3.0, "nonlimber_accuracyboost": 1.0}
    assert driver.lcdm_floor_problems(same_m, floor) == []
    assert driver.lcdm_floor_problems(lower_m, floor) == [
        "nonlimber_accuracyboost 1.0 (floor 8.0)"]


def test_broad_reference_boundary_and_choice():
    driver = Driver()
    excluded, entries = driver.cosmolike_reference_warnings(
        [0.01, 0.05, 0.02], 3, "3x2pt")
    assert excluded == [1, 2]
    assert [entry["row"] for entry in entries] == [1, 2]
    assert all(entry["probe"] == "3x2pt" for entry in entries)
    grid = [(0, 1.0, 1.0, 1.0), (1, 1.0, 1.0, 1.0)]
    scores = np.array([[0.1, 1.0, 1.0], [0.3, 0.1, 0.1]])
    _, eligible, passes, chosen, warning = driver.cosmolike_post_choice(
        scores, grid, grid[0], excluded=excluded)
    assert eligible == [True, True]
    assert passes == [True, False]
    assert chosen == 0 and warning == ""
    for invalid in ([0.01, np.nan, 0.02], [0.01, -0.01, 0.02]):
        with pytest.raises(ValueError, match="reference stability"):
            driver.cosmolike_reference_warnings(invalid, 3, "3x2pt")


def _likelihood():
    return {"accuracyboost": 1.0, "internal_accuracyboost": 1.0,
            "integration_accuracy": 0, "integration_accuracy_ss": 1.0,
            "integration_accuracy_gs": 1.0, "integration_accuracy_gg": 1.0,
            "nonlimber_accuracyboost": 1.0, "nonlimber_tolerance_gg": 0.001,
            "nonlimber_tolerance_gs": 0.0002, "lmax_nonlimber": 400,
            "lmax": 65000, "kmax_boltzmann": 5.0, "pk_z_refinement": 1,
            "pk_k_refinement": 1, "fastpt_refinement": 1,
            "lensing_efficiency_refinement": 1, "nonlimber_zmax": 4.5}


def test_zero_extra_radial_scan_rows_and_des_path():
    driver = Driver()
    driver.NATIVE_NUMERICAL = tuple(_likelihood())
    driver.NATIVE_REFERENCE = (7, 2.0, 2.0, 2.0)
    driver.NATIVE_FINER = (7, 4.0, 4.0, 4.0)
    driver.POST_NONLIMBER_CAPS = (400, 600, 800)
    base = _likelihood()
    info = {"likelihood": {"like": base},
            "theory": {"camb": {"extra_args": {"kmax": 10}}}}
    finer = {"likelihood": dict(base, accuracyboost=3.0,
                                 internal_accuracyboost=2.0,
                                 nonlimber_accuracyboost=4.0, lmax=200000)}
    scan = driver.cosmolike_post_settings(info, "like", "shear", finer)
    assert scan["reference"]["likelihood"]["nonlimber_accuracyboost"] == 4.0
    assert scan["finer_reference"]["likelihood"]["nonlimber_accuracyboost"] == 8.0
    assert scan["three"]["nonlimber_accuracyboost"] == 2.0
    assert all(row[1]["likelihood"]["nonlimber_accuracyboost"] == 2.0
               for row in scan["combined"] + scan["nonlimber_combined"])
    des_finer = deepcopy(finer)
    des_finer["likelihood"]["nonlimber_accuracyboost"] = 1.0
    des_scan = driver.cosmolike_post_settings(info, "like", "shear", des_finer)
    assert des_scan["reference"]["likelihood"]["nonlimber_accuracyboost"] == 1.0
    assert des_scan["finer_reference"]["likelihood"]["nonlimber_accuracyboost"] == 1.0
    assert "nonlimber_accuracyboost" not in des_scan["three"]
    assert len(scan["combined"]) == len(des_scan["combined"])


def test_finer_label_includes_radial_refinement():
    base = {"accuracyboost": 1.0, "nonlimber_accuracyboost": 1.0,
            "kmax_boltzmann": 6.0, "integration_accuracy": 0,
            "integration_accuracy_ss": 1.0, "integration_accuracy_gs": 1.0,
            "integration_accuracy_gg": 1.0}
    reference = dict(base, accuracyboost=3.0, nonlimber_accuracyboost=4.0,
                     kmax_boltzmann=2.0, integration_accuracy=7,
                     integration_accuracy_ss=2.0, integration_accuracy_gs=2.0,
                     integration_accuracy_gg=2.0)
    finer = dict(reference, nonlimber_accuracyboost=8.0,
                 integration_accuracy_ss=4.0, integration_accuracy_gs=4.0,
                 integration_accuracy_gg=4.0)
    scan = {"keys": ["integration_accuracy", "integration_accuracy_ss",
                     "integration_accuracy_gs", "integration_accuracy_gg"],
            "mcmc_controls": {"likelihood": base, "camb": {"kmax": 10}},
            "reference_controls": {"likelihood": reference, "camb": {"kmax": 10}},
            "finer_controls": {"likelihood": finer, "camb": {"kmax": 10}},
            "finer_integration": [7, 4, 4, 4]}
    label = tables.finer_label({probe: scan for probe in tables.PROBES},
                               {probe: probe for probe in tables.PROBES})
    assert "integration (7, 4, 4, 4), nonlimber_accuracyboost 8" in label
    bad = deepcopy(scan)
    bad["finer_controls"]["likelihood"]["lmax"] = 200000
    with pytest.raises(ValueError, match="only the integration"):
        tables.finer_label({"shear": bad, "3x2pt": scan},
                           {probe: probe for probe in tables.PROBES})


def test_native_table_formats_shear_cap(tmp_path):
    integration = [0, 1.0, 1.0, 1.0]
    row = {"integration": integration, "max_delta_chi2": 0.1,
           "median_delta_chi2": 0.1, "failures": 0}
    three = {"accuracyboost": 3, "internal_accuracyboost": 2,
             "lmax": 200000, "nonlimber_accuracyboost": 2.0}
    scan = {"keys": ["integration_accuracy", "integration_accuracy_ss",
                     "integration_accuracy_gs", "integration_accuracy_gg"],
            "mcmc_controls": {"likelihood": dict(zip(
                ("integration_accuracy", "integration_accuracy_ss",
                 "integration_accuracy_gs", "integration_accuracy_gg"), integration))},
            "candidates": [row], "rungs": [dict(row, control=tables.three_control_label(three))],
            "combined": [], "nonlimber": [dict(row, control="non-Limber 800", cap=800)],
            "nonlimber_combined": [], "three": three, "post": 2,
            "post_label": "non-Limber 800"}
    for probe in tables.PROBES:
        path = tmp_path / "data_vector" / "w0wa_accuracy" / probe
        path.mkdir(parents=True)
        (path / "cosmolike_postprocessing.json").write_text(json.dumps(scan))
    result = tables.table_native_w0wa(lambda relative: tmp_path / relative)
    assert "Selected: cosmic shear integration (0, 1, 1, 1), `lmax_nonlimber` at 800" in result
    assert "3×2pt integration (0, 1, 1, 1), `lmax_nonlimber` at 800" in result


@pytest.mark.parametrize("project", ["lsst_y1", "roman_real"])
def test_project_reference_candidates_cover_cap_and_radial_boost(project, monkeypatch):
    root = Path(__file__).resolve().parents[5]
    source = root / "projects" / project / "tests" / "data_vector" / "test_w0wa_accuracy.py"
    if not source.is_file():
        pytest.skip(f"{project} project is not installed")
    spec = importlib.util.spec_from_file_location(f"{project}_w0wa", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    def parent_candidates(self, info, like, probe, lcdm_path=None):
        return [], {"likelihood": {"lmax_nonlimber": 400}}
    monkeypatch.setattr(W0waAccuracyDriver, "candidates", parent_candidates)
    _, finer = module.ProjectW0waAccuracy().candidates({}, "like", "shear")
    assert finer["likelihood"]["lmax_nonlimber"] == 800
    assert finer["likelihood"]["nonlimber_accuracyboost"] == 4.0
