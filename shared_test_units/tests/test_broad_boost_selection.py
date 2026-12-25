"""Check the radial boost scan and the shared rules for broad samples."""

from functools import partial
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from shared_test_units import common, nonlimber_checks, nonlimber_scans, publication_guard


def test_shared_helpers_keep_legacy_default_and_custom_broad_range():
    from shared_test_units import survey_driver

    assert survey_driver.stable_broad_rows is common.stable_broad_rows
    assert survey_driver.post_choice is common.post_choice
    assert survey_driver.write_broad_warning is common.write_broad_warning
    assert common.stable_broad_rows([25, 49]) == list(range(26, 49))
    assert common.stable_broad_rows([1], start=0, stop=3) == [0, 2]
    with pytest.raises(ValueError, match="Invalid excluded broad row"):
        common.stable_broad_rows([True], start=0, stop=3)
    scores = {1: [0.3, 0.1], 2: [0.1, 0.4]}
    assert common.post_choice(scores, [1, 2], [0], limit=0.2) == 2
    assert common.post_choice(scores, [1, 2], [0, 1], limit=0.2) == 1


def test_project_ladders_and_default_des_compatibility():
    legacy = nonlimber_scans.BoostScan(None, "des_y3", "unused", "unused")
    assert (legacy.candidates, legacy.reference, legacy.finer) == (
        (1.0, 2.0, 4.0), 8.0, 16.0)
    root = Path(__file__).resolve().parents[5] / "projects"
    for project in ("lsst_y1", "roman_real"):
        path = root / project / "tests/data_vector/nonlimber_boost_scan.py"
        if not path.is_file():
            pytest.skip(f"{project} project is not installed")
        wrapper = path.read_text()
        assert "candidates=(1.0, 2.0, 4.0, 8.0)" in wrapper
        assert "reference=16.0" in wrapper
        assert "finer=32.0" in wrapper
        assert "CANDIDATES = _driver.candidates" in wrapper


def test_broad_boost_excludes_unstable_row_and_publishes_warning(tmp_path, monkeypatch):
    scan = SimpleNamespace(
        DELTA_CHI2_LIMIT=0.2,
        format_number=nonlimber_checks.format_number,
        group_statistics=partial(nonlimber_checks.group_statistics,
                                 DELTA_CHI2_LIMIT=0.2),
    )
    driver = nonlimber_scans.BoostScan(
        scan, "survey", "unused.py", "scratch", candidates=(1., 2., 4., 8.),
        reference=16., finer=32.)
    boosts = [1., 2., 4., 8., 16., 32.]
    squared = {
        1.: [0.4, 0.4], 2.: [0.1, 0.4], 4.: [0.01, 0.01],
        8.: [0.001, 0.001], 16.: [0., 0.], 32.: [0.01, 0.05],
    }
    results = {}
    for row in range(2):
        vectors = {boost: np.array([np.sqrt(values[row])])
                   for boost, values in squared.items()}
        results[row] = vectors, dict.fromkeys(boosts, 0.)
    inputs = dict(points=[{}, {}], archive="bank", archive_sha256="abc",
                  bank="broad", held=np.array([False, False]),
                  likelihood="example", example="example", configuration="case")
    record = tmp_path / "scan.txt"
    context = dict(record=str(record), recorded={}, threads=2, size=1,
                   production=1., camb_physics={}, space="real",
                   tolerance_line="zero exits")
    monkeypatch.setenv("COCOA_TEST_RUN", str(tmp_path))
    assert driver.summarize([(results, None, "A/B/A", {})], inputs, boosts,
                            np.eye(1), ({"used": []}, {}, {}), context) == 0
    text = record.read_text()
    assert "# reference to finer: boost 16 against 32:" in text
    assert "# selected postprocessing setting: nonlimber_accuracyboost 2\n" in text
    assert "excluded broad reference rows (0-based): 1" in text
    warning = json.loads((tmp_path / "broad_warnings/nonlimber_boost_broad.json").read_text())
    assert warning["kind"] == "nonlimber_boost"
    assert warning["entries"] == [{"probe": "3x2pt", "reason": "reference_unstable",
                                   "row": 1, "delta_chi2": pytest.approx(0.05)}]
    with pytest.raises(RuntimeError, match="Unconverged reference"):
        driver.summarize([(results, None, "A/B/A", {})], inputs, boosts,
                         -np.eye(1), ({"used": []}, {}, {}), context)


@pytest.mark.parametrize("step,kind,probe,row,last", [
    ("nonlimber_boost_broad", "nonlimber_boost", "3x2pt", 0, 50),
    ("nonlimber_boost_broad", "nonlimber_boost", "3x2pt", 49, 50),
    ("w0wa_cosmolike_post_3x2pt", "w0wa_cosmolike_post", "3x2pt", 0, 25),
    ("w0wa_cosmolike_post_3x2pt", "w0wa_cosmolike_post", "3x2pt", 24, 25),
])
def test_new_warning_kinds_rows_probe_and_publication_gate(
    tmp_path, step, kind, probe, row, last,
):
    project = tmp_path / "project"
    (project / "tests/data_vector").mkdir(parents=True)
    run = tmp_path / "run"
    run.mkdir()
    (run / "progress.txt").write_text(f"{step} 1\n")
    (run / "summary.txt").write_text(
        f"stage\tstep\tstatus\tseconds\n2\t{step}\t0\t0\n")
    (run / "recommended_settings.tsv").write_text("setting\tvalue\n")
    source = run / "tests/data_vector/survey_accuracy"
    source.mkdir(parents=True)
    (source / "decoy.json").write_text("{}")
    entry = dict(probe=probe, reason="reference_unstable", row=row, delta_chi2=0.05)
    common.write_broad_warning(run, step, kind, [entry])
    assert publication_guard.collect_broad_warnings(run)[step]["entries"] == [entry]
    with pytest.raises(ValueError, match="Failed steps require --accept-failed"):
        publication_guard.check_run_complete(project, run)
    assert publication_guard.check_run_complete(project, run,
                                               accept_failed=(step,)) is None
    warning = run / "broad_warnings" / f"{step}.json"
    for bad in (dict(entry, row=last), dict(entry, probe="wrong")):
        warning.write_text(json.dumps(dict(step=step, kind=kind, entries=[bad])))
        with pytest.raises(ValueError, match="invalid broad-warning row|probe does not match"):
            publication_guard.collect_broad_warnings(run)
