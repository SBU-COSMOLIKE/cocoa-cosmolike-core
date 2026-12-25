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


def _boost_summary(tmp_path, monkeypatch, *, bank, finer_rows, scores=None,
                   precision=None):
    scan = SimpleNamespace(
        DELTA_CHI2_LIMIT=0.2,
        format_number=nonlimber_checks.format_number,
        group_statistics=partial(nonlimber_checks.group_statistics,
                                 DELTA_CHI2_LIMIT=0.2),
    )
    driver = nonlimber_scans.BoostScan(
        scan, "survey", "unused.py", "scratch", candidates=(1., 2., 4., 8.),
        reference=16., finer=32.)
    if precision is None:
        precision = np.eye(1)
    boosts = (1., 2., 4., 8., 16., 32.)
    count = len(finer_rows)
    scores = scores or {boost: [0.01] * count for boost in driver.candidates}
    run = tmp_path / "run"
    run.mkdir()
    monkeypatch.setenv("COCOA_TEST_RUN", str(run))
    record = tmp_path / "nonlimber_boost_scan.txt"

    # A second component lets the test give only the candidate a negative norm.
    def vector(value):
        if len(precision) == 1:
            return np.array([np.sqrt(value)])
        return (np.array([np.sqrt(-value), 0.]) if value < 0 else
                np.array([0., np.sqrt(value)]))

    results = {}
    for row in range(count):
        vectors = {boost: vector(scores[boost][row]) for boost in driver.candidates}
        vectors[16.] = np.zeros(len(precision))
        vectors[32.] = vector(finer_rows[row])
        results[row] = vectors, dict.fromkeys(boosts, 0.)
    inputs = dict(points=[{} for _ in range(count)], archive="bank",
                  archive_sha256="abc", bank=bank,
                  held=np.zeros(count, dtype=bool), likelihood="example",
                  example="example", configuration="case")
    context = dict(record=str(record), recorded={}, threads=2, size=1,
                   production=1., camb_physics={}, space="real",
                   tolerance_line="zero exits")

    def summarize():
        return driver.summarize([(results, None, "A/B/A", {})], inputs, boosts,
                                precision, ({"used": []}, {}, {}), context)

    return summarize, record, run


def test_broad_boost_excludes_unstable_row_and_publishes_warning(tmp_path, monkeypatch):
    scores = {1.: [0.4, 0.4], 2.: [0.1, 0.4], 4.: [0.01, 0.01], 8.: [0.001, 0.001]}
    summarize, record, run = _boost_summary(
        tmp_path, monkeypatch, bank="broad", finer_rows=[0.01, 0.05], scores=scores)
    assert summarize() == 0
    text = record.read_text()
    assert "# reference to finer: boost 16 against 32:" in text
    assert "# selected postprocessing setting: nonlimber_accuracyboost 2\n" in text
    assert "excluded broad reference rows (0-based): 1" in text
    warning = json.loads((run / "broad_warnings/nonlimber_boost_broad.json").read_text())
    assert warning["kind"] == "nonlimber_boost"
    assert warning["entries"] == [{"probe": "3x2pt", "reason": "reference_unstable",
                                   "row": 1, "delta_chi2": pytest.approx(0.05)}]


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, -0.1, "bad"])
def test_post_choice_validates_every_eligible_candidate(bad):
    scores = {1: np.array([0.01]), 2: np.array([bad])}
    with pytest.raises(ValueError):
        common.post_choice(scores, [1, 2], [0], limit=0.2)


@pytest.mark.parametrize("stable", [[], [0]])
def test_post_choice_rejects_empty_eligible(stable):
    with pytest.raises(ValueError):
        common.post_choice({}, [], stable, limit=0.2)


@pytest.mark.parametrize("bank,finer,bad_row,bad_value,indefinite", [
    ("broad", [0.01, 0.05], 1, np.nan, False),  # excluded row
    ("broad", [0.05, 0.06], 0, np.nan, False),  # all rows excluded
    ("broad", [0.01, 0.05], 1, np.inf, False),
    ("broad", [0.01, 0.05], 1, -0.1, True),
    ("broad", [0.05, 0.06], 0, -0.1, True),
    ("focused", [0.01], 0, np.nan, False),
    ("focused", [0.01], 0, np.inf, False),
    ("focused", [0.01], 0, -0.1, True),
])
def test_boost_summary_rejects_invalid_candidate_even_if_row_excluded(
    tmp_path, monkeypatch, bank, finer, bad_row, bad_value, indefinite,
):
    scores = {boost: [0.01] * len(finer) for boost in (1., 2., 4., 8.)}
    scores[2.][bad_row] = bad_value
    precision = np.diag([-1., 1.]) if indefinite else np.eye(1)
    summarize, _, _ = _boost_summary(
        tmp_path, monkeypatch, bank=bank, finer_rows=finer,
        scores=scores, precision=precision)
    with np.errstate(invalid="ignore"), pytest.raises(ValueError, match="candidate distances"):
        summarize()


def test_boost_summary_rejects_empty_candidate_columns(tmp_path, monkeypatch):
    summarize, _, _ = _boost_summary(
        tmp_path, monkeypatch, bank="broad", finer_rows=[])
    with pytest.raises(ValueError, match="candidate distances"):
        summarize()


def test_invalid_finer_keeps_unconverged_reference_priority(tmp_path, monkeypatch):
    scores = {boost: [0.01] for boost in (1., 2., 4., 8.)}
    summarize, _, _ = _boost_summary(
        tmp_path, monkeypatch, bank="broad", finer_rows=[0.01],
        scores=scores, precision=-np.eye(1))
    with pytest.raises(RuntimeError, match="Unconverged reference"):
        summarize()


@pytest.mark.parametrize("exclude_last", [False, True])
def test_broad_fallback_warns_only_for_stable_failing_rows_and_parses(
    tmp_path, monkeypatch, exclude_last,
):
    from shared_test_units import readme_tables_dv, w0wa_scoring

    finer = [0.01, 0.01, 0.01] + ([0.05] if exclude_last else [])
    scores = {
        1.: [0.4, 0.6, 0.4],
        2.: [0.25, 0.1, 0.3],
        4.: [0.3, 0.3, 0.3],
        8.: [0.35, 0.35, 0.35],
    }
    if exclude_last:
        for boost in scores:
            scores[boost].append(0.8)
    summarize, record, run = _boost_summary(
        tmp_path, monkeypatch, bank="broad", finer_rows=finer, scores=scores)
    assert summarize() == 0
    lines = record.read_text().splitlines()
    warnings = [line for line in lines if line.startswith("# WARNING: ")]
    assert len(warnings) == 1
    assert "selected nonlimber_accuracyboost 2" in warnings[0].lower()
    assert "0: 0.25" in warnings[0] and "2: 0.3" in warnings[0]
    assert "1:" not in warnings[0] and "3:" not in warnings[0]
    assert readme_tables_dv.selected_settings(
        lines, "selected postprocessing setting: ", record
    ) == {"nonlimber_accuracyboost": "2"}
    assert readme_tables_dv.finer_maximum(lines, record) == pytest.approx(max(finer))
    assert w0wa_scoring.W0waAccuracyDriver.selected_post_line(
        None, record) == {"nonlimber_accuracyboost": "2"}
    warning_file = run / "broad_warnings/nonlimber_boost_broad.json"
    if exclude_last:
        assert json.loads(warning_file.read_text())["entries"][0]["row"] == 3
    else:
        assert not warning_file.exists()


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
