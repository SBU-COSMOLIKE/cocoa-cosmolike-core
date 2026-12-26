"""Synthetic Step 5 combined shear candidate and bank-control checks."""

from types import SimpleNamespace

import numpy as np
import pytest

from shared_test_units import nonlimber_checks as checks
from shared_test_units import reference_store
from shared_test_units.readme_tables_dv import stability_row
from shared_test_units.nonlimber_scans import (
    COMBINED_SHEAR_SCAN_SETTINGS,
    LimberScan,
    RealSettingsScan,
    ReferenceConvergence,
    SHEAR_SWITCH,
    shear_tolerance_for_bank,
)
from shared_test_units.terminal_output import nonlimber_result


ROWS = (
    (225, 0.001, 0.0002),
    (225, 0.0, 0.0),
    (400, 0.0, 0.0),
    (800, 0.0, 0.0),
)
FIRST = {"cap": 225, "gg_tol": 0.001, "gs_tol": 0.0002, "ss_tol": 0.0002}


def driver(rows=ROWS):
    scan = object.__new__(RealSettingsScan)
    scan.SCAN_SETTINGS = rows
    scan.REFERENCE_CAP = 800
    scan.DELTA_CHI2_LIMIT = 0.2
    return scan


def test_combined_rows_and_focused_order():
    scan = driver()
    settings, reference = scan.build_settings(
        space="real", shear_active=True, production_ss=0.0002,
    )
    expected = [{"cap": cap, "gg_tol": gg, "gs_tol": gs, "ss_tol": ss}
                for cap, gg, gs, ss in COMBINED_SHEAR_SCAN_SETTINGS]
    assert all(row in settings for row in expected)
    assert settings[reference] == {"cap": 800, "gg_tol": 0.0,
                                   "gs_tol": 0.0, "ss_tol": 0.0}
    order = checks.selection_order(settings)
    assert settings[order[0]] == FIRST
    assert all(settings[index]["ss_tol"] > 0.0 and
               settings[index]["gg_tol"] > 0.0 and
               settings[index]["gs_tol"] > 0.0
               for index in order[:len(expected)])
    deltas = np.zeros((3, len(settings)))
    selected = scan.choose_setting(
        settings=settings, deltas=deltas, held=np.zeros(3, dtype=bool),
        example=FIRST, bank="focused",
    )
    assert settings[selected["chosen"]] == FIRST


def test_exact_zero_broad_eligibility_keeps_zero_rows():
    settings, reference = driver().build_settings(
        space="real", shear_active=True, production_ss=0.0002,
    )
    exact = {"cap": 225, "gg_tol": 0.001, "gs_tol": 0.0002, "ss_tol": 0.0}
    eligible = checks.eligible_positions(settings=settings, example=exact, bank="broad")
    assert eligible
    assert reference in eligible
    assert all(settings[index]["ss_tol"] == 0.0 for index in eligible)
    assert not any(settings[index] == FIRST for index in eligible)
    assert checks.eligible_positions(settings=settings, example=exact,
                                     bank="focused") == list(range(len(settings)))
    selected = driver().choose_setting(
        settings=settings, deltas=np.zeros((2, len(settings))),
        held=np.zeros(2, dtype=bool), example=exact, bank="broad",
    )
    assert settings[selected["chosen"]]["ss_tol"] == 0.0


def test_two_row_all_passing_broad_and_focused():
    zero = FIRST | {"ss_tol": 0.0}
    settings = [FIRST, zero]
    scan = driver()
    scores = np.zeros((2, 2))
    held = np.zeros(2, dtype=bool)
    focused = scan.choose_setting(settings, scores, held, FIRST, "focused")
    broad = scan.choose_setting(settings, scores, held, FIRST, "broad")
    assert focused["passing"] == broad["passing"] == [0, 1]
    assert settings[focused["chosen"]] == FIRST
    assert settings[broad["chosen"]] == zero
    assert broad["eligible"] == [1]


def test_broad_median_excludes_loose_shear_and_keeps_held_outlier():
    zero = FIRST | {"ss_tol": 0.0}
    settings = [FIRST, zero, zero | {"cap": 400}]
    held = np.array([False, False, True])
    scores = np.array([[0., 0.1, 0.02], [0., 0.1, 0.01], [0., 0.2, 4.]])
    scan = driver()
    result = scan.choose_setting(settings, scores, held, FIRST, "broad")
    assert result["eligible"] == [1, 2]
    assert result["passing"] == [0]
    assert result["chosen"] == 2
    assert "point 3 of 3 (held): delta chi2 4" in result["warning"][-1]

    # A passing eligible row wins even with a higher median.
    scores[2, 1] = 0.19
    result = scan.choose_setting(settings, scores, held, FIRST, "broad")
    assert result["chosen"] == 1
    assert not result["warning"]


def test_empty_broad_error_mentions_exact_shear_exit():
    with pytest.raises(ValueError, match="ss = 0"):
        checks.eligible_positions(
            settings=[FIRST], example=FIRST, bank="broad")
    inactive = [{key: value for key, value in FIRST.items() if key != "ss_tol"}]
    with pytest.raises(ValueError) as error:
        checks.eligible_positions(
            settings=inactive, example=inactive[0] | {"cap": 800}, bank="broad")
    assert "ss = 0" not in str(error.value)


def test_broad_record_keeps_positive_rows_and_labels_exclusions(tmp_path):
    scan = driver()
    scan.TESTS_DIR = str(tmp_path / "project" / "tests")
    zero = FIRST | {"ss_tol": 0.0}
    loose = {"cap": 225, "gg_tol": 0.002, "gs_tol": 0.0002, "ss_tol": 0.0}
    reference = {"cap": 800, "gg_tol": 0.0, "gs_tol": 0.0, "ss_tol": 0.0}
    settings = [FIRST, zero, loose, reference]
    scores = np.zeros((2, len(settings)))
    selected = scan.choose_setting(
        settings, scores, np.zeros(2, dtype=bool), FIRST, "broad")
    record = tmp_path / "broad.txt"
    scan.write_record(
        header=["synthetic broad"], settings=settings, in_use=None,
        deltas=scores, seconds=np.zeros_like(scores),
        held=np.zeros(2, dtype=bool), selection=selected,
        reference_index=3, footer=[], record=str(record), example=FIRST,
    )
    lines = record.read_text().splitlines()
    assert len([line for line in lines if line.startswith("| 225 ")]) == 3
    positive = next(line for line in lines if line.startswith("| 225 ")
                    and "| 0.0002 |" in line and "| 0.001 |" in line)
    assert "shear early exit on, not eligible" in positive
    assert any("looser than the example, not eligible" in line
               for line in lines if line.startswith("| 225 "))


def test_synthetic_broad_header_footer_and_old_new_readers(tmp_path, monkeypatch, capsys):
    scan = driver()
    scan.TESTS_DIR = str(tmp_path / "project" / "tests")
    scan.SHIPPED_KEYS = ("lmax_nonlimber", "nonlimber_tolerance_gg",
                         "nonlimber_tolerance_gs")
    scan.REFERENCE_PAIR = (0.0, 0.0)
    scan.STABILITY_CAP = 400
    scan.u = SimpleNamespace(settings_lines=lambda **kwargs: [])
    monkeypatch.setattr(reference_store, "usage_lines", lambda context: [])
    settings, reference = scan.build_settings("real", True, 0.0002)
    scores = np.zeros((2, len(settings)))
    times = np.ones_like(scores) * 0.001
    shipped = {"lmax_nonlimber": 225,
               "nonlimber_tolerance_gg": 0.001,
               "nonlimber_tolerance_gs": 0.0002,
               "nonlimber_tolerance_ss": 0.0002}
    common = dict(
        gathered=[({i: (scores[i], times[i], np.zeros(1)) for i in range(2)},
                   None, {})],
        settings=settings, reference_index=reference, in_use=None,
        recorded={"lmax_nonlimber": 225}, space="real", shipped=shipped,
        class_yaml="class.yaml", threads=1, size=1, camb_physics={},
        reference_store_use=(object(), "key", {"saved": True}, np.eye(1)),
    )
    for bank in ("focused", "broad"):
        record = tmp_path / f"{bank}.txt"
        inputs = {"bank": bank, "points": [{}, {}],
                  "held": np.zeros(2, dtype=bool), "example": "example2",
                  "configuration": "example.yaml", "archive": "points.npz",
                  "archive_sha256": "abc", "info": {}, "likelihood": "mock"}
        assert scan.summarize_scan(inputs=inputs, record=str(record), **common) == 0
        lines = record.read_text().splitlines()
        if bank == "broad":
            assert any("eligible: cap >= 225" in line and "tol ss = 0" in line
                       for line in lines)
            assert any("shear early exit on, not eligible" in line
                       for line in lines if line.startswith("| 225 "))
            assert any("selected postprocessing setting: lmax_nonlimber 225" in line
                       and "nonlimber_tolerance_ss 0" in line for line in lines)
        else:
            assert any("selected MCMC setting: lmax_nonlimber 225" in line
                       and "nonlimber_tolerance_ss 0.0002" in line for line in lines)
        assert any("tolerances (gs, gg, ss) = (0, 0, 0)" in line for line in lines)
        assert any("with gg, gs, and ss exits off" in line for line in lines)
        assert any("(gg, gs, and ss exits off): maximum delta chi2" in line
                   for line in lines)
        row = stability_row(lines, str(record), "synthetic")
        assert "gg, gs, and ss exits off" in row[0]
        old = [line.replace("gg, gs, and ss exits off", "both exits off")
               for line in lines]
        assert "both exits off" in stability_row(old, str(record), "synthetic")[0]
        for record_lines in (lines, old):
            for line in record_lines:
                nonlimber_result(line, bank)
        displayed = capsys.readouterr().out
        assert displayed.count("Reference stability") == 2
        assert displayed.count("Non-Limber accuracy over") == 2
        assert "Both early exits are off" in displayed
        assert "gg, gs, and ss early exits are off" in displayed

        reader = object.__new__(ReferenceConvergence)
        reader.scan = SimpleNamespace(STABILITY_CAP=400, REFERENCE_CAP=800)
        old_record = tmp_path / f"{bank}-old.txt"
        old_record.write_text("\n".join(old) + "\n")
        for path in (record, old_record):
            assert np.array_equal(
                reader.read_stability_record(
                    str(path), "abc", np.zeros(2, dtype=bool)),
                np.zeros(2),
            )


def test_inactive_real_and_fourier_modes_preserve_existing_grid():
    rows = (*ROWS, COMBINED_SHEAR_SCAN_SETTINGS[0])
    scan = driver(rows)
    for space, active in (("real", False), ("fourier", False), ("fourier", True)):
        actual = scan.build_settings(
            space=space, shear_active=active, production_ss=0.0002,
        )
        original = checks.build_settings(
            space=space, SCAN_SETTINGS=rows, REFERENCE_CAP=800,
            shear_active=active,
        )
        assert actual == original
        assert all("ss_tol" not in setting for setting in actual[0])


def test_existing_combined_row_is_deduplicated():
    rows = (*ROWS, COMBINED_SHEAR_SCAN_SETTINGS[0])
    settings, _ = driver(rows).build_settings(
        space="real", shear_active=True, production_ss=0.0002,
    )
    assert settings.count(FIRST) == 1


def test_bank_shear_tolerance():
    options = {"nonlimber_tolerance_ss": 0.0002}
    assert shear_tolerance_for_bank(options, "focused") == 0.0002
    assert shear_tolerance_for_bank(options, "broad") == 0.0
    assert shear_tolerance_for_bank({}, "broad") == 0.0
    with pytest.raises(ValueError, match="Unknown shear point bank"):
        shear_tolerance_for_bank(options, "other")


def test_limber_scan_joint_uses_zero_exit_on_broad_only():
    class FakeScan:
        @staticmethod
        def evaluate_point(model, point):
            pass

    class FakeInterface:
        flag = 0
        tolerance = 0.0

        def init_adopt_limber_ss(self, *, adopt_limber_ss):
            self.flag = adopt_limber_ss

        def init_nonlimber_tolerance_ss(self, *, ss_tol):
            self.tolerance = ss_tol

        def get_nonlimber_tolerance_ss(self):
            return self.tolerance

    options = {"nonlimber_tolerance_ss": 0.0002}
    for bank, expected in (("focused", 0.04), ("broad", 0.0)):
        native = FakeInterface()
        scan = LimberScan(FakeScan(), "synthetic", "synthetic.py", "synthetic")
        scan.observables = (SHEAR_SWITCH,)
        scan.shear_tolerance = shear_tolerance_for_bank(options, bank)

        def read_vector():
            return np.array([native.flag + 1000 * native.tolerance])

        measured = scan.scan_point(
            model=None, ci=native, read_vector=read_vector,
            precision=np.ones((1, 1)), point={},
        )
        assert measured["joint"][(0,)] == pytest.approx(expected)
        assert native.flag == 0 and native.tolerance == 0.0
