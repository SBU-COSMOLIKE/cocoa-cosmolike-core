"""Regression cases for the reported survey controls and terminal output."""

import io
from types import SimpleNamespace

import numpy as np
import pytest

from shared_test_units import fourier_scans, readme_tables_w0wa_native, terminal_output


def test_truncated_utf8_preserves_later_output_and_joint_headers(capsys):
    text = (b"rank 0 \xe2\x82\n"
            b"| row | 25 focused + 25 broad: max (row) / median | 3 boundary: max (row) |\n"
            b"| joint | 1 (2) / 0.3 | 2 (1) |\n"
            b"| row | focused: max (row) / median | broad: max (row) / median |\n"
            b"| joint | 0.05 (7) / 0.001 | 4.5 (2) / 0.1 |\n")
    with io.TextIOWrapper(io.BytesIO(text), encoding="utf8") as stream:
        terminal_output.show_step(2, "nonlimber_joint", 8, stream)
    out = " ".join(capsys.readouterr().out.split())
    assert "25 focused + 25 broad 1 (2)" in out
    assert "3 boundary 2 (1)" in out
    assert "focused 0.05 (7)" in out
    assert "broad 4.5 (2)" in out
    assert "Boundary 4.5" not in out


@pytest.mark.parametrize("early", [(0., 0.), (0., 0., 0.0002)])
def test_fourier_restore_checks_both_galaxy_exits(monkeypatch, early):
    controls = (225, 225, 0, 5)
    ci = SimpleNamespace(
        init_nonlimber_tolerance=lambda **kwargs: None,
        init_nonlimber_tolerance_ss=lambda **kwargs: None,
        get_nonlimber_tolerance_ss=lambda: early[-1],
        init_lmax_nonlimber=lambda **kwargs: None,
        get_nonlimber_tolerance=lambda: [0., 0.001],
    )
    monkeypatch.setattr(fourier_scans, "native_projection_controls", lambda _: controls)
    with pytest.raises(AssertionError):
        fourier_scans.apply_setting(ci, controls, early)


def test_raised_postprocessing_case_preserves_stricter_controls(monkeypatch):
    tables = readme_tables_w0wa_native
    monkeypatch.setattr(tables, "cost_case_passes", lambda **kwargs: kwargs["name"] == "raised")
    monkeypatch.setattr(tables, "selected_post", lambda **kwargs: {})
    chosen = (1.,) * len(tables.NATIVE_KEYS)
    for existing, raised in [(0, 1), (1, 0)]:
        controls = {"nonlimber_tolerance_ss": existing * 0.0002,
                    "adopt_limber_ss": existing, "lmax": 5000 + existing}
        other = {"nonlimber_tolerance_ss": raised * 0.0002,
                 "adopt_limber_ss": raised, "lmax": 5000 + raised}
        data = {"native_scan_choice": {"setting": chosen}, "results": {"raised": {}},
                "case_overrides": {"raised": {"likelihood": other}}}
        setting, case, missing = tables.lcdm_post_setting(
            records=None, probe="3x2pt", mcmc={"likelihood": controls, "camb": {}},
            post_native={"setting": chosen}, cost=(data, "cost", "post", "raised"),
            allow_raised=True,
        )
        assert case == "raised" and not missing
        assert setting["likelihood"]["nonlimber_tolerance_ss"] == 0.
        assert setting["likelihood"]["adopt_limber_ss"] == 0
        assert setting["likelihood"]["lmax"] == 5001
        for key in ("adopt_limber_ss", "nonlimber_tolerance_ss"):
            assert key in tables.cost_diagnostic_label("likelihood." + key + "=0")


def test_profile_grid_merges_only_the_rounded_minimum():
    from cocoa_hybrid_sampling import _profile_grid

    true_minimum = np.nextafter(0.5, 1.)
    np.testing.assert_array_equal(_profile_grid(0., 1., 3, true_minimum), [0., true_minimum, 1.])
    np.testing.assert_array_equal(_profile_grid(0., 1., 3, .51), [0., .5, .51, 1.])
