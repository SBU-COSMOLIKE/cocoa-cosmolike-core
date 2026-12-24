"""Small model-free checks of the shipped shear controls in settings scans."""

from types import SimpleNamespace

import numpy as np
import pytest

from shared_test_units.nonlimber_scans import RealSettingsScan


def _driver(tmp_path):
    driver = object.__new__(RealSettingsScan)
    project = tmp_path / "survey"
    (project / "tests").mkdir(parents=True)
    (project / "likelihood").mkdir()
    driver.TESTS_DIR = str(project / "tests")
    driver.SHIPPED_KEYS = (
        "lmax_nonlimber", "nonlimber_tolerance_gg", "nonlimber_tolerance_gs",
    )
    driver.u = SimpleNamespace(
        NMODELS_EXAMPLES=[("example2", "sample")],
        EXAMPLES={"example2": {"provenance": "EXAMPLE_EVALUATE2.yaml"}},
    )
    return driver, project


@pytest.mark.parametrize(
    "declared_switch, example_switch, active",
    [(1, None, False), (1, 0, True), (0, 1, False), (0, None, True)],
)
def test_shipped_shear_tolerance_follows_effective_switch(
    tmp_path, declared_switch, example_switch, active,
):
    driver, project = _driver(tmp_path)
    (project / "likelihood/combo_3x2pt.yaml").write_text(
        "lmax_nonlimber: 225\n"
        "nonlimber_tolerance_gg: 0.001\n"
        "nonlimber_tolerance_gs: 0.0002\n"
        "nonlimber_tolerance_ss: 0.0002\n"
        f"adopt_limber_ss: {declared_switch}\n"
    )
    source = ("  survey.combo_3x2pt: {}\n" if example_switch is None
              else f"  survey.combo_3x2pt:\n    adopt_limber_ss: {example_switch}\n")
    (project / "EXAMPLE_EVALUATE2.yaml").write_text("likelihood:\n" + source)
    shipped, _ = driver.read_shipped_values("survey.combo_3x2pt")
    assert ("nonlimber_tolerance_ss" in shipped) is active
    if active:
        assert shipped["nonlimber_tolerance_ss"] == 0.0002
    assert len(shipped) == 3 + int(active)


def test_production_shear_tolerance_requires_active_retained_shear():
    recorded = {
        "lmax_nonlimber": 225,
        "nonlimber_tolerance_gg": 0.001,
        "nonlimber_tolerance_gs": 0.0002,
        "nonlimber_tolerance_ss": 0.0002,
    }
    ci = SimpleNamespace(
        compute_data_vector_3x2pt_real_sizes=lambda: (1, 1),
        init_nonlimber_tolerance_ss=lambda ss_tol: None,
        get_nonlimber_tolerance_ss=lambda: 0.0002,
    )
    like = SimpleNamespace(adopt_limber_ss=0, nonlimber_tolerance_ss=0.0002)
    active = RealSettingsScan.active_real_shear(like, ci, np.eye(2), "real")
    assert active
    assert RealSettingsScan.production_setting(recorded, active, ci) == {
        "cap": 225, "gg_tol": 0.001, "gs_tol": 0.0002, "ss_tol": 0.0002,
    }

    masked = np.diag([0.0, 1.0])
    assert not RealSettingsScan.active_real_shear(like, ci, masked, "real")
    assert "ss_tol" not in RealSettingsScan.production_setting(recorded, False, ci)
    like.adopt_limber_ss = 1
    assert not RealSettingsScan.active_real_shear(like, ci, np.eye(2), "real")
    assert "ss_tol" not in RealSettingsScan.production_setting(recorded, False, ci)
    assert "ss_tol" not in RealSettingsScan.production_setting(
        {**recorded, "nonlimber_tolerance_ss": None}, True, ci,
    )
    assert "ss_tol" not in RealSettingsScan.production_setting(
        recorded, True, SimpleNamespace(),
    )


@pytest.mark.parametrize("active", [False, True])
def test_record_footer_mentions_shear_tolerance_only_for_active_scan(
    tmp_path, monkeypatch, active,
):
    driver, project = _driver(tmp_path)
    driver.REFERENCE_CAP = 800
    driver.REFERENCE_PAIR = (0.0, 0.0)
    driver.STABILITY_CAP = 600
    driver.DELTA_CHI2_LIMIT = 0.2
    driver.u.settings_lines = lambda **kwargs: []
    driver.choose_setting = lambda **kwargs: {
        "chosen": 0, "order": [0], "warning": [], "passing": [0],
    }
    driver.reference_stability = lambda **kwargs: []
    captured = {}
    driver.write_record = lambda **kwargs: captured.update(kwargs)
    from shared_test_units import reference_store
    monkeypatch.setattr(reference_store, "usage_lines", lambda context: [])

    setting = {"cap": 800, "gg_tol": 0.0, "gs_tol": 0.0}
    if active:
        setting["ss_tol"] = 0.0
    shipped = {
        "lmax_nonlimber": 225,
        "nonlimber_tolerance_gg": 0.001,
        "nonlimber_tolerance_gs": 0.0002,
        "nonlimber_tolerance_ss": 0.0002,
    }
    inputs = {
        "bank": "focused", "points": [{}], "held": np.array([False]),
        "example": "example2", "configuration": "EXAMPLE_EVALUATE2.yaml",
        "archive": "points.npz", "archive_sha256": "abc", "info": {},
        "likelihood": "survey.combo_3x2pt",
    }
    result = ({0: ([0.0], [0.0], np.array([0.0]))}, None, {})
    status = driver.summarize_scan(
        gathered=[result], inputs=inputs, settings=[setting],
        reference_index=0, in_use=None, recorded={}, space="real",
        shipped=shipped, class_yaml="class + example", threads=2, size=1,
        camb_physics={}, record=str(project / "record.txt"),
        reference_store_use=(object(), "key", object(), np.eye(1)),
    )
    assert status == 0
    footer = next(line for line in captured["footer"]
                  if line.startswith("Lambda-CDM example, the shipped MCMC setting"))
    assert ("nonlimber_tolerance_ss 0.0002" in footer) is active
