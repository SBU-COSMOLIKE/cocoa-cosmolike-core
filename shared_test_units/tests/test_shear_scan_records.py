"""Check the scan row shapes and README lookup for shear tolerances."""

import pytest

from shared_test_units.nonlimber_checks import example_setting
from shared_test_units.nonlimber_scans import RealSettingsScan
from shared_test_units.readme_tables_dv import scan_row, setting_label
from shared_test_units.readme_tables_w0wa_native import LADDER, nmodels_cell


@pytest.mark.parametrize("shear_active", [False, True])
def test_shipped_setting_is_a_real_scan_row(shear_active):
    driver = object.__new__(RealSettingsScan)
    driver.SCAN_SETTINGS = (
        (225, 0.001, 0.0002),
        (225, 0.0, 0.0),
        (800, 0.0, 0.0),
    )
    driver.REFERENCE_CAP = 800
    shipped = {
        "lmax_nonlimber": 225,
        "nonlimber_tolerance_gg": 0.0 if shear_active else 0.001,
        "nonlimber_tolerance_gs": 0.0 if shear_active else 0.0002,
        "nonlimber_tolerance_ss": 0.0002,
    }
    settings, reference_index = driver.build_settings(
        space="real", shear_active=shear_active, production_ss=0.0002,
    )
    setting = example_setting(shipped=shipped, shear_active=shear_active)
    assert setting in settings
    assert ("ss_tol" in setting) == shear_active
    assert ("ss_tol" in settings[reference_index]) == shear_active


def test_scan_row_distinguishes_shear_tolerances_and_reads_legacy_table():
    setting = {
        "lmax_nonlimber": "225",
        "nonlimber_tolerance_gg": "0",
        "nonlimber_tolerance_gs": "0",
        "nonlimber_tolerance_ss": "0.0002",
    }
    lines = [
        "| cap | tol gg | tol gs | tol ss | score |",
        "| --- | --- | --- | --- | --- |",
        "| 225 | 0 | 0 | 0 | zero |",
        "| 225 | 0 | 0 | 0.0002 | shipped |",
    ]
    assert scan_row(lines=lines, setting=setting, path="scan.txt")["score"] == "shipped"
    assert setting_label(role="MCMC", setting=setting).endswith("ss 0.0002")

    legacy = [
        "| cap | tol gg | tol gs | score |",
        "| --- | --- | --- | --- |",
        "| 225 | 0 | 0 | legacy |",
    ]
    assert scan_row(lines=legacy, setting=setting, path="old.txt")["score"] == "legacy"
    with pytest.raises(KeyError, match="nonlimber_tolerance_ss"):
        scan_row(lines=lines, setting={key: value for key, value in setting.items()
                                        if key != "nonlimber_tolerance_ss"}, path="scan.txt")


def test_w0wa_shear_rung_and_boosted_tolerance():
    names = [name for name, _ in LADDER]
    assert names.index("nonlimber_ss") < names.index("zero_early_exit")
    cell = nmodels_cell(
        setting={"likelihood": {"accuracyboost": 2,
                                "nonlimber_tolerance_ss": 0.0002}},
        key=("likelihood", "nonlimber_tolerance_ss"), where="record",
    )
    assert cell.startswith("0.0002 (")
