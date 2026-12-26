import json
from types import SimpleNamespace

import pytest

from shared_test_units import accuracy_and_grid, freeze, native_integration, w0wa_scoring


def test_native_mcmc_floor_includes_working_example(tmp_path, monkeypatch):
    tests = tmp_path / "project/tests"
    defaults = tests.parent / "likelihood"
    defaults.mkdir(parents=True)
    (defaults / "cosmic_shear.yaml").write_text('integration_accuracy_gg: 4\n')
    working = tmp_path / "run/yamls"
    working.mkdir(parents=True)
    example = working / "EXAMPLE_EVALUATE1.yaml"
    example.write_text(json.dumps({
        "theory": {},
        "likelihood": {"survey.source": {
            "integration_accuracy": -3,
            "integration_accuracy_ss": 1,
            "integration_accuracy_gs": 8,
        }},
    }))
    keys = native_integration.NATIVE_KEYS
    like = "survey.cosmic_shear"
    frozen = {"likelihood": {like: dict(zip(keys, (1, 2, 1, 2), strict=True))}}
    u = SimpleNamespace(
        TESTS_DIR=str(tests),
        EXAMPLES={"example1": {"likelihood": like, "source_likelihood": "survey.source",
                               "provenance": str(example)}},
        load_frozen_info=lambda **kwargs: frozen,
    )
    families = {"shear": {"example": "example1", "tatt": False}}
    monkeypatch.delenv("COCOA_TEST_YAMLS", raising=False)
    assert native_integration._native_mcmc_floor(u, families, keys) == (1, 2, 1, 4)
    monkeypatch.setenv("COCOA_TEST_YAMLS", str(working))
    assert native_integration._native_mcmc_floor(u, families, keys) == (3, 2, 8, 4)
    assert native_integration._native_mcmc_floor(
        u, families, keys, inputs_factory=lambda config: (frozen, {}),
    ) == (1, 2, 1, 2)


@pytest.mark.parametrize("replay_native,working_run", [(False, False), (False, True),
                                                        (True, False)])
def test_broad_grid_replays_native_working_controls(
    tmp_path, monkeypatch, replay_native, working_run,
):
    grid = accuracy_and_grid
    default = (0, 1., 1., 1.)
    selected = (2, 4., 2., 1.)
    keys = native_integration.NATIVE_KEYS
    like = "survey.cosmic_shear"
    source_like = "survey.source"
    tests = tmp_path / "tests"
    defaults = tmp_path / "likelihood"
    defaults.mkdir()
    options = dict(zip(keys, default, strict=True))
    options.update(accuracyboost=1, internal_accuracyboost=1, kmax_boltzmann=5,
                   nonlimber_accuracyboost=1, nonlimber_zmax=4)
    options.update(dict.fromkeys(native_integration.NATIVE_NONLIMBER_KEYS, 0))
    (defaults / "cosmic_shear.yaml").write_text(json.dumps(options))
    camb = dict(halofit_version="mead2020", nnu=3.046, standard_neutrino_neff=3.046)
    theory = {"camb": {"extra_args": camb}}
    working = dict(zip(keys, selected, strict=True))
    working["pk_k_refinement"] = 4  # A different grid control stays installed.
    example = tmp_path / "EXAMPLE_EVALUATE1.yaml"
    example.write_text(json.dumps({"likelihood": {source_like: working}, "theory": theory}))
    u = SimpleNamespace(
        TESTS_DIR=str(tests), test_output=str, sha256_of=lambda path: "bank",
        EXAMPLES={"example1": {"likelihood": like, "source_likelihood": source_like,
                               "provenance": str(example)}},
    )
    scan = grid.GridScan(u, {}, "test", replay_native=replay_native)
    monkeypatch.setattr(scan, "broad_points", lambda: ([(1, {})], str(tmp_path / "bank")))
    monkeypatch.setattr(freeze, "_CAMB_FREEZE_PINS", ())
    monkeypatch.setattr(grid.suites, "_shipped_setting", lambda *args: default)
    monkeypatch.setattr(
        grid.suites, "_native_trial_info",
        lambda **kwargs: ({"likelihood": {like: dict(options)}, "theory": theory}, like, ()),
    )
    monkeypatch.delenv("COCOA_TEST_YAMLS", raising=False)
    if working_run:
        monkeypatch.setenv("COCOA_TEST_YAMLS", str(tmp_path))
    result = scan.load_inputs("shear_nla", "broad", "pk_z")
    block = result["info"]["likelihood"][like]
    assert tuple(block[key] for key in keys) == (
        selected if replay_native or working_run else default
    )
    assert block["pk_k_refinement"] == 4
    assert block["pk_z_refinement"] == grid.EFFECTS["pk_z"]["candidates"][0][0]


def test_lcdm_post_floor_pins_integer_grid_refinements(monkeypatch):
    driver = w0wa_scoring.W0waAccuracyDriver()
    keys = ("pk_k_refinement", "fastpt_refinement", "lensing_efficiency_refinement")
    values = dict(zip(keys, (4., 2., 8.), strict=True))
    monkeypatch.setattr(driver, "NATIVE_NUMERICAL", keys, raising=False)
    monkeypatch.setattr(driver, "lcdm_post_record_values", lambda *args: {})
    monkeypatch.setattr(driver, "verify_lcdm_start", lambda *args: {"native": values})
    floor = driver.lcdm_post_floor("shear", records=[])
    assert floor == values
    assert all(type(value) is int for value in floor.values())
    for key in keys:
        assert driver.lcdm_floor_problems(dict(floor, **{key: 1}), floor) == [
            f"{key} 1 (floor {floor[key]})",
        ]


def test_table1_row_reuse_requires_verified_computation(tmp_path):
    path = tmp_path / "table1_postprocessing.txt"
    digest = "a" * 64
    header = "# computation identity sha256 (canonical JSON): "
    table = (
        "# setting sha256 (canonical JSON): settings\n"
        "# finer reference setting sha256 (canonical JSON): finer\n"
        "# timing ΛCDM MCMC setting sha256 (canonical JSON): baseline\n"
        "# focused points: focused.txt, rows sha256 focused\n"
        "# broad points: prior.txt, rows sha256 broad\n"
        "# times (report only, 1 OpenMP threads)\n"
        "broad 0 0.02 3 4\n"
    )

    def rows(**options):
        return w0wa_scoring.old_record_rows(
            path, "settings", "finer", "focused", "broad",
            environment={"OMP_NUM_THREADS": "1"}, baseline_sha="baseline", **options,
        )

    path.write_text(table)
    assert rows() == {("broad", 0): (0.02, 3., 4.)}
    with pytest.raises(ValueError, match="matching computation identity"):
        rows(computation_sha=digest)
    path.write_text(header + digest + "\n" + table)
    assert rows(computation_sha=digest) == {("broad", 0): (0.02, 3., 4.)}
    with pytest.raises(ValueError, match="matching computation identity"):
        rows(computation_sha="b" * 64)
    path.write_text(header + digest + "\n" + path.read_text())
    with pytest.raises(ValueError, match="matching computation identity"):
        rows(computation_sha=digest)


@pytest.mark.parametrize("change", ["source", "physics", "missing provenance"])
def test_postprocessing_reselect_rejects_stale_provenance(tmp_path, change):
    driver = w0wa_scoring.W0waAccuracyDriver()
    driver.COMPUTATION_ROOTS = ("source/",)
    driver.THREE_POINT_ROOT = "source/3pcf/"
    provenance = {
        "files": {"source/model.c": "source"},
        "prior_physics_sha256": "physics",
        "candidates": "candidates",
        "finer": "finer",
    }
    record = {}
    if change == "source":
        record["provenance"] = dict(provenance, files={"source/model.c": "changed"})
    if change == "physics":
        record["provenance"] = dict(provenance, prior_physics_sha256="changed")
    path = tmp_path / "cosmolike_postprocessing.json"
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="without --reselect"):
        driver.cosmolike_post_reselect("shear", {}, [], path, source=provenance)
