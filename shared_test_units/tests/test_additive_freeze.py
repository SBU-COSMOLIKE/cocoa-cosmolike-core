"""Small, native-free checks for retaining additive frozen references."""

import json
from types import SimpleNamespace

import pytest

from shared_test_units import freeze
from shared_test_units.harness import CocoaTestHarness


def test_refresh_and_manifest_keep_additive_points(tmp_path, monkeypatch):
    tests = tmp_path / "lsst_y1" / "tests"
    frozen = tests / "frozen"
    data = frozen / "data"
    data.mkdir(parents=True)
    reference_file = frozen / "reference_chi2.json"
    manifest_file = tmp_path / "manifest_sha256.json"
    harness = object.__new__(CocoaTestHarness)
    harness.frozen_dir = str(frozen)
    harness.manifest_file = str(manifest_file)
    monkeypatch.setenv("OMP_NUM_THREADS", "2")

    names = ("strong_tatt_example2", "higher_order_example2")
    original = {"_meta": {}, "example2_nla": 1.0}
    parameters = (
        {"LSST_A1_1": .6, "LSST_A1_2": .27, "LSST_A2_1": -.94,
         "LSST_A2_2": .41, "LSST_BTA_1": 1.},
        {"LSST_B2_1": .2, "LSST_BMAG_1": .3, "LSST_PM1": .4},
    )
    for name, changes in zip(names, parameters, strict=True):
        kind = name.removesuffix("_example2")
        record = {"kind": kind, "example": "example2",
                  "changes": changes,
                  "likelihood_overrides": {} if kind == "strong_tatt" else {"adopt_limber_gs": 0}}
        freeze.write_json(frozen / f"{name}.json", record)
        (data / f"{name}.modelvector").write_text("0 1.25\n1 2.5\n")
        original[name] = 3.0
    freeze.write_json(reference_file, original)
    u = SimpleNamespace(
        TESTS_DIR=str(tests), FROZEN_DIR=str(frozen), REFERENCE_FILE=str(reference_file),
        MANIFEST_FILE=str(manifest_file), EXAMPLES={"example2": {}},
        compute_manifest=harness.compute_manifest,
        single_model_chi2=lambda example, **kwargs: 1.5,
    )
    freeze.write_manifest(u)
    harness.verify_frozen()
    assert set(freeze._installed_additive_records(u)) == set(names)

    freeze.refresh_references(u, "example2", "2026-12-23T00:00:00Z")
    refreshed = json.loads(reference_file.read_text())
    assert refreshed["example2_nla"] == 1.5
    assert all(refreshed[name] == original[name] for name in names)
    freeze.write_manifest(u)
    harness.verify_frozen()
    pinned = json.loads(manifest_file.read_text())["files"]
    assert all(f"frozen/{name}.json" in pinned for name in names)
    assert all(f"frozen/data/{name}.modelvector" in pinned for name in names)

    # A record changed without a matching pin must fail preflight before
    # --overwrite can remove the existing frozen tree.
    with (frozen / f"{names[0]}.json").open("a") as handle:
        handle.write("\n")
    with pytest.raises(ValueError, match="not pinned"):
        freeze._installed_additive_records(u)
