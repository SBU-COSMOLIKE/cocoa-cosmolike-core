"""Synthetic stencil checks for the optional native shear early exit."""

import json
import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest

from shared_test_units import baseline_yamls
from shared_test_units.projection_suites import nonlimber_tolerance_suite


class BaseInterface:
    def __init__(self):
        self.calls = []

    def init_nonlimber_tolerance(self, *, gg_tol, gs_tol):
        self.calls.append(("galaxy", gg_tol, gs_tol))

    def init_lowrank_nonlimber_gg(self, *, flag, nrank, lmax):
        self.calls.append(("engine", flag, nrank, lmax))

    def init_lmax_nonlimber(self, *, lmax):
        self.calls.append(("cap", lmax))

    def init_accuracy_boost(self, *, accuracy_boost, integration_accuracy, **kwargs):
        self.calls.append(("accuracy", accuracy_boost, integration_accuracy))

    def init_adopt_limber_ss(self, *, adopt_limber_ss):
        self.calls.append(("shear_switch", adopt_limber_ss))


class ShearInterface(BaseInterface):
    def init_nonlimber_tolerance_ss(self, *, ss_tol):
        self.calls.append(("shear_tolerance", ss_tol))
        self.ss_tol = ss_tol

    def get_nonlimber_tolerance_ss(self):
        return self.ss_tol


class SetterOnlyInterface(BaseInterface):
    def init_nonlimber_tolerance_ss(self, *, ss_tol):
        self.calls.append(("shear_tolerance", ss_tol))
        self.ss_tol = ss_tol


def fixture_suite(tmp_path, monkeypatch, interface, noise=None):
    fake_package = types.ModuleType("cosmolike_notebook_utils")
    fake_fisher = types.ModuleType("cosmolike_notebook_utils.fisher")

    def ordinary_noise(vector_at, *, index, h, CV, AccuracyBoost, invcov):
        vector_at(CV)
        return {"sigma": 0.001 + index * 0.0001}

    fake_fisher.get_stencil_noise = noise or ordinary_noise
    fake_package.fisher = fake_fisher
    monkeypatch.setitem(sys.modules, "cosmolike_notebook_utils", fake_package)
    monkeypatch.setitem(sys.modules, "cosmolike_notebook_utils.fisher", fake_fisher)
    u = SimpleNamespace(
        TESTS_DIR=str(tmp_path / "project" / "tests"),
        evaluate_chi2=lambda *args, **kwargs: None,
        require_cocoa_environment=lambda: None,
    )
    suite = nonlimber_tolerance_suite(
        u=u, name="SyntheticStencil", example="example2",
        bias_parameter="B1", expected_defaults=(0.002, 0.01),
    )
    suite.ci = interface
    suite.production = {
        "gg_tol": 0.002, "gs_tol": 0.01, "ss_tol": 0.0002,
        "adopt_limber_ss": 0, "accuracy_boost": 1.0,
        "integration_accuracy": 0, "probe_integration_factors": {},
        "lmax_nonlimber": 225, "lowrank_flag": 0,
        "lowrank_rank": 5, "lowrank_lmax": 150,
    }
    suite.point = {"w": -1.0, "w0pwa": -1.0, "B1": 1.5}
    suite.plane = {"transform": np.eye(2)}
    suite.plane_names = ("w", "w0pwa")
    suite.icov = np.eye(1)
    suite.measurements = {}

    def vector_at(cls, param, AccuracyBoost=1.0):
        cls.last_vector = np.array([float(param[0])])
        return cls.last_vector

    suite._vector_at = classmethod(vector_at)
    monkeypatch.setattr(
        baseline_yamls, "record_path",
        lambda *, tests_dir, name: str(tmp_path / name),
    )
    return suite


def test_zero_and_nonzero_measurement_restore_and_three_item_cache(tmp_path, monkeypatch):
    native = ShearInterface()
    suite = fixture_suite(tmp_path, monkeypatch, native)
    zero = suite._measure("SVD", 150, (0.0, 0.0))
    assert ("shear_tolerance", 0.0) in native.calls
    assert native.calls[-3:] == [
        ("shear_tolerance", 0.0002), ("cap", 225),
        ("engine", 0, 5, 150),
    ]
    assert native.ss_tol == 0.0002
    assert list(suite.measurements) == [("SVD", 150, (0.0, 0.0))]
    calls = len(native.calls)
    assert suite._measure("SVD", 150, (0.0, 0.0)) is zero
    assert len(native.calls) == calls

    native.calls.clear()
    suite._measure("SVD", 200, (0.001, 0.0005))
    assert ("shear_tolerance", 0.0) not in native.calls
    assert native.calls.count(("shear_tolerance", 0.0002)) == 2
    assert native.ss_tol == 0.0002
    assert all(len(key) == 3 for key in suite.measurements)


def test_measurement_exception_restores_shear(tmp_path, monkeypatch):
    def failed_noise(*args, **kwargs):
        raise RuntimeError("synthetic stencil failure")

    native = ShearInterface()
    suite = fixture_suite(tmp_path, monkeypatch, native, failed_noise)
    with pytest.raises(RuntimeError, match="synthetic stencil failure"):
        suite._measure("SVD", 150, (0.0, 0.0))
    assert ("shear_tolerance", 0.0) in native.calls
    assert native.ss_tol == 0.0002
    assert suite.measurements == {}


def test_zero_readback_refusal_still_restores(tmp_path, monkeypatch):
    class WrongReadback(ShearInterface):
        def get_nonlimber_tolerance_ss(self):
            return 0.0002

    native = WrongReadback()
    suite = fixture_suite(tmp_path, monkeypatch, native)
    with pytest.raises(AssertionError, match="did not become zero"):
        suite._measure("SVD", 150, (0.0, 0.0))
    assert native.ss_tol == 0.0002


def test_shear_setter_without_readback_is_still_used(tmp_path, monkeypatch):
    native = SetterOnlyInterface()
    suite = fixture_suite(tmp_path, monkeypatch, native)
    suite._measure("SVD", 150, (0.0, 0.0))
    assert ("shear_tolerance", 0.0) in native.calls
    assert native.ss_tol == 0.0002


@pytest.mark.parametrize("adopt_limber_ss", [0, 1])
def test_record_adds_shear_fields_without_changing_existing_keys(
        tmp_path, monkeypatch, adopt_limber_ss):
    suite = fixture_suite(tmp_path, monkeypatch, ShearInterface())
    suite.production["adopt_limber_ss"] = adopt_limber_ss
    suite._measure("SVD", 150, (0.0, 0.0))
    suite._measure("SVD", 200, (0.001, 0.0005))
    object.__new__(suite)._write_stencil_record()
    record = json.loads((tmp_path / "nonlimber_stencil_level0.json").read_text())
    configuration = record["configuration"]
    assert configuration["adopt_limber_ss"] == adopt_limber_ss
    assert configuration["ordinary_early_exit_ss"] == 0.0002
    assert configuration["stencil_early_exit_ss"] == 0.0
    assert configuration["ordinary_early_exits_gg_gs"] == [0.002, 0.01]
    assert configuration["stencil_early_exits_gg_gs"] == [0.0, 0.0]
    assert list(record["whitened_fourth_difference_divided_by_sqrt70"]) == [
        "SVD_cap_150"]


def test_interface_without_shear_setter_keeps_old_record(tmp_path, monkeypatch):
    native = BaseInterface()
    suite = fixture_suite(tmp_path, monkeypatch, native)
    suite._measure("SVD", 150, (0.0, 0.0))
    object.__new__(suite)._write_stencil_record()
    configuration = json.loads(
        (tmp_path / "nonlimber_stencil_level0.json").read_text())["configuration"]
    assert "adopt_limber_ss" not in configuration
    assert "ordinary_early_exit_ss" not in configuration
    assert "stencil_early_exit_ss" not in configuration
