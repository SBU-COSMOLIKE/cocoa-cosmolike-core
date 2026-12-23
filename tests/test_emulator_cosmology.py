"""Exercise the optional EMUL2 tables and fail early on unsupported models."""
from importlib import import_module
import os
from pathlib import Path
import sys

import numpy as np
import pytest

import cosmolike_core as cl
from cosmolike_notebook_utils import emulator_cosmology as em
from cosmolike_notebook_utils.camb_cosmology import _CAMB_TABLE_KEYS

POINT = dict(omegam=.3, omegab=.04, H0=67.32, ns=.96605, As_1e9=2.1)


@pytest.mark.parametrize("changes,match", [
    ({"omegam": .48}, "omegam"), ({"omegab": 0.}, "omegab"),
    ({"omegab": .07, "H0": 80.}, "omegabh2"),
    ({"H0": 54.}, "H0"), ({"H0": True}, "H0"),
    ({"As_1e9": .9}, "As_1e9"), ({"ns": 1.07}, "ns"),
    ({"ns": np.inf}, "ns"), ({"ns": np.nan}, "ns"),
    ({"mnu": 0.}, "mnu"), ({"wa": .1, "w0pwa": -1.}, "conflicts"),
    ({"w": -1.36}, "w="), ({"w0pwa": -.69}, "w0pwa"),
    ({"w0pwa": -3.1}, "w0pwa"), ({"w": False}, "w"),
    ({"non_linear_emul": 1}, "non_linear_emul"), ({"n_eff": 4.}, "n_eff"),
    ({"halofit_version": "takahashi"}, "halofit_version"),
    ({"num_massive_neutrinos": 2}, "num_massive_neutrinos"),
    ({"growth_k": 0.}, "growth_k"), ({"pk_z_refinement": .5}, "pk_z_refinement"),
    ({"extrap_kmax": 50.}, "extrap_kmax"),
    ({"settings": "post", "AccuracyBoost": 2.}, "AccuracyBoost"),
])
def test_reject_unsupported_before_loading_weights(changes, match):
    before = em._models.cache_info()
    with pytest.raises(ValueError, match=match):
        cl.run_emulator(**dict(POINT, **changes))
    assert em._models.cache_info() == before


@pytest.mark.parametrize("settings,nk,nz", [
    ("mcmc", 1500, 210), ("fisher", 1750, 419), ("post", 2000, 837),
])
def test_match_native_power_grid(settings, nk, nz):
    h = POINT["H0"]/100.
    z1, z2, zg, logk, k, kmax, growth_k, narrow = em._axes(h, settings, None, {})
    assert z1[-1] == 1100. and z2[-1] <= 50. and zg[-1] <= 50.
    assert z2.shape == (nz,) and logk.shape == k.shape == (nk,)
    np.testing.assert_array_equal(logk, np.linspace(-4.99, 2., nk) - np.log10(h))
    assert kmax == 250. * cl.camb_settings(settings).CLAccuracyBoost
    assert growth_k == .05 and not narrow


def test_custom_table_limits():
    h = .67
    z = np.linspace(0, 3, 13)
    logk = np.linspace(-3., 3., 11)
    axes = dict(z_1D=z, z_2D=z, z_camb=z, log10k_2D=logk)
    with pytest.raises(ValueError, match="range"):
        em._axes(h, None, cl.TableGrids(**axes), {})
    grids = cl.TableGrids(**axes, allow_narrow_k_range=True)
    _, _, _, k, physical, kmax, _, _ = em._axes(h, None, grids, {})
    np.testing.assert_array_equal(k, logk)
    assert kmax == 1.01 * physical[-1]
    for name, edge in (("z_1D", 1201.), ("z_2D", 51.)):
        with pytest.raises(ValueError, match=name):
            em._axes(h, None, None, {name: np.linspace(0, edge, 20)})


def test_real_emulator_tables_and_cache_isolation(tmp_path):
    if not os.environ.get("COCOA_EMULATORS_DATA"):
        pytest.skip("Set COCOA_EMULATORS_DATA for the trained-network test")
    cl.initialize(4)
    had_camb = "camb" in sys.modules
    first = cl.run_emulator(**POINT, settings="mcmc")
    cl.set_cosmology(first)
    second = cl.run_emulator(**POINT, w=-.9, wa=-.25, settings="fisher")
    assert second.sigma8 > 0 and first.sigma8 != second.sigma8
    assert not np.array_equal(first.tables["chi"], second.tables["chi"])
    replay = em.get_emulator_cosmology(**POINT, settings="mcmc")
    repeated = cl.get_emulator_cosmology(**POINT, settings="mcmc")
    assert len(replay) == len(repeated) == 10
    for name, table in zip(_CAMB_TABLE_KEYS, replay, strict=True):
        np.testing.assert_array_equal(first.tables[name], table)
        np.testing.assert_array_equal(repeated[name], table)
    assert ("camb" in sys.modules) == had_camb
    with pytest.raises(FileNotFoundError):
        cl.run_emulator(**POINT, data_dir=tmp_path)
    assert cl._current_requested_threads() == 4


@pytest.mark.parametrize("damage,match", [
    ("modified", "SHA-256 mismatch"),
    ("lfs", "git lfs pull"),
])
def test_eighth_asset_is_verified_before_either_provider(
    tmp_path, monkeypatch, damage, match,
):
    if not os.environ.get("COCOA_EMULATORS_DATA"):
        pytest.skip("Set COCOA_EMULATORS_DATA for the real asset verification test")
    pytest.importorskip("tensorflow")
    pytest.importorskip("torch")
    from cocoa_emulators.data import required_files, resolve_data_dir, verify_file

    names = required_files()
    assert len(names) == 8
    eighth = "BAO_SN_RES/w0wa/z_lin_w0wa.npy"
    assert names[-1] == eighth
    source = resolve_data_dir()
    # Verify the originals through the public checksum route. The first
    # seven remain real approved assets in the temporary data directory.
    approved = [verify_file(name, source) for name in names]
    for name, path in zip(names[:-1], approved[:-1], strict=True):
        destination = tmp_path / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.symlink_to(Path(path).resolve())

    target = tmp_path / eighth
    target.parent.mkdir(parents=True, exist_ok=True)
    if damage == "modified":
        payload = approved[-1].read_bytes()
        target.write_bytes(payload[:-1] + bytes([payload[-1] ^ 1]))
    else:
        target.write_bytes(
            b"version https://git-lfs.github.com/spec/v1\n"
            b"oid sha256:" + b"0" * 64 + b"\nsize 4936\n"
        )

    cl.run_emulator(**POINT, data_dir=source)
    valid = em._models(source, "cpu")

    def unexpected_provider(*args, **kwargs):
        raise AssertionError("provider constructed before all eight checks")

    monkeypatch.setattr(import_module("cocoa_emulators.emulmps.emulmps"),
                        "emulmps", unexpected_provider)
    monkeypatch.setattr(import_module("cocoa_emulators.emulbaosn.emulbaosn"),
                        "emulbaosn", unexpected_provider)
    before = em._models.cache_info()
    with pytest.raises(ValueError, match=match):
        cl.run_emulator(**POINT, data_dir=tmp_path)
    after = em._models.cache_info()
    assert after == before._replace(misses=before.misses + 1)
    assert em._models(source, "cpu") is valid
    assert em._models.cache_info() == after._replace(hits=after.hits + 1)


def test_mock_emulator_prediction():
    if not os.environ.get("COCOA_EMULATORS_DATA"):
        pytest.skip("Set COCOA_EMULATORS_DATA for the trained-network test")
    from cosmolike_notebook_utils import mock

    had_camb = "camb" in sys.modules
    _, xi, _ = mock.xi(theory="emulator", threads=2)
    _, shifted, _ = mock.xi(theory="emulator", omegam=.32, threads=2)
    _, again, _ = mock.xi(theory="emulator", threads=2)
    assert np.isfinite(xi).all() and not np.array_equal(xi, shifted)
    np.testing.assert_array_equal(again, xi)
    assert ("camb" in sys.modules) == had_camb
    assert cl._current_requested_threads() == 2
