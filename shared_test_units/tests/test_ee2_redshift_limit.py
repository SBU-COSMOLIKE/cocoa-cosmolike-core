"""Check EuclidEmulator2's fixed redshift capacity without loading it."""

import sys

import numpy as np
import pytest

from cosmolike_notebook_utils.camb_cosmology import _euclidemu2_ln_boost, run_camb


@pytest.mark.parametrize("mode,count", [(1, 1010), (1, 1011), (2, 1011)])
def test_ee2_redshift_limit_is_checked_before_camb(monkeypatch, mode, count):
    monkeypatch.setitem(sys.modules, "camb", None)
    # Exactly count nodes lie below 10. CAMB owns the last node in either mode.
    z = np.linspace(0.0, 10.0, count+1)
    error = (pytest.raises(ValueError, match=r"EuclidEmulator::Bvec.*1,010")
             if mode == 1 and count == 1011
             else pytest.raises(ModuleNotFoundError, match="CAMB calculation"))
    with error:
        run_camb(
            omegam=0.3, omegab=0.05, H0=70.0, ns=0.96, As_1e9=2.1,
            z_2D=z, non_linear_emul=mode,
        )


def test_direct_ee2_boost_checks_number_passed_to_emulator(monkeypatch):
    monkeypatch.setitem(sys.modules, "euclidemu2", None)
    z = np.linspace(0.0, 9.9, 1011)
    k = np.array([-2.0, -1.0])
    with pytest.raises(ValueError, match=r"EuclidEmulator::Bvec.*1,010"):
        _euclidemu2_ln_boost({}, z, k)
    with pytest.raises(ModuleNotFoundError, match="euclidemu2"):
        _euclidemu2_ln_boost({}, z[:-1], k)
