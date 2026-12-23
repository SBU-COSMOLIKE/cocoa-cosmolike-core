"""Check the OpenMP team inside a standalone call and after it returns."""

import ctypes
import os
import subprocess
import sys

import numpy as np
import pytest

import cosmolike_core as cl


@pytest.mark.parametrize("setting, expected", [
    (None, 0),
    ("4,2", 4),
    (" 3, 2 ", 3),
    ("0", 0),
    ("-1", 0),
    ("3,", 0),
    ("2,abc", 0),
    ("2147483648", 0),
])
def test_request_at_import(
    setting,   # OMP_NUM_THREADS as supplied by the shell
    expected,  # first level, or zero for the runtime default
):
    # A new process reads the environment before importing the library.
    env = os.environ.copy()
    env.pop("OMP_NUM_THREADS", None)
    if setting is not None:
        env["OMP_NUM_THREADS"] = setting
    script = (
        "import os\n"
        "before = os.environ.get('OMP_NUM_THREADS')\n"
        "import cosmolike_core as cl\n"
        "assert os.environ.get('OMP_NUM_THREADS') == before\n"
        f"assert cl.raw._requested_omp_threads() == {expected}\n"
    )
    subprocess.run(
        [sys.executable, "-I", "-c", script],
        env=env,
        check=True,
        timeout=60,
    )


def test_openmp_settings_are_local_to_each_call():
    """Measure the team during conversion of real arrays in several bindings."""
    raw = cl.raw
    runtime = ctypes.CDLL(raw.__file__)
    previous = runtime.omp_get_max_threads()
    dynamic = runtime.omp_get_dynamic()
    target = raw.threepcf.get_omp_threads()
    observed = []

    class Sample:
        # NumPy asks for the array inside the binding. This measures the
        # active team even for calls that reject the supplied physics.
        def __init__(self, values):
            self.values = values

        def __array__(self, dtype=None, copy=None):
            observed.append((runtime.omp_get_max_threads(), runtime.omp_get_dynamic()))
            return np.asarray(self.values, dtype=dtype)

    def check_team():
        assert observed
        assert set(observed) == {(3, 0)}
        observed.clear()
        assert runtime.omp_get_max_threads() == 2
        assert runtime.omp_get_dynamic() == 1

    try:
        runtime.omp_set_num_threads(2)
        runtime.omp_set_dynamic(1)
        cl.initialize(n_threads=4)
        raw.threepcf.set_omp_threads(nthreads=3)
        assert raw._requested_omp_threads() == 3
        with pytest.raises(ValueError):
            raw.set_omp_threads(0)
        assert raw.threepcf.get_omp_threads() == 3
        raw.set_distances(
            z=Sample(np.arange(5.)),
            chi=1000. * np.arange(5.),
        )
        check_team()
        with pytest.raises(RuntimeError, match="power"):
            raw.sigma2_gauss(R=Sample([1.0]), a=0.8)
        check_team()
        with pytest.raises(ValueError, match="monopole|C0"):
            raw.covariance_mask_pair_area(
                edges_rad=Sample([0.03, 0.04]),
                mask_cl=np.ones(3),
                area_sr=1.0,
                scalar_kernel=np.ones((1, 3)),
            )
        check_team()
        with pytest.raises(ValueError, match="phi"):
            raw.threepcf.notebook.TransformPlan(
                ell=Sample(np.geomspace(1., 10., 8)),
                phi=np.array([0.]),
                indices=[0, 1],
                lmax=2,
                mmax=2,
            )
        check_team()
    finally:
        raw.initial_setup()
        raw.set_omp_threads(target)
        runtime.omp_set_num_threads(previous)
        runtime.omp_set_dynamic(dynamic)


def test_long_native_calls_require_keywords():
    """Check constructors, arrays, setters and both scalar and array overloads."""
    raw = cl.raw
    with pytest.raises(TypeError):
        raw.init_accuracy_boost(1., 0)
    with pytest.raises(TypeError):
        raw.set_nuisance_bias([1.], [0.], [0.], [0.], [0.])
    with pytest.raises(TypeError):
        raw.p_gg(1., 0.8, 0, 0)
    with pytest.raises(TypeError):
        raw.C_cs_tomo_limber(20., 0, 0, 0)
    with pytest.raises(TypeError):
        raw.covariance_bandpower_operator([2], [10], 2, 9)
    with pytest.raises(TypeError):
        raw.threepcf.notebook.TwoBesselPlan(np.geomspace(1., 10., 8), 2)
