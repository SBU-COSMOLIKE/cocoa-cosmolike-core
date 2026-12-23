import itertools
import os
import subprocess
import sys
import tempfile


def exercise_other(package, threads):
    if package == "torch":
        import torch

        torch.set_num_threads(threads)
        matrix = torch.rand(1000, 1000)
        assert torch.isfinite((matrix @ matrix).sum())
    elif package == "sklearn":
        import numpy as np
        from sklearn.cluster import KMeans

        model = KMeans(8, n_init=1, random_state=0).fit(
            np.random.default_rng(0).random((20000, 8))
        )
        assert np.isfinite(model.inertia_)
    else:
        import numpy as np
        import camb

        params = camb.set_params(H0=67.0, ombh2=0.022, omch2=0.12, mnu=0.06)
        results = camb.get_background(params)
        assert np.isfinite(results.angular_diameter_distance(0.5))


def openmp_counts():
    from threadpoolctl import threadpool_info

    return {
        pool["filepath"]: pool["num_threads"]
        for pool in threadpool_info()
        if pool["user_api"] == "openmp"
    }


def check_case(package, order, threads):
    # On Linux deliberately expose symbols from earlier extensions.
    if sys.platform == "linux":
        sys.setdlopenflags(sys.getdlopenflags() | os.RTLD_GLOBAL)
    import numpy as np
    from threadpoolctl import threadpool_limits

    if order == "first":
        exercise_other(package, threads)

    import cosmolike_core as cl

    cl.initialize(n_threads=3)
    raw = cl.raw
    nsource = 5
    source = cl.analytic_nz.smail_tomographic_nz(
        z_grid=np.linspace(0.005, 3.5, 700),
        z0=0.13, alpha=0.78, sigma_z0=0.05, n_equal_bins=nsource,
    )
    raw.init_probes(possible_probes="xi")
    raw.init_cosmo_runmode(is_linear=False)
    raw.init_photoz_conventions(interpolation_type=1, zmid_convention=1)
    raw.init_source_sample_size(Ntomo=nsource)
    raw.set_source_sample(nofz=source)
    raw.init_ntomo_powerspectra()
    raw.init_IA(ia_model=0, ia_redshift_evolution=3, ia_code=0)
    raw.set_nuisance_ia(A1=np.array([0.5, 0.0]), A2=np.zeros(2), B_TA=np.zeros(1))
    raw.set_nuisance_shear_photoz(bias=np.zeros(nsource))
    raw.set_nuisance_shear_calib(M=np.zeros(nsource))
    cosmology = dict(omegam=0.3, omegab=0.05, H0=67.0)
    tables = cl.get_camb_cosmology(**cosmology, ns=0.97, As_1e9=2.1)
    raw.set_cosmology(**cosmology, **tables)
    radii = np.geomspace(0.5, 20.0, 32)
    ell = np.array([100.0])

    def variance():
        return raw.sigma2_gauss(R=radii, a=0.8)

    baseline = variance()
    shear = raw.C_ss_tomo_limber(ell)[0]
    assert np.all(np.isfinite(baseline)) and np.all(baseline > 0.0)
    assert np.all(np.isfinite(shear)) and np.any(shear != 0.0)
    exercise_other(package, threads)
    with threadpool_limits(limits=threads, user_api="openmp"):
        external = openmp_counts()
        if package != "camb":
            assert external, package
        assert all(count == threads for count in external.values()), external
        # Force a new table evaluation and check that the other packages'
        # thread settings survive both the native setter and the parallel work.
        cl.set_omp_threads(3)
        assert raw.threepcf.get_omp_threads() == 3
        assert openmp_counts() == external
        raw.reset_cache()
        np.testing.assert_array_equal(variance(), baseline)
        raw.set_nuisance_shear_photoz(bias=np.full(nsource, 1e-3))
        shifted = raw.C_ss_tomo_limber(ell)[0]
        assert np.all(np.isfinite(shifted)) and not np.array_equal(shifted, shear)
        raw.set_nuisance_shear_photoz(bias=np.zeros(nsource))
        np.testing.assert_array_equal(raw.C_ss_tomo_limber(ell)[0], shear)
        assert openmp_counts() == external
        exercise_other(package, threads)
    print(f"{package}, {order}, {threads} threads: {baseline[0]}", flush=True)


def main():
    if len(sys.argv) > 1:
        check_case(sys.argv[1], sys.argv[2], int(sys.argv[3]))
        return

    for package, order, threads in itertools.product(
        ("torch", "sklearn", "camb"), ("first", "after"), (1, 4),
    ):
        env = os.environ.copy()
        env.update(OMP_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS="1",
                   MKL_NUM_THREADS="1")
        env.pop("PYTHONPATH", None)
        env.pop("ROOTDIR", None)
        with tempfile.TemporaryDirectory() as directory:
            subprocess.run(
                [sys.executable, "-I", os.path.abspath(__file__), package, order, str(threads)],
                env=env, cwd=directory, check=True, timeout=300,
            )


if __name__ == "__main__":
    main()
