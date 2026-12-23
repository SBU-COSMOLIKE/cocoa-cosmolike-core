"""C-FAST-PT, halo-model and lensing three-point demonstration.

The example prints C-FAST-PT tables and halo-model diagnostics, builds a
native BiHalofit matter-bispectrum grid and evaluates one source-bin
triplet: the projected bispectrum, the four natural shear components and
a finite-bin aperture moment. It demonstrates the transform; des_3pcf.py
computes the DES aperture-mass data vector with the likelihood's
triangle selection.

How to read this module
-----------------------
  - cfastpt_and_halo: FAST-PT tables and halo diagnostics of the active
    native model;
  - make_threepcf_model: the BiHalofit baseline and the owning native
    three-point model;
  - run_lsst_y1_threepcf: the setup, the two steps above, the projections
    and the printed samples, in numbered sections. The setup imports the
    analytic survey of lsst_y1_fourier_cl_and_fisher.py, runs its own
    CAMB calculation with cl.run_camb at AccuracyBoost = 1, without
    extra log-k nodes, and installs it with cl.set_cosmology.

--debug [FILE.npz] saves those CAMB tables (label fiducial) and their
comparison with CosmoLike in a separate archive.

Requires the optional CAMB dependency and the native BiHalofit extension.
This example prepares a full native matter-bispectrum grid, so it can
take time and memory. Run from the repository root:

    python python/examples/lsst_y1_cfastpt_and_3pcf.py --threads 4
"""

import argparse

import numpy as np

import cosmolike_core as cl
from cosmolike_core import raw
from cosmolike_core.theory.bihalofit.model import (
    BiHalofitProducer, bispectrum_axes, fit_redshifts,
)
from _common import (
    add_debug_argument,
    debug_archive,
    record_comparison,
    save_debug,
)
# Python puts the folder of the running script first on sys.path, so this
# import finds the sibling file in python/examples/.
from lsst_y1_fourier_cl_and_fisher import (
    FIDUCIAL_A1,
    FIDUCIAL_COSMOLOGY,
    NLENS,
    FIDUCIAL_BIAS,
    _set_bias_ia,
    prepare_lsst_catalogs,
    set_zero_offsets,
)


# The native distance and power wrappers measure length in c/H0. This
# factor converts them to Mpc/h for BiHalofit: c/(100 km/s/Mpc).
C_OVER_H0 = 2997.92458  # Mpc/h


def cfastpt_and_halo():
    """Return FAST-PT tables and representative halo diagnostics.

    Arguments:
        None. The active native cosmology and lens samples are used.

    Returns:
        Dictionary of IA/bias FAST-PT tables and 40-point halo arrays at
        z = 0.3. k_hmpc is in h/Mpc, mass_msun_h in solar masses/h,
        powers in (Mpc/h)^3, and the other arrays are dimensionless.

    Side effects:
        Installs the illustrative HOD for each of five lens bins and may
        fill native cached interpolation tables.
    """
    ia = raw.get_cfastpt_IA_table()
    bias = raw.get_cfastpt_bias_table()
    # Scale factor of redshift 0.3; 40 wavenumbers from 0.01 to 10 h/Mpc
    # and 40 halo masses from 1e11 to 1e15 Msun/h.
    a = 1.0 / 1.3
    kh = np.geomspace(
        0.01,
        10.0,
        40,
    )
    k = kh * C_OVER_H0  # native dimensionless wavenumber k*c/H0
    masses = np.geomspace(
        1e11,
        1e15,
        40,
    )
    # Field code 1 selects cold-dark-matter-plus-baryon (cb) power.
    variance = np.asarray(raw.sigma2_field(
        masses,
        a,
        1,
    )).ravel()
    # Peak height is the collapse threshold divided by the rms contrast.
    nu = 1.686 / np.sqrt(variance)
    # One representative halo of 1e13 Msun/h for the NFW profile.
    mass = 1e13
    concentration = raw.conc(mass, a)

    # The Coupon et al. occupations enter a lens-bin-indexed native table.
    # Install all five bins even though p_gm and p_gg below read bin 0.
    for bin_index in range(NLENS):
        raw.set_HOD(bin_index)
    return {
        "ia_table": ia,
        "bias_table": bias,
        "k_hmpc": kh,
        "p_linear": np.asarray(raw.p_lin(k, a)).ravel() * C_OVER_H0**3,
        "p_nonlinear": np.asarray(raw.Pdelta(k, a)).ravel() * C_OVER_H0**3,
        "mass_msun_h": masses,
        "sigma2_cb": variance,
        "fnu": np.asarray(raw.fnu(nu, a)).ravel(),
        "halo_bias": np.asarray(raw.hb1nu(nu, a)).ravel(),
        "nfw": np.asarray(raw.u_nfw_c(
            c=concentration,
            k=k,
            m=mass,
            a=a,
        )).ravel(),
        "p_gm": np.asarray(raw.p_gm(
            k,
            a,
            0,
        )).ravel() * C_OVER_H0**3,
        "p_gg": np.asarray(raw.p_gg(
            k=k,
            a=a,
            ni=0,
            nj=0,
        )).ravel() * C_OVER_H0**3,
        # The example is dark-matter-only (DMO), so this ratio is 1.
        "baryon_ratio": np.asarray(raw.baryon_ratio(k, a)).ravel(),
    }


def make_threepcf_model(
    source_nz,  # redshift and source-bin distribution columns
    camb_tables,  # CAMB power and background arrays
    n_threads=None,  # native OpenMP thread count
    cosmology=FIDUCIAL_COSMOLOGY,  # parameters used to build the tables
):
    """Build a native BiHalofit baseline and an owning 3PCF model.

    Arguments:
        source_nz   = array with redshift in column 0 and five normalized
                      source-bin distributions in the remaining columns.
        camb_tables = CAMB arrays from the same cosmology and power
                      sampling.
        n_threads   = optional OpenMP thread count for BiHalofit.
        cosmology   = parameters used for camb_tables and the active
                      native state; the default preserves the worked
                      fiducial example. mnu must be zero because the
                      matter-fraction expression below assumes
                      pressureless matter scales as (1+z)^3.

    Returns:
        Owning native model with the nonlinear matter and source tables.

    Raises:
        ValueError for nonzero mnu or a nonzero CAMB neutrino density,
        before any table is read. RuntimeError when the native BiHalofit
        table builder is missing.

    Side effects:
        Reads the active native cosmology and builds a BiHalofit grid.
    """
    neutrino_mass = cosmology.get("mnu", 0.0)
    if isinstance(neutrino_mass, (bool, np.bool_)) or 0.0 != neutrino_mass:
        raise ValueError(
            f"3PCF cosmology has mnu={neutrino_mass!r} eV. This "
            "background requires 0.0 eV. Recompute CAMB and native "
            "tables for massless neutrinos."
        )
    # The CAMB helper defaults to a nonzero mass when mnu is omitted.
    # Check its output as well as the parameters supplied to this example.
    neutrino_density = camb_tables.get("omegan2", 0.0)
    if isinstance(neutrino_density, (bool, np.bool_)) or 0.0 != neutrino_density:
        raise ValueError(
            f"CAMB tables have omegan2={neutrino_density!r}. The 3PCF "
            "background requires zero neutrino density. Recompute "
            "them with mnu=0."
        )
    k = 10.0 ** camb_tables["log10k_2D"]
    z_power = np.asarray(camb_tables["z_2D"])
    # Include the entire analytic source support in the background model.
    last = np.searchsorted(
        z_power,
        source_nz[-1, 0],
        side="right",
    ) + 1
    z = z_power[:last]
    a = 1.0 / (1.0 + z)
    # CAMB lnP is stored as (nk, nz). The first column is P(k,z=0).
    linear0 = np.exp(
        np.asarray(camb_tables["lnP_linear"]).reshape(k.size, -1)[:, 0]
    )
    # The model needs redshift-major rows, restricted to source support.
    nonlinear = np.exp(
        np.asarray(camb_tables["lnP_nonlinear"]).reshape(k.size, -1)[:, :last].T
    )
    chi = np.asarray(raw.chi(a)).ravel() * C_OVER_H0
    dz_dchi = np.asarray(raw.hoverh0(a)).ravel() / C_OVER_H0
    growth = np.asarray(raw.growfac(a)).ravel()
    omega_m = cosmology["omegam"]
    # For massless neutrinos, Omega_m(z) = Omega_m0*(1+z)^3/E(z)^2.
    # dz_dchi*c/H0 recovers the native dimensionless expansion E(z).
    omega_m_z = omega_m * (1.0 + z)**3 / (dz_dchi * C_OVER_H0)**2

    # Use the same linear-power amplitude and the core variance fit
    # quantities, with the producer's standard 33 fit nodes.
    fit_z = fit_redshifts(z[-1])
    # Each native result is (R_NL in Mpc/h, n_eff, sigma8).
    fit_rows = []
    for redshift in fit_z:
        fit_rows.append(raw.bihalofit_background(1.0 / (1.0 + redshift)))
    fit_values = np.array(fit_rows)
    sigma8 = fit_values[0, 2]
    producer = BiHalofitProducer(
        **bispectrum_axes(z[-1]),
        use_native_table=True,
        omp_threads=n_threads,
    )
    baseline = producer.prepare(
        tables={
            "k": k,
            "p_linear0": linear0,
            "z": z,
            "growth": growth,
            "omega_m_z": omega_m_z,
            "ns": cosmology["ns"],
            "sigma8": sigma8,
        },
        variance={
            "z": fit_z,
            "rnl": fit_values[:, 0],
            "neff": fit_values[:, 1],
            "sigma8": fit_values[:, 2],
        },
    )
    if "native" != baseline["metadata"]["table_builder"]:
        raise RuntimeError(
            f"BiHalofit table_builder={baseline['metadata']['table_builder']!r}. "
            "This example requires the native extension. Install a wheel "
            "with the native BiHalofit table builder."
        )
    model = raw.threepcf.notebook.PhysicsModelWithBispectrum(
        k=k,
        p_linear0=linear0,
        z=z,
        p_nonlinear=nonlinear,
        chi=chi,
        dz_dchi=dz_dchi,
        growth=growth,
        sources=source_nz[:, 1:].T,
        source_z=source_nz[:, 0],
        omega_m=omega_m,
        sigma8=sigma8,
        omega_m_z=baseline["background_omega_m_z"],
        baseline=baseline["native"],
        los_zmin=0.005,
        nlos=129,
        kernel_nz=401,
        table_boost=8,
    )
    return model


def run_lsst_y1_threepcf(
    n_threads=4,  # OpenMP workers
    *,
    debug=None,   # optional CAMB comparison
):
    """Evaluate the fiducial projected bispectrum and two FFTLog observables.

    Arguments:
        n_threads = positive native and BiHalofit OpenMP thread count.
        debug     = dictionary of _common.debug_archive, or None; the CAMB
                    run is recorded under the label fiducial.

    Returns:
        (diagnostics, matter, projected, real, imag, aperture): the
        dictionary of cfastpt_and_halo, the matter and projected
        bispectra, the real and imaginary natural components, and a
        finite-bin aperture moment.

    Side effects:
        Resets the native model, builds 3PCF tables, and prints samples.
    """
    # --- 1. THE ANALYTIC SURVEY AND THE C-FAST-PT AND HALO DIAGNOSTICS ---

    _, source_nz = prepare_lsst_catalogs(
        n_threads=n_threads,
        accuracy_boost=1.0,
        ia_model="NLA",
        use_nonlimber_gg=False,
    )
    # The bispectrum calculation uses the original CAMB grid. Its own
    # projection table already has the required interpolation refinement.
    run = cl.run_camb(**FIDUCIAL_COSMOLOGY, AccuracyBoost=1.0)
    cl.set_cosmology(run)
    record_comparison(debug, run, "fiducial")
    _set_bias_ia(b1=FIDUCIAL_BIAS, A1=FIDUCIAL_A1)
    set_zero_offsets()
    camb_tables = run.tables
    diagnostics = cfastpt_and_halo()
    print(
        "C-FAST-PT IA table:",
        sorted(diagnostics["ia_table"]),
        flush=True,
    )
    print(
        "C-FAST-PT bias table:",
        sorted(diagnostics["bias_table"]),
        flush=True,
    )
    for name in (
        "p_linear",
        "p_nonlinear",
        "sigma2_cb",
        "fnu",
        "halo_bias",
        "nfw",
        "p_gm",
        "p_gg",
        "baryon_ratio",
    ):
        unit = "(Mpc/h)^3" if name.startswith("p_") else "dimensionless"
        print(f"{name} [{unit}]: {diagnostics[name][0]:.8g}", flush=True)

    # --- 2. THE NATIVE THREE-POINT MODEL AND TWO BISPECTRA ---

    model = make_threepcf_model(
        source_nz=source_nz,
        camb_tables=camb_tables,
        n_threads=n_threads,
        cosmology=FIDUCIAL_COSMOLOGY,
    )
    # NLA amplitude of the Fourier example; bins puts the highest source
    # bin (index 4) on all three legs. The matter bispectrum uses sides of
    # 0.1 h/Mpc at z = 0.5; the projected one has three multipoles of 100.
    ia = {"a1": FIDUCIAL_A1}
    bins = np.full(
        3,
        4,
        dtype=np.int32,
    )
    matter = model.matter_notebook(
        sides=np.full((1, 3), 0.1),
        redshifts=np.array([0.5]),
    )
    projected = model.projected_notebook(
        sides=np.full((1, 3), 100.0),
        bins=bins,
        parameters=ia,
    )

    # --- 3. NATURAL COMPONENTS AND THE APERTURE MOMENT ---

    # One ordered source triplet uses the native projected interpolation
    # grid. Multipoles ell are dimensionless; angular sides use radians.
    # The plan keeps the sides between 0.5 and 80 arcminutes, 63 opening
    # angles, multipoles up to 20 and the TreeCorr sign convention; the
    # filter is 10 arcminutes on each leg.
    ell = np.geomspace(
        0.1,
        1e5,
        512,
    )
    grid = model.projection_grid_notebook(bins, parameters=ia)
    multipoles = grid.multipoles_notebook(ell)
    # Reversing increasing ell makes theta=1/ell increase, as the FFTLog
    # transform plan requires.
    theta_full = 1.0 / ell[::-1]
    arcmin = np.pi / (180.0 * 60.0)
    indices = np.flatnonzero(
        (theta_full >= 0.5 * arcmin) & (theta_full <= 80 * arcmin)
    )
    phi_count = 63
    dphi = np.pi / phi_count
    # Midpoints of opening-angle cells avoid either endpoint at 0 and pi.
    phi = (np.arange(phi_count) + 0.5) * dphi
    dlnt = np.log(ell[1] / ell[0])
    filters = np.full((1, 3), 10.0) * arcmin

    notebook = raw.threepcf.notebook
    plan = notebook.TransformPlan(
        ell=ell,
        phi=phi,
        indices=indices,
        lmax=20,
        mmax=20,
        dlnt=dlnt,
        dphi=dphi,
        convention="treecorr",
    )
    real, imag = notebook.natural_components(plan, multipoles)
    # Each theta bin is logarithmic; shift its lower edge to its
    # geometric center for the finite-bin aperture weights.
    theta_representative = plan.theta * np.exp(0.5 * dlnt)
    weights_real, weights_imag = notebook.aperture_weights(
        d2=theta_representative,
        d3=theta_representative,
        phi=phi,
        dlnd=dlnt,
        dphi=dphi,
        filters=filters,
    )
    aperture = notebook.aperture_from_grid(
        plan=plan,
        grid=grid,
        weights_real=weights_real,
        weights_imag=weights_imag,
    )

    # --- 4. CHECK AND PRINT ONE VALUE OF EACH RESULT ---

    for name, value in (
        ("BiHalofit B_m [redshift 0.5, k=0.1 h/Mpc, (Mpc/h)^6]", matter),
        ("Projected B_EEE [ell=100, dimensionless]", projected),
        ("Natural components, real [dimensionless]", real),
        ("Natural components, imaginary [dimensionless]", imag),
        ("10 arcmin aperture moment [dimensionless]", aperture),
    ):
        if not np.all(np.isfinite(value)):
            count = np.count_nonzero(~np.isfinite(value))
            raise RuntimeError(
                f"{name} contains {count} nonfinite entries. The example "
                "requires finite predictions. Check the active cosmology "
                "and numerical settings."
            )
        print(f"{name}: {np.asarray(value).ravel()[0]:.8g}")
    return diagnostics, matter, projected, real, imag, aperture


# Command line: --threads N sets the native and BiHalofit OpenMP workers
# (4 if absent). --debug [FILE.npz] is checked before the calculation and
# its archive is written after it (_common.py).
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--threads",
        type=int,
        default=4,
    )
    add_debug_argument(parser)
    arguments = parser.parse_args()
    debug = debug_archive(parser, arguments)
    run_lsst_y1_threepcf(n_threads=arguments.threads, debug=debug)
    save_debug(arguments.debug, debug)
