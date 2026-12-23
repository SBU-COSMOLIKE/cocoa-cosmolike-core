"""Synthetic DES-like tomographic third-order aperture-mass prediction.

Four analytic source samples, a DES-sized survey area, and four aperture
radii define a vector of 80 third moments. A native BiHalofit bispectrum
supplies the lensing mean using the finite side-angle-side triangle
selection and numerical settings of the DES likelihood. The example
produces the data vector and its plots.

compute() shows the stages in order:
  1. smail_tomographic_nz: four analytic source samples with equal counts;
  2. make_des_model: one CAMB run on the project's own grid (125
     redshifts from 0 to 3.1 and 256 wavenumbers from 1e-5 to 1e3 h/Mpc),
     the BiHalofit variance fit and the native matter-bispectrum table,
     assembled into a native 3PCF model;
  3. finite_sas_mean: the DES finite side-angle-side (SAS) projection of
     the 20 source triplets (i <= j <= k) at the four aperture radii;
  4. the archive: the 80 moments with their triplets and radii, and the
     grids that define the calculation.
The triangle selection acts inside the projection, so mask keeps all 80
moments. The example saves no covariance: a full-aperture covariance
would integrate over triangles that the DES measurement excludes.

The native 3PCF model receives the CAMB arrays directly and owns them,
with its own radial (line-of-sight) model on 129 nodes. The run is never
installed with cl.set_cosmology. --debug [FILE.npz] saves the CAMB
tables under the label mean and compares the model's distances on its
129 nodes with an independent natural cubic spline through the CAMB
distances (_common.record_comparison).

Run from the repository root after installing cosmolike-core[camb]:

    python python/examples/des_3pcf.py --threads 4 --output aperture.npz

Add --plots DIRECTORY to draw the figure; --help lists every option.
"""

from itertools import combinations_with_replacement

import numpy as np

import cosmolike_core as cl
from cosmolike_core.analytic_nz import smail_tomographic_nz
from cosmolike_core.theory.bihalofit.model import (
    BiHalofitProducer, bispectrum_axes,
)
from cosmolike_core.theory.bihalofit.variance import ReferenceVariance

from _common import (
    MCMC_COSMOLOGY, Y3_SIGMA_E, Y3_SOURCE_DENSITY, record_comparison, run_example,
)


# Four source bins over 4143 square degrees. The aperture radii are in
# arcminutes, equal on all three legs of the third moment.
NSOURCE = 4
AREA_DEG2 = 4143.0
RADII_ARCMIN = np.array([
    7.0,
    14.0,
    25.0,
    40.0,
])
ARCMIN_TO_RAD = np.pi / (180.0 * 60.0)

# Pure gravitational lensing with zero IA and feedback. power_mode 2 reads
# the full nonlinear P(k, z) table in the alignment terms (0 scales the
# linear power by D^2, 1 the z = 0 nonlinear power). The parameters left
# out keep their native defaults: zero alignment amplitudes and no
# baryonic feedback.
PARAMETERS = {"power_mode": 2}


# Numerical settings from DES 3PCF's likelihood/joint_shear.yaml and
# mcmc/EXAMPLE_EMUL2_MCMC3.yaml. Use CAMB in this standalone example.
#   - ZMAX, POWER_NZ, POWER_NK: 125 redshifts from 0 to 3.1 and 256
#     wavenumbers from 1e-5 to 1e3 h/Mpc for the matter power;
#   - SOURCE_NZ: redshift samples of the source n(z) from 0 to ZMAX;
#   - SAS_EDGES_ARCMIN: 20 logarithmic bins of the two measured triangle
#     sides, from 0.5 to 80 arcminutes, kept from a lower edge of 8;
#   - PHI_BINS: opening-angle cells between 0 and pi;
#   - MAP_LMAX, MAP_MMAX: largest multipole indices of the angular
#     expansion of the three-point function.
# PROJECTION_SETTINGS sets the projected-bispectrum grids: the multipole
# range (ell_min, ell_max), the node counts of the triangle grid (nr, nu,
# nv, np, npu_*, nshape), of the multipole stage (nell, npsi_*, npsi) and
# of the angular integration (nmu_*), their refinement factors, and the
# four interpolation options (signed_baseline, residual_scaling,
# shape_stretch, psi_scale). cosmolike/3pcf/README.md and NUMERICS.md
# define each key.
DES_COSMOLOGY = MCMC_COSMOLOGY.copy()
ZMAX = 3.1
POWER_NZ = 125
POWER_NK = 256
SOURCE_NZ = 9601
SAS_EDGES_ARCMIN = np.geomspace(
    0.5,
    80.0,
    21,
)
SAS_LOWER_CUT_ARCMIN = 8.0
PHI_BINS = 63
MAP_LMAX = 20
MAP_MMAX = 20
PROJECTION_SETTINGS = dict(
    ell_min=0.001,
    ell_max=300000.0,
    epmu=0.0001,
    nr=32,
    nu=24,
    nv=24,
    np=32,
    npu_log=24,
    npu_linear=24,
    nell=64,
    npsi_log=32,
    npsi_linear=32,
    nmu_log=32,
    nmu_linear=32,
    lmax=MAP_LMAX,
    reference_mode=False,
    table_boost=2,
    multipole_boost=2,
    npsi=80,
    nshape=160,
    shape_stretch=10.1062201,
    signed_baseline=1,
    residual_scaling=1,
    psi_scale=0.02,
    prepare_multipoles=1,
)


def make_des_model(
    source_nz,              # z and source densities by bin
    threads,                # OpenMP workers
    *,
    debug=None,             # optional CAMB and radial tables
):
    """Build the DES MCMC physics tables directly from a single CAMB run.

    cl.TableGrids passes the project's grid to cl.run_camb: the same 125
    redshifts from 0 to ZMAX for distances, power and the CAMB transfer
    functions, and 256 uniform log10(k) nodes from -5 to 3, k in h/Mpc.
    CAMB runs with explicit accuracy: boost 1, kmax = 5/Mpc, its own
    k sampling (k_per_logint = 0), no CMB spectra and HMCode2020.

    Arguments:
      source_nz = array [n_z, 5]: redshift, then four normalized source
                  n(z).
      threads   = positive OpenMP worker count of the BiHalofit table.
      debug     = dictionary of _common.debug_archive, or None.

    Returns:
      (model, grids): the native PhysicsModelWithBispectrum, which owns
      its tables and its 129-node radial model, and the dictionary
      power_z [125], power_k_hmpc [256] in h/Mpc and bihalofit_grid_shape,
      the node counts of the bispectrum table along z, log k, log u and v.

    Raises:
      RuntimeError when the native BiHalofit table builder is missing.

    Side effects:
      Prints one progress line. With debug, records the run under the
      label mean. The run is not installed in the shared two-point model.
    """
    cosmology = DES_COSMOLOGY
    z = np.linspace(
        0.0,
        ZMAX,
        POWER_NZ,
    )
    k = np.geomspace(
        1.0e-5,
        1.0e3,
        POWER_NK,
    )
    logk = np.linspace(
        -5.0,
        3.0,
        POWER_NK,
    )
    grids = cl.TableGrids(
        z_1D=z,
        z_2D=z,
        z_camb=z,
        log10k_2D=logk,
    )
    # The DES model reads linear powers and D(z) directly. A round trip
    # through ln(P) or the scaled growth table would change the last bits.
    run = cl.run_camb(
        **cosmology,
        grids=grids,
        explicit_accuracy=True,
        CAMBAccuracyBoost=1.0,
        lAccuracyBoost=1.0,
        kmax=5.0,
        k_per_logint=0,
        want_cls=False,
        halofit_version="mead2020",
        _include_unlogged_power=True,
    )
    p_linear0 = run._unlogged_power["p_linear0"]
    p_nonlinear = run._unlogged_power["p_nonlinear"]
    growth = run._unlogged_power["growth"]
    chi = run.tables["chi"]
    dz_dchi = run.dz_dchi
    omega_m_z = run.omega_m_z
    sigma8 = run.sigma8

    # The project uses the local BiHalofit variance fit, including its
    # scalar normalization for the reference finite-k sigma8 integral.
    # Keep the resulting normalized linear spectrum and fit anchors in
    # the model while the nonlinear spectrum remains the CAMB prediction.
    fit_settings = dict(
        fit_nz=33,
        table_boost=8,
        source_readers=False,
        variance_nodes=1000,
        slope_nodes=2000,
        radius_rtol=1.0e-5,
    )
    tables = dict(
        k=k,
        p_linear0=p_linear0,
        z=z,
        growth=growth,
        omega_m_z=omega_m_z,
        ns=cosmology["ns"],
        sigma8=sigma8,
    )
    (
        variance,
        normalization,
        _,
    ) = ReferenceVariance().prepare(tables, **fit_settings)
    tables["p_linear0"] = p_linear0 * normalization
    print("Building the native DES BiHalofit table", flush=True)
    producer = BiHalofitProducer(
        **bispectrum_axes(ZMAX),
        use_native_table=True,
        omp_threads=threads,
    )
    baseline = producer.prepare(
        tables=tables,
        variance=variance,
        **fit_settings,
    )
    builder = baseline["metadata"]["table_builder"]
    if "native" != builder:
        raise RuntimeError(
            f"BiHalofit selected {builder!r}. DES 3PCF needs the native builder. "
            "Reinstall cosmolike-core with the BiHalofit extension."
        )
    model = cl.raw.threepcf.notebook.PhysicsModelWithBispectrum(
        k=k,
        p_linear0=tables["p_linear0"],
        z=z,
        p_nonlinear=p_nonlinear,
        chi=chi,
        dz_dchi=dz_dchi,
        growth=growth,
        sources=source_nz[:, 1:].T,
        source_z=source_nz[:, 0],
        omega_m=float(omega_m_z[0]),
        sigma8=sigma8,
        omega_m_z=omega_m_z,
        baseline=baseline["native"],
        los_zmin=0.005,
        nlos=129,
        kernel_nz=401,
        table_boost=8,
        source_readers=False,
    )
    if debug is not None:
        record_comparison(
            debug=debug,
            run=run,
            label="mean",
            radial=model.radial(),
        )
    # Node count of the bispectrum table along each of its four axes.
    axes = ("z", "logk", "logu", "v")
    grid_shape = [baseline["native"][axis].size for axis in axes]
    return model, dict(
        power_z=z,
        power_k_hmpc=k,
        bihalofit_grid_shape=np.array(grid_shape),
    )


def finite_sas_mean(
    model,                  # native matter and projection tables
    triplets,               # ordered source-bin triples
):
    """Project the finite side-angle-side triangle estimator of DES Y3.

    A triangle has two measured sides in logarithmic bins and the opening
    angle phi between them. The transform plan maps the projected
    bispectrum to the natural shear components on these triangles, and
    the aperture weights integrate them against the compensated filter of
    each radius.

    Arguments:
      model    = native model of make_des_model.
      triplets = int32 array [20, 3] of source bins (i <= j <= k).

    Returns:
      (signal, grids): the moments [80], four radii per triplet with the
      radius fastest (dimensionless), and the dictionary fft_ell (the FFT
      multipole grid), phi (opening angles in radians) and
      sas_theta_lower_arcmin (the kept lower side edges).

    Side effects:
      Prints one progress line.
    """
    threepcf = cl.raw.threepcf
    notebook = threepcf.notebook
    # Apply the same cut as the DES likelihood to the lower edges of
    # the two measured triangle sides. Their third side follows from
    # the opening angle. Keep every one of the four aperture radii.
    # theta: kept lower edges in radians; dlnt: the logarithmic bin width;
    # phi: the centers of the 63 opening-angle cells, inside (0, pi).
    lower = SAS_EDGES_ARCMIN[:-1]
    theta = lower[lower >= SAS_LOWER_CUT_ARCMIN] * ARCMIN_TO_RAD
    dlnt = np.log(SAS_EDGES_ARCMIN[1] / SAS_EDGES_ARCMIN[0])
    dphi = np.pi / PHI_BINS
    phi = (np.arange(PHI_BINS) + 0.5) * dphi
    ell, indices = threepcf.aligned_fft_grid(
        theta_lower=theta,
        dlnt=dlnt,
        ell_min=0.01,
        ell_max=100000.0,
        minimum_size=512,
    )
    # The standalone notebook bindings expose the same transform and
    # projection kernels as the DES likelihood. Build the plan and its
    # weights explicitly using the likelihood's geometric representative.
    plan = notebook.TransformPlan(
        ell=ell,
        phi=phi,
        indices=indices,
        lmax=MAP_LMAX,
        mmax=MAP_MMAX,
        dlnt=dlnt,
        window=False,
        npsi=200,
        padding=0,
        projection="centroid",
        ordered_legs=True,
    )
    # sides: the geometric center of each kept side bin. filters [4, 3]:
    # each aperture radius in radians, repeated on the three legs.
    sides = theta * np.exp(0.5 * dlnt)
    filters = np.repeat(
        (RADII_ARCMIN * ARCMIN_TO_RAD)[:, None],
        3,
        axis=1,
    )
    weights_real, weights_imag = notebook.aperture_weights(
        d2=sides,
        d3=sides,
        phi=phi,
        dlnd=dlnt,
        dphi=dphi,
        filters=filters,
    )
    settings = threepcf.accuracy_projection_settings(
        accuracy=threepcf.init_3pcf_accuracy(), baseline=PROJECTION_SETTINGS,
    )
    # Prepare all twenty ordered source triplets in one batch, sharing
    # the physical triangle and line-of-sight work. Zero IA and
    # calibration offsets define the illustrative gravity-only mean.
    print("Projecting DES finite-SAS aperture moments", flush=True)
    grids = model.projection_grids_notebook(
        bins=triplets,
        parameters=PARAMETERS,
        settings=settings,
    )
    moments = []
    for grid in grids:
        aperture = plan.aperture_from_grid(
            grid=grid,
            weights_real=weights_real,
            weights_imag=weights_imag,
        )
        moments.append(aperture)
    signal = np.concatenate(moments)
    return signal, dict(
        fft_ell=ell,
        phi=phi,
        sas_theta_lower_arcmin=theta/ARCMIN_TO_RAD,
    )


def compute(
    threads=4,   # OpenMP workers
    *,
    debug=None,  # optional CAMB and radial tables
):
    """Return the finite-SAS prediction using DES MCMC numerical settings.

    Arguments:
      threads = positive OpenMP worker count.
      debug   = dictionary of _common.debug_archive, or None.

    Returns:
      The archive dictionary: signal [80], mask (all True), probe Map3,
      bins [80, 3], theta_arcmin [80], the source inputs and the grids
      of the calculation. It has no covariance key.

    Raises:
      ValueError when the projection returns a wrong shape or nonfinite
      moments.
    """
    # Stage 1: four source bins with equal counts on 9601 redshifts.
    source_nz = smail_tomographic_nz(
        z_grid=np.linspace(
            0.0,
            ZMAX,
            SOURCE_NZ,
        ),
        z0=0.48,
        alpha=1.5,
        sigma_z0=0.05,
        n_equal_bins=NSOURCE,
    )
    # Stage 2: the native physics model.
    cl.initialize(n_threads=threads)
    model, physics_grids = make_des_model(
        source_nz=source_nz,
        threads=threads,
        debug=debug,
    )
    # combinations_with_replacement yields the 20 triplets i <= j <= k of
    # the four bins in increasing order; each row of bins repeats its
    # triplet once per radius, and theta_arcmin cycles through the radii.
    combinations = combinations_with_replacement(range(NSOURCE), 3)
    triplets = np.array(list(combinations), dtype=np.int32)
    bins = np.repeat(
        triplets,
        RADII_ARCMIN.size,
        axis=0,
    )
    theta_arcmin = np.tile(RADII_ARCMIN, triplets.shape[0])
    # Stage 3: the finite-SAS projection.
    signal, transform_grids = finite_sas_mean(model=model, triplets=triplets)
    if signal.shape != theta_arcmin.shape or not np.isfinite(signal).all():
        raise ValueError(
            f"Invalid DES finite-SAS prediction of shape {signal.shape}. "
            f"Check the triangle cuts and request one finite moment per "
            f"triplet and radius, with shape {theta_arcmin.shape}."
        )
    # Stage 4: the archive. All eighty DES Map3 rows survive. The triangle
    # selection was performed inside the projection rather than by
    # rejecting radii.
    return dict(
        signal=signal,
        mask=np.ones(signal.size, dtype=bool),
        probe=np.full(signal.size, "Map3"),
        bins=bins,
        theta_arcmin=theta_arcmin,
        source_nz=source_nz,
        source_density_arcmin2=Y3_SOURCE_DENSITY,
        sigma_e_component=Y3_SIGMA_E,
        area_deg2=AREA_DEG2,
        aperture_estimator="finite_sas",
        sas_edges_arcmin=SAS_EDGES_ARCMIN,
        sas_side_keep=SAS_EDGES_ARCMIN[:-1] >= SAS_LOWER_CUT_ARCMIN,
        cosmology_parameter=np.array(list(DES_COSMOLOGY)),
        cosmology_value=np.array(list(DES_COSMOLOGY.values())),
        **physics_grids,
        **transform_grids,
    )


if __name__ == "__main__":
    run_example(compute=compute, description=__doc__)
