"""The LSST Y1 and Roman three-probe examples.

The project's MCMC settings govern the prediction. The covariance is a
separate calculation at a fixed fiducial model. They share the survey's
redshift samples, measurement order and bin boundaries.
"""

import numpy as np
import cosmolike_core as cl
from cosmolike_notebook_utils.covariance.forecast import compute_forecast

from _common import COSMOLOGY, install_mcmc_cosmology, setup_optical


# EXAMPLE_EVALUATE2 in all three projects gives a point at which to
# evaluate the MCMC model. The synthetic histograms are generated locally.
POINT = dict(
    omegam=0.30,
    omegab=0.04,
    H0=67.32,
    ns=0.96605,
    As_1e9=2.1,
    mnu=0.06,
    w=-1.,
    wa=0.,
)


def roman_sample(
    z0,  # scale of the parent redshift distribution
    alpha,  # high-redshift cutoff exponent
    scatter,  # photometric redshift scatter
):
    """Split an analytic galaxy population into eight equal photo-z bins."""
    return cl.analytic_nz.smail_tomographic_nz(
        z_grid=np.arange(
            0.005,
            4.0,
            0.01,
        ),
        z0=z0,
        alpha=alpha,
        sigma_z0=scatter,
        n_equal_bins=8,
    )


def _left_edges(sample):
    """The project likelihoods expect left edges for the same bin heights."""
    result = sample.copy()
    dz = np.diff(sample[:, 0])
    np.testing.assert_allclose(
        dz,
        dz[0],
        rtol=1.e-11,
    )
    result[:, 0] = np.arange(len(sample)) * dz[0]
    np.testing.assert_allclose(
        result[:, 0] + dz[0]/2,
        sample[:, 0],
        rtol=1.e-11,
    )
    return result


def prediction(
    threads,  # OpenMP worker count
    survey,  # redshift samples and survey parameters
    excluded=(),  # lens-source pairs absent from the measurement
    theta_edges=None,  # real-space bin edges, or None for Fourier space
):
    """Evaluate the real- or Fourier-space model in the MCMC row order."""
    raw = cl.raw
    fourier = theta_edges is None
    if fourier:
        boost = 2.
        nonlimber_boost = 4.
        nonlimber_zmax = 5.
        gg_tolerance, gs_tolerance = 0.002, 0.01
        power_refinement = 2
        kmax = 20.
    else:
        boost = 1.
        nonlimber_boost = 1.
        nonlimber_zmax = 4.5
        gg_tolerance, gs_tolerance = 0.001, 0.0002
        power_refinement = 1
        kmax = 10.
    cl.initialize(
        n_threads=threads,
        accuracy_boost=boost,
        internal_accuracyboost=1.,
        integration_accuracy=0,
    )
    raw.init_probes(possible_probes="3x2pt")
    raw.init_survey_parameters(
        surveyname=survey["name"],
        area=survey["area"],
        sigma_e=survey["sigma_e"],
    )
    raw.init_cosmo_runmode(is_linear=False)
    if fourier:
        raw.init_binning_fourier(
            nells=15,
            lmin=30,
            lmax=4000,
            lmax_shear=4000,
        )
    else:
        raw.init_binning(
            ntheta_bins=len(theta_edges)-1,
            theta_min_arcmin=theta_edges[0],
            theta_max_arcmin=theta_edges[-1],
        )
        raw.init_ntable_lmax(lmax=survey["lmax"])

    # Both galaxy probes use FKEM at low multipoles. The denser Roman
    # Fourier grid extends to z=5 and has no early exit in ell.
    raw.init_nonlimber_accuracy_boost(nonlimber_boost=nonlimber_boost)
    raw.init_nonlimber_zmax(zmax=nonlimber_zmax)
    raw.init_lmax_nonlimber(lmax=225)
    raw.init_nonlimber_tolerance(gg_tol=gg_tolerance, gs_tol=gs_tolerance)
    raw.init_adopt_limber_gg(adopt_limber_gg=0)
    raw.init_adopt_limber_gs(adopt_limber_gs=0)
    raw.init_photoz_conventions(interpolation_type=0, zmid_convention=0)
    if excluded:
        excluded_pairs = np.asarray(excluded, dtype=np.int32).ravel()
        raw.init_ggl_exclude(excluded_pairs)
    bin_count = len(survey["bias"])
    raw.init_lens_sample_size(Ntomo=bin_count)
    raw.init_source_sample_size(Ntomo=bin_count)
    raw.set_lens_sample(nofz=_left_edges(survey["lens"]))
    raw.set_source_sample(nofz=_left_edges(survey["sources"]))
    raw.init_ntomo_powerspectra()
    raw.init_IA(
        ia_model=0,
        ia_redshift_evolution=3,
        ia_code=0,
    )
    raw.init_bias(bias_model=[
        0,
        0,
        0,
        1,
        0,
        0,
    ])
    tables = install_mcmc_cosmology(
        threads=threads,
        cosmology=POINT,
        accuracy_boost=boost,
        pk_z_refinement=power_refinement,
        kmax=kmax,
    )
    zero = np.zeros(bin_count)
    raw.set_nuisance_bias(
        B1=survey["bias"],
        B2=zero,
        B_MAG=zero,
        B3nl=zero,
        BK=zero,
    )
    raw.set_nuisance_ia(
        A1=survey["A1"],
        A2=np.zeros(2),
        B_TA=np.zeros(1),
    )
    raw.set_nuisance_clustering_photoz(bias=survey.get("dz_lens", zero))
    raw.set_nuisance_shear_photoz(bias=survey.get("dz_source", zero))
    calibration = survey.get("calibration", zero)
    raw.set_nuisance_shear_calib(M=calibration)

    # The raw spectra and angular correlations precede shear calibration.
    # Each source leg contributes one (1 + m) factor. Point masses vanish
    # at these parameter points.
    if fourier:
        scale = np.asarray(raw.get_binning_fourier_space()).ravel()
        shear = [raw.C_ss_tomo_limber(scale)[0]]
        galaxy_shear = raw.C_gs_tomo(scale)
        galaxy_clustering = raw.C_gg_tomo(scale)
    else:
        scale = (2./3.) * np.diff(theta_edges**3) / np.diff(theta_edges**2)
        shear = raw.xi_pm_tomo()
        galaxy_shear = raw.w_gammat_tomo()
        galaxy_clustering = raw.w_gg_tomo()
    source_first, source_second = np.triu_indices(bin_count)
    lens_bin, source_bin = np.asarray(raw.gs_bins(), dtype=int).T
    galaxy_bin = np.arange(bin_count)
    blocks = []
    for shear_spectrum in shear:
        blocks.append((shear_spectrum[:, source_first, source_second]
                       * ((1+calibration[source_first])
                          *(1+calibration[source_second]))).T)
    blocks.append((galaxy_shear[:, lens_bin, source_bin]
                   * (1+calibration[source_bin])).T)
    blocks.append(galaxy_clustering[:, galaxy_bin, galaxy_bin].T)
    return np.concatenate(blocks), scale, tables


def _noise_inputs(survey):
    """Assign the same per-bin number densities to the covariance and archive."""
    bin_count = len(survey["bias"])
    lens_density = np.full(bin_count, survey["lens_density"] / bin_count)
    source_density = np.full(bin_count, survey["source_density"] / bin_count)
    sigma = np.full(bin_count, survey["sigma_e"])
    return lens_density, source_density, sigma


def forecast_covariance(
    threads,  # OpenMP worker count
    survey,  # samples and noise settings for the fixed forecast
    excluded=(),  # omitted galaxy-shear pairs
    theta_edges=None,  # real-space bin edges, or None for Fourier space
):
    """Calculate the fixed massless-neutrino covariance for one survey."""
    fourier = theta_edges is None
    lens, sources = survey["lens"], survey["sources"]

    # Reset the native state before the independent massless-neutrino,
    # zero-IA covariance calculation. The survey fixes the noise levels.
    print("Computing Gaussian, SSC and connected covariance terms", flush=True)
    accuracy = cl.covariance.covariance_accuracy(
        nonlimber_accuracyboost=survey["cov_radial"],
    )
    setup_optical(
        threads=threads,
        name=survey["name"],
        area_deg2=survey["area"],
        sigma_e=survey["sigma_e"],
        lens_nz=lens,
        source_nz=sources,
        bias=survey["bias"],
        ia_amplitude=0.,
        power_refinement=accuracy["power_refinement"],
    )
    if fourier:
        # The likelihood evaluates C_ell at logarithmic centers. The
        # variance counts all integer modes within each associated band.
        edges = np.rint(np.geomspace(
            30,
            4001,
            16,
        )).astype(np.int32)
        binning = dict(band_first=edges[:-1], band_last=edges[1:]-1)
    else:
        binning = dict(theta_edges_arcmin=theta_edges)
    (
        lens_density,
        source_density,
        sigma,
    ) = _noise_inputs(survey)
    redshifts = np.array([
        survey["zmax"], 2., 1.5, 1., 0.7, 0.4, 0.2, 1.e-5,
    ])
    settings = dict(
        **accuracy,
        **binning,
        cosmology=COSMOLOGY,
        area_deg2=survey["area"],
        bias=survey["bias"],
        lens_density_arcmin2=lens_density,
        source_density_arcmin2=source_density,
        sigma_e_component=sigma,
        excluded_gammat=excluded,
        a_edges=1./(1.+redshifts),
        lnm_edges=cl.covariance.halo_mass_edges(),
        gaussian=dict(
            nonlimber=True,
            ia="none",
            rsd=False,
        ),
    )
    if fourier:
        space = "fourier"
    else:
        space = "real"
    result = compute_forecast(
        interface=cl.raw,
        settings=settings,
        space=space,
    )
    if fourier:
        result["band_edges"] = edges
    return result


def package_archive(
    survey,  # original samples and survey parameters
    signal,  # MCMC prediction in the forecast row order
    scale,  # multipole centers or real-space angular centers
    covariance_result,  # fixed forecast and row metadata
    theta_edges=None,  # real-space bin edges, or None for Fourier space
):
    """Combine the prediction and covariance in the saved archive schema."""
    result = covariance_result
    fourier = theta_edges is None
    bin_count = len(survey["bias"])
    lens, sources = survey["lens"], survey["sources"]
    (
        lens_density,
        source_density,
        sigma,
    ) = _noise_inputs(survey)
    rows = result["rows"]
    if signal.shape != result["signal"].shape:
        raise ValueError(
            f"MCMC and covariance layouts differ, with signal shapes "
            f"{signal.shape} and {result['signal'].shape}. Use the same "
            "tomographic pairs and scale bins for both calculations."
        )

    # One row denotes an entire spectrum. Scale runs fastest within a
    # row. Global source IDs start just after the n lens fields.
    if fourier:
        labels = [
            "EE",
            "",
            "gE",
            "gg",
        ]
    else:
        labels = [
            "xi_plus",
            "xi_minus",
            "gamma_t",
            "w",
        ]
    pairs = np.repeat(
        rows,
        len(scale),
        axis=0,
    )
    fields = pairs[:, 1:]
    data = dict(
        signal=signal.ravel(),
        covariance=result["total"],
        gaussian=result["gaussian"],
        ssc=result["ssc"],
        cng=result["cng"],
        probe=np.asarray(labels)[pairs[:, 0]],
        bins=np.where(
            fields < bin_count,
            fields,
            fields-bin_count,
        ),
        lens_nz=lens,
        source_nz=sources,
        area_deg2=survey["area"],
        linear_galaxy_bias=survey["bias"],
        lens_density_arcmin2=lens_density,
        source_density_arcmin2=source_density,
        sigma_e_component=sigma,
        cosmology_parameter=np.array(list(POINT)),
        cosmology_value=np.array(list(POINT.values())),
        covariance_cosmology_value=np.array([COSMOLOGY[k] for k in POINT]),
        A1=survey["A1"],
        calibration=survey.get("calibration", np.zeros(bin_count)),
        dz_lens=survey.get("dz_lens", np.zeros(bin_count)),
        dz_source=survey.get("dz_source", np.zeros(bin_count)),
    )
    if fourier:
        data.update(
            ell=np.tile(scale, len(rows)),
            band_edges=result["band_edges"],
        )
    else:
        data.update(
            theta_arcmin=np.tile(scale, len(rows)),
            theta_edges_arcmin=theta_edges,
        )
    return data


def three_probes(
    threads,  # OpenMP worker count
    survey,  # samples and survey parameters
    excluded=(),  # omitted galaxy-shear pairs
    theta_edges=None,  # real-space bin edges, or None for Fourier space
):
    """Compose the prediction, covariance and archive for existing callers."""
    print("Computing the 3x2pt prediction at the MCMC settings", flush=True)
    (
        signal,
        scale,
        tables,
    ) = prediction(
        threads=threads,
        survey=survey,
        excluded=excluded,
        theta_edges=theta_edges,
    )
    covariance_result = forecast_covariance(
        threads=threads,
        survey=survey,
        excluded=excluded,
        theta_edges=theta_edges,
    )
    data = package_archive(
        survey=survey,
        signal=signal,
        scale=scale,
        covariance_result=covariance_result,
        theta_edges=theta_edges,
    )
    return data, tables


def roman_survey(
    nz,  # galaxy redshift distribution shared by lenses and sources
    bias,  # linear galaxy bias by redshift bin
):
    """The same Roman galaxy population supplies both lens and source samples."""
    return dict(
        name="Synthetic Roman",
        area=2415.,
        sigma_e=0.30,
        lens=nz,
        sources=nz,
        bias=np.array(bias),
        A1=np.array([0.6, -1.5]),
        lens_density=41.3,
        source_density=41.3,
        cov_radial=2,
        zmax=4.,
        lmax=100000,
    )
