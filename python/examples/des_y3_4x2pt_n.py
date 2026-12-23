"""Synthetic DES Y3-like 4x2pt + N cluster analysis.

Combine galaxy clustering of three matched lens bins, cluster-galaxy and
cluster-cluster correlations, localized cluster lensing and richness counts.
The mean uses the physics of the native des_cluster likelihood at the
named setting of --settings (mcmc by default), with analytic redshift
distributions. An independent halo covariance calculation
provides Gaussian, super-sample and connected non-Gaussian contributions in
the same observable layout, using its massless-neutrino model with
abundance-weighted cluster kernels, zero magnification and no
scale-dependent selection correction. See _clusters.py for the model limits.

compute() shows the stages in order:
  1. analytic_catalogs, build_observable_layout and scale_mask: the
     samples, the common row order and the physical scale cuts;
  2. the mean at the named setting, resolved by resolve_settings: reset
     the native model, run CAMB, install the run with cl.set_cosmology,
     install the cluster model and read the mean;
  3. the covariance: a second native setup and CAMB run at the
     massless-neutrino covariance cosmology, then the joint G, SSC and
     cNG matrices;
  4. package_archive keeps the CL+GC rows and saves the mean's settings
     as flat mean_* scalars.
This script has no --fisher option: its data vector has no shear.
--debug [FILE.npz] saves the CAMB tables of both runs (labels mean and
covariance) in a separate archive.

Run from the repository root:

    python python/examples/des_y3_4x2pt_n.py --threads 4 --output des_4x2pt.npz

Add --plots DIRECTORY to draw the figures; --help lists every option.
"""

import cosmolike_core as cl

from _common import covariance_camb_parameters, record_comparison, resolve_settings, run_example
from _clusters import (
    COVARIANCE_COSMOLOGY, analytic_catalogs, build_observable_layout,
    covariance_observables, finish_catalogs, forecast_settings, mean_camb_parameters,
    native_signal, package_archive, prepare_catalogs, scale_mask,
)


def compute(threads=4, *, debug=None, settings="mcmc"):
    """Calculate CL+GC with the four two-point functions and counts.

    Arguments:
      threads  = positive OpenMP worker count.
      debug    = dictionary of _common.debug_archive, or None.
      settings = name of the setting of the mean: "mcmc", "post" or
                 "fisher". The covariance keeps its own settings.

    Returns:
      The archive dictionary of _clusters.package_archive.

    Side effects:
      Resets the native model twice, prints progress, and with debug
      adds the arrays of both CAMB runs to it.
    """
    # Stage 1: the samples, the common row order and the scale cuts.
    (
        lens,
        source,
        cluster,
    ) = analytic_catalogs()
    layout = build_observable_layout(lens=lens, source=source)
    (
        mask,
        probe,
        theta,
        bins,
    ) = scale_mask(
        layout=layout,
        lens=lens,
        source=source,
        cluster=cluster,
    )
    # Stage 2: the mean with the likelihood's physics at the named setting.
    mean_settings = resolve_settings(settings)
    prepare_catalogs(
        threads=threads,
        lens=lens,
        source=source,
        n_probes=4,
        settings=mean_settings,
    )
    run = cl.run_camb(**mean_camb_parameters(mean_settings))
    run = cl.covariance.refine_power_tables(run, refinement=mean_settings.pk_k_refinement)
    cl.set_cosmology(run)
    record_comparison(debug, run, "mean")
    finish_catalogs(cluster=cluster, settings=mean_settings)
    signal = native_signal(layout=layout, n_probes=4)
    # Stage 3: the joint halo covariance, a separate native setup and CAMB
    # run. With covariance=True the mean settings are not installed.
    prepare_catalogs(
        threads=threads,
        lens=lens,
        source=source,
        n_probes=4,
        settings=mean_settings,
        covariance=True,
    )
    settings = forecast_settings(cluster=cluster)
    run = cl.run_camb(**covariance_camb_parameters(COVARIANCE_COSMOLOGY))
    run = cl.covariance.refine_power_tables(run, refinement=settings["power_refinement"])
    cl.set_cosmology(run)
    record_comparison(debug, run, "covariance")
    finish_catalogs(cluster=cluster, settings=mean_settings, covariance=True)
    joint, settings = covariance_observables(layout=layout, mask=mask, settings=settings)
    # Stage 4: keep the rows of the analysis and collect the archive.
    return package_archive(
        lens=lens,
        source=source,
        cluster=cluster,
        signal=signal,
        joint=joint,
        settings=settings,
        mask=mask,
        probe=probe,
        theta=theta,
        bins=bins,
        n_probes=4,
        mean_settings=mean_settings,
    )


if __name__ == "__main__":
    run_example(compute=compute, description=__doc__)
