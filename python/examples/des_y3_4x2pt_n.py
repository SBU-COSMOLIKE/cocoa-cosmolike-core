"""Synthetic DES Y6-like 4x2pt + N cluster analysis.

Combine galaxy clustering of three matched lens bins, cluster-galaxy and
cluster-cluster correlations, localized cluster lensing and richness counts.
The mean uses the native des_cluster likelihood physics and accuracy, with
analytic redshift distributions. An independent halo covariance calculation
provides Gaussian, super-sample and connected non-Gaussian contributions in
the same observable layout, using its supported massless-neutrino model
with abundance-weighted cluster kernels, zero magnification and no
scale-dependent selection correction. See _clusters.py for the model limits.
"""

from _common import run_example
from _clusters import (
    analytic_catalogs, build_observable_layout, joint_covariance,
    mean_prediction, package_archive, scale_mask,
)


def compute(threads=4):
    """Calculate CL+GC with the four two-point functions and counts."""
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
    signal = mean_prediction(
        threads=threads,
        lens=lens,
        source=source,
        cluster=cluster,
        layout=layout,
        n_probes=4,
    )
    joint, settings = joint_covariance(
        threads=threads,
        lens=lens,
        source=source,
        cluster=cluster,
        layout=layout,
        mask=mask,
        n_probes=4,
    )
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
    )


if __name__ == "__main__":
    run_example(compute=compute, description=__doc__)
