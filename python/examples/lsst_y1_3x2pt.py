"""LSST Y1-like real-space 3x2pt with separate lens and source samples.

compute() shows the stages in order:
  1. survey_inputs: five lens and five source bins and the values of
     the project's evaluation point; 26 angular bins from 2.5 to 900
     arcminutes;
  2. the mean at the MCMC settings (_optical.REAL_SPACE): reset the
     native model, run CAMB, install the run with cl.set_cosmology and
     read xi+, xi-, gamma_t and w;
  3. the fixed covariance: a second native setup and CAMB run at the
     massless-neutrino covariance cosmology, then the Gaussian, SSC and
     cNG terms;
  4. the archive, with the mean's settings as flat mean_* scalars, and
     the LSST Y1 M1 scale cuts in mask.
--debug [FILE.npz] saves the CAMB tables of both runs (labels mean and
covariance) in a separate archive.

Run from the repository root:

    python python/examples/lsst_y1_3x2pt.py --threads 4 --output lsst_y1.npz

Add --plots DIRECTORY to draw the figures; --help lists every option.
"""

import numpy as np
import cosmolike_core as cl
from cosmolike_core.analytic_nz import smail_tomographic_nz

from _common import COSMOLOGY, covariance_camb_parameters, record_comparison, resolve_settings, run_example
from _optical import (
    covariance_observables, package_archive, prediction_camb_parameters,
    prediction_observables, prepare_covariance, prepare_prediction,
)


def survey_inputs():
    """Generate both catalogs and set the five-bin example parameter point.

    Returns:
      Survey dictionary of _optical.py: 12300 square degrees, sigma_e =
      0.26 per component, lens and source n(z) tables [700, 6], totals of
      18 lens and 10 source galaxies per square arcminute, and the values
      of the project's evaluation point: linear bias b1 per lens bin, NLA
      A1 = [amplitude, redshift slope], photo-z shifts dz_lens and
      dz_source, and shear calibration m per source bin. cov_radial,
      zmax and lmax set the covariance radial boost, its largest redshift
      and the largest multipole of the real-space sums.
    """
    # The first column contains cell centers. Both distributions have
    # equal-width true-z cells and distinct photometric scatter.
    # Lenses: five bins with photometric edges 0.2, 0.4, ..., 1.2.
    # Sources: five bins with equal galaxy counts.
    z = np.arange(
        0.0025,
        3.5,
        0.005,
    )
    lens = smail_tomographic_nz(
        z_grid=z,
        z0=0.26,
        alpha=0.94,
        sigma_z0=0.03,
        bin_edges=np.linspace(
            0.2,
            1.2,
            6,
        ),
    )
    sources = smail_tomographic_nz(
        z_grid=z,
        z0=0.13,
        alpha=0.78,
        sigma_z0=0.05,
        n_equal_bins=5,
    )
    return dict(
        name="Synthetic LSST Y1",
        area=12300.,
        sigma_e=0.26,
        lens=lens,
        sources=sources,
        lens_density=18.,
        source_density=10.,
        bias=np.array([
            1.72716,
            1.65168,
            1.61423,
            1.92886,
            2.11633,
        ]),
        A1=np.array([0.606102, -1.51541]),
        zmax=3.5,
        lmax=65000,
        cov_radial=1,
        dz_lens=np.array([
            0.00457604,
            0.000309875,
            0.00855907,
            -0.00316269,
            -0.0146753,
        ]),
        dz_source=np.array([
            0.0414632,
            0.00147332,
            0.0237035,
            -0.0773436,
            -0.0000867127,
        ]),
        calibration=np.array([
            0.0191832,
            -0.0431752,
            -0.034961,
            -0.0158096,
            -0.0158096,
        ]),
    )


def compute(threads=4, *, debug=None, settings="mcmc"):
    """Build the 1,560 entries, then apply the LSST Y1 M1 angular cuts.

    Arguments:
      threads = positive OpenMP worker count.
      debug   = dictionary of _common.debug_archive, or None.

    Returns:
      The archive dictionary of _optical.package_archive with the M1
      mask.

    Side effects:
      Resets the native model twice, prints progress, and with debug
      adds the arrays of both CAMB runs to it.
    """
    # Stage 1: the synthetic survey and the angular bins.
    survey = survey_inputs()
    # 27 edges: 26 logarithmic angular bins from 2.5 to 900 arcminutes.
    edges = np.geomspace(
        2.5,
        900.,
        27,
    )
    # Stage 2: the mean at the likelihood's physics and accuracy.
    print(f"Computing the 3x2pt prediction at {settings}", flush=True)
    settings = resolve_settings(settings)
    prepare_prediction(
        threads=threads,
        survey=survey,
        theta_edges=edges,
        settings=settings,
    )
    run = cl.run_camb(**prediction_camb_parameters(settings))
    run = cl.covariance.refine_power_tables(run, refinement=settings.pk_k_refinement)
    cl.set_cosmology(run)
    record_comparison(debug, run, "mean")
    signal, scale = prediction_observables(
        survey=survey,
        theta_edges=edges,
    )
    # Stage 3: the fixed covariance, a separate native setup and CAMB run.
    accuracy = prepare_covariance(threads=threads, survey=survey)
    run = cl.run_camb(**covariance_camb_parameters(COSMOLOGY))
    run = cl.covariance.refine_power_tables(run, refinement=accuracy["power_refinement"])
    cl.set_cosmology(run)
    record_comparison(debug, run, "covariance")
    covariance_result = covariance_observables(
        survey=survey,
        accuracy=accuracy,
        theta_edges=edges,
    )
    # Stage 4: the archive, then the scale cuts.
    data = package_archive(
        survey=survey,
        signal=signal,
        scale=scale,
        covariance_result=covariance_result,
        theta_edges=edges,
        mean_settings=settings,
    )
    # Each pair has 26 angles, ordered from small to large. The M1
    # mask drops whole foreground source pairs as well as small angles.
    #   - xi_plus keeps every angle and xi_minus the angles from index 5;
    #   - w and gamma_t keep the angles from index first[lens bin];
    #   - gamma_t also needs a source bin at or above the first source bin
    #     allowed behind that lens bin.
    # Indexing a small array with lens_bin gives one value per entry.
    probe = data["probe"]
    lens_bin, source_bin = data["bins"].T
    angles = np.arange(len(probe)) % 26
    first = np.array([
        16,
        15,
        15,
        14,
        14,
    ])[lens_bin]
    behind = source_bin >= np.array([
        0,
        1,
        1,
        2,
        3,
    ])[lens_bin]
    data["mask"] = (
        ("xi_plus" == probe) | (("xi_minus" == probe) & (5 <= angles))
        | (("w" == probe) & (angles >= first))
        | (("gamma_t" == probe) & behind & (angles >= first))
    )
    return data


if __name__ == "__main__":
    run_example(compute=compute, description=__doc__)
