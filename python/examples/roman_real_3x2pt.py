"""Roman-like real-space 3x2pt with a physical scale cut for each lens bin.

compute() shows the stages in order:
  1. survey_inputs: eight lens and eight source bins from one analytic
     population, and the omitted (lens, source) pairs; 15 angular bins
     from 2.5 to 250 arcminutes;
  2. the mean at the MCMC settings (_optical.REAL_SPACE): reset the
     native model, run CAMB, install the run with cl.set_cosmology and
     read xi+, xi-, gamma_t and w;
  3. the fixed covariance: a second native setup and CAMB run at the
     massless-neutrino covariance cosmology, then the Gaussian, SSC and
     cNG terms;
  4. the archive, with the mean's settings as flat mean_* scalars, and
     the 1.5 Mpc/h cut, computed with the CAMB distances of the mean.
--debug [FILE.npz] saves the CAMB tables of both runs (labels mean and
covariance) in a separate archive.

Run from the repository root:

    python python/examples/roman_real_3x2pt.py --threads 4 --output roman_real.npz

Add --plots DIRECTORY to draw the figures; --help lists every option.
"""

import numpy as np
import cosmolike_core as cl
from scipy.integrate import trapezoid

from _common import COSMOLOGY, covariance_camb_parameters, record_comparison, resolve_settings, run_example
from _optical import (
    covariance_observables, package_archive, prediction_camb_parameters,
    prediction_observables, prepare_covariance, prepare_prediction,
    roman_sample, roman_survey,
)


def survey_inputs():
    """Define the analytic sample, bias and measured lens-source pairs.

    Returns:
      (survey, excluded): the Roman survey dictionary of roman_survey
      (_optical.py), with eight linear biases, and the (lens, source) pairs,
      counted from 0, left out of the measured gamma_t rows because their
      sources sit mostly in front of the lenses.
    """
    nz = roman_sample(
        z0=0.181,
        alpha=0.740,
        scatter=0.059,
    )
    survey = roman_survey(
        nz=nz, bias=[
            1.18,
            1.40,
            1.55,
            1.71,
            1.90,
            2.15,
            2.52,
            2.44,
        ],
    )
    excluded = [
        (6, 0),
        (7, 0),
        (7, 1),
    ]
    return survey, excluded


def compute(threads=4, *, debug=None, settings="mcmc"):
    """Transform the spectra into 15 annuli from 2.5 to 250 arcmin.

    Arguments:
      threads = positive OpenMP worker count.
      debug   = dictionary of _common.debug_archive, or None.

    Returns:
      The archive dictionary of _optical.package_archive with the scale
      cut in mask and the angular diameter distance of each lens bin in
      lens_distance_mpc_h.

    Side effects:
      Resets the native model twice, prints progress, and with debug
      adds the arrays of both CAMB runs to it.
    """
    # Stage 1: the synthetic survey and 16 edges of 15 logarithmic annuli.
    survey, excluded = survey_inputs()
    edges = np.geomspace(
        2.5,
        250.,
        16,
    )
    # Stage 2: the mean at the likelihood's physics and accuracy. Its CAMB
    # distances are kept in tables for the scale cut of stage 4.
    print(f"Computing the 3x2pt prediction at {settings}", flush=True)
    settings = resolve_settings(settings)
    prepare_prediction(
        threads=threads,
        survey=survey,
        excluded=excluded,
        theta_edges=edges,
        settings=settings,
    )
    run = cl.run_camb(**prediction_camb_parameters(settings))
    run = cl.covariance.refine_power_tables(run, refinement=settings.pk_k_refinement)
    cl.set_cosmology(run)
    record_comparison(debug, run, "mean")
    tables = run.tables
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
        excluded=excluded,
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

    # Convert each angle to a proper separation using the angular diameter
    # distance at the mean redshift of its lens sample. Keep all shear pairs.
    #   - mean_z: int z n(z) dz per lens bin (each n(z) integrates to one);
    #   - distance: D_A = chi/(1+z), with chi in Mpc/h interpolated from
    #     the CAMB distance table;
    #   - keep: D_A theta > 1.5 Mpc/h for gamma_t and w, theta in radians.
    nz = survey["lens"]
    z = nz[:, 0]
    mean_z = trapezoid(
        z[:, None] * nz[:, 1:],
        z,
        axis=0,
    )
    distance = np.interp(
        mean_z,
        tables["z_1D"],
        tables["chi"],
    ) / (1. + mean_z)
    galaxy = np.isin(data["probe"], ["gamma_t", "w"])
    lens = data["bins"][galaxy, 0]
    keep = np.ones(len(galaxy), dtype=bool)
    keep[galaxy] = 1.5 < distance[lens] * np.deg2rad(data["theta_arcmin"][galaxy] / 60.)
    return dict(
        **data,
        mask=keep,
        lens_distance_mpc_h=distance,
    )


if __name__ == "__main__":
    run_example(compute=compute, description=__doc__)
