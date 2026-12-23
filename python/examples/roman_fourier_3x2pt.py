"""Roman-like Fourier 3x2pt with predictions at the MCMC multipole centers.

compute() shows the stages in order:
  1. survey_inputs: eight lens and eight source bins from one analytic
     population, and the omitted (lens, source) pairs;
  2. the mean at the MCMC settings (_optical.FOURIER): reset the native
     model, run CAMB, install the run with cl.set_cosmology and read EE,
     gE and gg at 15 band centers from 30 to 4000;
  3. the fixed covariance: a second native setup and CAMB run at the
     massless-neutrino covariance cosmology, then the Gaussian, SSC and
     cNG terms in the integer bands around those centers;
  4. the archive, with the mean's settings as flat mean_* scalars, and
     the ell < 2000 cut of the galaxy probes in mask.
--debug [FILE.npz] saves the CAMB tables of both runs (labels mean and
covariance) in a separate archive.

Run from the repository root:

    python python/examples/roman_fourier_3x2pt.py --threads 4 --output roman.npz

Add --plots DIRECTORY to draw the figures; --help lists every option.
"""

import cosmolike_core as cl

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
      counted from 0, left out of the measured gE rows.
    """
    nz = roman_sample(
        z0=0.144,
        alpha=0.682,
        scatter=0.02,
    )
    survey = roman_survey(nz=nz, bias=[
        1.4,
        1.5,
        1.6,
        1.7,
        1.8,
        1.9,
        2.,
        2.1,
    ])

    # Omit the nine lens-source pairs absent from the MCMC measurement.
    excluded = [(4, 0), (5, 0), (6, 0), (6, 1), (6, 2),
                (7, 0), (7, 1), (7, 2), (7, 3)]
    return survey, excluded


def compute(threads=4, *, debug=None, settings="mcmc"):
    """Compute EE, galaxy-E and galaxy-galaxy spectra at 15 multipoles.

    Arguments:
      threads = positive OpenMP worker count.
      debug   = dictionary of _common.debug_archive, or None.

    Returns:
      The archive dictionary of _optical.package_archive with the
      galaxy multipole cut in mask.

    Side effects:
      Resets the native model twice, prints progress, and with debug
      adds the arrays of both CAMB runs to it.
    """
    # Stage 1: the synthetic survey.
    survey, excluded = survey_inputs()
    # Stage 2: the mean at the likelihood's physics and accuracy.
    print(f"Computing the 3x2pt prediction at {settings}", flush=True)
    settings = resolve_settings(settings)
    prepare_prediction(
        threads=threads,
        survey=survey,
        excluded=excluded,
        settings=settings,
    )
    run = cl.run_camb(**prediction_camb_parameters(settings))
    run = cl.covariance.refine_power_tables(run, refinement=settings.pk_k_refinement)
    cl.set_cosmology(run)
    record_comparison(debug, run, "mean")
    signal, scale = prediction_observables(
        survey=survey,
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
    )
    # Stage 4: the archive, then the scale cuts.
    data = package_archive(
        survey=survey,
        signal=signal,
        scale=scale,
        covariance_result=covariance_result,
        mean_settings=settings,
    )

    # Only probes containing galaxy positions have the ell < 2000 cut.
    data["mask"] = ("EE" == data["probe"]) | (2000 > data["ell"])
    return data


if __name__ == "__main__":
    run_example(compute=compute, description=__doc__)
