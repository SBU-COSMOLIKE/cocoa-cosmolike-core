"""Roman-like Fourier 3x2pt with predictions at the MCMC multipole centers."""

from _common import run_example
from _optical import (
    forecast_covariance, package_archive, prediction, roman_sample, roman_survey,
)


def survey_inputs():
    """Define the analytic sample, bias and measured lens-source pairs."""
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


def compute(threads=4):
    """Compute EE, galaxy-E and galaxy-galaxy spectra at 15 multipoles."""
    survey, excluded = survey_inputs()
    print("Computing the 3x2pt prediction at the MCMC settings", flush=True)
    (
        signal,
        scale,
        _,
    ) = prediction(
        threads=threads,
        survey=survey,
        excluded=excluded,
    )
    covariance_result = forecast_covariance(
        threads=threads,
        survey=survey,
        excluded=excluded,
    )
    data = package_archive(
        survey=survey,
        signal=signal,
        scale=scale,
        covariance_result=covariance_result,
    )

    # Only probes containing galaxy positions have the ell < 2000 cut.
    data["mask"] = ("EE" == data["probe"]) | (2000 > data["ell"])
    return data


if __name__ == "__main__":
    run_example(compute=compute, description=__doc__)
