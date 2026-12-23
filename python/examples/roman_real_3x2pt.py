"""Roman-like real-space 3x2pt with a physical scale cut for each lens bin."""

import numpy as np
from scipy.integrate import trapezoid

from _common import run_example
from _optical import (
    forecast_covariance, package_archive, prediction, roman_sample, roman_survey,
)


def survey_inputs():
    """Define the analytic sample, bias and measured lens-source pairs."""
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


def compute(threads=4):
    """Transform the spectra into 15 annuli from 2.5 to 250 arcmin."""
    survey, excluded = survey_inputs()
    edges = np.geomspace(
        2.5,
        250.,
        16,
    )
    print("Computing the 3x2pt prediction at the MCMC settings", flush=True)
    (
        signal,
        scale,
        tables,
    ) = prediction(
        threads=threads,
        survey=survey,
        excluded=excluded,
        theta_edges=edges,
    )
    covariance_result = forecast_covariance(
        threads=threads,
        survey=survey,
        excluded=excluded,
        theta_edges=edges,
    )
    data = package_archive(
        survey=survey,
        signal=signal,
        scale=scale,
        covariance_result=covariance_result,
        theta_edges=edges,
    )

    # Convert each angle to a proper separation using the angular diameter
    # distance at the mean redshift of its lens sample. Keep all shear pairs.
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
