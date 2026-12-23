"""Roman-like Fourier 3x2pt with predictions at the MCMC multipole centers.

compute() calls covariance("romanfourier", ...) of
cosmolike_notebook_utils/_synthetic_optical.py, which runs these stages:
  1. romanfourier_inputs (imported here as survey_inputs): eight lens
     and eight source bins from one analytic population, and the
     omitted (lens, source) pairs;
  2. the mean at the named setting of --settings (mcmc by default):
     reset the native model, run CAMB, install the run with
     cl.set_cosmology and read EE, gE and gg at 15 band centers from 30
     to 4000;
  3. the fixed covariance: a second native setup and CAMB run at the
     massless-neutrino covariance cosmology, then the Gaussian, SSC and
     cNG terms in the integer bands around those centers;
  4. the archive, with the mean's settings as flat mean_* scalars, and
     the ell < 2000 cut of the galaxy probes in mask.
--fisher adds the optical 3x2pt Fisher forecast of _forecast.py to the
archive. --debug [FILE.npz] saves the CAMB tables of both runs (labels
mean and covariance) in a separate archive.

Run from the repository root:

    python python/examples/roman_fourier_3x2pt.py --threads 4 --output roman.npz

Add --plots DIRECTORY to draw the figures; --help lists every option.
"""

from cosmolike_notebook_utils._synthetic_optical import (
    covariance, romanfourier_inputs as survey_inputs,
)
from _common import record_comparison, run_example


def compute(threads=4, *, debug=None, settings="mcmc"):
    """Evaluate the synthetic survey and retain its scale cuts."""
    def record(run, label):
        record_comparison(debug, run, label)

    return covariance("romanfourier", settings, threads, record=record)


if __name__ == "__main__":
    run_example(compute=compute, description=__doc__)
