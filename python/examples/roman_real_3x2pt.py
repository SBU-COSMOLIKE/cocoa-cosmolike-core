"""Roman-like real-space 3x2pt with a physical scale cut for each lens bin.

compute() calls covariance("romanreal", ...) of
cosmolike_notebook_utils/_synthetic_optical.py, which runs these stages:
  1. romanreal_inputs (imported here as survey_inputs): eight lens and
     eight source bins from one analytic population, and the omitted
     (lens, source) pairs; 15 angular bins from 2.5 to 250 arcminutes;
  2. the mean at the named setting of --settings (mcmc by default):
     reset the native model, run CAMB, install the run with
     cl.set_cosmology and read xi+, xi-, gamma_t and w;
  3. the fixed covariance: a second native setup and CAMB run at the
     massless-neutrino covariance cosmology, then the Gaussian, SSC and
     cNG terms;
  4. the archive, with the mean's settings as flat mean_* scalars, and
     the 1.5 Mpc/h cut, computed with the CAMB distances of the mean.
--fisher adds the optical 3x2pt Fisher forecast of _forecast.py to the
archive. --debug [FILE.npz] saves the CAMB tables of both runs (labels
mean and covariance) in a separate archive.

Run from the repository root:

    python python/examples/roman_real_3x2pt.py --threads 4 --output roman_real.npz

Add --plots DIRECTORY to draw the figures; --help lists every option.
"""

from cosmolike_notebook_utils._synthetic_optical import (
    covariance, romanreal_inputs as survey_inputs,
)
from _common import record_comparison, run_example


def compute(threads=4, *, debug=None, settings="mcmc"):
    """Evaluate the synthetic survey and retain its scale cuts."""
    def record(run, label):
        record_comparison(debug, run, label)

    return covariance("romanreal", settings, threads, record=record)


if __name__ == "__main__":
    run_example(compute=compute, description=__doc__)
