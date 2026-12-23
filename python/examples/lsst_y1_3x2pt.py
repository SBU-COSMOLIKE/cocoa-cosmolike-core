"""LSST Y1-like real-space 3x2pt with separate lens and source samples.

compute() calls covariance("lssty1", ...) of
cosmolike_notebook_utils/_synthetic_optical.py, which runs these stages:
  1. lssty1_inputs (imported here as survey_inputs): five lens and five
     source bins and the values of the project's evaluation point; 26
     angular bins from 2.5 to 900 arcminutes;
  2. the mean at the named setting of --settings (mcmc by default):
     reset the native model, run CAMB, install the run with
     cl.set_cosmology and read xi+, xi-, gamma_t and w;
  3. the fixed covariance: a second native setup and CAMB run at the
     massless-neutrino covariance cosmology, then the Gaussian, SSC and
     cNG terms;
  4. the archive, with the mean's settings as flat mean_* scalars, and
     the LSST Y1 M1 scale cuts in mask.
--fisher adds the optical 3x2pt Fisher forecast of _forecast.py to the
archive. --debug [FILE.npz] saves the CAMB tables of both runs (labels
mean and covariance) in a separate archive.

Run from the repository root:

    python python/examples/lsst_y1_3x2pt.py --threads 4 --output lsst_y1.npz

Add --plots DIRECTORY to draw the figures; --help lists every option.
"""

from cosmolike_notebook_utils._synthetic_optical import (
    covariance, lssty1_inputs as survey_inputs,
)
from _common import record_comparison, run_example


def compute(threads=4, *, debug=None, settings="mcmc"):
    """Evaluate the synthetic survey and retain its scale cuts."""
    def record(run, label):
        record_comparison(debug, run, label)

    return covariance("lssty1", settings, threads, record=record)


if __name__ == "__main__":
    run_example(compute=compute, description=__doc__)
