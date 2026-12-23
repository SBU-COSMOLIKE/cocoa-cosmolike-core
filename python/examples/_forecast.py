"""Differentiate the optical 3x2pt part of a synthetic survey (--fisher).

The shared forecast calculation is in
cosmolike_notebook_utils/_synthetic_optical.py: parameters() lists the
varied parameters with their steps, prior boxes and Gaussian prior
widths, predictor() evaluates the kept optical rows, and forecast()
takes the derivatives at fixed covariance and applies the priors. This
file keeps the adapters of the two DES scripts with optical rows,
des_y3_6x2pt_n.py and des_y3_6x2pt_cmb.py: each prepares the DES survey
of its script and reads the optical rows.

The full parameter order is cosmology, bias, intrinsic alignment, shifts
of the redshift distributions, and shear calibration. The prior boxes and
density cut act before selecting the four columns for a triangle plot.
"""

import numpy as np

from cosmolike_notebook_utils._synthetic_optical import (
    CLUSTER, CMB, MCMC_COSMOLOGY, forecast as optical_forecast, optical_blocks,
)


def forecast(case, data, threads):
    """Return the fisher_* arrays that --fisher adds to a survey archive.

    Arguments:
      case    = survey script name without .py.
      data    = archive dictionary returned by the script's compute().
      threads = positive OpenMP worker count.

    The two DES cases read their optical rows through _des_reader; the
    three optical surveys use the default reader of
    _synthetic_optical.forecast.
    """
    if case in (CLUSTER, CMB):
        return optical_forecast(case, data, threads, setup=_des_reader)
    return optical_forecast(case, data, threads)


def _des_reader(case, data, mean, threads):
    """Prepare the DES kernels. Only optical rows contribute to this forecast."""
    if case == CLUSTER:
        import _clusters as cluster
        cluster.prepare_catalogs(
            threads, data["lens_nz"], data["source_nz"], n_probes=6, settings=mean,
        )
        point = cluster.MEAN_COSMOLOGY
    else:
        import des_y3_6x2pt_cmb as cmb
        cmb.initialize_model(threads, data["lens_nz"], data["source_nz"], settings=mean)
        point = MCMC_COSMOLOGY

    def predict(bias, A1, dz_lens, dz_source, calibration):
        if case == CLUSTER:
            cluster.set_galaxy_parameters(
                bias=bias, ia=A1, dz_lens=dz_lens, dz_source=dz_source,
                calibration=calibration,
            )
        else:
            # Retain all six lens fields in the native layout.
            cmb.set_nuisance(
                bias=np.r_[bias, cmb.LENS_BIAS[4:]], ia=A1,
                dz_lens=np.r_[dz_lens, 0., 0.], dz_source=dz_source,
                calibration=calibration,
            )
        # Optical rows precede all cluster and CMB rows. Their source
        # and lens counts differ, so use each catalog's size.
        return optical_blocks(calibration).ravel()

    return point, predict
