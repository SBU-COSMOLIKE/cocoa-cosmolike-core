"""Build a true-redshift distribution for every photometric selection.

A Smail curve gives the parent population. Integrating the measurement
error over a photometric bin gives the chance that a galaxy at true
redshift z enters the bin. Their product gives the selected population.

How to read this module:
  smail_tomographic_nz = the public function. It returns one normalized
                         column per photo-z bin, with true redshift in
                         column zero.
  _redshifts           = the input check shared by z_grid and bin_edges.

The returned matrix goes to raw.set_source_sample or raw.set_lens_sample,
after raw.init_source_sample_size or raw.init_lens_sample_size declares
its number of bins.
"""

from cosmolike_notebook_utils._analytic_nz import smail_tomographic_nz

__all__ = ["smail_tomographic_nz"]
