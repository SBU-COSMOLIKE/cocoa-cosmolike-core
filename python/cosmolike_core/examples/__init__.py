"""Small calculations installed with cosmolike_core.

Run either example with Python's -m option from a directory outside the
checkout. The Fourier example sets up analytic redshift bins and computes
angular spectra or a Fisher matrix. The three-point example reuses those
bins and builds a matter bispectrum before projecting it onto the sky.

Both examples need the CAMB extra. Each owns the active native state for
the duration of the calculation. Run them in separate Python processes.
"""
