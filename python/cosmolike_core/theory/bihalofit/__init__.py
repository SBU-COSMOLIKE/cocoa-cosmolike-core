"""BiHalofit matter bispectra for standalone theory calculations.

BiHalofit is the fitting formula of Takahashi et al. (2020),
arXiv:1911.07886, for the nonlinear matter bispectrum. CMake puts its
pieces together in this package:
  model.py     = the Python port of the fit, with BiHalofitProducer.
  variance.py  = the smoothed-variance inputs of the fit.
  _native      = the compiled table builder.
  bihalofit.py = the optional Cobaya adapter, which needs Cobaya.
Import them by package name, as cosmolike_core.theory.bihalofit.model.
The two three-point examples in python/examples/ of the source
repository, des_3pcf.py and lsst_y1_cfastpt_and_3pcf.py, import them
this way.

This initializer replaces the source-tree version used by Cocoa. The
wheel is already on Python's module search path, so importing it leaves
sys.path unchanged.
"""
