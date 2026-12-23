C++ API
********

The C++ files connect the C calculations to Python. They do no numerical
work of their own: integration, table building and matrix assembly stay
in C, so a correction to the physics reaches every route at once. Each
Cocoa project registers these functions with pybind11, a library that
exposes C++ functions to Python.

Two layers call the same C kernels:

- **Interfaces** (file names ending in ``_interface``) serve likelihoods
  and command-line runs. Their setters fill the C state of one physics
  area, and the generic interface sets up a whole model, assembles the
  data vector and evaluates the likelihood. The covariance interfaces
  read contiguous NumPy inputs in place.
- **Notebook wrappers** (file names ending in ``_wrapper``) expose
  intermediate quantities for Jupyter: spectra, halo moments, radial
  windows and covariance components. They return Armadillo arrays with
  named physical axes. Armadillo is a C++ library of vectors, matrices
  and cubes. These conversions copy the arrays, so production runs use
  the interfaces.

Six short files only register functions with Python. Five build the
compiled module of the standalone package, and one builds the BiHalofit
table extension. They have no page here. Their functions are covered
through the Python entry points that call them: see the
:doc:`/api_python/index` and the
:doc:`standalone package guide </_generated_guides/python/README>`.

.. toctree::
   :maxdepth: 1

   optical
   probes
   covariances
   threepcf
