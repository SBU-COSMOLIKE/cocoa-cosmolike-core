Cosmology with cosmolike-core
=============================

cosmolike-core computes the theory side of a galaxy-survey analysis. It
predicts the angular power spectra and real-space correlation functions
of cosmic shear, galaxy clustering and galaxy-galaxy lensing, the
matching observables of galaxy clusters and CMB lensing, their analytic
covariances and three-point shear statistics. The calculations are in C,
with C++ interfaces and Python tools on top.

There are two ways to use these calculations. The standalone Python
package computes theory for one cosmology at a time in a script or a
notebook, without a Cocoa project, survey data or the Cobaya sampler.
Cocoa runs the survey projects: their data, covariance files,
likelihoods and the MCMC workflow.

The package is not published on PyPI. The
:doc:`installation guide </_generated_guides/STANDALONE>` explains how
to install a local wheel or build one from source.

Start with the guides for an example, a scientific convention or a
numerical check. Use the three API references to look up a Python
function, a C calculation or the C++ layer between them.

.. toctree::
   :maxdepth: 1

   guides/index
   api_python/index
   api_c/index
   api_cpp/index
