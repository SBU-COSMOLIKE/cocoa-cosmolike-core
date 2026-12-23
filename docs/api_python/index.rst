Python API
==========

The Python code has three parts. Each page below lists the functions and
classes of one part with their docstrings.

- **The standalone package** ``cosmolike_core`` sets up the model of the
  compiled C code, runs CAMB, installs the CAMB tables in that model and
  builds analytic redshift distributions. Its classes ``CambSettings``,
  ``TableGrids`` and ``CambRun`` are documented with
  ``cosmolike_notebook_utils.camb_cosmology``, where they are defined.
- **The notebook tools** ``cosmolike_notebook_utils`` hold the CAMB
  calculation shared with the Cocoa notebooks, the Fisher forecasts and
  their caches, the covariance tools and the plots. They include the
  three-point figure tools of ``cosmolike_notebook_utils.3pcf``. An
  import statement cannot name a package that starts with a digit, so
  load it with ``importlib.import_module("cosmolike_notebook_utils.3pcf")``.
- **The theory adapters** connect two bispectrum models to Cobaya: the
  BiHalofit matter bispectrum and the BACCO baryonic responses. Their
  Cobaya theory classes are ``bihalofit`` and ``bacco_bispectrum``. They
  need Cobaya, which the standalone wheel does not install. The same
  page documents ``cocoa_hybrid_sampling``, which runs the
  minimizations, profiles and Nautilus runs of a Cocoa project.

The documentation build imports these modules only to read their
signatures and docstrings. It replaces the compiled extensions and
optional packages, such as CAMB, Cobaya, Matplotlib and MPI, with
stand-ins. No survey is loaded and no calculation runs.

.. toctree::
   :maxdepth: 2

   cosmolike_core
   notebook_utils
   theory_and_sampling
