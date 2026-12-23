Guides
======

The 23 guides below explain the physics, the code and its tests. They
are the Markdown guides of the source repository. The documentation
build copies them, with the eight figures they show, and converts their
GitHub equations, anchors and links for Sphinx
(``docs/_ext/gh_markdown.py``). To correct a guide, edit its Markdown
file in the repository, not the copy.

Choose the reading order by goal:

- **Run an example.** Read the
  :doc:`repository overview </_generated_guides/README>` for the layout
  and the quick start. Then follow the
  :doc:`installation guide </_generated_guides/STANDALONE>` and the
  :doc:`survey examples </_generated_guides/python/examples/README>`.
  A likelihood example runs in a Cocoa project, and the overview shows
  how.
- **Look up a scientific convention.** Start with the
  :doc:`native theory guide </_generated_guides/cosmolike/README>`. It
  follows a prediction from the matter power spectrum to the data vector
  and gives the units and array axes. Then read the guide of the probe
  under "Native theory and covariances", or a bispectrum guide.
- **Check a numerical result.** The overview lists the accuracy settings
  and explains how to run the tests. The
  :doc:`shared tests guide </_generated_guides/shared_test_units/README>`
  explains the frozen data-vector checks and the survey accuracy checks.
  For three-point statistics, read the :doc:`three-point numerics
  guide </_generated_guides/cosmolike/3pcf/NUMERICS>`.

.. toctree::
   :maxdepth: 1
   :caption: Overview and standalone Python

   ../_generated_guides/README
   ../_generated_guides/STANDALONE
   ../_generated_guides/python/README
   ../_generated_guides/python/examples/README
   ../_generated_guides/python/cmake/README

.. toctree::
   :maxdepth: 1
   :caption: Native theory and covariances

   ../_generated_guides/cosmolike/README
   ../_generated_guides/cosmolike/nonlimber/README
   ../_generated_guides/cosmolike/pk_1loop/README
   ../_generated_guides/cosmolike/cluster_data_vector/README
   ../_generated_guides/cosmolike/cmb_data_vector/README
   ../_generated_guides/cosmolike/covariances/README
   ../_generated_guides/cosmolike/3pcf/README
   ../_generated_guides/cosmolike/3pcf/COVARIANCE
   ../_generated_guides/cosmolike/3pcf/NUMERICS
   ../_generated_guides/cosmolike/3pcf/RADIAL_REUSE
   ../_generated_guides/cosmolike/3pcf/CREDITS

.. toctree::
   :maxdepth: 1
   :caption: Bispectrum and feedback theory

   ../_generated_guides/theory/bihalofit/README
   ../_generated_guides/theory/bacco_bispectrum/README

.. toctree::
   :maxdepth: 1
   :caption: Notebook and covariance tools

   ../_generated_guides/cosmolike_notebook_utils/README
   ../_generated_guides/cosmolike_notebook_utils/covariance/README
   ../_generated_guides/cosmolike_notebook_utils/3pcf/README

.. toctree::
   :maxdepth: 1
   :caption: Testing and maintainers

   ../_generated_guides/shared_test_units/README
   ../_generated_guides/shared_test_units/MAINTAINERS
