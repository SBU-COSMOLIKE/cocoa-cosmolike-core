C API
=====

The C code holds the physics kernels. They compute distances and matter
power spectra, halo-model quantities, redshift kernels, angular spectra
and correlation functions, covariances and three-point statistics. The
kernels share global structures for the cosmology, the redshift samples,
the survey, the nuisance parameters and the table settings. Most of them
use distances in c/H0, wavenumbers in H0/c and power spectra in
(c/H0)^3.

Each page below groups the files of one calculation. A function defined
in a C file appears once, at its definition, with the comment written
above it in the source. If only the declaration in the header has a
comment, the page shows that comment. File-local (static) helpers of a
C file are left out. Structures, type definitions and shared global
variables appear with the header that declares them. The signatures are
the C declarations of the source files, as the Clang compiler reads
them.

The build copies the sources and turns their ``//`` comments into
documentation comments. It changes no code. To correct a page, edit the
comment in the source file.

.. toctree::
   :maxdepth: 1

   cosmology
   observables
   probes
   covariances
   threepcf
   utilities
