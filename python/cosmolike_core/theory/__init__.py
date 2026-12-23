"""Theory calculations supplied with the standalone package.

CMake copies the Python calculations from the repository's theory tree
into this package during wheel installation. The shared numerical code
can therefore be imported from a notebook without adding the checkout
to Python's search path.

How to read this package:
  bihalofit        = the BiHalofit matter bispectrum: model.py with
                     BiHalofitProducer, variance.py, the compiled _native
                     table builder, and the Cobaya adapter bihalofit.py.
  bacco_bispectrum = the BACCO baryonic responses of the matter power
                     spectrum and bispectrum: emulator.py, response.py and
                     the Cobaya adapter bacco_bispectrum.py.

BiHalofit provides the matter bispectrum for the two three-point examples
in python/examples/ of the source repository. The two Cobaya adapters import
Cobaya, which the wheel does not install. The BACCO responses also need
the baccoemu package and its bispectrum weights from Cocoa's setup.
"""
