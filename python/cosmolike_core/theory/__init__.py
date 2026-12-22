"""Theory calculations supplied with the standalone package.

CMake copies the Python calculations from the repository's theory tree
into this package during wheel installation. The shared numerical code
can therefore be imported from a notebook without adding the checkout
to Python's search path.

BiHalofit provides the matter bispectrum for the three-point example.
The optional Cobaya adapters are separate from that calculation.
"""
