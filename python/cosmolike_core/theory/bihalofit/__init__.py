"""BiHalofit matter bispectra for standalone theory calculations.

CMake puts the model, the variance calculations and the compiled _native
table builder together in this package. The installed example imports
them using their package names.

This initializer replaces the source-tree version used by Cocoa. The
wheel is already on Python's module search path, so importing it leaves
sys.path unchanged.
"""
