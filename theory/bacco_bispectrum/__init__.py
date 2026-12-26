"""BACCO bispectrum-response theory, separate from the power-only bfmt block.

emulator.py loads the paired BACCO power and bispectrum responses,
prepared.py evaluates their neural networks on a fixed triangle grid,
response.py converts the cold-matter predictions into a total-matter
response for the native P/B reader, and bacco_bispectrum.py supplies the
paired baryonic responses through Cobaya's CAMB provider.

A response is a ratio R = (statistic with baryons)/(gravity-only
statistic), for the power spectrum (R_P) and the bispectrum (R_B), from
the Burger2025 emulators (Burger et al., arXiv:2506.18974).
"""
