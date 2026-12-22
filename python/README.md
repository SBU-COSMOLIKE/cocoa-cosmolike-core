# Standalone theory calculations

## Contents

1. [Choosing an entry point](#entry)
2. [From a Python request to a spectrum](#state)
3. [Source files and the wheel](#files)
4. [Running the installed examples](#examples)

## 1. Choosing an entry point <a name="entry"></a>

Use Cocoa's `setup_cocoa.sh` to work with survey data, likelihoods and
sampling configurations. For a calculation using your own cosmology and
redshift distributions, follow the [pip instructions](../STANDALONE.md).
The distribution is named `cosmolike-core`. Import it as `cosmolike_core`.

A Python **wheel** is a package that pip can install directly. The wheel
contains two worked examples. The [survey examples](examples/README.md)
are separate scripts in `python/examples/`. They use synthetic measurements
and demonstrate survey layouts, masks and plotting.

## 2. From a Python request to a spectrum <a name="state"></a>

For a two-point calculation, call `initialize` once for each independent
setup. It checks the requested numerical settings before resetting the
active survey. The native extension, exposed as `raw`, stores one active
configuration per process. Set the probes, bins and samples, then supply
the cosmology and nuisance amplitudes. A new setup replaces that state.
A three-point model that owns its tables can retain them across resets.

For example, a shear spectrum needs a source distribution in each
tomographic bin. `smail_tomographic_nz` returns a matrix with true redshift
in column zero. Each remaining column is a probability density in true
redshift for galaxies selected by measured redshift. The columns integrate
to one. The angular galaxy density is a separate survey input.

`get_camb_cosmology` returns a dictionary of tables. Its power spectra use
wavenumbers in h/Mpc and power in (Mpc/h)³. Pass the dictionary to
`raw.set_cosmology` using `**tables` so Python matches each keyword to
the right argument. Growth, distance and power have their own redshift
axes. The [shear example](../STANDALONE.md#calculate-a-shear-spectrum)
shows the full sequence.

## 3. Source files and the wheel <a name="files"></a>

**Table 1.** The eight Python files in this directory that ship with the wheel.

| Source | Responsibility |
| --- | --- |
| [`__init__.py`](cosmolike_core/__init__.py) | Exposes the compiled module and names each table returned by CAMB. |
| [_state.py](cosmolike_core/_state.py) | Checks numerical settings and sets the number of OpenMP workers. |
| [analytic_nz.py](cosmolike_core/analytic_nz.py) | Integrates Gaussian photo-z probabilities over bins of a Smail population. |
| [examples package](cosmolike_core/examples/__init__.py) | Groups the two installed calculations. |
| [Fourier example](cosmolike_core/examples/lsst_y1_fourier_cl_and_fisher.py) | Computes spectra and illustrates a fixed-covariance Fisher forecast. |
| [Three-point example](cosmolike_core/examples/lsst_y1_cfastpt_and_3pcf.py) | Projects a BiHalofit bispectrum and computes an aperture moment. |
| [theory package](cosmolike_core/theory/__init__.py) | Collects theory modules shared with Cocoa. |
| [BiHalofit initializer](cosmolike_core/theory/bihalofit/__init__.py) | Imports as a package without changing the module search path. |

[pyproject.toml](../pyproject.toml) tells the build backend to package
`python/cosmolike_core/`. The scripts in `examples/` and the build files
in `cmake/` stay in the repository and are not part of the wheel.
[CMakeLists.txt](../CMakeLists.txt) adds
`_cosmolike_core`, the BiHalofit `_native` extension, shared theory code
and [notebook utilities](../cosmolike_notebook_utils/). The
[CMake guide](cmake/README.md) explains how the compiler finds the
libraries. The installed BiHalofit initializer takes the place of the
checkout version, which adjusts `sys.path` for a Cocoa project.

## 4. Running the installed examples <a name="examples"></a>

Install the CAMB extra as described in the [installation guide](../STANDALONE.md).
Follow its [thread setup](../STANDALONE.md#openmp-in-python) before starting Python.
The `-m` option looks up an installed module by name and executes it.

**Step :one:** Compute Fourier-space shear, galaxy–shear and clustering spectra.

```bash
python -m cosmolike_core.examples.lsst_y1_fourier_cl_and_fisher --mode spectra
```

**Step :two:** Compute the three-point example with massless neutrinos.

```bash
python -m cosmolike_core.examples.lsst_y1_cfastpt_and_3pcf
```

When passing a different cosmology to `make_threepcf_model`, use the same
parameters for the active native model and the supplied CAMB tables. The
example assumes pressureless matter when it computes the matter fraction
at each redshift.
