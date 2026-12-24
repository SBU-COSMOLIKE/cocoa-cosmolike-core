# Standalone theory calculations

## Contents

1. [Choosing an entry point](#entry)
2. [From a Python request to a spectrum](#state)
3. [Source files and the wheel](#files)
4. [Running the examples from a checkout](#examples)

## 1. Choosing an entry point <a name="entry"></a>

Use Cocoa's `setup_cocoa.sh` to work with survey data, likelihoods and
sampling configurations. For a calculation using your own cosmology and
redshift distributions, follow the [pip instructions](../STANDALONE.md).
The distribution is named `cosmolike-core`. Import it as `cosmolike_core`.

The pip package computes theory for one cosmology at a time. MCMC chains,
with their data, covariance files, likelihoods and samplers, run in a
Cocoa project.

A Python **wheel** is a package that pip can install directly. The wheel
contains the library only. The nine worked examples are scripts in
`python/examples/` and run from a checkout of this repository: seven
synthetic survey scripts and two LSST demonstrations. The
[survey examples](examples/README.md) use synthetic measurements and
demonstrate survey layouts, masks and plotting.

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

`run = run_camb(...)` runs CAMB once and returns a read-only `CambRun`.
It holds the power spectra, with wavenumbers in h/Mpc and power in
(Mpc/h)³, the growth factor and the comoving distances, each on its own
redshift axis. `set_cosmology(run)` installs them in the native model.
The [shear example](../STANDALONE.md#calculate-a-shear-spectrum) shows
the full sequence.

`CambSettings` and `TableGrids` change the CAMB accuracy and the grids,
and a function `boost(k, z)` can replace the nonlinear power in part of
the table. `get_camb_cosmology` returns the same tables as a dictionary
for `raw.set_cosmology`, which also accepts tables from other sources.
[CAMB settings, grids and boosts](../STANDALONE.md#camb-settings-grids-and-boosts)
explains these options.

A `raw` setter that changes the shared model or survey marks the cached
tables out of date when it returns without an error, so the next
calculation rebuilds them. A setter that raises an error leaves them as
they were. The logging controls, the OpenMP thread requests and
`raw.threepcf.init_3pcf_accuracy` change neither, so they keep the
tables. [State and units](../STANDALONE.md#state-and-units) lists these
calls.

## 3. Source files and the wheel <a name="files"></a>

**Table 1.** The five Python files in this directory that ship with the wheel.

| Source | Responsibility |
| --- | --- |
| [`__init__.py`](cosmolike_core/__init__.py) | Exposes the compiled module, runs CAMB (`run_camb`, `get_camb_cosmology`) or the EMUL2 emulators (`run_emulator`, `get_emulator_cosmology`) and installs a run (`set_cosmology`). |
| [_state.py](cosmolike_core/_state.py) | Checks numerical settings and records the requested number of OpenMP workers. |
| [analytic_nz.py](cosmolike_core/analytic_nz.py) | Integrates Gaussian photo-z probabilities over bins of a Smail population. |
| [theory package](cosmolike_core/theory/__init__.py) | Collects theory modules shared with Cocoa: BiHalofit and the BACCO bispectrum responses. |
| [BiHalofit initializer](cosmolike_core/theory/bihalofit/__init__.py) | Imports as a package without changing the module search path. |

[pyproject.toml](../pyproject.toml) tells the build backend to package
`python/cosmolike_core/`. The scripts in `examples/` and the build files
in `cmake/` stay in the repository and are not part of the wheel.
[CMakeLists.txt](../CMakeLists.txt) adds the rest of the wheel:

- the compiled `_cosmolike_core` module and the BiHalofit `_native` extension;
- the Python modules of `theory/bihalofit/` and `theory/bacco_bispectrum/`;
- the [notebook utilities](../cosmolike_notebook_utils/), without their tests.
  Their [camb_cosmology.py](../cosmolike_notebook_utils/camb_cosmology.py)
  holds the CAMB calculation and the classes `CambSettings`, `TableGrids`
  and `CambRun`, shared with the Cocoa notebooks.

A repaired wheel also bundles the shared libraries, including the OpenMP
runtime. The [CMake guide](cmake/README.md) explains how the compiler
finds the libraries. The installed BiHalofit initializer takes the place
of the checkout version, which adjusts `sys.path` for a Cocoa project.

## 4. Running the examples from a checkout <a name="examples"></a>

The nine examples are files of this repository, not of the wheel.

- Seven synthetic survey scripts compute the prediction and scale cuts
  of an analytic survey, and six of them a covariance. They save the
  results in a new `.npz` archive with `--output` and draw the figures
  with `--plots`. The [survey guide](examples/README.md) describes each
  of them.
- Two LSST demonstrations print their results.
  `lsst_y1_fourier_cl_and_fisher.py` computes Fourier spectra and Fisher
  forecasts. `lsst_y1_cfastpt_and_3pcf.py` computes C-FAST-PT, halo-model
  and three-point quantities.
- Each script accepts `--debug [FILE.npz]`. It saves the CAMB tables and a
  comparison of the CAMB and CosmoLike growth and distances in a separate
  archive.

Install the CAMB extra as described in the [installation guide](../STANDALONE.md).
Follow its [thread setup](../STANDALONE.md#openmp-in-python) before starting Python.
Run the commands from the root of the repository. Python puts the folder
of the script on its module search path: the script finds its sibling
files there and `cosmolike_core` in the installed wheel.

**Step :one:** Compute Fourier-space shear, galaxy–shear and clustering spectra.

```bash
python python/examples/lsst_y1_fourier_cl_and_fisher.py --mode spectra
```

**Step :two:** Compute the three-point example with massless neutrinos.

```bash
python python/examples/lsst_y1_cfastpt_and_3pcf.py
```

**Step :three:** Compute a Roman-like Fourier forecast, save it and draw
its figures. The figures need the `plot` extra.

```bash
python python/examples/roman_fourier_3x2pt.py --output roman_fourier.npz --plots figures
```

When passing a different cosmology to `make_threepcf_model`, use the same
parameters for the active native model and the supplied CAMB tables. The
example assumes pressureless matter when it computes the matter fraction
at each redshift.
