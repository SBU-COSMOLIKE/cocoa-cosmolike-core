# The synthetic survey examples

# Table of contents

1. [What the examples compute](#overview)
2. [Install the package and run one script](#install)
3. [Plot in a few lines with the short functions](#short)
   1. [What each function returns](#short_functions)
   2. [Shear correlation function for ten values of Ω_m](#short_xi)
   3. [Shear power spectra for ten values of Ω_m](#short_cl)
   4. [Use the emulators instead of CAMB](#short_emulator)
4. [The scripts and their helpers](#scripts)
   1. [How a script installs a model](#installs)
5. [A complete walk-through](#walkthrough)
   1. [Plot a forecast or redraw it from disk](#plots)
   2. [Compare CAMB and CosmoLike with --debug](#debug)
   3. [Change the settings and add a Fisher forecast](#fisher)
   4. [What the Fisher forecast computes](#fisher_details)
6. [The synthetic ingredients shared by every script](#ingredients)
7. [Notes on each survey](#notes)
   1. [LSST Y1 real space](#lsst_y1)
   2. [Roman-like real space](#roman_real)
   3. [Roman-like Fourier space](#roman_fourier)
   4. [DES clusters, 4x2pt + N](#des_4x2pt)
   5. [DES clusters, 6x2pt + N](#des_6x2pt)
   6. [DES Y3-like optical and CMB lensing](#des_cmb)
   7. [DES-like third-order aperture mass](#des_3pcf)
8. [Two LSST demonstrations](#lsst_demos)

# What the examples compute <a name="overview"></a>

Each example generates analytic redshift samples, predicts a data
vector and applies scale cuts. The mean uses the observable of the
corresponding project's MCMC likelihood. In the six scripts with a
covariance it also uses one of three named numerical settings, `mcmc`
by default (Table 3). The input catalogs are synthetic. The CMB example
also constructs its own windows. These choices make it possible to run
the scripts without downloading survey data.

The redshift distributions n(z) are synthetic approximations of the
project samples. The predictions and covariances therefore only
approximate those of each project.

Six scripts compute a covariance on the fly and check its retained
submatrix. A forecast covariance has its own integration settings and
can use a fixed fiducial model, so it stays the same when `--settings`
changes the mean. The DES 3PCF script shows the data vector alone. The
finite triangle selection used by that likelihood changes the covariance
of the aperture moments.

A successful run checks the calculation at an illustrative parameter
point. It does not establish convergence throughout a posterior. The
[data-vector guide](../../cosmolike/README.md) explains the calculations
behind the predictions.

These scripts are standalone theory calculations: Python calls CAMB and
the native kernels directly, once per parameter point. In the standalone
package, `cl.set_cosmology` and every successful `cl.raw` setter that
changes the shared model or survey mark the cached native tables for
recomputation. Each call is then correct
on its own, but nothing is reused between parameter points.

A Cocoa MCMC run uses the same native code through a project likelihood
and Cobaya. They keep the tables that a step leaves unchanged and
separate fast nuisance parameters from slow cosmological ones. Run
chains and released likelihoods in Cocoa, as in
[Running a likelihood example](../../README.md#likelihood).

All nine scripts on this page are files of the repository and run from
the checkout root; the installed package contains none of them. Seven
synthetic survey scripts write archives (Table 2). The other two are
[LSST demonstrations](#lsst_demos): Fourier spectra with a Fisher
forecast, and C-FAST-PT with the three-point function.

# Install the package and run one script <a name="install"></a>

Install the distribution as `cosmolike-core`. In Python, the examples use
`import cosmolike_core as cl`. The package supports CPython 3.10 through 3.12
([pyproject.toml](../../pyproject.toml) states the exact bounds) and is not
published on PyPI. The install below resolves a binary wheel from
`wheelhouse/`, and a fresh clone of the repository contains no wheels.
A wheel built from an earlier checkout can lack `cl.run_camb` and other
calls of these scripts: rebuild it from this checkout and install it in
a fresh environment.
If you build from source, follow the
[native build instructions](../../STANDALONE.md#build-from-source) and
place the compatible, repaired wheel in `wheelhouse/` before Step :three:.
Open a shell at the root of the core checkout.

**Step :one:** Create a fresh Python environment.

```bash
python3.11 -m venv .venv
```

**Step :two:** Activate it in this terminal.

```bash
source .venv/bin/activate
```

**Step :three:** Install the local wheel with CAMB for the matter power spectrum and
distances, and the plotting libraries for the notebook figures.

```bash
python -m pip install --find-links ./wheelhouse 'cosmolike-core[camb,plot]==0.1.0'
```

**Step :four:** Check the installed dependencies.

```bash
python -m pip check
```

**Step :five:** Set the linear algebra libraries to one thread before
starting Python. CosmoLike uses OpenMP to divide a single forecast
among CPU cores. These settings keep matrix operations from requesting
another set of workers at the same time.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_DYNAMIC=FALSE
```

**Step :six:** Compute the Roman Fourier spectra and covariance,
then draw the figures. The wheel includes OpenMP. This command
requests four threads.

```bash
python python/examples/roman_fourier_3x2pt.py --threads 4 --output roman_fourier.npz --plots plots
```

All nine scripts default to four threads. For eight cores, replace
`--threads 4` with `--threads 8`. Setting `OMP_NUM_THREADS` alone
leaves the script's default at four. For the aperture example the same
option controls the native BiHalofit table and the projection. Some
steps run serially. A redraw with `--from-npz` skips the calculation.

Use `--output` for a new `.npz` file and `--plots` for a directory of
figures. Omit both for a numerical summary. See [OpenMP in Python](../../STANDALONE.md#openmp-in-python)
to set the worker count from a notebook.
[Change the settings and add a Fisher forecast](#fisher) explains
`--settings` and `--fisher`.

# Plot in a few lines with the short functions <a name="short"></a>

The package can predict and plot a data vector in a few lines. The
module `cosmolike_notebook_utils.mock` holds the short functions. Each
prediction builds a synthetic survey, runs CAMB and CosmoLike, and
returns the result as an array. The plotting functions of
`cosmolike_notebook_utils` draw these arrays.

Use the short functions to learn, to make a figure, or to see what one
parameter does. Use the scripts in the rest of this guide to see each
step of the calculation or to change a survey.

## What each function returns <a name="short_functions"></a>

**Table 1.** The short functions. `nw` is the usual short name of the
module: `from cosmolike_notebook_utils import mock as nw`.

| Function | What it predicts | What it returns |
| --- | --- | --- |
| `nw.nz` | the redshift distributions n(z) of the lens and source bins | `(z, lens, sources)` |
| `nw.xi` | shear correlation functions ξ+ and ξ- | `(theta, xi_plus, xi_minus)` |
| `nw.gamma_t` | galaxy-galaxy lensing γ_t | `(theta, gamma_t)` |
| `nw.w_theta` | galaxy clustering w(θ) | `(theta, w)` |
| `nw.C_ss_tomo_limber` | shear power spectra | `(C_EE, C_BB)` |
| `nw.C_gs_tomo_limber`, `nw.C_gs_tomo` | galaxy-shear power spectra | `C_gs` |
| `nw.C_gg_tomo` | galaxy clustering power spectra | `C_gg` |
| `nw.datavector` | the full 3x2pt data vector, before the scale cuts | one array, in the row order of `nw.covariance` |
| `nw.covariance` | the 3x2pt mean, its covariance and the scale cuts | a dictionary |
| `nw.fisher` | a 3x2pt Fisher forecast with prior limits | a dictionary |

- **Survey:** `survey="lssty1"`, `"romanreal"` or `"romanfourier"`. The
  redshift distributions are synthetic, as in the rest of this guide.
- **Parameters:** write only the ones you change, for example
  `nw.xi(omegam=0.32, As_1e9=2.2)`. The others keep the values of the
  survey.
- **Angles** are in arcminutes. The arrays have the indices
  `[angle, bin, bin]` or `[multipole, bin, bin]`, counted from zero.
- **Every call except `nw.nz` starts from zero.** It clears any model
  that you set up by hand on `cl.raw`, and nothing is kept between two
  calls.
- **Redshift distributions:** `nw.nz` returns the redshifts `z` and two
  tables, `lens` and `sources`. Each table has `z` in column zero and
  then one n(z) per bin, normalized to integrate to one. The call runs
  neither CAMB nor CosmoLike, so it leaves your native model alone. The
  three arrays are separate copies: a change to one leaves the others
  as they are.
- **Full data vector:** `nw.datavector` returns the prediction of every
  measurement, in the row order of `nw.covariance`. The `mask` and
  `covariance` of that dictionary therefore apply to it row by row. Its
  only positional argument is the survey: write every other argument by
  name. The angles and multipoles are always those of the survey.
- **The quadratic bias b2 jumps at zero.** With `galaxy_bias_b2` zero in
  every lens bin, CosmoLike uses the linear bias b1 alone. A nonzero b2
  in at least one bin, even 1e-12, switches on the one-loop bias terms
  in all lens bins: b2, the tidal bias bs2 = -(4/7)(b1 - 1) and the
  third-order bias b3, which is b1 - 1 unless `galaxy_bias_b3nl` gives
  it. γ_t, w(θ), the galaxy-shear and galaxy clustering spectra and
  `nw.datavector` therefore jump between b2 = 0 and a tiny b2, most at
  small scales. In a figure with b2 = -1, 0 and 1, the middle curve does
  not lie between the other two. Read b2 = 0 as the linear-bias model,
  not as one point of the one-loop model. CosmoLike works this way in
  every project.

The [package guide](../../STANDALONE.md) lists every argument.

## Shear correlation function for ten values of Ω_m <a name="short_xi"></a>

Copy the code into a notebook cell, or save it as `plot_xi.py` and run
`python plot_xi.py`.

```python
"""Plot the shear correlation function xi+ of a synthetic LSST Y1 survey
for ten values of the matter density Omega_m."""

import numpy as np
import cosmolike_notebook_utils as cnu            # the plotting functions
from cosmolike_notebook_utils import mock as nw   # the short predictions

# The ten values of Omega_m: 0.20, 0.22, ..., 0.38.
omegam_values = np.arange(0.20, 0.40, 0.02)

# One prediction per value. Each call starts a new model, runs CAMB and
# CosmoLike, and returns three arrays:
#   theta   = centers of the angular bins in arcminutes
#   xi_plus, xi_minus = predictions with the indices
#                       [angle, source bin, source bin], counted from zero
# All other parameters keep the default values of the survey.
predictions = []
for omegam in omegam_values:
    theta, xi_plus, xi_minus = nw.xi(survey="lssty1", omegam=omegam)
    predictions.append((theta, xi_plus, xi_minus))

# One panel per pair of source bins, one curve per value of Omega_m.
cnu.plot_xi(
    pm=1,                             # 1 plots xi+, -1 plots xi-
    xi=predictions,
    param=omegam_values,              # the values that color the curves
    colorbarlabel=r"$\Omega_m$",
    thetashow=[2.5, 250],             # angles to show, in arcminutes
    figsize=(13, 10),
    wspace=0.3,                       # space between the columns
    yaxislabelsize=15,
    xaxisticklabelsize=15,
    yaxisticklabelsize=15,
)
```

![Ten curves of theta times xi+ in 15 panels, one for each pair of source bins, colored by Omega_m from 0.20 to 0.38](figures/short_xi.png)

The figure shows the shear correlation function ξ+ of the synthetic
LSST Y1 survey. Each panel is one pair of source bins, and each color is
one value of Ω_m. More matter gives stronger lensing.

To save the figure instead of showing it, add `show=None` to the plotting
call. It then returns `fig, axes`, and `fig.savefig("xi.pdf")` writes the
file.

## Shear power spectra for ten values of Ω_m <a name="short_cl"></a>

```python
"""Plot the shear power spectra C_ell^EE of a synthetic LSST Y1 survey
for ten values of the matter density Omega_m."""

import numpy as np
import cosmolike_notebook_utils as cnu            # the plotting functions
from cosmolike_notebook_utils import mock as nw   # the short predictions

# The multipoles of the prediction: 25, 45, ..., 4485.
ell = np.arange(25., 4500., 20.)

# The ten values of Omega_m: 0.20, 0.22, ..., 0.38.
omegam_values = np.arange(0.20, 0.40, 0.02)

# One prediction per value. Each call starts a new model, runs CAMB and
# CosmoLike, and returns two arrays with the indices
# [multipole, source bin, source bin]:
#   C_EE = the E-mode power spectra
#   C_BB = the B modes, which are zero unless the TATT alignment model is on
C_EE_values = []
for omegam in omegam_values:
    C_EE, C_BB = nw.C_ss_tomo_limber(ell=ell, survey="lssty1", omegam=omegam)
    C_EE_values.append(C_EE)

# One panel per pair of source bins, one curve per value of Omega_m.
cnu.plot_C_ss_tomo_limber(
    ell=ell,
    C_ss=C_EE_values,
    param=omegam_values,              # the values that color the curves
    colorbarlabel=r"$\Omega_m$",
    lmin=100,                         # first multipole to show
    lmax=4500,                        # last multipole to show
    rescale=1,                        # scale each panel by a power of ten, printed in the panel
    figsize=(18, 13),
    yaxislabelsize=17,
    xaxislabelsize=17,
    xaxisticklabelsize=15,
    yaxisticklabelsize=15,
)
```

![Ten curves of the shear power spectrum in 15 panels, one for each pair of source bins, colored by Omega_m from 0.20 to 0.38](figures/short_C_ss.png)

The figure shows the shear E-mode power spectra of the synthetic LSST Y1
survey. Each panel is multiplied by the power of ten α printed in it.

To use a Roman-like survey, change `survey="lssty1"` to
`survey="romanreal"` in either script. The spectra also accept
`survey="romanfourier"`.

## Use the emulators instead of CAMB <a name="short_emulator"></a>

An emulator is a neural network that was trained on many CAMB runs. It
replaces CAMB and is much faster, so a figure with many curves takes
seconds. Add one argument to the call:

```python
theta, xi_plus, xi_minus = nw.xi(survey="lssty1", omegam=omegam, theory="emulator")
```

This needs the package `cocoa-emulators` and its data files. The package
brings PyTorch and TensorFlow, which are large.

**Step :one:** From a clone of the `emulators_code` repository, install the
package in the same environment as `cosmolike-core`.

```bash
python -m pip install .
```

**Step :two:** Copy the data files from a clone of `emulators_data_lcdm`.
The command checks every file.

```bash
python -m cocoa_emulators download --source-folder /path/to/emulators_data_lcdm
```

- **Range:** the networks know a limited range, for example Ω_m from 0.20 to
  0.475, and only a neutrino mass of 0.06 eV. Outside this range the call
  stops and prints the limits.
- **First call:** it takes longer, because it loads the networks.
- **Threads:** the emulators use one thread. CosmoLike keeps the number given
  by `threads`.
- `nw.covariance` and `nw.fisher` always use CAMB.

# The scripts and their helpers <a name="scripts"></a>

**Table 2.** The seven synthetic surveys.

| Script | Synthetic survey |
| --- | --- |
| `lsst_y1_3x2pt.py` | Five lens and five source bins, with LSST Y1 shear calibration, redshift shifts and angular cuts. |
| `roman_real_3x2pt.py` | Roman-like cosmic-shear correlations $`\xi_+`$ and $`\xi_-`$, tangential shear and galaxy clustering in real-space annuli, with a per-lens-bin physical scale cut. |
| `roman_fourier_3x2pt.py` | Roman-like shear–shear (EE), galaxy–shear (gE) and galaxy–galaxy (gg) spectra at band centers, with a multipole cut on the galaxy probes only. |
| `des_y3_4x2pt_n.py` | DES Y3-like cluster counts (N), cluster lensing, and galaxy, cluster–galaxy and cluster–cluster clustering. |
| `des_y3_6x2pt_n.py` | Adds cosmic shear and galaxy–galaxy lensing to the 4x2pt + N vector in the same joint covariance. |
| `des_y3_6x2pt_cmb.py` | DES Y3-like galaxy and shear samples joined with CMB lensing convergence. |
| `des_3pcf.py` | DES third-order aperture moments from selected triangles, with all four aperture radii. |

Four helper modules here and one module of the notebook package hold
what the scripts share.
[`_synthetic_optical.py`](../../cosmolike_notebook_utils/_synthetic_optical.py)
in `cosmolike_notebook_utils` holds the cosmology, the named settings of
the mean (`resolve_settings`), the CAMB settings of the mean and of the
covariance, and the optical survey inputs, predictions, covariance,
scale cuts and Fisher forecast. The short plotting functions of
`cosmolike_notebook_utils/mock.py` use the same module.
[`_common.py`](_common.py) imports those names for the DES scripts
and holds the command line, the `--debug` archive, the final checks
and the archive format. [`_clusters.py`](_clusters.py) holds the survey
inputs, the native predictions and the covariance calculation of the
cluster analyses. [`_forecast.py`](_forecast.py) computes the optional
Fisher forecast of `--fisher` and keeps the DES adapters.
[`_plots.py`](_plots.py) converts the flat data vectors to the
tomographic arrays used by
[the notebook plotters](../../cosmolike_notebook_utils/README.md).

The cluster and CMB scripts show their stages in `compute`: the
synthetic inputs, the prediction, the covariance, the archive and the
scale cuts. The three optical scripts call `covariance` of
`_synthetic_optical.py`, which runs the same stages. The helpers also
keep one-call entry points that run them, `three_probes` in
`_synthetic_optical.py` and `joint_forecast` in `_clusters.py`.
The two [LSST demonstrations](#lsst_demos) import only the `--debug`
helpers of `_common.py`.

## How a script installs a model <a name="installs"></a>

A script with a covariance installs two models in turn: the mean at the
named setting of `--settings` (Table 3), then the covariance at its own
fiducial cosmology and resolution. Both take the same short path.
The mean of `lsst_y1_3x2pt.py` makes these calls, shown here with one
line per call:

```python
prepare_prediction(threads=threads, survey=survey, theta_edges=edges, settings=settings)
run = cl.run_camb(**prediction_camb_parameters(settings))
run = cl.covariance.refine_power_tables(run, refinement=settings.pk_k_refinement)
cl.set_cosmology(run)
signal, scale = prediction_observables(survey=survey, theta_edges=edges)
```

`prepare_prediction` resets the native model and installs the survey.
`cl.run_camb` runs CAMB once and returns a read-only `cl.CambRun` with
the power, distance and growth tables. `refine_power_tables` adds log-k
nodes (a refinement of 1 keeps the CAMB grid). `cl.set_cosmology(run)`
installs the tables and clears the cached native tables. The script
reads every observable of the mean before the covariance starts,
because the second installation replaces the first.

The covariance repeats the path with `prepare_covariance`,
`covariance_camb_parameters` and the covariance's own k refinement. The
optical and cluster covariances use massless neutrinos, at two
different points:

- the three optical scripts use `COSMOLOGY` of `_synthetic_optical.py`,
  with `H0` = 68 km/s/Mpc;
- the two cluster scripts use `COVARIANCE_COSMOLOGY` of `_clusters.py`.
  It copies `MEAN_COSMOLOGY`, the cosmology of the cluster means, and
  sets the neutrino mass `mnu` to zero, so it keeps `H0` = 69 km/s/Mpc.

The CMB script installs its survey again for the
covariance, with the covariance's own multipole range and controls, and
runs CAMB a second time at the same cosmology. DES 3PCF runs CAMB once
on its own grid and hands the tables to a native three-point model,
without `cl.set_cosmology`.

**Table 3.** The numerical settings of the mean, one column per name of
`--settings`. The values come from `cl.ACCURACY_SETTINGS`
([accuracy.py](../cosmolike_core/accuracy.py)); `resolve_settings` in
`_synthetic_optical.py` copies them into a `MeanSettings` record.

| Setting | `mcmc` | `post` | `fisher` |
| --- | ---: | ---: | ---: |
| `accuracy_boost` | 1 | 3 | 2 |
| `internal_accuracyboost` | 1 | 2 | 1 |
| `integration_accuracy` | 0 | 6 | 1 |
| `integration_accuracy_ss`, `_gs`, `_gg` | 1, 1, 1 | 1, 1, 1 | 1, 1, 1 |
| `lmax` | 100,000 | 200,000 | 100,000 |
| `lmax_nonlimber` | 225 | 800 | 225 |
| `nonlimber_accuracyboost` | 1 | 1 | 4 |
| `nonlimber_zmax` | 4.5 | 4.5 | 4.5 |
| `nonlimber_tolerance_gg`, `_gs`, `_ss` | 0.001, 0.0002, 0.0002 | 0, 0, 0 | 0, 0, 0 |
| `adopt_limber_ss` | 0 | 0 | 0 |
| `fastpt_refinement` | 1 | 2 | 1 |
| `pk_z_refinement`, `pk_k_refinement` | 1, 1 | 1, 1 | 1, 1 |
| `kmax_boltzmann` (1/Mpc) | 7.5 | 40 | 7.5 |
| CAMB `kmax` (1/Mpc) | 10 | 50 | 10 |
| effective CAMB `kmax` (1/Mpc) | 10 | 120 | 15 |
| CAMB `CAMBAccuracyBoost` | 1.05 | 2 | 2 |
| CAMB `CLAccuracyBoost` | 1 | 3 | 2 |
| CAMB `k_per_logint` | 10 | 50 | 50 |

Every column runs CAMB with `explicit_accuracy=True`, `AccuracyBoost`,
`lAccuracyBoost` and `lens_potential_accuracy` equal to 1, and HMCode2020.
The effective CAMB `kmax` is the larger of CAMB `kmax` and
`accuracy_boost × kmax_boltzmann`, the same cutoff as in a Cocoa
likelihood. The cluster and CMB quadrature factors stay at 1, and the
cluster magnification coefficient of the mean is −2. The archive keeps
the name in `mean_settings_key` and each value in a scalar key
`mean_<field>`, with the field names of `accuracy.py`; `mean_kmax` is
the effective cutoff.

`adopt_limber_ss` 0 selects FKEM cosmic shear below the non-Limber cap,
as in the LSST Y1 and Roman likelihoods:

- it changes the real-space $`\xi_\pm`$ of `lsst_y1_3x2pt.py` and
  `roman_real_3x2pt.py`;
- the EE spectra of `roman_fourier_3x2pt.py` come from
  `C_ss_tomo_limber`, Limber at every multipole, although its archive
  records `mean_adopt_limber_ss` 0;
- the two DES scripts with shear rows, `des_y3_6x2pt_n.py` and
  `des_y3_6x2pt_cmb.py`, replace the value with 1, Limber at every
  multipole, as the DES likelihoods do.

The values copy Table 1 of the Roman real-space tests in Cocoa, which
does not list the two shear keys `nonlimber_tolerance_ss` and
`adopt_limber_ss`. They are a starting point for the standalone means,
and they do not replace the tested MCMC settings of the Cocoa projects.
[Named accuracy settings](../../STANDALONE.md#named-accuracy-settings)
explains the three columns, the two shear keys, why the `post`
non-Limber cap of 800 is provisional and why `post` uses
`fastpt_refinement` 2.

# A complete walk-through <a name="walkthrough"></a>

This section follows `roman_fourier_3x2pt.py` from the shell to the
saved archive. The other scripts behave the same way.

**Step :one:** Generate the archive once. If the quick start already
created `roman_fourier.npz`, continue with Step :two:. Otherwise run the
following command from the checkout root.

```bash
python python/examples/roman_fourier_3x2pt.py --threads 4 --output roman_fourier.npz
```

**Step :two:** Read the printed summary. The script checks the retained
covariance by factoring it as $`C = L L^{\mathsf T}`$ with a
lower-triangular matrix $`L`$. For a symmetric covariance, a successful
Cholesky factorization confirms positive definiteness at the working
precision. The script then prints the number of rows before and after
cuts for each probe and the first retained prediction with its one-sigma
uncertainty, the square root of the matching diagonal entry. A last line
confirms the positive-definite check and the retained size.

The optical scripts print separate messages for the prediction and
covariance. Cluster scripts print cumulative times for each stage.

**Step :three:** Inspect the archive. The archive stores the uncut arrays,
so another selection needs no recomputation. `result.files` lists every
key. The following keeps the rows that the saved mask retains:

```python
import numpy as np

with np.load("roman_fourier.npz", allow_pickle=False) as result:
    keep = result["mask"]
    d = result["signal"][keep]
    C = result["covariance"][np.ix_(keep, keep)]
    print(result["probe"][keep][0], d[0], np.sqrt(C[0, 0]))
    np.linalg.cholesky(C)
```

`np.ix_(keep, keep)` selects every pair of retained rows, so the kept
rows keep their correlations; indexing `C[keep, keep]` instead would
return only the diagonal.

**Table 4.** Common archive keys and scale coordinates.

| Key | Content |
| --- | --- |
| `signal` | the full uncut prediction, one entry per measurement |
| `covariance` | the full covariance matrix over the same entries, omitted for DES 3PCF |
| `mask` | boolean; True marks the entries the survey's scale cuts keep |
| `probe` | the measurement name of each entry |
| `bins` | the bin indices or cluster field IDs for each measurement |
| `theta_arcmin` or `ell` | the angular separation or multipole for each measurement, as applicable |

Each archive records `cosmology_parameter` and `cosmology_value` along
with survey inputs such as redshift tables, densities and bin edges.
LSST Y1, Roman and the cluster scripts save `gaussian`, `ssc` and `cng`
separately. Their sum is the saved `covariance`.

All six scripts with a covariance also save the numerical settings of
the mean (Table 3) as flat scalar keys: `mean_settings_key` and
`mean_<field>`, such as `mean_accuracy_boost`, `mean_lmax_nonlimber`
and `mean_kmax`. The cluster archives also store the magnification
coefficient as `cluster_magnification`. With `--fisher` the archive
also holds the forecast in keys that start with `fisher_`
([the forecast section](#fisher)).

The scale coordinate varies by script: the real-space scripts store
`theta_arcmin`, the Fourier Roman script stores `ell`, and the CMB
script stores both, with `NaN` marking the coordinate a row does not
use. Cluster count rows, which have no angular coordinate, carry 0.0 in
`theta_arcmin`. The aperture script stores three source bins per entry
in `bins`, one per leg of the third moment.

Cluster scripts store global field IDs in `bins`. The saved
`field_type`, `field_redshift_bin` and `field_richness_bin` arrays
decode them. A `bins` index of -1 marks a slot without a tomographic
bin: the CMB lensing field and the second index of each count row.

**Step :four:** Try a tighter selection. The saved mask is one analysis
choice, not part of the data. A useful first variation is a tighter
galaxy scale cut built from the stored coordinates:

```python
import numpy as np

with np.load("roman_fourier.npz", allow_pickle=False) as result:
    tighter = (result["probe"] == "EE") | (result["ell"] < 1000)
    for name in np.unique(result["probe"]):
        rows = result["probe"] == name
        print(name, np.count_nonzero(rows & tighter), "of", rows.sum())
    C = result["covariance"][np.ix_(tighter, tighter)]
    print("Retained covariance:", C.shape)
    np.linalg.cholesky(C)
```

Lowering the galaxy multipole limit from the script's 2000 to 1000
removes rows only from gE and gg. The covariance dimension shrinks with
the retained rows, and the factorization confirms the submatrix stays
positive definite. No observed survey data or estimated likelihood is
implied by this variation.

## Plot a forecast or redraw it from disk <a name="plots"></a>

Use the same script that generated the archive. After the quick start
you can make a PDF version of the five Roman Fourier figures.

```bash
python python/examples/roman_fourier_3x2pt.py --from-npz roman_fourier.npz --plots plots --plot-format pdf
```

`--from-npz` loads the stored prediction, covariance and cuts, and the
forecast when the archive holds one. It skips CAMB and the survey
calculation. Use it in place of `--output`. It refuses `--settings` and
`--fisher`, because the archive already fixes both.
Each file starts with the script name, so the seven surveys can share one
directory. Choose a fresh directory to repeat an existing set in the same
format. PNG is the default. Both formats work without a display.

The correlation matrix uses the retained measurements in their original
order. DES 3PCF draws only the aperture moments. LSST Y1, Roman and
the cluster scripts also show the Gaussian, SSC
and cNG terms divided by the same total standard deviations. The three
maps add to the correlation matrix, including its negative entries.

Each curve shows a single fiducial prediction. The notebook plotters draw the full
optical prediction, including the scales removed by the mask. A panel
marked `excluded` has no entry for that lens–source pair. On panels
sharing a logarithmic axis, divide by the printed $`\alpha`$ to
recover the quantity in the axis label. Absolute-value signs denote
magnitudes. The archive keeps the original signed values.

On the cluster plots, points mark retained measurements. Their
vertical bars show the square root of the corresponding covariance
diagonal, as do the bars on CMB bandpowers.
All these points are forecasts at the model mean.

## Compare CAMB and CosmoLike with --debug <a name="debug"></a>

`--debug` saves the CAMB tables of each installation, with a comparison
of CAMB and CosmoLike at the same redshifts, in a separate `.npz` file.
The forecast archive of `--output` never contains these arrays. With no
filename, the file is `<script>_debug.npz` in the current folder. The
option needs a new CAMB calculation, so the script refuses it together
with `--from-npz`.

**Step :one:** Compute the Roman real-space forecast with the comparison
archive.

```bash
python python/examples/roman_real_3x2pt.py --threads 4 --debug roman_real_debug.npz
```

The script prints CAMB and CosmoLike values of the growth factor
$`D(z)`$ and the comoving distance $`\chi(z)`$ near $`z=0.25`$, 0.5 and
1, once for the mean and once for the covariance.

**Step :two:** Read the largest differences from the archive.

```python
import numpy as np

with np.load("roman_real_debug.npz", allow_pickle=False) as debug:
    for label in ("mean", "covariance"):
        chi = debug[f"{label}_chi_camb"] - debug[f"{label}_chi_cosmolike"]
        growth = debug[f"{label}_D_camb"] - debug[f"{label}_D_cosmolike"]
        print(label, np.abs(chi).max(), np.abs(growth).max())
```

Each key is the label of its installation, an underscore and a name:
`mean` and `covariance` in the survey scripts, `fiducial` in the two
LSST demonstrations. The names are those of the ten native tables
(`z_1D`, `chi`, `G`, `z_G`, the power tables and `omegan2`), `omegam`,
`omegab`, `H0`, `dz_dchi`, `omega_m_z`, `sigma8` and the comparison
arrays `comparison_z`, `D_camb`, `D_cosmolike`, `chi_camb` and
`chi_cosmolike`.

Distances are in Mpc/h and both growth factors are normalized to one at
$`z=0`$. The two sides should agree to rounding error. DES 3PCF compares
distances on the 129 line-of-sight nodes of its native model, which
owns its radial model: an independent natural cubic spline through the
CAMB distances gives the CAMB values there, and no `D_cosmolike` is
saved. The Fisher demonstration records the fiducial cosmology only,
not the CAMB runs of its derivatives.

## Change the settings and add a Fisher forecast <a name="fisher"></a>

`--settings mcmc`, `post` or `fisher` selects the numerical settings of
the mean (Table 3), `mcmc` by default. The covariance keeps its own
settings and fiducial model, so only the mean changes between the three
names. The DES 3PCF script takes no `--settings`
([its note](#des_3pcf) explains why).

**Step :one:** Compute the LSST Y1 example at the `post` settings.

```bash
python python/examples/lsst_y1_3x2pt.py --threads 8 --settings post --output lsst_y1_post.npz
```

`--fisher` adds a Fisher forecast of the optical 3x2pt rows: cosmic
shear, galaxy–galaxy lensing and galaxy clustering. Five scripts accept
it. `des_y3_4x2pt_n.py` has no shear rows, so it shares the forecast of
`des_y3_6x2pt_n.py`. The forecast always differentiates at the `fisher`
settings, whatever `--settings` gives the mean, and it uses the
covariance of the archive. It runs CAMB again at every step of the seven
cosmological parameters, so it takes much longer than the mean.

**Step :two:** Compute the LSST Y1 example with the forecast and draw
its figures, the Fisher triangle included.

```bash
python python/examples/lsst_y1_3x2pt.py --threads 8 --settings fisher --fisher --output lsst_y1_fisher.npz --plots plots_fisher
```

**Step :three:** Redraw the correlation matrix and the Fisher triangle
from the archive, without CAMB.

```bash
python python/examples/lsst_y1_3x2pt.py --from-npz lsst_y1_fisher.npz --plots replot
```

## What the Fisher forecast computes <a name="fisher_details"></a>

**The varied parameters.** In this order:

- the seven cosmological parameters `As_1e9` ($`10^9 A_s`$), `ns`,
  `H0`, `omegab` ($`\Omega_b`$), `omegam` ($`\Omega_m`$), `w`
  ($`w_0`$) and `w0pwa` ($`w_0 + w_a`$);
- the linear bias $`b_1`$ of each lens bin;
- the NLA amplitude $`A_1`$ and its redshift exponent $`\eta_1`$;
- the shifts of the redshift distributions;
- the shear calibration $`m`$ of each source bin.

Point masses stay fixed at zero. Table 5 lists the nuisance parameters
and priors of each script. Every forecast uses the same cosmological
boxes: `As_1e9` 1 to 3.5, `ns` 0.89 to 1.04, `H0` 55 to 85, `omegab`
0.03 to 0.07, `omegam` 0.2 to 0.475, `w` −2 to −0.01 and `w0pwa` −3 to
−0.4, with the cut $`\Omega_b h^2 < 0.035`$. Here $`h`$ is `H0`/100.

**Table 5.** The nuisance parameters of each forecast. The redshift
shifts and $`m`$ have Gaussian priors of width σ, centered at their
fiducial values; $`A_1`$ has the box −5 to 5.

| Script | Lens, source bins | $`b_1`$ box | Redshift-shift σ | $`m`$ σ | $`\eta_1`$ prior |
| --- | --- | --- | --- | --- | --- |
| `lsst_y1_3x2pt` | 5, 5 | 0.8 to 3 | lens 0.005, source 0.002 | 0.005 | box −5 to 5 |
| `roman_real_3x2pt` | 8, 8 | 0.4 to 4 | 0.002, one shift per bin for lenses and sources | 0.005 | box −5 to 5 |
| `roman_fourier_3x2pt` | 8, 8 | 0.8 to 3 | 0.002, one shift per bin for lenses and sources | 0.005 | box −5 to 5 |
| `des_y3_6x2pt_n` | 6, 4 | 0.8 to 3 | lens 0.007, 0.011, 0.006, 0.006, 0.01, 0.01; source 0.018, 0.013, 0.006, 0.013 | 0.008, 0.013, 0.009, 0.012 | Gaussian, σ = 3 |
| `des_y3_6x2pt_cmb` | 4 active of 6, 4 | 0.8 to 3 | lens 0.007, 0.011, 0.006, 0.006; source 0.018, 0.015, 0.011, 0.017 | 0.0091, 0.0078, 0.0076, 0.0076 | box −5 to 5 |

**The Fisher matrix.** The derivative matrix $`D`$ has one column per
parameter: the change of the retained optical rows per unit change of
that parameter. A five-point finite difference at the `fisher` settings
gives each column, except for $`m`$: a shear leg carries the factor
$`1+m`$, so those columns are exact. With the block $`C`$ of the archive
covariance for the same rows, $`F = D^{\mathsf T} C^{-1} D`$, and the
Gaussian priors of Table 5 are added to $`F`$.

**The triangle samples.** The figure shows $`10^9 A_s`$, $`\Omega_m`$,
$`w_0`$ and $`w_a`$. The script draws points from the Gaussian of the
full matrix $`F`$, over all varied parameters, restricted to every
prior box. It removes the points with $`\Omega_b h^2 \geq 0.035`$,
computes $`w_a = (w_0 + w_a) - w_0`$, and only then keeps the four
plotted columns. The priors of the hidden parameters therefore shape the
plotted contours too. The archive keeps 10,000 points, drawn with a
fixed seed, so a rerun draws the same points.

**The figure of merit.** FoM$`(w_0, w_a) = 1/\sqrt{\det C_{w}}`$, where
$`C_{w}`$ is the 2 × 2 block of $`F^{-1}`$ for `w` and `w0pwa`. The
change from $`(w_0, w_0 + w_a)`$ to $`(w_0, w_a)`$ has a unit Jacobian,
so the block gives the FoM of $`(w_0, w_a)`$. This is the unbounded
Gaussian FoM: it includes the Gaussian priors, but not the boxes or the
$`\Omega_b h^2`$ cut, which act only on the triangle samples.

**Table 6.** The `mcmc` and `fisher` means against the `post` mean, and
the forecast of each script.

| Script | `mcmc` | `fisher` | Parameters / rows / FoM |
| --- | ---: | ---: | ---: |
| `des_y3_4x2pt_n` | 0.01619663 | 0.00208174 | see `des_y3_6x2pt_n` |
| `des_y3_6x2pt_cmb` | 0.00174935 | 0.00011085 | 25 / 635 / 2.128880 |
| `des_y3_6x2pt_n` | 0.01854267 | 0.00345538 | 29 / 568 / 2.542435 |
| `lsst_y1_3x2pt` | 0.00973092 | 0.00166780 | 29 / 959 / 9.803667 |
| `roman_fourier_3x2pt` | 0.03491897 | 0.02690383 | 33 / 1359 / 63.933470 |
| `roman_real_3x2pt` | 0.02459906 | 0.01184250 | 33 / 1950 / 39.119585 |

- The `mcmc` and `fisher` columns give
  $`\Delta\chi^2 = (d - d_{\rm post})^{\mathsf T} C^{-1} (d - d_{\rm post})`$
  over all rows that the mask keeps. Here $`d`$ is the mean at that
  setting, $`d_{\rm post}`$ the mean at `post` and $`C`$ the script's
  covariance, which was identical byte for byte in the runs compared.
  All values lie below the limit 0.2 of the Roman tests.
- The last column gives the number of varied parameters, the number of
  retained optical 3x2pt rows in the forecast and the unbounded Gaussian
  FoM$`(w_0, w_a)`$.

No timing comparison of the three settings was run on these examples.
The cost ratio in
[Named accuracy settings](../../STANDALONE.md#named-accuracy-settings)
is an earlier estimate from the Roman tests.

# The synthetic ingredients shared by every script <a name="ingredients"></a>

The predictions use flat $`\Lambda`$CDM with a neutrino mass of
0.06 eV. `cosmology_parameter` and `cosmology_value` record the point.
The two-point means use the CAMB controls of the named setting
(Table 3): `mean_parameters` in `_synthetic_optical.py` passes its name as
`settings=` to `cl.run_camb`, with its effective `kmax`. At `mcmc` these
are `explicit_accuracy=True` with CAMB's own boost
`CAMBAccuracyBoost=1.05`, `lAccuracyBoost=1`, `k_per_logint=10` and
HMCode2020. The optical and cluster halo covariances use a separate
massless-neutrino calculation, with CAMB power through 20/Mpc
(`covariance_camb_parameters`). Read `covariance_cosmology_value` for
its fiducial parameters.

At `mcmc` every two-point mean uses native tables up to multipole
100,000, the non-Limber cap 225 and integration level 0 (Table 3 gives
the other settings). Roman Fourier evaluates bands up to multipole
4,000. The table gives the number of retained measurements for these
analytic catalogs. The original project catalogs can yield different
counts under the same physical scale cuts.

| Prediction | Retained / full |
| --- | ---: |
| LSST Y1 | 959 / 1,560 |
| Roman Real | 1,950 / 2,115 |
| Roman Fourier | 1,359 / 1,485 |
| DES 4x2pt + N | 898 / 1,872 |
| DES 6x2pt + N | 1,434 / 2,812 |
| DES × Planck | 738 / 1,809 |
| DES 3PCF, see the [triangle selection](#des_3pcf) | 80 / 80 |

**The Smail parent sample.** Galaxy samples start from the Smail parent
density $`n(z) \propto z^2 \exp[-(z/z_0)^\alpha]`$: the $`z^2`$ rise
reflects the growing volume nearby, the peak redshift scales with
$`z_0`$, and $`\alpha`$ controls the high-redshift tail.
`smail_tomographic_nz` in
[analytic_nz.py](../cosmolike_core/analytic_nz.py) implements it
and documents its arguments.

**Photometric scatter.** A galaxy at true redshift $`z`$ is observed at
a photometric redshift drawn from a Gaussian with mean $`z`$ and width
$`\sigma_{z0}(1+z)`$. Tomographic bins select on the photometric value,
so each bin's true-redshift distribution $`n_i(z)`$ gains smooth tails
that overlap its neighbors.

**Normalization and surface density.** Each galaxy $`n_i(z)`$ is
normalized to integrate to one: it carries only the shape of the bin
along the line of sight, which weights the signal kernels. How many
galaxies the bin holds is a separate input, the surface density
$`\bar n_i`$ in galaxies per square arcminute.

For fixed galaxy distributions, the densities set the white noise,
$`1/\bar n`$ for positions and $`\sigma_\epsilon^2/\bar n`$ for
shapes, where $`\sigma_\epsilon`$ is the dispersion of intrinsic
galaxy ellipticities per shear component. These formulas use densities
per steradian. The scripts convert from arcminutes through the
covariance helpers or an explicit area conversion. See
[galaxy counts, shape noise and the footprint](../../cosmolike/covariances/README.md#noise).

**Footprint versus scale cut.** The footprint is the observed sky area.
At fixed galaxy density, a larger area usually reduces the variance
of a two-point correlation estimate because it supplies more modes
and galaxy pairs. For absolute cluster counts, the expected count and
its Poisson variance both grow with area. The fractional uncertainty
from Poisson noise falls as the inverse square root of the count.

A scale cut instead removes entries from the finished data vector, and
the scripts store it as the boolean `mask` without recomputing
anything. The footprint is a property of the synthetic survey; the
scale cut is a property of the analysis.

**The three covariance terms.** The Gaussian term pairs two-point
functions of the fields and their noise. The super-sample term (SSC)
comes from matter fluctuations larger than the footprint modulating
everything inside it. The connected non-Gaussian term (cNG) comes from
the connected four-point function of nonlinear matter. The
[covariance guide](../../cosmolike/covariances/README.md) derives all
three; Table 7 records which terms each example computes and in which
approximation, as its script sets them.

**Table 7.** The covariance terms of each example.

| Script | Gaussian | SSC | cNG |
| --- | --- | --- | --- |
| `lsst_y1_3x2pt.py`, `roman_real_3x2pt.py`, `roman_fourier_3x2pt.py` | non-Limber galaxy spectra, zero intrinsic alignment | halo model, Limber, linear bias | halo model, Limber, linear bias |
| `des_y3_4x2pt_n.py`, `des_y3_6x2pt_n.py` | non-Limber galaxy and cluster spectra with redshift-space distortions, Poisson count variance, zero intrinsic alignment | included; the count–spectrum cross covariance uses SSC only | biased matter trispectrum, with limited cluster terms the archive records |
| `des_y3_6x2pt_cmb.py` | non-Limber galaxy clustering, NLA (nonlinear alignment) intrinsic alignments, common-footprint $`f_{\rm sky}`$ (observed sky fraction) approximation | omitted | omitted |
| `des_3pcf.py` | vector only | omitted | omitted |

# Notes on each survey <a name="notes"></a>

## LSST Y1 real space (`lsst_y1_3x2pt.py`) <a name="lsst_y1"></a>

The lens and source distributions have different Smail parameters and
photometric scatter. Five bins of each sample give 15 distinct source
pairs, 25 galaxy–shear pairs and five clustering auto-correlations.
Measuring both $`\xi_+`$ and $`\xi_-`$ therefore gives
$`(2\times15+25+5)\times26=1560`$ entries. The M1 mask retains 959.

Each shear leg of a prediction carries a factor $`1+m_i`$. A shear pair
gets two factors, a galaxy–shear pair gets one, and clustering gets none.
The example also applies the lens and source redshift shifts at the
project's evaluation point. The covariance uses the unshifted analytic
catalogs and zero intrinsic alignments.

```bash
python python/examples/lsst_y1_3x2pt.py --threads 8 --output lsst_y1.npz --plots plots
```

![LSST Y1 shear correlations for the fifteen source pairs.](figures/lsst_y1_3x2pt_xi_plus.png)

The correlation matrix divides each covariance entry by the two
standard deviations, $`C_{ij}/\sqrt{C_{ii}C_{jj}}`$, so its entries lie
between −1 and 1. Its blocks follow the probes of the retained vector.

![LSST Y1 correlation matrix of the 959 retained measurements, with blocks for both shear correlations, tangential shear and galaxy clustering.](figures/lsst_y1_3x2pt_correlation.png)

The forecast varies 29 parameters (Tables 5 and 6). The triangle shows
four of them after the prior cuts on all 29.

![LSST Y1 Fisher forecast of 10^9 A_s, Omega_m, w0 and wa at the fisher settings, after the prior cuts.](figures/lsst_y1_3x2pt_fisher.png)

## Roman-like real space (`roman_real_3x2pt.py`) <a name="roman_real"></a>

The data vector holds the two cosmic-shear correlations $`\xi_+`$ and
$`\xi_-`$, the tangential shear $`\gamma_t`$ and the angular clustering
$`w`$ in 15 logarithmic annuli from 2.5 to 250 arcminutes, for eight
lens and eight source bins split from one Smail parent over 2415 square
degrees. The prediction uses the nonlinear alignment model with
amplitude 0.6 and redshift exponent −1.5. Cosmic shear and both galaxy
probes use FKEM below the non-Limber cap, with the early-exit
tolerances of the named setting.

The scale cut is physical. A fixed proper separation of 1.5 Mpc/h
subtends the angle $`\theta = 1.5\,{\rm Mpc}/h \,/\, D_A(\bar z)`$ at a
lens bin's mean redshift $`\bar z`$, where $`D_A`$ is the angular
diameter distance and $`h`$ is the dimensionless Hubble constant (see
[the units FAQ](../../README.md#units)).

The angular diameter distance reaches a maximum and then decreases at
high redshift. The script therefore evaluates the cut separately for
each lens bin for $`\gamma_t`$ and $`w`$: the minimum angle shrinks
across the lower bins and rises slightly again in the two
highest-redshift bins. The script keeps every shear–shear angle.

Three (lens, source) pairs whose sources sit mostly in front of their
lenses are omitted from the measured $`\gamma_t`$ list; their spectra
still enter the covariance of the retained pairs.

![Roman real-space correlation matrix after cuts, with blocks for both shear correlations, tangential shear and galaxy clustering.](figures/roman_real_3x2pt_correlation.png)

The off-diagonal blocks show why the probes must be analyzed jointly.
The first block alone contains 36 source pairs times 15 angles.

The forecast varies 33 parameters, with one redshift shift per bin
shared by the lens and source samples (Table 5).

![Roman real-space Fisher forecast of 10^9 A_s, Omega_m, w0 and wa at the fisher settings, after the prior cuts.](figures/roman_real_3x2pt_fisher.png)

## Roman-like Fourier space (`roman_fourier_3x2pt.py`) <a name="roman_fourier"></a>

The MCMC likelihood evaluates shear EE, galaxy–shear gE and
clustering gg at the centers of 15 logarithmic bands from 30 to 4000.
For zero-based bin $`i`$, the center is
$`\ell_i = 30\,(4000/30)^{(i+1/2)/15}`$. The archive stores these
values in `ell`. The covariance uses the associated integer bands
in `band_edges` and counts modes with weights $`2\ell+1`$.

The mean uses the same named settings as the real-space scripts
(Table 3); Fourier space has no setting of its own. At `mcmc` CAMB
supplies power through 10/Mpc and the power-table redshift refinement
is 1. Table 6 compares this mean with the `post` mean.

The galaxy cut differs from the shear cut because high multipoles of
gE and gg probe small scales where the linear galaxy bias used here
stops being adequate, while the shear spectrum follows the
better-modeled matter power. The script keeps every EE band and
discards the gE and gg rows whose geometric band center reaches
multipole 2000. Nine (lens, source) pairs with little lensing signal
are omitted from gE.

![Eight Roman clustering spectra with one panel per lens redshift bin.](figures/roman_fourier_3x2pt_clustering.png)

Each panel shows a different lens bin. The last two bands have centers
above the galaxy cutoff. All eight lens bins retain the same 13 multipoles.

![Roman Fourier correlation matrix of the 1,359 retained measurements, with blocks for EE, gE and gg.](figures/roman_fourier_3x2pt_correlation.png)

The forecast varies the same 33 parameters as in real space, except
that the bias box is 0.8 to 3 (Table 5).

![Roman Fourier Fisher forecast of 10^9 A_s, Omega_m, w0 and wa at the fisher settings, after the prior cuts.](figures/roman_fourier_3x2pt_fisher.png)

## DES clusters, 4x2pt + N (`des_y3_4x2pt_n.py`) <a name="des_4x2pt"></a>

Over 4143 square degrees, the retained probes are cluster counts N,
galaxy clustering $`w_{gg}`$ in the three lens bins matched to the
cluster redshifts, cluster–galaxy clustering $`w_{cg}`$,
cluster–cluster clustering $`w_{cc}`$, and cluster lensing, in three
cluster redshift bins and four richness bins, giving 12 count entries.

Richness $`\lambda`$ is the observed number of member galaxies, used as
the mass proxy: a lognormal relation with four parameters (amplitude,
mass slope, scatter, redshift slope) connects halo mass and redshift to
the distribution of observed richness. See
[the selection section of the cluster guide](../../cosmolike/cluster_data_vector/README.md#selection).

Each count entry is the expected absolute number of clusters in one
richness–redshift bin over the footprint: a dimensionless number, not a
density, and its Gaussian variance is the predicted count itself, the
Poisson value. The script deliberately does not normalize the cluster
redshift selection; normalizing it like a galaxy distribution would
change the predicted abundance. The halo abundance times the volume per
unit redshift times the selection integrates to a count. See
[the counts section](../../cosmolike/cluster_data_vector/README.md#counts).

The cluster and galaxy cuts use comoving distance. A row survives when its angle
times the comoving distance to the sample's mean redshift exceeds
8 Mpc/h for $`w_{gg}`$ and $`w_{cg}`$, 16 Mpc/h for $`w_{cc}`$, and 2 Mpc/h for cluster
lensing from sources behind the cluster bin.

Cluster lensing uses the Y transform, which suppresses the poorly
resolved inner halo profile. The Y value at the outermost radius is
identically zero by construction, so the mask excludes those 48 null
entries (one per cluster category and source bin), and any selection
you build yourself must keep them excluded before factorizing or
inverting. See
[the Y-transform section](../../cosmolike/cluster_data_vector/README.md#ytransform).

`des_y3_4x2pt_n.py` selects the measured rows and both covariance axes
before saving the archive. The archive includes localized cluster
lensing and keeps the three lens bins matched to the cluster sample.
The filenames use the `des_y3` prefix: both scripts model DES Y3-like
data, with the fiducial and survey parameters of the `des_cluster`
project's synthetic likelihood.

The predicted signals include volume-weighted cluster kernels,
magnification and scale-dependent cluster selection. The supported
halo covariance uses abundance weighting and omits magnification and
the selection correction. The archive records those approximations
in `omitted_covariance_terms`.

![Expected counts and forecast errors across four richness intervals and three redshift bins.](figures/des_y3_4x2pt_n_counts.png)

Each panel corresponds to one cluster redshift interval. Each step
spans a richness interval and gives the expected number of clusters
in that interval. The errors include Poisson noise and SSC.

![DES Y3-like 4x2pt + N correlation matrix of the 898 retained measurements, with blocks for galaxy, cluster–galaxy and cluster–cluster clustering, counts and cluster lensing.](figures/des_y3_4x2pt_n_correlation.png)

This script has no `--fisher` option. Its data vector has no shear, so
it shares the optical 3x2pt forecast of
[`des_y3_6x2pt_n.py`](#des_6x2pt).

## DES clusters, 6x2pt + N (`des_y3_6x2pt_n.py`) <a name="des_6x2pt"></a>

Both cluster scripts project the same joint covariance. The 6x2pt + N
archive adds cosmic shear $`\xi_\pm`$ and galaxy–galaxy lensing
$`\gamma_t`$. It also keeps $`w_{gg}`$ in all six lens bins. Changing
the scale mask in the 4x2pt + N archive cannot restore the missing
measurements.

The DES per-source-pair angular cuts apply to
$`\xi_\pm`$, and $`\gamma_t`$ keeps comoving separations above 6 Mpc/h.
The joint matrix includes cross-correlations between clusters and shear.
Both cluster scripts compute the mean at the named setting of
`--settings` (Table 3), except that they fix `adopt_limber_ss` at 1:
the shear rows of the mean use Limber at every multipole, as in the
des_cluster likelihoods.

![The ten distinct source pairs in the DES-like shear correlation.](figures/des_y3_6x2pt_n_xi_minus.png)

Read the pair labels starting at one. Each panel shows the full
$`\theta\,\xi_-`$ curve on its own vertical scale. To see which angles
enter the analysis, select `xi_minus` in the archive and apply `mask`.

![DES Y3-like 6x2pt + N correlation matrix of the 1,434 retained measurements, with blocks for the optical probes, the cluster probes and the counts.](figures/des_y3_6x2pt_n_correlation.png)

The forecast uses the 568 retained optical 3x2pt rows: $`\xi_\pm`$,
$`\gamma_t`$ and $`w_{gg}`$. The cluster rows and their covariance with
the optical rows do not enter. The fiducial NLA amplitude is
$`A_1 = 0`$. The redshift exponent $`\eta_1`$ only changes how that
amplitude evolves with redshift, so at $`A_1 = 0`$ the mean does not
depend on $`\eta_1`$ and its derivative is zero. A Gaussian prior of
width 3 on $`\eta_1`$, centered at 0, keeps the Fisher matrix
invertible. Point masses stay fixed at zero.

![DES Y3-like 6x2pt + N Fisher forecast of 10^9 A_s, Omega_m, w0 and wa from the optical 3x2pt rows, at the fisher settings, after the prior cuts.](figures/des_y3_6x2pt_n_fisher.png)

## DES Y3-like optical and CMB lensing (`des_y3_6x2pt_cmb.py`) <a name="des_cmb"></a>

Six lens bins and four source bins are joined with the CMB lensing
convergence $`\kappa`$. The convergence is the isotropic part of the
lensing distortion: the magnification is $`\mu \approx 1 + 2\kappa`$ to
first order, and $`\kappa`$ is proportional to the lensing-weighted
projected matter density toward the last-scattering surface.

The three additional probes are galaxy–$`\kappa`$ and shear–$`\kappa`$
correlations in real space and the $`\kappa\kappa`$ auto power in nine
noise-debiased bands between multipoles 8 and 400. The two cross
probes read a filtered map: multipoles 8 through 2048 with a Gaussian
beam of 7 arcminutes full width at half maximum.

**Synthetic windows.** The pixel filter approximates a square HEALPix
pixel at NSIDE 1024 by a Gaussian of the same second moment. The nine
auto bands use the PR4 boundaries with normalized mode counts inside
each band. The measured response has contributions outside the nominal
bands and a primary-CMB correction. Here the offsets are zero. The
archive saves `cmb_pixel_window`, `cmb_cross_filter`, `cmb_band_operator`
and `cmb_band_offset` so you can inspect that choice.

The CMB reconstruction noise is a synthetic analytic curve with a broad
minimum at intermediate multipoles and rising noise at high multipoles.
In a Gaussian covariance, this noise enters only when two convergence
fields are paired, so only the blocks where both observables contain
$`\kappa`$ carry it. For example, the covariance of galaxy–$`\kappa`$
with galaxy clustering contains just one $`\kappa`$ field and has no
reconstruction-noise contribution. See
[the CMB-lensing guide](../../cosmolike/cmb_data_vector/README.md).

The prediction uses FKEM for galaxy clustering, Limber for the other
probes, magnification and NLA intrinsic alignments. The covariance
is Gaussian with a common-footprint
$`f_{\rm sky}`$ approximation; SSC and cNG are omitted. The map filter
makes the smallest uncut real-space bins nearly redundant, so only the
scale-cut covariance is meant for inversion. As in the DES Y3 × Planck
baseline with MagLim lenses (the DES magnitude-limited lens sample),
the galaxy cuts grow toward low redshift and the two highest lens bins
are masked from all galaxy observables.

![DES-like galaxy and shear correlations with CMB convergence and nine convergence bandpowers.](figures/des_y3_6x2pt_cmb_cmb_lensing.png)

The first two panels multiply the signed correlations by the angle
in arcminutes. Colors distinguish redshift bins. The galaxy panel shows
all six model curves, including bins 5 and 6 that the mask removes.
The last panel shows the noise-debiased convergence power against multipole.

![DES Y3-like correlation matrix of the 738 retained measurements, with blocks for the optical probes and the three CMB-lensing probes.](figures/des_y3_6x2pt_cmb_correlation.png)

The covariance is Gaussian only, without SSC or cNG. The forecast uses
the 635 retained optical 3x2pt rows: $`\xi_\pm`$, $`\gamma_t`$ and
$`w`$. Only lens bins 1 to 4 are active. The mask removes bins 5 and 6
from all galaxy observables, so their bias and redshift shift have zero
derivatives and stay fixed; varying them would make the Fisher matrix
singular. Point masses stay fixed at zero.

![DES Y3-like Fisher forecast of 10^9 A_s, Omega_m, w0 and wa from the optical 3x2pt rows with lens bins 1 to 4, at the fisher settings, after the prior cuts.](figures/des_y3_6x2pt_cmb_fisher.png)

## DES-like third-order aperture mass (`des_3pcf.py`) <a name="des_3pcf"></a>

The aperture mass $`M_{\rm ap}(R)`$ integrates lensing convergence
against a compensated circular filter of scale $`R`$. The observable
is its third moment
$`\langle M_{\rm ap}^3 \rangle`$, which measures the non-Gaussianity of
the lensing field. Four source samples and four radii (7, 14, 25 and 40
arcminutes, equal on all three legs) give 80 entries over 4143 square
degrees.

The example uses the DES side-angle-side triangle selection.
Two sides are drawn from 20 logarithmic bins between 0.5 and 80 arcmin.
Each side must have a lower bin edge of at least 8 arcmin. This leaves
nine side bins and 63 opening angles. The aperture radii and the
triangle sides play different roles. In particular, the 7 arcmin
aperture remains in the vector.

CAMB supplies the matter power in place of the project's emulator.
It runs once on the project's own grid, 125 redshifts from 0 to 3.1
and 256 wavenumbers from $`10^{-5}`$ to $`10^{3}\,h/\mathrm{Mpc}`$,
passed to `cl.run_camb` as a `cl.TableGrids`. The tables go straight to
a native three-point model that owns them and its line-of-sight grid;
the script never calls `cl.set_cosmology`. The example has no
covariance, so it installs this one model only.

The native BiHalofit and three-point projection use the DES numerical
grids with analytic source samples and zero intrinsic alignments. The
spin transform gives 20 distinct source triplets times four radii.
Read `signal` as a 20 by 4 array. This example reports the vector
alone because a full-aperture covariance integrates over triangles
excluded by the DES measurement.

The script takes neither `--settings` nor `--fisher`. The named
settings come from two-point tests and include no three-point
controls, and without a covariance there is no Fisher forecast.

```bash
python python/examples/des_3pcf.py --threads 8 --output aperture.npz --plots plots
```

![Third aperture moments for twenty source triplets at all four radii.](figures/des_3pcf_aperture.png)

Each panel has its own vertical range. Read the power of ten above
the panel before comparing amplitudes.

# Two LSST demonstrations <a name="lsst_demos"></a>

Two more scripts use the analytic LSST Y1 samples to illustrate
calculations outside the survey archives. They print their results and
write no forecast archive or figure, so `--output`, `--from-npz` and
`--plots` do not apply, and neither do `--settings` and `--fisher`.
`--debug` works as in the survey scripts, with
the label `fiducial` (see [the comparison archive](#debug)). Use
[`lsst_y1_3x2pt.py`](#lsst_y1) for the observable of the project's MCMC
likelihood.

`lsst_y1_fourier_cl_and_fisher.py` evaluates Fourier spectra and a
Fisher forecast of ten parameters with a fixed covariance.
`lsst_y1_cfastpt_and_3pcf.py` imports its survey setup from that file,
prints C-FAST-PT and halo-model diagnostics, and projects a BiHalofit
bispectrum for one source triplet. Both need the `camb` extra. The
three-point script also needs the native BiHalofit extension. Run the
commands from the checkout root.

**Step :one:** Evaluate the spectra with tidal alignment and tidal
torquing (TATT).

```bash
python python/examples/lsst_y1_fourier_cl_and_fisher.py --mode spectra --ia TATT
```

**Step :two:** Compute a Fisher forecast with the Gaussian covariance.

```bash
python python/examples/lsst_y1_fourier_cl_and_fisher.py --mode gaussian
```

**Step :three:** Repeat the forecast with the super-sample and connected
non-Gaussian terms. This mode takes the longest.

```bash
python python/examples/lsst_y1_fourier_cl_and_fisher.py --mode full
```

**Step :four:** Compute the C-FAST-PT, halo-model and three-point
example.

```bash
python python/examples/lsst_y1_cfastpt_and_3pcf.py --threads 4
```

The two forecasts use the same five-point derivatives, band operators
and fixed fiducial covariance. They keep every shear band and the
galaxy bands that end by multipole 300. If a derivative fails, the
script installs the fiducial cosmology, bias and alignment amplitudes
again before it stops with the error. `--limber` switches off the
non-Limber correction, and `--ell-max` and `--bands` change the bands.

The three-point script builds a full native bispectrum table, so it can
take time and memory. Its `--threads` option sets the workers of both
the projection and the table.
