# CosmoLike Core for Python

CosmoLike Core computes spectra, real-space correlation functions, analytic
covariances and three-point statistics. The Python package uses the same
native kernels as Cocoa. Its examples are scripts in a checkout of the source
repository. They generate analytic redshift distributions and run without a
Cocoa project, data files, Cobaya or `start_cocoa.sh`.

The package computes theory for one cosmology at a time. An MCMC analysis
needs more: the survey data vectors, masks and covariance files, the
likelihoods and the Cobaya samplers. These stay in the Cocoa projects,
which also evaluate a likelihood faster inside a chain (see "State and
units" below). Use Cocoa for chains and this package for calculations in
Python scripts and notebooks.

## Plot a prediction in a few lines

The module `cosmolike_notebook_utils.mock` computes the observables of
three built-in synthetic surveys, one function call each, in the array
layout of the notebook plotters. Install the wheel with its `camb` and
`plot` extras first (see "Install a local wheel" below). Paste each box
into a notebook cell, or save it as a script and run it with `python`.

The source and lens redshift distributions of these surveys are
synthetic. They give signals and errors of the right size for the
examples, but they are not official survey releases. Each prediction
starts a fresh native model, so it clears any model that you set up by
hand on `cl.raw`.

**Step :one:** Predict the shear correlation function ξ+ at two values
of Ω_m and plot both curves for every pair of source bins.

```python
from cosmolike_notebook_utils import mock as nw
from cosmolike_notebook_utils import plot_xi

omegam = [0.29, 0.31]
curves = [nw.xi(omegam=value) for value in omegam]
plot_xi(pm=1, xi=curves, param=omegam, colorbarlabel=r"$\Omega_m$",
        figsize=(13, 10), thetashow=[2.5, 250], wspace=0.3)
```

Each `nw.xi` call returns `(theta, xi_plus, xi_minus)` for the default
survey, `"lssty1"`: `theta` holds the 26 angular bin centers in
arcminutes, and each ξ array has the indices
`[angle, source bin, source bin]`, counted from zero.
`plot_xi(pm=1, ...)` draws θ ξ+ × 10⁴ in one panel per pair of source
bins, colored by Ω_m. In a script, pass `show=None` to receive
`(fig, axes)` and save the figure.

**Step :two:** Compute the survey covariance and plot the correlation
matrix of the measurements that the scale cuts keep.

```python
import numpy as np
from cosmolike_notebook_utils import mock as nw
from cosmolike_notebook_utils.plot_covariances import plot_correlation

data = nw.covariance(survey="lssty1")
plot_correlation(data["covariance"][np.ix_(data["mask"], data["mask"])])
```

`nw.covariance` returns the archive of the example scripts: the mean
`signal`, the `covariance` with its Gaussian, super-sample and connected
non-Gaussian terms, and `mask`, True for each measurement that the
scale cuts keep. `np.ix_(mask, mask)` selects the kept rows and the
same columns. The call computes the mean and the whole covariance, so
it takes much longer than one prediction.

### The short functions and their arguments

**Table 1.** The functions of `mock` and their first arguments.

| Function | First arguments | Returns |
| --- | --- | --- |
| `nz` | `survey="lssty1"`, the only argument | `(z, lens, sources)` |
| `xi` | `ntheta`, `theta_min_arcmin`, `theta_max_arcmin` | `(theta, xi_plus, xi_minus)` |
| `gamma_t` | the same | `(theta, gamma_t)` |
| `w_theta` | the same | `(theta, w)` |
| `C_ss_tomo_limber` | `ell` | `(C_EE, C_BB)` |
| `C_gs_tomo_limber` | `ell` | `C_gs` |
| `C_gs_tomo` | `ell`, `limber=0` | `C_gs` |
| `C_gg_tomo` | `ell`, `limber=0` | `C_gg` |
| `datavector` | `survey="lssty1"`, then keywords only | the full vector in the row order of `covariance` |
| `covariance` | keywords only: `survey`, `settings`, `threads` | the archive dictionary |
| `fisher` | keywords only: `survey`, `settings`, `threads` | the `fisher_*` arrays of the scripts' `--fisher` option |

The binning arguments default to the survey's own bins: 26 angular
bins from 2.5 to 900 arcminutes for `"lssty1"`, 15 bins from 2.5 to 250
arcminutes for `"romanreal"`. The positional order follows the Cocoa
notebook wrappers, so `nw.xi(26, 2.5, 900.0)` works as in a project
notebook. The other arguments come next, in this order:

- the cosmology, in every prediction: `omegam=0.30`, `omegab=0.04`,
  `H0=67.32` in km/s/Mpc, `ns=0.96605`, `As_1e9=2.1` (10⁹ times the
  primordial amplitude A_s), `w=-1.` and `w0pwa=None`;
- the shear terms, in `xi`, `gamma_t` and the C_ss and C_gs spectra:
  `A1`, `A2`, `BTA`, `shear_photoz_bias` and `M`;
- the lens terms, in `gamma_t`, `w_theta` and the C_gs and C_gg
  spectra: `lens_photoz_bias`, `galaxy_bias_b1`, `galaxy_bias_b2`,
  `galaxy_bias_bmag`, `galaxy_bias_b3nl` and `galaxy_bias_bk`;
- `baryon_sims=None`, or the name of a built-in hydrodynamical
  simulation, such as `"TNG100-1"`.

After them, every prediction except `datavector` takes these keywords
only: `survey="lssty1"`, `theory="camb"`, `settings="mcmc"`,
`threads=4`, `mnu=0.06` in eV, `non_linear_emul=2` and `allsims=None`.
`nw.surveys()` returns the three survey names,
`("lssty1", "romanreal", "romanfourier")`.

`datavector(survey="lssty1", *, ...)` takes the survey as its only
positional argument. After it come all the arguments of the list above
and then the same six controls, from `theory` to `allsims`; each of
them is a keyword only. It has no binning arguments: it predicts every
measurement of the survey at the survey's own angles or band centers,
before the scale cuts, in the row order of `covariance`. The `mask` and
`covariance` of that archive therefore apply to it row by row.

`nz(survey="lssty1")` returns the redshifts `z` and two tables, `lens`
and `sources`. Each table has `z` in column zero and then one n(z) per
bin, normalized to integrate to one. The three arrays are separate,
writable copies, also for the two Roman-like surveys, whose lens and
source samples share one distribution.

A nuisance argument left at `None` takes the survey's own value, or
zero when the survey has none. `galaxy_bias_b3nl=None` instead derives
b3 = b1 - 1 in each lens bin. A nonzero `galaxy_bias_bk` or
`galaxy_bias_b3nl` needs a nonzero `galaxy_bias_b2`. An argument of
another probe raises `TypeError`, for example `A1` in `w_theta`.

**The quadratic bias b2 jumps at zero.** With `galaxy_bias_b2` zero in
every lens bin, CosmoLike uses the linear bias b1 alone. A nonzero b2 in
at least one bin, even 1e-12, switches on the one-loop bias terms in all
lens bins: b2, the tidal bias bs2 = -(4/7)(b1 - 1) and the third-order
bias b3. Therefore `gamma_t`, `w_theta`, the C_gs and C_gg spectra and
`datavector` jump between b2 = 0 and a tiny b2, most at small scales.
In a figure with b2 = -1, 0 and 1, the middle curve does not lie
between the other two.
Read b2 = 0 as the linear-bias model, not as one point of the one-loop
model. The CosmoLike core works this way in every project.

### What the short functions assume

- **A fresh model per call.** Every prediction, `covariance` and
  `fisher` call resets the native model and installs its survey again.
  An invalid argument raises `ValueError` or `TypeError` before the
  reset, so it leaves your current model in place. `nz` runs neither
  CAMB nor the native code and leaves the native model alone.
- **Constant w by default.** `w0pwa` is the sum w0 + wa of the dark
  energy equation of state w(a) = w0 + wa (1 - a), with w0 = `w`. The
  default `w0pwa=None` keeps w constant (wa = 0) for any `w`. The
  Cocoa notebook wrappers default to `w0pwa=-1.0` instead, so there a
  change of `w` alone also changes wa.
- **Shear calibration included.** The returned shear predictions
  already include the shear calibration `M`, with m_i the entry of
  source bin i: ξ± and C_ss carry (1 + m_i)(1 + m_j), and γ_t and C_gs
  carry (1 + m_j) of their source bin j, as in the likelihood data
  vectors. Do not multiply by (1 + M) again. The native `cl.raw`
  functions return shear before this calibration.
- **Low multipoles without Limber.** `C_gs_tomo` and `C_gg_tomo` use
  the non-Limber calculation by default (`limber=0`) at low multipoles,
  up to the non-Limber transition: multipole 225 for `mcmc` and
  `fisher`, 800 for `post`. `limber=1` selects the Limber
  approximation. With the two real-space surveys, `xi` and the shear
  rows of `datavector` take the FKEM split of cosmic shear below the
  same transition, as the LSST Y1 and Roman likelihoods do.
  `C_ss_tomo_limber`, `C_gs_tomo_limber` and the shear rows of the
  `"romanfourier"` `datavector` use Limber at every multipole.
- **Real and Fourier space.** `xi`, `gamma_t` and `w_theta` need a
  real-space survey, `"lssty1"` or `"romanreal"`; with `"romanfourier"`
  they raise `ValueError`. The spectra need `ell` with the two
  real-space surveys. With `"romanfourier"`, `ell=None` selects its 15
  band centers from 30 to 4000.
- **CAMB by default.** `theory="camb"` computes the power spectra,
  growth and distances with CAMB. `settings` names the accuracy setting
  of the mean (see "Named accuracy settings" below).
- **Emulators on request.** `theory="emulator"` computes the same
  tables with the EMUL2 emulators instead (see "Compute the tables with
  the EMUL2 emulators" below). `covariance` and `fisher` take no
  `theory` argument and always use CAMB.
- **Import without the extension.**
  `from cosmolike_notebook_utils import mock` works without the
  standalone extension, for example in Cocoa. Only a call that computes
  something (a prediction, `covariance` or `fisher`) needs it. Without
  it, the call raises `ImportError` and points to the project's
  `cosmolike_<project>_notebook_wrappers`. `nz` works without it.

## Install a local wheel

Install the distribution as `cosmolike-core` and import it in Python with
`import cosmolike_core as cl`.

Use a fresh CPython 3.10, 3.11 or 3.12 environment. The following example
takes an already repaired wheel in `wheelhouse/` for your Python and machine.

Keep this environment separate from Cocoa. Do not install the package in
Cocoa's `cocoapy311` environment or in its `.local` folder. Start from a
clean shell, with no active conda environment and without `start_cocoa.sh`,
so that `ROOTDIR`, `PYTHONPATH`, `LD_LIBRARY_PATH` and `DYLD_LIBRARY_PATH`
are unset. The Cocoa start script sets paths that hide the packages of the
new environment. With `ROOTDIR` set, a source build would also take
libraries from Cocoa's `.local` folder.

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

The base installation accepts user-supplied cosmology tables. The `camb`
extra adds CAMB 1.x from 1.5 onward. The `plot` extra adds Matplotlib and
GetDist. The `dev` extra includes CAMB, h5py and pytest for the example tests.
The separate `cocoa-emulators` wheel computes the cosmology tables with
emulators instead of CAMB (see "Compute the tables with the EMUL2
emulators" below).
Python 3.13, NumPy 2 and CAMB 2 are outside the supported ranges.
`pyproject.toml` in the source repository lists the pip dependencies and
version bounds. The CMake guide, `python/cmake/README.md`, lists the
libraries needed to build a wheel from source.

The Linux x86-64 wheel target requires x86-64-v3 instructions, including
AVX2 and FMA. The macOS wheel workflow targets Apple Silicon on macOS 14
or newer. These instructions use a local wheel.

## OpenMP in Python

The repaired wheel includes the OpenMP runtime. A source build requires
OpenMP for both C and C++. There is no separate pip extra to enable it.

Other packages in the same environment, such as PyTorch, scikit-learn or
an OpenMP build of OpenBLAS, can bring a second OpenMP runtime. Two
runtimes in one process can crash or compete for the same cores. If that
happens, run CosmoLike in its own environment or process.

**Step :one:** Before starting Python or Jupyter, keep the linear
algebra libraries on one thread. CosmoLike distributes work across
cores inside its native calculations.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_DYNAMIC=FALSE
```

**Step :two:** Choose how many threads one calculation may use. For
example, from the root of the source repository, run the LSST Y1
spectra demonstration with eight threads on a machine with eight
available cores.

```bash
python python/examples/lsst_y1_fourier_cl_and_fisher.py --mode spectra --ia TATT --threads 8
```

All nine example scripts default to four threads. Their `--threads`
argument sets the CosmoLike thread count even when the shell has a
different `OMP_NUM_THREADS` value.

**In a script or notebook**, start a new model with the desired thread
count before loading the survey and cosmology.

```python
import cosmolike_core as cl
cl.initialize(n_threads=8)
```

To change the thread count between calculations while keeping the
current model, use the setter. Calling `initialize` again resets the
model.

```python
cl.set_omp_threads(4)
```

The count applies only inside CosmoLike's own calculations. Each native
call sets the OpenMP team to the requested count and restores the
previous OpenMP settings when it returns, also after an error. NumPy,
CAMB, PyTorch and other libraries in the same process keep their own
thread settings.

Before the first request, CosmoLike takes the first level of
`OMP_NUM_THREADS` at import. When that variable is unset or invalid, it
leaves the OpenMP runtime as it is. `cl.run_camb` and
`cl.get_camb_cosmology` apply the request again after CAMB, and
`cl.run_emulator` and `cl.get_emulator_cosmology` after the emulators,
so no extra `set_omp_threads` call is needed.

A setup function that calls `initialize` itself, such as
`setup_lsst_y1_analytic` of the LSST Y1 Fourier demonstration, starts a
new model: pass the thread count to that function. When running
several processes at once, divide the available cores among them. Some
operations are serial even with multiple workers.

## Calculate a shear spectrum

The script below needs only the installed wheel with its `camb` extra.
It builds five source bins from an analytic redshift distribution,
computes the matter power spectrum with CAMB and evaluates the Limber
shear spectra at 40 multipoles. Save it as a file and run it with
`python`, or paste it into a notebook cell.

Two calls connect CAMB to CosmoLike: `run = cl.run_camb(...)` runs CAMB
once, and `cl.set_cosmology(run)` installs its power spectra, growth
factor and distances in the native model. The script names the numerical
setting `"mcmc"` in both `cl.initialize` and `cl.run_camb` (see "Named
accuracy settings" below).

```python
import numpy as np
import cosmolike_core as cl

# Start a new native model with four OpenMP threads and the "mcmc" setting.
cl.initialize(n_threads=4, settings="mcmc")
raw = cl.raw
# Cosmic shear alone ("xi") needs only a source sample. Use nonlinear power.
raw.init_probes(possible_probes="xi")
raw.init_cosmo_runmode(is_linear=False)
# Read column zero of each n(z) matrix as sample points (zmid_convention=1)
# and interpolate linearly between them (interpolation_type=1).
raw.init_photoz_conventions(interpolation_type=1, zmid_convention=1)
# Five equal-count source bins of a Smail population, at 700 redshifts.
sources = cl.analytic_nz.smail_tomographic_nz(
    z_grid=np.linspace(0.005, 3.5, 700),
    z0=0.13,
    alpha=0.78,
    sigma_z0=0.05,
    n_equal_bins=5,
)
# Declare the number of bins, then pass the matrix [z, n_1(z), ..., n_5(z)].
raw.init_source_sample_size(5)
raw.set_source_sample(sources)
# Set up the bin pairs of the spectra from the source sample above.
raw.init_ntomo_powerspectra()
# Run CAMB for flat LCDM (w = -1) with massless neutrinos. H0 is in km/s/Mpc.
# The CAMB controls come from the same named setting.
run = cl.run_camb(
    omegam=0.3156,
    omegab=0.0492,
    H0=67.27,
    ns=0.9645,
    As_1e9=2.1,
    mnu=0.0,
    settings="mcmc",
)
# Install the power, growth and distance tables of this run.
cl.set_cosmology(run)
# 40 multipoles evenly spaced in log(ell) from 20 to 3000.
ell = np.geomspace(20, 3000, 40)
ee, bb = raw.C_ss_tomo_limber(ell)
assert np.isfinite(ee).all() and ee[0, 4, 4] > 0
print(ell[0], ee[0, 4, 4])
```

The script prints the first multipole, 20, and the positive E-mode
spectrum of the fifth source bin. The entries of `ee` and `bb` have
indices `[multipole, source bin, source bin]`. Bin indices start at zero.
The Smail parameters and the cosmology follow the LSST Y1 Fourier
demonstration. They are illustrative and do not reproduce a released
survey likelihood.

## State and units

1. Call `cl.initialize()` before every new survey, and again after an
   error interrupts a setup. Otherwise the new survey keeps the accuracy
   and model options of the previous one. It resets the two-point, CMB,
   cluster, one-loop and three-point state. Supply grid and quadrature
   controls here before loading the samples: `settings=` names a set of
   them, `"mcmc"` by default (see "Named accuracy settings" below).
   Without `n_threads`, the thread count stays as it is.
2. Configure the survey and probes on `cl.raw`. Set each sample size before
   passing its matrix with redshift in column zero and one density per
   subsequent column. Shear-only signals, shear scale cuts, CMB-shear and
   cluster-shear need only the source sample: skip the lens one. Galaxy
   probes and `raw.covariance_spectra` need both samples. Then call
   `init_ntomo_powerspectra()`. The function `setup_lsst_y1_analytic` in
   `python/examples/lsst_y1_fourier_cl_and_fisher.py` shows the order for
   a lens sample, bias, intrinsic alignments and photo-z shifts.
3. `cl.run_camb(...)` runs CAMB once for a flat universe and returns a
   read-only `CambRun`. `cl.set_cosmology(run)` installs its tables. Supply
   `H0` in km/s/Mpc and the summed neutrino mass `mnu` in eV. "CAMB
   settings, grids and boosts" below changes the accuracy, the grids and
   the nonlinear power, and installs tables computed another way.
4. Native diagnostic readers such as `raw.p_lin(k, a)` use the dimensionless
   wavenumber k × (c/H₀) and return power in units of (c/H₀)³.
   `raw.chi(a)` returns distance in units of c/H₀. Use c/H₀ = 2997.92458 Mpc/h.
   `raw.chi`, `raw.a_chi` and `raw.hoverh0` raise `ValueError` outside the
   distance table and inside a gap of it, such as z ≈ 50 to 1070 in the
   default table, where interpolation would follow a straight line.
   The FAST-PT table readers label their own units.

A `cl.raw` setter (`init_*`, `set_*`, `reset_*`) that changes the shared
model or survey marks the cached tables out of date when it returns
without an error, and so does `cl.set_cosmology`. The shared model and
survey are the cosmology, the redshift samples, the probes, the nuisance
parameters and the numerical settings. The next calculation rebuilds
the tables it needs. A setter that raises an error leaves the caches as
they were.

The following controls change neither the model nor the survey, so they
keep the cached tables:

- the logging controls `cl.raw.set_log_level_info` and
  `cl.raw.set_log_level_debug`;
- the OpenMP requests `cl.set_omp_threads`, `cl.raw.set_omp_threads` and
  `cl.raw.threepcf.set_omp_threads`;
- `cl.raw.threepcf.init_3pcf_accuracy`, which only checks the
  three-point (3PCF) accuracy controls and returns them as a dictionary.

`cl.raw.reset_cache()` makes the same mark by hand. It keeps the model,
the accuracy settings, the FAST-PT tables supplied from Python and the
3PCF baseline. Only the pip package has this function; the Cocoa survey
interfaces do not.

Because each model setter refreshes the caches, a change of one nuisance
parameter rebuilds the cached tables too. The Cocoa project interfaces
refresh only the tables that depend on the changed input, which keeps the
many nuisance steps of an MCMC chain fast. Run chains in a Cocoa project.

The cluster-galaxy functions `raw.w_cg_tomo` and `raw.C_cg_tomo_limber`
need a valid pairing of cluster and lens bins from
`raw.init_cluster_pairs`. A cluster bin without a lens match is allowed
when another cluster bin has a valid pair. After the lens sample shrinks,
call `raw.init_cluster_pairs` again if a match points past the last lens
bin. Cluster counts and the cluster-cluster and cluster-shear spectra
need no pairing. The galaxy leg of the cluster-galaxy functions uses
linear bias only: they raise `ValueError` if a lens bin carries a
nonzero b2, bK or alpha2, b2 derived from b1, a nonzero free bs2 or a
nonzero per-bin b3.

Galaxy clustering includes redshift-space distortions (RSD) by default.
This is the linear Kaiser term: galaxies fall toward overdense regions,
and this motion shifts their observed redshifts. The term enters
`raw.w_gg_tomo`, `raw.C_gg_tomo_limber`, `raw.C_gg_tomo` and
`raw.C_gg_cross_tomo`, for the auto spectra and the cross pairs.

- `raw.init_include_RSD_GG(include_RSD_GG=0)` removes the term, and
  `include_RSD_GG=1` puts it back. Another value raises `ValueError`
  and keeps the switch.
- `raw.get_include_RSD_GG()` returns the current value.
- `cl.initialize` restores 1.

The switch never adds RSD to the galaxy–shear functions, which have
none. The covariance functions do not read the switch: their Gaussian
spectra take their own `include_rsd` argument.

One Python process has one active two-point configuration. Keep setters
and calculations sequential within a process. Use OpenMP inside a calculation
and separate processes for concurrent cosmologies. Returned notebook arrays
own their results. Construct a fresh 3PCF physics model after changing the
tables it represents. The package exposes notebook methods under
`raw.threepcf.notebook`. Survey likelihood assembly, masks, χ² scoring and
borrowed-array production interfaces stay in the Cocoa projects.

An invalid input of a `raw.covariance_*` or `raw.threepcf` function raises
`ValueError`, and the session continues. The C kernels behind these
functions keep their own checks: in rare cases one of them can still stop
the Python process.

Many `cl.raw` functions with several arguments accept them by name only,
and a positional call raises `TypeError`. The scripts in
`python/examples/` show the names.

## Named accuracy settings

Three named settings fix every native accuracy control of
`cl.initialize` and the matching CAMB controls of `cl.run_camb`:

- `"mcmc"`, the default: fast, for single evaluations and for points
  near the best fit, where a chain spends most of its time;
- `"post"`: slow, for postprocessing, where points far from the best
  fit need more accuracy;
- `"fisher"`: smooth derivatives for Fisher forecasts. All three
  non-Limber early exits, of galaxy clustering, galaxy–galaxy lensing
  and cosmic shear, are off.

The values copy the 3x2pt MCMC, w0waCDM postprocessing and Fisher
columns of Table 1 in `tests/data_vector/README.md` of the Cocoa project
`roman_real`. There a setting passes when Δχ², the χ² difference between
its prediction and a high-accuracy reference, stays below 0.2: the MCMC
settings at the fiducial and nearby points, the post settings at broad
points across the prior. A convergence check of the figure of merit
selects the Fisher setting.

Those tests cover Roman real-space 3x2pt only. For the standalone means
of other surveys the three settings are a starting point, not a proof
of accuracy. They do not replace the MCMC settings of the Cocoa
projects: each project keeps the settings that its own tests selected.

Pass the same name to both calls:

```python
cl.initialize(n_threads=4, settings="post")
```

```python
run = cl.run_camb(omegam=0.3156, omegab=0.0492, H0=67.27, ns=0.9645, As_1e9=2.1, settings="post")
```

- `cl.initialize` installs the native controls of the name. A keyword
  replaces one of them, as in
  `cl.initialize(settings="fisher", lmax_nonlimber=300)`. An unknown name
  raises `ValueError` with the three names; a value that is not a string
  raises `TypeError`.
- `cl.run_camb` and `cl.get_camb_cosmology` accept the same names as
  `settings=`. Their default stays `settings=None`, the ordinary
  `cl.CambSettings()` defaults. `cl.initialize` does not change that
  default, so name the setting in both calls.
- A named setting gives CAMB explicit accuracy controls
  (`explicit_accuracy=True`), which need `AccuracyBoost=1`. A keyword
  can replace another CAMB field, but `AccuracyBoost=1.3` together with
  a name raises `ValueError`.
- `cl.accuracy_settings(name)` returns the read-only record of one
  setting, `cl.camb_settings(name)` its `cl.CambSettings`, and
  `cl.ACCURACY_SETTINGS` maps the three names to their records. The
  table is in [accuracy.py](python/cosmolike_core/accuracy.py);
  [Table 3 of the examples guide](python/examples/README.md#installs)
  lists every value.

Notes on the values:

- **CAMB k cutoff.** In a Cocoa project the likelihood asks CAMB for
  power up to `accuracyboost × kmax_boltzmann`, and CAMB computes up to
  the larger of that value and its own `kmax`. The named settings pass
  this larger value directly: 10/Mpc for `"mcmc"`, 15/Mpc for
  `"fisher"` and 120/Mpc for `"post"`.
- **FAST-PT refinement.** `"post"` sets `fastpt_refinement = 2`, the
  value of the ΛCDM 3x2pt post column of the same table. It changes only
  predictions with TATT intrinsic alignments. The w0waCDM column keeps 1
  because its checks use NLA.
- **Provisional non-Limber cap.** The cap of `"post"`, multipole 800,
  is provisional: a later update of the Roman tests can change it. When
  `roman_real` sits beside `cosmolike_core` in a Cocoa installation,
  `tests/test_accuracy_settings.py` compares all three columns with
  that table. A wheel tested outside Cocoa skips the comparison.
- **FKEM cosmic shear.** All three settings set `adopt_limber_ss = 0`,
  as the roman_real likelihood YAMLs do; Table 1 of the Roman tests does
  not list this key. `raw.xi_pm_tomo` then takes the FKEM split below
  the non-Limber cap. Its early exit, `nonlimber_tolerance_ss`, is
  0.0002 for `"mcmc"`, the value of those YAMLs, and 0 (off) for
  `"post"` and `"fisher"`. `raw.C_ss_tomo_limber` is Limber and
  `raw.C_ss_tomo` is FKEM whatever the switch.
- **Limber cosmic shear.** `cl.initialize(adopt_limber_ss=1)`, or
  `raw.init_adopt_limber_ss(adopt_limber_ss=1)` after it, selects
  Limber shear at every multipole. The DES scripts with shear rows,
  `des_y3_6x2pt_n.py` and `des_y3_6x2pt_cmb.py`, select it, like the
  DES likelihoods.
- **Cost.** Table 1 of the Roman tests records that the w0waCDM 3x2pt
  post column takes about 54 times the CosmoLike time of the MCMC
  column. `"post"` follows that column except for `fastpt_refinement`.
  This ratio is an earlier estimate from the Roman tests, not a timing
  of this package: no timing comparison of the three settings was run
  on the examples.

## CAMB settings, grids and boosts

The defaults of `cl.run_camb` follow the Cocoa likelihoods, except the
last redshift of the power tables (see below). Two frozen
dataclasses hold its options: `cl.CambSettings` the CAMB physics and
accuracy controls, such as `AccuracyBoost`, `kmax` in 1/Mpc and
`halofit_version` (`mead2020` by default), and `cl.TableGrids` the
redshift and wavenumber grids.

Pass an instance as `settings=` or `grids=`, or name one field directly
as a keyword of `cl.run_camb`, as below. `settings=` also accepts the
name of a setting, as in "Named accuracy settings" above.
`help(cl.CambSettings)` and `help(cl.TableGrids)` list every field and
its default.

```python
params = dict(omegam=0.3156, omegab=0.0492, H0=67.27)
run = cl.run_camb(**params, ns=0.9645, As_1e9=2.1, AccuracyBoost=1.3)
```

By default the power spectra use 210 redshifts from 0 to 49.99 and 1500
wavenumbers, with log10(k in 1/Mpc) spaced uniformly from -4.99 to 2. The
returned axis `run.tables["log10k_2D"]` holds log10 of k in h/Mpc, so its
ends depend on `H0`.

The survey likelihoods end their power tables earlier: at z = 15 with
CAMB (`pk_zmax_camb`) and at z = 8 with the hybrid emulator
(`pk_zmax_emulator`). At unit boost and refinement both tables have 175
intervals up to z = 5 and then 8 or 3 intervals, so 184 or 179
redshifts. To build the same grid, pass
`z_power_max=15.0, z_tail_intervals=8` or
`z_power_max=8.0, z_tail_intervals=3`. With `z_power_max=5.0` the table
ends at z = 5 with 176 redshifts.

A shorter table limits two calculations:

- the halo-model variance, and every halo quantity that reads it,
  accepts only scale factors a ≥ 1/(1 + min(z_max, 40)), with z_max the
  last power redshift;
- CMB lensing needs a power table that reaches `raw.get_cmb_kk_zmax()`,
  40 by default. `raw.init_cmb_kk_zmax(zmax=...)` sets a positive value
  up to 40, and `cl.initialize()` restores 40.

Both raise `ValueError` outside these limits.

A grid of your own, `TableGrids(log10k_2D=...)`, is already log10(k in
h/Mpc) with uniform spacing. Redshift grids of your own (`z_1D`, `z_2D`)
start at z = 0. A k grid narrower than the default physical range needs
`allow_narrow_k_range=True`.

A user function `boost(k, z)` can replace the nonlinear power in part of
the table:

- it receives read-only arrays of the selected wavenumbers `k`, in h/Mpc,
  and redshifts `z`;
- it returns the ratio of nonlinear to linear power as a positive array of
  shape `(len(k), len(z))`;
- the inclusive bounds `boost_k_min`, `boost_k_max` (in h/Mpc) and
  `boost_z_max` select the region, by default the whole table;
- outside the region the CAMB nonlinear power stays; when the two differ
  by more than one part in 10⁶ at an edge of the region, a warning lists
  the edges and their jumps;
- it needs the default `non_linear_emul=2`.

Besides the cosmology and `run.tables`, a run holds `run.dz_dchi`
(dz/dχ in h/Mpc) and `run.omega_m_z` on the distance redshifts
`run.tables["z_1D"]`, and `run.sigma8`. Keep a run to install it again
later with `cl.set_cosmology(run)`.

### Install tables by hand

`cl.raw.set_cosmology` accepts tables from any source. With the same
arguments as `cl.run_camb`, `cl.get_camb_cosmology` returns the CAMB tables
as a dictionary of writable arrays. The two asterisks pass each entry as a
named argument.

```python
tables = cl.get_camb_cosmology(**params, ns=0.9645, As_1e9=2.1)
cl.raw.set_cosmology(**params, **tables)
```

Supply `H0` in km/s/Mpc, comoving distances in Mpc/h, uniform log10 k in
h/Mpc and natural log power in (Mpc/h)³. Use power arrays of shape
`(nk, nz)`, or flatten them with redshift varying fastest. Every redshift
grid starts at z = 0. Halo calculations need `omegan2` and the
cold-matter plus baryon spectrum `lnP_linear_cb`.

In the Cocoa notebooks, `get_camb_cosmology` of
`cosmolike_notebook_utils.camb_cosmology` returns the same ten tables as a
tuple.

## Compute the tables with the EMUL2 emulators

The Cocoa projects call their hybrid emulator EMUL2. It replaces CAMB
with three neural networks:

- one for the linear matter power spectrum;
- one for the boost B = P_nonlinear/P_linear of HMCode2020 (CAMB's
  `mead2020`) without baryonic feedback;
- one for the expansion rate H(z), from which the distances follow.

The `cocoa-emulators` package holds the code of these networks. The
trained networks are eight data files, kept apart from both wheels. The
emulator route does not import CAMB, so it needs no `camb` extra.

The emulators replace only the CAMB step: they compute the ten tables
that `cl.set_cosmology` installs. The survey likelihoods, data and
samplers of an EMUL2 analysis stay in the Cocoa projects. The Cocoa
projects measure the EMUL2 accuracy against CAMB for their own data in
their tests guides.

### Install the emulators and their data

Start in a fresh environment, as in Steps :one: and :two: of "Install a
local wheel" above. Put the two local wheels, `cosmolike-core` and
`cocoa-emulators`, in one folder, `./wheelhouse` below. The README of
the emulator code repository, `emulators_code` (in a Cocoa installation,
`external_modules/code/emulators/emultrf`), describes how to build the
`cocoa-emulators` wheel and lists its dependencies.

**Step :one:** Install both local wheels, with the plotting libraries.

```bash
python -m pip install --find-links ./wheelhouse 'cosmolike-core[plot]==0.1.0' 'cocoa-emulators==0.1.0'
```

**Step :two:** Copy the eight data files of Table 2 from a local data
folder, SOURCE, into the folder DESTINATION. Replace both words with
folder paths.

```bash
python -m cocoa_emulators download --source-folder SOURCE --folder DESTINATION
```

**Step :three:** Point the emulators to DESTINATION.

```bash
export COCOA_EMULATORS_DATA=DESTINATION
```

**Step :four:** Check the data folder. Without `--source-folder` the
command copies nothing: it prints one `verified` line per file and stops
with an error at the first missing or damaged file.

```bash
python -m cocoa_emulators download
```

The options of Step :two::

- `--source-folder SOURCE`: give a local folder that holds the files at
  the paths of Table 2, such as `external_modules/data/emultrf` of a
  Cocoa installation with its Git LFS files pulled. No release URL
  exists: the files come from a local folder.
- `--folder DESTINATION`: give the folder that receives the copies.
  Without it, the copies go to `COCOA_EMULATORS_DATA` when it is set,
  otherwise to the default folder:
  `~/Library/Application Support/cocoa-emulators` on macOS and
  `~/.local/share/cocoa-emulators` on Linux, or
  `$XDG_DATA_HOME/cocoa-emulators` when `XDG_DATA_HOME` is set.
- `--with-rdrag`: also copy the two files of the emulator of the sound
  horizon at the drag epoch, `BAO_SN_RES/emul_lcdm_rdrag_GP.joblib` and
  `BAO_SN_RES/extra_lcdm_rdrag.npy`. The functions below do not read
  them.

`cocoa-emulators` brings TensorFlow and PyTorch into the environment.
PyTorch has its own OpenMP runtime (see "OpenMP in Python" above).

> [!NOTE]
> The emulator route has been checked on macOS (Apple Silicon) with
> Python 3.11 and 3.12. These checks used a `cosmolike-core` wheel built
> on the same machine, without the repair steps of "Build from source"
> below. An unrepaired wheel still needs its native SDK, so keep the SDK
> in place. The repaired macOS wheel and Linux are outside these checks.

> [!NOTE]
> At the first call, scikit-learn prints `InconsistentVersionWarning`
> while it loads the network metadata: parts of it were saved with
> scikit-learn 1.9.0, and `cocoa-emulators` requires scikit-learn 1.6.
> The macOS checks ran with this warning.

### The data files and their checksums

**Table 2.** The eight data files that the emulators read, relative to
the data folder.

| File | Contents |
| --- | --- |
| `emulmps/npce_emul/emulator_npce.keras` | linear power network |
| `emulmps/npce_emul/metadata.joblib` | metadata of the linear power network |
| `emulmps/w0wa_mead2020/emulator_mead2020.keras` | HMCode2020 boost network |
| `emulmps/w0wa_mead2020/metadata.joblib` | metadata of the boost network |
| `BAO_SN_RES/w0wa/emul_w0wa_H.pt` | H(z) network |
| `BAO_SN_RES/w0wa/PCA_w0wa_H.npy` | principal-component matrix of the H(z) network |
| `BAO_SN_RES/w0wa/extra_w0wa_H.npy` | normalization factors of the H(z) network |
| `BAO_SN_RES/w0wa/z_lin_w0wa.npy` | redshift grid of the H(z) network |

The download command copies each file into a temporary file in
DESTINATION and compares its SHA-256 checksum with the approved values
that the package carries. Only a file that matches replaces the file of
the same name. A destination file that already matches stays as it is.
A source file with another checksum stops the command and leaves the
destination unchanged.

An existing data folder works without a copy: set
`COCOA_EMULATORS_DATA` to it, or pass `data_dir=` to the functions
below. The functions look for the data in `data_dir=` first, then in
`COCOA_EMULATORS_DATA`, then in the default folder of `--folder` above.

`cl.run_emulator` and `cl.get_emulator_cosmology` check the checksums
again when they load the networks. What they check depends on the call:

- Cold load: the first call, or a call with a data folder other than
  the folder of the networks in memory. The functions verify all eight
  files of Table 2 against the approved SHA-256 values before they
  construct either emulator, `emulmps` for the power spectra or
  `emulbaosn` for H(z). The first file that fails stops the call with
  an error that names the file: a missing file, an unpulled Git LFS
  pointer (a small text file in place of the data) or a file with
  another checksum. The networks already in memory stay there.
- Cache hit: a call with the data folder of the networks in memory. The
  functions reuse these networks and read none of the eight files again.

There is no checksum pass for each new parameter point: a loop over
many cosmologies hashes the files only at the cold load.

Inside Cocoa, the Cobaya theory blocks of a YAML file check less: each
file must exist and must not be an unpulled Git LFS pointer, so custom
or retrained networks load there. The README of `emulators_code`,
section "How the package finds and checks the data", describes both
kinds of check.

### Compute the tables

`cl.run_emulator` takes the cosmology arguments of `cl.run_camb` and
returns the same read-only `CambRun`, so `cl.set_cosmology(run)`
installs its tables. In the script of "Calculate a shear spectrum",
replace the `cl.run_camb(...)` call with this one:

```python
run = cl.run_emulator(
    omegam=0.3156,
    omegab=0.0492,
    H0=67.27,
    ns=0.9645,
    As_1e9=2.1,
    settings="mcmc",
)
```

The neutrino mass keeps its default, `mnu=0.06` eV, the only mass the
networks accept. The CAMB script uses massless neutrinos instead. The
data come from `COCOA_EMULATORS_DATA`; add `data_dir="..."` to read
another folder.

`cl.get_emulator_cosmology` takes the same arguments and returns the ten
tables as a dictionary with the keys of `cl.get_camb_cosmology`, for the
manual path of "Install tables by hand". Its arrays are read-only.

```python
params = dict(omegam=0.3156, omegab=0.0492, H0=67.27)
tables = cl.get_emulator_cosmology(**params, ns=0.9645, As_1e9=2.1)
cl.raw.set_cosmology(**params, **tables)
```

For code that unpacks ten values, as the Cocoa notebooks do with the
CAMB tuple, `get_emulator_cosmology` of
`cosmolike_notebook_utils.emulator_cosmology` returns the same tables as
a tuple in the CAMB order: `log10k_2D`, `z_2D`, `lnP_linear`,
`lnP_nonlinear`, `G`, `z_G`, `z_1D`, `chi`, `omegan2` and
`lnP_linear_cb`. `omegan2` is a float; the other nine entries are
arrays.

The networks supply the tables and the background values of the run:

- `lnP_linear` comes from the linear power network, and `lnP_nonlinear`
  is that linear power times the boost;
- `lnP_linear_cb`, the linear power of cold dark matter and baryons, is
  the linear power times a ratio of Eisenstein-Hu transfer functions;
- `G` comes from the linear power at `growth_k`, as with CAMB;
- `chi` and `run.dz_dchi` = H(z)/(c h) come from the H(z) network;
- `run.omega_m_z` follows from the flat background with CPL dark
  energy, radiation and the massive neutrino;
- `run.sigma8` comes from the emulated linear power;
- `omegan2` = Ω_ν h² = 0.06 (3.046/3)^(3/4)/94.0708, the density of one
  massive neutrino of 0.06 eV.

The named settings, `cl.CambSettings` and `cl.TableGrids` select the
same redshift and wavenumber grids as with `cl.run_camb`. The emulators
read only the table controls of `cl.CambSettings`: `AccuracyBoost`,
`CAMBAccuracyBoost`, `CLAccuracyBoost`, `explicit_accuracy`,
`pk_z_refinement`, `growth_k` and `extrap_kmax`. CAMB's own controls,
such as `kmax` and `k_per_logint`, have no effect, and there is no user
`boost`.

### The emulator domain

`cl.run_emulator` checks every input before it loads a network. A value
outside Table 3 raises `ValueError`, and the message names the
parameter and the accepted values.

**Table 3.** The inputs that the EMUL2 emulators accept, with
h = H0/(100 km/s/Mpc).

| Input | Accepted values |
| --- | --- |
| `omegam` | 0.20 ≤ Ω_m ≤ 0.475 |
| `omegab` | 0.03 ≤ Ω_b ≤ 0.07 |
| `omegab` and `H0` | Ω_b h² < 0.035 |
| `omegam`, `omegab` and `H0` | (Ω_m − Ω_b) h² > Ω_ν h², a positive cold dark matter density |
| `H0` | 55 ≤ H0 ≤ 85, in km/s/Mpc |
| `ns` | 0.89 ≤ n_s ≤ 1.0625 |
| `As_1e9` | 1.0 ≤ 10⁹ A_s ≤ 3.5 |
| `w` | −1.35 ≤ w0 ≤ −0.01 |
| `w0pwa`, or `w` plus `wa` | −3.0 ≤ w0 + wa ≤ −0.7 |
| `mnu` | 0.06 eV exactly |

- `w0pwa` is the sum w0 + wa. Pass `wa` instead, or both when they
  agree. With constant w (neither `wa` nor `w0pwa`), the sum is w
  itself, so the last two dark energy rows together require
  −1.35 ≤ w ≤ −0.7.
- Ω_ν h² is the `omegan2` of the list above.
- The networks assume one massive neutrino of 0.06 eV and N_eff = 3.046.
  The `cl.CambSettings` defaults match them: `halofit_version="mead2020"`,
  `non_linear_emul=2`, `n_eff=3.046` and `num_massive_neutrinos=1`.
  Another value of these four fields raises `ValueError`.
- Grids of your own end at z ≤ 1200 for `z_1D` and at z ≤ 50 for
  `z_2D`. `extrap_kmax` must reach the last k node and `growth_k`.

### Threads and repeated calls

- The networks load at the first call and stay in memory. A call with
  another data folder loads the networks of that folder in their place.
- The networks run on the CPU. When the emulators first import
  TensorFlow, they set its two thread pools to one thread each; a
  TensorFlow that the process started earlier keeps its own setting.
- During each call, PyTorch and the OpenMP and BLAS libraries that
  threadpoolctl finds use one thread. PyTorch gets its previous thread
  count back afterward.
- `cl.run_emulator` and `cl.get_emulator_cosmology` then apply
  CosmoLike's thread request again, so the native calls keep their
  requested threads.
- Calls from several Python threads run one after another.
- `cl.run_emulator` changes no native state: the current cosmology
  stays until `cl.set_cosmology(run)` installs the new one.

The tests of the package check that a cosmology computed again, after
another one, gives identical tables, and that CosmoLike's thread request
is the same after the call as before.

### Short predictions with the emulators

The eight prediction functions of Table 1, all but `nz`, `covariance`
and `fisher`, take `theory="emulator"`. For example, the shear
correlation functions of the default survey:

```python
from cosmolike_notebook_utils import mock as nw

theta, xi_plus, xi_minus = nw.xi(theory="emulator")
```

The default cosmology of `mock` lies inside Table 3. The call computes
the tables before it resets the native model. A point outside Table 3,
another `mnu`, `non_linear_emul=1` or a missing data file therefore
raises an error and leaves your current model in place. `covariance` and
`fisher` take no `theory` argument and always use CAMB, so they need the
`camb` extra.

## Worked examples

The nine worked examples are scripts in `python/examples/` of the source
repository. The wheel does not install them. Run each command from the
root of a checkout, in the environment with the installed wheel. Python
puts the folder of a script on its module search path: the script finds
its sibling files there and `cosmolike_core` in the installed wheel.
Install the `camb,plot` extras to draw the figures.

The seven synthetic survey scripts compute analytic redshift samples,
signals and scale cuts. Six calculate a covariance too. The DES 3PCF
example predicts the 80 aperture moments selected by the likelihood.
`--output` saves the results in a new `.npz` archive, and `--from-npz`
with `--plots` redraws the figures from that archive without CAMB.
`--debug` saves the CAMB tables and a comparison of the CAMB and
CosmoLike growth and distances in a separate archive. It needs a new CAMB
run, so it cannot be combined with `--from-npz`.
`python/examples/README.md` describes each survey.

The six scripts with a covariance take `--settings mcmc`, `post` or
`fisher`, the named setting of the mean, `mcmc` by default. The
covariance keeps its own settings, so `--settings` leaves it unchanged.
Five of these scripts also take `--fisher`, which adds a Fisher
forecast of the optical 3x2pt parameters to the archive; the 4x2pt + N
script has no shear and no forecast of its own. The DES 3PCF example
takes neither option. `--from-npz` redraws the saved settings and
forecast, so it refuses `--settings` and `--fisher`.

**Step :one:** Compute the Roman-like Fourier spectra and covariance,
save them and draw the figures.

```bash
python python/examples/roman_fourier_3x2pt.py --plots figures --output roman_fourier.npz
```

For the LSST Y1 real-space observable, the checkout also has a five-bin
example. Its mean takes the upper multipole of the named setting:
100,000 for `mcmc` and `fisher`, 200,000 for `post`. The non-Limber
transition is at multipole 225, or 800 for `post`. The covariance keeps
its own upper limit of 100,000.

**Step :two:** Compute the LSST Y1 real-space example with eight threads.

```bash
python python/examples/lsst_y1_3x2pt.py --threads 8 --output lsst_y1.npz --plots figures
```

Two LSST demonstrations complete the set. They illustrate Fourier
spectra, Fisher forecasts, C-FAST-PT and a three-point transform, and
they print their results instead of saving an archive. They take no
`--settings` or `--fisher` option. Use the real-space script above for
the project's MCMC observable.

**Step :three:** Evaluate shear spectra with tidal alignment and tidal torquing (TATT).

```bash
python python/examples/lsst_y1_fourier_cl_and_fisher.py --mode spectra --ia TATT
```

**Step :four:** Compute a Fisher forecast using Gaussian covariance.

```bash
python python/examples/lsst_y1_fourier_cl_and_fisher.py --mode gaussian
```

**Step :five:** Repeat the forecast with all three covariance terms.

```bash
python python/examples/lsst_y1_fourier_cl_and_fisher.py --mode full
```

**Step :six:** Compute the three-point shear example.

```bash
python python/examples/lsst_y1_cfastpt_and_3pcf.py
```

The two forecasts use identical finite differences, measurement operators
and a fixed fiducial covariance. Full mode includes super-sample and connected
non-Gaussian terms. Its halo terms use matter with linear galaxy bias and
zero intrinsic alignment. The Gaussian signal includes intrinsic alignments.
The LSST three-point demonstration computes a native BiHalofit table and
evaluates the four natural shear components and a finite-bin aperture
moment. Its single triplet makes this a demonstration of the transform.
Its `--threads` argument applies to both the projection and the native
BiHalofit table builder. When constructing a `BiHalofitProducer` directly, set
`omp_threads` or let the producer read the first `OMP_NUM_THREADS` level
at construction. An unset variable selects one worker.

## Build from source

Use a native software development kit (SDK). The build needs GNU C99,
C++23, CMake, Ninja, OpenMP, FFTW3, GSL,
Armadillo, BLAS and LAPACK with OpenBLAS, ARPACK, serial HDF5, Boost,
spdlog 1.15.3 through 1.15.x, CARMA 0.7.0 and SIMDe. On macOS use a Clang
toolchain with OpenMP. Set `CC` and `CXX` before configuring CMake.
The example assumes the SDK supplies headers under `include/` and libraries
under `lib/`. Run from the root of this repository in the fresh environment.

**Step :one:** Point CMake to the directory containing your native libraries.

```bash
export CMAKE_PREFIX_PATH=/path/to/native/sdk
```

**Step :two:** Build the wheel in `dist/`.

```bash
python -m pip wheel --no-deps . --wheel-dir dist
```

CMake discovers local headers by default. It applies Cocoa's two array
ownership fixes to a private copy of CARMA and accepts headers that
already have those fixes. The SDK stays unchanged. Setting
`CMAKE_ARGS=-DCOSMOLIKE_ALLOW_FETCHCONTENT=ON` explicitly allows downloads
of missing CARMA and SIMDe headers. For a build that will run on the build
machine, `COSMOLIKE_NATIVE=1` enables CPU-specific instructions and link-time
optimization. Keep it off for redistribution. For a different Linux CPU
baseline supply `-DCOSMOLIKE_ARCH_FLAGS=...` through `CMAKE_ARGS`.

An unrepaired wheel still needs its native SDK. On Apple Silicon,
the next two steps bundle the shared libraries, including the OpenMP
runtime, with the extension. Start with just the wheel from Step :two:
in `dist/`.

**Step :three:** Install the macOS wheel repair tool in the build environment.

```bash
python -m pip install 'delocate>=0.13,<0.14'
```

**Step :four:** Write the repaired wheel to the folder used in
"Install a local wheel" above.

```bash
delocate-wheel --require-archs arm64 -w wheelhouse dist/cosmolike_core-*.whl
```

For the complete macOS and Linux build procedures, see the wheel
workflow, `.github/workflows/wheels.yml`. It uses delocate on macOS
and auditwheel on Linux. Verify third-party licenses before redistribution.

### Check a repaired wheel

**Step :one:** From the checkout root, install the repaired wheel with its
test and plotting dependencies.

```bash
python -m pip install --find-links ./wheelhouse 'cosmolike-core[dev,plot]==0.1.0'
```

**Step :two:** Save the absolute path to the test suite.

```bash
suite="$PWD/tests"
```

**Step :three:** Move to an empty directory so imports come from the installed package.

```bash
cd "$(mktemp -d)"
```

**Step :four:** Run the suite with the Cocoa paths unset for this command.

```bash
env -u ROOTDIR -u PYTHONPATH python -I -m pytest --import-mode=importlib -q "$suite"
```

The suite checks both native import orders in separate interpreters, invalid
inputs, sample ownership, non-Limber clustering and its RSD switch, TATT,
halo and 3PCF diagnostics, and positive-definite Gaussian and full Fisher
forecasts. The smaller multipole interval in the smoke tests is confined
to this suite.
