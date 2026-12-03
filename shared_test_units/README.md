# Shared project checks

Project tests import `shared_test_units` for the model builder, prediction
comparisons and Fisher calculations. Each project supplies its likelihood
names, parameter points, reference files and native interface through
`tests/cocoa_test_utils.py`. A test can therefore run the same change in
two projects while using each survey’s covariance and mask.

| Module | Purpose |
| --- | --- |
| [harness.py](harness.py) | Project workers and settings sequences |
| [common.py](common.py) | Parameter draws, model setup and prediction distances |
| [suites.py](suites.py) | Shared data-vector checks |
| [projection_suites.py](projection_suites.py) | Photo-z, non-Limber, scale cuts and pair quadrature |
| [redshift.py](redshift.py) | Histogram preparation and n(z) reconstruction |
| [redshift_cache.py](redshift_cache.py) | Selection cache round trips |
| [redshift_study.py](redshift_study.py) | Default and refined redshift model comparisons |
| [redshift_figures.py](redshift_figures.py) | Saved redshift reconstructions |
| [covariance.py](covariance.py) | Project covariance forecast checks |
| [fisher.py](fisher.py) | Fisher derivatives and parameter covariances |
| [emulator.py](emulator.py) | Emulator comparisons and checkpoint records |
| [freeze.py](freeze.py) | Reference vectors, configurations and manifests |
| [figures.py](figures.py) | Photo-z and numerical accuracy plots |

`CocoaTestHarness` loads each project configuration. The projection
checks are also available from `shared_test_units.suites`.
`run_matter_emulator_prior_check` evaluates matched predictions at broad
and focused draws. `compute_matter_emulator_fisher` computes the full
Fisher matrix at baseline accuracy. The convergence check recomputes
selected derivatives at finer settings to estimate the change in the
figure of merit.

## Running a check

Activate Cocoa and run pytest from `cocoa/Cocoa`. The chosen project’s
`tests/README.md` or `tests/data_vector/README.md` gives the configurations,
commands and reference data for that survey. The core guide walks through
the LSST Y1 example. [Running the tests](../README.md#tests)

`COCOA_TEST_OMP_THREADS` sets the number of OpenMP threads per worker
(default four). Cocoa reads the setting when the package loads.
Constructing a project test harness or running a race check requires an
integer count of at least two. Independent plotting, covariance and
redshift tools can run with one thread.

For a settings change, the shared worker evaluates the changed model and
a second worker builds its end state from a fresh process. This catches
native tables that retain values from the first cosmology. For emulator
comparisons, each theory predicts the same observables at the same point.
The Fisher calculation instead measures the effect of local derivatives
on parameter uncertainties. [Data-vector comparisons](../README.md#dv_checks)

Older project revisions import the top-level `shared_test_units_*`,
`cocoa_nz_*` and `shared_test_units.covariance` names. These import the
corresponding functions from this package.
