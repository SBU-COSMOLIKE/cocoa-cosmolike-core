# Shared test modules

## Contents

1. [Set up and run](#set-up-and-run)
2. [Find a check](#find-a-check)
3. [Common questions](#common-questions)

## Set up and run

Start in `cocoa/Cocoa` with Cocoa compiled and its Python environment active. The
top-level Python tests use small controlled inputs for most checks. A project
interface is needed only for checks that explicitly request one. Use the same
source tree and environment for the test and the production code it imports.

**Step :one:** Load Cocoa's paths.

```bash
source start_cocoa.sh
```

**Step :two:** Limit OpenMP and BLAS threads on Linux.

```bash
export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
```

On macOS, use this command for Step :two: instead.

```bash
export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE OMP_PROC_BIND=false OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
```

**Step :three:** Enter the core source directory.

```bash
cd external_modules/code/cosmolike_core
```

**Step :four:** Run the seven top-level test modules.

```bash
python -m pytest shared_test_units/tests/test_*.py
```

The [native check guide](native_checks/README.md) lists checks that build C
probes or require an explicitly selected three-point extension.

## Find a check

Each `-k` term below matches a real test name. Append `-k TERM` to a pytest
command for the named module when you need a narrow check. A narrow pass only
tests the stated behavior.

| File | Production files and behavior guarded | Fast `-k` term |
| --- | --- | --- |
| [test_reference_and_output.py](test_reference_and_output.py) | Reference storage and the stored-reference check (NOT TESTED when nothing can be compared), terminal reports, redshift figures, notebook caches, publication checks and resume options in `shared_test_units/` and `projects/` | `test_hit_after_save` |
| [test_emulator_and_native.py](test_emulator_and_native.py) | Hybrid emulator sampling, native integration selection and projection allocation in `shared_test_units/` | `test_ee2_likelihood_requirements` |
| [test_workers_and_distribution.py](test_workers_and_distribution.py) | Worker launches, thread settings, MPI distribution and static launch guards in `shared_test_units/` | `test_complete_configuration_measurements` |
| [test_fisher_and_nonlimber.py](test_fisher_and_nonlimber.py) | Fisher point distribution, priors, non-Limber decisions and the saved Fisher settings of a seeded bias study in `shared_test_units/` | `test_fisher_point_assignments` |
| [test_covariance_and_fourier.py](test_covariance_and_fourier.py) | Covariance and Fourier forecast controls, records and matrix checks in `shared_test_units/` | `test_explicit_accuracy_receipt_comes_from_camb_results` |
| [test_notebook_fisher_cache.py](test_notebook_fisher_cache.py) | Fisher helpers and result caches in `cosmolike_notebook_utils/`: inverse-covariance symmetry, ordered parameter names and numeric cache keys | `test_zero_explicit_tolerance` |
| [test_survey_pipeline.py](test_survey_pipeline.py) | Survey point selection, accuracy decisions, figures and diagnostics in `shared_test_units/` | `test_nonlinear_tolerances_are_preserved` |
| [native_3pcf.py](native_3pcf.py) | Shared adapter for selected three-point extensions and project input helpers | imported by native checks |

The table identifies behavior rather than an exhaustive import list. Read a
test's imports when tracing a failure to one production function.

## Common questions

**Why did a native check not run?** The top-level wildcard collects only
`test_*.py` files in this directory. Run a native check through its own guide.

**Why did `-k` collect nothing?** Match a test or class name in the selected
file. For the projection memory class, use `-k TestProjectionMemory`.

**What does a green narrow run establish?** It establishes the selected
assertions with the current inputs. Use the full module when changing shared
behavior used by several checks.
