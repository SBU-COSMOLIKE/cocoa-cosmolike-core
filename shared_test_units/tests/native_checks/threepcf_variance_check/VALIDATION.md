# Variance and supplied bispectrum checks

## Contents

1. [What is checked](#what-is-checked)
2. [Run](#run)

## What is checked

[The snapshot tests](test_snapshot.py) compare shared smoothing integrals
with analytic power laws and independent quadrature on curved spectra. They
check array ownership, sampling changes and restoration, and agreement
between one and four OpenMP threads. [The FFTLog endpoint
calculation](FFTLOG_TAILS.md) derives the tail correction.

[The supplied-input tests](test_fit_input.py) check model ownership, retained
linear matter power and use of the theory's matter bispectrum. A legacy
variance argument cannot select another matter bispectrum. Changing power
or cosmology requires a new baseline before constructing a model.

| Group | Check | What a pass establishes |
| --- | --- | --- |
| Snapshot | Power laws and curved spectra | Integral values agree with analytic or independent quadrature results. |
| Snapshot | Ownership, sampling and threads | A model keeps its input arrays and results agree across supported thread counts. |
| Snapshot | Covariance terms | The requested terms consume the exact installed snapshot. |
| Supplied input | Power and bispectrum | A model retains its supplied arrays and refuses out-of-date inputs after a change. |

## Run

Start in `cocoa/Cocoa` with Cocoa's environment active and a selected
three-point extension compiled with covariance support. Its project helper supplies
controlled matter tables and bridge inputs. Use the [common Linux or macOS
thread setup](../README.md#common-setup) with BLAS at one thread.

**Step :one:** Load Cocoa's paths.

```bash
source start_cocoa.sh
```

**Step :two:** Set OpenMP and one BLAS thread on Linux.

```bash
export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
```

On macOS, use this command for Step :two: instead.

```bash
export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE OMP_PROC_BIND=false OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
```

**Step :three:** Enter the core repository.

```bash
cd external_modules/code/cosmolike_core
```

**Step :four:** Select the DES 3PCF extension and its helper. Change both
values for another project. The [loader](../../native_3pcf.py) reads the
helper by path.

```bash
export COCOA_3PCF_MODULE=cosmolike_des_3pcf_interface COCOA_3PCF_TEST_HELPER="$ROOTDIR/projects/des_3pcf/tests/cocoa_test_utils.py"
```

Make the selected extension and the test helper visible to Python. The
OpenMP limit must permit the four-worker comparison.

```bash
export PYTHONPATH="$ROOTDIR/projects/des_3pcf/interface:$ROOTDIR/projects/des_3pcf/tests:$PWD:${PYTHONPATH:-}" OMP_THREAD_LIMIT=4
```

**Step :five:** Run the variance and supplied-input checks.

```bash
python -m pytest -q shared_test_units/tests/native_checks/threepcf_variance_check
```

Run each project in its own process. The snapshot reads the installed
linear matter power. It does not install a cosmology or rescale the power.
Matching mass nodes, redshift nodes and reference density are needed before
using the result for halo covariance. Component checks alone do not establish
survey accuracy. Keep project build counts and input hashes in the project's
validation record.
