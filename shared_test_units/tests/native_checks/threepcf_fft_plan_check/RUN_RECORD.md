# Checking FFTW plan reuse

## Contents

1. [What the private build checks](#what-the-private-build-checks)
2. [Run](#run)

## What the private build checks

The [builder](build_validation.py) adds counters and allocation checks to an
isolated copy of a three-point extension. [The tests](test_retained_plan.py)
check when a transform needs a new plan, whether two owners are independent,
and whether input or thread changes alter the answer. [The tracer](trace_fftw.cpp)
fills fresh workspaces with NaNs, then checks alignment and finite inputs
before each transform.

The project provides a Makefile, extension registration, controlled input
helper and transform tests with a NumPy reference. The installed extension
and its FFTW planning policy stay unchanged. Counters measure plan lifetime.
Timing the instrumented build does not establish production performance.

| Check | Expected observation |
| --- | --- |
| Repeated inputs on one plan | Identical output without another plan allocation. |
| Changed integrand on one geometry | Changed output with the same retained plan. |
| Distinct owners and geometry | Independent lifetimes and correct results after one owner is deleted. |
| Changed worker count | Reused preparation with finite, aligned FFT inputs. |
| NumPy transform comparison | Numerical agreement with an independent calculation. |

## Run

Start in `cocoa/Cocoa` with Cocoa's environment active and a compiled
three-point project. Use the [common Linux or macOS thread
setup](../README.md#common-setup) so BLAS uses one thread.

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

**Step :four:** Select the project and extension name. For DES 3PCF, use
its project directory and import name.

```bash
export PROJECT="$ROOTDIR/projects/des_3pcf" MODULE=cosmolike_des_3pcf_interface
```

**Step :five:** Create a private build directory.

```bash
export BUILD="$(mktemp -d)"
```

**Step :six:** Build the instrumented extension with four threads.

```bash
python shared_test_units/tests/native_checks/threepcf_fft_plan_check/build_validation.py --project "$PROJECT" --module "$MODULE" --helper "$PROJECT/tests/cocoa_test_utils.py" --transform-test "$PROJECT/tests/data_vector/test_transform.py" --output "$BUILD" --root "$ROOTDIR" --conda "$CONDA_PREFIX" --python "$ROOTDIR/.local/bin/python" --threads 4
```

**Step :seven:** Run pytest against the private test root.

```bash
python -B -m pytest -q -p no:cacheprovider --rootdir "$BUILD" "$BUILD/tests"
```

For a sanitizer run, create a different private folder, add `--debug` to
the build command and run its generated tests. Compare results on the same
source revision.
