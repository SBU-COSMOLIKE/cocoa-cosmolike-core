# Native checks

## Contents

1. [Common setup](#common-setup)
2. [Choose a check](#choose-a-check)
3. [Reading results](#reading-results)

## Common setup

Start in `cocoa/Cocoa` with Cocoa's Python environment active. Checks that
compile a probe need the Cocoa C toolchain and its GSL and FFTW headers.
Three-point checks need a compiled project extension. Select that extension
and its project helper explicitly in the linked guide.

**Step :one:** Load Cocoa's paths.

```bash
source start_cocoa.sh
```

**Step :two:** Set Linux thread limits.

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

## Choose a check

| Folder | Entry point | What it checks |
| --- | --- | --- |
| [allocator_zero_check](allocator_zero_check/README.md) | `run_checks.py` | Empty and positive array layouts, alignment, ownership and candidate-only numerical edges, including complex gamma and the Hankel kernels against Gamma identities and fixed reference values. |
| [bridge_cache_check](bridge_cache_check/README.md) | `capture.py` | Frozen bridge inputs, model generations and byte-level outputs across compatible builds. |
| [bridge_state_check](bridge_state_check/README.md) | `check_bridge_state.py` | IA transitions, table resizing, refusals, model generations and state restoration in fresh processes. |
| [fft_parity_check](fft_parity_check/README.md) | `check_fft_parity.py` | FFT length choice, production FAST-PT kernels and high-k tail agreement. |
| [likelihood_state_check](likelihood_state_check/README.md) | `test_inputs.py` | Frozen input copying and SHA-256 manifest verification. |
| [supplied_baseline_check](supplied_baseline_check/VALIDATION.md) | `capture_default.py` | Supplied matter bispectrum predictions and input digests. |
| [threepcf_fft_plan_check](threepcf_fft_plan_check/RUN_RECORD.md) | `build_validation.py` | FFTW plan reuse and ownership in a private extension build. |
| [threepcf_variance_check](threepcf_variance_check/VALIDATION.md) | `test_snapshot.py`, `test_fit_input.py` | Variance integrals, snapshot ownership, supplied inputs and covariance use. |

## Reading results

The entry points have different output contracts. Some report `PASS`, some
write `.json` and `.npz` records, and some use pytest assertions. Keep each
result with its selected source revision, extension build and input digest.
These checks isolate native behavior. Project numerical validation remains
with the project that supplies the interface and inputs.
