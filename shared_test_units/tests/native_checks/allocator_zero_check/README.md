# Empty arrays and core allocation layouts

The core allocators return one aligned block that the caller releases with
one `free`. An empty logical array still has a non-NULL owner. A zero-byte
request reserves 64 bytes without creating readable elements. For a
multidimensional array, pointer levels before a zero extent remain present.
There are no entries at that extent or any later dimension. Existing
positive-size row padding and pointer offsets are preserved.

This case occurs in the three-point covariance. A request containing only
two-point rows has no cubic-row entities, and its contraction list can be
empty. `covariance_3pcf.c` can then call `malloc1d_int(0)` or
`calloc1d(0)`. A zero-byte `posix_memalign` call is allowed to succeed with
a NULL pointer. Using an explicit nonzero allocation avoids that
platform-dependent outcome before initialization and cleanup.

## Contents

1. [What the check exercises](#what-the-check-exercises)
2. [Run](#run)
3. [Recorded results](#recorded-results)

## What the check exercises

`check_allocators.c` calls the twelve typed allocation functions in the
actual `basics.c`. It covers zero in every dimension and combinations of
zero extents, positive extents crossing a padding boundary, 64-byte owner
and data-row alignment, pointer-table access, zero initialization, distinct
row contents and one-owner cleanup. It never reads padding or treats an
empty array as containing a data element.

`run_checks.py` builds the current implementation and the `basics.c` from
a named Git revision. The reference build uses the `basics.c` and the
`basics.h` of that revision; both builds use the current structs and
logging code. The script compares positive-shape row offsets byte for byte and
runs the candidate's empty/positive checks with one and six OpenMP workers.
BLAS stays at one. The builds use strict arithmetic, UBSan, and a separate
AddressSanitizer mode. ASan leak detection is disabled for platform
compatibility. Invalid memory access and frees remain checked.

The reference implementation's empty case need not fail on a given
platform. Its allocator may return a non-NULL pointer for a zero-byte
request. The comparison therefore does not claim a reproduced crash. It
requires the candidate to honor the declared empty-array contract and
preserve the reference's positive layouts.

The candidate-only checks also cover these numerical and layout edges.

| Check | Required result |
| --- | --- |
| `interpol2d` at the last x node with both y tails | Reads the boundary row without crossing its allocation. |
| `fmin` and `fmax` with a NaN argument | Returns the finite argument. |
| `detect_uniform_segments` and `piecewise_index` at a break | `nextafter(3, 0)` selects the preceding cell and 3 selects the next cell. |
| `interpol2d` at `4.2/(4.2/7)` | Holds the final grid value despite rounding just beyond the final index. |
| `hankel_kernel_FT` at zero tilt | Has unit complex modulus within `1e-12`. |
| `check_page_stride` | Adds 128 bytes to rows of 4096, 8192 and 16384 bytes while keeping 64-byte alignment. |

### Complex gamma and Hankel kernels

The candidate build also compares `cdgamma` and the two Hankel kernels of
`basics.c` with GSL's `gsl_sf_lngamma_complex_e`. Each point measures the
complex relative difference |value/reference - 1|. A fixed generator
gives the same points on macOS and Linux.

| Group | Points | Domain | Limit |
| --- | --- | --- | --- |
| 1. `cdgamma` near the real axis | 2,048 plus edge points | 0.02 ≤ Re(z) ≤ 6, \|Im(z)\| < 1 | 5e-14 |
| 2. `cdgamma` up to the Hankel range | 2,048 plus edge points | 0.02 ≤ Re(z) ≤ 6, 1 ≤ \|Im(z)\| ≤ 200 | 2e-12 |
| 3. `cdgamma` reflection branch | 2,048 plus edge points | -8 ≤ Re(z) ≤ -0.1, 0.5 ≤ \|Im(z)\| ≤ 100 | 2e-12 |
| 4. `hankel_kernel_FT_3D` | 2,048 plus edge points | \|x\| ≤ 400, -0.95 ≤ q ≤ 0.95, order 0 to 5 | 3e-12 |
| 5. `hankel_kernel_FT` against `hankel_kernel_FT_3D` | 600 per order plus 7 edges per order | \|x\| ≤ 600, integer orders 0 to 4 | equal bits |

Group 5 crosses the switch at \|x\| = 400, where both kernels move from
`cdgamma` to GSL's log-gamma: the two must return the same bits on both
sides. The limits of `cdgamma` outside these domains are described in
the comment above it in `basics.h`.

Two cases are outside this check:

- Array-count overflow and negative dimensions. Callers must supply
  nonnegative counts whose allocation arithmetic fits the existing size
  types.
- The two generic allocators `malloc1d_generic` and `calloc1d_generic`,
  which take an element size in bytes: `check_allocators.c` does not call
  them.

## Run

Assume Cocoa has been compiled, its Python environment is active and the
working directory is `cocoa/Cocoa`. Use the [common Linux or macOS thread
setup](../README.md#common-setup), with BLAS at one thread.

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

**Step :four:** Run the driver. `--reference` names the revision whose
`basics.c` is the comparison layout. `--output` names a
fresh directory outside the source tree.

```bash
python shared_test_units/tests/native_checks/allocator_zero_check/run_checks.py \
  --reference 2bc4500a9a55c1c4dcbe26952e0cfd658846fdc5 \
  --output /tmp/cosmolike_allocator_zero_check
```

The script writes compiler commands, source/executable/output hashes and
comparison results to `results.json`. Each build and process has its own
log.

The recorded commands use `${ROOTDIR}`, `${CONDA_PREFIX}`,
`${C_COMPILER}` and `${OUTPUT}` for paths from the local environment.
The archived run names its LLVM installation `${LLVM_PREFIX}` and its
private build area `${SCRATCH}`.

Any failed build, assertion, sanitizer exit or layout mismatch stops the
script. It runs no survey likelihood and measures no performance. Full
data-vector and covariance comparisons belong to their project checks.

## Recorded results

The [saved validation record](validation_20261119.json) contains five
successful runs in each of the strict, UBSan and ASan modes. In the
recorded runs, positive layouts match the reference implementation, and
the candidate's empty and positive cases give identical output at one and
six OpenMP workers. The record predates the complex gamma and Hankel
groups; run the driver to check them.

The record pins the exact `basics.c`, driver sources, compiler commands,
executables and outputs it tested by SHA-256. Compare those hashes with
the current files before quoting its results for a changed tree. The
record does not extend the checks to negative or overflowing counts. Editing
`check_allocators.c` changes its hash relative to this dated archive.
