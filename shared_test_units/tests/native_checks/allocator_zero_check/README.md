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

The candidate build also tests `cdgamma` and the two Hankel kernels of
`basics.c` in seven groups. The test code does not call GSL. The
expected values come from Gamma identities and fixed mathematical
values, so they share no code with the functions under test.

The test leaves GSL's error handler at its default, which aborts on any
GSL error. Every valid input must therefore also run without one.

A point passes when every value is finite and the complex relative
difference |value - expected| / |expected| is within the limit, unless
the table says otherwise. Edges are fixed points on the domain
boundary. The remaining points come from a fixed generator, so macOS
and Linux test the same points.

| Group | What must hold | Points | Domain | Limit |
| --- | --- | --- | --- | --- |
| 1. Real values of `cdgamma` | Gamma(n) = (n-1)! and the values at ±1/2 and ±3/2, multiples of sqrt(pi) | 17 | real z = 1 to 12, 171, ±1/2 and ±3/2 | 1e-13; 5e-12 for Gamma(171) |
| 2. Underflow and in-place call | `cdgamma` at 0.5 + 500i returns (0, 0); `cdgamma(z, &z)` gives the bits of a separate output | 2 | z = 0.5 + 500i and 0.5 + i | exact |
| 3. Modulus lines | \|Gamma(1 + iy)\|^2 = pi y / sinh(pi y) and \|Gamma(1/2 + iy)\|^2 = pi / cosh(pi y) | 512 plus 4 edges | 0.05 ≤ \|y\| ≤ 80 | 2e-12 on the squared modulus |
| 4. Recurrence and conjugate symmetry | Gamma(z + 1) = z Gamma(z) and Gamma(conj z) = conj Gamma(z) | 2,048 plus 6 edges in each of two domains | 0.02 ≤ Re(z) ≤ 6, \|Im(z)\| ≤ 200; -8 ≤ Re(z) ≤ -0.1, 0.5 ≤ \|Im(z)\| ≤ 100 | 2e-12; 1e-13 for the symmetry |
| 5. Euler reflection | Gamma(z) Gamma(1 - z) sin(pi z) = pi, with sin(pi z) from real sines and hyperbolic functions | 2,048 plus 6 edges | -8 ≤ Re(z) ≤ -0.1, 0.5 ≤ \|Im(z)\| ≤ 100 | 2e-12 |
| 6. Legendre duplication | Gamma(z) Gamma(z + 1/2) = 2^(1 - 2z) sqrt(pi) Gamma(2z) | 2,048 plus 8 edges; 256 plus 2 edges | -4 ≤ Re(z) ≤ 4, 0.5 ≤ \|Im(z)\| ≤ 50; real 0.25 ≤ z ≤ 6 | 2e-12; 1e-13 on the real axis |
| 7. Reference values and Hankel kernels | Fixed reference values, exact kernel values and kernel identities (list below) | Listed below | \|x\| ≤ 600 | 1e-13 to 5e-12, or equal bits |

Group 7 checks fixed values and the kernel U_mu(q + ix) of Bessel order
mu:

- Reference values: ten for `cdgamma` and eight for
  `hankel_kernel_FT_3D`, computed in high-precision arithmetic and
  stored with 17 significant digits. They span -3.5 ≤ Re(z) ≤ 171,
  |Im(z)| ≤ 200 and |x| ≤ 600. Limits: 1e-13 for `cdgamma` and 1e-12
  for the kernel near the origin, 5e-12 farther out.
- Exact kernel values: U_mu(1) = mu (q = 1, x = 0) for mu = 0.5, 1, 2
  and 3.5, within 1e-13.
- Kernel identities at 2,048 points with |x| ≤ 600, |q| ≤ 0.95 and
  0 ≤ mu ≤ 5, plus 54 edges (x = 0, ±400, ±400.1, ±500, ±600;
  q = 0, ±0.95; mu = 0, 5):
  - unit modulus at zero tilt, |U_mu(ix)| = 1 within 2e-12;
  - conjugate symmetry, U_mu(q - ix) = conj U_mu(q + ix), 2e-12;
  - reciprocal, U_mu(q + ix) U_mu(-q - ix) = 1, 2e-12;
  - order shift, (1 + mu - q - ix) U_(mu+2)(q + ix) =
    (1 + mu + q + ix) U_mu(q + ix), 5e-12.
- Duplication bridge: U_(-1/2)(q + ix) U_(1/2)(q + ix)
  Gamma(1/2 - q - ix) = Gamma(1/2 + q + ix), within 5e-12, at 512
  points with |x| ≤ 100 and |q| ≤ 0.45, plus 9 edges (x = 0, ±100;
  q = 0, ±0.45). An error in the 2^(q + ix) factor of the kernel
  breaks it.
- Equal bits: `hankel_kernel_FT` and `hankel_kernel_FT_3D` agree bit
  for bit at integer orders 0 to 4. Each order has 600 points with
  |x| ≤ 600 and |q| ≤ 0.95, plus the nine x edges above at q = 0.5.

The edges near |x| = 400 are coverage points only. Both kernels use the
same log-ratio formula at every frequency. The comments above these
functions in `basics.c` list the input checks that stop the program.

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
