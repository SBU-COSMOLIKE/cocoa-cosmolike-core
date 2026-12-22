# Supplied matter bispectrum validation

## Contents

1. [Input and output](#input-and-output)
2. [Capture a reference](#capture-a-reference)

## Input and output

The required input is an absolute matter bispectrum in `(Mpc/h)^6`. A
response ratio describes a different quantity. Both inputs use uniform-grid
validation, natural-cubic preparation and multilinear reads of logarithmic
values in `physics_grid_3pcf.c`. The baseline allocates no dummy response.

For ordered magnitudes $a \le b \le c$, table coordinates are redshift $z$,
$\ln(b/[h/{\rm Mpc}])$, $\ln(a/b)$ and $(c-b)/a$. The flat C-order
`log_bispectrum` array has the last coordinate varying fastest. Each uniform
axis needs at least four points. `boost` sets dense intervals per input
interval. `clamp=0` rejects queries outside the table, while `clamp=1` holds
the boundary value.

Production and notebook factories expose `PhysicsModelWithBispectrum` with a
`baseline` dictionary and the matter fraction `omega_m_z`. A change to power
or cosmology needs a corresponding new table. Models returned before a reset
keep their own arrays.

The [capture driver](capture_default.py) reads a project's controlled
inputs. Component 0 uses the supplied full matter bispectrum. Component 1
uses the tree-level expression. A full table does not provide separate
one-halo and three-halo terms.

| Check | What the record contains |
| --- | --- |
| Selected extension and input file | SHA-256 digests in the adjacent JSON. |
| Matter component 0 | Predictions from the supplied absolute bispectrum. |
| Matter component 1 | Tree-level predictions on the same controlled inputs. |
| Source readers and worker count | Separate saved array names and recorded thread count. |

## Capture a reference

Start in `cocoa/Cocoa` with Cocoa's environment active and the selected
three-point interface compiled. Use the [common Linux or macOS thread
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

**Step :four:** Select the DES 3PCF extension, input helper and a fresh
output directory. Replace these paths together for another project.

```bash
export INTERFACE="$ROOTDIR/projects/des_3pcf/interface" MODULE=cosmolike_des_3pcf_interface TESTS="$ROOTDIR/projects/des_3pcf/tests" OUT="$ROOTDIR/projects/des_3pcf/chains/supplied_baseline_capture"
```

**Step :five:** Create the output directory.

```bash
mkdir -p "$OUT"
```

**Step :six:** Set the first output label and one OpenMP thread.

```bash
export LABEL=threads1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 OMP_DYNAMIC=FALSE
```

**Step :seven:** Capture the supplied table output.

```bash
python shared_test_units/tests/native_checks/supplied_baseline_check/capture_default.py --interface "$INTERFACE" --module "$MODULE" --fixtures "$TESTS" --output "$OUT/$LABEL.npz" --threads 1
```

**Step :eight:** Set both the team size and its upper limit to four.

```bash
export LABEL=threads4 OMP_NUM_THREADS=4 OMP_THREAD_LIMIT=4
```

**Step :nine:** Repeat the capture in a new Python process.

```bash
python shared_test_units/tests/native_checks/supplied_baseline_check/capture_default.py --interface "$INTERFACE" --module "$MODULE" --fixtures "$TESTS" --output "$OUT/$LABEL.npz" --threads 4
```

Compare like-for-like arrays across compatible builds and
identical input files. The adjacent JSON records extension and input digests
and identifies the available components.
