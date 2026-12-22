# Bridge inputs and cache checks

## Contents

1. [What is captured](#what-is-captured)
2. [Run](#run)
3. [Compare records](#compare-records)

## What is captured

The bridge reads CosmoLike's global structs and assembles plain-array
inputs for the three-point model. [The capture driver](capture.py) saves
physical inputs and then records bridge outputs and model generations.
Changing intrinsic alignment, feedback or the power prescription can change
the queries. A physical input change can require a new model.

The driver uses a project helper with `physical_inputs`, `baseline_input`,
`paired_input` and `install_bridge`. It captures varying and constant supplied
matter bispectra. Two-point alignment uses linear terms. Three-point outputs
retain quadratic terms. Select one compiled extension per process.

| Captured state | What to compare |
| --- | --- |
| Initial, changed and restored alignment | Numerical arrays and model generations across the same input sequence. |
| Feedback amplitude and power prescription | Output changes at the selected state and restoration afterward. |
| Varying and constant supplied bispectra | Array identities and values for both baseline cases. |
| One and several OpenMP workers | Matching numerical arrays with recorded thread counts. |

## Run

Start in `cocoa/Cocoa` with Cocoa and a three-point project interface
compiled, and Cocoa's environment active. Use the [common Linux or macOS
thread setup](../README.md#common-setup), with BLAS at one thread.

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

**Step :four:** Select a project helper and compiled extension. These are
DES 3PCF paths, with an output folder outside the core source tree.

```bash
export HELPER="$ROOTDIR/projects/des_3pcf/tests/cocoa_test_utils.py" MODULE=cosmolike_des_3pcf_interface INTERFACE="$ROOTDIR/projects/des_3pcf/interface" OUT="$ROOTDIR/projects/des_3pcf/chains/bridge_cache_capture"
```

**Step :five:** Create the output directory.

```bash
mkdir -p "$OUT"
```

**Step :six:** Save the physical inputs once.

```bash
python shared_test_units/tests/native_checks/bridge_cache_check/capture.py freeze --helper "$HELPER" --output "$OUT/inputs.npz"
```

**Step :seven:** Choose a distinct label for this build and thread count.

```bash
export LABEL=current_threads1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 OMP_DYNAMIC=FALSE
```

**Step :eight:** Capture the bridge output with one thread.

```bash
python shared_test_units/tests/native_checks/bridge_cache_check/capture.py capture --helper "$HELPER" --interface "$INTERFACE" --module "$MODULE" --inputs "$OUT/inputs.npz" --output "$OUT/$LABEL.npz" --threads 1
```

For another build or thread count, change `INTERFACE`, `LABEL`, the OpenMP
exports and `--threads` together. The driver accepts one through six threads.

## Compare records

Each `.npz` archive has an adjacent `.json` record with the build, input
identity, thread count and model-generation sequence. Compare array names,
shapes, dtypes and bytes across runs with the same frozen inputs. A capture
without both supplied tables needs a new freeze.
