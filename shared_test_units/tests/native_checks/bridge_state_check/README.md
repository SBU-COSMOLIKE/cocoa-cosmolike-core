# Bridge state transitions

The [driver](check_bridge_state.py) selects a compiled three-point extension
and runs each state sequence in a fresh process. It checks intrinsic-alignment
mode switches, source-bin resizing, named native refusals, model generations
and restoration of the initial state. A second compatible extension can be
compared with `--reference-interface` using bitwise fingerprints.

Start in `cocoa/Cocoa` with the Cocoa environment active and the selected
three-point project compiled. Follow the [common thread setup](../README.md#common-setup).

**Step :one:** Load Cocoa's paths.

```bash
source start_cocoa.sh
```

**Step :two:** Enter the core repository.

```bash
cd external_modules/code/cosmolike_core
```

**Step :three:** Select the compiled extension directory and its import name.
For DES 3PCF, set `INTERFACE` to the project interface folder and `MODULE` to
`cosmolike_des_3pcf_interface`.

```bash
export INTERFACE="$ROOTDIR/projects/des_3pcf/interface" MODULE=cosmolike_des_3pcf_interface
```

**Step :four:** Check state transitions with four OpenMP threads.

```bash
python shared_test_units/tests/native_checks/bridge_state_check/check_bridge_state.py --interface "$INTERFACE" --module "$MODULE" --threads 4
```

The final `PASS` line means every sequence completed its assertions. A
failure names the sequence or native refusal that disagreed. To compare
builds, add `--reference-interface` with the path to a compatible build.
