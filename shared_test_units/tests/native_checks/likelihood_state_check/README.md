# Frozen likelihood input state

[The helper](check_likelihood_state.py) copies project `tests/frozen/` inputs
to a private directory with `manifest_sha256.json`. It hashes the copied
files and rejects a changed input. [The tests](test_inputs.py) verify that a
later source change leaves the copy intact, a mixed source is rejected, and
a changed private copy is rejected before a numerical comparison. They use
small temporary files and need no compiled likelihood.

Start in `cocoa/Cocoa` with Cocoa's Python environment active. Follow the
[common thread setup](../README.md#common-setup) if running alongside other
native checks.

**Step :one:** Load Cocoa's paths.

```bash
source start_cocoa.sh
```

**Step :two:** Enter the core repository.

```bash
cd external_modules/code/cosmolike_core
```

**Step :three:** Run the three input-state tests.

```bash
python -m pytest -q shared_test_units/tests/native_checks/likelihood_state_check/test_inputs.py
```

These tests check input identity. A project must supply its own frozen cases
and likelihood comparison to test numerical predictions.
