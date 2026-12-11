"""Check complete timing records and collective root failures without model builds."""

import os
from pathlib import Path
import subprocess
import sys


def test_complete_configuration_measurements(tmp_path):
    """Keep configuration order and reject incomplete timings or root setup failures."""
    core = Path(__file__).resolve().parents[2]
    environment = dict(os.environ)
    environment['ROOTDIR'] = str(tmp_path)
    environment['PYTHONPATH'] = str(core)
    program = '''
import numpy as np
from shared_test_units.accuracy_diagnostic import _check_root_error, _measure_cases


class FailedRoot:
    """Supply a root failure to the worker through an explicit communicator."""

    def bcast(self, value, root):
        """Return the failed root setup message."""
        assert root == 0
        return 'Root output directory exists'


try:
    _check_root_error(mpi_comm=FailedRoot(), error=None)
except RuntimeError as exc:
    assert str(exc) == 'Root output directory exists'
else:
    raise AssertionError('A worker ignored the root setup failure')
_check_root_error(mpi_comm=None, error=None)


def measured(**kwargs):
    """Produce complete or deliberately incomplete single-configuration timings."""
    value = kwargs['info']['likelihood']['survey'].get('factor', 1)
    count = value if value < 0 else 10
    return np.array([value]), np.eye(1), {}, [2.] * count, [1.] * count


info = {'likelihood': {'survey': {}}, 'theory': {'camb': {'extra_args': {}}}}
kwargs = dict(u=None, info=info, like='survey', target={}, timing=list(range(10)), threads=4, measure_fn=measured)
results, precision = _measure_cases(cases={'a': {}, 'b': {'likelihood': {'factor': 2}}}, **kwargs)
assert list(results) == ['a', 'b']
np.testing.assert_array_equal(results['b'][0], [2])
np.testing.assert_array_equal(precision, np.eye(1))
assert info['likelihood']['survey'] == {}
try:
    _measure_cases(cases={'incomplete': {'likelihood': {'factor': -1}}}, **kwargs)
except RuntimeError as exc:
    assert 'incomplete changing-point timings' in str(exc)
else:
    raise AssertionError('An incomplete configuration was accepted')
'''
    completed = subprocess.run(
        args=[sys.executable, '-c', program],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert 0 == completed.returncode, completed.stdout + completed.stderr


def test_settings_candidates(tmp_path):
    """Build the fixed configuration list from a synthetic model and native table.

    No model is built. The native table selects (0, 4, 1, 1); the
    configurations must be the MCMC settings, that baseline, the baseline
    with each non-integration control raised alone, the baseline with all
    of them raised, and the reference, in that order.
    """
    core = Path(__file__).resolve().parents[2]
    environment = dict(os.environ)
    environment['ROOTDIR'] = str(tmp_path)
    environment['PYTHONPATH'] = str(core)
    program = '''
import copy
import sys
import types
from pathlib import Path

import numpy as np
from shared_test_units.accuracy_diagnostic import _native_setting, _settings
from shared_test_units.common import HIGH_ACCURACY_CAMB_EXTRA_ARGS

table = Path(sys.argv[1])

# A native selection table: 4 setting columns, 6 families of distances
# and times, total time, passes, selected. The second row is selected.
rows = [
    [0, 1, 1, 1] + [3.0] * 6 + [0.1] * 6 + [0.6, 0, 0],
    [0, 4, 1, 1] + [1e-4] * 6 + [0.1] * 6 + [0.6, 1, 1],
    [3, 1, 1, 1] + [2e-5] * 6 + [0.2] * 6 + [1.2, 1, 0],
]
np.savetxt(table, np.array(rows, dtype=float))

u = types.SimpleNamespace(HIGH_ACCURACY_LIKELIHOOD={
    "accuracyboost": 3.0,
    "internal_accuracyboost": 2.0,
    "integration_accuracy": 10,
    "lmax": 200000,
    "kmax_boltzmann": 40.0,
})
likelihood = {
    "accuracyboost": 1.0,
    "internal_accuracyboost": 1.0,
    "integration_accuracy": 0,
    "lmax": 50000,
    "kmax_boltzmann": 5.0,
    "integration_accuracy_ss": 1.0,
    "integration_accuracy_gs": 1.0,
    "integration_accuracy_gg": 1.0,
}
camb = {"AccuracyBoost": 1.05, "k_per_logint": 10, "kmax": 5.0}
info = {"likelihood": {"survey": likelihood}, "theory": {"camb": {"extra_args": camb}}}
saved_info = copy.deepcopy(info)

name, changes, kind = _native_setting(u=u, path=table, custom=False)
assert name == "native L0(4,1,1)", name
assert kind == "accepted_native_tail_choice", kind
assert changes == {"likelihood": {
    "integration_accuracy": 0,
    "integration_accuracy_ss": 4.0,
    "integration_accuracy_gs": 1.0,
    "integration_accuracy_gg": 1.0,
}}, changes

cases = _settings(u=u, info=info, like="survey", overrides={}, native=(name, changes))
expected = [
    "ordinary",
    "native L0(4,1,1)",
    "native L0(4,1,1) + likelihood.accuracyboost=1.5",
    "native L0(4,1,1) + likelihood.accuracyboost=2",
    "native L0(4,1,1) + likelihood.accuracyboost=3",
    "native L0(4,1,1) + likelihood.internal_accuracyboost=2",
    "native L0(4,1,1) + likelihood.lmax=200000",
    "native L0(4,1,1) + likelihood.kmax_boltzmann=40",
    "native L0(4,1,1) + camb.AccuracyBoost=2",
    "native L0(4,1,1) + camb.k_per_logint=50",
    "native L0(4,1,1) + camb.kmax=50",
    "native L0(4,1,1) + raised other controls",
    "reference",
]
assert list(cases) == expected, list(cases)
assert info == saved_info, "the model was mutated"
assert cases["ordinary"] == {}

# Every candidate keeps the baseline integration setting and raises at
# most one other control; the all-raised case raises every one of them.
for case_name in expected[1:-1]:
    assert cases[case_name]["likelihood"].items() >= changes["likelihood"].items(), case_name
raised = cases["native L0(4,1,1) + raised other controls"]
assert raised["likelihood"] == dict(changes["likelihood"], accuracyboost=3.0,
                                    internal_accuracyboost=2.0, lmax=200000,
                                    kmax_boltzmann=40.0), raised
assert raised["camb"] == {key: HIGH_ACCURACY_CAMB_EXTRA_ARGS[key]
                          for key in ("AccuracyBoost", "k_per_logint", "kmax")}, raised
single = cases["native L0(4,1,1) + camb.k_per_logint=50"]
assert single == dict(changes, camb={"k_per_logint": 50}), single

# The reference: every control at its high value, integration level 10,
# the MCMC local factors.
reference = cases["reference"]
assert reference["likelihood"] == u.HIGH_ACCURACY_LIKELIHOOD, reference
assert reference["camb"] == raised["camb"], reference

# A control whose MCMC value already equals its reference value is not a
# candidate; without a native table only the reference is built.
info["likelihood"]["survey"]["internal_accuracyboost"] = 2.0
fewer = _settings(u=u, info=info, like="survey", overrides={}, native=(name, changes))
assert "native L0(4,1,1) + likelihood.internal_accuracyboost=2" not in fewer
assert len(fewer) == len(expected) - 1
assert list(_settings(u=u, info=info, like="survey", overrides={})) == ["reference"]

# Without a selected row the table gives the row with the smallest
# largest distance, here (3, 1, 1, 1).
rows[1][-1] = 0
np.savetxt(table, np.array(rows, dtype=float))
name, changes, kind = _native_setting(u=u, path=table, custom=True)
assert name == "native L3(1,1,1)", name
assert kind == "project_scan_best_accuracy_without_native_acceptance_retested_at_custom_point", kind
'''
    completed = subprocess.run(
        args=[sys.executable, '-c', program, str(tmp_path / 'native_integration_selection.txt')],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert 0 == completed.returncode, completed.stdout + completed.stderr
