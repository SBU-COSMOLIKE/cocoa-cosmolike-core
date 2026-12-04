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
