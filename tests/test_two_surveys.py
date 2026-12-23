"""Check survey changes against predictions from independent processes."""

from pathlib import Path
import os
import subprocess
import sys

import numpy as np
import pytest


EXAMPLES = Path(__file__).resolve().parents[1] / "python" / "examples"

# Five real-space bins, eight real-space bins, then eight Fourier bins.
RUN = """
import sys
import numpy as np
sys.path.insert(0, sys.argv[1])
import lsst_y1_3x2pt, roman_fourier_3x2pt, roman_real_3x2pt
from cosmolike_notebook_utils._synthetic_optical import prediction
surveys = {
    "lsst": (lsst_y1_3x2pt.survey_inputs(), (), np.geomspace(2.5, 900., 27)),
    "real": (*roman_real_3x2pt.survey_inputs(), np.geomspace(2.5, 250., 16)),
    "fourier": (*roman_fourier_3x2pt.survey_inputs(), None),
}
names = sys.argv[3:]
results = [prediction(2, *surveys[name])[0] for name in names]
np.savez(sys.argv[2], **{f"{i}_{name}": result for i, (name, result) in enumerate(zip(names, results))})
"""


def run(path, *names):
    """Compute the named surveys, in order, in one new process."""
    env = {key: value for key, value in os.environ.items()
           if key not in ("ROOTDIR", "PYTHONPATH")}
    subprocess.run(
        [sys.executable, "-I", "-c", RUN, str(EXAMPLES), str(path), *names],
        check=True, cwd=path.parent, env=env,
    )
    with np.load(path) as saved:
        return [saved[f"{i}_{name}"] for i, name in enumerate(names)]


def test_surveys_in_one_process_match_new_processes(tmp_path):
    pytest.importorskip("camb")
    order = ["lsst", "real", "fourier", "lsst"]
    alone = {name: run(tmp_path / f"{name}.npz", name)[0] for name in set(order)}
    together = run(tmp_path / "together.npz", *order)
    for name, result in zip(order, together, strict=True):
        assert result.tobytes() == alone[name].tobytes(), name
