"""Check that diagnostics stay separate from the synthetic measurements."""

from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest


EXAMPLES = Path(__file__).resolve().parents[1] / "python" / "examples"


def example(
    directory,  # run outside the checkout
    script,     # filename in python/examples/
    *options,   # example's CLI options
):
    return subprocess.run(
        [sys.executable, str(EXAMPLES / script), *options],
        cwd=directory,
        capture_output=True,
        text=True,
        timeout=300,
    )


def test_debug_paths_are_checked_before_calculation(tmp_path):
    # A file already in use must remain byte-identical, including when it
    # cannot be opened as a valid forecast by --from-npz.
    path = tmp_path / "used.npz"
    path.write_bytes(b"keep this file")
    for arguments, diagnostic in [
        (["--debug", "used.npz"], "new .npz"),
        (["--debug", "out.npz", "--output", "./out.npz"], "different"),
        (["--from-npz", "used.npz", "--plots", "plots", "--debug"], "Omit --from-npz"),
    ]:
        result = example(
            tmp_path,
            "roman_real_3x2pt.py",
            *arguments,
        )
        assert 2 == result.returncode, result.stderr
        assert diagnostic in result.stderr
        assert [path] == list(tmp_path.iterdir())
        assert b"keep this file" == path.read_bytes()


def test_fiducial_debug_archive(tmp_path):
    pytest.importorskip("camb")
    result = example(
        tmp_path,
        "lsst_y1_fourier_cl_and_fisher.py",
        "--debug",
        "--threads",
        "2",
    )
    assert 0 == result.returncode, result.stderr
    assert "D(z)" in result.stdout
    assert "chi(z)" in result.stdout
    path = tmp_path / "lsst_y1_fourier_cl_and_fisher_debug.npz"
    with np.load(path, allow_pickle=False) as archive:
        for key in archive.files:
            assert key.startswith("fiducial_")
            assert np.isfinite(archive[key]).all(), key
        for quantity in ("D", "chi"):
            np.testing.assert_allclose(
                archive[f"fiducial_{quantity}_cosmolike"],
                archive[f"fiducial_{quantity}_camb"],
                rtol=1.e-12,
                atol=1.e-12,
            )
