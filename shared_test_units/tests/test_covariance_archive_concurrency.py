"""Test covariance archive publication without a numerical backend."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from cosmolike_notebook_utils.covariance import command_line as cli


@pytest.mark.parametrize("joint", [False, True])
def test_covariance_cli_preserves_a_concurrently_saved_archive(tmp_path, monkeypatch, joint):
    output = tmp_path / "forecast.npz"
    first_sibling = tmp_path / "forecast.1.npz"
    matrix = np.array([[2.0]])

    def read_configuration(**options):
        path = cli._archive_path(None, None, options["output_override"], options["overwrite"])
        return {}, dict(output=path, camb_path=None, threads=1, space="real", timing=False)

    def compute(**options):
        return dict(
            settings=dict(options["settings"]), stages_s={},
            gaussian=matrix, ssc=matrix, cng=matrix, total=matrix,
            signal=matrix, ssc_normalization_signal=matrix, rows=np.array([[3, 0, 0]]),
            coordinate=np.array([0.01]), coordinate_label="theta",
            geometry=matrix, coarse_ell=np.array([2.0]), pair_area_sr2=np.array([0.1]),
        )

    interface = SimpleNamespace(has_covariance=True, covariance=None, set_omp_threads=lambda n: None)
    survey = SimpleNamespace(initialize=lambda **options: None, compute=compute)
    publish = cli._publish_without_overwrite

    def publish_after_other_run(partial, path):
        if path == output:
            # Claim the requested path after this CLI has finished writing its
            # temporary archive, and occupy its first numbered alternative.
            np.savez(output, total=[[1.0]])
            np.savez(first_sibling, total=[[3.0]])
        publish(partial=partial, path=path)

    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    monkeypatch.setattr(cli, "load_run_configuration", read_configuration)
    monkeypatch.setattr(cli, "_publish_without_overwrite", publish_after_other_run)
    argv = ["covariance.yaml", "--output", str(output)]
    written = cli.run_covariance(interface, survey, argv=argv, joint=joint)
    assert written == tmp_path / "forecast.2.npz"
    with np.load(written) as archive:
        np.testing.assert_array_equal(archive["total"], matrix)
        assert json.loads(str(archive["settings_json"]))["execution"]["output"] == str(written)
    with np.load(output) as archive:
        np.testing.assert_array_equal(archive["total"], [[1.0]])
    with np.load(first_sibling) as archive:
        np.testing.assert_array_equal(archive["total"], [[3.0]])
    assert set(tmp_path.iterdir()) == {output, first_sibling, written}

    with pytest.raises(SystemExit) as error:
        cli.run_covariance(interface, survey, argv=argv, joint=joint)
    assert error.value.code == 2
    assert cli.run_covariance(interface, survey, argv=argv+["--overwrite"], joint=joint) == output
    with np.load(output) as archive:
        np.testing.assert_array_equal(archive["total"], matrix)


def test_failed_covariance_write_leaves_no_archive(tmp_path):
    def fail_after_writing(result, filename):
        filename.write(b"incomplete zip")
        raise OSError("write failed")

    result = {"settings": {"execution": {}}}
    with pytest.raises(OSError, match="write failed"):
        cli._save_without_overwriting(result, tmp_path / "forecast.npz", fail_after_writing)
    assert not list(tmp_path.iterdir())
