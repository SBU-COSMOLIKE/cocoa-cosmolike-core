"""Exercise bias-study cap comparisons with synthetic survey vectors."""

from contextlib import nullcontext
import hashlib
from types import SimpleNamespace

import numpy as np
import pytest

from shared_test_units import nonlimber_bias as bias


def _matched_cap_predictions():
    full = {}
    for suffix, offset in (("", [0., 0., 0.]), ("_cap600", [1., 2., 3.])):
        for mode, gg in (("fkem", 0.), ("svd5", 1.), ("svd16", 2.)):
            shear, galaxy_shear, clustering = offset
            full[mode + suffix] = np.tile(
                [1. + shear, 1. + galaxy_shear, clustering + gg, 4., 5., 6.], (50, 1),
            )
    return full


@pytest.mark.parametrize("sizes", [(1, 1, 1), (1, 1, 1, 1, 1, 1)])
def test_cross_cap_distances_include_shear_and_its_covariance(sizes):
    full = {mode: vector[:, :sum(sizes)] for mode, vector in _matched_cap_predictions().items()}
    precision = np.eye(sum(sizes))
    precision[0, 1] = precision[1, 0] = -.25

    pairs, scores, records = bias.projection_distances(full, sizes, precision, compare_caps=(600,))

    assert len(pairs) == len(scores) == 9
    for name in ("fkem_svd16", "fkem_cap600_svd16_cap600"):
        assert records[name]["focused_max"] == 4.
    for mode in bias.COMPARE_MODES:
        assert records[f"{mode}_{mode}_cap600"]["focused_max"] == 13.


@pytest.mark.parametrize("suffix", ["", "_cap600"])
@pytest.mark.parametrize("block", [0, 1])
def test_engine_pairs_require_exact_shear_and_galaxy_shear(suffix, block):
    full = _matched_cap_predictions()
    vector = full["svd16" + suffix]
    vector[0, block] = np.nextafter(vector[0, block], np.inf)

    with pytest.raises(AssertionError):
        bias.projection_distances(full, (1, 1, 1, 1, 1, 1), np.eye(6), compare_caps=(600,))


def test_limber_shear_remains_invariant_across_caps():
    full = _matched_cap_predictions()
    with pytest.raises(AssertionError):
        bias.projection_distances(
            full, (1, 1, 1, 1, 1, 1), np.eye(6), compare_caps=(600,),
            shear_invariant=True,
        )


def test_cross_cap_pairs_require_exact_cmb_lensing():
    full = _matched_cap_predictions()
    for mode in bias.COMPARE_MODES:
        full[mode + "_cap600"][0, 3] = np.nextafter(4., np.inf)

    with pytest.raises(AssertionError):
        bias.projection_distances(full, (1, 1, 1, 1, 1, 1), np.eye(6), compare_caps=(600,))


def test_mixed_cap_scores_include_shear_and_close(tmp_path, monkeypatch):
    fisher_file = tmp_path / "fisher.npz"
    np.savez(fisher_file, names=["b2"], center=[0.])
    fisher_hash = hashlib.sha256(fisher_file.read_bytes()).hexdigest()
    point_file = tmp_path / "bias_points.npz"
    np.savez(
        point_file, names=["b2"], values=np.arange(50).reshape(-1, 1),
        group=["prior"] * 25 + ["focused"] * 25, fisher_sha256=fisher_hash,
        mahalanobis2=np.ones(50), focused_inner=np.zeros(25, dtype=bool),
    )
    precision = np.array([[2., -.25, .5], [-.25, 3., -.25], [.5, -.25, 4.]])
    np.savez(
        tmp_path / "bias_comparison.npz",
        point_table_sha256=hashlib.sha256(point_file.read_bytes()).hexdigest(),
        fisher_sha256=fisher_hash, precision=precision, caps=[225, 600],
        svd16=np.tile([0., 0., 3.], (50, 1)),
        svd16_cap600=np.tile([0., 0., 0.], (50, 1)),
        fkem_cap600=np.tile([0., 0., 1.], (50, 1)),
    )
    mixed = np.array([1., 2., 3.])
    study = SimpleNamespace(
        dimension=1, sizes_getter="sizes",
        configuration=lambda *_args, **_kwargs: (None, None, None),
        model_at_center=lambda **_kwargs: (nullcontext(), mixed, precision),
        prediction=lambda **_kwargs: mixed,
    )
    monkeypatch.setattr(bias, "_check_bounded_points", lambda **_kwargs: None)
    monkeypatch.setattr(bias, "check_focused_groups", lambda **_kwargs: None)

    # Rank 50 has no rows when 51 ranks share the 50-point bank. Its
    # contribution must still concatenate with the populated ranks.
    gathered = []
    idle = SimpleNamespace(
        rank=50, size=51, gather=lambda batch, root: gathered.append(batch),
    )
    for comm in (idle, None):
        bias.BiasStudy.compare_stage(
            study, u=None, ci=SimpleNamespace(sizes=lambda: (1, 1, 1)),
            output=tmp_path, comm=comm, task="mixed", gs_cap=175,
        )
    indices, predictions, *_ = gathered[0]
    assert indices == []
    assert predictions["svd16"].shape == (0, 3)
    with np.load(tmp_path / "mixed_svd16_rank50.npz") as saved:
        assert saved["predictions"].shape == (0, 3)
    with np.load(tmp_path / "mixed_svd16_rank0.npz") as saved:
        stacked = np.concatenate([saved["predictions"], predictions["svd16"]])
        assert stacked.shape == (50, 3)

    with np.load(tmp_path / "mixed_caps.npz") as saved:
        assert saved["same_primary_gg"].item()
        assert saved["terms"].tolist() == [
            "full", "galaxy_shear", "clustering", "gs_gg_cross", "cosmic_shear", "ss_cross",
        ]
        expected = [[13., 12., 0., 0., 2., -1.],
                    [49., 12., 36., -3., 2., 2.],
                    [29., 12., 16., -2., 2., 1.]]
        np.testing.assert_array_equal(
            saved["against_references"], np.repeat(np.asarray(expected)[..., None], 50, axis=-1),
        )


@pytest.mark.parametrize("gs_cap, clustering_drift, passes", [
    (175, 0., True), (175, .1, False), (225, 0., False),
])
def test_timing_keeps_clustering_exact_and_shear_exact_at_the_same_cap(
    tmp_path, monkeypatch, gs_cap, clustering_drift, passes,
):
    points = tmp_path / "bias_points.npz"
    np.savez(points, names=["b2"], values=np.arange(11).reshape(-1, 1), group=["focused"] * 11)
    primary = np.tile([0., 0., 3.], (11, 1))
    np.savez(
        tmp_path / "bias_ranks.npz",
        point_table_sha256=hashlib.sha256(points.read_bytes()).hexdigest(),
        cap=225, ranks=[5, 16], precision=np.eye(3), against_rank16=np.zeros((2, 50)),
        svd5=primary, svd16=primary,
    )
    study = SimpleNamespace(
        cap=225, likelihood="toy", sizes_getter="sizes",
        configuration=lambda u, mode, gs_cap: ({"rank": int(mode.removeprefix("svd"))}, None, None),
    )
    ci = SimpleNamespace(sizes=lambda: (1, 1, 1))

    def measure(**kwargs):
        ci.rank = kwargs["info"]["rank"]
        return np.array([1., 2., 3. + clustering_drift]), None, {}, [1.], [1.]

    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    monkeypatch.setattr(bias, "require_timing_threads", lambda **_kwargs: None)
    monkeypatch.setattr(bias, "native_projection_controls", lambda ci: (gs_cap, 225, 1, ci.rank))
    monkeypatch.setattr("shared_test_units.accuracy_and_grid._measure", measure)
    monkeypatch.setattr("threadpoolctl.threadpool_info",
                        lambda: [{"user_api": "blas", "num_threads": 1}])

    args = (study, SimpleNamespace(CHI2_TOLERANCE=.2), ci, tmp_path, gs_cap)
    if passes:
        bias.BiasStudy.measure_ranks(*args)
        assert (tmp_path / "bias_timing.json").is_file()
    else:
        with pytest.raises(AssertionError):
            bias.BiasStudy.measure_ranks(*args)
