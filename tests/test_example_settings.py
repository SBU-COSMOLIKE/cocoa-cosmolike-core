from dataclasses import FrozenInstanceError, asdict, replace
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def examples(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "python" / "examples"),
    )
    import _clusters
    from cosmolike_notebook_utils import _synthetic_optical as _optical

    return _optical, _clusters


def test_optical_settings_and_overrides(examples):
    optical, _ = examples
    real = optical.resolve_settings("mcmc")
    fourier = optical.resolve_settings("mcmc")
    assert real.accuracy_boost == real.pk_z_refinement == 1
    assert fourier.accuracy_boost == fourier.pk_z_refinement == 1
    assert real.nonlimber_zmax == 4.5
    assert fourier.nonlimber_zmax == 4.5
    assert optical.resolve_prediction_settings(None) == fourier
    assert optical.resolve_prediction_settings(np.array([2.5, 900.])) == real

    resolved = optical.resolve_prediction_settings(
        np.array([2.5, 900.]),
        real,
        nonlimber_zmax=5.0,
        pk_z_refinement=2,
    )
    assert resolved.nonlimber_zmax == 5.0
    assert resolved.pk_z_refinement == 2
    assert real.nonlimber_zmax == 4.5 and real.pk_z_refinement == 1
    camb = optical.prediction_camb_parameters(resolved)
    assert camb["pk_z_refinement"] == resolved.pk_z_refinement
    assert camb["CLAccuracyBoost"] == resolved.accuracy_boost
    assert camb["kmax"] == resolved.kmax
    with pytest.raises(FrozenInstanceError):
        real.nonlimber_boost = 2.0
    with pytest.raises(TypeError):
        optical.PredictionSettings(2.0)
    with pytest.raises(TypeError):
        optical.resolve_prediction_settings(None, typo=1)


@pytest.mark.parametrize("changes", [
    {"accuracy_boost": True}, {"nonlimber_boost": 0.},
    {"nonlimber_zmax": 3.0}, {"nonlimber_lmax": 31},
    {"nonlimber_lmax": 32.2}, {"pk_z_refinement": 1.5},
    {"pk_k_refinement": 0}, {"gg_tolerance": np.nan},
    {"kmax": 0.}, {"integration_accuracy": 127},
])
def test_optical_refuses_settings(examples, changes):
    optical, _ = examples
    with pytest.raises(ValueError):
        replace(optical.resolve_settings("mcmc"), **changes)


@pytest.mark.parametrize("field", ["accuracy_boost", "cluster_magnification"])
def test_real_mean_bounds_refuse_timedelta(examples, field):
    optical, cluster = examples
    for settings in (optical.resolve_settings("mcmc"), cluster.CLUSTER_4X2PT):
        with pytest.raises(ValueError, match=field):
            replace(settings, **{field: np.timedelta64(1, "s")})


def test_cluster_settings_and_overrides(examples):
    _, cluster = examples
    four = cluster.CLUSTER_4X2PT
    six = cluster.CLUSTER_6X2PT
    assert four.lmax == six.lmax == 100000
    assert four.adopt_limber_ss == six.adopt_limber_ss == 1
    with pytest.raises(ValueError, match="adopt_limber_ss"):
        cluster.resolve_mean_settings(6, adopt_limber_ss=0)
    assert four.nonlimber_lmax == six.nonlimber_lmax == 225
    assert four.cluster_magnification == six.cluster_magnification == -2.
    assert four.integration_accuracy == 0
    assert six.integration_accuracy == 0
    assert six.integration_accuracy_ss == 1.
    assert six.integration_accuracy_gs == 1.
    assert cluster.resolve_mean_settings(4) == four
    assert cluster.resolve_mean_settings(6) == six
    resolved = cluster.resolve_mean_settings(
        6,
        six,
        integration_accuracy_ss=2.,
        cluster_magnification=-1.5,
        pk_z_refinement=2,
    )
    assert resolved.integration_accuracy_ss == 2.
    assert resolved.cluster_magnification == -1.5
    assert six.integration_accuracy_ss == 1. and six.cluster_magnification == -2.
    camb = cluster.mean_camb_parameters(resolved)
    assert camb["pk_z_refinement"] == resolved.pk_z_refinement
    assert camb["CLAccuracyBoost"] == resolved.accuracy_boost
    with pytest.raises(FrozenInstanceError):
        four.lmax = 2000
    with pytest.raises(TypeError):
        cluster.ClusterMeanSettings(2.0)
    with pytest.raises(TypeError):
        cluster.resolve_mean_settings(4, typo=1)


@pytest.mark.parametrize("changes", [
    {"cluster_magnification": np.nan}, {"accuracy_boost": 0.},
    {"nonlimber_lmax": 100001}, {"lmax": 80},
    {"lmax": 75000.0}, {"integration_accuracy": False},
    {"integration_accuracy_ss": 0.}, {"integration_accuracy_gs": -1.},
    {"pk_k_refinement": True}, {"pk_z_refinement": 0},
])
def test_cluster_refuses_settings(examples, changes):
    _, cluster = examples
    with pytest.raises(ValueError):
        replace(cluster.CLUSTER_6X2PT, **changes)


@pytest.mark.parametrize("fourier", [False, True])
def test_optical_archive_settings_are_scalar(examples, tmp_path, fourier):
    optical, _ = examples
    from lsst_y1_3x2pt import survey_inputs

    survey = survey_inputs()
    theta_edges = None if fourier else np.array([2.5, 5., 10.])
    scale = np.array([5., 10.])
    signal = np.arange(6.).reshape(3, 2)
    matrix = np.eye(signal.size)
    result = dict(
        signal=signal,
        rows=np.array([[0, 5, 5], [2, 0, 5], [3, 0, 0]]),
        total=matrix,
        gaussian=matrix,
        ssc=matrix,
        cng=matrix,
        band_edges=np.array([3, 7, 13]),
    )
    resolved = optical.resolve_prediction_settings(theta_edges, gg_tolerance=0.0)
    data = optical.package_archive(
        survey=survey,
        signal=signal,
        scale=scale,
        covariance_result=result,
        theta_edges=theta_edges,
        mean_settings=resolved,
    )
    np.testing.assert_array_equal(data["signal"], signal.ravel())
    np.testing.assert_array_equal(data["covariance"], matrix)
    path = tmp_path / "optical.npz"
    np.savez(path, **data)
    with np.load(path, allow_pickle=False) as saved:
        assert len(saved["probe"]) == signal.size
        for name, value in asdict(resolved).items():
            check_scalar(saved, name, value)


def test_cluster_scale_mask_and_archive(examples, tmp_path):
    _, cluster = examples
    lens, source, selection = cluster.analytic_catalogs()
    layout = cluster.build_observable_layout(lens=lens, source=source)
    mask, probe, theta, bins = cluster.scale_mask(
        layout=layout, lens=lens, source=source, cluster=selection,
    )
    counts = layout["count_positions"]
    assert np.all(mask[counts])
    np.testing.assert_array_equal(probe[counts], "N")
    np.testing.assert_array_equal(theta[counts], 0.)
    last_y = layout["cluster_lensing_positions"][:, -1]
    assert np.all(probe[last_y] == "Y_cs")
    assert not np.any(mask[last_y])
    assert np.any(mask[probe == "Y_cs"])

    # A small sublayout gives an exact row-selection and matrix-slicing check.
    selected = np.array([0, 1, 2, 4, 5])
    probe = np.array(["w_gg", "w_cg", "N", "w_gg", "Y_cs", "w_cc", "xi_plus"])
    bins = np.array([[0, 0], [6, 0], [6, -1], [3, 3],
                     [6, 18], [6, 7], [18, 18]])
    signal = np.arange(len(probe), dtype=float)
    matrix = np.arange(signal.size**2, dtype=float).reshape(signal.size, signal.size)
    joint = dict(
        total=matrix,
        gaussian=matrix,
        ssc=matrix,
        cng=matrix,
        settings=dict(
            cluster_cng_model="test",
            count_cross_model="test",
            omitted_terms=[],
        ),
    )
    settings = dict(ell_max=100000, nonlimber_lmax=1000)
    mean = cluster.resolve_mean_settings(4, lmax=80000, cluster_magnification=-1.5)
    data = cluster.package_archive(
        lens=lens,
        source=source,
        cluster=selection,
        signal=signal,
        joint=joint,
        settings=settings,
        mask=np.ones(signal.size, dtype=bool),
        probe=probe,
        theta=np.arange(signal.size),
        bins=bins,
        n_probes=4,
        mean_settings=mean,
    )
    np.testing.assert_array_equal(data["signal"], signal[selected])
    np.testing.assert_array_equal(data["covariance"], matrix[np.ix_(selected, selected)])
    path = tmp_path / "cluster.npz"
    np.savez(path, **data)
    with np.load(path, allow_pickle=False) as saved:
        assert saved["mean_lmax"].item() == mean.lmax
        assert saved["mean_lmax_nonlimber"].item() == mean.nonlimber_lmax
        assert saved["cluster_magnification"].item() == mean.cluster_magnification
        for name, value in asdict(mean).items():
            if name not in ("nonlimber_lmax", "cluster_magnification"):
                check_scalar(saved, name, value)



def check_scalar(saved, name, value):
    if name == "cluster_magnification":
        return
    archive_name = {
        "nonlimber_lmax": "lmax_nonlimber",
        "nonlimber_boost": "nonlimber_accuracyboost",
        "gg_tolerance": "nonlimber_tolerance_gg",
        "gs_tolerance": "nonlimber_tolerance_gs",
        "ss_tolerance": "nonlimber_tolerance_ss",
    }.get(name, name)
    assert saved[f"mean_{archive_name}"].item() == value


@pytest.mark.parametrize("key, cutoff, fpt", [
    ("mcmc", 10., 1), ("post", 120., 2), ("fisher", 15., 1),
])
def test_mean_settings_are_common_but_covariance_is_independent(examples, key, cutoff, fpt):
    from _common import COSMOLOGY, covariance_camb_parameters, mean_metadata

    optical, cluster = examples
    selected = optical.resolve_prediction_settings(None, key)
    assert selected.adopt_limber_ss == 0
    cluster_settings = replace(selected, adopt_limber_ss=1)
    assert cluster_settings == cluster.resolve_mean_settings(4, key)
    assert cluster_settings == cluster.resolve_mean_settings(6, key)
    for parameters in (optical.prediction_camb_parameters, cluster.mean_camb_parameters):
        args = parameters(selected)
        assert args["settings"] == key
        assert args["kmax"] == cutoff
        assert args["pk_z_refinement"] == 1
    fields = mean_metadata(selected)
    assert fields["mean_kmax"] == cutoff
    assert fields["mean_fastpt_refinement"] == fpt
    assert fields["mean_settings_key"] == key
    assert fields["mean_lmax_nonlimber"] == selected.nonlimber_lmax
    assert all(np.isscalar(value) for value in fields.values())
    covariance = covariance_camb_parameters(COSMOLOGY)
    assert not covariance["settings"].explicit_accuracy
    assert covariance["kmax"] == 20
    assert covariance["k_per_logint"] == 20
