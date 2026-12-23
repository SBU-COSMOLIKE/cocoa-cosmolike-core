"""Exercise the survey plot adapters against the installed notebook helpers."""

from pathlib import Path
import runpy

import numpy as np
import pytest

mpl = pytest.importorskip("matplotlib")
mpl.use("Agg")
from matplotlib import pyplot as plt

# These examples live in the checkout and can run from an unrelated folder.
plots = runpy.run_path(str(Path(__file__).resolve().parents[1] / "python/examples/_plots.py"))


def test_masked_correlation_drops_null_rows_and_preserves_block_order():
    # The terminal localized shear measurement has zero variance. Keeping
    # that row during normalization would make the correlation undefined.
    data = dict(
        mask=np.array([True, False, True]),
        covariance=np.array([[4., 0., -1.], [0., 0., 0.], [-1., 0., 1.]]),
        probe=np.array(["Y_cs", "Y_cs", "N"]),
    )
    _, fig = next(plots["matrix_figures"](data, "Cluster lensing"))
    try:
        ax = fig.axes[0]
        np.testing.assert_allclose(ax.images[0].get_array(), [[1., -.5], [-.5, 1.]])
        assert [t.get_text() for t in ax.get_yticklabels()] == [r"$Y_{cs}$", "$N$"]
    finally:
        plt.close(fig)


def test_catalog_bins_follow_the_angles_before_scale_cuts():
    # Native IDs 4 and 5 refer to source bins 0 and 1. The angular rows
    # arrive in reverse order. Even the cut angle belongs to the model curve.
    data = dict(
        probe=np.array(["xi_plus", "xi_plus"]), bins=np.array([[4, 5], [4, 5]]),
        field_type=np.array(["galaxy"] * 4 + ["source"] * 2),
        field_redshift_bin=np.array([0, 1, 2, 3, 0, 1]),
        theta_arcmin=np.array([10., 5.]), signal=np.array([0.3, -0.5]),
        mask=np.array([True, False]),
    )
    scale, values, measured = plots["_pack"](
        data, "xi_plus", "theta_arcmin", (2, 2), symmetric=True,
    )
    np.testing.assert_array_equal(scale, [5., 10.])
    np.testing.assert_array_equal(values[:, 0, 1], [-0.5, 0.3])
    np.testing.assert_array_equal(values[:, 1, 0], values[:, 0, 1])
    assert measured[0, 1] and not measured[0, 0]


def test_one_cosmology_uses_the_notebook_panels_and_local_lens_ids():
    # The two lenses have catalog IDs 2 and 3. Only the first has
    # retained bands, but both have a full model in the archive.
    data = dict(
        probe=np.array(["gg"] * 6),
        bins=np.repeat([[2, 2], [3, 3]], 3, axis=0),
        field_type=np.array(["source", "source", "galaxy", "galaxy"]),
        field_redshift_bin=np.array([0, 1, 0, 1]),
        lens_nz=np.zeros((3, 3)), source_nz=np.zeros((3, 3)),
        ell=np.tile([50., 300., 2500.], 2),
        signal=np.array([3., 2., 1., 9., 6., 3.]) * 1.e-6,
        mask=np.array([True, True, False, False, False, False]),
    )
    name, fig = next(plots["optical_figures"](data))
    try:
        assert name == "clustering"
        assert len(fig.axes) == 2 and not fig.legends
        assert fig.axes[0].get_shared_y_axes().joined(*fig.axes)
        for ax in fig.axes:
            line, = ax.lines
            assert mpl.colors.to_hex(line.get_color()) == "#0072b2"
            assert line.get_marker() == "None"
            np.testing.assert_array_equal(line.get_xdata(), data["ell"][:3])
            # The per-panel scale factor preserves the shape of each spectrum.
            np.testing.assert_allclose(line.get_ydata()/line.get_ydata()[-1], [3., 2., 1.])
    finally:
        plt.close(fig)


def test_aperture_panels_show_only_the_des_vector():
    data = dict(
        theta_arcmin=np.array([7., 14., 25., 40.]),
        mask=np.ones(4, dtype=bool),
        bins=np.zeros((4, 3), dtype=int),
        probe=np.full(4, "Map3"),
        signal=np.array([8., 4., 2., 1.]) * 1.e-9,
    )
    (name, fig), = plots["figures"](data, "des_3pcf")
    try:
        assert name == "aperture"
        ax = fig.axes[0]
        np.testing.assert_array_equal(ax.lines[0].get_xdata(), data["theta_arcmin"])
        np.testing.assert_allclose(ax.lines[0].get_ydata(), data["signal"], atol=0)
        assert not ax.collections
    finally:
        plt.close(fig)


def _plot_cases():
    from cosmolike_notebook_utils import plot_datavectors as optical
    from cosmolike_notebook_utils import plot_datavectors_cluster as cluster

    theta = np.array([1., 5., 30., 600.])
    ell = np.array([30., 50., 100., 200.])
    signal = np.ones((4, 1, 1))*1.e-3
    clusters = signal[..., None]
    counts = np.arange(1., 5.)[:, None]
    return [
        (optical.plot_C_ss_tomo_limber, dict(ell=ell, C_ss=[signal])),
        (optical.plot_C_gg_tomo, dict(ell=ell, C_gg=[signal])),
        (optical.plot_C_gs_tomo_limber, dict(ell=ell, C_gs=[signal])),
        (optical.plot_xi, dict(pm=1, xi=[(theta, signal, signal)])),
        (optical.plot_gammat_tomo_limber, dict(theta_gammat=[(theta, signal)])),
        (optical.plot_wtheta_tomo, dict(theta_wtheta=[(theta, signal)])),
        (optical.plot_baryon_suppression,
         dict(log10k=np.linspace(-2., 1., 4), sup=[signal[:, 0, 0][None, :]])),
        (cluster.plot_N_cluster, dict(N=[counts])),
        (cluster.plot_gammat_cluster_tomo, dict(theta_gammat=[(theta, clusters)])),
        (cluster.plot_sigma_cluster_tomo, dict(theta_sigma=[(theta, clusters)])),
        (cluster.plot_wcc_tomo, dict(theta_wcc=[(theta, clusters)])),
        (cluster.plot_wcg_tomo, dict(theta_wcg=[(theta, clusters)])),
        (cluster.plot_C_cs_tomo_limber, dict(ell=ell, C_cs=[clusters])),
        (cluster.plot_C_cc_tomo_limber, dict(ell=ell, C_cc=[clusters])),
        (cluster.plot_C_cg_tomo_limber, dict(ell=ell, C_cg=[clusters])),
    ]


def test_all_plot_toggles_are_strictly_boolean(capsys):
    import inspect

    initial = plt.get_fignums()
    toggles = ("rescale", "colorbar", "richnesslegend", "show",
               "forcelinearyscale", "forcelinearxscale")
    for draw, args in _plot_cases():
        parameters = inspect.signature(draw).parameters
        for name in toggles:
            if name not in parameters:
                continue
            for bad in (0., 1., 2, np.array([0, 1])):
                options = dict(show=False, **args)
                options[name] = bad
                assert 0 == draw(**options), (draw.__name__, name, bad)
                assert "Bad Input" in capsys.readouterr().out
                assert plt.get_fignums() == initial


@pytest.mark.parametrize(
    "show, displays",
    [(1, True), (True, True), (np.bool_(True), True),
     (0, False), (False, False), (None, False),
     (np.int64(0), False), (np.bool_(False), False)],
)
def test_data_vector_plotters_share_display_contract(show, displays, monkeypatch):
    from matplotlib.figure import Figure

    calls = []
    monkeypatch.setattr(plt, "show", lambda: calls.append(True))
    monkeypatch.setattr(
        Figure, "show", lambda self, **kwargs: pytest.fail("Figure.show was called"),
    )
    before = set(plt.get_fignums())
    try:
        for draw, args in _plot_cases():
            old = len(calls)
            result = draw(show=show, **args)
            assert len(calls) == old + int(displays), draw.__name__
            if displays:
                assert result is None, draw.__name__
            else:
                fig, axes = result
                assert fig.number in plt.get_fignums(), draw.__name__
                assert axes is not None
                plt.close(fig)
    finally:
        for number in set(plt.get_fignums()) - before:
            plt.close(number)


def test_cluster_selector_types_are_checked_before_numpy_promotion():
    from cosmolike_notebook_utils import plot_datavectors_cluster as cluster

    for value in ([True, False, True, False], [0, True], 1.7,
                  "2", "abc", np.bool_(True), np.timedelta64(1, "s"),
                  np.array(2), np.array([[0, 1]])):
        assert cluster._select_bins(4, value) is None, repr(value)
    assert cluster._select_bins(4, [0, np.int64(2)]) == [0, 2]
    assert cluster._select_bins(4, np.array([0, 2])) == [0, 2]

    for value in (["01", "10"], [(0, 1, 2)], [(True, False)],
                  [(0.9, 1.7)], 1, np.array([0, 1]),
                  np.array([[0, 1], [1, 2]], dtype=float)):
        assert cluster._richness_pairs(4, value) is None, repr(value)
    assert cluster._richness_pairs(4, [(0, np.int64(1))]) == [(0, 1)]

    y = [np.ones((3, 2, 2, 2))]
    for value in (["01"], [(0, 1, 2)], [(True, False)],
                  [(0.9, 1.7)], 1, np.array([0, 1]),
                  np.array([[0, 1]], dtype=float)):
        assert cluster._cg_pairs(y, value) is None, repr(value)
    assert cluster._cg_pairs(y, [(np.int64(0), 1)]) == [(0, 1)]


def test_cluster_count_array_guards_leave_no_figures(capsys):
    from cosmolike_notebook_utils import plot_datavectors_cluster as cluster

    before = plt.get_fignums()
    for counts in ([np.ones(4)], [np.empty((2, 0))], np.ones((2, 3))):
        assert 0 == cluster.plot_N_cluster(N=counts, show=False)
        assert "Bad Input" in capsys.readouterr().out
        assert plt.get_fignums() == before
    assert 0 == cluster.plot_N_cluster(
        N=[np.ones((2, 1))], N_ref=np.array(5.0), show=False,
    )
    assert "Bad Input" in capsys.readouterr().out
    assert plt.get_fignums() == before


def test_cluster_public_selectors_reject_mixed_indices(capsys):
    from cosmolike_notebook_utils import plot_datavectors_cluster as cluster

    x = np.array([1., 2., 4.])
    before = plt.get_fignums()
    cases = [
        (cluster.plot_gammat_cluster_tomo,
         dict(theta_gammat=[(x, np.ones((3, 2, 1, 1)))], richness=[0, True])),
        (cluster.plot_wcc_tomo,
         dict(theta_wcc=[(x, np.ones((3, 2, 2, 1)))], pairs=[(True, False)])),
        (cluster.plot_wcg_tomo,
         dict(theta_wcg=[(x, np.ones((3, 2, 1, 1)))], pairs=[(0.9, 1.7)])),
    ]
    for draw, kwargs in cases:
        assert 0 == draw(show=False, **kwargs)
        assert "Bad Input" in capsys.readouterr().out
        assert plt.get_fignums() == before


def test_false_toggles_and_scalar_styles_preserve_curves():
    from cosmolike_notebook_utils import plot_datavectors as optical
    from cosmolike_notebook_utils import plot_datavectors_cluster as cluster

    ell = np.array([30., 50., 100., 200.])
    y = np.ones((4, 1, 1))*1.e-9
    expected = ell*(ell+1)*y[:, 0, 0]/(2.*np.pi)
    for toggle in (None, False, np.bool_(False), 0, np.int64(0)):
        figure, axes = optical.plot_C_ss_tomo_limber(
            ell=ell,
            C_ss=[y, 2.*y],
            param=[0., 1.],
            rescale=toggle,
            colorbar=toggle,
            show=toggle,
            linestyle="--",
            linewidth=2.,
        )
        try:
            assert len(figure.axes) == 1
            rows = axes[0, 0].lines
            assert [line.get_linestyle() for line in rows] == ["--", "--"]
            assert [line.get_linewidth() for line in rows] == [2., 2.]
            np.testing.assert_array_equal(rows[0].get_ydata(), expected)
        finally:
            plt.close(figure)

    counts = np.ones((4, 1))
    for marker, expected_markers in (
        ((3, 0), [(3, 0), (3, 0)]),
        ((4, 1, 30.), [(4, 1, 30.), (4, 1, 30.)]),
        ([0, 1], [0, 1]),
    ):
        figure, axes = cluster.plot_N_cluster(
            N=[counts, 2.*counts], marker=marker, show=False,
        )
        try:
            assert [line.get_marker() for line in axes[0].lines] == expected_markers
        finally:
            plt.close(figure)

    for style in ((0, (2, 3)), (None, (2, 3)), ("--", ":")):
        figure, axes = optical.plot_C_gg_tomo(
            ell=ell, C_gg=[y, 2.*y], linestyle=style, show=False,
            forcelinearyscale=np.bool_(True), forcelinearxscale=np.int64(1),
        )
        try:
            assert axes[0].get_xscale() == axes[0].get_yscale() == "linear"
            assert axes[0].lines[0].get_linestyle() == "--"
        finally:
            plt.close(figure)

    # Richness curves and the colorbar have independent toggles.
    clusters = np.ones((4, 2, 1, 1))
    figure, axes = cluster.plot_gammat_cluster_tomo(
        theta_gammat=[(ell, clusters)], richnesslegend=False, show=False,
    )
    try:
        assert len(axes[0].lines) == 2
        assert not figure.legends
    finally:
        plt.close(figure)


def test_style_cycles_and_label_sequences_are_validated_before_figures(capsys):
    from cosmolike_notebook_utils import plot_datavectors as optical
    from cosmolike_notebook_utils import plot_datavectors_cluster as cluster

    x = np.array([30., 50., 100., 200.])
    y = np.ones((4, 1, 1))
    cluster_y = y[..., None]
    cases = [
        (optical.plot_C_ss_tomo_limber, dict(ell=x, C_ss=[y])),
        (cluster.plot_N_cluster, dict(N=[np.ones((4, 1))])),
        (cluster.plot_gammat_cluster_tomo, dict(theta_gammat=[(x, cluster_y)])),
    ]
    initial = plt.get_fignums()
    malformed = [
        ("linestyle", []), ("linestyle", ()), ("linestyle", True),
        ("linestyle", 1), ("linestyle", (0, (-1., 2.))), ("linestyle", (0, (0., 0.))),
        ("linestyle", "invalid style"),
        ("marker", []), ("marker", ()), ("marker", False),
        ("marker", (0, 0)), ("marker", (-1, 1, 45)),
        ("marker", (3, True)), ("marker", ["", False]),
        ("linewidth", []), ("linewidth", ()), ("linewidth", True),
        ("linewidth", -1.), ("linewidth", np.inf),
        ("linewidth", np.nan), ("linewidth", "2."), ("linewidth", b"1"),
        ("legend", np.array("one")), ("legend", b"one"), ("legend", "one"),
        ("param", np.array(1.)), ("param", b"1"),
    ]
    for draw, args in cases:
        for name, value in malformed:
            assert 0 == draw(show=False, **args, **{name: value})
            assert "Bad Input" in capsys.readouterr().out
            assert initial == plt.get_fignums()
    for draw, args in _plot_cases():
        if draw.__name__ in (
            "plot_C_cs_tomo_limber", "plot_C_cc_tomo_limber",
            "plot_C_cg_tomo_limber", "plot_gammat_cluster_tomo",
            "plot_sigma_cluster_tomo", "plot_wcc_tomo", "plot_wcg_tomo",
        ):
            assert 0 == draw(show=False, richnesslabel=np.array("one"), **args)
            assert initial == plt.get_fignums()
    assert 0 == optical.plot_baryon_suppression(
        log10k=np.log10(x), sup=[y[:, 0, 0][None, :]],
        zlabels=np.array("one"), show=False,
    )
    assert initial == plt.get_fignums()


@pytest.mark.parametrize("rescale", [False, True])
def test_optical_nan_limits_ignore_curve_order_and_keep_full_xi_range(rescale, capsys):
    from cosmolike_notebook_utils import plot_datavectors as optical

    theta = np.array([.25, 2., 70., 900.])
    high = np.full((4, 1, 1), 4.)
    high[1] = np.nan
    low = np.ones((4, 1, 1))
    for curves in ([high, low], [low, high]):
        xi = [(theta, curve, curve) for curve in curves]
        with pytest.warns(UserWarning, match="Skipped 1 non-finite") as record:
            figure, axes = optical.plot_xi(xi=xi, pm=1, rescale=rescale, show=False)
        try:
            # Matplotlib can also emit parser deprecations while drawing labels.
            assert 1 == sum(str(w.message).startswith("Skipped ") for w in record)
            axis = axes[0, 0]
            assert axis.get_xlim() == (.25, 900.)
            ymin, ymax = axis.get_ylim()
            for line in axis.lines:
                finite = line.get_ydata()[np.isfinite(line.get_ydata())]
                assert np.all(ymin <= finite)
                assert np.all(finite <= ymax)
        finally:
            plt.close(figure)
    initial = plt.get_fignums()
    invalid = np.full_like(high, np.nan)
    assert 0 == optical.plot_xi(
        pm=1, xi=[(theta, invalid, invalid)], rescale=rescale, show=False,
    )
    assert "no finite values" in capsys.readouterr().out
    assert plt.get_fignums() == initial


@pytest.mark.parametrize("mode", ["absolute", "rescaled", "ratio"])
def test_cluster_panel_limits_include_measured_values_and_valid_errors(mode):
    from cosmolike_notebook_utils import plot_datavectors_cluster as cluster

    theta = np.array([3., 15., 50., 200.])
    curve = np.arange(1., 5.)[:, None, None, None]*1.e-4
    values = np.array([.5, 7., np.nan, 12.])[:, None, None, None]*1.e-4
    errors = np.array([.75, 1., 10000., .2])[:, None, None, None]*1.e-4
    reference = (theta, curve) if mode == "ratio" else None
    figure, axes = cluster.plot_gammat_cluster_tomo(
        theta_gammat=[(theta, curve)],
        data=(theta, values, errors),
        gammat_ref=reference,
        rescale=mode == "rescaled",
        show=False,
    )
    try:
        axis = np.ravel(axes)[0]
        points = axis.containers[0].lines[0]
        assert len(points.get_ydata()) == 3
        low, high = axis.get_ylim()
        if reference is None:
            factor = axis.lines[0].get_ydata()[0]/curve[0, 0, 0, 0]
            assert 0. < low <= .5e-4*factor
            assert high >= 12.2e-4*factor
        else:
            assert low <= -.5-.75
            assert high >= 12.2/4.-1.
        assert np.all(low <= points.get_ydata())
        assert np.all(points.get_ydata() <= high)
    finally:
        plt.close(figure)


@pytest.mark.parametrize("ratio", [False, True])
def test_count_limits_include_data_and_errors(ratio):
    from cosmolike_notebook_utils import plot_datavectors_cluster as cluster

    count = np.ones((4, 1))*10.
    values = np.array([2., 60., -1., np.nan])[:, None]
    errors = np.array([3., 8., 1., 1.e10])[:, None]
    figure, axes = cluster.plot_N_cluster(
        N=[count], N_ref=count if ratio else None,
        data=(values, errors), show=False,
    )
    try:
        axis = axes[0]
        low, high = axis.get_ylim()
        data = axis.containers[0].lines[0].get_ydata()
        if ratio:
            assert len(data) == 3
            assert low <= -1.2
            assert high >= 5.8
        else:
            assert len(data) == 2
            assert 0. < low <= 2.
            assert high >= 68.
    finally:
        plt.close(figure)


def test_cluster_limits_skip_excluded_panels_and_warn_only_about_visible_data():
    from cosmolike_notebook_utils import plot_datavectors_cluster as cluster

    theta = np.array([3., 10., 30., 200.])
    curve = np.ones((4, 1, 2, 1))
    curve[:, :, 1, :] = 0.
    measured = curve.copy()
    measured[:, :, 1, :] = 1.e12
    measured[0, :, 0, :] = .001
    measured[1:, :, 0, :] = 3.
    figure, axes = cluster.plot_gammat_cluster_tomo(
        theta_gammat=[(theta, curve)], data=(theta, measured, None),
        rescale=True, ydecades=None, show=False,
    )
    try:
        assert max(axes[0].get_ylim()) < 10.
        assert axes[0].get_ylim()[0] <= .001
        assert len(axes[1].containers) == 0
    finally:
        plt.close(figure)

    with pytest.warns(UserWarning, match="clipped 4 measured data points"):
        figure, axes = cluster.plot_gammat_cluster_tomo(
            theta_gammat=[(theta, curve)], data=(theta, measured, None),
            ylim=[.9, 1.1], thetashow=[5., 100.], show=False,
        )
    plt.close(figure)
    with pytest.warns(UserWarning, match="clipped 1 measured data points"):
        figure, axes = cluster.plot_gammat_cluster_tomo(
            theta_gammat=[(theta, curve)], data=(theta, measured, None),
            ydecades=1, rescale=True, show=False,
        )
    plt.close(figure)


def test_cluster_nonfinite_prediction_limits_and_no_leaked_figures(capsys):
    from cosmolike_notebook_utils import plot_datavectors_cluster as cluster

    theta = np.array([3., 15., 50., 200.])
    curve = np.ones((4, 1, 1, 1))
    partial = curve.copy()
    partial[1] = np.inf
    for rescale in (False, True):
        with pytest.warns(UserWarning, match="Skipped 1 non-finite"):
            figure, axes = cluster.plot_gammat_cluster_tomo(
                theta_gammat=[(theta, partial)], rescale=rescale, show=False,
            )
        try:
            assert np.isfinite(axes[0].get_ylim()).all()
        finally:
            plt.close(figure)
        initial = plt.get_fignums()
        assert 0 == cluster.plot_gammat_cluster_tomo(
            theta_gammat=[(theta, np.full_like(curve, np.nan))],
            rescale=rescale, show=False,
        )
        assert "no finite values" in capsys.readouterr().out
        assert plt.get_fignums() == initial

    counts = np.full((4, 1), np.nan)
    for reference in (None, np.ones_like(counts)):
        initial = plt.get_fignums()
        assert 0 == cluster.plot_N_cluster(N=[counts], N_ref=reference, show=False)
        assert "no finite values" in capsys.readouterr().out
        assert plt.get_fignums() == initial


def test_default_rescaled_cluster_limits_include_data_beyond_four_decades():
    from cosmolike_notebook_utils import plot_datavectors_cluster as cluster

    theta = np.array([3., 10., 30., 200.])
    model = np.ones((4, 1, 1, 1))
    data = model.copy()
    data[0] = 1.e-6
    figure, axes = cluster.plot_gammat_cluster_tomo(
        theta_gammat=[(theta, model)], data=(theta, data, None),
        rescale=True, show=False,
    )
    try:
        assert axes[0].get_ylim()[0] <= 1.e-6
    finally:
        plt.close(figure)
    with pytest.warns(UserWarning, match="clipped 1 measured data points"):
        figure, axes = cluster.plot_gammat_cluster_tomo(
            theta_gammat=[(theta, model)], data=(theta, data, None),
            rescale=True, ydecades=4, show=False,
        )
    plt.close(figure)
