import subprocess
import sys

import numpy as np
import pytest

import cosmolike_core as cl


@pytest.fixture
def model_args():
    z = np.linspace(0.0, 1.0, 8)
    k = np.geomspace(0.001, 100.0, 16)
    baseline = dict(
        z=np.linspace(0.0, 1.0, 4),
        logk=np.linspace(-12.0, 20.0, 4),
        logu=np.linspace(-20.0, 0.0, 4),
        v=np.linspace(0.0, 1.0, 4),
        log_bispectrum=np.zeros(4**4),
        boost=1,
        clamp=1,
    )
    return dict(
        k=k,
        p_linear0=np.ones_like(k),
        z=z,
        p_nonlinear=np.ones((z.size, k.size)),
        chi=2000.0*z,
        dz_dchi=np.full(z.size, 1.0/2000.0),
        growth=1.0/(1.0+z),
        sources=(z*(1.0-z))[None, :],
        omega_m=0.3,
        sigma8=0.8,
        baseline=baseline,
        omega_m_z=np.full(z.size, 0.3),
        los_zmin=0.02,
        nlos=8,
        kernel_nz=16,
        table_boost=1,
    )


@pytest.fixture
def notebook():
    cl.initialize(1)
    return cl.raw.threepcf.notebook


@pytest.fixture
def model(notebook, model_args):
    return notebook.PhysicsModelWithBispectrum(**model_args)


@pytest.fixture
def settings():
    return dict(
        ell_min=10.0, ell_max=100.0, epmu=0.001,
        nr=4, nu=4, nv=4, np=4, nshape=4, nell=4, npsi=4,
        nmu_log=4, nmu_linear=4, npu_log=2, npu_linear=2,
        npsi_log=0, npsi_linear=4, lmax=2, reference_mode=0,
        table_boost=1, multipole_boost=1, prepare_multipoles=1,
        psi_scale=0.1,
    )


@pytest.mark.parametrize(
    "field, value, match",
    [
        ("z", np.linspace(0.1, 1.0, 8), "start at zero"),
        ("chi", np.linspace(1.0, 2000.0, 8), "start at zero"),
        ("chi", np.zeros(8), "strictly increase"),
        ("source_z", np.linspace(0.0, 1.1, 8), "source_z"),
        ("sources", np.ones((1, 8)), "vanish"),
        ("sources", np.zeros((1, 8)), "trapezoid"),
        ("sources", -np.ones((1, 8)), "nonnegative"),
        ("k", np.linspace(0.001, 100.0, 16), "log k"),
        ("k", np.zeros(16), "positive"),
        ("kernel_nz", 3, "kernel_nz"),
        ("table_boost", -1, "table_boost"),
        ("los_zmin", 2.0, "los_zmin"),
        ("growth", np.full(8, 0.9), "growth"),
        ("omega_m", 0.0, "omega_m"),
        ("dz_dchi", np.zeros(8), "dz_dchi"),
        ("p_linear0", np.zeros(16), "power"),
        ("p_nonlinear", np.zeros((8, 16)), "power"),
        ("pixel_window", [1.0, -1.0], "nonnegative"),
        ("omega_m_z", np.zeros(8), "omega_m_z"),
        ("omega_m_redshift", np.linspace(0.0, 0.9, 8), "omega_m_z"),
    ],
)
def test_model_input_refusals(notebook, model_args, field, value, match):
    with pytest.raises(ValueError, match=match):
        notebook.PhysicsModelWithBispectrum(**{**model_args, field: value})
    model = notebook.PhysicsModelWithBispectrum(**model_args)
    assert np.isfinite(model.matter_notebook(sides=[[1., 1., 1.]],
                                            redshifts=[0.5])).all()


def test_source_segments(notebook, model_args):
    source_z = np.concatenate(([0.0], np.cumsum(np.arange(1., 13.))))
    source_z /= source_z[-1]
    with pytest.raises(ValueError, match="source_z.*uniform segments"):
        notebook.PhysicsModelWithBispectrum(
            **{**model_args, "source_z": source_z,
               "sources": (source_z*(1.0-source_z))[None, :]},
        )


@pytest.mark.parametrize("table", ["baseline", "feedback"])
@pytest.mark.parametrize("key, value", [
    ("boost", 0),
    ("clamp", 2),
    ("logk", [-12.0, -2.0, 1.0, 20.0]),
])
def test_log_table_validation(notebook, model_args, table, key, value):
    supplied = {**model_args["baseline"], key: value}
    if table == "feedback":
        supplied["log_power"] = np.zeros(4**2)
    with pytest.raises(ValueError, match="baseline/feedback|baseline and feedback"):
        notebook.PhysicsModelWithBispectrum(**{**model_args, table: supplied})


@pytest.mark.parametrize("method", [
    "projection_grid_notebook", "projection_grids_notebook", "projected_notebook",
    "multipoles_notebook", "aperture_full_notebook", "nla_power_notebook",
])
@pytest.mark.parametrize("problem", ["negative bin", "upper bin", "feedback"])
def test_projection_refusals(model, settings, method, problem):
    bins = [0, 0] if method == "nla_power_notebook" else [0, 0, 0]
    parameters = {}
    if problem == "negative bin":
        bins[-1] = -1
    elif problem == "upper bin":
        bins[-1] = 1
    else:
        parameters["feedback_amplitude"] = 1.0
    args = dict(bins=np.array(bins, dtype=np.int32), parameters=parameters)
    if method == "projection_grids_notebook":
        args["bins"] = [[0, 0, 0], bins]
    if method in {"projection_grid_notebook", "projection_grids_notebook"}:
        args["settings"] = settings
    elif method == "projected_notebook":
        args["sides"] = [[20.0, 20.0, 20.0]]
    elif method == "multipoles_notebook":
        args.update(ell=np.array([10., 20.]), lmax=2, nmu=4)
    elif method == "aperture_full_notebook":
        args.update(
            ell=np.array([20.]), dell=np.array([1.]), phi=np.array([1.]),
            dphi=np.array([2.*np.pi]), filters=np.ones((1, 3))*0.01,
        )
    else:
        args["ell"] = [20., 30.]
    match = "feedback_amplitude" if problem == "feedback" else "source bin"
    with pytest.raises(ValueError, match=match):
        getattr(model, method)(**args)
    assert np.isfinite(model.nla_power_notebook(ell=[20.], bins=[0, 0])).all()


@pytest.mark.parametrize("changes, match", [
    ({"sides": [[1., 1., 3.]]}, "triangle"),
    ({"sides": [[-1., 1., 1.]]}, "triangle"),
    ({"redshifts": [-0.1]}, "redshifts"),
    ({"redshifts": [1.1]}, "redshifts"),
    ({"component": 2}, "component"),
    ({"fb": np.nan}, "fb"),
])
def test_matter_points(model, changes, match):
    args = dict(sides=[[1., 1., 1.]], redshifts=[0.5])
    with pytest.raises(ValueError, match=match):
        model.matter_notebook(**{**args, **changes})
    assert np.isfinite(model.matter_notebook(**args)).all()


@pytest.mark.parametrize("method", ["TransformPlan", "TwoBesselPlan",
                                    "two_bessel_plan", "two_bessel"])
@pytest.mark.parametrize("changes, match", [
    ({"ell": [1., 2., 4.]}, "even"),
    ({"ell": [1., 2., 4., 9.]}, "uniformly"),
    ({"ell": [0., 2., 4., 8.]}, "positive"),
    ({"ell": np.geomspace(1e153, 1e155, 4)}, "ell squared"),
    ({"nu1": 0.5}, "nu1"),
    ({"nu2": 2.5}, "nu1"),
    ({"xy": 0.0}, "xy"),
    ({"dlnt": -1.0}, "dlnt"),
    ({"padding": -1}, "padding"),
    ({"window_width": 1.1}, "window_width"),
])
def test_fftlog_entry_points(notebook, method, changes, match):
    args = {"ell": np.geomspace(1., 8., 4)}
    if method == "TransformPlan":
        args.update(phi=[0.2], indices=[0, 1], lmax=2, mmax=2, npsi=0)
    elif method == "two_bessel":
        args.update(order1=0, order2=1)
        size = len(changes.get("ell", args["ell"]))
        args["integrand"] = np.ones((size, size))
    else:
        args["max_order"] = 2
    with pytest.raises(ValueError, match=match):
        getattr(notebook, method)(**{**args, **changes})


@pytest.mark.parametrize("changes, match", [
    ({"phi": [0.]}, "phi"),
    ({"phi": [np.pi]}, "phi"),
    ({"indices": [0, 4]}, "indices"),
    ({"indices": [1, 1]}, "indices"),
    ({"mmax": -1}, "mmax"),
    ({"npsi": 1}, "npsi"),
    ({"dphi": np.pi+0.1}, "dphi"),
])
def test_transform_plan_validation(notebook, changes, match):
    args = dict(ell=np.geomspace(1., 8., 4), phi=[0.2], indices=[0, 1],
                lmax=2, mmax=2, npsi=0)
    with pytest.raises(ValueError, match=match):
        notebook.TransformPlan(**{**args, **changes})
    assert np.isfinite(notebook.TransformPlan(**args).theta).all()


@pytest.mark.parametrize("psi, npsi", [([-0.1], 0), ([2.0], 0), ([0.2], 1)])
def test_legendre_coupling_refusals(notebook, psi, npsi):
    with pytest.raises(ValueError, match="psi"):
        notebook.legendre_coupling(psi=psi, npsi=npsi, lmax=2, mmax=2)
    valid = notebook.legendre_coupling(psi=[0.0, np.pi/2], npsi=0, lmax=2, mmax=2)
    assert np.isfinite(valid).all()


@pytest.mark.parametrize("method", ["projection_grid_notebook",
                                    "projection_grids_notebook"])
@pytest.mark.parametrize("changes", [
    {"ell_min": 0.0}, {"epmu": 0.1}, {"epmu": 1e-20}, {"npsi": 1},
    {"lmax": -1}, {"table_boost": 0}, {"prepare_multipoles": 2},
])
def test_grid_settings(model, settings, method, changes):
    bins = [0, 0, 0] if method == "projection_grid_notebook" else [[0, 0, 0]]
    with pytest.raises(ValueError, match="interpolation settings"):
        getattr(model, method)(bins=bins, settings={**settings, **changes})


@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize("reference", [0, 1])
def test_prepared_grid_queries(model, settings, notebook, batch, reference):
    configuration = {**settings, "reference_mode": reference}
    if batch:
        grid, = model.projection_grids_notebook(
            bins=[[0, 0, 0]], settings=configuration,
        )
    else:
        grid = model.projection_grid_notebook(bins=[0, 0, 0], settings=configuration)
    assert np.isfinite(grid.multipoles_notebook(ell=[10., 100.])).all()
    for ell in ([5., 20.], [20., 200.]):
        with pytest.raises(ValueError, match="prepared grid support"):
            grid.multipoles_notebook(ell=ell)
    with pytest.raises(ValueError, match="triangle"):
        grid.projected_notebook(sides=[[20., 20., 60.]])
    with pytest.raises(ValueError, match="prepared grid support"):
        grid.projected_notebook(sides=[[1., 1., 1.]])
    with pytest.raises(ValueError, match="prepared grid support"):
        grid.aperture_full_notebook(
            ell=np.array([1.]), dell=np.array([1.]), phi=np.array([1.]),
            dphi=np.array([2.*np.pi]), filters=np.ones((1, 3))*0.01,
        )
    assert np.isfinite(grid.projected_notebook(sides=[[20., 20., 20.]])).all()

    plan_args = dict(ell=np.geomspace(10., 100., 4), indices=[0, 1],
                     phi=[0.3], lmax=2, mmax=2, npsi=0)
    weights = dict(weights_real=np.ones((1, 4, 4)), weights_imag=np.zeros((1, 4, 4)))
    for changes, match in [
        ({"lmax": 1}, "lmax"),
        ({"projection": "X"}, "centroid"),
        ({"ell": np.geomspace(5., 100., 4)}, "prepared grid support"),
    ]:
        plan = notebook.TransformPlan(**{**plan_args, **changes})
        with pytest.raises(ValueError, match=match):
            notebook.aperture_from_grid(plan=plan, grid=grid, **weights)
    plan = notebook.TransformPlan(**plan_args)
    assert np.isfinite(notebook.aperture_from_grid(plan=plan, grid=grid, **weights)).all()


def test_grid_without_multipoles(model, settings, notebook):
    grid = model.projection_grid_notebook(
        bins=[0, 0, 0], settings={**settings, "prepare_multipoles": 0},
    )
    with pytest.raises(ValueError, match="prepare_multipoles"):
        grid.multipoles_notebook(ell=[10., 100.])
    plan = notebook.TransformPlan(ell=np.geomspace(10., 100., 4),
                                  indices=[0, 1], phi=[0.3], lmax=2, mmax=2)
    with pytest.raises(ValueError, match="prepare_multipoles"):
        notebook.aperture_from_grid(
            plan=plan, grid=grid, weights_real=np.ones((1, 4, 4)),
            weights_imag=np.zeros((1, 4, 4)),
        )


@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize("residual", [False, True])
def test_nonpositive_baseline_raises_and_preserves_model(model, settings,
                                                        batch, residual):
    configuration = {**settings, "residual_scaling": int(residual)}
    parameters = {"a2": 0.2} if residual else {}
    negative = {**parameters, "a1": 10.0}
    sides = [[20., 20., 20.]]
    direct = model.projected_notebook(sides=sides, bins=[0, 0, 0],
                                      parameters=negative, component=1)
    assert np.isfinite(direct).all() and (direct < 0).all()

    def create(ia, configuration):
        if batch:
            return model.projection_grids_notebook(
                bins=[[0, 0, 0], [0, 0, 0]],
                parameters=ia, settings=configuration,
            )
        return [model.projection_grid_notebook(
            bins=[0, 0, 0], parameters=ia, settings=configuration,
        )]

    prior = create(parameters, configuration)
    expected = [grid.multipoles_notebook(ell=[10., 100.]).copy()
                for grid in prior]
    for _ in range(2):
        with pytest.raises(ValueError, match="signed_baseline=1"):
            create(negative, configuration)

    # Existing grids and the model remain usable after a failed batch.
    for grid, reference in zip(prior, expected):
        np.testing.assert_array_equal(
            grid.multipoles_notebook(ell=[10., 100.]), reference,
        )
    for grid, reference in zip(create(parameters, configuration), expected):
        np.testing.assert_array_equal(
            grid.multipoles_notebook(ell=[10., 100.]), reference,
        )
    np.testing.assert_array_equal(
        model.projected_notebook(sides=sides, bins=[0, 0, 0],
                                 parameters=negative, component=1),
        direct,
    )

    signed = create(negative, {**configuration, "signed_baseline": 1})
    for grid in signed:
        projected = grid.projected_notebook(sides=sides, component=1)
        assert np.isfinite(projected).all() and (projected < 0).all()
        assert np.isfinite(
            grid.multipoles_notebook(ell=[10., 100.])).all()


@pytest.mark.parametrize("ell_min, ell_max, epmu", [
    (10.0, 5000.0, 1e-7),
    (10.0, 5000.0, 1e-6),
    (30.0, 3000.0, 1e-5),
    (10.0, 100.0, 1e-3),
])
@pytest.mark.parametrize("reference_mode", [0, 1])
def test_prepared_grid_multipole_lower_edge(model, settings, ell_min, ell_max,
                                             epmu, reference_mode):
    configuration = {**settings, "ell_min": ell_min, "ell_max": ell_max,
                     "epmu": epmu, "reference_mode": reference_mode}
    grid = model.projection_grid_notebook(bins=[0, 0, 0], settings=configuration)
    multipoles = grid.multipoles_notebook(ell=[ell_min, ell_max])
    assert np.isfinite(multipoles).all()


def test_nla_power_rows_reject_invalid_sources_and_keep_the_model(model):
    """The many-pair path must check even the last pair before calling C."""
    args = dict(
        model=model,
        ell=np.array([10., 20.]),
        bins=np.zeros((2, 2), dtype=np.int32),
        ia={},
    )
    power = cl.raw.threepcf.nla_power_rows
    expected = power(**args).copy()
    np.testing.assert_array_equal(expected[0], expected[1])
    for index in (-1, 1):
        pairs = args["bins"].copy()
        pairs[-1, -1] = index
        with pytest.raises(ValueError, match="source bin"):
            power(**{**args, "bins": pairs})
    for value in (0., -1., np.inf, np.nan):
        with pytest.raises(ValueError, match="finite|positive"):
            power(**{**args, "ell": np.array([10., value])})
    with pytest.raises(ValueError, match="feedback"):
        power(**{**args, "ia": {"feedback_amplitude": 1.0}})
    np.testing.assert_array_equal(power(**args), expected)


def test_common_shape_ia_rejects_changed_ratios(model):
    """A common scale factor preserves the shape, a change to one leg does not."""
    sides = np.array([[1., 1., 1.], [2., 2., 2.]])
    parameters = dict(sides=sides, redshifts=[0.2, 0.6])
    expected = model.ia_same_shape_notebook(**parameters).copy()
    for leg in (1, 2):
        different = sides.copy()
        different[1, leg] = 1.5
        with pytest.raises(ValueError, match="side ratios"):
            model.ia_same_shape_notebook(**{**parameters, "sides": different})
    np.testing.assert_array_equal(model.ia_same_shape_notebook(**parameters), expected)


@pytest.mark.parametrize("query", [
    "matter", "bispectrum_response", "power_response", "projected",
    "multipoles", "aperture_full", "projection_grid", "projection_grids",
])
def test_short_table_refuses_only_outside_queries(
    notebook, model_args, settings, query,
):
    """The model can serve low z even when an unclamped table stops at 0.25."""
    short = dict(model_args["baseline"], z=np.linspace(0., 0.25, 4), clamp=0)
    response = query.endswith("_response")
    inputs = dict(model_args)
    if response:
        inputs["feedback"] = dict(short, log_power=np.zeros(16))
    else:
        inputs["baseline"] = short
    owner = notebook.PhysicsModelWithBispectrum(**inputs)

    triangle = [[1., 1., 1.]]
    valid = dict(sides=triangle, redshifts=[0.125])
    expected = owner.matter_notebook(**valid)
    bins = np.zeros(3, dtype=np.int32)
    args = {
        "matter": dict(sides=triangle, redshifts=[0.5]),
        "bispectrum_response": dict(sides=triangle, redshifts=[0.5], amplitude=1.),
        "power_response": dict(k=[1.], z=[0.5], amplitude=1.),
        "projected": dict(sides=triangle, bins=bins),
        "multipoles": dict(ell=np.array([20.]), bins=bins, parameters={},
                           lmax=2, nmu=4),
        "aperture_full": dict(ell=np.array([20.]), dell=np.ones(1),
                              phi=np.array([1.]), dphi=np.array([2.*np.pi]),
                              filters=np.full((1, 3), 0.01), bins=bins,
                              parameters={}),
        "projection_grid": dict(bins=bins, settings=settings),
        "projection_grids": dict(bins=[bins, bins], settings=settings),
    }[query]
    with pytest.raises(ValueError, match="exceeds its declared table domain"):
        getattr(owner, query + "_notebook")(**args)
    np.testing.assert_array_equal(owner.matter_notebook(**valid), expected)

    if response:
        # A zero response amplitude must not read the short table.
        np.testing.assert_array_equal(
            getattr(owner, query + "_notebook")(**dict(args, amplitude=0.)),
            np.ones(1),
        )
    elif query == "matter":
        # The tree-level calculation uses P_lin, not the supplied B table.
        assert np.isfinite(owner.matter_notebook(**args, component=1)).all()


@pytest.mark.parametrize("kernel", ["nla", "shape"])
def test_empty_kernel_returns_value_error_and_cleans_up(notebook, model_args, kernel):
    inputs = {**model_args, "kernel_nz": 4}
    if kernel == "nla":
        source_z = np.linspace(0.0, 1.0, 16)
        sources = np.zeros((1, source_z.size))
        sources[0, 7:9] = 1.0
        inputs.update(source_z=source_z, sources=sources)
        message = "empty sampled NLA source kernel"
    else:
        jacobian = np.full(model_args["z"].size, 1.0/2000.0)
        jacobian[[2, 5]] = 1.0e-300
        sources = np.zeros((1, model_args["z"].size))
        sources[0, [2, 5]] = 1.0e-300
        inputs.update(dz_dchi=jacobian, sources=sources)
        message = "empty shape source kernel"

    for _ in range(2):
        with pytest.raises(ValueError, match=message):
            notebook.PhysicsModelWithBispectrum(**inputs)
    valid = notebook.PhysicsModelWithBispectrum(**model_args)
    assert np.isfinite(valid.matter_notebook(
        sides=[[1.0, 1.0, 1.0]], redshifts=[0.5]
    )).all()


@pytest.mark.parametrize("changes, message", [
    ({"epmu": 1.0e-15, "nmu_log": 1000}, "mu nodes collapse"),
    ({"npu_log": 2**31 - 1}, "interpolation settings"),
    ({"npsi_log": 2**31 - 1}, "interpolation settings"),
    ({"nmu_log": 2**31 - 1}, "interpolation settings"),
])
def test_grid_settings_refuse_before_large_allocation(model, settings, changes,
                                                      message):
    with pytest.raises(ValueError, match=message):
        model.projection_grid_notebook(
            bins=[0, 0, 0], settings={**settings, **changes}
        )


def views(values):
    """Equal logical values with C, Fortran, spaced, and negative strides."""
    source = np.asarray(values)
    yield np.ascontiguousarray(source)
    yield np.asfortranarray(source)
    padded = np.empty(tuple(2 * length for length in source.shape),
                      dtype=source.dtype)
    steps = (slice(None, None, 2),) * source.ndim
    padded[steps] = source
    yield padded[steps]
    reverse = (slice(None, None, -1),) * source.ndim
    yield np.ascontiguousarray(source[reverse])[reverse]


def feedback_table(clamp):
    return dict(
        z=np.linspace(0.0, 0.1, 4),
        logk=np.linspace(-12.0, 20.0, 4),
        logu=np.linspace(-20.0, 0.0, 4),
        v=np.linspace(0.0, 1.0, 4),
        log_power=np.zeros(4**2),
        log_bispectrum=np.zeros(4**4),
        boost=1,
        clamp=clamp,
    )


def nla_rows(owner, ell=None, bins=None, ia=None):
    return cl.raw.threepcf.nla_power_rows(
        model=owner,
        ell=np.array([10.0, 20.0]) if ell is None else ell,
        bins=np.zeros((2, 2), dtype=np.int32) if bins is None else bins,
        ia={} if ia is None else ia,
    )


def test_short_feedback_power_domain(notebook, model_args):
    owner = notebook.PhysicsModelWithBispectrum(
        **{**model_args, "feedback": feedback_table(clamp=0)})
    ia = {"feedback_amplitude": 1.0}
    with pytest.raises(ValueError, match="declared table domain"):
        nla_rows(owner, ia=ia)
    with pytest.raises(ValueError, match="declared table domain"):
        owner.nla_power_notebook(ell=[10.], bins=[0, 0], parameters=ia)
    assert np.isfinite(nla_rows(owner)).all()


def test_short_feedback_power_clamped(notebook, model_args):
    owner = notebook.PhysicsModelWithBispectrum(
        **{**model_args, "feedback": feedback_table(clamp=1)})
    result = nla_rows(owner, ia={"feedback_amplitude": 1.0})
    assert result.shape == (2, 2)
    assert np.isfinite(result).all()


def test_nla_rows_equal_for_real_and_integer_views(model):
    expected = nla_rows(model)
    ell = np.array([10.0, 20.0])
    bins = np.zeros((2, 2), dtype=np.int32)
    for ell_view in views(ell):
        for bins_view in views(bins):
            np.testing.assert_array_equal(
                nla_rows(model, ell=ell_view, bins=bins_view), expected)
    np.testing.assert_array_equal(
        nla_rows(model, bins=bins.astype(np.int64)), expected)


def test_aperture_column_matrix_cube_views(notebook):
    d2 = np.array([0.01, 0.02])
    d3 = np.array([0.012, 0.018])
    phi = np.array([0.5, 1.2])
    filters = np.array([[0.01, 0.02, 0.03],
                        [0.02, 0.03, 0.04]])
    keyword = dict(dlnd=0.1, dphi=0.2)
    baseline = notebook.aperture_weights(
        d2=d2, d3=d3, phi=phi, filters=filters, **keyword)
    for d2_view, d3_view, phi_view, filter_view in zip(
            views(d2), views(d3), views(phi), views(filters)):
        trial = notebook.aperture_weights(
            d2=d2_view, d3=d3_view, phi=phi_view,
            filters=filter_view, **keyword)
        for actual, expected in zip(trial, baseline):
            np.testing.assert_array_equal(actual, expected)

    wr, wi = baseline
    expected = notebook.aperture_apply(wr=wr, wi=wi, gr=wr, gi=wi)
    for wr_view, wi_view in zip(views(wr), views(wi)):
        actual = notebook.aperture_apply(
            wr=wr_view, wi=wi_view, gr=wr_view, gi=wi_view)
        np.testing.assert_array_equal(actual, expected)


def test_xi_input_array_views(notebook):
    values = dict(
        ell=np.array([10.0, 20.0, 30.0, 40.0]),
        dell=np.ones(4),
        theta=np.array([[0.01, 0.02], [0.03, 0.04]]),
        theta_weight=np.full((2, 2), 0.5),
        spectra_e=np.full((2, 4), 1e-3),
        spectra_b=np.zeros((2, 4)),
        sign=np.array([1, -1], dtype=np.int32),
    )
    expected = notebook.xi_from_power(**values)
    alternatives = {name: tuple(views(value)) for name, value in values.items()}
    for index in range(4):
        trial = {name: choices[index] for name, choices in alternatives.items()}
        np.testing.assert_array_equal(notebook.xi_from_power(**trial), expected)
    trial = {**values, "sign": values["sign"].astype(np.int64)}
    np.testing.assert_array_equal(notebook.xi_from_power(**trial), expected)


def test_covariance_integer_matrix_and_cube_views(notebook):
    kwargs = dict(
        triplets=np.array([[0, 0, 0], [0, 0, 0]], dtype=np.int32),
        pair=np.ones((1, 1, 2)),
        pair_zero=np.ones((1, 1)),
        radial_weights=np.array([0.2, 0.4]),
    )
    expected = notebook.gaussian_aperture_covariance(**kwargs)
    alternatives = {name: tuple(views(value)) for name, value in kwargs.items()}
    for index in range(4):
        trial = {name: choices[index] for name, choices in alternatives.items()}
        np.testing.assert_array_equal(
            notebook.gaussian_aperture_covariance(**trial), expected)
    trial = {**kwargs, "triplets": kwargs["triplets"].astype(np.int64)}
    np.testing.assert_array_equal(
        notebook.gaussian_aperture_covariance(**trial), expected)


@pytest.mark.parametrize("label", [-1, 1, 0])
def test_gaussian_aperture_triplet_labels_do_not_exit(label):
    # A kernel-level log_fatal would terminate this child before it could
    # report the ValueError. Label 1 is exactly nfield for this one-field case.
    script = """
import sys
import numpy as np
import cosmolike_core as cl

cl.initialize(1)
label = int(sys.argv[1])
try:
    result = cl.raw.threepcf.notebook.gaussian_aperture_covariance(
        triplets=np.array([[label, 0, 0]], dtype=np.int32),
        pair=np.ones((1, 1, 2)),
        pair_zero=np.ones((1, 1)),
        radial_weights=np.array([0.2, 0.4]),
    )
except ValueError as error:
    assert label != 0
    assert "field index out of range" in str(error)
    print("caught-value-error")
else:
    assert label == 0
    np.testing.assert_array_equal(result, np.array([[9.0]]))
    print("valid-nine")
"""
    completed = subprocess.run(
        [sys.executable, "-c", script, str(label)],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert ("valid-nine" if label == 0 else "caught-value-error") in completed.stdout


def _covariance_request():
    def rule(low, high, count, logarithmic=False):
        return dict(lower=low, upper=high, count=count, logarithmic=logarithmic)
    grids = dict(
        ell=rule(10.0, 100.0, 4, True),
        phi=rule(0.0, 2.0*np.pi, 4),
        radius=rule(1.0e-6, 0.001, 4, True),
        k=rule(1.0e-5, 500.0, 192, True),
        mass=rule(1.0e11, 2.0e14, 3, True),
        window_ell=rule(0.1, 10.0, 4, True),
        profile_radius=np.linspace(0.0, 0.1, 8),
    )
    return cl.raw.threepcf.covariance_inputs(
        kind=["map3"], bins=np.zeros((1, 3), dtype=np.int32),
        angles=np.full((1, 3), 0.002), noise=np.zeros((1, 1)),
        grids=grids, physical={"area": 0.2, "profile_upsample": 1},
        theta_count=2, pair_weight="uniform_area",
    )


def _variance_request(inputs):
    changed = dict(inputs)
    changed.update(
        halo_z=np.array([0.1]),
        halo_mass=np.array(inputs["mass"], copy=True),
        halo_sigma2=np.ones((1, len(inputs["mass"]))),
        halo_dlnsigma_dlnm=-np.ones((1, len(inputs["mass"]))),
        halo_reference_rho=2.77536627e11*0.3,
    )
    return changed


def _pixel_model(notebook, model_args):
    wave = np.geomspace(1.0e-5, 1.0e3, 96)
    redshift = model_args["z"]
    linear = 2.0e4*wave/(1.0 + (wave/0.15)**2)**1.8
    nonlinear = linear[None, :]/(1.0 + redshift[:, None])**2
    return notebook.PhysicsModelWithBispectrum(
        **{**model_args, "k": wave, "p_linear0": linear,
           "p_nonlinear": nonlinear, "pixel_window": np.array([1.0, 1.0])},
    )


def test_covariance_pixel_window_refused(notebook, model_args):
    pixel_model = _pixel_model(notebook, model_args)
    inputs = _covariance_request()
    with pytest.raises(ValueError, match="pixel-smoothed means require"):
        notebook.physical_covariance(model=pixel_model, inputs=inputs)


def test_covariance_halo_accepts_pixel_window(notebook, model_args):
    pixel_model = _pixel_model(notebook, model_args)
    inputs = _covariance_request()
    tables = notebook.halo_tables(model=pixel_model, inputs=inputs,
                                  z=np.array([0.2]), k_profile=np.array([0.0]))
    assert len(tables) == 5
    assert all(np.isfinite(table).all() for table in tables)


def test_covariance_halo_zmax_value_error(model, notebook):
    with pytest.raises(ValueError, match="zmax"):
        notebook.halo_tables(model=model, inputs=_covariance_request(),
                            z=np.array([1.1]), k_profile=np.array([0.0]))


@pytest.mark.parametrize("method", ["physical_covariance", "halo_tables"])
def test_covariance_bad_variance_snapshot_value_error(model, notebook,
                                                      method):
    kwargs = dict(model=model, inputs=_variance_request(_covariance_request()))
    if method == "halo_tables":
        kwargs.update(z=np.array([0.2]), k_profile=np.array([0.0]))
    with pytest.raises(ValueError, match="variance snapshot|variance redshifts"):
        getattr(notebook, method)(**kwargs)


def test_covariance_short_unclamped_baseline_value_error(notebook, model_args):
    baseline = {**model_args["baseline"], "z": np.linspace(0.0, 0.2, 4),
                "clamp": 0}
    short_model = notebook.PhysicsModelWithBispectrum(
        **{**model_args, "baseline": baseline},
    )
    with pytest.raises(ValueError, match="exceeds its declared table domain"):
        notebook.physical_covariance(model=short_model, inputs=_covariance_request())
