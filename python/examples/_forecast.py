"""Differentiate the optical 3x2pt part of a synthetic survey.

The full parameter order is cosmology, bias, intrinsic alignment, shifts
of the redshift distributions, and shear calibration. The prior boxes and
density cut act before selecting the four columns for a triangle plot.
"""

import numpy as np

import cosmolike_core as cl
from cosmolike_core import fisher as fsh

from _common import MCMC_COSMOLOGY, mean_parameters, resolve_settings


COSMOLOGY_BOXES = {
    "As_1e9": (1., 3.5), "ns": (0.89, 1.04), "H0": (55., 85.),
    "omegab": (0.03, 0.07), "omegam": (0.2, 0.475),
    "w": (-2., -0.01), "w0pwa": (-3., -0.4),
}
COSMOLOGY_STEPS = (0.02, 0.005, 0.5, 0.001, 0.003, 0.01, 0.02)
OPTICAL = ("xi_plus", "xi_minus", "gamma_t", "gamma_t_gs", "w", "w_gg",
           "w_theta", "EE", "gE", "gg")
CLUSTER = "des_y3_6x2pt_n"
CMB = "des_y3_6x2pt_cmb"


def parameters(case, data):
    """Return ordered centers, absolute stencil steps, boxes and prior widths."""
    cosmology = dict(zip(data["cosmology_parameter"], data["cosmology_value"], strict=True))
    cosmology["w0pwa"] = cosmology["w"] + cosmology["wa"]
    center = {name: cosmology[name] for name in COSMOLOGY_BOXES}
    steps = dict(zip(center, COSMOLOGY_STEPS, strict=True))
    boxes = COSMOLOGY_BOXES.copy()
    widths = {}

    bias = data["linear_galaxy_bias"]
    if case == CMB:
        # The last two lens bins are absent from the optical mask.
        bias = bias[:4]
    for i, value in enumerate(bias, 1):
        name = f"b1_{i}"
        center[name] = value
        steps[name] = 0.01 * abs(value)
        boxes[name] = (0.4, 4.) if case == "roman_real_3x2pt" else (0.8, 3.)

    center["A1"], center["eta1"] = data.get("A1", data.get("ia_a1", (0., 0.)))
    steps.update(A1=0.05, eta1=0.05)
    boxes["A1"] = (-5., 5.)
    if case == CLUSTER:
        # With A1 = 0 the redshift slope drops out of the mean entirely.
        widths["eta1"] = 3.
    else:
        boxes["eta1"] = (-5., 5.)

    def add_group(prefix, values, sigmas, step):
        for i, (value, sigma) in enumerate(zip(values, sigmas, strict=True), 1):
            name = f"{prefix}_{i}"
            center[name] = value
            widths[name] = sigma
            steps[name] = step

    if case == CLUSTER:
        add_group("dz_l", data["lens_photoz_shift"],
                  (0.007, 0.011, 0.006, 0.006, 0.01, 0.01), 0.002)
        add_group("dz_s", data["source_photoz_shift"],
                  (0.018, 0.013, 0.006, 0.013), 0.002)
        add_group("m", np.zeros(4), (0.008, 0.013, 0.009, 0.012), 0.)
    elif case == CMB:
        add_group("dz_l", np.zeros(4), (0.007, 0.011, 0.006, 0.006), 0.002)
        add_group("dz_s", np.zeros(4), (0.018, 0.015, 0.011, 0.017), 0.002)
        add_group("m", np.zeros(4), (0.0091, 0.0078, 0.0076, 0.0076), 0.)
    elif case.startswith("roman_"):
        np.testing.assert_array_equal(data["dz_lens"], data["dz_source"])
        add_group("dz", data["dz_source"], [0.002] * 8, 0.002)
        add_group("m", data["calibration"], [0.005] * 8, 0.)
    elif case == "lsst_y1_3x2pt":
        add_group("dz_l", data["dz_lens"], [0.005] * 5, 0.002)
        add_group("dz_s", data["dz_source"], [0.002] * 5, 0.002)
        add_group("m", data["calibration"], [0.005] * 5, 0.)
    else:
        raise ValueError(f"{case} has no optical 3x2pt forecast")
    return center, steps, boxes, widths


def _optical_reader(case, data, mean, threads):
    """Install one survey and return the same optical estimator as its mean."""
    import _optical as optical

    if case == "lsst_y1_3x2pt":
        import lsst_y1_3x2pt as example
        survey, excluded = example.survey_inputs(), ()
    else:
        if case == "roman_real_3x2pt":
            import roman_real_3x2pt as example
        else:
            import roman_fourier_3x2pt as example
        survey, excluded = example.survey_inputs()
    edges = data.get("theta_edges_arcmin")
    optical.prepare_prediction(threads, survey, excluded, edges, settings=mean)

    def predict(**values):
        current = dict(survey, **values)
        return optical.prediction_observables(current, edges)[0].ravel()

    return optical.POINT, predict


def _des_reader(case, data, mean, threads):
    """Prepare the DES kernels. Only optical rows contribute to this forecast."""
    if case == CLUSTER:
        import _clusters as cluster
        cluster.prepare_catalogs(
            threads, data["lens_nz"], data["source_nz"], n_probes=6, settings=mean,
        )
        point = cluster.MEAN_COSMOLOGY
    else:
        import des_y3_6x2pt_cmb as cmb
        cmb.initialize_model(threads, data["lens_nz"], data["source_nz"], settings=mean)
        point = MCMC_COSMOLOGY

    def predict(bias, A1, dz_lens, dz_source, calibration):
        if case == CLUSTER:
            cluster.set_galaxy_parameters(
                bias=bias, ia=A1, dz_lens=dz_lens, dz_source=dz_source,
                calibration=calibration,
            )
        else:
            # Retain all six lens fields in the native layout.
            cmb.set_nuisance(
                bias=np.r_[bias, cmb.LENS_BIAS[4:]], ia=A1,
                dz_lens=np.r_[dz_lens, 0., 0.], dz_source=dz_source,
                calibration=calibration,
            )
        # Optical rows precede all cluster and CMB rows. Their source
        # and lens counts differ, so use each catalog's size.
        return optical_blocks(calibration).ravel()

    from _optical import optical_blocks
    return point, predict


def predictor(case, data, threads):
    """Vary the seven cosmological coordinates only when CAMB needs a new run."""
    mean = resolve_settings("fisher")
    setup = _des_reader if case in (CLUSTER, CMB) else _optical_reader
    point, read = setup(case, data, mean, threads)
    installed = None
    active = np.isin(data["probe"], OPTICAL)
    mask = data["mask"][active]
    source_count = data["source_nz"].shape[1] - 1
    lens_count = 4 if case == CMB else data["lens_nz"].shape[1] - 1

    def predict(values):
        nonlocal installed
        key = tuple(values[name] for name in COSMOLOGY_BOXES)
        if key != installed:
            params = dict(point, **dict(zip(COSMOLOGY_BOXES, key, strict=True)))
            params["wa"] = params.pop("w0pwa") - params["w"]
            run = cl.run_camb(**mean_parameters(params, mean))
            cl.set_cosmology(cl.covariance.refine_power_tables(
                run, refinement=mean.pk_k_refinement,
            ))
            installed = key

        def group(name, count):
            return np.array([values[f"{name}_{i}"] for i in range(1, count + 1)])

        shared = case.startswith("roman_")
        vector = read(
            bias=group("b1", lens_count), A1=np.array([values["A1"], values["eta1"]]),
            dz_lens=group("dz" if shared else "dz_l", lens_count),
            dz_source=group("dz" if shared else "dz_s", source_count),
            calibration=group("m", source_count),
        )
        if vector.shape != mask.shape:
            raise ValueError("Optical forecast and survey row orders differ")
        return vector[mask]

    return predict


def forecast(case, data, threads):
    """Differentiate the kept optical rows at fixed covariance, then apply priors."""
    center, steps, boxes, widths = parameters(case, data)
    names = list(center)
    fiducial = np.asarray(list(center.values()))
    keep = data["mask"] & np.isin(data["probe"], OPTICAL)
    precision = fsh.invert_symmetric_positive(data["covariance"][np.ix_(keep, keep)])
    predict = predictor(case, data, threads)
    reference = predict(center)
    if str(data["mean_settings_key"]) == "fisher":
        np.testing.assert_allclose(reference, data["signal"][keep], rtol=1e-12, atol=1e-25)

    # Never pay for CAMB twice at the center of a five-point stencil.
    def evaluate(*, param, AccuracyBoost):
        if np.array_equal(param, fiducial):
            return reference
        return predict(dict(zip(names, param, strict=True)))

    calibration = np.array([center[n] for n in names if n.startswith("m_")])
    offset = 0
    if case == CLUSTER:
        offset = data["lens_nz"].shape[1] - 1 + len(data["cluster_redshift_edges"][:-1]) * (
            len(data["richness_edges"]) - 1
        )
    analytic = fsh.shear_calibration_derivatives_3x2pt(
        reference, calibration, data["probe"][keep], data["bins"][keep],
        source_offset=offset,
    )
    derivatives = np.empty((len(reference), len(names)))
    noise = np.zeros(len(names))
    for index, name in enumerate(names):
        if name.startswith("m_"):
            derivatives[:, index] = analytic[:, int(name[2:]) - 1]
            continue
        # get_stencil_noise uses an absolute step when the center is zero.
        step = steps[name]
        if abs(center[name]) > 1e-12:
            step /= abs(center[name])
        print(f"Fisher derivative {index + 1} of {len(names)}   {name}", flush=True)
        column = fsh.get_stencil_noise(
            evaluate, index=index, h=step, CV=fiducial, invcov=precision,
        )
        derivatives[:, index] = column["ddv"]
        noise[index] = column["sigma"]
    np.testing.assert_array_equal(predict(center), reference)
    matrix = fsh.fisher_from_derivatives(derivatives, precision)
    priors = {names.index(name): (center[name], width) for name, width in widths.items()}
    matrix = fsh.add_gaussian_priors(matrix, priors)
    covariance = fsh.invert_symmetric_positive(matrix, name="Fisher matrix")
    # The physical baryon-density cut is nonlinear in the sampled coordinates.
    sample = fsh.sample_truncated_fisher(
        matrix, fiducial, names, boxes, seed=20261223,
        constraints=(lambda p: p["omegab"] * (p["H0"] / 100.)**2 < 0.035,),
        derived={"wa": lambda p: p["w0pwa"] - p["w"]},
        show=("As_1e9", "omegam", "w", "wa"),
    )
    dark = [names.index("w"), names.index("w0pwa")]
    # (w, w+wa) -> (w, wa) has unit determinant.
    fom = 1. / np.sqrt(np.linalg.det(covariance[np.ix_(dark, dark)]))
    print(f"Unbounded Gaussian FoM(w0, wa) = {fom:.6g}", flush=True)
    return dict(
        fisher_settings_key="fisher", fisher_names=np.array(names),
        fisher_center=fiducial, fisher_indices=np.flatnonzero(keep),
        fisher_vector=reference, fisher_derivatives=derivatives,
        fisher_stencil_noise=noise, fisher_matrix=matrix,
        fisher_covariance=covariance, fisher_fom_w0_wa=fom,
        fisher_plot_names=np.array(sample["shown_names"]),
        fisher_plot_samples=sample["shown_samples"],
        fisher_plot_ranges=np.array([
            sample["ranges"].get(n, (np.nan, np.nan)) for n in sample["shown_names"]
        ]),
    )
