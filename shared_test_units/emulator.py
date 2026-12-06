"""Matter emulator prior checks, reference predictions and checkpoint records."""

import os

from .common import (
    sha256_of,
    _emulator_baryon_density_allowed,
    _emulator_baryon_sample_mask,
)
from .fisher import (
    compute_matter_emulator_fisher,
    _fom_screen_stages,
    _top_accuracy_controls,
    _read_fom_target_shifts,
    _fom_accuracy_table,
    compare_matter_emulator_fisher_accuracy,
    sample_matter_emulator_fisher,
    _matter_emulator_plot_names,
    _matter_emulator_contours,
    plot_matter_emulator_fisher,
)


def check_emul2_providers(model):
    """Inspect the theory objects and observable assignments in a built EMUL2 model.

    Use before and after a likelihood evaluation. The matter emulator can lazily
    build its own CAMB model even when Cobaya lists no top-level CAMB theory.
    A cold spectrum obtained from its Eisenstein–Hu transfer ratio is supported.
    The five installed theory classes below cover the audited LSST examples. An
    additional backend (such as a baryon emulator) or observable needs a
    separate source review. Only requested and directly supplied products appear
    in the returned mapping.

    Return the resolved mapping of observables to theory names or model inputs.
    Raise ValueError for an unexpected theory, missing supplier or CAMB route.
    """
    from cobaya.component import get_component_class

    products = {
        "emulmps": (
            "Pk_interpolator",
            "Pk_grid",
            "sigma8",
            "sigma8_z",
            "sigma8_cb_z",
            "sigma8_theta_cb_z",
        ),
        "emulbaosn": (
            "comoving_radial_distance",
            "angular_diameter_distance",
            "Hubble",
            "luminosity_distance",
            "angular_diameter_distance_2",
        ),
        "emulrdrag": ("rdrag",),
        "emultheta": (
            "H0",
            "omegam",
            "omegab",
        ),
        "emulcmb": ("Cl",),
    }
    for name, theory in model.theory.items():
        if name not in products or type(theory) is not get_component_class(
            name=name,
            kind="theory",
            allow_external=False,
        ):
            identity = f"{type(theory).__module__}.{type(theory).__name__}"
            raise ValueError(f"Unaudited EMUL2 theory {name}: {identity}")
    matter = model.theory.get("emulmps")
    if matter is None:
        raise ValueError("EMUL2 requires a matter-power emulator.")
    if ("emul" != matter.lin_source or "emul" != matter.boost_source
            or matter._use_camb or matter._camb_model is not None):
        raise ValueError(
            "The matter emulator uses a CAMB power source or nested CAMB model."
        )
    if matter._need_cold_power and "eisenstein_hu" != matter.cold_power:
        raise ValueError(
            "The cold matter spectrum requires the Eisenstein–Hu transfer ratio."
        )

    # Cobaya routes requested quantities through the Provider. Some scalar outputs
    # only appear on the theory's output_params when no other component requests them.
    providers = model.provider.requirement_providers
    resolved = {}
    for name, quantities in products.items():
        theory = model.theory.get(name)
        for quantity in quantities:
            if quantity in providers:
                if theory is None or providers[quantity] is not theory:
                    raise ValueError(f"Expected {name} to supply {quantity}.")
                resolved[quantity] = name
            elif quantity in model.parameterization.input_params():
                if "emultheta" != name:
                    raise ValueError(f"{quantity} is a model input; expected {name}.")
                resolved[quantity] = "input"
            elif quantity in model.output_params:
                if theory is None or quantity not in theory.output_params:
                    raise ValueError(f"Expected derived {quantity} from {name}.")
                resolved[quantity] = name
    for quantity in providers:
        if quantity not in resolved:
            raise ValueError(f"Unaudited EMUL2 observable {quantity}.")
    for quantity in (
        "Pk_interpolator",
        "comoving_radial_distance",
        "H0",
    ):
        if quantity not in resolved:
            raise ValueError(f"The EMUL2 model is missing its supplier of {quantity}.")
    return resolved


def _write_matter_emulator_json(
    path,  # destination JSON path
    value,  # numerical results to serialize
):
    import json
    path.write_text(json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
    ) + "\n")


def _reference_table_names(
    broad_count,  # number of prior draws in this calibration
    focused_count,  # number of bounded Fisher draws
):
    """Name the saved tables consumed by the corresponding benchmark drivers."""
    # Projects using the 50/25 benchmark read this pair in their E5 drivers.
    if (50, 25) == (broad_count, focused_count):
        return "prior_50.txt", "focused_25.txt"
    return f"prior_{broad_count}_joint.txt", f"focused_{focused_count}_joint.txt"


def freeze_matter_emulator_reference(
    output,  # directory containing the computed reference outputs
    destination,  # directory receiving the frozen reference files
    broad,  # sample points drawn across the prior
    focused,  # sample points drawn near the Fisher contours
    include_contours=True,  # include the Fisher contours in the saved reference
    point_tables=None,  # saved cosmological sample tables
):
    """Copy compact Gaussian Fisher evidence from a completed CAMB calibration.

    broad is the joint prior table and focused the joint table that
    draw_matter_emulator_focused_points drew from this calibration's
    bounded Fisher samples. point_tables, when given, is the record of how
    both were drawn ({table name: text}); reference.json keeps it.
    """
    import shutil
    from pathlib import Path
    import numpy as np
    from cobaya.yaml import yaml_load_file

    output = Path(output)
    destination = Path(destination)
    fisher_dir = output / "fisher"
    sample_path = fisher_dir / "bounded_samples.npz"
    with np.load(fisher_dir / "fisher.npz") as record, np.load(sample_path) as samples:
        single_step = "fisher" in record.files
        if not bool(samples["sampling_valid"]):
            raise ValueError("The saved bounded Fisher contour is unresolved.")
        if single_step:
            gate = (fisher_dir
                / "refined_accuracy/selected_noise_definition.txt").read_text()
            shift_path = fisher_dir / "refined_accuracy/estimated_fom_shift.txt"
            saved_shift = np.loadtxt(shift_path)
            shift = float(saved_shift)
            max_change = abs(shift)
            quality = "approximate" if include_contours else "unreliable"
            quality_note = (
                f"Saved Fisher reference {quality}, estimated FoM shift {max_change:.2%}."
            )
        else:
            status_path = fisher_dir / "fom_convergence_status.txt"
            status_lines = status_path.read_text().splitlines()
            gate = status_lines[0]
            compared = np.loadtxt(fisher_dir / "fom_convergence.txt", ndmin=2)
            max_change = float(np.max(np.abs(compared[:, 2])))
            if "passed=True" in gate:
                quality = "converged"
            elif include_contours:
                quality = "approximate"
            else:
                quality = "unreliable"
            quality_note = (
                f"Saved Fisher reference {quality}, maximum FoM shift {max_change:.2%}."
            )
        if not np.isfinite(max_change):
            raise ValueError("The saved FoM diagnostics are nonfinite.")
        if not include_contours:
            quality_note += " Contour omitted."
        names = record["names"].tolist()
        covariance_weights = samples["weights"]
        positive = 0 < covariance_weights
        values = samples["values"][positive]
        normalized = covariance_weights[positive] / covariance_weights[positive].sum()
        centered = values - normalized @ values
        bounded_covariance = centered.T @ (normalized[:, None] * centered)
        result = {
            "quality": quality,
            "quality_note": quality_note,
            "names": names,
            "center": record["center"].tolist(),
            "lower": [float(x) if np.isfinite(x) else None for x in record["lower"]],
            "upper": [float(x) if np.isfinite(x) else None for x in record["upper"]],
            "gaussian_width": [
                float(w) if np.isfinite(w) else None
                for w in record["gaussian_width"]
            ],
            "steps": record["steps"].tolist(),
            "rows": record["rows"].tolist(),
            "max_fom_change": max_change,
            "accuracy_checks": gate,
            "point_tables": point_tables,
            # what check_reference_physics compares with the standard
            "physics": _configuration_physics(
                yaml_load_file(str(output / "source.yaml"))),
        }
        figures = None
        if include_contours:
            with Path(broad).open() as table:
                point_names = table.readline().lstrip("#").split()
            plot_names = [
                name
                for name in _matter_emulator_plot_names
                if name in names and name in point_names
            ]
            figures = _matter_emulator_contours(samples, plot_names)
            figures["quality_note"] = quality_note
        destination.mkdir(parents=True, exist_ok=True)
        matrices = {"bounded_covariance": bounded_covariance}
        for key in (("fisher",) if single_step else ("fisher_fine", "fisher_coarse")):
            matrices[key] = record[key]
        for key, matrix in matrices.items():
            np.savetxt(
                destination / f"{key}.txt",
                matrix,
                header=" ".join(names),
                fmt="%.17g",
            )
    counts = []
    for path in (broad, focused):
        with Path(path).open() as stream:
            count = sum(
                1 for line in stream if line.strip() and not line.startswith("#")
            )
            counts.append(count)
    filenames = _reference_table_names(broad_count=counts[0], focused_count=counts[1])
    for path, filename in zip((broad, focused), filenames, strict=True):
        target = destination / filename
        if Path(path).resolve() != target.resolve():
            shutil.copyfile(path, target)
    for name in (
        "focused_definition.txt",
        "focused_selection.json",
        "numerical_settings.txt",
        "noise_definition.txt",
        "noise_h.txt",
        "noise_half_h.txt",
        "fom_convergence.txt",
        "sampling_checks.txt",
        "coarse_sampling_checks.txt",
    ):
        candidate = fisher_dir / name
        if candidate.is_file():
            shutil.copyfile(candidate, destination / name)
    for directory in fisher_dir.glob("*_accuracy"):
        for name in (
            "numerical_settings.txt",
            "selected_noise_definition.txt",
            "selected_noise_h.txt",
            "estimated_fom_shift.txt",
        ):
            settings = directory / name
            if settings.is_file():
                shutil.copyfile(settings, destination / f"{directory.name}_{name}")
    if figures is not None:
        _write_matter_emulator_json(destination / "contours.json", figures)
    shutil.copyfile(output / "source.yaml", destination / "benchmark.yaml")
    _write_matter_emulator_json(destination / "reference.json", result)


def _load_matter_emulator_reference(directory):
    """Load the chosen benchmark's previously calculated plot geometry."""
    import json
    from pathlib import Path

    directory = Path(directory)
    result = json.loads((directory / "reference.json").read_text())
    result["contours"] = None
    # The saved geometry locates the focused comparison region even when
    # its FoM is approximate. Keep the quality note visible, not a gate.
    geometry = directory / "contours.json"
    if geometry.is_file():
        result["contours"] = json.loads(geometry.read_text())
    return result


# The one-parameter support caps of the EMUL2 examples (their emulator_*
# priors) that a benchmark may carry: {prior name: (expression, parameter,
# side of the box it bounds, bound)}. Each cap includes its bound.
EMULATOR_BOX_CAPS = {
    "emulator_ns_cap": (
        "lambda ns: 0.0 if ns <= 1.0625 else -np.inf",
        "ns",
        "upper",
        1.0625,
    ),
    "emulator_w_cap": (
        "lambda w: 0.0 if w >= -1.35 else -np.inf",
        "w",
        "lower",
        -1.35,
    ),
    "emulator_w0pwa_cap": (
        "lambda w0pwa: 0.0 if w0pwa <= -0.7 else -np.inf",
        "w0pwa",
        "upper",
        -0.7,
    ),
}


def _matter_emulator_configuration(source):
    """Read the evaluate YAML and apply the fixed benchmark's cosmology cuts."""
    import numpy as np
    from cobaya.yaml import yaml_load_file

    info = yaml_load_file(str(source))
    base_point = dict(info["sampler"]["evaluate"]["override"])
    base_point.pop("mnu", None)
    info.pop("sampler")
    info.pop("output", None)
    info["params"]["mnu"] = {"value": 0.06}
    priors = info.get("prior", {})
    if "emulator_omegabh2_cap" in priors:
        # The comparison and bounded sampler enforce this same joint cut.
        # Keep the likelihood smooth across the boundary for the Fisher stencils.
        expression = "lambda omegab, H0: 0.0 if omegab*(H0/100)**2 < 0.035 else -np.inf"
        if priors["emulator_omegabh2_cap"] != expression:
            raise ValueError(
                "Unknown emulator_omegabh2_cap expression in the comparison YAML.",
            )
        del priors["emulator_omegabh2_cap"]
    # The one-parameter support caps of the EMUL2 examples: each bounds
    # one coordinate, so it becomes an exact edge of the test box below
    # (the Fisher matrix, its bounded samples and every draw then respect
    # it) instead of an external prior.
    box_caps = {}
    for name, (
        expression,
        parameter,
        side,
        value,
    ) in EMULATOR_BOX_CAPS.items():
        if name not in priors:
            continue
        if priors[name] != expression:
            raise ValueError(
                f"Unknown {name} expression {priors[name]!r} in the "
                f"comparison YAML; expected {expression!r}.",
            )
        del priors[name]
        box_caps[parameter] = (side, value)
    if "prior" in info and not priors:
        del info["prior"]
    # Intersect the example's priors before constructing either theory
    # or Fisher. In CPL, CAMB's w is today's w0; w0pwa has its own prior.
    # Move open endpoints inward by one representable float so that a
    # bounded Fisher draw and an explicitly supplied point obey the same cut.
    w_today = "w0" if "w0" in info["params"] else "w"
    test_bounds = {
        w_today: (float(np.nextafter(-2.0, np.inf)), np.inf),
        "As_1e9": (float(np.nextafter(1.0, np.inf)), 3.5),
        "H0": (-np.inf, float(np.nextafter(85.0, -np.inf))),
        "omegam": (
            float(np.nextafter(0.2, np.inf)),
            float(np.nextafter(0.475, -np.inf)),
        ),
    }
    if "ns" in info["params"]:
        test_bounds["ns"] = (0.89, 1.04)
    camb_extra = (info.get("theory", {}).get("camb") or {}).get("extra_args", {})
    wa = info["params"].get("wa", camb_extra.get("wa", 0.))
    wa = wa.get("value") if isinstance(wa, dict) else wa
    sum_coordinate, offset = w_today, 0.
    if isinstance(wa, (int, float)) and np.isfinite(wa):
        offset = wa
    elif isinstance(wa, str) and "".join(wa.split()) in {
        f"lambdaw0pwa,{w_today}:w0pwa-{w_today}",
        f"lambda{w_today},w0pwa:w0pwa-{w_today}",
    } and "w0pwa" in info["params"]:
        pair = info["params"]["w0pwa"]
        value = pair.get("value") if isinstance(pair, dict) else pair
        if (
            not isinstance(value, str)
                or "".join(value.split()) != f"lambda{w_today}:{w_today}"
        ):
            sum_coordinate = "w0pwa"
    else:
        raise ValueError(
            "The emulator test supports fixed wa or CPL wa derived from "
            "w0pwa; an oscillatory or other w(z) parameterization needs an "
            "explicit EMUL2 support adapter."
        )
    lo = test_bounds.get(sum_coordinate, (-np.inf, np.inf))[0]
    test_bounds[sum_coordinate] = (lo, float(np.nextafter(-0.4 - offset, -np.inf)))
    # Fold the support caps into the box. The w0pwa cap bounds w0 + wa,
    # the sum coordinate above (w0pwa itself, or w with a fixed wa offset).
    for parameter, (side, value) in box_caps.items():
        name = parameter
        if "w0pwa" == parameter:
            name, value = sum_coordinate, value - offset
        lo, hi = test_bounds.get(name, (-np.inf, np.inf))
        if "upper" == side:
            hi = min(hi, value)
        else:
            lo = max(lo, value)
        test_bounds[name] = (lo, hi)
    for name, (lo, hi) in test_bounds.items():
        default = camb_extra.get(w_today, -1.) if name == w_today else None
        spec = info["params"].get(name, default)
        if isinstance(spec, dict) and "prior" in spec:
            prior = spec["prior"]
            lo, hi = max(lo, float(prior["min"])), min(hi, float(prior["max"]))
            if name == sum_coordinate and -0.4 <= lo + (hi - lo) + offset:
                # Cobaya reconstructs uniform endpoints from loc and scale.
                hi = min(hi, float(lo + np.nextafter(hi - lo, -np.inf)))
            if not lo < hi:
                raise ValueError(f"Empty emulator-test prior for {name}.")
            prior.update(min=lo, max=hi)
            test_bounds[name] = (lo, hi)
            value = base_point[name]
        else:
            value = spec.get("value") if isinstance(spec, dict) else spec
        if not isinstance(value, (int, float)) or not lo <= value <= hi:
            raise ValueError(f"{name} fiducial {value} outside emulator-test bounds.")
    fixed_baryon_coordinates = {}
    for name in ("omegab", "H0"):
        if name not in base_point:
            spec = info["params"][name]
            fixed_baryon_coordinates[name] = float(
                spec["value"] if isinstance(spec, dict) else spec,
            )
    fiducial = fixed_baryon_coordinates | base_point
    if not _emulator_baryon_density_allowed(fiducial["omegab"], fiducial["H0"]):
        raise ValueError("Emulator-test fiducial must satisfy omegabh2 < 0.035.")
    if 1 != len(info["likelihood"]):
        raise ValueError("Choose one project's likelihood for this comparison.")
    likelihood_name = next(iter(info["likelihood"]))
    return (
        info,
        base_point,
        test_bounds,
        fixed_baryon_coordinates,
        w_today,
    )


def _matter_emulator_emul2_example(
    project,  # project directory below Cocoa/projects
    info,  # benchmark Cobaya configuration
    likelihood_name,  # key of the survey likelihood in info
):
    """Find the project's EMUL2 example that the comparison reproduces.

    The candidates are the EXAMPLE_EMUL2_*.yaml files of the project folder,
    then of mcmc/, in numerical order, whose only likelihood is the
    benchmark's. The first one whose H(z) network fits the benchmark's dark
    energy is chosen: a network that reads w and wa when the benchmark
    varies dark energy, one that does not when it keeps w = -1.

    Arguments:
      project = project directory below Cocoa/projects.
      info = benchmark Cobaya configuration.
      likelihood_name = key of the survey likelihood in info.

    Returns:
      (path, example, matched): the example's path and loaded dictionary,
      and whether its H(z) network fits the benchmark. Without a fitting
      example it returns the first candidate with matched False, and
      without any candidate (None, {}, False).
    """
    import re
    from cobaya.yaml import yaml_load_file

    camb_dark_energy = (
        info.get("theory", {}).get("camb", {}).get("extra_args", {})
            .get("dark_energy_model")
    )
    if camb_dark_energy != "ppf":
        raise ValueError(
            "EMUL2 H(z) matching supports the declared CAMB CPL/ΛCDM ppf "
            f"background; dark_energy_model={camb_dark_energy!r} needs an "
            "explicit support adapter for this model."
        )
    params = info["params"]
    varies_dark_energy = any(
        isinstance(params.get(name), dict) and "prior" in params[name]
        for name in (
            "w",
            "w0",
            "w0pwa",
            "wa",
        )
    )

    def number(path):
        found = re.search(r"(\d+)$", path.stem)
        return int(found.group(1)) if found else 0

    candidates = (sorted(project.glob("EXAMPLE_EMUL2_*.yaml"), key=number)
                  + sorted(project.glob("mcmc/EXAMPLE_EMUL2_*.yaml"), key=number))
    first = (
        None,
        {},
        False,
    )
    for path in candidates:
        example = yaml_load_file(str(path))
        theory = example.get("theory") or {}
        if list(example.get("likelihood") or {}) != [likelihood_name]:
            continue
        if "emulbaosn" not in theory:
            continue
        inputs = set()
        for group in theory["emulbaosn"]["extra_args"]["ord"]:
            if isinstance(group, list):
                inputs.update(group)
        if ({"w", "wa"} <= inputs) == varies_dark_energy:
            return (
                path,
                example,
                True,
            )
        if first[0] is None:
            first = (
                path,
                example,
                False,
            )
    return first


def _matter_emulator_support(
    example,  # loaded EMUL2 example ({} for none, which applies no cut)
    points,  # list of parameter dictionaries
    info,  # benchmark Cobaya configuration, for fixed parameter values
    return_reasons=False,  # include each point's failed emulator_* cut names
):
    """Flag the points inside the EMUL2 example's emulator support.

    The support cuts are the example's priors named emulator_* (for
    example emulator_ns_cap and emulator_omegabh2_cap), evaluated as Cobaya
    evaluates them while sampling: a point is inside when every cut
    returns a finite log prior.

    Arguments:
      example = loaded EMUL2 example ({} for none, which applies no cut).
      points = list of parameter dictionaries.
      info = benchmark Cobaya configuration, for fixed parameter values.
      return_reasons = also return failed cut names by point.

    Returns:
      (inside, cuts): one boolean per point, and the {name: expression}
      cuts that were applied. With return_reasons, append a list of failed
      cut names for each point.
    """
    import inspect
    import numpy as np
    from cobaya.tools import get_external_function

    cuts = {
        name: expression
        for name, expression in (example.get("prior") or {}).items()
        if name.startswith("emulator_")
    }
    inside = np.ones(len(points), dtype=bool)
    reasons = [[] for _ in points] if return_reasons else None
    for name, expression in cuts.items():
        function = get_external_function(expression, name=name)
        arguments = list(inspect.signature(function).parameters)
        for index, point in enumerate(points):
            values = []
            for argument in arguments:
                spec = info["params"].get(argument)
                value = point.get(
                    argument,
                    spec.get("value") if isinstance(spec, dict) else spec,
                )
                if not isinstance(value, (int, float)):
                    raise ValueError(
                        f"The EMUL2 support cut {name} needs a value of {argument}.",
                    )
                values.append(float(value))
            accepted = bool(np.isfinite(function(*values)))
            inside[index] &= accepted
            if reasons is not None and not accepted:
                reasons[index].append(name)
    return (inside, cuts, reasons) if return_reasons else (inside, cuts)


def _inside_sigma8_window(
    model,  # the comparison's CAMB reference model (Cobaya)
    point,  # parameter dictionary
    window,  # (lower, upper) bounds on sigma8
):
    """Whether a point's CAMB sigma8 lies inside the sigma8 window.

    Arguments:
      model = the comparison's CAMB reference model (Cobaya).
      point = parameter dictionary.
      window = (lower, upper) bounds on sigma8.

    Returns:
      True inside the window. A failed evaluation (an exception, a
      nonfinite likelihood or sigma8) also returns True: the point is kept,
      so the scoring run records it as FAILED; failures are never redrawn.
    """
    import numpy as np

    try:
        posterior = model.logposterior(params_values=point, cached=False)
        derived = dict(zip(model.parameterization.derived_params(), posterior.derived))
        value = float(derived.get("sigma8", np.nan))
    except Exception:
        return True
    if not (np.isfinite(posterior.loglike) and np.isfinite(value)):
        return True
    return bool(window[0] <= value <= window[1])


def _matter_emulator_score_counts(
    distances,  # one squared prediction distance per requested row
    scored,  # eligibility mask after emulator support and CAMB sigma8 cuts
    limit,  # strict comparison threshold
):
    """Count only eligible rows in the saved comparison summary."""
    import numpy as np

    distances = np.asarray(distances, dtype=float)
    scored = np.asarray(scored, dtype=bool)
    if distances.shape != scored.shape:
        raise ValueError("Distance and eligibility arrays have different shapes.")
    finite = np.isfinite(distances)
    eligible = finite & scored
    nonnegative = eligible & (0.0 <= distances)
    return {
        "scored": int(np.count_nonzero(scored)),
        "passed": int(np.count_nonzero(nonnegative & (distances < limit))),
        "nonfinite": int(np.count_nonzero(scored & ~finite)),
        "median": float(np.median(distances[eligible])) if eligible.any() else None,
        "maximum": float(np.max(distances[eligible])) if eligible.any() else None,
        "below": {
            threshold: int(np.count_nonzero(nonnegative & (distances < threshold)))
            for threshold in (0.2, 0.5, 1.0, 4.0)
        },
        "at_least_four": int(np.count_nonzero(eligible & (distances >= 4.0))),
    }


def _matter_emulator_reference_complete(
    scored,  # support and sigma8 eligibility mask
    finite_reference,  # CAMB likelihood is finite at each row
    camb_sigma8,  # CAMB sigma8 values, possibly nonfinite
    sigma8_window,  # None when no CAMB sigma8 screen was requested
):
    """Return the per-row completeness mask used by the E5 failure gate."""
    import numpy as np

    complete = np.asarray(scored, dtype=bool) & np.asarray(
        finite_reference, dtype=bool
    )
    if sigma8_window is not None:
        complete &= np.isfinite(camb_sigma8)
    return complete


def _matter_emulator_window_draws(
    candidates,  # points already drawn
    draw,  # function of the candidate index returning a new point
    inside,  # function of a point, True inside the window
    n_models,  # number of points to keep
):
    """Keep the first n_models candidate points inside the sigma8 window.

    Arguments:
      candidates = points already drawn; candidate k is candidates[k],
        and draw(k) for k >= len(candidates).
      draw = function of the candidate index returning a new point.
      inside = function of a point, True inside the window.
      n_models = number of points to keep.

    Returns:
      (kept, discarded): the kept points in candidate order and the
      number of candidates outside the window. Raises ValueError after
      20 n_models candidates.
    """
    kept, index = [], 0
    while len(kept) < n_models:
        if index >= 20 * n_models:
            raise ValueError(
                f"Only {len(kept)} of {index} random draws have CAMB "
                "sigma8 inside the window.",
            )
        point = candidates[index] if index < len(candidates) else draw(index)
        if inside(point):
            kept.append(point)
        index += 1
    return kept, index - n_models


# The physics every E5 benchmark, FoM screen and saved Fisher reference
# shares with the examples: plain HMCode2020 (no feedback key) and
# N_eff = 3.046 written explicitly as nnu and standard_neutrino_neff.
# CAMB's own default N_eff is 3.044, so a missing value is an error.
STANDARD_HALOFIT = "mead2020"
STANDARD_NEFF = 3.046

def _configuration_physics(info):
    """Return the nonlinear model and N_eff a Cobaya configuration gives CAMB.

    nnu reaches CAMB either as a fixed parameter of the params block or
    as a CAMB extra_arg; the parameter wins when both exist.

    Arguments:
      info = Cobaya input dictionary (a yaml read with yaml_load_file).
    Returns:
      {"halofit_version", "HMCode_logT_AGN", "nnu", "standard_neutrino_neff"},
      None for a key the configuration does not write, and nnu =
      "sampled" when nnu has a prior.
    """
    camb = (info.get("theory") or {}).get("camb") or {}
    arguments = camb.get("extra_args") or {}
    physics = {}
    for key in (
        "halofit_version",
        "HMCode_logT_AGN",
        "nnu",
        "standard_neutrino_neff",
    ):
        physics[key] = arguments.get(key)
    specification = (info.get("params") or {}).get("nnu")
    if isinstance(specification, dict) and "prior" in specification:
        physics["nnu"] = "sampled"
    elif isinstance(specification, dict):
        physics["nnu"] = specification.get("value")
    elif specification is not None:
        physics["nnu"] = specification
    return physics


def _standard_physics_problems(physics):
    """List how a physics record differs from the examples' standard.

    Arguments:
      physics = a dictionary of _configuration_physics.
    Returns:
      list of readable differences; empty when the record is standard.
    """
    problems = []
    if physics.get("halofit_version") != STANDARD_HALOFIT:
        problems.append(
            f"halofit_version = {physics.get('halofit_version')!r} "
            f"(required {STANDARD_HALOFIT!r})",
        )
    if physics.get("HMCode_logT_AGN") is not None:
        problems.append(
            f"HMCode_logT_AGN = {physics['HMCode_logT_AGN']} "
            "(plain mead2020 has no feedback key)",
        )
    for key in ("nnu", "standard_neutrino_neff"):
        value = physics.get(key)
        if value is None:
            problems.append(
                f"{key} missing (CAMB would use its default 3.044; "
                f"required {STANDARD_NEFF})",
            )
            continue
        try:
            standard = float(value) == STANDARD_NEFF
        except (TypeError, ValueError):
            standard = False
        if not standard:
            problems.append(f"{key} = {value} (required a fixed {STANDARD_NEFF})")
    return problems


def _fisher_reference_command(project):
    """Return the command that regenerates a project's saved Fisher reference."""
    return (f"python projects/{project.name}/tests/check_fom_convergence.py "
            "--save-fisher-contours, with the options that select this benchmark "
            "(see the project's tests README)")


def check_benchmark_physics(
    info,  # the benchmark's Cobaya input dictionary
    source,  # path of the benchmark yaml, named in the error
    project,  # the project directory, named in the repair command
):
    """Refuse a benchmark whose CAMB block is not at the examples' physics.

    E5 (both routes), the FoM screens and the regeneration of a saved
    Fisher reference all run this configuration's CAMB block, so it is
    checked before any model is built (golden rule 13). No path is
    exempt: the documented external-code comparisons (des_y6 lighthouse
    and CosmoSIS inputs) never reach these tests.

    Arguments:
      info = the benchmark's Cobaya input dictionary.
      source = path of the benchmark yaml, named in the error.
      project = the project directory, named in the repair command.
    Raises:
      ValueError naming the file, every difference and the repair.
    """
    problems = _standard_physics_problems(_configuration_physics(info))
    if problems:
        raise ValueError(
            f"{source}: the CAMB block is not at the examples' physics: "
            f"{'; '.join(problems)}. Write halofit_version: {STANDARD_HALOFIT}, "
            f"nnu: {STANDARD_NEFF} and standard_neutrino_neff: {STANDARD_NEFF} "
            "as in the example this benchmark mirrors, then regenerate its saved "
            f"Fisher reference with {_fisher_reference_command(project)}.",
        )


def _reference_physics_records(directory):
    """Return the physics each record of a saved Fisher reference holds.

    reference.json holds a "physics" entry when it was written by
    freeze_matter_emulator_reference. Otherwise each stage's
    *numerical_settings.txt is read: its "physics={...}" line, else the
    CAMB extra_args of its "CAMB={...}" or "Ordinary comparison CAMB:
    {...}" line (older references, which never record a nnu parameter).

    Arguments:
      directory = the saved reference folder.
    Returns:
      {file name: _configuration_physics dictionary}; empty when no file
      records the physics.
    """
    import ast
    import json
    from pathlib import Path

    directory = Path(directory)
    record = json.loads((directory / "reference.json").read_text())
    if "physics" in record:
        return {"reference.json": record["physics"]}
    records = {}
    for path in sorted(directory.glob("*numerical_settings.txt")):
        for line in path.read_text().splitlines():
            # a stage's physics line follows its CAMB line and replaces it
            if line.startswith("physics="):
                records[path.name] = ast.literal_eval(line[len("physics="):])
            for prefix in ("CAMB=", "Ordinary comparison CAMB: "):
                if line.startswith(prefix):
                    arguments = ast.literal_eval(line[len(prefix):])
                    records[path.name] = _configuration_physics(
                        {"theory": {"camb": {"extra_args": arguments}}},
                    )
    return records


def check_reference_physics(
    directory,  # the saved reference folder (with reference.json)
    project,  # the project directory, named in the repair command
):
    """Refuse a saved Fisher reference not computed at the examples' physics.

    E5 reads the reference's focused points region, its bounded
    covariance and its contour; they must describe the same physics as
    the benchmark. A reference that records no physics cannot show it
    and is refused as well.

    Arguments:
      directory = the saved reference folder (with reference.json).
      project = the project directory, named in the repair command.
    Raises:
      ValueError naming the file, the differences and the regeneration
      command.
    """
    from pathlib import Path

    directory = Path(directory)
    records = _reference_physics_records(directory)
    if not records:
        raise ValueError(
            f"{directory}: the saved Fisher reference records no physics (no "
            "'physics' entry in reference.json and no CAMB line in any "
            "*numerical_settings.txt). Regenerate it with "
            f"{_fisher_reference_command(project)}.",
        )
    for name, physics in records.items():
        problems = _standard_physics_problems(physics)
        if problems:
            raise ValueError(
                f"{directory / name}: the saved Fisher reference was computed at "
                f"other physics: {'; '.join(problems)}. Regenerate it with "
                f"{_fisher_reference_command(project)}.",
            )


def _match_matter_emulator_prescription(
    info,  # Cobaya configuration whose nonlinear prescription is updated
    likelihood_name,  # name of the project likelihood in the Cobaya model
    use_emulator_switch,  # apply the emulator comparison prescription
):
    """Match physical power prescriptions while retaining benchmark accuracy."""
    if use_emulator_switch:
        import copy
        from cobaya.input import update_info

        options = info["likelihood"][likelihood_name]
        # Test the likelihood's resolved options (yaml plus defaults), not
        # the yaml alone. des_3pcf reads the nonlinear P(k) from the
        # provider and has no non_linear_emul option.
        defaults = update_info(copy.deepcopy(info))["likelihood"][likelihood_name]
        if "non_linear_emul" in defaults:
            options["non_linear_emul"] = 2
        options["print_datavector"] = False
    camb_args = info["theory"]["camb"]["extra_args"]
    camb_args["halofit_version"] = "mead2020"
    camb_args.pop("HMCode_logT_AGN", None)
    return camb_args


def _matter_emulator_candidate(
    info,  # reference Cobaya configuration with the benchmark cuts applied
    likelihood_name,  # key of the survey likelihood in info
    root,  # Cocoa root, where the common background and linear models live
    data_dir,  # data directory of the candidate nonlinear emulator
    matter_theory,  # Cobaya theory class for the selected matter emulator
    candidate_extra_args,  # optional model-specific matter emulator options
    use_emulator_switch,  # True for the full EMUL2 route
    emul2_theory=None,  # theory block of the project's EMUL2 example
):
    """Build the candidate from the shared comparison's fixed model inputs.

    Arguments:
      info = reference Cobaya configuration with the benchmark cuts applied.
      likelihood_name = key of the survey likelihood in info.
      root = Cocoa root, where the common background and linear models live.
      data_dir = data directory of the candidate nonlinear emulator.
      matter_theory = Cobaya theory class for the selected matter emulator.
      candidate_extra_args = optional model-specific matter emulator options.
      use_emulator_switch = True for the full EMUL2 route (no CAMB), False
        for the matter-power-only diagnostic (CAMB background and sigma8).
      emul2_theory = theory block of the project's EMUL2 example; the full
        route copies its emulbaosn and emulrdrag (unused by the diagnostic).

    Returns:
      candidate model settings, with the reference dictionary left intact.
    """
    import copy

    settings = copy.deepcopy(info)
    params = settings["params"]
    theories = settings["theory"]
    provides = ["Pk_interpolator", "Pk_grid"]
    if not use_emulator_switch:
        # emulmps can also provide sigma8_z; the kept CAMB supplies it here.
        camb = theories["camb"]
        camb["provides"] = list(camb.get("provides") or []) + ["sigma8_z"]
    else:
        settings["likelihood"][likelihood_name]["use_emulator"] = 2
        del theories["camb"]
        provides += ["sigma8", "sigma8_z"]
        # As in the des_3pcf EMUL2 examples: BiHalofit reads the emulators.
        if "bihalofit" in theories:
            theories["bihalofit"] = dict(theories["bihalofit"] or {})
            theories["bihalofit"]["use_emulator"] = 2
        # The survey-only candidate has no reionization calculation, and
        # nnu is a CAMB input. The emulators assume N_eff = 3.046 (as in
        # emulmps), the value check_benchmark_physics requires before
        # this candidate is built, so the fixed nnu and tau are dropped.
        for name in ("tau", "nnu"):
            if name not in params:
                continue
            spec = params[name]
            if isinstance(spec, dict) and "prior" in spec:
                raise ValueError(f"The EMUL2 candidate cannot vary {name}.")
            if isinstance(spec, dict):
                spec["drop"] = True
            else:
                params[name] = {"value": spec, "drop": True}
        # The comparison records vectors and their scores. These CAMB-only
        # columns are reporting outputs, never inputs of the EMUL2 probes.
        for name in (
            "omegal",
            "age",
            "yheused",
            "omegan2",
        ):
            specification = params.get(name)
            if specification is None or (
                isinstance(specification, dict)
                and "value" not in specification
                and "prior" not in specification
                and specification.get("derived", True) is True
            ):
                params.pop(name, None)
        # The benchmark also reports Omega_nu from CAMB's Omega_nu h^2.
        # Omit this reporting column when its source column is gone.
        neutrino_fraction = params.get("omegan")
        if "omegan2" not in params and isinstance(neutrino_fraction, dict):
            if (
                "lambda omegan2, H0: omegan2/((H0/100)**2)" == neutrino_fraction.get("derived")
            ):
                del params["omegan"]

        # Use the H(z) and r_drag networks of the project's EMUL2 example,
        # so the comparison runs the same background as the samplers.
        # Relative file names in the example are relative to Cocoa/.
        def absolute(value):
            if isinstance(value, dict):
                return {key: absolute(item) for key, item in value.items()}
            if isinstance(value, list):
                return [absolute(item) for item in value]
            if isinstance(value, str) and (root / value).is_file():
                return str(root / value)
            return value

        for name in ("emulbaosn", "emulrdrag"):
            if emul2_theory is None or name not in emul2_theory:
                raise ValueError(f"The EMUL2 example has no {name} theory block.")
            theories[name] = absolute(emul2_theory[name])

    linear = root / "external_modules/data/emultrf/emulmps/npce_emul"
    nonlinear = data_dir / "emulmps/w0wa_mead2020"
    matter_args = {
        "model_file": str(linear / "emulator_npce.keras"),
        "metadata_file": str(linear / "metadata.joblib"),
        "nl_model_file": str(nonlinear / "emulator_mead2020.keras"),
        "nl_metadata_file": str(nonlinear / "metadata.joblib"),
        "param_order": [
            "As_1e9",
            "ns",
            "H0",
            "omegab",
            "omegam",
            "w",
            "wa",
        ],
        "fixed_params": {"mnu": 0.06},
        # Linear cold matter from the same massive-neutrino cosmology.
        "cold_power": "eisenstein_hu",
        "cold_neutrino_species": 1,
        "use_syren": False,
    }
    if candidate_extra_args is not None:
        matter_args.update(candidate_extra_args)
    lin_source = str(matter_args.get("lin_source", "emul")).lower()
    boost_source = str(matter_args.get("boost_source", "emul")).lower()
    if "camb" == lin_source or "camb" == boost_source:
        raise ValueError(
            "The emulator candidate requires emulmps lin_source and "
            "boost_source to be 'emul'",
        )
    theories["emulmps"] = {
        "external": matter_theory,
        "stop_at_error": True,
        "provides": provides,
        "extra_args": matter_args,
    }
    # CAMB-only examples drop these values before passing inputs to CAMB.
    # The emulator networks consume them directly.
    params["As_1e9"]["drop"] = False
    for name in ("omegam", "omegab"):
        if isinstance(params.get(name), dict):
            params[name]["drop"] = False
    return settings


def run_matter_emulator_prior_check(
    project,  # project directory below Cocoa/projects
    configuration,  # existing evaluate YAML, including its nuisance point
    get_precision,  # the initialized native masked precision reader
    n_models=25,  # number of joint cosmology and nuisance draws
    seed=137,  # model i uses numpy.random.default_rng(seed + i)
    limit=1.0,  # strict upper bound on the prediction-distance statistic
    points_file=None,  # optional named-column text table of explicit parameter points
    fisher=False,  # run the separate CAMB-only Fisher and FoM convergence test
    output_dir=None,  # optional destination below the project chains directory
    fisher_sample_power=18,  # log2 proposal count per bounded-Fisher repetition
    fisher_center=None,  # fiducial sampled parameter values
    fisher_parameters=None,  # parameters differentiated in the information matrix
    fisher_steps=None,  # finite-difference spacings by parameter
    fisher_probe=None,  # None for the complete vector
    get_covariance=None,  # initialized native full covariance reader
    advisory=False,  # report prediction errors and finite FoM tolerance misses
    candidate_extra_args=None,  # explicit additional emulator theory options
    use_emulator_switch=True,  # use the full EMUL2 accuracy comparison
    select_vector=None,  # optional native mask/compression callable
    focused_models=25,  # number of sample points near the Fisher contours
    local_points_file=None,  # optional fixed focused sample
    derivative_provider=None,  # reader for supplied derivative columns
    amplitude_bias_cuts=None,  # declared joint cuts on amplitude and bias
    mpi_comm=None,  # optional MPI communicator. Each rank owns one live model
    fisher_accuracy_likelihood=None,  # likelihood settings for the Fisher derivatives
    fisher_accuracy_camb=None,  # CAMB settings for the Fisher derivatives
    fisher_confirmation_settings=None,  # settings for the derivative confirmation
    fisher_top_settings=None,  # settings for the highest-accuracy derivative calculation
    fisher_accuracy_ladder=None,  # named accuracy settings used for the convergence check
    fisher_fom_tolerance=0.01,  # relative target-pair FoM tolerance, default 1%
    fisher_reference=None,  # saved Fisher reference used for the comparison
    validate_fisher_steps=False,  # compare both steps and the refined information matrix
    save_fisher_contours=False,  # optional offline bounded integration after the screen
    stencil_rows_provider=None,  # optional callable with the same call form returning
    get_model=None,  # Cobaya model constructor used for the trial
    matter_theory=None,  # Cobaya theory class of the candidate matter emulator
    run_jobs=None,  # execute the forecast jobs selected by the configuration
    emulator_code_dir=None,  # directory containing the emulator implementation
    emulator_data_dir=None,  # directory containing the emulator data
    sigma8_window=None,  # optional (lower, upper) bounds on CAMB sigma8
    project_name=None,  # optional display label on the prediction-distance figure
):
    """Compare a candidate matter emulator with CAMB on random cosmologies.

    Evaluate the project's Cobaya example using its native masked
    precision. Each cosmology updates the theory and cached=False forces a
    new likelihood evaluation. Random draws vary cosmology and nuisance
    parameters together. points_file supplies saved joint draws. Both routes
    and every Fisher stage require plain HMCode2020, mnu=0.06 eV and
    nnu=standard_neutrino_neff=3.046. check_benchmark_physics and
    check_reference_physics verify the example and saved Fisher reference.
    Full EMUL2 supplies distances and spectra. The matter-only diagnostic
    uses CAMB distances for both predictions.

    Both means and derivatives use the project box with 0.2 < Omega_m < 0.475,
    0.89 <= ns <= 1.04,
    w0 > -2, 1 < 10^9 A_s <= 3.5, H0 < 85 and omegab*(H0/100)^2 < 0.035.
    EMULATOR_BOX_CAPS further limits ns, w and w0pwa. Fixed parameters stay
    fixed. Broad draws are uniform subject to the EMUL2 support priors and
    optional CAMB sigma8_window. Saved Fisher focused draws filter the
    matched EMUL2 support before weighted selection; their CAMB sigma8 window
    is checked by the comparison. Calculation failures are recorded without
    redrawing the point. Supplied rows outside
    support or the window are listed as unscored. Any row outside the test
    box or its one-parameter caps rejects the table.

    The score is delta_model.T @ precision @ delta_model. A value below
    limit passes the pointwise agreement check. Effective sample size for
    importance weighting requires a separate calculation.

    Arguments:
      project = project directory below Cocoa/projects.
      configuration = existing evaluate YAML, including its nuisance point.
      get_precision = the initialized native masked precision reader.
      n_models = number of joint prior draws; default 25.
      seed = model i uses numpy.random.default_rng(seed + i).
      limit = strict upper bound on the prediction-distance statistic.
      points_file = optional named-column text table of explicit parameter
        points; supplied values replace the example's overrides. Its row
        count replaces n_models and no random cosmologies are drawn.
      fisher = run the separate CAMB-only Fisher and FoM convergence test.
        It does not evaluate or score the candidate emulator. Every stage
        takes its derivatives with the non-Limber early exit off (both
        tolerances 0 in the likelihood options and in the interface, on every
        MPI rank), and restores the interface settings afterwards.
      validate_fisher_steps = explicitly compare h and h/2 and the full improved accuracy matrix.
      save_fisher_contours = offline bounded integration after the screen.
        Write output/reference, including reference.json, n_models broad
        draws with the stated seed, cuts and window, and 25 focused Fisher
        draws. This mode ignores points_file and local_points_file.
      project_name = optional figure title identifying the survey and probe.
      fisher_reference = optional directory of a saved bounded Fisher model
        and contour geometry. Its validity affects only the displayed contour.
        Its recorded physics must be the standard (check_reference_physics);
        mnu is fixed to 0.06 eV.
      output_dir = optional destination below the project chains directory.
      fisher_sample_power = log2 proposal count per bounded-Fisher repetition.
      fisher_center, fisher_parameters, fisher_steps = optional reference
        point, differentiated parameter names and absolute derivative steps.
      fisher_probe = None for the complete vector, or "xi" for the initial
        real-space shear rows. The latter requires get_covariance.
      get_covariance = initialized native full covariance reader.
      candidate_extra_args = explicit additional emulator theory options.
      use_emulator_switch = True (the default) for the full EMUL2 route,
        the accuracy verdict. False is a diagnostic: the matter spectra alone
        are emulated and CAMB keeps the background and sigma8; its results go
        next to the full route's (a _matter_power_only folder) and are never
        a pass/fail.
      select_vector = optional native mask/compression callable, applied
        after the full vector is checked against its likelihood.
      advisory = report prediction errors and finite FoM tolerance misses.
        Invalid sampling or an incomplete Fisher calculation still fails.
      focused_models = count of additional bounded Fisher draws after the broad
        test. Zero skips them. Supplied broad and focused rows are evaluated
        as saved. Rows outside the support or sigma8 window are recorded and
        an incomplete comparison fails.
      mpi_comm = optional MPI communicator. Each rank owns one live model;
        point indices are distributed in rank order and only rank zero writes.
        Completed checkpoint rows are retained on resubmission.
      local_points_file = optional fixed focused sample. It must contain
        focused_models rows. The emulator check does not generate new draws.
        Its folder must be a saved reference whose recorded physics is the
        standard (check_reference_physics).
      fisher_accuracy_likelihood, fisher_accuracy_camb = optional overrides
        of the explicit next numerical setting used for the Fisher check.
        Without them, native sampling doubles up to the established boost
        cap of three, integration advances one level, CAMB AccuracyBoost
        reaches at least two and k_per_logint at least fifty. 3PCF's separate
        sampling/integration controls double. Existing larger boosts stay.
      fisher_fom_tolerance = relative target-pair FoM tolerance, default 1%.
        The cheap test compares the last two selected-column estimates.
        The explicit full audit also checks both derivative steps.
      fisher_confirmation_settings = optional pair of likelihood and CAMB
        refinements for the third numerical setting. The cheap test estimates
        the change at both higher settings using the same selected columns
        and full default-accuracy Fisher weights. The explicit full audit
        runs the third setting only if these overrides are supplied.
      fisher_top_settings = optional pair of likelihood and CAMB
        refinements for the fourth setting of the cheap test (Highest+1),
        applied on top of the third. Without it, the fourth setting
        raises CosmoLike accuracyboost to at least 4, integration_accuracy
        to at least 3, CAMB AccuracyBoost to at least 4 and k_per_logint
        to at least 100 (larger values stay), and multiplies 3PCF's
        sampling/integration controls by 4/3; the non-Limber radial boost
        stays fixed. The cheap test decides the tolerance from the third
        to the fourth setting. The explicit full audit has no fourth
        setting.
      fisher_accuracy_ladder = optional list of (likelihood, CAMB) control
        dictionaries for the cheap test. Rung k applies entry k to the
        ordinary settings; the rungs replace the refined, confirmation
        and fourth settings, and the last two rungs decide the tolerance.
        A ladder run cannot save a Fisher reference
        (save_fisher_contours), which needs the refined setting.
      The cheap test reports up to three FoM targets from each run
      (_fom_targets): the CPL pair (w0, wa), (10^9 A_s, Omega_m) with w0
      and wa marginalized, and (10^9 A_s, Omega_m) with w0 = -1 and wa = 0
      fixed (only for that fiducial). It measures the union of the
      columns each target selects, writes one block per target to
      fisher/fom_accuracy.tsv, and passes only when every target passes.
      Every Fisher stencil runs with the non-Limber gg and gs early-exit
      tolerances set to zero. The production tolerances apply to ordinary
      matter-emulator and CAMB predictions outside the derivative stages.
      derivative_provider = optional callable with the call form
        derivative_provider(model, likelihood, center, steps) returning
        exact derivative columns for named parameters; passed unchanged
        to the Fisher stage (compute_matter_emulator_fisher documents
        the returned table). Supplied columns replace those parameters'
        finite differences.
      stencil_rows_provider = optional callable with the same call form
        returning, for each named parameter, the boolean mask of the
        data rows its one-step stencil changes; passed unchanged to the
        Fisher stage, where columns with disjoint rows then share model
        calls.
      amplitude_bias_cuts = optional declared coupled hard priors,
        {external prior name: (amplitude name, bias name, reference
        amplitude A0, reference bias b0, limit)}, each the cut
        (amplitude/A0)*(bias/b0)^2 <= limit; passed unchanged to the
        Fisher stage, which keeps every cut's boundary in the bounded
        integrals.
      get_model = function that builds every Cobaya model of this routine
        from an input dictionary, called as
        get_model(info_or_yaml_or_file=settings); None (the default) uses
        cobaya.model.get_model. A test passes a toy model builder here, so
        no Cobaya function is replaced at run time.
      matter_theory = Cobaya theory class of the candidate matter
        emulator; None (the default) imports emulmps from
        EMULATOR_CODE_DIR. Python imports a module once per process, so
        when emulmps is already imported from a folder other than the
        requested one, the routine raises ValueError rather than record
        hashes of code that never ran; check each emulator folder in a
        fresh Python process. A test passes a placeholder class here, so
        the trained-network package is never imported.
      run_jobs = MPI job owner with the call form
        run_jobs(mpi_comm, jobs, evaluate) of
        cosmolike_notebook_utils.mpi_batching.run_owned_jobs; None (the
        default) uses that function. A test passes a recording owner here
        to see which rows each MPI round schedules.
      emulator_code_dir, emulator_data_dir = the candidate emulator's code
        and data checkouts; None (the default) reads EMULATOR_CODE_DIR and
        EMULATOR_DATA_DIR, and without them the installed
        external_modules/code/emulators/emultrf and
        external_modules/data/emultrf. A test passes its own toy tree
        here, so the result never depends on the user's environment.
      sigma8_window = optional (lower, upper) bounds on CAMB sigma8.
        Random draws outside it are discarded and drawn again (at most
        20 n_models draws; a restart reuses the saved points). Fixed broad
        and focused tables keep every submitted row. Points outside
        it are listed as outside the sigma8 window and not scored. A point
        whose CAMB evaluation fails is kept and recorded as FAILED, never
        redrawn. None (the default) applies no window.

    Returns:
      number of failed or nonfinite comparisons. Generated vectors, points,
      status records and a summary are written under the project's chains/.
      EMULATOR_CODE_DIR and EMULATOR_DATA_DIR select candidate checkouts.
      The project driver selects the native interface before calling this
      routine; production configuration files remain unchanged.
    """
    import contextlib
    import copy
    import io
    import subprocess
    import sys
    from datetime import datetime, timezone
    from pathlib import Path
    from time import perf_counter

    import numpy as np
    from cobaya.yaml import yaml_dump

    # None selects the real collaborator; an explicit argument replaces it
    # for this call only (see get_model and run_jobs in the docstring).
    if get_model is None:
        from cobaya.model import get_model
    if run_jobs is None:
        from cosmolike_notebook_utils.mpi_batching import run_owned_jobs as run_jobs

    rank = 0 if mpi_comm is None else mpi_comm.Get_rank()
    size = 1 if mpi_comm is None else mpi_comm.Get_size()

    if not isinstance(focused_models, int) or 0 > focused_models:
        raise ValueError("focused_models must be a nonnegative integer.")
    if fisher and save_fisher_contours and fisher_accuracy_ladder is not None:
        # freeze_matter_emulator_reference reads fisher/refined_accuracy,
        # which a ladder (rung_k folders) never writes
        raise ValueError(
            "save_fisher_contours cannot follow a fisher_accuracy_ladder "
            "run: the saved reference needs the refined setting of the "
            "cheap test without a ladder. Run the ladder alone (no "
            "--save-fisher-contours), then save the reference with a "
            "run without --ladder.",
        )

    project = Path(project).resolve()
    root = project.parents[1]
    source = project / configuration
    if emulator_code_dir is None:
        emulator_code_dir = os.environ.get(
            "EMULATOR_CODE_DIR",
            root / "external_modules/code/emulators/emultrf",
        )
    if emulator_data_dir is None:
        emulator_data_dir = os.environ.get(
            "EMULATOR_DATA_DIR",
            root / "external_modules/data/emultrf",
        )
    code_dir = Path(emulator_code_dir)
    data_dir = Path(emulator_data_dir)
    (
        info,
        base_point,
        test_bounds,
        fixed_baryon_coordinates,
        w_today,
    ) = (
        _matter_emulator_configuration(source))
    likelihood_name = next(iter(info["likelihood"]))
    # Golden rule 13: refuse a benchmark, or a saved reference the
    # comparison would read, at other physics before any model is built.
    # Every rank reads the same files, so every rank raises together.
    check_benchmark_physics(
        info=info,
        source=source,
        project=project,
    )
    if (not fisher and fisher_reference is not None
            and (Path(fisher_reference) / "reference.json").is_file()):
        check_reference_physics(directory=fisher_reference, project=project)
    if not fisher and local_points_file is not None:
        # a focused table is drawn from a saved Fisher reference, also
        # with --no-fisher: its folder must record that reference's physics
        focused_folder = Path(local_points_file).resolve().parent
        if not (focused_folder / "reference.json").is_file():
            raise ValueError(
                f"{local_points_file}: the focused table's folder has no "
                "reference.json, so the physics of the Fisher matrix it was drawn "
                "from is unknown. Use a focused table from a saved reference, or "
                f"regenerate one with {_fisher_reference_command(project)}.",
            )
        check_reference_physics(directory=focused_folder, project=project)
    camb_args = _match_matter_emulator_prescription(
        info,
        likelihood_name,
        use_emulator_switch,
    )
    # The Fisher stages keep the benchmark's ordinary accuracy and share
    # the comparison's physics: the copy is taken after the prescription
    # above is applied.
    fisher_settings = copy.deepcopy(info)
    # The comparison runs the project's EMUL2 example: its H(z) and
    # r_drag networks, and its emulator support cuts. Random draws are
    # rejected outside that support, as outside omegabh2 < 0.035; points
    # of a supplied table outside it are reported, never evaluated or scored.
    (
        emul2_path,
        emul2_example,
        emul2_matched,
    ) = _matter_emulator_emul2_example(
        project,
        info,
        likelihood_name,
    )
    draw_cuts = sorted(_matter_emulator_support(
        emul2_example,
        [],
        info,
    )[1])

    # Resolve the likelihood's nuisance priors before drawing. The parameter
    # order and distributions are Cobaya's, including Gaussian photo-z priors;
    # copying only the cosmological box would leave nuisance parameters fixed.
    draw_prior = None
    if points_file is None or (fisher and save_fisher_contours):
        from cobaya.input import update_info
        from cobaya.parameterization import Parameterization
        from cobaya.prior import Prior

        draw_info = info
        for name in base_point:
            entry = info["params"].get(name)
            if not isinstance(entry, dict) or "prior" not in entry:
                draw_info = update_info(info)
                break
        draw_prior = Prior(
            parameterization=Parameterization(info_params=draw_info["params"]),
            info_prior=draw_info.get("prior"),
        )

    def draw(index):
        """Draw random point index inside the support.

        Points 0 to n_models - 1 use the generator seed + index. The extra
        draws of the sigma8 window and the focused redraws use list seeds
        ([seed, 1, index], [seed, 2]), whose streams differ from those of
        the integer seeds seed + k (random and focused Fisher draws).
        """
        random = np.random.default_rng(
            seed + index if index < n_models else [
                seed,
                1,
                index,
            ],
        )
        for _ in range(10_000):
            point = dict(base_point)
            row = draw_prior.sample(ignore_external=True, random_state=random)[0]
            log_priors = draw_prior.logps(x=row)
            if not np.isfinite(log_priors).all():
                continue
            if np.any(0.0 != np.asarray(log_priors[1:])):
                raise ValueError("Broad draws require external priors to be hard cuts.")
            for name, value in zip(draw_prior.params, row, strict=True):
                point[name] = float(value)
            trial = fixed_baryon_coordinates | point
            if (_emulator_baryon_density_allowed(trial["omegab"], trial["H0"])
                    and _matter_emulator_support(
                        emul2_example,
                        [trial],
                        info,
                    )[0][0]):
                return point
        raise ValueError(
            "Could not draw an emulator-test point with omegabh2 < 0.035 "
            f"inside the support cuts {draw_cuts} of "
            f"{None if emul2_path is None else emul2_path.name}.",
        )

    if fisher and save_fisher_contours and points_file is not None:
        # a saved reference draws its broad table inside today's box and
        # support cuts; a supplied table may come from older settings
        print(
            f"Broad table {points_file} not used: the saved reference draws "
            f"{n_models} points with seed {seed}.",
            flush=True,
        )
        points_file = None
    points = [draw(index) for index in range(n_models if points_file is None else 0)]

    def window_model():
        """Build the CAMB reference model that measures sigma8 for the window."""
        settings = copy.deepcopy(info)
        if use_emulator_switch:
            settings["likelihood"][likelihood_name]["use_emulator"] = 0
        model = get_model(info_or_yaml_or_file=settings)
        if "sigma8" not in model.parameterization.derived_params():
            model.close()
            raise ValueError(
                "The sigma8 window needs sigma8 as a derived "
                "parameter of the benchmark.",
            )
        return model

    if points_file is not None:
        points_path = Path(points_file).resolve()
        supplied = np.atleast_1d(np.genfromtxt(points_path, names=True))
        if not supplied.dtype.names or not len(supplied):
            raise ValueError("The parameter table needs named columns and rows.")
        unknown = set(supplied.dtype.names) - set(base_point)
        if unknown:
            raise ValueError(f"Unknown or fixed parameter columns: {sorted(unknown)}")
        for row in supplied:
            point = dict(base_point)
            for name in supplied.dtype.names:
                point[name] = float(row[name])
            if not all(np.isfinite(value) for value in point.values()):
                raise ValueError("Supplied parameter points must be finite.")
            for name, (lo, hi) in test_bounds.items():
                if name in point and not lo <= point[name] <= hi:
                    raise ValueError(
                        f"{name} in supplied table is outside the emulator-test bounds.",
                    )
            trial = fixed_baryon_coordinates | point
            if not _emulator_baryon_density_allowed(trial["omegab"], trial["H0"]):
                raise ValueError(
                    "Supplied parameter points must satisfy omegabh2 < 0.035.",
                )
            points.append(point)
        n_models = len(points)
        output = (
            project / "chains/matter_emulator_points" / source.stem / points_path.stem
        )
    else:
        output = project / "chains/matter_emulator_prior" / source.stem
    if not use_emulator_switch and not fisher:
        output = output.with_name(output.name + "_matter_power_only")
    if fisher:
        output = output / "fisher_calibration"
    if output_dir is None:
        output = output / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        if mpi_comm is not None:
            output = mpi_comm.bcast(output if 0 == rank else None, root=0)
    if output_dir is not None:
        output = Path(output_dir).resolve()
        if not output.is_relative_to(project / "chains"):
            raise ValueError("Comparison output must stay below project chains/.")
    reference = None
    if fisher:
        from cobaya.input import update_info

        native_defaults = update_info(fisher_settings)["likelihood"][likelihood_name]
        single_step = not validate_fisher_steps
        if fisher_accuracy_ladder is not None and (
                not single_step or fisher_confirmation_settings is not None):
            raise ValueError(
                "fisher_accuracy_ladder needs the cheap test and no "
                "fisher_confirmation_settings.",
            )
        if fisher_top_settings is not None and (
                not single_step or fisher_accuracy_ladder is not None):
            raise ValueError(
                "fisher_top_settings belongs to the cheap test without a ladder.",
            )
        if fisher_accuracy_ladder is not None and 2 > len(fisher_accuracy_ladder):
            raise ValueError("fisher_accuracy_ladder needs at least two rungs.")
        if fisher_accuracy_ladder is not None and (
                fisher_accuracy_likelihood is not None
                    or fisher_accuracy_camb is not None):
            raise ValueError(
                "fisher_accuracy_ladder replaces fisher_accuracy_likelihood "
                "and fisher_accuracy_camb; pass the ladder alone.",
            )
        reference_precision = None
        model = None
        window_discarded = None
        start = perf_counter()
        try:
            setup_error = None
            if 0 == rank:
                try:
                    output.mkdir(parents=True, exist_ok=True)
                    (output / "source.yaml").write_text(source.read_text())
                    if save_fisher_contours and sigma8_window is not None:
                        # the saved broad table holds only points E5 scores:
                        # draw again until n_models have CAMB sigma8 inside
                        # the window, as the comparison's random draws do
                        model = window_model()
                        try:
                            points, window_discarded = _matter_emulator_window_draws(
                                points,
                                draw,
                                lambda point: _inside_sigma8_window(
                                    model,
                                    point,
                                    sigma8_window,
                                ),
                                n_models,
                            )
                        finally:
                            model.close()
                            model = None
                    if points_file is None:
                        columns = sorted(points[0])
                        points_file = output / "points.txt"
                        np.savetxt(
                            points_file,
                            [
                                [point[name] for name in columns]
                                for point in points
                            ],
                            header=" ".join(columns),
                        )
                except Exception as error:
                    setup_error = f"{type(error).__name__}: {error}"
            if mpi_comm is not None:
                setup_error = mpi_comm.bcast(setup_error, root=0)
            if setup_error is not None:
                raise ValueError(setup_error)
            normal = copy.deepcopy(fisher_settings)
            if use_emulator_switch:
                normal["likelihood"][likelihood_name]["use_emulator"] = 0
            # Fisher derivatives never use the non-Limber early exit. A
            # real-space C_l (w(theta), gamma_t, cluster w_cc and w_cg)
            # switches to Limber at a multipole that is an integer and moves
            # with the parameters, so stencil points on either side of a
            # switch put a step into the derivative, which the Fisher matrix
            # reads as information. Two settings enforce it in every stage
            # and every mode: the likelihood options (zero_early_exit, before
            # each model is built and after any accuracy override) and the
            # compiled interface itself during the stencils
            # (derivative_mode), which also covers likelihoods that never set
            # the tolerances and so run at the core defaults 0.002 (gg) and
            # 0.01 (gs).
            def zero_early_exit(settings):
                options = settings["likelihood"][likelihood_name]
                for key in ("nonlimber_tolerance_gg", "nonlimber_tolerance_gs"):
                    if key in native_defaults:
                        options[key] = 0.0

            def derivative_mode(likelihood):
                from cosmolike_notebook_utils import fisher as cf

                # the compiled interface the likelihood itself calls: its
                # module imports it as ci; the project-name lookup is the
                # fallback
                native = getattr(
                    sys.modules.get(type(likelihood).__module__),
                    "ci",
                    None,
                )
                if native is None:
                    native = sys.modules.get(f"cosmolike_{project.name}_interface")
                if native is None:
                    raise ValueError(
                        "Fisher stencils: the likelihood's compiled interface "
                        "was not found, so its non-Limber early exit cannot "
                        "be switched off",
                    )
                if not hasattr(native, "init_nonlimber_tolerance"):
                    # an interface without the setter binds no projection
                    # with an early exit (des_3pcf: Limber shear only)
                    return contextlib.nullcontext()
                mode = contextlib.ExitStack()
                built = None
                if hasattr(native, "get_nonlimber_tolerance"):
                    built = tuple(float(x) for x in native.get_nonlimber_tolerance())
                # the likelihoods' own fallbacks are the core defaults;
                # nonlimber_derivative_mode restores them on exit, also
                # after an exception
                mode.enter_context(
                    cf.nonlimber_derivative_mode(
                        interface=native,
                        production_gg=getattr(
                            likelihood,
                            "nonlimber_tolerance_gg",
                            0.002,
                        ),
                        production_gs=getattr(
                            likelihood,
                            "nonlimber_tolerance_gs",
                            0.01,
                        ),
                    ),
                )
                try:
                    if built is not None:
                        in_use = tuple(float(x) for x in native.get_nonlimber_tolerance())
                        if in_use != (0.0, 0.0):
                            raise ValueError(
                                "Fisher stencils need the non-Limber early "
                                "exit off; the interface reports tolerances "
                                f"{in_use}",
                            )
                        print(
                            f"Rank {rank} {stage}: non-Limber early-exit tolerances "
                            f"(gg, gs) after the model build {built}, before the "
                            f"stencils {in_use}.",
                            flush=True,
                        )

                        # runs on exit before the production values return,
                        # so it reads the tolerances the last stencil used
                        def check_after_stencils():
                            after = tuple(
                                float(x)
                                for x in native.get_nonlimber_tolerance()
                            )
                            print(
                                f"Rank {rank} {stage}: non-Limber early-exit tolerances "
                                f"(gg, gs) after the stencils {after}.",
                                flush=True,
                            )
                            if after != (0.0, 0.0):
                                raise ValueError(
                                    "A Fisher stencil changed the non-Limber "
                                    f"early-exit tolerances to {after}",
                                )

                        mode.callback(check_after_stencils)
                except BaseException:
                    mode.close()
                    raise
                return mode

            refined = None
            stages, stage_labels = _fom_screen_stages(
                single_step=single_step,
                confirmation=fisher_confirmation_settings is not None,
                ladder=fisher_accuracy_ladder,
            )
            stage_rows = []
            highest = None
            stage_inputs = {}
            compared = {}
            for stage in stages:
                # a copy: zero_early_exit below must not reach normal or
                # refined, which later accuracy stages copy again
                current = copy.deepcopy(normal if refined is None else refined)
                if "confirmation_accuracy" == stage:
                    current = copy.deepcopy(refined)
                    if fisher_confirmation_settings is None:
                        options = refined["likelihood"][likelihood_name]
                        boost = float(options["accuracyboost"])
                        native_controls = {
                            "accuracyboost": max(boost, min(3., 1.5*boost)),
                            "integration_accuracy": abs(
                                int(options["integration_accuracy"]),
                            ) + 1,
                        }
                        if "threepcf_accuracy" in options:
                            controls = dict(options["threepcf_accuracy"] or {})
                            for key in ("accuracy_boost", "integration_accuracy_boost"):
                                controls[key] = 1.5*float(controls.get(key, 1.))
                            native_controls["threepcf_accuracy"] = controls
                        args = refined["theory"]["camb"]["extra_args"]
                        camb_controls = {
                            "AccuracyBoost": 1.5*float(args["AccuracyBoost"]),
                            "k_per_logint": int(np.ceil(1.5*args["k_per_logint"])),
                        }
                    else:
                        native_controls, camb_controls = fisher_confirmation_settings
                    current["likelihood"][likelihood_name].update(native_controls)
                    current["theory"]["camb"]["extra_args"].update(camb_controls)
                    highest = current
                if "top_accuracy" == stage:
                    # Highest+1 advances the integration level once more
                    # while leaving the non-Limber radial grid unchanged.
                    current = copy.deepcopy(highest)
                    if fisher_top_settings is None:
                        native_controls, camb_controls = _top_accuracy_controls(
                            highest["likelihood"][likelihood_name],
                            highest["theory"]["camb"]["extra_args"],
                        )
                    else:
                        native_controls, camb_controls = fisher_top_settings
                    current["likelihood"][likelihood_name].update(native_controls)
                    current["theory"]["camb"]["extra_args"].update(camb_controls)
                if stage.startswith("rung_"):
                    native_controls, camb_controls = fisher_accuracy_ladder[int(stage[5
                        :]) - 1]
                    current = copy.deepcopy(normal)
                    current["likelihood"][likelihood_name].update(native_controls)
                    current["theory"]["camb"]["extra_args"].update(camb_controls)
                if "default_accuracy" == stage:
                    # Advance the numerical controls from their ordinary values.
                    refined = copy.deepcopy(normal)
                    options = refined["likelihood"][likelihood_name]
                    boost = float(native_defaults["accuracyboost"])
                    options["accuracyboost"] = max(boost, min(3., 2.*boost))
                    options["integration_accuracy"] = abs(
                        int(native_defaults["integration_accuracy"]),
                    )+1
                    if "threepcf_accuracy" in native_defaults:
                        controls = dict(native_defaults["threepcf_accuracy"] or {})
                        controls["accuracy_boost"] = 2.*float(
                            controls.get("accuracy_boost", 1.),
                        )
                        controls["integration_accuracy_boost"] = 2.*float(
                            controls.get("integration_accuracy_boost", 1.),
                        )
                        options["threepcf_accuracy"] = controls
                    options.update(fisher_accuracy_likelihood or {})
                    fine_camb = refined["theory"]["camb"]["extra_args"]
                    fine_camb["AccuracyBoost"] = max(
                        2.,
                        float(fine_camb.get("AccuracyBoost", 1.)),
                    )
                    fine_camb["k_per_logint"] = max(
                        50,
                        int(fine_camb.get("k_per_logint", 0)),
                    )
                    fine_camb.update(fisher_accuracy_camb or {})
                zero_early_exit(current)
                # Compare the inherited options as well as the explicit
                # overrides. The native integrators use the magnitude
                # of the signed level.
                settings = dict(native_defaults)
                settings.update(current["likelihood"][likelihood_name])
                level = settings["integration_accuracy"]
                settings["integration_accuracy"] = abs(level)
                camb = {"AccuracyBoost": 1., "k_per_logint": 0}
                camb.update(current["theory"]["camb"]["extra_args"])
                for previous, controls in compared.items():
                    if (settings, camb) == controls:
                        raise ValueError(
                            f"Fisher settings {previous} and {stage} have "
                            "identical likelihood and CAMB controls."
                        )
                compared[stage] = (settings, camb)
                stage_inputs[stage] = current

            for stage, current in stage_inputs.items():
                stage_start = perf_counter()
                error = None
                try:
                    model = get_model(info_or_yaml_or_file=current)
                    likelihood = model.likelihood[likelihood_name]
                    native_precision = np.asarray(get_precision())
                    if reference_precision is None:
                        reference_precision = native_precision.copy()
                    else:
                        np.testing.assert_array_equal(
                            native_precision,
                            reference_precision,
                        )
                except Exception as caught:
                    error = f"{type(caught).__name__}: {caught}"
                errors = [error] if mpi_comm is None else mpi_comm.allgather(error)
                if any(item is not None for item in errors):
                    raise ValueError(f"Fisher model setup failed: {errors}")
                fisher_rows, fisher_covariance = None, None
                if fisher_probe is not None:
                    if "xi" != fisher_probe or get_covariance is None:
                        raise ValueError(
                            "Shear Fisher requires probe xi and a covariance reader.",
                        )
                    nsource = likelihood.source_ntomo
                    nshear = nsource*(nsource+1)*likelihood.ntheta
                    fisher_rows = np.flatnonzero(
                        (0. < np.diag(reference_precision))
                        & (np.arange(len(reference_precision))<nshear),
                    )
                    fisher_covariance = np.asarray(get_covariance())
                destination = output/"fisher"
                baseline_stage = "default_accuracy" == stage
                if (
                    (single_step and not baseline_stage)
                        or (not single_step and stage != stages[-1])
                ):
                    destination = destination/stage
                with derivative_mode(likelihood):
                    compute_matter_emulator_fisher(
                        model=model,
                        likelihood=likelihood,
                        center=base_point if fisher_center is None else fisher_center,
                        precision=reference_precision,
                        params=model.info()["params"],
                        output=destination,
                        sample_power=fisher_sample_power,
                        parameters=fisher_parameters,
                        steps=fisher_steps,
                        rows=fisher_rows,
                        covariance=fisher_covariance,
                        select_vector=select_vector,
                        derivative_provider=derivative_provider,
                        stencil_rows_provider=stencil_rows_provider,
                        amplitude_bias_cuts=amplitude_bias_cuts,
                        mpi_comm=mpi_comm,
                        sample=not single_step and stage == stages[-1],
                        noise_screen=True,
                        single_step=single_step,
                        noise_reference=None if baseline_stage else (
                            output/"fisher" if single_step else output
                                /"fisher"/"default_accuracy"),
                    )
                if 0 == rank:
                    seconds = perf_counter() - stage_start
                    counts = (destination / "evaluation_counts.txt").read_text().rstrip()
                    (destination / "wall_time.txt").write_text(
                        f"{stage}: {seconds:.6f} seconds\n",
                    )
                    print(
                        f"{stage} ({stage_labels.get(stage, stage)}): {seconds:.3f} s. {counts}",
                        flush=True,
                    )
                    settings_file = destination / "numerical_settings.txt"
                    effective = model.info()
                    native_options = effective["likelihood"][likelihood_name]
                    camb_options = effective["theory"]["camb"]["extra_args"]
                    settings_file.write_text(
                        f"stage={stage}\n"
                        f"likelihood={native_options}\n"
                        f"CAMB={camb_options}\n"
                        f"physics={_configuration_physics(effective)}\n"
                        f"FoM relative tolerance={fisher_fom_tolerance}\n"
                        "Fisher uses the example's physical theory with mnu=0.06 eV.\n"
                        "Non-Limber early exit off: tolerances 0 during the stencils.\n"
                        + (destination/"fiducial_likelihood.txt").read_text(),
                    )
                    if single_step:
                        # the baseline has no shift file: every target is 1
                        shifts = None if baseline_stage else _read_fom_target_shifts(
                            destination,
                        )
                        stage_rows.append(
                            (
                                stage,
                                (
                                    native_options["accuracyboost"],
                                    native_options["integration_accuracy"],
                                    native_options.get("nonlimber_accuracyboost", ""),
                                    camb_options.get("AccuracyBoost", 1.),
                                    camb_options.get("k_per_logint", 0),
                                ),
                                shifts,
                                settings_file.relative_to(output / "fisher"),
                            ),
                        )
                model.close()
                model = None
            gate_error = None
            if 0 == rank and not single_step:
                try:
                    compare_matter_emulator_fisher_accuracy(
                        base=output/"fisher"/stages[-2],
                        refined=output/"fisher",
                        tolerance=fisher_fom_tolerance,
                        require_convergence=False,
                    )
                except Exception as caught:
                    gate_error = f"{type(caught).__name__}: {caught}"
            if mpi_comm is not None:
                gate_error = mpi_comm.bcast(gate_error, root=0)
            if gate_error is not None:
                raise ValueError(gate_error)
            if 0 == rank:
                destination = output / "fisher"
                if single_step:
                    table, failed = _fom_accuracy_table(
                        stage_rows,
                        stage_labels,
                        fisher_fom_tolerance,
                        physics=_configuration_physics(effective),
                    )
                    (destination / "fom_accuracy.tsv").write_text(table)
                else:
                    gate = (destination / "fom_convergence_status.txt").read_text()
                    failed = int("passed=True" not in gate.splitlines()[0])
                if save_fisher_contours:
                    if single_step:
                        sample_matter_emulator_fisher(
                            destination,
                            sample_power=fisher_sample_power,
                        )
                    # Both tables are drawn by this run (a supplied table
                    # may come from older physics or a wider box): the broad
                    # one above, the focused one from this Fisher matrix.
                    if local_points_file is not None:
                        print(
                            f"Focused table {local_points_file} not used: the saved "
                            "reference draws its focused table from this Fisher "
                            "matrix.",
                            flush=True,
                        )
                    focus_window_model = (
                        window_model() if sigma8_window is not None else None
                    )
                    try:
                        local_points_file = draw_matter_emulator_focused_points(
                            destination,
                            n_models=25,
                            seed=seed + 10000,
                            base_point=base_point,
                            support_example=emul2_example,
                            support_info=info,
                            window_check=(
                                lambda point: _inside_sigma8_window(
                                    focus_window_model,
                                    point,
                                    sigma8_window,
                                )
                                if focus_window_model is not None else None
                            ),
                            window_label=(
                                f"CAMB sigma8 in {list(sigma8_window)}"
                                if sigma8_window is not None else None
                            ),
                        )
                    finally:
                        if focus_window_model is not None:
                            focus_window_model.close()
                    box = {}
                    for name, (lo, hi) in test_bounds.items():
                        box[name] = [
                            float(lo) if np.isfinite(lo) else None,
                            float(hi) if np.isfinite(hi) else None,
                        ]
                    window = "no sigma8 window"
                    if sigma8_window is not None:
                        window = (f"CAMB sigma8 inside {list(sigma8_window)} "
                                  f"({window_discarded} draws outside it discarded)")
                    broad_name, focused_name = _reference_table_names(
                        broad_count=n_models,
                        focused_count=25,
                    )
                    point_tables = {
                        broad_name: (
                            f"drawn by this reference: {n_models} prior draws, generator "
                            f"seed {seed} + index (replacements [{seed}, 1, index]), "
                            f"inside the test box {box} (support caps included), "
                            f"omegabh2 < 0.035, EMUL2 support {draw_cuts} and {window}"
                        ),
                        focused_name: (
                            "drawn by this reference: 25 joint bounded Fisher rows, "
                            f"seed {seed + 10000}; filtered through the matched "
                            f"EMUL2 support cuts {draw_cuts} before selection; "
                            f"CAMB sigma8 window {sigma8_window} screened during "
                            "selection, with calculation failures retained."
                        ),
                    }
                    freeze_matter_emulator_reference(
                        output,
                        output / "reference",
                        points_file,
                        local_points_file,
                        point_tables=point_tables,
                    )
                total = perf_counter() - start
                (output / "wall_time.txt").write_text(f"total: {total:.6f} seconds\n")
                print(f"Total standalone Fisher calibration: {total:.3f} s", flush=True)
            else:
                failed = None
        except Exception as error:
            if model is not None:
                model.close()
            print(f"Fisher calibration failed: {error}", flush=True)
            failed = 1
        return failed if mpi_comm is None else mpi_comm.bcast(failed, root=0)

    reference_note = ""
    if 0 == rank and (0 < focused_models or fisher_reference is not None):
        reference_start = perf_counter()
        try:
            if (
                fisher_reference is None
                    or not (Path(fisher_reference) / "reference.json").is_file()
            ):
                raise FileNotFoundError(f"no saved reference at {fisher_reference}")
            reference = _load_matter_emulator_reference(fisher_reference)
            reference_note = reference["quality_note"]
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
        ) as error:
            reference_note = (
                f"Fisher contour unavailable: {error}. Vector errors remain applicable."
            )
        print(reference_note, flush=True)
        print(
            f"Fisher reference lookup: {perf_counter() - reference_start:.3f} s.",
            flush=True,
        )

    if matter_theory is None:
        # The requested folder goes first on the import path, even when it
        # is already further down the list, so it wins over any other
        # emulmps checkout on the path.
        while str(code_dir) in sys.path:
            sys.path.remove(str(code_dir))
        sys.path.insert(0, str(code_dir))
        from emulmps.emulmps import emulmps as matter_theory
        # Python imports a module once per process. If an earlier call
        # imported emulmps from another folder, the import above returns
        # that copy, and the hashes below would describe code that never
        # ran; refuse instead.
        imported_file = Path(sys.modules["emulmps.emulmps"].__file__).resolve()
        if imported_file.parent != (Path(code_dir) / "emulmps").resolve():
            raise ValueError(
                f"emulmps is already imported from {imported_file.parent}, not "
                f"from the requested {code_dir}; check each emulator folder in "
                "a fresh Python process.",
            )

    if use_emulator_switch and not emul2_matched:
        raise ValueError(
            f"No EMUL2 example of {project.name} with the likelihood {likelihood_name} "
            "has an H(z) network for this benchmark's dark energy (first candidate: "
            f"{None if emul2_path is None else emul2_path.name}). The full EMUL2 route "
            "cannot be compared; the matter-power-only diagnostic still runs.",
        )

    # Random draws inside the sigma8 window: keep drawing until n_models
    # points have CAMB sigma8 inside it. Each candidate costs one CAMB
    # reference evaluation; the CAMB route repeats it for the kept points.
    # A restart reuses the kept points of the output folder; the
    # provenance check below confirms they belong to the same settings.
    window_note = ""
    window_error = None
    if sigma8_window is not None and points_file is None:
        if 0 == rank:
            try:
                saved_points = output / "points.txt"
                saved_provenance = output / "provenance.txt"
                if saved_points.exists() and saved_provenance.exists():
                    columns = saved_points.read_text().splitlines()[0].lstrip("#").split()
                    points = [
                        dict(zip(columns, (float(value) for value in row)))
                        for row in np.loadtxt(saved_points, ndmin=2)
                    ]
                    window_note = "".join(
                        line + "\n"
                        for line in
                                          saved_provenance.read_text().splitlines()
                        if "random draws discarded" in line
                    )
                else:
                    model = window_model()
                    try:
                        points, discarded = _matter_emulator_window_draws(
                            points,
                            draw,
                            lambda point: _inside_sigma8_window(
                                model,
                                point,
                                sigma8_window,
                            ),
                            n_models,
                        )
                    finally:
                        model.close()
                    window_note = (f"{discarded} random draws discarded: CAMB sigma8 outside "
                                   f"the window {sigma8_window}\n")
                print(
                    window_note,
                    end="",
                    flush=True,
                )
            except Exception as error:
                window_error = (
                    f"{type(error).__name__}: {error} (sigma8 window {sigma8_window})"
                )
        if mpi_comm is not None:
            (
                points,
                window_note,
                window_error,
            ) = mpi_comm.bcast(
                (
                    points,
                    window_note,
                    window_error,
                ),
                root=0,
            )
        if window_error is not None:
            raise ValueError(window_error)

    inside, support_cuts, support_reasons = _matter_emulator_support(
        emul2_example,
        points,
        info,
        return_reasons=True,
    )
    candidate_settings = _matter_emulator_candidate(
        info=info,
        likelihood_name=likelihood_name,
        root=root,
        data_dir=data_dir,
        matter_theory=matter_theory,
        candidate_extra_args=candidate_extra_args,
        use_emulator_switch=use_emulator_switch,
        emul2_theory=emul2_example.get("theory"),
    )
    metadata_error = None
    if 0 == rank:
        try:
            output.mkdir(parents=True, exist_ok=True)
            if (output / "source.yaml").exists():
                if (output / "source.yaml").read_text() != source.read_text():
                    raise ValueError(
                        "Saved YAML differs; choose a new --output directory.",
                    )
            columns = sorted(points[0])
            table = []
            for point in points:
                table.append([point[name] for name in columns])
            if (output / "points.txt").exists():
                previous = np.loadtxt(output / "points.txt", ndmin=2)
                if previous.shape != np.shape(table) or not np.array_equal(
                    previous,
                    table,
                ):
                    raise ValueError(
                        "Saved points differ; choose a new output directory.",
                    )
            np.savetxt(
                fname=output / "points.txt",
                X=table,
                header=" ".join(columns),
            )
            (output / "source.yaml").write_text(source.read_text())
            def source_label(path):
                """Record a location relative to Cocoa while retaining its checksum."""
                if path is None:
                    return "None"
                return os.path.relpath(Path(path).resolve(), root.resolve())

            with io.StringIO() as record:
                record.write(f"models={n_models}\nseed={seed}\nlimit={limit}\n")
                record.write(
                    f"effective emulator test bounds={test_bounds}; omegabh2 < 0.035\n",
                )
                record.write(
                    f"EMUL2 example={source_label(emul2_path)}; support cuts={support_cuts}; "
                    f"outside support (model_index)={np.flatnonzero(~inside).tolist()}\n",
                )
                record.write(
                    f"sigma8 window (CAMB sigma8)={sigma8_window}\n" + window_note,
                )
                if points_file is not None:
                    record.write(f"explicit parameter table={source_label(points_path)}; seed unused\n")
                record.write(
                    f"mnu=0.06 eV; plain mead2020; CAMB extra_args={camb_args}\n",
                )
                if use_emulator_switch:
                    record.write(
                        "CAMB reference; EMUL2 candidate uses emulated distances and spectra\n",
                    )
                else:
                    record.write(
                        "Diagnostic matter-power-only comparison with CAMB background "
                        "and sigma8 on both routes; not a pass/fail\n",
                    )
                record.write(
                    f"candidate_extra_args={candidate_extra_args}; native_selection={select_vector is not None}\n",
                )
                record.write(
                    f"use_emulator_switch={use_emulator_switch}; "
                    f"OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS')}\n",
                )
                for directory in (
                    project,
                    Path(__file__).resolve().parents[1],
                    code_dir,
                    data_dir,
                ):
                    result = subprocess.run(
                        [
                            "git",
                            "-C",
                            str(directory),
                            "rev-parse",
                            "HEAD",
                        ],
                        text=True,
                        capture_output=True,
                        check=False,
                    )
                    revision = (
                        result.stdout.strip() if 0 == result.returncode else "unversioned"
                    )
                    record.write(f"{source_label(directory)}: {revision}\n")
                # A Git revision survives local edits. Hash the survey inputs,
                # including the measured vector (its score is checkpointed),
                # and the actual compiled module and networks selected here.
                files = set()
                options = info["likelihood"][likelihood_name]
                dataset_path = options.get("path")
                folder = project / "data" if dataset_path is None else root / dataset_path
                dataset = folder / options["data_file"]
                files.add(dataset)
                for line in dataset.read_text().splitlines():
                    entry = line.split("#", 1)[0]
                    if "=" in entry:
                        value = entry.split("=", 1)[1].strip()
                        if value and (folder / value).is_file():
                            files.add(folder / value)
                for value in options.values():
                    if isinstance(value, str) and value and (root / value).is_file():
                        files.add(root / value)
                # Cobaya expands likelihood defaults from the project's package.
                for pattern in ("*.yaml", "*.py"):
                    files.update((project / "likelihood").glob(pattern))
                native = sys.modules[f"cosmolike_{project.name}_interface"]
                files.add(Path(native.__file__))
                camb_package = root / info["theory"]["camb"]["path"] / "camb"
                files.add(camb_package / "camblib.so")
                files.update(camb_package.glob("*.py"))
                for theory in info["theory"]:
                    package = Path(__file__).resolve().parents[1] / "theory" / theory
                    if package.is_dir():
                        files.update(package.glob("*.py"))
                        files.update(package.glob("*.yaml"))
                linear = root / "external_modules/data/emultrf/emulmps/npce_emul"
                nonlinear = data_dir / "emulmps/w0wa_mead2020"
                networks = {
                    "model_file": linear / "emulator_npce.keras",
                    "metadata_file": linear / "metadata.joblib",
                    "nl_model_file": nonlinear / "emulator_mead2020.keras",
                    "nl_metadata_file": nonlinear / "metadata.joblib",
                }
                for key, path in networks.items():
                    files.add(Path((candidate_extra_args or {}).get(key, path)))
                files.update((code_dir / "emulmps").rglob("*.py"))
                # Resuming requires the same model, derivative and comparison code.
                for filename in (
                    "__init__.py",
                    "harness.py",
                    "common.py",
                    "fisher.py",
                    "emulator.py",
                ):
                    files.add(Path(__file__).with_name(filename))
                if emul2_path is not None:
                    files.add(emul2_path)
                for path in sorted(files):
                    record.write(f"{source_label(path)} {sha256_of(path)}\n")
                provenance = record.getvalue()
            previous_provenance = output / "provenance.txt"
            if not previous_provenance.exists() and any(output.glob("*_vectors.npy")):
                raise ValueError(
                    "Missing checkpoint provenance; use a fresh output directory.",
                )
            if (
                previous_provenance.exists()
                    and previous_provenance.read_text() != provenance
            ):
                raise ValueError(
                    "Saved model provenance differs; choose a new output directory.",
                )
            previous_provenance.write_text(provenance)

        except Exception as error:
            metadata_error = f"{type(error).__name__}: {error}"
    if mpi_comm is not None:
        metadata_error = mpi_comm.bcast(metadata_error, root=0)
    if metadata_error is not None:
        raise ValueError(metadata_error)

    vectors = {}
    loglikes = {}
    reference_precision = None
    status = (output / "status.txt").open("a") if 0 == rank else io.StringIO()
    try:
        # Finish one model before initializing the next: the C library has
        # one global state. Holding two live likelihood instances would make
        # their setters and caches interfere with each other.
        for route in ("camb", "candidate"):
            route_start = perf_counter()
            if "camb" == route:
                settings = copy.deepcopy(info)
                if use_emulator_switch:
                    settings["likelihood"][likelihood_name]["use_emulator"] = 0
            else:
                settings = candidate_settings
            model = None
            model_error = None
            try:
                model = get_model(info_or_yaml_or_file=settings)
                if "candidate" == route and use_emulator_switch:
                    matter = model.theory["emulmps"]
                    if matter._use_camb or any(
                        type(theory).__module__.startswith("cobaya.theories.camb")
                        for theory in model.theory.values()
                    ):
                        raise ValueError(
                            "The EMUL2 comparison candidate resolved a CAMB backend",
                        )
                    providers = model.provider.requirement_providers
                    expected = {
                        "comoving_radial_distance": "emulbaosn",
                        "Pk_interpolator": "emulmps",
                        "rdrag": "emulrdrag",
                    }
                    for quantity, theory in expected.items():
                        if providers.get(quantity) is not model.theory[theory]:
                            raise ValueError(
                                f"The EMUL2 candidate requires {theory} for {quantity}",
                            )
                    if "camb" in model.theory:
                        raise ValueError("The EMUL2 candidate must not contain CAMB")
                    if providers.get("sigma8_z", matter) is not matter:
                        raise ValueError(
                            "The EMUL2 candidate requires emulmps for sigma8_z",
                        )
                    if (
                        "sigma8" in settings["params"]
                            and "sigma8" not in matter.output_params
                    ):
                        raise ValueError(
                            "The EMUL2 candidate must report sigma8 from emulmps",
                        )
                    if "H0" not in model.parameterization.input_params():
                        raise ValueError(
                            "Supply H0 directly in the fixed vector comparison",
                        )
                    if 0 == rank:
                        print(
                            "EMUL2 candidate providers verified: emulbaosn distance, "
                            "emulmps P(k) and sigma8, emulrdrag, direct H0",
                            flush=True,
                        )
                if ("camb" == route and sigma8_window is not None
                        and "sigma8" not in model.parameterization.derived_params()):
                    raise ValueError(
                        "The sigma8 window needs sigma8 as a derived "
                        "parameter of the benchmark.",
                    )
            except Exception as error:
                model_error = f"{type(error).__name__}: {error}"
            errors = [model_error] if mpi_comm is None else mpi_comm.allgather(
                model_error,
            )
            if any(error is not None for error in errors):
                if model is not None:
                    model.close()
                raise RuntimeError(f"MPI model initialization failed: {errors}")
            likelihood = model.likelihood[likelihood_name]
            if 0 == rank and "camb" == route:
                (output / "effective_reference.yaml").write_text(yaml_dump(settings))
                print(f"Effective matched CAMB settings: {camb_args}", flush=True)
            precision = np.asarray(get_precision())
            precision_error = None
            try:
                if reference_precision is None:
                    reference_precision = precision.copy()
                    if 0 == rank:
                        if (output / "precision.npy").exists():
                            np.testing.assert_array_equal(
                                np.load(output / "precision.npy"),
                                precision,
                            )
                        else:
                            np.save(file=output / "precision.npy", arr=precision)
                else:
                    np.testing.assert_array_equal(precision, reference_precision)
            except Exception as error:
                precision_error = f"{type(error).__name__}: {error}"
            errors = [precision_error] if mpi_comm is None else mpi_comm.allgather(
                precision_error,
            )
            if any(error is not None for error in errors):
                raise RuntimeError(f"Saved/native precision differs: {errors}")
            rows = np.full((n_models, len(precision)), np.nan)
            loglike_rows = np.full(n_models, np.nan)
            # sigma8 of each CAMB reference evaluation (NaN when not evaluated)
            sigma8_rows = np.full(n_models, np.nan)
            done = np.zeros(n_models, dtype=bool)
            resume_error = None
            if 0 == rank:
                try:
                    vector_path = output / f"{route}_vectors.npy"
                    loglike_path = output / f"{route}_loglikes.npy"
                    done_path = output / f"{route}_done.npy"
                    sigma8_path = output / f"{route}_sigma8.npy"
                    if "camb" == route and sigma8_path.exists():
                        sigma8_rows = np.load(sigma8_path)
                        if sigma8_rows.shape != (n_models,):
                            raise ValueError(
                                "Saved CAMB sigma8 values have another shape.",
                            )
                    if vector_path.exists() and loglike_path.exists():
                        saved_rows = np.load(vector_path)
                        saved_loglikes = np.load(loglike_path)
                        if (
                            saved_rows.shape != rows.shape
                                or saved_loglikes.shape != loglike_rows.shape
                        ):
                            raise ValueError(
                                "Saved comparison checkpoint has another shape.",
                            )
                        rows, loglike_rows = saved_rows, saved_loglikes
                        done = (np.all(np.isfinite(rows), axis=1)
                                & np.isfinite(loglike_rows))
                        if done_path.exists():
                            saved_done = np.load(done_path)
                            if saved_done.shape != done.shape:
                                raise ValueError(
                                    "Saved completion flags have another shape.",
                                )
                            done = saved_done.astype(bool)
                except Exception as error:
                    resume_error = f"{type(error).__name__}: {error}"
            if mpi_comm is not None:
                resume_error = mpi_comm.bcast(resume_error, root=0)
                (
                    rows,
                    loglike_rows,
                    sigma8_rows,
                    done,
                ) = mpi_comm.bcast(
                    (
                        rows,
                        loglike_rows,
                        sigma8_rows,
                        done,
                    ),
                    root=0,
                )
            if resume_error is not None:
                raise ValueError(resume_error)
            reused = int(np.count_nonzero(done))

            def evaluate_point(job):
                index = job[0]
                point = points[index]
                vector = None
                loglike = np.nan
                sigma8 = np.nan
                if not inside[index]:
                    return (
                        index,
                        None,
                        loglike,
                        f"{route} cosmology {index + 1}/{n_models}: outside emulator "
                        f"support ({', '.join(support_reasons[index])}), not scored",
                        sigma8,
                    )
                if "candidate" == route and outside_window[index]:
                    return (
                        index,
                        None,
                        loglike,
                        f"{route} cosmology {index + 1}/{n_models}: outside the sigma8 "
                        f"window (CAMB sigma8 {camb_sigma8[index]:.6g}), not scored",
                        sigma8,
                    )
                try:
                    posterior = model.logposterior(params_values=point, cached=False)
                    if not np.isfinite(posterior.loglike):
                        raise ValueError(
                            "Nonfinite likelihood; no current prediction accepted.",
                        )
                    if hasattr(likelihood, "last_datavector"):
                        # The uncached posterior call just evaluated this
                        # vector, including any Python stochastic templates.
                        # Retain it without repeating expensive native setters.
                        vector = np.array(likelihood.last_datavector, copy=True)
                    else:
                        # to_input(dict) changes Cobaya's internal sampled
                        # ordering. Its canonical check prevents assigning
                        # values to the wrong names on the next evaluation.
                        inputs = model.parameterization.to_input(
                            sampled_params_values=model.parameterization.check_sampled(
                                point,
                            ),
                        )
                        vector = np.asarray(likelihood.get_datavector(**inputs))
                    if 1 != vector.ndim or not np.all(np.isfinite(vector)):
                        raise ValueError("Prediction shape or finite-value check failed.")
                    # Re-score the saved vector through the same likelihood.
                    # A disagreement means the repeated getter changed state;
                    # such a row is invalid, not an emulator accuracy result.
                    repeated_loglike = likelihood.compute_logp(datavector=vector)
                    if not np.isclose(
                        a=repeated_loglike,
                        b=posterior.loglike,
                        rtol=1.e-12,
                        atol=1.e-8,
                    ):
                        raise ValueError(
                            "Saved prediction does not reproduce its likelihood.",
                        )
                    if select_vector is not None:
                        vector = np.asarray(select_vector(vector))
                    if vector.shape != (len(precision),) or not np.all(
                        np.isfinite(vector),
                    ):
                        raise ValueError(
                            "Selected prediction does not match its precision.",
                        )
                    loglike = posterior.loglike
                    if "camb" == route and sigma8_window is not None:
                        # sigma8 for the window; a failed read leaves NaN
                        # (scored) and never discards the vector
                        try:
                            derived = dict(
                                zip(
                                    model.parameterization.derived_params(),
                                    posterior.derived,
                                ),
                            )
                            sigma8 = float(derived["sigma8"])
                        except Exception:
                            sigma8 = np.nan
                    message = f"{route} cosmology {index + 1}/{n_models}: evaluated"
                except Exception as error:
                    vector = None
                    loglike = np.nan
                    sigma8 = np.nan
                    # Keep the failed row as NaN. Never reuse a previous
                    # vector, redraw a point, or count a rejection as a pass.
                    message = f"{route} cosmology {index + 1}/{n_models}: FAILED {type(error).__name__}: {error}"
                return (
                    index,
                    vector,
                    loglike,
                    message,
                    sigma8,
                )

            # Use the same shared MPI job owner as the established DESI
            # Fisher driver. Small rounds let rank zero save checkpoints
            # between rounds, without another scheduling implementation.
            pending = np.flatnonzero(~done)
            for first in range(
                0,
                len(pending),
                size,
            ):
                jobs = [(int(index),) for index in pending[first:first + size]]
                if mpi_comm is None:
                    gathered = [evaluate_point(job) for job in jobs]
                else:
                    results, _ = run_jobs(
                        mpi_comm,
                        jobs,
                        evaluate_point,
                    )
                    gathered = list(results.values()) if 0 == rank else None
                checkpoint_error = None
                if 0 == rank:
                    try:
                        for item in gathered:
                            if item is None:
                                continue
                            (
                                index,
                                vector,
                                loglike,
                                message,
                                sigma8,
                            ) = item
                            if vector is not None:
                                rows[index] = vector
                                loglike_rows[index] = loglike
                                sigma8_rows[index] = sigma8
                            done[index] = True
                            print(message, flush=True)
                            status.write(message + "\n")
                        status.flush()
                        np.save(output / f"{route}_vectors.npy", rows)
                        np.save(output / f"{route}_loglikes.npy", loglike_rows)
                        np.save(output / f"{route}_done.npy", done)
                        if "camb" == route:
                            np.save(output / "camb_sigma8.npy", sigma8_rows)
                    except Exception as error:
                        checkpoint_error = f"{type(error).__name__}: {error}"
                if mpi_comm is not None:
                    checkpoint_error = mpi_comm.bcast(checkpoint_error, root=0)
                if checkpoint_error is not None:
                    raise RuntimeError(checkpoint_error)
            if mpi_comm is not None:
                (
                    rows,
                    loglike_rows,
                    sigma8_rows,
                ) = mpi_comm.bcast(
                    (
                        rows,
                        loglike_rows,
                        sigma8_rows,
                    ),
                    root=0,
                )
            vectors[route], loglikes[route] = rows, loglike_rows
            if "camb" == route:
                # The candidate scores only points whose CAMB sigma8 lies in
                # the window; a failed CAMB row (NaN) stays scored, so it
                # still counts as an incomplete reference.
                camb_sigma8 = sigma8_rows
                outside_window = np.zeros(n_models, dtype=bool)
                if sigma8_window is not None:
                    lower, upper = (float(value) for value in sigma8_window)
                    outside_window = (np.isfinite(camb_sigma8)
                                      & ((camb_sigma8 < lower) | (camb_sigma8 > upper)))
            if model is not None:
                model.close()
            if 0 == rank:
                elapsed = perf_counter() - route_start
                print(
                    f"{output.name} {route}: {elapsed:.3f} s; "
                    f"{n_models - reused} new points; {reused} reused.",
                    flush=True,
                )
    finally:
        status.close()

    if 0 == rank:
        residuals = vectors["candidate"] - vectors["camb"]
        distances = np.einsum(
            "ij,jk,ik->i",
            residuals,
            reference_precision,
            residuals,
        )
        finite = np.isfinite(distances)
        log_weights = loglikes["camb"] - loglikes["candidate"]
        # Scored points: inside the emulator support and the sigma8 window.
        scored = inside & ~outside_window
        passed = finite & scored & (0.0 <= distances) & (distances < limit)
        counts = _matter_emulator_score_counts(distances, scored, limit)
        result_table = np.column_stack(
            (
                np.arange(n_models),
                distances,
                passed.astype(int),
                log_weights,
                inside.astype(int),
                camb_sigma8,
                (~outside_window).astype(int),
            ),
        )
        # The diagnostic never passes or fails; its column says so.
        verdict = (
            "passes_strict_limit" if use_emulator_switch else "below_limit_diagnostic"
        )
        np.savetxt(
            fname=output / "distances.txt",
            X=result_table,
            header=f"model_index delta_chi2 {verdict} log_L_CAMB_minus_log_L_emulator "
                   "inside_emulator_support CAMB_sigma8 inside_sigma8_window",
        )
        # Prior draws include points that fit the data very poorly. Compare their
        # CAMB likelihoods with the best saved point before interpreting an error
        # as relevant to inference. Each row supplies its nuisance coordinates.
        # This is neither a profile likelihood nor a marginalized exclusion test.
        fit_penalty = np.full(n_models, np.nan)
        finite_reference = np.isfinite(loglikes["camb"])
        if finite_reference.any():
            best_loglike = np.max(loglikes["camb"][finite_reference])
            fit_penalty[finite_reference] = -2.0 * (
                loglikes["camb"][finite_reference] - best_loglike
            )
        np.savetxt(
            fname=output / "likelihood_relevance.txt",
            X=np.column_stack(
                (
                    np.arange(n_models),
                    loglikes["camb"],
                    fit_penalty,
                    distances,
                ),
            ),
            header="index logL_CAMB prescribed_nuisance_fit_penalty emulator_vector_error",
        )
        n_scored = counts["scored"]
        if use_emulator_switch:
            summary = f"{counts['passed']}/{n_scored} pass delta_chi2 < {limit}"
        else:
            summary = (
                f"{counts['passed']}/{n_scored} below delta_chi2 < {limit} (diagnostic)"
            )
        summary += f"; {counts['nonfinite']} nonfinite\n"
        if not inside.all():
            failed_cuts = {
                int(index): support_reasons[index]
                for index in np.flatnonzero(~inside)
            }
            summary += (f"{int((~inside).sum())} outside emulator support, not scored: "
                        f"model_index {np.flatnonzero(~inside).tolist()}, "
                        f"failed cuts {failed_cuts} of {emul2_path.name}\n")
        summary += window_note
        if (
            sigma8_window is not None
                and (points_file is not None or outside_window.any())
        ):
            summary += (f"{int(outside_window.sum())} outside the sigma8 window "
                        f"[{lower}, {upper}] (CAMB sigma8), not scored: "
                        f"model_index {np.flatnonzero(outside_window).tolist()}\n")
        if not use_emulator_switch:
            summary = ("Diagnostic: matter-power-only error (CAMB background and sigma8); "
                       "not a pass/fail. Compare with the full EMUL2 route.\n" + summary)
        if counts["median"] is not None:
            summary += (
                f"median={counts['median']:.9g}; "
                f"maximum={counts['maximum']:.9g}\n"
            )
        for threshold in (
            0.2,
            0.5,
            1.0,
            4.0,
        ):
            count = counts["below"][threshold]
            summary += f"delta_chi2 < {threshold}: {count}/{n_scored}\n"
        summary += f"delta_chi2 >= 4: {counts['at_least_four']}/{n_scored}\n"
        (output / "summary.txt").write_text(summary)
    focused_failed = 0
    local_input = None
    setup_error = None
    if 0 == rank and 0 < focused_models and local_points_file is not None:
        try:
            local_input = local_points_file
            supplied = np.atleast_1d(np.genfromtxt(local_input, names=True))
            if len(supplied) != focused_models:
                raise ValueError("Focused table row count differs from focused_models.")
        except Exception as error:
            local_input = None
            setup_error = f"{type(error).__name__}: {error}"
    if mpi_comm is not None:
        local_input, setup_error = mpi_comm.bcast((local_input, setup_error), root=0)
    if setup_error is None and local_input is not None:
        focused_failed = run_matter_emulator_prior_check(
            project=project,
            configuration=configuration,
            get_precision=get_precision,
            points_file=local_input,
            output_dir=output / "local",
            limit=limit,
            advisory=advisory,
            candidate_extra_args=candidate_extra_args,
            use_emulator_switch=use_emulator_switch,
            select_vector=select_vector,
            focused_models=0,
            mpi_comm=mpi_comm,
            get_model=get_model,
            matter_theory=matter_theory,
            run_jobs=run_jobs,
            emulator_code_dir=code_dir,
            emulator_data_dir=data_dir,
            sigma8_window=sigma8_window,
        )
    result = None
    if 0 == rank:
        if setup_error is not None:
            summary += f"Focused setup FAILED {setup_error}\n"
        elif local_input is not None:
            summary += f"Focused comparison: {focused_models} points; see local/summary.txt.\n"
        elif focused_models:
            summary += "Focused table unavailable; only the supplied broad points were compared.\n"
        summary += reference_note + "\n"
        contour_file = output / "fisher" / "contours.json"
        if reference is not None and reference.get("contours") is not None:
            try:
                plot_start = perf_counter()
                contour_file.parent.mkdir(exist_ok=True)
                _write_matter_emulator_json(contour_file, reference["contours"])
                plot_matter_emulator_fisher(
                    output=contour_file.parent,
                    points_file=output / "points.txt",
                    distances_file=output / "distances.txt",
                    project_name=project.name if project_name is None else project_name,
                    local_points_file=output / "local/points.txt"
                        if local_input is not None else None,
                    local_distances_file=output
                        / "local/distances.txt" if local_input is not None else None,
                )
                print(
                    f"Saved Fisher contour replot: {perf_counter() - plot_start:.3f} s.",
                    flush=True,
                )
            except Exception as error:
                summary += f"Fisher plot unavailable: {type(error).__name__}: {error}\n"
        complete = _matter_emulator_reference_complete(
            scored,
            finite_reference,
            camb_sigma8,
            sigma8_window,
        )
        if not complete.all():
            summary += (f"Incomplete reference: {int(complete.sum())}/{n_models} "
                        f"requested rows eligible; missing indices "
                        f"{np.flatnonzero(~complete).tolist()}.\n")
        any_candidate = np.any(complete & finite & (0.0 <= distances))
        if not any_candidate:
            summary += "No eligible finite nonnegative prediction distances.\n"
        calculation_failed = bool(
            setup_error or focused_failed or not complete.all() or not any_candidate
        )
        (output / "summary.txt").write_text(summary)
        print(summary, flush=True)
        # The matter-power-only diagnostic reports errors but never fails on them.
        if advisory or not use_emulator_switch:
            result = int(calculation_failed)
        else:
            result = (
                int((~(passed & complete)).sum())
                    + int(setup_error is not None) + focused_failed
            )
    return result if mpi_comm is None else mpi_comm.bcast(result, root=0)


def draw_matter_emulator_focused_points(
    output,  # Fisher directory containing bounded_samples.npz
    n_models=25,  # number of additional parameter points
    seed=10137,  # random seed for weighted sampling without replacement
    base_point=None,  # benchmark values for coordinates omitted from the Fisher
    support_example=None,  # matched EMUL2 YAML with exact emulator_* priors
    support_info=None,  # benchmark configuration for fixed support coordinates
    destination=None,  # output folder; defaults to the Fisher directory
    window_check=None,  # callable testing exact CAMB sigma8 at one joint point
    window_label=None,  # human-readable CAMB window for the provenance text
):
    """Save parameter draws from a validated bounded CAMB Fisher calculation.

    Sample the full weighted Fisher distribution and retain cosmological and
    nuisance coordinates together. Their correlations determine which joint
    physical points are tested by both theories. A given archive, matched
    support example and seed fix the draw. Sampling uses no emulator errors
    or observed-data fit scores.
    These are local Fisher draws, not samples from an inferred posterior.

    Arguments:
      output = Fisher directory containing bounded_samples.npz.
      n_models = number of additional parameter points.
      seed = random seed for weighted sampling without replacement.
      base_point = benchmark coordinates for parameters absent from the Fisher.
      support_example = matched EMUL2 example whose emulator_* priors define support.
      support_info = benchmark configuration for fixed cut coordinates.
      destination = optional output directory for the new table and definition.
      window_check = optional exact CAMB sigma8 eligibility test for each draw.
      window_label = description of the exact CAMB window when it is checked.
    Returns:
      path of focused_points.txt; the file contains named parameter columns.
    """
    from pathlib import Path
    import numpy as np

    output = Path(output)
    destination = output if destination is None else Path(destination)
    if (support_example is None) != (support_info is None):
        raise ValueError("EMUL2 support example and benchmark info must be supplied together.")
    if support_example is not None and base_point is None:
        raise ValueError("EMUL2 support filtering needs the full benchmark point.")
    if not isinstance(n_models, int) or 1 > n_models:
        raise ValueError(
            "The focused sample must contain a positive integer number of points.",
        )
    with np.load(file=output / "bounded_samples.npz") as record:
        if not bool(record["sampling_valid"]):
            raise ValueError("Focused draws require converged bounded Fisher sampling.")
        names = record["names"].tolist()
        values = record["values"].copy()
        weights = record["weights"].copy()
        lower = record["lower"]
        upper = record["upper"]
        valid = np.all(np.isfinite(values), axis=1)
        valid &= np.all((values >= lower) & (values <= upper), axis=1)
        valid &= np.isfinite(weights) & (0.0 < weights)
        rejected_bounds_or_weights = int(len(values) - np.count_nonzero(valid))
        baryon_allowed = _emulator_baryon_sample_mask(
            names,
            values,
            record,
        )
        rejected_baryon = int(np.count_nonzero(
            valid & np.logical_not(baryon_allowed)
        ))
        valid &= baryon_allowed
        before_analysis = int(np.count_nonzero(valid))
        if "omegam" in names:
            omega_m = values[:, names.index("omegam")]
            valid &= (0.2 < omega_m) & (0.475 > omega_m)
        if "ns" in names:
            tilt = values[:, names.index("ns")]
            valid &= (0.89 <= tilt) & (1.04 >= tilt)
        if "As_1e9" in names:
            valid &= 3.5 >= values[:, names.index("As_1e9")]
    rejected_analysis_box = before_analysis - int(np.count_nonzero(valid))
    cuts = {}
    before_support = int(np.count_nonzero(valid))
    if support_example is not None:
        candidate_indices = np.flatnonzero(valid)
        support_valid = np.zeros(len(values), dtype=bool)
        for start in range(0, len(candidate_indices), 4096):
            indices = candidate_indices[start:start + 4096]
            points = [
                base_point | dict(zip(names, values[index], strict=True))
                for index in indices
            ]
            inside, cuts = _matter_emulator_support(
                support_example,
                points,
                support_info,
            )
            support_valid[indices] = inside
        valid &= support_valid
    rejected_emul2_support = before_support - int(np.count_nonzero(valid))
    if np.count_nonzero(valid) < n_models:
        raise ValueError(
            "Too few bounded Fisher samples for the requested focused points.",
        )
    archive_indices = np.flatnonzero(valid)
    values = values[valid]
    weights = weights[valid]
    weights /= np.sum(weights)
    random = np.random.default_rng(seed=seed)
    selected = random.choice(
        a=len(values),
        size=n_models,
        replace=False,
        p=weights,
    )
    window_discarded = 0
    if window_check is not None:
        if not window_label:
            raise ValueError("A focused CAMB window check needs a provenance label.")
        used = np.zeros(len(values), dtype=bool)
        used[selected] = True

        def as_point(index):
            row = dict(zip(names, values[index], strict=True))
            return base_point | row if base_point is not None else row

        for position, index in enumerate(selected):
            if window_check(as_point(index)):
                continue
            window_discarded += 1
            for _ in range(20 * n_models):
                available = weights.copy()
                available[used] = 0.0
                total = float(np.sum(available))
                if total <= 0.0:
                    raise ValueError("No remaining bounded Fisher draws for CAMB window.")
                replacement = int(random.choice(
                    a=len(values),
                    size=None,
                    p=available / total,
                ))
                used[replacement] = True
                if window_check(as_point(replacement)):
                    selected[position] = replacement
                    break
                window_discarded += 1
            else:
                raise ValueError("Too few focused Fisher draws inside CAMB window.")
    rows = values[selected]
    columns = names
    if base_point is not None:
        if not set(names).issubset(base_point):
            raise ValueError("Fisher columns are missing from the benchmark point.")
        columns = sorted(base_point)
        result = []
        for row in rows:
            point = base_point | dict(zip(names, row, strict=True))
            result.append([point[name] for name in columns])
        rows = result
    destination.mkdir(parents=True, exist_ok=True)
    table = destination / "focused_points.txt"
    np.savetxt(
        fname=table,
        X=rows,
        header=" ".join(columns),
    )
    support_note = (
        f"Matched EMUL2 support cuts before weighted selection: {sorted(cuts)}.\n"
        if support_example is not None else "No EMUL2 support filter requested.\n"
    )
    window_note = (
        f"{window_label}; discarded {window_discarded} weighted candidates.\n"
        if window_check is not None else "No CAMB sigma8 window requested.\n"
    )
    (destination / "focused_definition.txt").write_text(
        f"Weighted bounded Fisher draws; count={n_models}; seed={seed}.\n"
        "Joint cosmology and nuisance draws from the bounded Fisher Gaussian.\n"
        "0.2 < Omega_m < 0.475; 0.89 <= ns <= 1.04; 1e9 As <= 3.5; "
        "omegabh2 < 0.035; no selection on emulator error.\n"
        f"{support_note}"
        f"{window_note}"
        f"Bounded sample SHA-256: {sha256_of(output / 'bounded_samples.npz')}.\n"
        "Both theories evaluate every saved coordinate at the same value.\n",
    )
    import json

    selection = {
        "bounded_sample_sha256": sha256_of(output / "bounded_samples.npz"),
        "seed": seed,
        "requested_rows": n_models,
        "bounded_input_rows": int(len(valid)),
        "rejected_fisher_bounds_or_weights": rejected_bounds_or_weights,
        "rejected_baryon_density": rejected_baryon,
        "rejected_analysis_box": rejected_analysis_box,
        "rejected_emul2_support": rejected_emul2_support,
        "support_cuts": cuts,
        "eligible_before_sigma8": int(len(values)),
        "rejected_camb_sigma8_window": window_discarded,
        "sigma8_window": window_label,
        "selected_archive_indices": archive_indices[selected].tolist(),
    }
    (destination / "focused_selection.json").write_text(
        json.dumps(selection, indent=2, sort_keys=True) + "\n"
    )
    return table
