"""Fisher derivatives, parameter covariances and emulator accuracy forecasts."""

from .common import _emulator_baryon_sample_mask


def compute_matter_emulator_fisher(
    model,  # initialized Cobaya model
    likelihood,  # initialized project likelihood
    center,  # sampled parameter dictionary; fixed inputs come from Cobaya
    precision,  # native precision, including zero masked rows
    params,  # parameter specifications of this same configuration
    output,  # directory for derivatives, priors and bounded samples
    steps=None,  # optional named absolute stencil steps (not relative steps)
    rows=None,  # optional unmasked data subset; requires the full covariance
    covariance=None,  # full covariance, only used when selecting data rows
    sample_power=18,  # base-two exponent controlling the sample count
    seeds=(137, 138),  # random seeds for the independent draws
    min_effective=200,  # minimum accepted effective sample count
    parameters=None,  # optional differentiated names
    select_vector=None,  # optional native mask/compression before derivatives
    derivative_provider=None,  # reader for supplied derivative columns
    amplitude_bias_cuts=None,  # optional joint cuts on amplitude and bias
    mpi_comm=None,  # MPI communicator for distributing derivative evaluations
    sample=True,  # integrate bounded contours after saving the full Fisher
    noise_reference=None,  # optional default-accuracy Fisher directory
    noise_fraction=0.95,  # fraction of baseline noise contribution prioritized
    noise_screen=False,  # save the shared fourth-difference/FoM noise diagnostics
    single_step=False,  # use only the fixed h stencil
    stencil_rows_provider=None,  # callable supplying predictions at the stencil points
):
    """Compute the reference model's local Fisher information and contours.

    Arguments:
      model, likelihood = initialized CAMB Cobaya model and its likelihood.
      center = sampled parameter dictionary; fixed inputs come from Cobaya.
      precision = native precision, including zero masked rows.
      params = parameter specifications of this same configuration.
      output = directory for derivatives, priors and bounded samples.
      steps = optional named absolute stencil steps (not relative steps).
      parameters = optional differentiated names. The complete sampled
        center still reaches Cobaya, including undifferentiated nuisances.
        Without this override, ordinary NLA excludes its exact TATT-only
        A2_1, A2_2 and BTA_1 coordinates: their independent priors factor out.
      select_vector = optional native mask/compression before derivatives.
      derivative_provider = optional callable(model, likelihood, center, steps)
        returning {name: (full derivative at h, full derivative at h/2)}.
        Supplied columns replace expensive finite differences for those names;
        the remaining parameters retain the common stencil and all priors.
      stencil_rows_provider = optional callable(model, likelihood, center, steps)
        returning {sampled name: boolean mask in the supplied precision order}
        for one-step stencils whose response is confined to known rows.
        Disjoint stencils can share the same model calls.
      amplitude_bias_cuts = optional {external prior name:
        (amplitude name, bias name, reference amplitude, reference bias, limit)}.
        Each explicitly declared hard prior is (amplitude/A0)*(bias/b0)^2
        <= limit. Its interior curvature is zero; the coupled boundary is
        retained in every bounded integral. Other external priors are refused.
      mpi_comm = optional communicator passed to the existing shared
        mpi_batching.run_owned_jobs. A complete h/h2 derivative column is
        one job; each rank owns a model, and rank zero assembles the result.
      sample = integrate bounded contours after saving the full Fisher.
      noise_reference = optional default-accuracy Fisher directory. Its
        measured noise contributions select the higher-accuracy columns.
        Only the explicit full audit then evaluates the remaining columns.
      noise_fraction = fraction of baseline noise contribution prioritized;
        omitted higher-accuracy contributions are unknown in the cheap test.
      single_step = use only the fixed h stencil. With a noise reference,
        measure only sensitive columns and report the estimated FoM shift.
      noise_screen = save the shared fourth-difference/FoM noise diagnostics;
        requires a resolved full Fisher matrix and the target cosmology pair.
      rows = optional unmasked data subset; requires the full covariance.
      covariance = full covariance, only used when selecting data rows.
      sample_power, seeds, min_effective = bounded integration controls.
    Returns:
      sample_matter_emulator_fisher's dictionary of weighted samples.
    Side effects:
      Evaluates the live reference model and restores its fiducial state.
      Saves Fisher information before sampling, permitting inexpensive retries.

    This is a centered forecast approximation. It does not fit the observed
    data score or move the fiducial to the nuisance-prior means. Consequently
    its bounded contours are not measured posterior credible regions.
    """
    from pathlib import Path
    import numpy as np
    from cosmolike_notebook_utils import fisher as cf

    from itertools import combinations
    from cosmolike_notebook_utils.mpi_batching import (
        bins_of_color,
        pair_coloring,
        run_owned_jobs,
    )

    rank = 0 if mpi_comm is None else mpi_comm.Get_rank()
    output = Path(output)
    if 0 == rank:
        output.mkdir(parents=True, exist_ok=True)
    cuts = {} if amplitude_bias_cuts is None else dict(amplitude_bias_cuts)
    external = getattr(
        model.prior,
        "external",
        {},
    )
    if set(external) != set(cuts):
        raise ValueError(
            "External priors require explicit matching amplitude-bias hard cuts; "
            "other external/correlated prior curvature is unsupported.",
        )
    sampled = list(model.parameterization.sampled_params())
    names = sampled if parameters is None else list(parameters)
    inactive_nla = []
    if parameters is None and 0 == getattr(
        likelihood,
        "IA_model",
        None,
    ):
        # These are the ordinary likelihoods' amplitude, redshift slope
        # and density-weighting names. IA.c and the IA_MODEL_TATT branches
        # in cosmo2D.c exclude their terms throughout NLA, not just at the
        # fiducial. Their independent prior integrals are constants. Keep
        # the full center supplied to Cobaya, but do not differentiate an
        # unused BTA at its common zero-valued hard boundary. TATT and an
        # explicit caller parameter list retain their existing behavior.
        inactive_nla = [
            name
            for name in sampled
            if name.endswith((
                "_A2_1",
                "_A2_2",
                "_BTA_1",
            ))
        ]
        names = [name for name in sampled if name not in inactive_nla]
    if not names or len(set(names)) != len(names) or set(names) - set(sampled):
        raise ValueError("Differentiated parameters must be unique sampled names.")
    center = {name: float(center[name]) for name in sampled}
    fixed_baryon_coordinates = {}
    for name in ("omegab", "H0"):
        if name in names or name not in params:
            continue
        spec = params[name]
        value = center.get(name, spec.get("value") if isinstance(spec, dict) else spec)
        if value is not None and not callable(value) and not isinstance(value, str):
            fixed_baryon_coordinates[f"fixed_{name}"] = float(value)
    if not _emulator_baryon_sample_mask(
        names,
        np.array([center[n] for n in names]),
        fixed_baryon_coordinates,
    ):
        raise ValueError("Fisher center must satisfy omegabh2 < 0.035.")
    (
        lower,
        upper,
        widths,
        absolute_steps,
    ) = (
        [],
        [],
        {},
        {},
    )
    steps = {} if steps is None else dict(steps)
    if set(steps) - set(names):
        raise ValueError("Fisher step overrides must name sampled parameters.")
    for name in names:
        specification = params[name]
        prior = specification["prior"]
        if not isinstance(prior, dict):
            raise ValueError(f"Prior for {name} must be an explicit mapping.")
        distribution = prior.get("dist", "uniform")
        if "uniform" == distribution:
            lo, hi = float(prior["min"]), float(prior["max"])
            scale = (hi - lo) / 10.0
        elif distribution in ("norm", "truncnorm"):
            scale = float(prior.get("scale", 1.0))
            widths[name] = scale
            if "truncnorm" == distribution:
                location = float(prior.get("loc", 0.0))
                lo = location + float(prior["a"]) * scale
                hi = location + float(prior["b"]) * scale
            else:
                lo, hi = -np.inf, np.inf
        else:
            raise ValueError(f"Fisher prior {distribution} for {name} is unsupported.")
        if not lo < center[name] < hi or not np.isfinite(scale) or 0.0 >= scale:
            raise ValueError(f"Fisher center for {name} must lie inside a proper prior.")
        lower.append(lo)
        upper.append(hi)
        # Proposal widths choose numerical steps, never prior curvature.
        # Comparing h and h/2 below tests this initial numerical choice.
        proposal = specification.get("proposal", scale)
        proposal = scale if proposal is None else float(proposal)
        step = float(steps.get(name, 0.1 * proposal))
        if single_step:
            # An explicit absolute step takes precedence. Otherwise use 2.5%
            # of the nonzero fiducial or 10% of its proposal width at zero.
            if name not in steps and 0.0 != center[name]:
                step = 0.025 * abs(center[name])
            # The five-point stencil needs room for two steps on both sides.
            step = min(step, 0.49 * min(center[name] - lo, hi - center[name]))
        elif name not in steps:
            step = min(
                step,
                0.2*(center[name]-lo),
                0.2*(hi-center[name]),
            )
        if not np.isfinite(step) or 0.0 >= step:
            raise ValueError(f"Fisher step for {name} must be finite and positive.")
        absolute_steps[name] = step

    cut_parameters, cut_scales = [], []
    for label, specification in cuts.items():
        if 5 != len(specification):
            raise ValueError(f"Hard cut {label} needs two names and three scales.")
        (
            amplitude,
            bias,
            amplitude0,
            bias0,
            limit,
        ) = specification
        if amplitude not in names or bias not in names:
            raise ValueError(f"Hard cut {label} must use differentiated parameters.")
        scales = np.array([
            amplitude0,
            bias0,
            limit,
        ], dtype=float)
        if not np.all(np.isfinite(scales)) or np.any(0. >= scales):
            raise ValueError(f"Hard cut {label} needs finite positive scales.")
        if (center[amplitude]/amplitude0)*(center[bias]/bias0)**2 >= limit:
            raise ValueError(f"Fisher center must be strictly inside hard cut {label}.")
        cut_parameters.append([amplitude, bias])
        cut_scales.append(scales)

    precision = np.asarray(precision, dtype=float)
    if 2 != precision.ndim or precision.shape[0] != precision.shape[1]:
        raise ValueError("Native precision must be square.")
    cf.symmetric_matrix(precision, name="Native precision")
    if np.any(0.0 > np.diag(precision)):
        raise ValueError("Native precision has negative diagonal entries.")
    active = np.flatnonzero(0.0 < np.diag(precision))
    if rows is None:
        selected = active
        metric = precision[np.ix_(selected, selected)]
        arguments = {"precision": metric}
    else:
        selected = np.asarray(rows)
        if (1 != selected.ndim or selected.dtype.kind not in "iu"
                or len(np.unique(selected)) != len(selected)
                or not np.all(np.isin(selected, active))):
            raise ValueError("Fisher rows must be unique unmasked integer indices.")
        if covariance is None or np.shape(covariance) != precision.shape:
            raise ValueError("A data subset requires the full matching covariance.")
        # Selecting the full precision would condition on omitted data.
        # A marginal observable subset instead uses this covariance block.
        metric = np.asarray(covariance)[np.ix_(selected, selected)]
        arguments = {"covariance": metric}
    cf.symmetric_matrix(
        metric,
        name="Fisher data metric",
        positive=True,
    )

    evaluations = 0

    def predict(point):
        nonlocal evaluations
        evaluations += 1
        # Only theory may reuse identical inputs. The likelihood owns native
        # state and last_datavector, so it must execute on every cache miss.
        manage_cache = hasattr(likelihood, "set_cache_size") and hasattr(
            likelihood,
            "_states",
        )
        if manage_cache:
            previous_size = likelihood._states.maxlen
            likelihood.set_cache_size(0)
        try:
            result = model.logposterior(params_values=point, cached=manage_cache)
        finally:
            if manage_cache:
                likelihood.set_cache_size(previous_size)
        if not np.isfinite(result.loglike):
            raise ValueError("Fisher reference likelihood is nonfinite.")
        if hasattr(likelihood, "last_datavector"):
            vector = np.array(
                likelihood.last_datavector,
                dtype=float,
                copy=True,
            )
        else:
            inputs = model.parameterization.to_input(
                sampled_params_values=model.parameterization.check_sampled(point),
            )
            vector = np.array(
                likelihood.get_datavector(**inputs),
                dtype=float,
                copy=True,
            )
        if 1 != vector.ndim or not np.all(np.isfinite(vector)):
            raise ValueError("Fisher prediction has wrong shape or nonfinite entries.")
        if not np.isclose(
            likelihood.compute_logp(datavector=vector),
            result.loglike,
            rtol=1.e-12,
            atol=1.e-8,
        ):
            raise ValueError("Fisher saved prediction does not reproduce its likelihood.")
        if select_vector is not None:
            vector = np.asarray(select_vector(vector))
        if vector.shape != (len(precision),) or not np.all(np.isfinite(vector)):
            raise ValueError("Selected Fisher prediction does not match its precision.")
        return vector[selected]

    # The existing cache reuses identical shared stencil points only within
    # this fixed model. It never treats nearby cosmologies as the same point.
    reference = predict(center)
    if hasattr(likelihood, "last_datavector"):
        center_loglike = float(
            likelihood.compute_logp(datavector=likelihood.last_datavector),
        )
    else:
        evaluations += 1
        center_loglike = float(
            model.logposterior(params_values=center, cached=False).loglike,
        )
    if 0 == rank:
        (output / "fiducial_likelihood.txt").write_text(
            f"CAMB Fisher reference: logL={center_loglike:.17g}; -2logL={-2*center_loglike:.17g}\n"
            "This is the declared Fisher fiducial and theory; consult numerical_settings.txt for the runner's choices.\n"
            "It need not have zero residual against a synthetic vector made with another prescription.\n",
        )
    # Subtract one fixed vector before differencing. An inactive parameter
    # then gives exactly zero at every stencil point, rather than a tiny
    # artificial slope from adding rounded multiples of the same vector.
    cache = cf.ExactMeanCache(lambda point: predict(point) - reference)
    bounds = dict(zip(names, zip(lower, upper)))
    try:
        supplied = {} if derivative_provider is None else derivative_provider(
            model=model,
            likelihood=likelihood,
            center=dict(center),
            steps=dict(absolute_steps),
        )
        if set(supplied) - set(names):
            raise ValueError(
                "Supplied derivative columns must name differentiated parameters.",
            )
        columns = {}
        stencil_columns = {}
        for name, pair in supplied.items():
            if 2 != len(pair):
                raise ValueError(
                    f"Supplied derivative {name} needs its h and h/2 entries.",
                )
            selected_pair = []
            for vector in pair[:1] if single_step else pair:
                vector = np.asarray(vector, dtype=float)
                if select_vector is not None:
                    vector = np.asarray(select_vector(vector))
                if vector.shape != (len(precision),) or not np.all(np.isfinite(vector)):
                    raise ValueError(
                        f"Supplied derivative {name} does not match the data metric.",
                    )
                selected_pair.append(vector[selected])
            columns[name] = selected_pair
        remaining = [name for name in names if name not in columns]
        row_support = {}
        if single_step and stencil_rows_provider is not None:
            for name, mask in stencil_rows_provider(
                model=model,
                likelihood=likelihood,
                center=dict(center),
                steps={name: absolute_steps[name] for name in remaining},
            ).items():
                mask = np.asarray(mask)
                if (
                    name not in remaining or mask.shape != (len(precision),)
                        or "b" != mask.dtype.kind
                ):
                    raise ValueError(
                        f"Stencil row mask for {name} must match the data metric.",
                    )
                row_support[name] = mask[selected]
        # The archive stores ascending offsets; five_point expects descending ones.
        five_point_rows = [int(offset) + 2 for offset in cf.FIVE_POINT_OFFSETS]

        def evaluate_column(job):
            """Evaluate stencils for one parameter or a group with disjoint rows.

            Return an error as data so every rank reaches the shared gather;
            the caller then refuses the entire Fisher matrix on all ranks.
            """
            try:
                if single_step:
                    members = (job,) if isinstance(job, str) else job
                    stencil = []
                    for multiple in (
                        -2,
                        -1,
                        0,
                        1,
                        2,
                    ):
                        point = dict(center)
                        for name in members:
                            point[name] += multiple * absolute_steps[name]
                            lo, hi = bounds[name]
                            if not lo < point[name] < hi:
                                raise ValueError(f"Stencil for {name} leaves its prior.")
                        stencil.append(cache(point))
                    values = np.asarray(stencil)
                    result = {}
                    for name in members:
                        column = values if 1 == len(members) else np.where(
                            row_support[name],
                            values,
                            0.,
                        )
                        derivative = cf.five_point(
                            column[five_point_rows],
                            absolute_steps[name],
                        )
                        result[name] = (
                            derivative,
                            None,
                            [column],
                        )
                    return None, result
                name = job
                (
                    _,
                    _,
                    coarse_column,
                    fine_column,
                ) = cf.differentiate(
                    predict=cache,
                    parameters=center,
                    steps={name: absolute_steps[name]},
                    bounds=bounds,
                )
                # These points are already in ExactMeanCache. Reading them
                # retains the fourth difference without another model call.
                stencils = []
                for divisor in (1., 2.):
                    values = []
                    for multiple in (
                        -2.,
                        -1.,
                        0.,
                        1.,
                        2.,
                    ):
                        point = dict(center)
                        if 0. != multiple:
                            point[name] += multiple * (absolute_steps[name]/divisor)
                        values.append(cache(point))
                    stencils.append(np.asarray(values))
                return None, {name: (
                    coarse_column[:, 0],
                    fine_column[:, 0],
                    stencils,
                )}
            except Exception as error:
                return f"{job}: {type(error).__name__}: {error}", {}

        # The full baseline supplies both marginalization and ranking.
        # The one-step screen measures only the selected higher-accuracy
        # columns. The explicit full audit then measures the remaining ones.
        baseline = None
        selected_names = []
        if noise_reference is not None:
            baseline = np.load(Path(noise_reference)/"fisher.npz")
            baseline_noise = matter_emulator_fisher_noise(
                baseline,
                single_step=single_step,
            )
            if not 0. < noise_fraction <= 1.:
                raise ValueError("noise_fraction must lie in (0,1].")
            # Each FoM target (_fom_targets) ranks the columns by its own
            # noise terms and keeps the smallest set holding noise_fraction
            # of its total; the screen measures the union of these sets.
            available = [names.index(name) for name in remaining]
            for target in baseline_noise["targets"].values():
                importance = target["h"]["terms"]
                if not single_step:
                    importance = np.maximum(importance, target["half_h"]["terms"])
                order = sorted(
                    available,
                    key=lambda index: importance[index],
                    reverse=True,
                )
                total = sum(importance[index] for index in order)
                accumulated = 0.
                chosen = []
                for index in order:
                    chosen.append(names[index])
                    accumulated += importance[index]
                    if 0. < total and accumulated >= noise_fraction*total:
                        break
                    if 0. == total and len(chosen) >= min(2, len(order)):
                        break
                # Always inspect the target coordinates, even when a baseline
                # fourth difference happens to cancel exactly for either one.
                chosen += list(target["pair"])
                for name in chosen:
                    if name in remaining and name not in selected_names:
                        selected_names.append(name)
        groups = [remaining] if baseline is None else [selected_names]
        if baseline is not None and not single_step:
            groups.append([name for name in remaining if name not in selected_names])
        for group_index, group in enumerate(groups):
            jobs = group
            candidates = [name for name in group if name in row_support]
            if 1 < len(candidates):
                # A spectrum changed by both parameters forbids combining
                # their displacements in the same exact numerical stencil.
                pairs = [
                    (i, j)
                    for i, j in combinations(range(len(candidates)), 2)
                    if np.any(row_support[candidates[i]] & row_support[candidates[j]])
                ]
                colors = pair_coloring(nbins=len(candidates), pairs=pairs)
                jobs = [name for name in group if name not in row_support]
                jobs += [
                    tuple(candidates[i] for i in bins_of_color(color=colors, c=color))
                    for color in range(max(colors) + 1)
                ]
            if single_step and baseline is not None and mpi_comm is not None:
                # Give the two target cosmology stencils to different ranks.
                pair = baseline_noise["pair"]
                jobs = sorted(
                    jobs,
                    key=lambda job: pair.index(job) if job in pair else len(pair),
                )
            results = {}
            if jobs:
                if mpi_comm is None:
                    for job in jobs:
                        results[job] = evaluate_column(job)
                else:
                    results, _ = run_owned_jobs(
                        comm=mpi_comm,
                        jobs=jobs,
                        evaluate=evaluate_column,
                    )
            derivative_error = None
            if 0 == rank:
                try:
                    for job in jobs:
                        error, job_columns = results[job]
                        if error is not None:
                            raise ValueError(error)
                        for name, (
                            coarse_column,
                            fine_column,
                            stencils,
                        ) in job_columns.items():
                            columns[name] = (
                                [coarse_column]
                                    if single_step else [coarse_column, fine_column]
                            )
                            stencil_columns[name] = stencils
                    if baseline is not None and 0 == group_index:
                        partial = dict(baseline)
                        partial.update(
                            stencil_names=np.asarray(selected_names),
                            stencils_h=np.asarray(
                                [
                                    stencil_columns[n][0]
                                    for n in selected_names
                                ],
                            ),
                            analytic_names=np.asarray(list(supplied)),
                            steps=np.asarray([absolute_steps[n] for n in names]),
                        )
                        if not single_step:
                            partial["stencils_half_h"] = np.asarray(
                                [stencil_columns[n][1] for n in selected_names],
                            )
                        screen = matter_emulator_fisher_noise(
                            partial,
                            reference=baseline,
                            complete=False,
                            single_step=single_step,
                        )
                        # Compare the SAME columns at both accuracies. The
                        # default setting also contains numerical noise;
                        # its own inflation must divide the refined one.
                        baseline_partial = dict(partial)
                        positions = [
                            baseline["stencil_names"].tolist().index(n)
                            for n in selected_names
                        ]
                        suffixes = ("h",) if single_step else ("h", "half_h")
                        for suffix in suffixes:
                            key = f"stencils_{suffix}"
                            baseline_partial[key] = baseline[key][positions]
                        default_screen = matter_emulator_fisher_noise(
                            baseline_partial,
                            reference=baseline,
                            complete=False,
                            single_step=single_step,
                        )
                        ratios = []
                        for suffix in suffixes:
                            ratios.append(
                                f"{suffix}: predicted refined/default FoM ratio="
                                f"{screen[suffix]['ratio']/default_screen[suffix]['ratio']:.17g}; "
                                f"first-order delta log FoM="
                                f"{screen[suffix]['dlnFoM']-default_screen[suffix]['dlnFoM']:.17g}\n",
                            )
                            for label, target in screen["targets"].items():
                                default_target = default_screen["targets"][label]
                                ratios.append(
                                    f"{suffix}: target {label} {target['pair']}: predicted "
                                    "refined/default FoM ratio="
                                    f"{target[suffix]['ratio']/default_target[suffix]['ratio']:.17g}\n",
                                )
                            score = screen[suffix]
                            np.savetxt(
                                output/f"selected_noise_{suffix}.txt",
                                np.c_[np.arange(len(names)), score["sigma"], score["a"], score["terms"]],
                                header="index sigma_evaluation false_information twice_dlnFoM; names="+",".join(
                                    names,
                                ),
                            )
                        omitted = screen["unmeasured"]
                        (output/"selected_noise_definition.txt").write_text(
                            "Default full Fisher weights; refined selected stencils.\n"
                            "Measured: "+", ".join(selected_names)+"\n"
                            + ("Omitted: " if single_step else "Not yet measured: ")
                                +", ".join(omitted)+"\n"
                            "Zeros for unmeasured columns omit unknown contributions.\n"
                            + "".join(ratios)
                            + "These ratios use the same default full Fisher and selected columns.\n"
                            "Omitted noise is not bounded.\n",
                        )
                        if single_step:
                            np.savez_compressed(
                                output/"selected_stencils.npz",
                                stencil_names=partial["stencil_names"],
                                stencils_h=partial["stencils_h"],
                            )
                            np.savetxt(
                                output/"estimated_fom_shift.txt",
                                [screen["h"]["ratio"]/default_screen["h"]["ratio"] - 1.],
                                header="estimated fractional FoM shift from selected columns",
                            )
                            # one line per FoM target: label, pair, shift
                            lines = (
                                [f"# {screen['target_note']}\n"]
                                    if screen["target_note"] else []
                            )
                            lines.append("# target pair estimated_fractional_FoM_shift\n")
                            for label, target in screen["targets"].items():
                                default_target = default_screen["targets"][label]
                                shift = (
                                    target["h"]["ratio"]/default_target["h"]["ratio"] - 1.
                                )
                                lines.append(
                                    f"{label} {','.join(target['pair'])} {shift:.17g}\n",
                                )
                            (output/"estimated_fom_shift_targets.txt").write_text(
                                "".join(lines),
                            )
                except Exception as error:
                    derivative_error = f"{type(error).__name__}: {error}"
            if mpi_comm is not None:
                derivative_error = mpi_comm.bcast(derivative_error, root=0)
            if derivative_error is not None:
                raise ValueError(derivative_error)
    finally:
        predict(center)

    counts = [evaluations] if mpi_comm is None else mpi_comm.gather(evaluations, root=0)
    if 0 == rank:
        (output / "evaluation_counts.txt").write_text(
            f"Model evaluations per rank: {counts}; total={sum(counts)}.\n",
        )
    if single_step and noise_reference is not None:
        return None

    # Only the writer assembles and samples the Fisher matrix. Other ranks
    # receive its success or failure before continuing the comparison.
    result = None
    assembly_error = None
    if 0 == rank:
        try:
            coarse = np.column_stack([columns[name][0] for name in names])
            first = cf.fisher_matrix(
                derivatives=coarse,
                names=names,
                priors=widths,
                **arguments,
            )
            zero = np.all(0.0 == coarse, axis=0)
            if single_step:
                derivatives = {"derivatives": coarse, "fisher": first}
            else:
                fine = np.column_stack([columns[name][1] for name in names])
                second = cf.fisher_matrix(
                    derivatives=fine,
                    names=names,
                    priors=widths,
                    **arguments,
                )
                zero &= np.all(0.0 == fine, axis=0)
                derivatives = dict(
                    derivatives_coarse=coarse,
                    derivatives_fine=fine,
                    fisher_coarse=first,
                    fisher_fine=second,
                    stencils_half_h=np.asarray([
                        stencil_columns[n][1]
                        for n in remaining
                    ]),
                )
            np.savez_compressed(
                file=output / "fisher.npz",
                names=names,
                center=[center[name] for name in names],
                lower=lower,
                upper=upper,
                gaussian_width=[widths.get(name, np.nan) for name in names],
                steps=[absolute_steps[name] for name in names],
                rows=selected,
                reference=reference,
                metric=metric,
                metric_is_covariance=rows is not None,
                stencil_names=remaining,
                stencils_h=np.asarray([stencil_columns[n][0] for n in remaining]),
                analytic_names=list(supplied),
                zero_response=zero,
                amplitude_bias_cut_names=list(cuts),
                amplitude_bias_cut_parameters=np.asarray(
                    cut_parameters,
                    dtype=str,
                ).reshape(-1, 2),
                amplitude_bias_cut_scales=np.asarray(cut_scales, dtype=float).reshape(
                    -1,
                    3,
                ),
                **fixed_baryon_coordinates,
                **derivatives,
            )
            (output / "definition.txt").write_text(
                "Centered local CAMB Fisher diagnostic, not a fitted posterior.\n"
                "Differentiated parameters: " + ", ".join(names) + "\n"
                "Fixed in this Fisher calculation: " + ", ".join(
                    n
                    for n in sampled
                    if n not in names
                ) + "\n"
                "Exact NLA-independent prior factors omitted: "
                    + ", ".join(inactive_nla) + "\n"
                "Independent Gaussian prior curvature and all selected hard bounds "
                "retained. Data/prior linear scores not fitted.\n"
                "Explicit amplitude-bias hard cuts retained: " + ", ".join(cuts) + "\n"
                "Supplied derivative columns: " + ", ".join(supplied) + "\n"
                "Fixed data covariance; no covariance derivatives.\n"
                "Exactly zero local response: "
                    + ", ".join(np.asarray(names)[zero]) + "\n"
                "A zero response can hide nonlinear dependence, such as an IA slope "
                "at zero amplitude. These parameters remain in the bounded integral.\n",
            )
            if noise_screen or noise_reference is not None:
                record = np.load(output/"fisher.npz")
                baseline = None if noise_reference is None else np.load(
                    Path(noise_reference)/"fisher.npz",
                )
                suffixes = ("h",) if single_step else ("h", "half_h")
                screen = matter_emulator_fisher_noise(
                    record,
                    reference=baseline,
                    single_step=single_step,
                )
                for suffix in suffixes:
                    score = screen[suffix]
                    np.savetxt(
                        output/f"noise_{suffix}.txt",
                        np.c_[np.arange(len(names)), score["sigma"], score["a"],
                                     score["R2"], score["sigma2"], score["terms"]],
                        header="index sigma_evaluation false_information R2 parameter_variance twice_dlnFoM; names="+",".join(
                            names,
                        ),
                    )
                (output/"noise_definition.txt").write_text(
                    f"pair={screen['pair']}; full default Fisher with nuisance priors.\n"
                    + "".join(
                        f"{suffix}: dlnFoM={screen[suffix]['dlnFoM']:.17g}; "
                        f"ratio={screen[suffix]['ratio']:.17g}\n"
                        for suffix in suffixes
                    )
                    + "".join(
                        f"{suffix}: target {label} {target['pair']}: "
                        f"dlnFoM={target[suffix]['dlnFoM']:.17g}; "
                        f"ratio={target[suffix]['ratio']:.17g}\n"
                        for label, target in screen["targets"].items()
                        for suffix in suffixes
                    )
                    + (screen["target_note"] + "\n" if screen["target_note"] else "")
                    + "Analytic columns: "+(", ".join(screen["analytic"]) or "none")+"\n"
                    "Smooth curvature and correlated errors can invalidate the noise interpretation.\n",
                )
            if sample:
                result = sample_matter_emulator_fisher(
                    output=output,
                    sample_power=sample_power,
                    seeds=seeds,
                    min_effective=min_effective,
                )

        except Exception as error:
            assembly_error = f"{type(error).__name__}: {error}"
    if mpi_comm is not None:
        assembly_error = mpi_comm.bcast(assembly_error, root=0)
    if assembly_error is not None:
        raise ValueError(assembly_error)
    return result


# Dark-energy coordinates of a CPL Fisher matrix and their values in
# LCDM: w (CAMB's name) and w0 are today's equation of state, wa its
# slope, and w0pwa = w0 + wa.
_DARK_ENERGY_LCDM = {
    "w0": -1.,
    "w": -1.,
    "wa": 0.,
    "w0pwa": -1.,
}


def _fom_targets(
    names,  # parameter names of the Fisher matrix
    center,  # fiducial values in the same order
):
    """List the FoM target pairs one Fisher matrix can report.

    A CPL Fisher matrix gives three targets without another model call:
      - "w0_wa": the dark-energy pair (w0, wa), or (w, w0pwa); the map
        between the two pairs has determinant one, so both have the
        same FoM;
      - "As_Om_w0wa": (10^9 A_s, Omega_m) with w0 and wa marginalized;
      - "As_Om_lcdm": (10^9 A_s, Omega_m) with w0 and wa fixed. Fixing
        a parameter of a Gaussian forecast removes its row and column
        from F before the inverse, so this target uses the same Fisher
        matrix without the dark-energy rows and columns.
    The third target is LCDM only when the fiducial is w0 = -1, wa = 0.
    With another fiducial it is left out, and a separate LCDM run
    (w0 = -1 and wa = 0 fixed) is needed. A Fisher matrix without the
    dark-energy pair gives the single target "As_Om".

    Arguments:
      names = parameter names of the Fisher matrix.
      center = fiducial values in the same order.
    Returns:
      (targets, note): targets is a list of (label, pair, kept), with
      kept the indices of the rows and columns that stay in F; note
      says why the LCDM target is missing, else "".
    Raises:
      ValueError when neither the dark-energy pair nor (As_1e9, omegam)
      is a Fisher parameter.
    """
    names = list(names)
    every = list(range(len(names)))
    dark_pair = None
    for candidate in (
        ("w0", "wa"),
        ("w", "wa"),
        ("w", "w0pwa"),
    ):
        if candidate[0] in names and candidate[1] in names:
            dark_pair = candidate
            break
    amplitude_pair = (
        ("As_1e9", "omegam") if "As_1e9" in names and "omegam" in names else None
    )
    if dark_pair is None and amplitude_pair is None:
        raise ValueError(
            "FoM screen needs sampled dark-energy coordinates or As_1e9 and omegam.",
        )
    if dark_pair is None:
        return [(
            "As_Om",
            amplitude_pair,
            every,
        )], ""
    targets = [(
        "w0_wa",
        dark_pair,
        every,
    )]
    if amplitude_pair is None:
        return (
            targets, "No (As_1e9, omegam) targets: one of them is not a Fisher parameter."
        )
    targets.append((
        "As_Om_w0wa",
        amplitude_pair,
        every,
    ))
    fiducial = {name: float(value) for name, value in zip(names, center)}
    dark = [name for name in names if name in _DARK_ENERGY_LCDM]
    off = {
        name: fiducial[name]
        for name in dark
        if fiducial[name] != _DARK_ENERGY_LCDM[name]
    }
    if off:
        return targets, (f"No As_Om_lcdm target: the fiducial {off} is not w0 = -1, wa = 0; "
                         "run the LCDM configuration separately.")
    kept = [index for index, name in enumerate(names) if name not in dark]
    targets.append((
        "As_Om_lcdm",
        amplitude_pair,
        kept,
    ))
    return targets, ""


def _fom_screen_stages(
    single_step,  # True for the cheap test
    confirmation,  # True when fisher_confirmation_settings is supplied
    ladder,  # the list of ladder rungs, or None
):
    """List the settings of the Fisher FoM screen and their printed names.

    The cheap test (single_step) runs Default, Higher, Highest and
    Highest+1 (default_accuracy, refined_accuracy, confirmation_accuracy,
    top_accuracy). The explicit full audit runs Default and Higher, plus
    Highest when confirmation settings are supplied. A ladder replaces
    every setting after Default by its rungs (rung_1, rung_2, ...).

    Each stage takes its own copy of the settings. All derivatives set the
    gg and gs non-Limber early-exit tolerances to zero for the entire stencil.

    Arguments:
      single_step = True for the cheap test.
      confirmation = True when fisher_confirmation_settings is supplied.
      ladder = the list of ladder rungs, or None.
    Returns:
      (stage folder names in run order, {stage: printed name}).
    """
    labels = {
        "default_accuracy": "Default",
        "refined_accuracy": "Higher",
        "confirmation_accuracy": "Highest",
        "top_accuracy": "Highest+1",
    }
    stages = ["default_accuracy"]
    if ladder is not None:
        stages += [f"rung_{k}" for k in range(1, len(ladder) + 1)]
        labels.update({f"rung_{k}": f"Rung {k}" for k in range(1, len(ladder) + 1)})
        return stages, labels
    stages.append("refined_accuracy")
    if single_step or confirmation:
        stages.append("confirmation_accuracy")
    if single_step:
        stages.append("top_accuracy")
    return stages, labels


def _mcmc_as_run_skip_note(likelihood):
    """Say why MCMC (as run) would repeat Default for a likelihood, else None.

    The non-Limber early exit acts only on the real-space projections
    w(theta), gamma_t and the cluster blocks. A Fourier-space likelihood
    (band centers band_ells or a spectrum count ncl, the test the
    setting-sequence harness uses to tell the spaces apart) and a
    likelihood of cosmic shear alone (probe "xi") never reach it, so
    their MCMC (as run) Fisher matrix is the Default one.

    Arguments:
      likelihood = the built likelihood of the benchmark.
    Returns:
      the note fom_accuracy.tsv prints, or None when the stage must run.
    """
    if hasattr(likelihood, "band_ells") or hasattr(likelihood, "ncl"):
        return ("Fourier-space C_l: the non-Limber early exit never acts, so MCMC "
                "(as run) is the Default calculation, not recomputed.")
    if "xi" == getattr(
        likelihood,
        "probe",
        None,
    ):
        return ("Cosmic shear only: the non-Limber early exit never acts, so MCMC "
                "(as run) is the Default calculation, not recomputed.")
    return None


def _fom_full_ratios(
    numerator,  # figure of merit in the ratio numerator
    denominator,  # figure of merit in the ratio denominator
):
    """Return exact FoM ratios of two full Fisher matrices, per target.

    Both folders hold a complete one-step fisher.npz with the same
    parameters and fiducial. Each target of _fom_targets is evaluated on
    both matrices without any noise model: FoM = 1/sqrt(det C_pair) of
    the matrix restricted to the target's kept rows and columns.

    Arguments:
      numerator, denominator = the two Fisher folders.
    Returns:
      {label: FoM(numerator) / FoM(denominator)}.
    Raises:
      ValueError when the parameter names or fiducials differ.
    """
    from pathlib import Path
    import numpy as np
    from cosmolike_notebook_utils import fisher as cf

    top, bottom = (
        np.load(Path(folder) / "fisher.npz")
        for folder in (numerator, denominator)
    )
    names = bottom["names"].tolist()
    if top["names"].tolist() != names or not np.array_equal(
        top["center"],
        bottom["center"],
    ):
        raise ValueError("Exact FoM ratios need the same parameters and fiducial.")
    ratios = {}
    for (
        label,
        pair,
        kept,
    ) in _fom_targets(names, bottom["center"])[0]:
        sub = np.ix_(kept, kept)
        kept_names = [names[index] for index in kept]
        ratios[label] = (cf.figure_of_merit(
            top["fisher"][sub],
            names=kept_names,
            pair=pair,
        )
                         / cf.figure_of_merit(
                             bottom["fisher"][sub],
                             names=kept_names,
                             pair=pair,
                         ))
    return ratios


def _top_accuracy_controls(
    options,  # the likelihood options of Highest
    camb_args,  # the CAMB extra_args of Highest
):
    """Return the controls of Highest+1 from those of Highest.

    CosmoLike accuracyboost reaches at least 4 and integration_accuracy
    rises by one level in magnitude, to at least 3. CAMB AccuracyBoost
    reaches at least 4 and k_per_logint at least 100. Larger CAMB boosts
    and grid counts stay. 3PCF's global sampling and
    integration boosts are multiplied by 4/3, as Highest multiplied
    Higher's by 3/2. The non-Limber radial boost is not changed.

    Arguments:
      options = the likelihood options of Highest.
      camb_args = the CAMB extra_args of Highest.
    Returns:
      (likelihood controls, CAMB controls) to update Highest with.
    """
    native = {
        "accuracyboost": max(float(options["accuracyboost"]), 4.),
        "integration_accuracy": max(abs(int(options["integration_accuracy"])) + 1, 3),
    }
    if "threepcf_accuracy" in options:
        controls = dict(options["threepcf_accuracy"] or {})
        for key in ("accuracy_boost", "integration_accuracy_boost"):
            controls[key] = 4./3.*float(controls.get(key, 1.))
        native["threepcf_accuracy"] = controls
    camb = {
        "AccuracyBoost": max(float(camb_args.get("AccuracyBoost", 1.)), 4.),
        "k_per_logint": max(int(camb_args.get("k_per_logint", 0)), 100),
    }
    return native, camb


def _read_fom_target_shifts(directory):
    """Read one setting's estimated_fom_shift_targets.txt.

    Arguments:
      directory = the setting's Fisher folder.
    Returns:
      {"targets": {label: (pair text, estimated fractional FoM shift)},
       "note": why a target is missing, or ""}.
    """
    from pathlib import Path

    targets, note = {}, ""
    for line in (Path(directory)
        / "estimated_fom_shift_targets.txt").read_text().splitlines():
        if line.startswith("# target "):
            continue
        if line.startswith("#"):
            note = line[1:].strip()
            continue
        (
            label,
            pair,
            value,
        ) = line.split()
        targets[label] = (pair, float(value))
    return {"targets": targets, "note": note}


def _fom_accuracy_table(
    stage_rows,  # list of (stage, controls, shifts, settings file)
    stage_labels,  # {stage: printed name of the setting}
    tolerance,  # relative FoM tolerance
    mcmc=None,  # None, or the "MCMC
    physics=None,  # physical CAMB prescription shared by all accuracy rungs
):
    """Build fom_accuracy.tsv of the cheap test and its verdict.

    Every target has one block of rows, one row per setting. A row holds
    the estimated FoM over the ordinary setting's own estimate and the
    fractional change from the previous setting. The last row of a block
    carries the target's verdict: passed when every ratio of the block
    is finite and positive and the last change is below the tolerance.

    Arguments:
      stage_rows = list of (stage, controls, shifts, settings file);
        controls are the five numerical controls of the table, shifts
        is None for the ordinary setting, else _read_fom_target_shifts.
      stage_labels = {stage: printed name of the setting}.
      tolerance = relative FoM tolerance.
      mcmc = None, or the "MCMC (as run)" row: {"ratios": {label: exact
        FoM_full(MCMC as run)/FoM_full(Default)} or None when it was not
        computed, "note": why not, "settings": its settings file}. It
        opens every block with verdict "-" and takes no part in the
        changes or the verdict.
    Returns:
      (table text, 1 when any target failed else 0).
    Side effects:
      prints one verdict line per target.
    """
    import numpy as np

    measured = [row[2] for row in stage_rows if row[2] is not None]
    if not measured:
        raise ValueError("No accuracy setting measured an FoM shift.")
    first = measured[0]
    lines = [
        "# Same selected stencil columns and full ordinary Fisher at every setting.",
        "# Unmeasured higher-accuracy contributions are unknown.",
        "# One block per FoM target; the verdict compares the last two settings "
        f"(relative tolerance {tolerance}).",
    ]
    if physics is not None:
        lines.insert(0, f"# physics={physics}")
    if first["note"]:
        lines.append("# " + first["note"])
    if mcmc is not None:
        lines.append(
            "# MCMC (as run): full Fisher with the benchmark's non-Limber "
            "early exit (the tolerances of the example it mirrors); "
            "its ratio is the exact FoM_full(MCMC as run)/FoM_full(Default), "
            "not an estimate, and has no verdict.",
        )
        if mcmc["note"]:
            lines.append("# " + mcmc["note"])
    lines.append(
        "\t".join(
            (
                "target",
                "pair",
                "setting",
                "stage",
                "likelihood_accuracyboost",
                "integration_accuracy",
                "nonlimber_accuracyboost",
                "CAMB_AccuracyBoost",
                "k_per_logint",
                "estimated_FoM_over_ordinary",
                "estimated_fractional_change_from_previous",
                "verdict",
                "numerical_settings_file",
            ),
        ),
    )
    failed = 0
    for label, (pair, _) in first["targets"].items():
        previous, valid = 1., True
        if mcmc is not None:
            # computed: the exact ratio; not computed: the Default calculation
            exact = 1. if mcmc["ratios"] is None else mcmc["ratios"].get(label, np.nan)
            controls = stage_rows[0][1]
            lines.append(
                "\t".join(
                    map(
                        str,
                        (
                            label,
                            pair,
                            "MCMC (as run)",
                            "mcmc_as_run",
                            *controls,
                            f"{exact:.17g}",
                            "-",
                            "-",
                            mcmc["settings"] if mcmc["settings"] is not None else "-",
                        ),
                    ),
                ),
            )
            # the first higher setting's estimate turns the exact ratio
            # into MCMC (as run) over that setting
            step = next((row for row in stage_rows if row[2] is not None), None)
            estimate = (
                1. + step[2]["targets"][label][1] if label
                    in step[2]["targets"] else np.nan
            )
            print(
                f"MCMC (as run), target {label} ({pair}): exact FoM_full(MCMC as run)/"
                f"FoM_full(Default) = {exact:.6g}; over "
                f"{stage_labels.get(step[0], step[0])} (estimated) {exact/estimate:.6g}.",
                flush=True,
            )
        for index, (
            stage,
            controls,
            shifts,
            settings_file,
        ) in enumerate(stage_rows):
            ratio = 1.
            if shifts is not None:
                ratio = (
                    1. + shifts["targets"][label][1] if label
                        in shifts["targets"] else np.nan
                )
            valid &= bool(np.isfinite(ratio) and 0. < ratio)
            change = ratio / previous - 1. if 0. < previous else np.nan
            verdict = "-"
            if index == len(stage_rows) - 1:
                passed = valid and bool(np.isfinite(change)) and abs(change) < tolerance
                verdict = "passed" if passed else "failed"
                failed |= int(not passed)
                before = stage_labels.get(
                    stage_rows[index - 1][0],
                    stage_rows[index - 1][0],
                )
                print(
                    f"Estimated FoM shift from {before} to {stage_labels.get(stage, stage)}, "
                    f"target {label} ({pair}), selected columns: {100*change:+.6g}%; "
                    f"tolerance={tolerance:.2%}; {verdict}.",
                    flush=True,
                )
            lines.append(
                "\t".join(
                    map(
                        str,
                        (
                            label,
                            pair,
                            stage_labels.get(stage, stage),
                            stage,
                            *controls,
                            f"{ratio:.17g}",
                            f"{change:.17g}",
                            verdict,
                            settings_file,
                        ),
                    ),
                ),
            )
            previous = ratio
    if first["note"]:
        print(first["note"], flush=True)
    if mcmc is not None and mcmc["note"]:
        print(mcmc["note"], flush=True)
    return "\n".join(lines) + "\n", failed


def matter_emulator_fisher_noise(
    record,  # measured Fisher and stencil results
    reference=None,  # baseline Fisher results
    complete=True,  # also evaluate the full noise diagnostics
    single_step=False,  # use one finite-difference spacing
):
    """Score saved stencils using one full, default-accuracy Fisher matrix.

    record and reference are mappings returned by numpy.load(fisher.npz).
    No physical model is evaluated. reference fixes the marginalization
    and prior curvature while candidate stencils measure their own noise.
    Returned arrays use the reference parameter order. Analytic columns
    are marked separately; their zeros are not measured numerical noise.

    For CPL sampled as (w, w0pwa=w+wa), the pair transformation to (w,wa)
    has determinant one. Its ellipse area and noise weights are therefore
    exactly those of (w,w0pwa), with all other parameters marginalized.

    "pair" and the per-step entries ("h", "half_h") describe the first
    target of _fom_targets. "targets" maps every target label to its
    pair, kept rows and, per step, the predicted FoM ratio, dlnFoM and
    the terms of every column (zero for removed rows). "target_note"
    says why a target is missing.
    """
    import numpy as np
    from cosmolike_notebook_utils import fisher as cf

    base = record if reference is None else reference
    names = base["names"].tolist()
    targets, target_note = _fom_targets(names, base["center"])
    pair = targets[0][1]
    i, j = (names.index(name) for name in pair)
    if record["names"].tolist() != names:
        raise ValueError(
            "Accuracy screening requires the complete matching parameter order.",
        )
    for key in (
        "center",
        "lower",
        "upper",
        "gaussian_width",
        "steps",
        "rows",
        "metric",
    ):
        if not np.array_equal(
            record[key],
            base[key],
            equal_nan=True,
        ):
            raise ValueError(
                f"Accuracy screening changed {key}; keep the physical test fixed.",
            )
    for key in (
        "amplitude_bias_cut_names",
        "amplitude_bias_cut_parameters",
        "amplitude_bias_cut_scales",
    ):
        if not np.array_equal(record[key], base[key]):
            raise ValueError("Accuracy screening changed a coupled prior boundary.")
    for key in ("fixed_omegab", "fixed_H0"):
        if record.get(key) != base.get(key):
            raise ValueError(
                "Accuracy screening changed a fixed baryon-density coordinate.",
            )
    if bool(record["metric_is_covariance"]) != bool(base["metric_is_covariance"]):
        raise ValueError(
            "Accuracy screening changed covariance/precision interpretation.",
        )
    metric = np.asarray(record["metric"])
    if bool(record["metric_is_covariance"]):
        factor = np.linalg.cholesky(metric)
        inverse = np.linalg.solve(factor, np.eye(len(factor)))
        precision = inverse.T @ inverse
    else:
        precision = metric
    measured_names = record["stencil_names"].tolist()
    measured = np.array([names.index(name) for name in measured_names], dtype=int)
    analytic = set(record["analytic_names"].tolist())
    known = set(measured_names) | analytic
    if set(measured_names) & analytic or known - set(names) or (complete and known != set(
        names,
    )):
        raise ValueError(
            "Every derivative must have a measured stencil or an analytic declaration.",
        )
    answer = {
        "names": names,
        "pair": pair,
        "measured": measured,
        "analytic": sorted(analytic),
        "unmeasured": [name for name in names if name not in known],
        "targets": {
            label: {"pair": target_pair, "kept": kept}
            for (
                label,
                target_pair,
                kept,
            ) in targets
        },
        "target_note": target_note,
    }
    stencils = [(
        "h",
        1.,
        "stencils_h",
    )]
    if not single_step:
        stencils.append((
            "half_h",
            2.,
            "stencils_half_h",
        ))
    fisher = base["fisher"] if single_step else base["fisher_fine"]
    for (
        suffix,
        divisor,
        field,
    ) in stencils:
        steps = np.asarray(record["steps"])/divisor
        sigma, additions = np.zeros(len(names)), np.zeros(len(names))
        if len(measured):
            score = cf.retained_stencil_noise(
                stencil_values=record[field],
                steps=steps[measured],
                invcov=precision,
            )
            sigma[measured], additions[measured] = score["sigma"], score["a"]
        # Both candidate step choices use the SAME full default Fisher.
        # A refined setting must not alter its own screening weights.
        prediction = cf.predict_fom_noise(
            F=fisher,
            i=i,
            j=j,
            a=additions,
        )
        weights = cf.get_fom_noise_weights(
            F=fisher,
            i=i,
            j=j,
            eps=steps,
        )
        answer[suffix] = dict(
            prediction,
            sigma=sigma,
            a=additions,
            steps=steps,
            lever=weights["lever"],
        )
        # Every target from the same full default Fisher; a fixed
        # parameter's row and column are removed before the inverse.
        for (
            label,
            target_pair,
            kept,
        ) in targets:
            sub = np.ix_(kept, kept)
            ti, tj = (kept.index(names.index(name)) for name in target_pair)
            target = cf.predict_fom_noise(
                F=np.asarray(fisher)[sub],
                i=ti,
                j=tj,
                a=additions[kept],
            )
            terms = np.zeros(len(names))
            terms[kept] = target["terms"]
            answer["targets"][label][suffix] = {
                "ratio": target["ratio"],
                "dlnFoM": target["dlnFoM"],
                "terms": terms,
            }
    return answer


def compare_matter_emulator_fisher_accuracy(
    base,  # baseline Fisher results
    refined,  # Fisher results at the refined settings
    tolerance=0.01,  # allowed fractional change in the figure of merit
    require_convergence=True,  # raise an error if the convergence criterion fails
):
    """Require target-pair FoM stability in full h/h2 and accuracy comparisons.

    This test's default tolerance is one percent, not a universal scientific
    requirement. Priors, fiducial, data rows and covariance remain fixed.
    A small fourth-difference estimate alone never passes this gate.
    """
    from pathlib import Path
    import numpy as np
    from cosmolike_notebook_utils import fisher as cf

    base = Path(base)
    refined = Path(refined)
    first = np.load(base / "fisher.npz")
    second = np.load(refined / "fisher.npz")
    score = matter_emulator_fisher_noise(second, reference=first)
    if not np.isfinite(tolerance) or 0. >= tolerance:
        raise ValueError("FoM convergence tolerance must be positive and finite.")
    names, pair = score["names"], score["pair"]
    # The convergence table lists h and h/2 at the base accuracy first,
    # followed by the same two steps at the refined accuracy.
    figures_of_merit = []
    for record in (first, second):
        for key in ("fisher_coarse", "fisher_fine"):
            matrix = record[key]
            fom = cf.figure_of_merit(
                matrix,
                names=names,
                pair=pair,
            )
            figures_of_merit.append(fom)
    values = np.array(figures_of_merit)
    changes = np.array(
        [
            values[1]/values[0]-1.,
            values[3]/values[2]-1.,
            values[2]/values[0]-1.,
            values[3]/values[1]-1.,
        ],
    )
    passed = bool(np.all(np.isfinite(changes)) and np.all(np.abs(changes) < tolerance))
    np.savetxt(
        refined/"fom_convergence.txt",
        np.c_[np.arange(4), values, changes],
        header="row FoM relative_change; FoMs=base_h,base_h2,refined_h,refined_h2; "
                      "changes=base_step,refined_step,accuracy_h,accuracy_h2",
    )
    (refined/"fom_convergence_status.txt").write_text(
        f"pair={pair}; relative_tolerance={tolerance}; passed={passed}\n"
        f"Compared settings: {base}/numerical_settings.txt and {refined}/numerical_settings.txt\n"
        "The full Fisher retains all selected nuisance parameters and priors.\n"
        "The noise screen is diagnostic; correlated errors can evade it.\n",
    )
    # E5 uses the ellipse to select test cosmologies. A finite shift in
    # its area is reported even when the requested accuracy is missed.
    # A standalone convergence test still enforces its original tolerance.
    if not np.all(np.isfinite(values) & (0.0 < values)) or not np.all(
        np.isfinite(changes),
    ):
        raise ValueError(
            "The Fisher FoM comparison requires positive finite FoMs and finite shifts.",
        )
    if not passed and require_convergence:
        raise ValueError(
            "Full Fisher FoM is not stable at the requested step/accuracy tolerance; "
            "inspect fom_convergence.txt and refine further.",
        )
    return values


def sample_matter_emulator_fisher(
    output,  # directory holding compute_matter_emulator_fisher's archive
    sample_power=18,  # base-two sample exponent per independent Sobol scramble
    seeds=(137, 138),  # at least two distinct integer scrambling seeds
    min_effective=200,  # minimum importance effective count in each scramble
):
    """Integrate a saved centered Fisher Gaussian over all prior bounds.

    Arguments:
      output = directory holding compute_matter_emulator_fisher's archive.
      sample_power = base-two sample exponent per independent Sobol scramble.
      seeds = at least two distinct integer scrambling seeds.
      min_effective = minimum importance effective count in each scramble.
    Returns:
      dictionary with names, values, weights, covariance and diagnostics.
    Side effects:
      Saves weighted samples and seed/step convergence diagnostics. Derivatives
      are never recomputed. Low effective count raises after saving diagnostics.

    A resolved positive-definite Fisher matrix supplies a joint Gaussian
    proposal, including all nuisance correlations. Finite bounds narrower
    than a marginal standard deviation tighten the proposal only; exact
    importance weights restore the target Gaussian before marginalization.
    For unresolved or null directions,
    retain the uniform cosmological-box and conditional-nuisance proposal;
    proper finite bounds then provide the information absent from the Fisher.
    """
    from pathlib import Path
    import numpy as np
    from scipy.special import ndtri, logsumexp
    from scipy.stats import qmc
    from cosmolike_notebook_utils import fisher as cf

    output = Path(output)
    record = np.load(file=output / "fisher.npz")
    names = record["names"].tolist()
    (
        center,
        lower,
        upper,
    ) = (
        record[key]
        for key in (
            "center",
            "lower",
            "upper",
        )
    )
    if not _emulator_baryon_sample_mask(
        names,
        center,
        record,
    ):
        raise ValueError("Saved Fisher center must satisfy omegabh2 < 0.035.")
    single_step = "fisher" in record.files
    fisher = cf.symmetric_matrix(
        record["fisher" if single_step else "fisher_fine"],
        name="Fisher",
    )
    coarse = fisher if single_step else cf.symmetric_matrix(
        record["fisher_coarse"],
        name="Coarse Fisher",
    )
    seeds = tuple(seeds)
    if 2 > len(seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("Use at least two distinct sampling seeds.")
    if not isinstance(sample_power, int) or not 1 <= sample_power <= 24:
        raise ValueError("sample_power must be an integer between 1 and 24.")
    if not np.isfinite(min_effective) or 0.0 >= min_effective:
        raise ValueError("min_effective must be positive.")
    cosmological = {
        "As_1e9",
        "ns",
        "H0",
        "omegab",
        "omegam",
        "w",
        "wa",
        "w0",
        "w0pwa",
        "sigma8",
        "S8",
    }
    finite = np.isfinite(lower) & np.isfinite(upper)
    null = (0.0 == np.diag(fisher)) & (0.0 == np.diag(coarse))
    if np.any(null & ~finite):
        raise ValueError("A zero-information parameter needs proper finite bounds.")
    uniform = np.array(
        [
            i
            for i, name in enumerate(names)
            if finite[i] and (name in cosmological or null[i])
        ],
        dtype=int,
    )
    conditional = np.array([i for i in range(len(names)) if i not in uniform], dtype=int)
    schur = fisher[np.ix_(uniform, uniform)].copy()
    if len(conditional):
        block = fisher[np.ix_(conditional, conditional)]
        # Only the conditional block requires inversion. A bounded flat
        # coordinate is integrated uniformly, without a pseudoinverse.
        conditional_covariance = cf.parameter_covariance(
            fisher=block,
            names=[names[i] for i in conditional],
        )
        response = -np.linalg.solve(block, fisher[np.ix_(conditional, uniform)])
        factor = np.linalg.cholesky(conditional_covariance)
        schur += fisher[np.ix_(uniform, conditional)] @ response
    if len(uniform):
        width = upper[uniform] - lower[uniform]
        scaled = 0.5*(schur+schur.T) * width[:, None] * width[None, :]
        eigenvalues = np.linalg.eigvalsh(scaled)
        if eigenvalues[0] < -1.e-10 * max(1.0, eigenvalues[-1]):
            raise ValueError("Fisher Schur complement has negative curvature.")

    gaussian_factor = None
    proposal_curvature = np.zeros(len(names))
    log_normalization = 0.0
    if not np.any(null):
        try:
            covariance = cf.parameter_covariance(fisher=fisher, names=names)
            gaussian_factor = np.linalg.cholesky(covariance)
            # Weakly constrained directions can span many prior widths.
            # Direct Gaussian draws then almost never enter the prior box.
            # Fit the proposal to those finite widths and undo its extra
            # curvature exactly in the importance weights below.
            weak = finite & (np.sqrt(np.diag(covariance)) > upper-lower)
            if np.any(weak):
                proposal_curvature[weak] = (2.0/(upper[weak]-lower[weak]))**2
                proposal_fisher = fisher + np.diag(proposal_curvature)
                gaussian_factor = np.linalg.cholesky(
                    cf.parameter_covariance(fisher=proposal_fisher, names=names),
                )
                log_normalization = 0.5*(np.linalg.slogdet(fisher)[1]
                                         - np.linalg.slogdet(proposal_fisher)[1])
        except (ValueError, np.linalg.LinAlgError):
            # The bounded integral can remain proper even when the full
            # unbounded Gaussian has an unresolved direction. The existing
            # conditional construction above has already checked its blocks.
            pass
    proposal = (
        "joint Gaussian" if gaussian_factor is
            not None else "uniform and conditional Gaussian"
    )
    if np.any(proposal_curvature):
        proposal = "importance-weighted joint Gaussian adapted to finite bounds"
    (
        values_list,
        weights_list,
        coarse_logs,
        seed_list,
        diagnostics,
        masses,
    ) = (
        [],
        [],
        [],
        [],
        [],
        [],
    )
    for seed in seeds:
        draws = qmc.Sobol(
            d=len(names),
            scramble=True,
            seed=seed,
        ).random_base2(sample_power)
        if gaussian_factor is not None:
            normal = ndtri(np.clip(
                draws,
                np.finfo(float).eps,
                1.0-np.finfo(float).eps,
            ))
            values = center + normal @ gaussian_factor.T
            # Target/proposal = sqrt(det(F)/det(G)) exp(dx^T(G-F)dx/2).
            # This removes all proposal curvature. The target remains the
            # original Fisher Gaussian restricted by the actual hard bounds.
            log_weight = log_normalization + 0.5*((values-center)**2) @ proposal_curvature
        else:
            values = np.tile(center, (len(draws), 1))
            values[:, uniform] = (
                lower[uniform] + draws[:, uniform]*(upper[uniform]-lower[uniform])
            )
            displacement = values[:, uniform] - center[uniform]
            if len(conditional):
                normal = ndtri(
                    np.clip(
                        draws[:, conditional],
                        np.finfo(float).eps,
                        1.0-np.finfo(float).eps,
                    ),
                )
                values[:, conditional] = (
                    center[conditional] + displacement @ response.T + normal @ factor.T
                )
            distance = np.einsum(
                "ij,jk,ik->i",
                displacement,
                schur,
                displacement,
            )
            log_weight = -0.5*distance
        accepted = np.all((values >= lower) & (values <= upper), axis=1)
        accepted &= _emulator_baryon_sample_mask(
            names,
            values,
            record,
        )
        # These boundaries couple a cosmological amplitude to a nuisance
        # bias. Applying them before marginalization keeps the same support
        # as the explicitly declared external hard priors of the model.
        if "amplitude_bias_cut_parameters" in record:
            for pair, scales in zip(
                record["amplitude_bias_cut_parameters"],
                record["amplitude_bias_cut_scales"],
            ):
                amplitude, bias = (names.index(name) for name in pair)
                (
                    amplitude0,
                    bias0,
                    limit,
                ) = scales
                accepted &= ((values[:, amplitude]/amplitude0)
                             * (values[:, bias]/bias0)**2 <= limit)
        # Discard outside points before exponentiation, including extreme
        # proposal tails whose weight would overflow outside the prior box.
        log_weight = np.where(
            accepted,
            log_weight,
            -np.inf,
        )
        weight = np.exp(log_weight)
        total = np.sum(weight)
        effective = total**2 / np.sum(weight**2) if 0.0 < total else 0.0
        if 0.0 < total:
            normalized = weight / total
            mean = normalized @ values
            sigma = np.sqrt(normalized @ ((values-mean)**2))
        else:
            mean = sigma = np.full(len(names), np.nan)
        diagnostics.append([
            seed,
            effective,
            *mean,
            *sigma,
        ])
        masses.append(total / len(weight))
        values_list.append(values)
        weights_list.append(weight)
        seed_list.append(np.full(len(values), seed))
        full_displacement = values-center
        changed = np.einsum(
            "ij,jk,ik->i",
            full_displacement,
            coarse-fisher,
            full_displacement,
        )
        coarse_logs.append(np.where(
            accepted,
            log_weight-0.5*changed,
            -np.inf,
        ))
    values, weights = np.concatenate(values_list), np.concatenate(weights_list)
    coarse_log = np.concatenate(coarse_logs)
    finite_log = np.isfinite(coarse_log)
    coarse_weight = np.zeros(len(values))
    if finite_log.any():
        coarse_weight[finite_log] = np.exp(
            coarse_log[finite_log]-np.max(coarse_log[finite_log]),
        )
    diagnostics = np.asarray(diagnostics)
    seed_means = diagnostics[:, 2:2+len(names)]
    seed_widths = diagnostics[:, 2+len(names):]
    average_width = np.mean(seed_widths, axis=0)
    width_spread = np.max(np.ptp(seed_widths, axis=0) / average_width)
    mean_spread = np.max(np.ptp(seed_means, axis=0) / average_width)
    mass_spread = np.ptp(masses) / np.mean(masses) if 0.0 < np.mean(masses) else np.inf
    # Effective count alone is not a convergence test. Independent
    # scramblings must also agree on means, widths and normalization.
    sampling_valid = bool(
        np.all(diagnostics[:, 1] >= min_effective)
        and 0.2 >= width_spread and 0.25 >= mean_spread and 0.25 >= mass_spread,
    )
    # Fine-proposal convergence does not establish coarse reweighting
    # convergence: a broader coarse Gaussian may need tails absent from
    # the fine sample. Check its independent scramblings separately.
    coarse_diagnostics, coarse_masses = [], []
    for (
        seed,
        sample,
        log_weights,
    ) in zip(
        seeds,
        values_list,
        coarse_logs,
    ):
        finite_here = np.isfinite(log_weights)
        if not finite_here.any():
            coarse_diagnostics.append([
                seed,
                0.,
                *([np.nan]*(2*len(names))),
            ])
            coarse_masses.append(-np.inf)
            continue
        norm = logsumexp(log_weights[finite_here])
        normalized_here = np.zeros(len(sample))
        normalized_here[finite_here] = np.exp(log_weights[finite_here]-norm)
        mean_here = normalized_here @ sample
        sigma_here = np.sqrt(normalized_here @ ((sample-mean_here)**2))
        coarse_diagnostics.append(
            [
                seed,
                1./np.sum(normalized_here**2),
                *mean_here,
                *sigma_here,
            ],
        )
        coarse_masses.append(norm-np.log(len(sample)))
    coarse_diagnostics = np.asarray(coarse_diagnostics)
    coarse_average_width = np.mean(coarse_diagnostics[:, 2+len(names):], axis=0)
    coarse_width_spread = np.max(
        np.ptp(coarse_diagnostics[:, 2+len(names):], axis=0)/coarse_average_width,
    )
    coarse_mean_spread = np.max(
        np.ptp(coarse_diagnostics[:, 2:2+len(names)], axis=0)/coarse_average_width,
    )
    coarse_masses = np.exp(np.asarray(coarse_masses)-np.max(coarse_masses))
    coarse_mass_spread = np.ptp(coarse_masses)/np.mean(coarse_masses)
    coarse_valid = bool(
        np.all(coarse_diagnostics[:, 1] >= min_effective)
                        and .2 >= coarse_width_spread and .25 >= coarse_mean_spread
                        and .25 >= coarse_mass_spread,
    )
    if not single_step:
        np.savetxt(
            output/"coarse_sampling_convergence.txt",
            coarse_diagnostics,
            header="seed effective_count "+" ".join("mean_"+n for n in names)
                      +" "+" ".join("sigma_"+n for n in names),
        )
        (output/"coarse_sampling_checks.txt").write_text(
            f"coarse_sampling_valid={coarse_valid}; minimum_effective={min_effective}\n"
            f"maximum_relative_seed_width_spread={coarse_width_spread:.8g}\n"
            f"maximum_seed_mean_spread_in_sigma={coarse_mean_spread:.8g}\n"
            f"relative_seed_normalization_spread={coarse_mass_spread:.8g}\n",
        )
    fixed_baryon_coordinates = {
        key: record[key]
        for key in ("fixed_omegab", "fixed_H0")
        if key in record
    }
    np.savez_compressed(
        file=output / "bounded_samples.npz",
        names=names,
        values=values,
        weights=weights,
        coarse_weights=coarse_weight,
        seed=np.concatenate(seed_list),
        lower=lower,
        upper=upper,
        proposal=proposal,
        uniform_indices=uniform if gaussian_factor is None else np.array([], dtype=int),
        sampling_valid=sampling_valid,
        coarse_sampling_valid=coarse_valid,
        **fixed_baryon_coordinates,
    )
    np.savetxt(
        fname=output / "sampling_convergence.txt",
        X=diagnostics,
        header="seed effective_count " + " ".join("mean_"+n for n in names)
        + " " + " ".join("sigma_"+n for n in names),
    )
    (output / "sampling_checks.txt").write_text(
        f"maximum_relative_seed_width_spread={width_spread:.8g}; limit=0.2\n"
        f"maximum_seed_mean_spread_in_sigma={mean_spread:.8g}; limit=0.25\n"
        f"relative_seed_normalization_spread={mass_spread:.8g}; limit=0.25\n"
        f"minimum_effective={min_effective}; sampling_valid={sampling_valid}\n",
    )
    if not sampling_valid:
        raise ValueError(
            "Bounded-Fisher sampling did not converge; increase sample_power "
            "with sample_matter_emulator_fisher. Derivatives remain saved.",
        )
    if not coarse_valid:
        raise ValueError(
            "Coarse-Fisher reweighting is unresolved; fine contours remain saved, "
            "but the h/h2 width comparison is not valid. Increase sampling "
            "or sample the coarse matrix independently.",
        )
    normalized = weights/np.sum(weights)
    mean = normalized @ values
    delta = values-mean
    bounded_covariance = delta.T @ (normalized[:, None]*delta)
    cn = coarse_weight/coarse_weight.sum()
    cm = cn @ values
    cc = (values-cm).T @ (cn[:, None]*(values-cm))
    sigma, coarse_sigma = np.sqrt(np.diag(bounded_covariance)), np.sqrt(np.diag(cc))
    np.savetxt(
        fname=output / "bounded_widths.txt",
        X=np.column_stack((
            np.arange(len(names)),
            mean,
            sigma,
            coarse_sigma,
        )),
        header="index mean sigma_fine sigma_coarse; names=" + " ".join(names),
    )
    (output / "sampling_definition.txt").write_text(
        "All bounds imposed before marginalization; centered local Fisher, not data posterior.\n"
        "Cosmological support includes omegabh2 < 0.035.\n"
        f"Proposal: {proposal}.\n"
        "Importance effective count measures weight concentration; Sobol points "
        "are not independent posterior draws. Compare independent scramblings.\n"
        f"sample_power={sample_power}; seeds={seeds}; minimum_effective={min_effective}\n"
        f"coarse_reweight_effective={1.0/np.sum(cn**2):.8g}\n"
        f"maximum_relative_width_change_h_to_half_h={np.max(np.abs(coarse_sigma/sigma-1.0)):.8g}\n",
    )
    return {
        "names": names,
        "values": values,
        "weights": weights,
        "covariance": bounded_covariance,
        "diagnostics": diagnostics,
    }


_matter_emulator_plot_names = (
    "As_1e9",
    "omegam",
    "H0",
    "omegab",
    "ns",
    "w",
    "wa",
    "w0pwa",
)


def _matter_emulator_contours(
    record,  # Fisher result supplying the parameter covariance
    names,  # parameter names of the requested contour
    amplitude_max=3.5,  # upper bound for the plotted primordial amplitude
    omega_m_bounds=(0.2, 0.475),  # matter-density bounds for the plotted contours
):
    """Compute portable contour vertices from the already-integrated Fisher draws."""
    import numpy as np
    from contourpy import contour_generator
    from getdist import MCSamples

    if not bool(record["sampling_valid"]):
        raise ValueError("Bounded sampling has not passed its convergence checks.")
    all_names = record["names"].tolist()
    lower, upper = record["lower"].copy(), record["upper"].copy()
    if "As_1e9" in all_names:
        i = all_names.index("As_1e9")
        if not np.isfinite(amplitude_max) or amplitude_max <= lower[i]:
            raise ValueError("Amplitude cap must exceed the saved lower bound.")
        upper[i] = min(upper[i], amplitude_max)
    if "omegam" in all_names:
        i = all_names.index("omegam")
        lower[i], upper[i] = max(lower[i], omega_m_bounds[0]), min(
            upper[i],
            omega_m_bounds[1],
        )
        if not lower[i] < upper[i]:
            raise ValueError("No overlap with the Omega_m comparison interval.")
    # All constraints apply before integrating over omitted nuisance parameters.
    weights = record["weights"]
    values = record["values"]
    positive = (0 < weights) & np.all((values >= lower) & (values <= upper), axis=1)
    positive &= _emulator_baryon_sample_mask(
        all_names,
        values,
        record,
    )
    if 3 > np.count_nonzero(positive):
        raise ValueError("Too few Fisher samples remain within the plot bounds.")
    index = [all_names.index(name) for name in names]
    ranges = {name: [float(lower[i]), float(upper[i])] for name, i in zip(names, index)}
    samples = MCSamples(
        samples=values[positive][:, index],
        weights=weights[positive],
        names=names,
        ranges=ranges,
        sampler="uncorrelated",
        settings={"ignore_rows": 0},
    )
    amplitude = "As_1e9" if "As_1e9" in names else names[0]
    panels = {}
    for name in names:
        if name == amplitude:
            continue
        density = samples.get2DDensity(name, amplitude)
        levels = np.sort(density.getContourLevels([0.68, 0.95]))
        generator = contour_generator(
            x=density.x,
            y=density.y,
            z=density.P,
            name="mpl2014",
        )
        panels[name] = [
            [segment.tolist() for segment in generator.lines(level)[0]]
            for level in levels
        ]
    return {
        "parameters": all_names,
        "names": names,
        "panels": panels,
        "omega_m_bounds": list(omega_m_bounds),
        "lower": [float(x) if np.isfinite(x) else None for x in lower],
        "upper": [float(x) if np.isfinite(x) else None for x in upper],
        **{
            key: float(record[key])
            for key in ("fixed_omegab", "fixed_H0")
            if key in record
        },
    }


def plot_matter_emulator_fisher(
    output,  # Fisher directory containing bounded_samples.npz
    points_file,  # named-column comparison parameters in saved row order
    distances_file,  # distances.txt with matching sequential row indices
    names=None,  # optional displayed cosmological names
    project_name=None,  # project label printed on the figure
    local_points_file=None,  # path to the saved local cosmological points
    local_distances_file=None,  # path to their saved prediction distances
    amplitude_max=3.5,  # upper plotting and integration bound on 10^9 A_s
    omega_m_bounds=None,  # optional replacement for the recorded matter-density interval
    show=1,  # 1 (the default) saves the PNG and PDF and closes the figure
):
    """Plot direct emulator errors with bounded local Fisher marginals.

    The project name identifies the survey. Colors and marker shapes
    distinguish the accuracy bands; open markers show prior draws and
    filled markers show an optional local sample. Solid and dashed contours enclose 68 and 95
    percent of the bounded local Fisher distribution, respectively.

    Arguments:
      output = Fisher directory containing bounded_samples.npz.
      points_file = named-column comparison parameters in saved row order.
      distances_file = distances.txt with matching sequential row indices.
      names = optional displayed cosmological names.
      project_name = project label printed on the figure.
      local_points_file, local_distances_file = optional second comparison.
      amplitude_max = upper plotting and integration bound on 10^9 A_s;
        a tighter saved prior bound remains in force.
      omega_m_bounds = comparison interval imposed before marginalization;
        intersects, rather than widens, the saved prior.
      show = 1 (the default) saves the PNG and PDF and closes the figure;
        None saves nothing and returns the open figure, so a test can read
        the drawn contours, axis ranges and legend. The caller then closes
        it with matplotlib.pyplot.close.
    Returns:
      with show = 1, the saved PNG and PDF paths; with show = None, the
      tuple (figure, axes), axes a 2D array of matplotlib axes (rows,
      columns). No model evaluations occur.
    """
    import json
    from pathlib import Path
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    output = Path(output)
    if project_name is None:
        project_name = next(
            (
                p.name
                for p in output.parents
                if "projects" == p.parent.name
            ),
            "Project",
        )
    if (local_points_file is None) != (local_distances_file is None):
        raise ValueError("The local comparison requires both points and distances.")
    contour_path = output / "contours.json"
    if contour_path.is_file():
        contours = json.loads(contour_path.read_text())
        if names is not None and list(names) != contours["names"]:
            raise ValueError("Use the saved plot coordinates for frozen contours.")
        # Older saved contour vertices used the 0.2 to 0.5 comparison interval.
        # Redrawing their figure keeps the original integration domain.
        if 3.5 != amplitude_max or (omega_m_bounds is not None and
                list(omega_m_bounds) != contours.get("omega_m_bounds", [0.2, 0.5])):
            raise ValueError("New bounds require the original bounded Fisher samples.")
        names = contours["names"]
        all_names = contours["parameters"]
        record = contours
    else:
        record = np.load(output / "bounded_samples.npz")
        if not bool(record["sampling_valid"]):
            record.close()
            raise ValueError("Bounded sampling has not passed its convergence checks.")
        all_names = record["names"].tolist()
        contours = None
    comparison_files = [(
        points_file,
        distances_file,
        False,
    )]
    if local_points_file is not None:
        comparison_files.append((
            local_points_file,
            local_distances_file,
            True,
        ))
    comparisons = []
    diagnostic = False
    window_cut = False
    for (
        point_path,
        distance_path,
        local,
    ) in comparison_files:
        points = np.atleast_1d(np.genfromtxt(point_path, names=True))
        distances = np.atleast_2d(np.loadtxt(distance_path))
        # Named columns of the comparison's header, when it has one: the
        # matter-power-only diagnostic and the emulator-support flag.
        with open(distance_path) as stream:
            header = stream.readline().lstrip("#").split()
        diagnostic |= "below_limit_diagnostic" in header
        if "inside_emulator_support" in header:
            inside = 1 == distances[:, header.index("inside_emulator_support")]
        else:
            inside = np.ones(len(distances), dtype=bool)
        if "inside_sigma8_window" in header:
            window_cut |= not np.all(
                1 == distances[:, header.index("inside_sigma8_window")],
            )
            inside &= 1 == distances[:, header.index("inside_sigma8_window")]
        if (len(points) != len(distances)
                or not np.array_equal(distances[:, 0], np.arange(len(points)))):
            raise ValueError("Comparison points and distance row indices disagree.")
        baryon_names = [name for name in ("omegab", "H0") if name in points.dtype.names]
        baryon_values = np.column_stack([
            points[name]
            for name in baryon_names
        ]) if baryon_names else None
        if not np.all(_emulator_baryon_sample_mask(
            baryon_names,
            baryon_values,
            record,
        )):
            raise ValueError("Comparison points must satisfy omegabh2 < 0.035.")
        comparisons.append((
            points,
            distances[:, 1],
            local,
            inside,
        ))
    if names is None:
        names = [
            name
            for name in _matter_emulator_plot_names
            if name in all_names and name in comparisons[0][0].dtype.names
        ]
    if 2 > len(names) or any(name not in all_names for name in names):
        raise ValueError("Select at least two cosmological names in the Fisher sample.")
    for (
        points,
        _,
        _,
        _,
    ) in comparisons:
        if any(name not in points.dtype.names for name in names):
            raise ValueError("Every comparison must contain the displayed parameters.")
    if contours is None:
        if omega_m_bounds is None:
            # The bounded Fisher archive records its own parameter intervals.
            # Earlier comparisons imposed 0.2 to 0.5 on wider source priors.
            omega_m_bounds = (0.2, 0.5)
        contours = _matter_emulator_contours(
            record,
            names,
            amplitude_max,
            omega_m_bounds,
        )
        record.close()
    lower = np.array([-np.inf if v is None else v for v in contours["lower"]])
    upper = np.array([np.inf if v is None else v for v in contours["upper"]])
    index = [all_names.index(name) for name in names]
    ranges = {name: [float(lower[i]), float(upper[i])] for name, i in zip(names, index)}
    labels = {
        "As_1e9": r"10^9 A_s",
        "omegam": r"\Omega_m",
        "H0": r"H_0\;[\mathrm{km\,s^{-1}\,Mpc^{-1}}]",
        "omegab": r"\Omega_b",
        "ns": r"n_s",
        "w": r"w_0",
        "wa": r"w_a",
        "w0pwa": r"w_0+w_a",
    }
    colors = [
        "#0072B2",
        "#009E73",
        "#8B5AA7",
        "#E69F00",
        "#333333",
    ]
    markers = [
        "o",
        "s",
        "D",
        "^",
        "P",
    ]
    error_labels = [
        r"$\Delta\chi^2<0.2$",
        r"$0.2\leq\Delta\chi^2<0.5$",
        r"$0.5\leq\Delta\chi^2<1$",
        r"$1\leq\Delta\chi^2<4$",
        r"$\Delta\chi^2\geq4$",
    ]
    with plt.rc_context():
        amplitude = "As_1e9" if "As_1e9" in names else names[0]
        horizontal = [name for name in names if name != amplitude]
        columns = min(2, len(horizontal))
        rows = (len(horizontal)+columns-1)//columns
        figure, axes = plt.subplots(
            rows,
            columns,
            squeeze=False,
            figsize=(5.5*columns, 4.4*rows),
            sharey=True,
        )
        for panel, (axis, name) in enumerate(zip(axes.flat, horizontal)):
            for segments, linestyle in zip(contours["panels"][name], ("--", "-")):
                for x, y in (np.asarray(segment).T for segment in segments if segment):
                    axis.plot(
                        x,
                        y,
                        color="black",
                        linestyle=linestyle,
                        linewidth=1.5,
                    )
            for (
                points,
                error,
                local,
                inside,
            ) in comparisons:
                valid = np.isfinite(error) & (0.0 <= error)
                within = np.ones(len(points), dtype=bool)
                for j, parameter in enumerate(all_names):
                    if parameter in points.dtype.names:
                        within &= (
                            (points[parameter] >= lower[j])
                            & (points[parameter] <= upper[j])
                        )
                categories = [
                    valid & (0.2 > error),
                    valid & (0.2 <= error) & (0.5 > error),
                    valid & (0.5 <= error) & (1.0 > error),
                    valid & (1.0 <= error) & (4.0 > error),
                    valid & (4.0 <= error),
                ]
                for (
                    chosen,
                    color,
                    marker,
                ) in zip(
                    categories,
                    colors,
                    markers,
                ):
                    chosen = chosen & within
                    axis.scatter(
                        points[name][chosen],
                        points[amplitude][chosen],
                        facecolors=color if local else "none",
                        marker=marker,
                        s=48 if local else 38,
                        edgecolors="black" if local else color,
                        linewidths=0.7 if local else 1.2,
                        zorder=3 if local else 2,
                    )
                failed = ~valid & within & inside
                axis.scatter(
                    points[name][failed],
                    points[amplitude][failed],
                    color="black",
                    marker="x",
                    s=44,
                    linewidths=1.2,
                    zorder=4,
                )
                outside = ~inside & within
                axis.scatter(
                    points[name][outside],
                    points[amplitude][outside],
                    color="#777777",
                    marker="+",
                    s=44,
                    linewidths=1.2,
                    zorder=4,
                )
            axis.set_xlabel("$" + labels.get(name, name) + "$")
            if 0 == panel % columns:
                axis.set_ylabel("$" + labels.get(amplitude, amplitude) + "$")
            for variable, setter in ((name, axis.set_xlim), (amplitude, axis.set_ylim)):
                if np.all(np.isfinite(ranges[variable])):
                    setter(*ranges[variable])
            if "As_1e9" == amplitude:
                lo, hi = ranges[amplitude]
                ticks = np.arange(
                    np.ceil(np.nextafter(lo, -np.inf)*2)/2,
                    hi,
                    0.5,
                )
                axis.set_yticks(np.append(ticks, hi))
        for axis in list(axes.flat)[len(horizontal):]:
            axis.set_visible(False)
        handles = [
            Line2D(
                [],
                [],
                color=color,
                marker=marker,
                linestyle="none",
                label=label,
            )
            for (
                color,
                marker,
                label,
            ) in zip(
                colors,
                markers,
                error_labels,
            )
        ]
        handles.append(
            Line2D(
                [],
                [],
                color="black",
                marker="x",
                linestyle="none",
                label="Failed evaluation",
            ),
        )
        if any(
            not inside.all()
            for (
                _,
                _,
                _,
                inside,
            ) in comparisons
        ):
            handles.append(
                Line2D(
                    [],
                    [],
                    color="#777777",
                    marker="+",
                    linestyle="none",
                    label=("Outside emulator support or sigma8 window, not scored"
                                         if window_cut else "Outside emulator support, not scored"),
                ),
            )
        handles.append(
            Line2D(
                [],
                [],
                color="black",
                marker="o",
                linestyle="none",
                markerfacecolor="none",
                label="Broad-prior draws (open)",
            ),
        )
        if local_points_file is not None:
            handles.append(
                Line2D(
                    [],
                    [],
                    color="black",
                    marker="o",
                    linestyle="none",
                    label=f"Fisher-focused draws ({len(comparisons[1][0])})",
                ),
            )
        handles.extend(
            [
                Line2D(
                    [],
                    [],
                    color="black",
                    linestyle="-",
                    label="Bounded Fisher 68%",
                ),
                Line2D(
                    [],
                    [],
                    color="black",
                    linestyle="--",
                    label="Bounded Fisher 95%",
                ),
            ],
        )
        titles = {"desy1xplanck": "DES Y3 × Planck PR4", "lssty1xdesi": "LSST Y1 × DESI"}
        title = contours.get("plot_title")
        if title is None:
            title = titles.get(
                str(project_name),
                str(project_name) if " " in str(project_name) else
                    str(project_name).replace("_", " ").upper(),
            )
        heading = figure.suptitle(title, y=0.995)
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        transform = figure.transFigure.inverted()
        title_bottom = heading.get_window_extent(renderer).transformed(transform).y0
        padding = 6. / (72. * figure.get_figheight())
        if diagnostic:
            # Below the panels, so the label never covers data.
            figure.text(
                0.5,
                0.0,
                "Matter power only: diagnostic, not a pass/fail",
                ha="center",
                va="top",
                fontsize=13,
            )
        legend = figure.legend(
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(0.5, title_bottom - padding),
            borderaxespad=0.,
            ncol=min(4, 2 * columns),
            frameon=False,
        )
        # Reserve the legend's measured height, including the extra error
        # bands. A fixed top margin clips labels in the one-panel test.
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        legend_box = legend.get_window_extent(renderer=renderer)
        legend_bottom = legend_box.transformed(transform).y0
        figure.tight_layout()
        # The heading and legend already have fixed positions in the figure.
        # Reserve their measured height once, with a small gap above the data.
        figure.subplots_adjust(top=legend_bottom - padding)
        figure.canvas.draw()
        for axis in axes.flat:
            if axis.get_visible() and legend_box.overlaps(axis.get_window_extent()):
                raise ValueError(
                    "The Fisher legend overlaps a panel; increase the figure height.",
                )
        if show is None:
            return figure, axes
        png, pdf = output / "emulator_fisher.png", output / "emulator_fisher.pdf"
        figure.savefig(
            png,
            dpi=180,
            bbox_inches="tight",
        )
        figure.savefig(pdf, bbox_inches="tight")
        plt.close(figure)
    return png, pdf
