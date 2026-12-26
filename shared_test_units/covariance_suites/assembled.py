"""Check assembled survey amplitudes against shell and pair-count formulas."""

import numpy as np
from scipy.special import eval_legendre

from cosmolike_notebook_utils import covariance as cov
from cosmolike_notebook_utils.covariance import forecast_cluster as cluster
from cosmolike_notebook_utils.covariance.survey import _matter_covariance_tables
from shared_test_units.covariance_suites import reference, survey_and_cli


def _cap_spectrum(area, maximum):
    """Spherical-cap mask power from exact Legendre antiderivatives."""
    edge = 1.0 - area/(2.0*np.pi)
    degree = np.arange(maximum + 1)
    primitive = np.empty(maximum + 1)
    primitive[0] = 1.0 - edge
    positive = degree[1:]
    primitive[1:] = (
        eval_legendre(positive - 1, edge)
        - eval_legendre(positive + 1, edge)
    )/(2*positive + 1)
    return np.pi*primitive**2


def _pair_area(mask_power, lower, upper):
    """Integrate the finite mask correlation across one angular annulus."""
    high = np.cos(lower)
    low = np.cos(upper)
    degree = np.arange(len(mask_power))
    integral = np.empty(len(mask_power))
    integral[0] = high - low
    positive = degree[1:]
    integral[1:] = (
        eval_legendre(positive + 1, high)
        - eval_legendre(positive - 1, high)
        - eval_legendre(positive + 1, low)
        + eval_legendre(positive - 1, low)
    )/(2*positive + 1)
    return 2.0*np.pi*np.sum((2*degree + 1)*mask_power*integral)


def _reference(interface, settings, rows, noise, space):
    """Assemble Gaussian, SSC and cNG from independently written contractions."""
    ell_max = settings["ell_max"]
    ell = np.arange(2.0, ell_max + 1)
    coarse = np.asarray(settings["ng_ell"])
    coarse = coarse[:np.searchsorted(coarse, ell_max) + 1]
    area = settings["area_sr"]
    nbin = len(settings["band_first"]) if space == "fourier" else len(settings["edges_rad"]) - 1
    nlens = len(settings.get("lens_density_arcmin2", (0, 0)))
    gaussian_spectra = interface.covariance_spectra(
        ell=ell, a_edges=settings["a_edges"], nquad=settings["limber_nquad"],
        nwindow=settings["nwindow"], include_ia=False, include_rsd=False,
        linear=False,
    )["spectra"]
    snap = interface.covariance_spectra(
        ell=ell, a_edges=settings["a_edges"], nquad=settings["radial_nquad"],
        nwindow=settings["nwindow"], include_ia=False, include_rsd=False,
        linear=False,
    )
    base = snap["spectra"]
    scale, _, distance, dchi = snap["geometry"]
    windows = np.concatenate((snap["windows"][0, :nlens], snap["windows"][1, nlens:]))
    supplied_mask = settings.get("mask_cl")
    mask_power = (np.asarray(supplied_mask) if supplied_mask is not None
                  else _cap_spectrum(area, settings["mask_ell_max"]))
    if space == "fourier":
        operators = np.zeros((4, nbin, len(ell)))
        for band, (first, last) in enumerate(zip(settings["band_first"], settings["band_last"])):
            selected = (ell >= first) & (ell <= last)
            operators[:, band, selected] = (2*ell[selected] + 1)/np.sum(2*ell[selected] + 1)
        source_transfer = np.sqrt((ell - 1)*ell*(ell + 1)*(ell + 2))/(ell + 0.5)**2
        pair_area = None
    else:
        operators = interface.covariance_realspace_operator(
            edges_rad=settings["edges_rad"], ell_max=ell_max,
            nquad=settings["angle_nquad"],
        )[:, :, 2:]
        source_transfer = (ell - 1)*(ell + 2)/(ell + 0.5)**2
        observed_transfer = np.sqrt((ell - 1)*(ell + 2)/(ell*(ell + 1)))
        for spectra in (gaussian_spectra, base):
            spectra[:, nlens:, :] *= observed_transfer[:, None, None]
            spectra[:, :, nlens:] *= observed_transfer[:, None, None]
        correlation = settings.get("mask_pair_correlation")
        if correlation is None:
            pair_area = np.array([
                _pair_area(mask_power, low, high)
                for low, high in zip(settings["edges_rad"][:-1], settings["edges_rad"][1:])
            ])
        else:
            low, high = settings["edges_rad"][:-1], settings["edges_rad"][1:]
            ring = 4.0*np.pi*np.sin((low + high)/2)*np.sin((high - low)/2)
            pair_area = area*ring*np.asarray(correlation)

    # Linear interpolation on log(ell+1/2) is represented by its basis values.
    log_ell = np.log(ell + 0.5)
    log_coarse = np.log(coarse + 0.5)
    basis = np.array([
        np.interp(log_ell, log_coarse, unit)
        for unit in np.eye(len(coarse))
    ]).T
    legs = (2, 2, 1, 0)
    compressed = np.array([
        (operators[probe]*source_transfer[None, :]**legs[probe]) @ basis
        for probe in range(4)
    ])
    signal = np.array([
        operators[probe] @ gaussian_spectra[:, first, second]
        for probe, first, second in rows
    ])
    mean = np.array([
        operators[probe] @ base[:, first, second]
        for probe, first, second in rows
    ])

    # Wick pairings include finite-band NN in Fourier space. In real space,
    # the infinite high-ell white-noise limit is the annular pair-count term.
    gaussian = np.empty((len(rows)*nbin, len(rows)*nbin))
    field_noise = np.diag(noise)
    total_spectra = gaussian_spectra + field_noise[None, :, :]
    modes = (2*ell + 1)*area/(4*np.pi)
    for i, (probe, first, second) in enumerate(rows):
        for j, (other, third, fourth) in enumerate(rows):
            wick = (
                total_spectra[:, first, third]*total_spectra[:, second, fourth]
                + total_spectra[:, first, fourth]*total_spectra[:, second, third]
            )
            if space == "real":
                pure_noise = (
                    field_noise[first, third]*field_noise[second, fourth]
                    + field_noise[first, fourth]*field_noise[second, third]
                )
                wick = wick - pure_noise
            block = (operators[probe]*(wick/modes)) @ operators[other].T
            if space == "real" and probe == other:
                diagonal_noise = 0.0
                if first == third and second == fourth:
                    diagonal_noise += noise[first]*noise[second]
                if first == fourth and second == third and probe != 2:
                    diagonal_noise += noise[first]*noise[second]
                multiplier = 2 if probe in (0, 1) else 1
                block += np.diag(multiplier*diagonal_noise/pair_area)
            left = slice(i*nbin, (i + 1)*nbin)
            right = slice(j*nbin, (j + 1)*nbin)
            gaussian[left, right] = block

    _, angle_weight, corner = reference.angle_rule(
        nquad=settings["tree_nquad"], npanel=settings["tree_npanel"],
    )
    first_mode, second_mode = np.triu_indices(len(coarse))
    diagonal = np.flatnonzero(first_mode == second_mode)
    ssc = np.zeros_like(gaussian)
    cng = np.zeros_like(gaussian)
    step = settings["response_step"]
    mask_degree = np.arange(len(mask_power))
    for node, a in enumerate(scale):
        k = (coarse + 0.5)/distance[node]
        single, moments = interface.covariance_halo_moments(
            a=np.array([a]), k=k[None, :], lnm_edges=settings["lnm_edges"],
            nquad=settings["halo_mass_nquad"], pair_moments=True,
        )
        single = single[0]
        moments = moments[:, 0]
        linear = interface.covariance_power(a=a, k=k, linear=True)
        nonlinear = interface.covariance_power(a=a, k=k, linear=False)
        shifted = k[:, None]*np.exp(np.array([-step, step]))
        shifted_single, _ = interface.covariance_halo_moments(
            a=np.array([a]), k=shifted.reshape(1, -1),
            lnm_edges=settings["lnm_edges"], nquad=settings["halo_mass_nquad"],
            pair_moments=False,
        )
        shifted_power = interface.covariance_power(a=a, k=shifted, linear=True)
        two_halo = shifted_single.reshape(shifted.shape)**2*shifted_power
        slope = np.diff(np.log(two_halo), axis=1)[:, 0]/(2*step)
        dimensional = (
            ((47.0/21.0 - slope/3.0)*single**2*linear + moments[1, diagonal])
            /(single**2*linear + moments[0, diagonal])*nonlinear
        )
        long_power = interface.covariance_power(
            a=a, k=(mask_degree + 0.5)/distance[node], linear=True,
        )
        variance = np.sum((2*mask_degree + 1)*mask_power*long_power)
        variance /= (area*distance[node])**2
        shell = np.empty((len(rows), nbin))
        pair_windows = np.empty(len(rows))
        for i, (probe, field_a, field_b) in enumerate(rows):
            pair_windows[i] = windows[field_a, node]*windows[field_b, node]
            mean_window = 0.0
            if field_a < nlens:
                mean_window += windows[field_a, node]
            if field_b < nlens:
                mean_window += windows[field_b, node]
            shell[i] = (
                pair_windows[i]*(compressed[probe] @ dimensional)/distance[node]**2
                - mean_window*mean[i]
            )
        response = shell.reshape(-1)
        ssc += dchi[node]*variance*np.outer(response, response)

        k_first = k[first_mode]
        k_second = k[second_mode]
        shifted_k = np.sqrt(
            (k_first - k_second)[:, None]**2
            + 2*(k_first*k_second)[:, None]*corner
        )
        pair_power = np.array([linear[first_mode], linear[second_mode]])
        tree = interface.covariance_tree_averages(
            k=np.array([k_first, k_second]), pk=pair_power,
            corner=corner, weight=angle_weight,
            ps=interface.covariance_power(a=a, k=shifted_k, linear=True),
        )
        one = single[first_mode]
        two = single[second_mode]
        trispectrum = (
            moments[4]
            + 2*(pair_power[0]*one*moments[2] + pair_power[1]*two*moments[3])
            + 2*moments[1]**2*tree[0]
            + 4*moments[1]*one*two*tree[1]
            + (one*two)**2*tree[2]
        )
        full = np.empty((len(coarse), len(coarse)))
        full[first_mode, second_mode] = trispectrum
        full[second_mode, first_mode] = trispectrum
        for i, (probe, _, _) in enumerate(rows):
            left = slice(i*nbin, (i + 1)*nbin)
            for j, (other, _, _) in enumerate(rows):
                right = slice(j*nbin, (j + 1)*nbin)
                cng[left, right] += (
                    dchi[node]*pair_windows[i]*pair_windows[j]
                    /(area*distance[node]**6)
                    * compressed[probe] @ full @ compressed[other].T
                )
    return {
        "gaussian": gaussian,
        "ssc": ssc,
        "cng": cng,
        "total": gaussian + ssc + cng,
        "signal": signal,
        "ssc_normalization_signal": mean,
        "pair_area_sr2": pair_area,
    }


def check_assembled_survey_amplitudes(ci, tmp_path, lens_stretch=None):
    """Check both spaces, including xi-minus and both radial quadratures."""
    survey_and_cli.create_inputs(directory=tmp_path, area_deg2=12300.0)
    survey_and_cli.initialize(ci=ci, directory=tmp_path, lens_stretch=lens_stretch)
    ci.set_nuisance_bias(
        B1=[1.4, 1.8], B2=[0.0, 0.0], B_MAG=[0.0, 0.0],
        B3nl=[0.0, 0.0], BK=[0.0, 0.0],
    )
    ell_max = 80
    settings = {
        "mnu": 0.0,
        "ell_max": ell_max,
        "covariance_sums": "direct",
        "ng_ell": np.geomspace(2.5, ell_max + 0.5, 8) - 0.5,
        "mask_ell_max": 128,
        "radial_nquad": 64,
        "limber_nquad": 96,
        "angle_nquad": 64,
        "nwindow": 257,
        "halo_mass_nquad": 64,
        "tree_nquad": 64,
        "tree_npanel": 4,
        "response_step": 0.005,
        "area_sr": 1.3,
        "a_edges": np.array([0.25, 0.6, 0.999]),
        "lnm_edges": np.linspace(np.log(1.e6), np.log(1.e17), 3),
        "band_first": np.array([10, 40], dtype=np.int32),
        "band_last": np.array([39, 80], dtype=np.int32),
        "edges_rad": np.array([20.0, 60.0, 180.0])*np.pi/10800.0,
    }
    noise = cov.noise_powers(
        lens_density=[3.0, 4.0], source_density=[5.0, 6.0],
        sigma_component=[0.26, 0.29],
    )
    for space in ("fourier", "real"):
        rows = np.array([
            [0, 2, 2], [1, 2, 2], [2, 0, 2], [3, 0, 0],
        ], dtype=np.int32)
        if space == "fourier":
            rows = rows[rows[:, 0] != 1]
            actual = cov.fourier_covariance(
                interface=ci, settings=settings, rows=rows, noise=noise,
            )
        else:
            actual = cov.realspace_covariance(
                interface=ci, settings=settings, rows=rows, noise=noise,
            )
        expected = _reference(
            interface=ci, settings=settings, rows=rows, noise=noise, space=space,
        )
        for name in ("gaussian", "ssc", "cng", "total"):
            diagonal = np.abs(np.diag(expected[name]))
            floor = np.max(diagonal)*1.e-14
            scale = np.sqrt(np.outer(np.maximum(diagonal, floor), np.maximum(diagonal, floor)))
            relative = np.max(np.abs(actual[name] - expected[name])/scale)
            tolerance = 1.e-11 if space == "fourier" else 1.e-8
            assert relative < tolerance, (space, name, relative)
        np.testing.assert_allclose(actual["signal"], expected["signal"], rtol=1.e-11, atol=0.0)
        np.testing.assert_allclose(
            actual["ssc_normalization_signal"],
            expected["ssc_normalization_signal"], rtol=1.e-11, atol=0.0,
        )
        if space == "real":
            np.testing.assert_allclose(actual["pair_area_sr2"], expected["pair_area_sr2"], rtol=1.e-8)
            # Keep the exact-algebra comparison above and exercise both
            # weights paths against the assembled direct covariance.
            weighted = cov.realspace_covariance(
                interface=ci, rows=rows, noise=noise,
                settings=dict(settings, covariance_sums="weights", nonlimber_lmax=65),
            )
            np.testing.assert_array_equal(
                weighted["ssc"].view(np.uint64), actual["ssc"].view(np.uint64),
            )
            diagonal = np.diag(actual["total"])
            assert np.all(diagonal > 0)
            scale = np.sqrt(np.outer(diagonal, diagonal))
            for name in ("gaussian", "cng", "total"):
                relative = np.max(np.abs(weighted[name] - actual[name])/scale)
                assert relative < 1.e-5, (name, relative)


def check_project_fourier_forecast_area_and_signal(ci, survey, expected_area_sr):
    """Check the forecast area and spectrum normalization independently.

    The calling project test supplies expected_area_sr; the survey settings
    under test never supply it, so a wrong area there cannot pass.
    """
    settings = survey.configuration(gaussian={"nonlimber": False})
    settings["ell_max"] = 50
    settings["covariance_sums"] = "direct"
    settings["ng_ell"] = np.geomspace(2.5, 50.5, 6) - 0.5
    mask_cl = settings.get("mask_cl")
    settings["mask_ell_max"] = (
        max(128, len(mask_cl) - 1) if mask_cl is not None else 128
    )
    settings["radial_nquad"] = 64
    settings["limber_nquad"] = 96
    settings["angle_nquad"] = 64
    settings["nwindow"] = 257
    settings["halo_mass_nquad"] = 64
    settings["tree_nquad"] = 64
    settings["tree_npanel"] = 4
    settings["a_edges"] = np.array([0.2, 0.6, 0.999])
    settings["lnm_edges"] = np.linspace(np.log(1.e6), np.log(1.e17), 3)
    settings["band_first"] = np.array([10, 30], dtype=np.int32)
    settings["band_last"] = np.array([29, 50], dtype=np.int32)
    # Measured angular pair fractions belong to real-space noise only.
    settings.pop("mask_pair_correlation", None)
    survey.initialize(interface=ci, settings=settings)
    nlens = len(settings["lens_density_arcmin2"])
    nsource = len(settings["source_density_arcmin2"])
    source = nlens + nsource - 1
    rows = np.array([
        [0, source, source], [2, 0, source], [3, 0, 0],
    ], dtype=np.int32)
    actual = survey.compute(
        interface=ci, settings=settings, space="fourier", rows=rows,
        backend=ci.covariance,
    )
    area = float(expected_area_sr)
    np.testing.assert_allclose(actual["settings"]["area_sr"], area,
                               rtol=1.e-12, atol=0.0)
    ell = np.arange(2.0, 51.0)
    snapshot = ci.covariance_spectra(
        ell=ell, a_edges=settings["a_edges"], nquad=settings["limber_nquad"],
        nwindow=settings["nwindow"], include_ia=False, include_rsd=False,
        linear=False,
    )
    spectra = snapshot["spectra"]
    noise = cov.noise_powers(
        lens_density=settings["lens_density_arcmin2"],
        source_density=settings["source_density_arcmin2"],
        sigma_component=settings["sigma_e_component"],
    )
    operators = np.zeros((2, len(ell)))
    for band, (first, last) in enumerate(zip(settings["band_first"], settings["band_last"])):
        selected = (ell >= first) & (ell <= last)
        operators[band, selected] = (2*ell[selected] + 1)/np.sum(2*ell[selected] + 1)
    total_spectra = spectra + np.diag(noise)[None, :, :]
    modes = (2*ell + 1)*area/(4*np.pi)
    expected = np.empty_like(actual["gaussian"])
    for i, (_, first, second) in enumerate(rows):
        np.testing.assert_allclose(
            actual["signal"][i], operators @ spectra[:, first, second],
            rtol=1.e-11, atol=0.0,
        )
        for j, (_, third, fourth) in enumerate(rows):
            wick = (
                total_spectra[:, first, third]*total_spectra[:, second, fourth]
                + total_spectra[:, first, fourth]*total_spectra[:, second, third]
            )
            expected[2*i:2*i + 2, 2*j:2*j + 2] = (
                operators*(wick/modes)
            ) @ operators.T
    np.testing.assert_allclose(actual["gaussian"], expected, rtol=1.e-11, atol=0.0)


def check_project_realspace_mask_pair_amplitudes(
    ci, survey, expected_mask_cl, expected_pair_correlation, expected_area_sr,
):
    """Check mask SSC and measured pair-noise amplitudes on one project row."""
    settings = survey.configuration(gaussian={"nonlimber": False})
    settings["ell_max"] = 50
    settings["covariance_sums"] = "direct"
    settings["ng_ell"] = np.geomspace(2.5, 50.5, 6) - 0.5
    settings["mask_ell_max"] = max(128, len(expected_mask_cl) - 1)
    settings["radial_nquad"] = 64
    settings["limber_nquad"] = 96
    settings["angle_nquad"] = 64
    settings["nwindow"] = 257
    settings["halo_mass_nquad"] = 64
    settings["tree_nquad"] = 64
    settings["tree_npanel"] = 4
    settings["a_edges"] = np.array([0.2, 0.6, 0.999])
    settings["lnm_edges"] = np.linspace(np.log(1.e6), np.log(1.e17), 3)
    survey.initialize(interface=ci, settings=settings)
    rows = np.array([[3, 0, 0]], dtype=np.int32)
    actual = survey.compute(
        interface=ci, settings=settings, space="real", rows=rows,
        backend=ci.covariance,
    )
    np.testing.assert_allclose(actual["settings"]["area_sr"], expected_area_sr,
                               rtol=1.e-12, atol=0.0)
    np.testing.assert_array_equal(actual["settings"]["mask_cl"], expected_mask_cl)
    np.testing.assert_array_equal(actual["settings"]["mask_pair_correlation"],
                                  expected_pair_correlation)
    reference_settings = dict(actual["settings"])
    reference_settings["area_sr"] = expected_area_sr
    reference_settings["mask_cl"] = np.asarray(expected_mask_cl)
    reference_settings["mask_pair_correlation"] = np.asarray(expected_pair_correlation)
    noise = cov.noise_powers(
        lens_density=reference_settings["lens_density_arcmin2"],
        source_density=reference_settings["source_density_arcmin2"],
        sigma_component=reference_settings["sigma_e_component"],
    )
    expected = _reference(ci, reference_settings, rows, noise, "real")
    for name in ("gaussian", "ssc", "cng", "total"):
        diagonal = np.abs(np.diag(expected[name]))
        floor = np.max(diagonal)*1.e-14
        scale = np.sqrt(np.outer(np.maximum(diagonal, floor),
                                 np.maximum(diagonal, floor)))
        relative = np.max(np.abs(actual[name] - expected[name])/scale)
        assert relative < 1.e-8, (name, relative)
    np.testing.assert_allclose(actual["pair_area_sr2"], expected["pair_area_sr2"],
                               rtol=1.e-11, atol=0.0)


def check_assembled_cluster_amplitudes(ci, survey, expected_area_sr):
    """Reassemble selected cg, N, cc and cs entries from shell quantities.

    The cap and constant count footprint make the count/two-point SSC
    geometrically consistent, including on DES Y6. The assembled forecast
    does not supply any covariance component to this reference calculation.

    This is a controlled geometry: the measured mask, its pair correlation
    and the cluster area table are removed. It does not test the DES Y6
    survey with its two footprints (cluster counts and galaxy mask). The
    joint covariance has no input for their cross-spectrum and stops there
    with a Cauchy-bound error.
    """
    settings = survey.configuration(
        ytransform=False, gaussian={"nonlimber": False, "ia": "none"},
    )
    settings.pop("cluster_area_table", None)
    settings.pop("mask_cl", None)
    settings.pop("mask_pair_correlation", None)
    settings["ell_max"] = 80
    settings["covariance_sums"] = "direct"
    settings["ng_ell"] = np.geomspace(2.5, 80.5, 8) - 0.5
    settings["mask_ell_max"] = 96
    settings["radial_nquad"] = 64
    settings["limber_nquad"] = 64
    settings["angle_nquad"] = 64
    settings["nwindow"] = 257
    settings["halo_mass_nquad"] = 64
    settings["tree_nquad"] = 64
    settings["tree_npanel"] = 4
    settings["theta_edges_arcmin"] = np.geomspace(2.5, 250.0, 6)
    settings["lnm_edges"] = np.linspace(np.log(1.e6), np.log(1.e17), 3)
    survey.initialize(interface=ci, settings=settings)
    actual = survey.compute(interface=ci, settings=settings, backend=ci.covariance)
    np.testing.assert_allclose(actual["settings"]["area_sr"], expected_area_sr,
                               rtol=1.e-12, atol=0.0)

    nlens = len(settings["lens_density_arcmin2"])
    nsource = len(settings["source_density_arcmin2"])
    ncount = len(settings["cluster_redshift_edges"][:-1]) * (len(settings["cluster_richness_edges"]) - 1)
    nbin = len(settings["theta_edges_arcmin"]) - 1
    assert (nlens, nsource, ncount, nbin) == (6, 4, 12, 5)
    rows = np.asarray(actual["rows"])
    assert rows.shape == (140, 3)
    assert actual["total"].shape == (712, 712)
    cluster_field = (rows[:, 1] >= nlens) & (rows[:, 1] < nlens + ncount)
    cg = np.flatnonzero((rows[:, 0] == 3) & cluster_field & (rows[:, 2] < nlens))
    cc = np.flatnonzero((rows[:, 0] == 3) & cluster_field
                        & (rows[:, 2] >= nlens) & (rows[:, 2] < nlens + ncount))
    cs = np.flatnonzero((rows[:, 0] == 2) & cluster_field
                        & (rows[:, 2] >= nlens + ncount))
    assert (len(cg), len(cc), len(cs)) == (12, 30, 48)
    selected_rows = np.array([cg[0], cc[0], cs[0]])
    selected = rows[selected_rows]
    two_point = np.asarray(actual["two_point_positions"])
    count_position = int(actual["count_positions"][0])
    positions = np.concatenate(
        [two_point[i*nbin:(i+1)*nbin] for i in selected_rows]
        + [np.array([count_position])]
    )

    ell = np.arange(2.0, settings["ell_max"] + 1)
    geometry, base, measured_nlens, catalogs, spectra = cluster._joint_limber(
        interface=ci, ell=ell, settings=settings, nquad=settings["radial_nquad"],
    )
    assert measured_nlens == nlens
    distance, dchi = geometry[2], geometry[3]
    area = float(expected_area_sr)
    edges = settings["theta_edges_arcmin"]*np.pi/10800.0
    operators = ci.covariance_realspace_operator(
        edges_rad=edges, ell_max=settings["ell_max"],
        nquad=settings["angle_nquad"],
    )[:, :, 2:]
    mask = _cap_spectrum(area, settings["mask_ell_max"])
    pair_area = np.array([
        _pair_area(mask, low, high) for low, high in zip(edges[:-1], edges[1:])
    ])
    np.testing.assert_allclose(actual["pair_area_sr2"], pair_area,
                               rtol=1.e-8, atol=0.0)
    ordinary_noise = cov.noise_powers(
        lens_density=settings["lens_density_arcmin2"],
        source_density=settings["source_density_arcmin2"],
        sigma_component=settings["sigma_e_component"],
    )
    noise = np.concatenate((ordinary_noise[:nlens],
                            1.0/catalogs["number_per_sr"],
                            ordinary_noise[nlens:]))
    field_noise = np.diag(noise)
    total_spectra = spectra + field_noise[None, :, :]
    modes = (2*ell + 1)*area/(4*np.pi)
    gaussian = np.zeros((3*nbin + 1, 3*nbin + 1))
    means = np.empty((3, nbin))
    for i, (probe, first, second) in enumerate(selected):
        means[i] = operators[probe] @ spectra[:, first, second]
        for j, (other, third, fourth) in enumerate(selected):
            wick = (total_spectra[:, first, third]*total_spectra[:, second, fourth]
                    + total_spectra[:, first, fourth]*total_spectra[:, second, third])
            pure_noise = (field_noise[first, third]*field_noise[second, fourth]
                          + field_noise[first, fourth]*field_noise[second, third])
            block = (operators[probe]*((wick - pure_noise)/modes)) @ operators[other].T
            if probe == other:
                diagonal_noise = 0.0
                if first == third and second == fourth:
                    diagonal_noise += noise[first]*noise[second]
                if first == fourth and second == third and probe != 2:
                    diagonal_noise += noise[first]*noise[second]
                multiplier = 2 if probe in (0, 1) else 1
                block += np.diag(multiplier*diagonal_noise/pair_area)
            gaussian[i*nbin:(i+1)*nbin, j*nbin:(j+1)*nbin] = block
    count_shell = area*distance**2*catalogs["density"][0]
    count_mean = float(np.sum(dchi*count_shell))
    gaussian[-1, -1] = count_mean

    coarse = np.asarray(settings["ng_ell"])
    coarse = coarse[:np.searchsorted(coarse, settings["ell_max"]) + 1]
    np.testing.assert_array_equal(actual["coarse_ell"], coarse)
    compressed = cluster.compress_operators(
        operators=operators, ell=ell, coarse_ell=coarse,
    )
    resolved = dict(settings)
    resolved["mnu"] = settings["cosmology"]["mnu"]
    resolved["area_sr"] = area
    resolved["edges_rad"] = edges
    matter = _matter_covariance_tables(
        interface=ci, settings=resolved, geometry=geometry, coarse_ell=coarse,
        transform=compressed.reshape(4*nbin, -1), mask=mask,
    )
    own = cluster._own_profile_response(
        interface=ci, settings=resolved, geometry=geometry, catalogs=catalogs,
        coarse_ell=coarse, transform=np.ascontiguousarray(compressed[2]),
    )
    windows = np.concatenate((base[0, :nlens],
                              catalogs["window"]*catalogs["bias"],
                              base[1, nlens:]))
    mean_window = windows.copy()
    mean_window[nlens+ncount:] = 0.0
    response = np.empty((3*nbin + 1, len(distance)))
    pair = np.empty((3, len(distance)))
    projected = matter["response"].reshape(4, nbin, len(distance))
    for i, (probe, first, second) in enumerate(selected):
        pair[i] = windows[first]*windows[second]
        shell = pair[i][None, :]*projected[probe]/distance**2
        if probe == 2 and nlens <= first < nlens + ncount:
            category = first - nlens
            shell += (catalogs["window"][category]*base[1, second-ncount]
                      /distance**2)[None, :] * own[category % catalogs["nrichness"]]
        shell -= (mean_window[first] + mean_window[second])[None, :] * means[i, :, None]
        response[i*nbin:(i+1)*nbin] = shell
    response[-1] = area*distance**2*catalogs["derivative"][0]
    weight = dchi*matter["variance"]
    ssc = np.einsum("is,js,s->ij", response, response, weight)

    cng = np.zeros_like(gaussian)
    measure = dchi/(area*distance**6)
    for i, (probe, _, _) in enumerate(selected):
        for j, (other, _, _) in enumerate(selected):
            shell = matter["projected"][
                probe*nbin:(probe+1)*nbin,
                other*nbin:(other+1)*nbin,
            ]
            cng[i*nbin:(i+1)*nbin, j*nbin:(j+1)*nbin] = np.einsum(
                "abs,s,s->ab", shell, pair[i]*pair[j], measure,
            )
    expected = {"gaussian": gaussian, "ssc": ssc, "cng": cng,
                "total": gaussian + ssc + cng}
    for name, matrix in expected.items():
        measured = actual[name][np.ix_(positions, positions)]
        diagonal = np.abs(np.diag(matrix))
        floor = np.max(diagonal)*1.e-14
        scale = np.sqrt(np.outer(np.maximum(diagonal, floor),
                                 np.maximum(diagonal, floor)))
        relative = np.max(np.abs(measured - matrix)/scale)
        assert relative < 1.e-8, (name, relative)
    np.testing.assert_allclose(actual["joint_signal"][positions[:-1]], means.ravel(),
                               rtol=1.e-11, atol=0.0)
    np.testing.assert_allclose(actual["joint_signal"][count_position], count_mean,
                               rtol=1.e-11, atol=0.0)
