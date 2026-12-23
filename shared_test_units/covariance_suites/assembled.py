"""Check assembled survey amplitudes against shell and pair-count formulas."""

import numpy as np
from scipy.special import eval_legendre

from cosmolike_notebook_utils import covariance as cov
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
    nlens = 2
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
    mask_power = _cap_spectrum(area, settings["mask_ell_max"])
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
        pair_area = np.array([
            _pair_area(mask_power, low, high)
            for low, high in zip(settings["edges_rad"][:-1], settings["edges_rad"][1:])
        ])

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


def check_assembled_survey_amplitudes(ci, tmp_path):
    """Check both spaces, including xi-minus and both radial quadratures."""
    survey_and_cli.create_inputs(directory=tmp_path, area_deg2=12300.0)
    survey_and_cli.initialize(ci=ci, directory=tmp_path, lens_stretch=None)
    ci.set_nuisance_bias(
        B1=[1.4, 1.8], B2=[0.0, 0.0], B_MAG=[0.0, 0.0],
        B3nl=[0.0, 0.0], BK=[0.0, 0.0],
    )
    ell_max = 80
    settings = {
        "mnu": 0.0,
        "ell_max": ell_max,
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


def check_project_fourier_forecast_area_and_signal(ci, survey):
    """Check the forecast area and spectrum normalization independently."""
    settings = survey.configuration(gaussian={"nonlimber": False})
    settings["ell_max"] = 50
    settings["ng_ell"] = np.geomspace(2.5, 50.5, 6) - 0.5
    settings["mask_ell_max"] = 128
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
    survey.initialize(interface=ci, settings=settings)
    rows = np.array([
        [0, 5, 5], [2, 0, 5], [3, 0, 0],
    ], dtype=np.int32)
    actual = survey.compute(
        interface=ci, settings=settings, space="fourier", rows=rows,
        backend=ci.covariance,
    )
    area = 12300.0*(np.pi/180.0)**2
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
    assert actual["settings"]["area_sr"] == area
