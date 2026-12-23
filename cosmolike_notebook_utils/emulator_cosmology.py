"""Use the two Cocoa EMUL2 networks to compute the native cosmology tables."""
from contextlib import contextmanager
from functools import lru_cache
from threading import RLock

import numpy as np

from .camb_cosmology import (
    CambRun, _CAMB_TABLE_KEYS, _build_redshift_grids, _finite_real, _integer,
    _power_grid, _resolve_dark_energy, _resolve_settings,
)

_RANGES = {
    "As_1e9": (1., 3.5), "ns": (.89, 1.0625), "H0": (55., 85.),
    "omegab": (.03, .07), "omegam": (.20, .475), "w": (-1.35, -.01),
    "w0pwa": (-3., -.7),
}
# Both trained networks assume one massive neutrino and N_eff = 3.046.
OMEGA_NU_H2 = .06 * (3.046 / 3.)**.75 / 94.0708
_LOCK = RLock()


def _point(omegam, omegab, H0, ns, As_1e9, w, w0pwa, mnu, wa):
    w, w0pwa = _resolve_dark_energy(w, w0pwa, wa)
    if _finite_real(mnu, "mnu") != .06:
        raise ValueError(f"mnu={mnu}. EMUL2 requires 0.06 eV.")
    point = dict(As_1e9=As_1e9, ns=ns, H0=H0, omegab=omegab, omegam=omegam,
                 w=w, w0pwa=w0pwa)
    for name, value in point.items():
        point[name] = _finite_real(value, name)
        lower, upper = _RANGES[name]
        if not lower <= point[name] <= upper:
            raise ValueError(f"{name}={value}. EMUL2 requires [{lower}, {upper}].")
    h2 = (point["H0"]/100.)**2
    if point["omegab"]*h2 >= .035:
        raise ValueError(f"omegabh2={point['omegab']*h2}. EMUL2 requires omegabh2 < 0.035.")
    if (point["omegam"] - point["omegab"])*h2 <= OMEGA_NU_H2:
        raise ValueError("EMUL2 requires positive omegach2 and 0 < omegab < omegam.")
    point["wa"] = point.pop("w0pwa") - w
    return point


def _axes(h, settings, grids, overrides):
    if isinstance(settings, str):
        from cosmolike_core.accuracy import camb_settings
        settings = camb_settings(settings)
    settings, grids = _resolve_settings(settings, grids, overrides)
    for name, fixed in (("halofit_version", "mead2020"), ("non_linear_emul", 2),
                        ("n_eff", 3.046), ("num_massive_neutrinos", 1)):
        value = getattr(settings, name)
        if isinstance(value, (bool, np.bool_)) or value != fixed:
            raise ValueError(f"{name}={value!r}. EMUL2 requires {fixed!r}.")
    growth_k = _finite_real(settings.growth_k, "growth_k")
    boost = _finite_real(settings.AccuracyBoost, "AccuracyBoost")
    cl = _finite_real(settings.CLAccuracyBoost, "CLAccuracyBoost")
    camb = _finite_real(settings.CAMBAccuracyBoost, "CAMBAccuracyBoost")
    if min(growth_k, boost, cl, camb) <= 0 or not np.isfinite(cl*boost):
        raise ValueError("growth_k and all accuracy boosts must be finite and positive")
    if settings.explicit_accuracy and boost != 1.:
        raise ValueError("Explicit EMUL2 grids require AccuracyBoost=1")
    table = cl if settings.explicit_accuracy else camb * (1 + (boost-1)/3)
    if not np.isfinite(table) or table < .4:
        raise ValueError(f"Table boost={table}. Require at least 0.4.")
    for name, maximum in (("z_1D", 1200.), ("z_2D", 50.)):
        axis = getattr(grids, name)
        if axis is not None and axis[-1] > maximum:
            raise ValueError(f"EMUL2 {name} ends at {axis[-1]}, above {maximum}")
    refine = _integer(settings.pk_z_refinement, "pk_z_refinement", 1)
    z1, z2, _, zg = _build_redshift_grids(grids, table, cl*boost, refine)
    if z1[-1] > 1200 or z2[-1] > 50 or zg[-1] > 50:
        raise ValueError("EMUL2 needs z_1D <= 1200 and z_2D and growth redshifts <= 50")
    logk, k, _ = _power_grid(grids, h, cl, boost, len(z2))
    kmax = settings.extrap_kmax
    if kmax is None:
        kmax = max(250.*table, 1.01*k[-1])
    kmax = _finite_real(kmax, "extrap_kmax")
    if kmax < max(growth_k, k[-1]):
        raise ValueError("extrap_kmax must cover growth_k and the last k node")
    return z1, z2, zg, logk, k, kmax, growth_k, grids.allow_narrow_k_range


@lru_cache(maxsize=1)
def _backends():
    try:
        from cocoa_emulators.data import resolve_data_dir
        import tensorflow as tf
        try:
            tf.config.threading.set_intra_op_parallelism_threads(1)
            tf.config.threading.set_inter_op_parallelism_threads(1)
        except RuntimeError:
            # A host application may already have started TensorFlow.
            pass
        import torch
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        from threadpoolctl import threadpool_limits
    except ImportError as error:
        raise ImportError("EMUL2 needs its optional dependencies. cocoa-emulators "
                          "is not on PyPI: install its local wheel and its data "
                          "files as in STANDALONE.md, section 'Compute the tables "
                          "with the EMUL2 emulators'.") from error
    return torch, threadpool_limits, resolve_data_dir


@contextmanager
def _inference():
    # The two providers retain their last cosmology. Protect the entire
    # calculation, including interpolation, and restore the host's team.
    with _LOCK:
        torch, limits, resolve = _backends()
        previous = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            with limits(limits=1):
                yield resolve
        finally:
            torch.set_num_threads(previous)


@lru_cache(maxsize=1)
def _models(folder, device):
    from cocoa_emulators.data import required_files, verify_file
    from cocoa_emulators.emulbaosn.emulbaosn import emulbaosn
    from cocoa_emulators.emulmps.emulmps import emulmps

    files = {name: str(verify_file(name, folder)) for name in required_files()}
    power = emulmps(info=dict(stop_at_error=True, extra_args=dict(
        model_file=files["emulmps/npce_emul/emulator_npce.keras"],
        metadata_file=files["emulmps/npce_emul/metadata.joblib"],
        nl_model_file=files["emulmps/w0wa_mead2020/emulator_mead2020.keras"],
        nl_metadata_file=files["emulmps/w0wa_mead2020/metadata.joblib"],
        cold_power="eisenstein_hu", cold_neutrino_species=1, kmax_cut=50.,
        use_syren=False, device=device, fft_workers=1,
        param_order=["As_1e9", "ns", "H0", "omegab", "omegam", "w", "wa"],
        fixed_params={"HMCode_logT_AGN": 7.8, "mnu": .06},
    )), standalone=True)
    power.output_params = ["sigma8"]
    power.must_provide(Pk_interpolator={
        "vars_pairs": [("delta_tot", "delta_tot"), ("delta_nonu", "delta_nonu")],
        "nonlinear": (True, False),
    })
    background = emulbaosn(info=dict(stop_at_error=True, extra_args=dict(
        device=device,
        file=[None, files["BAO_SN_RES/w0wa/emul_w0wa_H.pt"]],
        extra=[None, files["BAO_SN_RES/w0wa/extra_w0wa_H.npy"]],
        ord=[None, ["omegam", "H0", "w", "wa"]],
        extrapar=[
            dict(MLA="INT", ZMIN=.0001, ZMAX=3., NZ=600),
            dict(MLA="ResMLP", offset=0., INTDIM=4, NLAYER=6,
                 TMAT=files["BAO_SN_RES/w0wa/PCA_w0wa_H.npy"],
                 ZLIN=files["BAO_SN_RES/w0wa/z_lin_w0wa.npy"]),
        ],
    )), standalone=True)
    return power, background


def _omega_m(z, point):
    from scipy.interpolate import CubicSpline
    from cocoa_emulators.emulbaosn.emulbaosn import _extension_grid

    axis, radiation, kinetic = _extension_grid(0.)
    h2 = (point["H0"]/100.)**2
    scale = 1. + z
    matter = (point["omegam"] + CubicSpline(axis, kinetic)(z)/h2)*scale**3
    dark = 1. - point["omegam"] - radiation/h2
    cpl = scale**(3*(1. + point["w"] + point["wa"])) * np.exp(-3*point["wa"]*z/scale)
    return matter / (matter + radiation/h2*scale**4 + dark*cpl)


def run_emulator(
    omegam, omegab, H0, ns, As_1e9, w=-1., w0pwa=None, mnu=.06,
    *, wa=None, settings=None, grids=None, data_dir=None, **overrides,
):
    point = _point(omegam, omegab, H0, ns, As_1e9, w, w0pwa, mnu, wa)
    h = point["H0"]/100.
    z1, z2, zg, logk, k, kmax, growth_k, narrow = _axes(h, settings, grids, overrides)
    with _inference() as resolve:
        power, bg = _models(resolve(data_dir), "cpu")
        if not power.check_cache_and_compute(point, cached=False, want_derived=True):
            raise RuntimeError("EMUL2 matter power calculation failed")
        back = {name: point[name] for name in ("omegam", "H0", "w", "wa")}
        if not bg.check_cache_and_compute(back, cached=False):
            raise RuntimeError("EMUL2 background calculation failed")

        def spectrum(field, nonlinear):
            interp = power.get_Pk_interpolator(
                (field, field), nonlinear=nonlinear, extrap_kmin=1.e-6, extrap_kmax=kmax,
            )
            return interp, interp.logP(z2, k).ravel(order="F") + np.log(h**3)

        linear, lp = spectrum("delta_tot", False)
        _, nl = spectrum("delta_tot", True)
        _, cb = spectrum("delta_nonu", False)
        growth = np.sqrt(linear.P(zg, growth_k) / linear.P(0., growth_k))
        norm = np.sqrt(linear.P(z2[-1], growth_k) / linear.P(0., growth_k))
        g = (growth.ravel() * (1. + zg)) / (norm * (1. + z2[-1]))
        chi = bg.get_comoving_radial_distance(z1)*h
        values = (logk, z2, lp, nl, g, zg, z1, chi, OMEGA_NU_H2, cb)
        return CambRun(
            omegam=point["omegam"], omegab=point["omegab"], H0=point["H0"],
            tables=dict(zip(_CAMB_TABLE_KEYS, values, strict=True)),
            dz_dchi=bg.get_Hubble(z1)/(299792.458*h), omega_m_z=_omega_m(z1, point),
            sigma8=float(power.get_sigma8()), allow_narrow_k_range=narrow,
        )


def get_emulator_cosmology(
    omegam, omegab, H0, ns, As_1e9, w=-1., w0pwa=None, mnu=.06,
    *, wa=None, settings=None, grids=None, data_dir=None, **overrides,
):
    run = run_emulator(
        omegam, omegab, H0, ns, As_1e9, w, w0pwa, mnu, wa=wa,
        settings=settings, grids=grids, data_dir=data_dir, **overrides,
    )
    return tuple(run.tables[key] for key in _CAMB_TABLE_KEYS)
