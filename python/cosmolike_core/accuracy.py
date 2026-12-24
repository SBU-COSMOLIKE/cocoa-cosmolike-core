"""Named Roman real-space 3x2pt numerical settings for the standalone API."""

from dataclasses import dataclass
from types import MappingProxyType

from cosmolike_notebook_utils.camb_cosmology import CambSettings


@dataclass(frozen=True, kw_only=True)
class AccuracySettings:
    """Hold the native and CAMB controls of one Roman 3x2pt setting."""

    accuracy_boost: float
    internal_accuracyboost: float
    integration_accuracy: int
    integration_accuracy_ss: float
    integration_accuracy_gs: float
    integration_accuracy_gg: float
    lmax: int
    lmax_nonlimber: int
    nonlimber_accuracyboost: float
    nonlimber_zmax: float
    nonlimber_tolerance_gg: float
    nonlimber_tolerance_gs: float
    nonlimber_tolerance_ss: float
    fastpt_refinement: int
    pk_z_refinement: int
    pk_k_refinement: int
    kmax_boltzmann: float
    camb_kmax: float
    explicit_accuracy: bool
    AccuracyBoost: float
    CAMBAccuracyBoost: float
    CLAccuracyBoost: float
    k_per_logint: int
    lAccuracyBoost: float
    lens_potential_accuracy: float
    adopt_limber_ss: int = 0

    @property
    def effective_kmax(self) -> float:
        """Return the CAMB transfer cutoff requested by the likelihood."""
        return max(self.camb_kmax, self.accuracy_boost * self.kmax_boltzmann)


_COMMON = dict(
    adopt_limber_ss=0,
    integration_accuracy_ss=1.0,
    integration_accuracy_gs=1.0,
    integration_accuracy_gg=1.0,
    nonlimber_zmax=4.5,
    pk_z_refinement=1,
    pk_k_refinement=1,
    explicit_accuracy=True,
    AccuracyBoost=1.0,
    lAccuracyBoost=1.0,
    lens_potential_accuracy=1.0,
)

ACCURACY_SETTINGS = MappingProxyType({
    "mcmc": AccuracySettings(
        **_COMMON,
        accuracy_boost=1.0,
        internal_accuracyboost=1.0,
        integration_accuracy=0,
        lmax=100000,
        lmax_nonlimber=225,
        nonlimber_accuracyboost=1.0,
        nonlimber_tolerance_gg=0.001,
        nonlimber_tolerance_gs=0.0002,
        nonlimber_tolerance_ss=0.0002,
        fastpt_refinement=1,
        kmax_boltzmann=7.5,
        camb_kmax=10.0,
        CAMBAccuracyBoost=1.05,
        CLAccuracyBoost=1.0,
        k_per_logint=10,
    ),
    "post": AccuracySettings(
        **_COMMON,
        accuracy_boost=3.0,
        internal_accuracyboost=2.0,
        integration_accuracy=6,
        lmax=200000,
        lmax_nonlimber=800,
        nonlimber_accuracyboost=1.0,
        nonlimber_tolerance_gg=0.0,
        nonlimber_tolerance_gs=0.0,
        nonlimber_tolerance_ss=0.0,
        fastpt_refinement=2,
        kmax_boltzmann=40.0,
        camb_kmax=50.0,
        CAMBAccuracyBoost=2.0,
        CLAccuracyBoost=3.0,
        k_per_logint=50,
    ),
    "fisher": AccuracySettings(
        **_COMMON,
        accuracy_boost=2.0,
        internal_accuracyboost=1.0,
        integration_accuracy=1,
        lmax=100000,
        lmax_nonlimber=225,
        nonlimber_accuracyboost=4.0,
        nonlimber_tolerance_gg=0.0,
        nonlimber_tolerance_gs=0.0,
        nonlimber_tolerance_ss=0.0,
        fastpt_refinement=1,
        kmax_boltzmann=7.5,
        camb_kmax=10.0,
        CAMBAccuracyBoost=2.0,
        CLAccuracyBoost=2.0,
        k_per_logint=50,
    ),
})


def accuracy_settings(name: str) -> AccuracySettings:
    """Return one immutable named setting, rejecting unknown names and types."""
    if not isinstance(name, str):
        raise TypeError(f"settings={name!r}. Supply one of {tuple(ACCURACY_SETTINGS)}.")
    try:
        return ACCURACY_SETTINGS[name]
    except KeyError as exc:
        raise ValueError(
            f"Unknown settings {name!r}. Use one of {tuple(ACCURACY_SETTINGS)}."
        ) from exc


def camb_settings(name: str) -> CambSettings:
    """Build the explicit CAMB controls corresponding to a named setting."""
    selected = accuracy_settings(name)
    return CambSettings(
        explicit_accuracy=selected.explicit_accuracy,
        AccuracyBoost=selected.AccuracyBoost,
        CAMBAccuracyBoost=selected.CAMBAccuracyBoost,
        CLAccuracyBoost=selected.CLAccuracyBoost,
        lAccuracyBoost=selected.lAccuracyBoost,
        lens_potential_accuracy=selected.lens_potential_accuracy,
        kmax=selected.effective_kmax,
        k_per_logint=selected.k_per_logint,
        pk_z_refinement=selected.pk_z_refinement,
    )
