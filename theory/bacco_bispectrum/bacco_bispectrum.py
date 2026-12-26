"""Supply paired baryonic responses through Cobaya's CAMB provider.

Terms: DMO (dark matter only) is the gravity-only prediction; hydro is the
prediction after the baryonic correction (gas ejection and cooling). A
response is their ratio. Burger2025 is the pair of BACCO emulators of
Burger et al. (arXiv:2506.18974), one for P and one for B.

BiHalofit (or another matter theory) supplies the gravity-only bispectrum.
This independent block supplies R_P=P_hydro/P_DMO and R_B=B_hydro/B_DMO;
it does not replace that bispectrum. The likelihood passes both ratios to
the existing native readers, applying each response once. CAMB is run by
the YAML's camb component, never by this block.

Burger2025 predicts cold-matter responses. The existing response module
owns the declared conversion to total matter and its continuation outside
the trained domain. Those assumptions apply equally to the offline and
Cobaya routes. The covariance and quadratic IA retain their DMO model.
"""

from numbers import Real

import numpy as np
from cobaya.theory import Theory

from .response import BaccoFeedback


class bacco_bispectrum(Theory):
    """Return paired response tables for the provider's current cosmology.

    response_settings contains the existing BaccoSettings options, including
    the separate response-axis counts. background_nz and power_nk sample
    the DMO spectra used in the neutrino conversion, on uniform z/log-k
    grids. kmax_boltzmann is the actual CAMB limit in 1/Mpc. log10k_min/max
    instead set the supplied h/Mpc table, with explicit power-law extension.

    CAMBdata is requested only to obtain sigma8_cb at exactly 8 Mpc/h and
    the neutrino density from the same solved cosmology. Cobaya's generic
    sigma_R request fixes radii in Mpc before h is known. Reading the solved
    CAMB result avoids a second solve or an interpolation over radii.
    """

    # Cobaya options (YAML theory: bacco_bispectrum). zmax and the log10 k
    # bounds (k in h/Mpc) set the DMO tables of the neutrino conversion;
    # the five input_params are the sampled log10 feedback coordinates.
    response_settings = None
    background_nz = 125
    zmax = 3.1
    power_nk = 256
    log10k_min = -5.0
    log10k_max = 3.0
    kmax_boltzmann = 5.0
    input_params = [
        "M_c_baccoemu",
        "eta_baccoemu",
        "beta_baccoemu",
        "M1_z0_cen_baccoemu",
        "theta_inn_baccoemu",
    ]

    def initialize(self):
        """Prepare grids and locate installed weights; run no cosmology."""
        for name, value in (
            ("background_nz", self.background_nz),
            ("power_nk", self.power_nk),
        ):
            if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
                    or not np.isfinite(value)
                    or int(value) != value or 4 > value):
                raise ValueError(f"BACCO {name} must be an integer >=4.")
            setattr(self, name, int(value))
        if (
            not np.isfinite(self.zmax)
            or 0.0 >= self.zmax
            or not np.isfinite(self.kmax_boltzmann)
            or 0.0 >= self.kmax_boltzmann
            or not np.isfinite(self.log10k_min)
            or not np.isfinite(self.log10k_max)
            or not -100.0 < self.log10k_min < self.log10k_max < 100.0
        ):
            raise ValueError("BACCO needs positive zmax/kmax and ordered log-k bounds.")
        self.z = np.linspace(
            start=0.0,
            stop=self.zmax,
            num=self.background_nz,
        )
        log10k = np.linspace(
            start=self.log10k_min,
            stop=self.log10k_max,
            num=self.power_nk,
        )
        self.k = 10.0**log10k
        self.response = BaccoFeedback(settings=self.response_settings or {})

    def get_requirements(self):
        """Declare CAMB dependencies so cosmology changes invalidate this result."""
        return {
            "CAMBdata": None,
            "Hubble": {"z": [0.0]},
            "Omega_b": {"z": [0.0]},
            "Omega_cdm": {"z": [0.0]},
            "Omega_nu_massive": {"z": [0.0]},
            "Pk_interpolator": {
                "z": self.z,
                "k_max": self.kmax_boltzmann,
                "nonlinear": (False, True),
                "vars_pairs": [
                    ("delta_tot", "delta_tot"),
                    ("delta_nu", "delta_nu"),
                ],
            },
        }

    def get_can_provide(self):
        """Expose a response product, leaving matter_bispectrum to its producer."""
        return ["baryon_response"]

    def calculate(
        self,
        state,  # Cobaya state receiving the theory calculation
        want_derived=True,  # request for derived theory parameters
        **params_values_dict,  # sampled parameter values supplied by Cobaya
    ):
        """Prepare total-matter P/B ratios from the current solved CAMB state.

        The saved result contains the native uniform tables and their model
        record. Older Cobaya states retain their own arrays. The response
        producer's existing content cache also checks spectra and sampling.

        Arguments:
          state              = Cobaya state dictionary; this method writes
                               baryon_response into it.
          want_derived       = Cobaya flag; this theory has no derived
                               parameters.
          params_values_dict = the five sampled feedback coordinates.
        Returns:
          True (Cobaya's success flag).
        """
        # Step 1: background densities today and sigma8 of cold matter
        # (CDM + baryons, CAMB's delta_nonu) at R = 8 Mpc/h and z = 0.
        results = self.provider.get_CAMBdata()
        hubble = self.provider.get_Hubble(
            z=[0.0],
            units="km/s/Mpc",
        )
        little_h = float(hubble[0]) / 100.0
        omega_b = float(self.provider.get_Omega_b(z=[0.0])[0])
        omega_cdm = float(self.provider.get_Omega_cdm(z=[0.0])[0])
        omega_nu = float(self.provider.get_Omega_nu_massive(z=[0.0])[0])
        transfer_z = np.asarray(results.Params.Transfer.PK_redshifts)
        if transfer_z.size == 0:
            raise ValueError("BACCO requires CAMB transfer functions at z=0.")
        zero_index = int(np.argmin(np.abs(transfer_z)))
        if 0.0 != transfer_z[zero_index]:
            raise ValueError("BACCO requires CAMB transfer functions at z=0.")
        sigma_cb = results.get_sigmaR(
            R=8.0,
            z_indices=[zero_index],
            var1="delta_nonu",
            var2="delta_nonu",
            hubble_units=True,
        )
        dark_energy = results.Params.DarkEnergy
        parameters = {
            "omega_m": omega_b + omega_cdm + omega_nu,
            "omega_b": omega_b,
            "h": little_h,
            "sigma8": float(results.get_sigma8_0()),
            "ns": float(results.Params.InitPower.ns),
            "w0": float(getattr(dark_energy, "w", -1.0)),
            "wa": float(getattr(dark_energy, "wa", 0.0)),
            "M_c_baccoemu": params_values_dict["M_c_baccoemu"],
            "eta_baccoemu": params_values_dict["eta_baccoemu"],
            "beta_baccoemu": params_values_dict["beta_baccoemu"],
            "M1_z0_cen_baccoemu": params_values_dict["M1_z0_cen_baccoemu"],
            "theta_inn_baccoemu": params_values_dict["theta_inn_baccoemu"],
        }
        metadata = {
            "parameters": dict(parameters),
            "omega_nu_h2": omega_nu * little_h**2,
            "sigma8_cb": float(np.asarray(sigma_cb).ravel()[0]),
        }
        # Step 2: the DMO nonlinear total-matter power on the (z, k) grid,
        # converted from 1/Mpc and Mpc^3 to h/Mpc and (Mpc/h)^3.
        physical_k = little_h * self.k
        nonlinear = self.provider.get_Pk_interpolator(
            var_pair=("delta_tot", "delta_tot"),
            nonlinear=True,
            extrap_kmin=float(physical_k[0]),
            extrap_kmax=max(self.kmax_boltzmann, 1.01 * physical_k[-1]),
        )
        nonlinear_power = nonlinear.P(
            z=self.z,
            k=physical_k,
        ) * little_h**3
        tables = {
            "k": self.k,
            "z": self.z,
            "p_nonlinear": nonlinear_power,
        }
        # With no massive neutrinos their transfer spectrum is zero, so it
        # must not enter the logarithmic interpolation of a positive power.
        if 0.0 < omega_nu:
            neutrino = self.provider.get_Pk_interpolator(
                var_pair=("delta_nu", "delta_nu"),
                nonlinear=False,
                extrap_kmin=float(physical_k[0]),
                extrap_kmax=max(self.kmax_boltzmann, 1.01 * physical_k[-1]),
            )
            tables["p_linear_nu"] = neutrino.P(
                z=self.z,
                k=physical_k,
            ) * little_h**3
        # Step 3: emulate the cold responses and convert them to total matter.
        pair = self.response.prepare(
            parameters=parameters,
            tables=tables,
            metadata=metadata,
        )
        state["baryon_response"] = {
            "native": pair.native,
            "metadata": pair.record(),
        }
        return True

    def get_baryon_response(self):
        """Return the active paired tables; the consumer must not modify them."""
        return self.current_state["baryon_response"]
