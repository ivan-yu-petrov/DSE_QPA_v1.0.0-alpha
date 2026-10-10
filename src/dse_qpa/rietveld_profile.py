# -*- coding: utf-8 -*-

import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pymatgen.core import Structure
from pymatgen.analysis.diffraction.xrd import XRDCalculator

from dse_qpa.diffraction_pattern_tools import ang2ang, p


# -----------------------------------------------------------------------------
# Peak shape
# -----------------------------------------------------------------------------

def tch_pseudo_voigt_parameters(fwhm_g, fwhm_l):
    """
    Thompson-Cox-Hastings: total FWHM and mixing parameter eta
    from Gaussian and Lorentzian FWHM.
    """
    g, l = fwhm_g, fwhm_l
    fwhm = (g ** 5 + 2.69269 * g ** 4 * l + 2.42843 * g ** 3 * l ** 2
            + 4.47163 * g ** 2 * l ** 3 + 0.07842 * g * l ** 4 + l ** 5) ** 0.2
    q = l / fwhm
    eta = 1.36603 * q - 0.47719 * q ** 2 + 0.11116 * q ** 3
    return fwhm, eta


def pseudo_voigt(dx, fwhm, eta):
    """Area-normalized pseudo-Voigt (dx and fwhm in degrees 2θ)."""
    gauss = (2.0 / fwhm) * np.sqrt(np.log(2) / np.pi) * np.exp(-4 * np.log(2) * (dx / fwhm) ** 2)
    lorentz = (2.0 / (np.pi * fwhm)) / (1.0 + 4.0 * (dx / fwhm) ** 2)
    return eta * lorentz + (1.0 - eta) * gauss


# -----------------------------------------------------------------------------
# Rietveld profile
# -----------------------------------------------------------------------------

class RietveldProfile:
    """
    Calculated powder pattern of one phase (Rietveld model, no refinement).

    Parameters
    ----------
    structure : str, Path or pymatgen Structure
        CIF file or an already created Structure (partial occupancies are allowed).
    wavelength : float or list of (wavelength, weight)
        One wavelength, e.g. 1.54178, or a doublet,
        e.g. [(1.540598, 1.0), (1.544426, 0.5)]  (Cu Kα1 + Kα2).
    crystallite_size : float or None
        Crystallite size D in Å (Scherrer equation). None -- no size broadening.
    profile_params : dict
        Instrumental profile (degrees 2θ):
            U, V, W -- Gaussian FWHM^2 = U tan^2θ + V tanθ + W   (deg^2)
            X       -- Lorentzian FWHM = X tanθ + size term        (deg)
        Missing keys take the default values.
    scherrer_k : float
        Scherrer constant (0.9 for FWHM).
    two_theta_range : (float, float)
        Angular range of the calculation, degrees.
    step : float
        Step of the angular grid, degrees.
    debye_waller : dict or None
        B (Å^2) for each element, e.g. {"Al": 0.5, "O": 0.8}.
        pymatgen uses one B per element; B from the CIF is ignored.
    """

    default_profile_params = {"U": 0.0, "V": 0.0, "W": 0.0025, "X": 0.0}

    def __init__(self,
                 structure,
                 wavelength=1.54178,
                 crystallite_size=50.0,
                 profile_params=None,
                 scherrer_k=0.9,
                 two_theta_range=(5.0, 150.0),
                 step=0.01,
                 debye_waller=None):

        if isinstance(structure, Structure):
            self.structure = structure
        else:
            self.structure = Structure.from_file(structure)

        # Wavelengths: always a list of (wavelength, weight) with sum of weights = 1
        if np.isscalar(wavelength):
            wavelengths = [(float(wavelength), 1.0)]
        else:
            wavelengths = [(float(wl), float(w)) for wl, w in wavelength]
        total = sum(w for _, w in wavelengths)
        self.wavelengths = [(wl, w / total) for wl, w in wavelengths]

        self.crystallite_size = crystallite_size
        self.profile_params = dict(self.default_profile_params)
        if profile_params is not None:
            self.profile_params.update(profile_params)
        self.scherrer_k = scherrer_k
        self.two_theta_range = two_theta_range
        self.step = step
        self.debye_waller = debye_waller

        self.calculate()

    # ------------------------------------------------------------------
    # Calculation
    # ------------------------------------------------------------------

    def _reflections(self, wl, tth_limit):
        """
        Reflections from pymatgen for one wavelength.
        pymatgen intensity = m|F|^2 * (1 + cos^2 2θ) / (sin^2θ cosθ);
        here the polarization part (1 + cos^2 2θ) is removed.
        """
        calculator = XRDCalculator(wavelength=wl, debye_waller_factors=self.debye_waller)
        pattern = calculator.get_pattern(self.structure, scaled=False,
                                         two_theta_range=(0.0, tth_limit))

        tth = np.array(pattern.x)
        polarization = 1.0 + np.cos(np.radians(tth)) ** 2
        return pd.DataFrame({
            "hkl": [peak[0]["hkl"] for peak in pattern.hkls],
            "multiplicity": [sum(item["multiplicity"] for item in peak) for peak in pattern.hkls],
            "d": pattern.d_hkls,
            "two_theta": tth,
            "mF2_L": np.array(pattern.y) / polarization,  # m|F|^2 * Lorentz
        })

    def calculate(self):
        """Calculate the profile on the angular grid."""
        tth_min, tth_max = self.two_theta_range
        self.x = np.arange(tth_min, tth_max + self.step / 2, self.step)
        self.y = np.zeros_like(self.x)

        # Reflections slightly beyond the range also contribute (broad peaks)
        tth_limit = min(tth_max + 20.0, 175.0)

        U, V, W, X = (self.profile_params[key] for key in ("U", "V", "W", "X"))
        volume = self.structure.volume

        for wl, weight in self.wavelengths:
            refl = self._reflections(wl, tth_limit)
            theta = np.radians(refl["two_theta"].values / 2.0)
            tan_t, cos_t = np.tan(theta), np.cos(theta)

            # Integrated intensities in electron units per unit cell
            const = wl ** 3 * (180.0 / np.pi) / (16.0 * np.pi * volume)
            intensity = weight * const * refl["mF2_L"].values

            # Peak widths (degrees 2θ)
            fwhm_g = np.sqrt(np.clip(U * tan_t ** 2 + V * tan_t + W, 1e-8, None))
            fwhm_l = X * tan_t
            if self.crystallite_size:
                fwhm_l = fwhm_l + np.degrees(self.scherrer_k * wl / (self.crystallite_size * cos_t))
            fwhm, eta = tch_pseudo_voigt_parameters(fwhm_g, fwhm_l)

            # Sum of peaks (in chunks to save memory)
            chunk = 200
            for start in range(0, len(intensity), chunk):
                sl = slice(start, start + chunk)
                dx = self.x[None, :] - refl["two_theta"].values[sl, None]
                self.y += intensity[sl] @ pseudo_voigt(dx, fwhm[sl, None], eta[sl, None])

            # Reflection table for the main wavelength
            if wl == self.wavelength:
                refl["intensity"] = intensity
                refl["fwhm"] = fwhm
                self.reflections = refl.drop(columns="mF2_L")

        return self.x, self.y

    # ------------------------------------------------------------------
    # PowderPattern-like interface (used by ProfileOptimizer)
    # ------------------------------------------------------------------

    @property
    def wavelength(self):
        """Main wavelength (the one with the largest weight), Å."""
        return max(self.wavelengths, key=lambda item: item[1])[0]

    @property
    def corrected_intensity(self):
        """Intensity without polarization factor (the same meaning as for PowderPattern)."""
        return self.y

    @property
    def intensity(self):
        """Intensity 'as measured': with polarization factor p(2θ)."""
        return self.y * p(self.x)

    @property
    def s(self):
        """s = 2 sin(θ)/λ for the main wavelength."""
        return 2.0 * np.sin(np.radians(self.x / 2.0)) / self.wavelength

    def ang2ang(self, required_wavelength):
        """Angles recalculated to another wavelength."""
        if len(self.wavelengths) > 1 and abs(required_wavelength - self.wavelength) > 1e-4:
            warnings.warn("Doublet profile is recalculated to another wavelength: "
                          "the doublet splitting will be wrong. Calculate the profile "
                          "with the wavelength of the experimental pattern.")
        return ang2ang(self.x, self.wavelength, required_wavelength)

    # ------------------------------------------------------------------
    # Output
    # ------------------------------------------------------------------

    def save(self, filename):
        """
        Save two columns: 2θ and intensity WITH polarization factor, so that
        load_pattern(filename).corrected_intensity gives back this profile.
        """
        np.savetxt(filename, np.column_stack([self.x, self.intensity]))
        print(f"Rietveld profile saved to {filename}")

    def view(self):
        """Plot the profile and positions of reflections."""
        fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
        ax.plot(self.x, self.y, color="tab:red", label="Rietveld profile")

        y_tick = -0.03 * np.max(self.y)
        tth = self.reflections["two_theta"]
        inside = (tth >= self.x[0]) & (tth <= self.x[-1])
        ax.plot(tth[inside], np.full(inside.sum(), y_tick), "|", color="black", ms=10)

        size = "no size broadening" if not self.crystallite_size else f"D = {self.crystallite_size:.0f} Å"
        ax.set_title(f"λ = {self.wavelength} Å, {size}")
        ax.set_xlabel(r"$2\theta$, deg")
        ax.set_ylabel("Intensity, e.u. per unit cell")
        ax.set_xlim(self.x[0], self.x[-1])
        ax.minorticks_on()
        ax.legend()
        plt.show()

