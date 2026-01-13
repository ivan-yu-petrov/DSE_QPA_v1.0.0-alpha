import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
import pandas as pd

from src.core.diffraction_pattern_tools import  cut_data, lp, pol5, displacement, rp, rwp, xmac_mix, ang2s
from src.core.particle_distribution import lognormal_distribution, average
from pathlib import Path

import math

# -----------------------------------------------------------------------------
# Uploading the required data
# -----------------------------------------------------------------------------

current_dir = Path(__file__).parent
project_root = current_dir.parent.parent

dir_of_atomic_form_factors = Path(project_root / "data/resources/atomic form factors.csv")
atomic_form_factors = pd.read_csv(dir_of_atomic_form_factors)

dir_of_inc_scat = Path(project_root / "data/resources/Incoherent scattering.xlsx")
inc_scat = pd.read_excel(dir_of_inc_scat)

dir_of_periodic_table = Path(project_root / "data/resources/Periodic Table of Elements.csv")
periodic_table = pd.read_csv(dir_of_periodic_table)

# -----------------------------------------------------------------------------
# Atomic scattering form factors and Compton scattering
# -----------------------------------------------------------------------------

def gauss(s_vector, a_i, b_i):
    """
    Gaussian term used in atomic scattering factor parameterization.
    """
    return a_i * np.exp(-b_i * (s_vector / (2 * np.pi)) ** 2)


def aff(s_vector, a1, b1, a2, b2, a3, b3, a4, b4, c):
    """
    Atomic form factor approximation as a sum of Gaussian terms.
    """
    return (
        gauss(s_vector, a1, b1)
        + gauss(s_vector, a2, b2)
        + gauss(s_vector, a3, b3)
        + gauss(s_vector, a4, b4)
        + c
    )


def f2(s_vector, chem_formula):
    """
    Squared atomic form factor averaged over chemical composition.
    """
    curve = np.zeros(len(s_vector))

    for atom, frac in chem_formula.items():
        atom_par = list(
            atomic_form_factors.loc[
                atomic_form_factors["Element"] == atom
            ].values[0][1:]
        )
        curve += frac * aff(s_vector, *atom_par) ** 2

    return curve


def inc_scatter(s, z, a1, b1, a2, b2, a3, b3, a4, b4, a5, b5):
    """
    Incoherent (Compton) scattering contribution.
    """
    return (
        z
        - gauss(s, a1, b1)
        - gauss(s, a2, b2)
        - gauss(s, a3, b3)
        - gauss(s, a4, b4)
        - gauss(s, a5, b5)
    )


def inc_intensity(s, chem_formula):
    """
    Incoherent scattering intensity averaged over chemical composition.
    """
    curve = np.zeros(len(s))

    for atom, frac in chem_formula.items():
        atom_par = list(
            inc_scat.loc[inc_scat["Element"] == atom].values[0][1:12]
        )
        incoherent_part = inc_scatter(s, *atom_par)
        curve += frac * incoherent_part

    return curve


def f2s2(s_vector, chem_formula):
    """
    s^2-weighted squared atomic form factor.
    """
    curve = np.zeros(len(s_vector))

    for atom, frac in chem_formula.items():
        atom_par = list(
            atomic_form_factors.loc[
                atomic_form_factors["Element"] == atom
            ].values[0][1:]
        )
        curve += frac * aff(s_vector, *atom_par) ** 2 * s_vector ** 2

    return curve


def f2s2_inc(s_vector, chem_formula):
    """
    s^2-weighted sum of coherent and incoherent scattering contributions.
    """
    curve = np.zeros(len(s_vector))

    for atom, frac in chem_formula.items():
        atom_par = list(
            atomic_form_factors.loc[
                atomic_form_factors["Element"] == atom
            ].values[0][1:]
        )
        coherent_part = aff(s_vector, *atom_par) ** 2

        atom_par = list(
            inc_scat.loc[inc_scat["Element"] == atom].values[0][1:12]
        )
        incoherent_part = inc_scatter(s_vector, *atom_par)

        curve += frac * (coherent_part + incoherent_part)

    return curve


# -----------------------------------------------------------------------------
# Calculation of compositional units
# -----------------------------------------------------------------------------

def cm_calc(s, intensity, chem_formula):
    """
    Calculation of compositional unit (CM) without incoherent scattering.
    """
    gas_curve = f2s2(s, chem_formula)

    integral_gas = np.trapz(gas_curve, s)
    integral_exp = np.trapz(intensity * s ** 2, s)

    return integral_exp / integral_gas


def cm_calc_inc(s, intensity, chem_formula):
    """
    Calculation of compositional unit (CM) including incoherent scattering.
    """
    gas_curve = f2s2_inc(s, chem_formula)

    integral_gas = np.trapz(gas_curve * s ** 2, s)
    integral_exp = np.trapz(intensity * s ** 2, s)

    return integral_exp / integral_gas


# -----------------------------------------------------------------------------
# Mass fraction calculation
# -----------------------------------------------------------------------------

def relative_weight(atom, chem_formula):
    """
    Relative atomic weight contribution in a chemical formula.
    """
    atoms = []
    counts = []

    for at, count in chem_formula.items():
        atoms.append(at)
        counts.append(count)

    atomic_weight = list(
        periodic_table.loc[
            periodic_table["Symbol"] == atom
        ].values
    )[0][3]

    return chem_formula[atom] / sum(counts) * atomic_weight


def calc_sum_wl(chem_formula):
    """
    Weighted sum of atomic masses for a chemical formula.
    """
    sum_wl_value = 0.0

    for atom, frac in chem_formula.items():
        atomic_weight = list(
            periodic_table.loc[
                periodic_table["Symbol"] == atom
            ].values
        )[0][3]
        sum_wl_value += frac * atomic_weight

    return sum_wl_value


def frac_by_wt(atom, chem_formula):
    """
    Mass fraction of an element in a chemical formula.
    """
    fractions = [
        count
        * list(
            periodic_table.loc[
                periodic_table["Symbol"] == atom
            ].values
        )[0][3]
        for atom, count in chem_formula.items()
    ]

    atomic_weight = list(
        periodic_table.loc[
            periodic_table["Symbol"] == atom
        ].values
    )[0][3]

    return chem_formula[atom] * atomic_weight / sum(fractions)


def get_wl(wl_dict, key):
    """
    Extract mass fraction value from a dictionary.
    """
    return float(wl_dict[key])


# -----------------------------------------------------------------------------
# Error propagation for mass fraction determination
# -----------------------------------------------------------------------------

def error_calc(number, wl_list, cm_list, cm_error_list):
    """
    Error propagation for multiphase mass fraction calculation.
    """
    sum_cml_sum_wl = sum([wl_list[i] * cm_list[i] for i in range(len(wl_list))])
    sum_cml_sum_wl_squared = sum_cml_sum_wl ** 2
    wl = wl_list[number]

    first_term = []
    for i in range(len(wl_list)):
        if i != number:
            first_term.append((wl_list[i] * cm_list[number] * cm_error_list[i]) ** 2)
    second_term = (sum_cml_sum_wl - wl_list[number] * cm_list[number]) ** 2 * cm_error_list[number] ** 2
    return wl / sum_cml_sum_wl_squared * (sum(first_term) + second_term) ** 0.5

# -----------------------------------------------------------------------------
# Auxiliary functions
# -----------------------------------------------------------------------------


def format_with_error(value: float, error: float) -> str:
    """
    Formats a value with its uncertainty in the form 'value±uncertainty'
    with proper rounding according to metrology rules.

    Rules:
    1. Uncertainty is rounded to 1-2 significant figures
    2. Value is rounded to the same decimal place as the uncertainty
    """

    # Validate input
    if error <= 0:
        raise ValueError("Uncertainty must be a positive number")

    # If uncertainty is too small (less than machine epsilon)
    if error < 1e-15:
        return f"{value:.2e} ± 0"

    # 1. Determine the order of magnitude of the uncertainty
    if error == 0:
        return f"{value}"

    # 2. Round uncertainty to 1-2 significant figures
    # Determine the order of magnitude
    order = math.floor(math.log10(error))

    # Determine how many significant figures to keep (1 or 2)
    # Usually keep 1 significant figure if the first digit is 1 or 2
    # and 2 significant figures in other cases
    first_digit = int(error / (10 ** order))

    if first_digit in [1, 2]:
        # Keep 1 significant figure
        sig_figures = 1
    else:
        # Keep 2 significant figures
        sig_figures = 2

    # Round the uncertainty
    rounded_error = round(error, sig_figures - 1 - order)

    # 3. Round the value to the same decimal place as the uncertainty
    decimal_places = max(0, -order + sig_figures - 1) if order < 0 else 0
    rounded_value = round(value, decimal_places)

    # 4. Format the output
    # Determine if scientific notation is needed
    if abs(value) >= 1e4 or (abs(value) > 0 and abs(value) < 1e-3):
        # Use scientific notation
        exp_order_value = math.floor(math.log10(abs(value))) if value != 0 else 0
        exp_order_error = math.floor(math.log10(error))

        # Convert to the same order
        factor = 10 ** exp_order_value
        value_normalized = value / factor
        error_normalized = error / factor

        # Round normalized error
        first_digit_norm = int(error_normalized / (10 ** (exp_order_error - exp_order_value)))
        if first_digit_norm in [1, 2]:
            sig_figures_norm = 1
        else:
            sig_figures_norm = 2

        decimal_places_norm = max(0, -(exp_order_error - exp_order_value) + sig_figures_norm - 1)
        if exp_order_error - exp_order_value >= 0:
            decimal_places_norm = 0

        rounded_value_norm = round(value_normalized, decimal_places_norm)
        rounded_error_norm = round(error_normalized, decimal_places_norm)

        return f"({rounded_value_norm:.{decimal_places_norm}f} ± {rounded_error_norm:.{decimal_places_norm}f})×10^{exp_order_value}"
    else:
        # Regular notation
        # Remove trailing zeros for uncertainty
        error_str = f"{rounded_error:.{decimal_places}f}".rstrip('0').rstrip('.')
        value_str = f"{rounded_value:.{decimal_places}f}".rstrip('0').rstrip('.')

        return f"{value_str} ± {error_str}"

# -----------------------------------------------------------------------------
# Functions required for model fitting
# -----------------------------------------------------------------------------

def theta_shift(deg, alpha):
    """
    Correction of diffraction angle due to lattice parameter mismatch.

    Parameters
    ----------
    deg : float or ndarray
        Diffraction angle in degrees (2θ).
    alpha : float
        Lattice scaling factor.

    Returns
    -------
    float or ndarray
        Corrected diffraction angle in degrees.
    """
    return np.degrees(
        2.0 * np.arcsin(np.sin(np.radians(deg / 2.0)) * alpha)
    )


# -----------------------------------------------------------------------------
# Classes required for fitting and mass fraction calculation
# -----------------------------------------------------------------------------

class ExpProfileOptimizer:
    """
    Optimization of an experimental diffraction pattern of a mixture
    as a linear combination of experimental reference diffraction profiles.
    """

    def __init__(
        self,
        mix_pattern,
        exp_ref_prof_1,
        exp_ref_prof_2,
        shift=None,
        goniometer_radius=225,
    ):
        self.mix_pattern = mix_pattern
        self.exp_ref_prof_1 = exp_ref_prof_1
        self.exp_ref_prof_2 = exp_ref_prof_2
        self.shift = shift
        self.goniometer_radius = goniometer_radius

        self.fit_results = {
            "x": [],
            "y": [],
            "y_calc": [],
            "y_bkg": [],
            "chem_formula": [{}, {}],
            "s": [],
            "reference_profiles": [[], []],
            "density": [None, None],
            "mu": [None, None],
            "scale_factor": [None, None],
            "scale_factor_error": [None, None],
            "rp_value": None,
            "rwp_value": None,
            "rp_value_bg": None,
            "rwp_value_bg": None,
        }

    def fit(self):
        """
        Fit the experimental mixture pattern using two reference profiles.
        """

        # Cut experimental data to the selected angular range
        x, y = cut_data(
            self.mix_pattern.x,
            self.mix_pattern.y,
            self.mix_pattern.down_limit,
            self.mix_pattern.up_limit,
        )

        # Interpolation of reference profiles
        spl_1 = CubicSpline(
            self.exp_ref_prof_1.ang2ang(self.mix_pattern.wavelength),
            self.exp_ref_prof_1.corrected_intensity,
        )
        spl_2 = CubicSpline(
            self.exp_ref_prof_2.ang2ang(self.mix_pattern.wavelength),
            self.exp_ref_prof_2.corrected_intensity,
        )

        # Model function to be refined
        def model_curve(
            x: np.ndarray,
            scale_factor_1: float,
            scale_factor_2: float,
            a0: float,
            a1: float,
            a2: float,
            a3: float,
            a4: float,
            a5: float,
            zero_shift: float,
        ) -> np.ndarray:

            background_params = [a0, a1, a2, a3, a4, a5]
            displaced_x = displacement(
                x, zero_shift, self.goniometer_radius
            )

            return (
                lp(x)
                * (
                    spl_1(displaced_x) * scale_factor_1
                    + spl_2(displaced_x) * scale_factor_2
                )
                + pol5(x, *background_params)
            )

        # Curve fitting
        upper_bounds = [
            np.inf,
            np.inf,
            np.inf,
            np.inf,
            np.inf,
            np.inf,
            np.inf,
            np.inf,
            1,
        ]

        lower_bounds = [
            0,
            0,
            -np.inf,
            -np.inf,
            -np.inf,
            -np.inf,
            -np.inf,
            -np.inf,
            -1,
        ]

        popt, pcov = curve_fit(
            model_curve,
            x,
            y,
            bounds=(lower_bounds, upper_bounds),
        )

        # Parameter uncertainties
        variances = np.diagonal(pcov)
        sigma_list = [np.sqrt(v) * 3 for v in variances]  # 99% confident interval

        # Calculated intensities
        y_calc = model_curve(x, *popt)
        y_bkg = pol5(x, *popt[2:8])

        # Reliability factors
        rp_value = rp(y_calc, y) * 100.0
        rwp_value = rwp(y_calc, y) * 100.0

        rp_value_bg = rp(y_calc - y_bkg, y - y_bkg) * 100.0
        rwp_value_bg = rwp(y_calc - y_bkg, y - y_bkg) * 100.0

        # Store results for visualization
        self.fit_results["x"] = x
        self.fit_results["y"] = y
        self.fit_results["y_calc"] = y_calc
        self.fit_results["y_bkg"] = y_bkg
        self.fit_results["reference_profiles"] = [
            lp(x) * spl_1(x) * popt[0],
            lp(x) * spl_2(x) * popt[1],
        ]
        self.fit_results["corrected_reference_profiles"] = [
            spl_1(x) * popt[0],
            spl_2(x) * popt[1],
        ]

        self.fit_results["rp_value"] = rp_value
        self.fit_results["rwp_value"] = rwp_value
        self.fit_results["rp_value_bg"] = rp_value_bg
        self.fit_results["rwp_value_bg"] = rwp_value_bg

        # Data for quantitative analysis
        self.fit_results["s"] = ang2s(
            x, self.mix_pattern.wavelength
        )
        self.fit_results["scale_factor"] = [popt[0], popt[1]]
        self.fit_results["scale_factor_error"] = [
            sigma_list[0],
            sigma_list[1],
        ]
        self.fit_results["density"] = [
            self.exp_ref_prof_1.density,
            self.exp_ref_prof_2.density,
        ]
        self.fit_results["chem_formula"] = [
            self.exp_ref_prof_1.chem_formula,
            self.exp_ref_prof_2.chem_formula,
        ]

    def view(self):
        """
        Plot experimental and calculated diffraction patterns.
        """
        plt.plot(
            self.fit_results["x"],
            self.fit_results["y"],
            "+",
            color="tab:blue",
            label=r"$I_{\mathrm{exp}}$",
        )
        plt.plot(
            self.fit_results["x"],
            self.fit_results["y_calc"],
            color="tab:red",
            label=r"$I_{\mathrm{calc}}$",
        )

        plt.fill_between(
            self.fit_results["x"],
            self.fit_results["reference_profiles"][0],
            alpha=0.5,
            label="Reference 1",
        )
        plt.fill_between(
            self.fit_results["x"],
            self.fit_results["reference_profiles"][1],
            alpha=0.5,
            label="Reference 2",
        )

        plt.legend()
        plt.xlabel(r"$2\theta$, deg")
        plt.ylabel("Intensity, a.u.")
        plt.minorticks_on()
        plt.ticklabel_format(
            axis="y", style="sci", scilimits=(-1, 1)
        )
        plt.xlim(
            np.min(self.fit_results["x"]),
            np.max(self.fit_results["x"]),
        )

        plt.show()

    def get_results(self):
        """
        Return fitting results as a dictionary.
        """
        return self.fit_results


class CalcProfileOptimizer:
    """
    Optimization of a calculated diffraction pattern of a mixture
    using linear combinations of size-distributed phase profiles.
    """

    def __init__(
        self,
        mix_pattern,
        lin_comb_1,
        sizes_1,
        pars_1,
        lin_comb_2,
        sizes_2,
        pars_2,
        shift=None,
        goniometer_radius=225,
    ):
        super().__init__()
        self.mix_pattern = mix_pattern

        # Phase 1
        self.lin_comb_1 = lin_comb_1
        self.sizes_1 = sizes_1
        self.pars_1 = pars_1

        # Phase 2
        self.lin_comb_2 = lin_comb_2
        self.sizes_2 = sizes_2
        self.pars_2 = pars_2

        self.shift = shift
        self.goniometer_radius = goniometer_radius

        self.fit_results = {
            "x": [],
            "y": [],
            "y_calc": [],
            "y_bkg": [],
            "chem_formula": [{}, {}],
            "s": [],
            "reference_profiles": [[], []],
            "density": [None, None],
            "mu": [None, None],
            "sigma": [None, None],
            "average": [None, None],
            "scale_factor": [None, None],
            "scale_factor_error": [None, None],
            "rp_value": None,
            "rwp_value": None,
            "rp_value_bg": None,
            "rwp_value_bg": None,
        }

    def fit(self, p0=None):
        """
        Fit the experimental diffraction pattern using two calculated
        size-distributed phase profiles.
        """

        # Cut experimental data to the selected angular range
        x, y = cut_data(
            self.mix_pattern.x,
            self.mix_pattern.y,
            self.mix_pattern.down_limit,
            self.mix_pattern.up_limit,
        )


        # Model function to be refined
        def model_curve(
            x: np.ndarray,
            zero_shift: float,
            scale_factor_1: float,
            mu_1: float,
            sigma_1: float,
            scale_factor_2: float,
            mu_2: float,
            sigma_2: float,
            a0: float,
            a1: float,
            a2: float,
            a3: float,
            a4: float,
            a5: float,
        ) -> np.ndarray:

            background_params = [a0, a1, a2, a3, a4, a5]

            return (
                scale_factor_1
                * self.lin_comb_1(
                    displacement(
                        theta_shift(x, 1),
                        zero_shift,
                        self.goniometer_radius,
                    ),
                    mu_1,
                    sigma_1,
                )
                + scale_factor_2
                * self.lin_comb_2(
                    displacement(
                        theta_shift(x, 1.00039),
                        zero_shift,
                        self.goniometer_radius,
                    ),
                    mu_2,
                    sigma_2,
                )
                + pol5(x, *background_params)
            )

        # Curve fitting bounds
        upper_bounds = [
            10,
            np.inf, 5.0, 1.0,
            np.inf, 5.0, 1.0,
            np.inf, np.inf, np.inf, np.inf, np.inf, np.inf,
        ]

        lower_bounds = [
            -10,
            0.0, 4.0, 0.1,
            0.0, 4.0, 0.1,
            -np.inf, -np.inf, -np.inf, -np.inf, -np.inf, -np.inf,
        ]

        # Initial parameters
        p0 = [
            0.0,
            1e5, 4.0, 0.5,
            1e5, 4.0, 0.5,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ]

        popt, pcov = curve_fit(
            model_curve,
            x,
            y,
            p0=p0,
            bounds=(lower_bounds, upper_bounds),
        )

        # -----------------------------------------------------------------------------
        # Additional refinement using only background parameters and scale factors
        # to estimate uncertainties of the scale factors
        # -----------------------------------------------------------------------------

        def model_curve_2(
                x: np.ndarray,
                scale_factor_1: float,
                scale_factor_2: float,
                a0: float,
                a1: float,
                a2: float,
                a3: float,
                a4: float,
                a5: float,
        ) -> np.ndarray:
            """
            Reduced model function used for uncertainty estimation of scale factors.
            Only background parameters and scale factors are refined, while all other
            parameters are fixed to the values obtained from the full refinement.
            """
            background_params = [a0, a1, a2, a3, a4, a5]

            return model_curve(
                x,
                popt[0],
                scale_factor_1,
                popt[2],
                popt[3],
                scale_factor_2,
                popt[5],
                popt[6],
                *background_params,
            )

        # Initial parameters for the reduced refinement
        p0_2 = [
            popt[1],
            popt[4],
            *popt[7:],
        ]

        # Reduced curve fitting
        popt_2, pcov_2 = curve_fit(
            model_curve_2,
            x,
            y,
            p0=p0_2,
        )

        # Parameter uncertainties
        variances = np.diagonal(pcov_2)
        sigma_list = [np.sqrt(v) * 3 for v in variances] # 99% confident interval


        # Calculated intensities
        y_calc = model_curve(x, *popt)
        y_bkg = pol5(x, *popt[7:])

        # Reliability factors
        rp_value = rp(y_calc, y) * 100.0
        rwp_value = rwp(y_calc, y) * 100.0

        rp_value_bg = rp(y_calc - y_bkg, y - y_bkg) * 100.0
        rwp_value_bg = rwp(y_calc - y_bkg, y - y_bkg) * 100.0

        print(
            f"Reliability factors: "
            f"Rp = {rp_value:.2f} %, Rwp = {rwp_value:.2f} %"
        )
        print(
            f"Reliability factors (background subtracted): "
            f"Rp = {rp_value_bg:.2f} %, Rwp = {rwp_value_bg:.2f} %"
        )

        # Extract refined parameters
        scale_factor_1, mu_1, sigma_1 = popt[1:4]
        scale_factor_2, mu_2, sigma_2 = popt[4:7]

        # Reference profiles for quantitative analysis
        lp_contribution = lp(x)

        reference_profile_1 = (
            scale_factor_1 * self.lin_comb_1(x, mu_1, sigma_1)
        )
        reference_profile_2 = (
            scale_factor_2 * self.lin_comb_2(x, mu_2, sigma_2)
        )

        corrected_reference_profile_1 = (
            reference_profile_1 / lp_contribution
        )
        corrected_reference_profile_2 = (
            reference_profile_2 / lp_contribution
        )

        # Store results
        self.fit_results["x"] = x
        self.fit_results["y"] = y
        self.fit_results["y_calc"] = y_calc
        self.fit_results["y_bkg"] = y_bkg
        self.fit_results["reference_profiles"] = [
            reference_profile_1,
            reference_profile_2,
        ]
        self.fit_results["mu"] = [mu_1, mu_2]
        self.fit_results["sigma"] = [sigma_1, sigma_2]
        self.fit_results["average"] = [
            average(mu_1, sigma_1),
            average(mu_2, sigma_2),
        ]
        self.fit_results["rp_value"] = rp_value
        self.fit_results["rwp_value"] = rwp_value
        self.fit_results["rp_value_bg"] = rp_value_bg
        self.fit_results["rwp_value_bg"] = rwp_value_bg
        self.fit_results["pcov"] = pcov_2

        # Quantitative analysis data
        self.fit_results["s"] = ang2s(
            x, self.mix_pattern.wavelength
        )
        self.fit_results["scale_factor"] = [
            popt[1],
            popt[4],
        ]
        self.fit_results["scale_factor_error"] = [
            sigma_list[0],
            sigma_list[1],
        ]
        self.fit_results["corrected_reference_profiles"] = [
            corrected_reference_profile_1,
            corrected_reference_profile_2,
        ]
        self.fit_results["density"] = [
            self.pars_1["density"],
            self.pars_2["density"],
        ]
        self.fit_results["chem_formula"] = [
            self.pars_1["chem_formula"],
            self.pars_2["chem_formula"],
        ]

    def view(self):
        """
        Visualize fitting results and particle size distributions.
        """
        plt.style.use("default")

        fig = plt.figure(figsize=(6, 6), layout="constrained")

        figure_grid = [
            ["XRD", "XRD"],
            ["XRD", "XRD"],
            ["XRD", "XRD"],
            ["XRD", "XRD"],
            ["DIFF", "DIFF"],
            ["SIZE1", "SIZE2"],
            ["SIZE1", "SIZE2"],
            ["SIZE1", "SIZE2"],
        ]

        axs = fig.subplot_mosaic(figure_grid)

        colors = ["tab:blue", "tab:orange"]

        # Main diffraction pattern
        ax1 = axs["XRD"]
        ax1.plot(
            self.fit_results["x"],
            self.fit_results["y"],
            "+",
            color="tab:blue",
            label=r"$I_{\mathrm{exp}}$",
        )
        ax1.plot(
            self.fit_results["x"],
            self.fit_results["y_calc"],
            color="tab:red",
            label=r"$I_{\mathrm{calc}}$",
        )

        ax1.fill_between(
            self.fit_results["x"],
            self.fit_results["reference_profiles"][0],
            0,
            alpha=0.25,
            color=colors[0],
            label=self.pars_1["name"],
        )
        ax1.fill_between(
            self.fit_results["x"],
            self.fit_results["reference_profiles"][1],
            0,
            alpha=0.25,
            color=colors[1],
            label=self.pars_2["name"],
        )

        ax1.set_title(
            f"Best fit: Rp = {self.fit_results['rp_value_bg']:.2f}%"
        )
        ax1.legend(ncol=2)
        ax1.set_xlabel(r"$2\theta$, deg")
        ax1.set_ylabel("Intensity, a.u.")
        ax1.minorticks_on()
        ax1.set_xlim(
            np.min(self.fit_results["x"]),
            np.max(self.fit_results["x"]),
        )

        # Difference curve
        ax2 = axs["DIFF"]
        ax2.sharex(ax1)
        ax2.plot(
            self.fit_results["x"],
            self.fit_results["y"]
            - self.fit_results["y_calc"],
            color="tab:grey",
        )
        ax2.axhline(y=0, color="black", alpha=0.5)
        ax2.set_xlabel(r"$2\theta$, deg")
        ax2.set_ylabel(r"$I_{\mathrm{exp}} - I_{\mathrm{calc}}$")
        ax2.minorticks_on()

        # Particle size distributions
        sizes = np.linspace(1, 1e3, 10000)

        # Phase 1
        ax3 = axs["SIZE1"]
        delta_1 = self.sizes_1[1] - self.sizes_1[0]
        ax3.bar(
            self.sizes_1,
            lognormal_distribution(
                self.sizes_1,
                self.fit_results["mu"][0],
                self.fit_results["sigma"][0],
            ),
            alpha=0.2,
            width=delta_1 * 0.9,
            color=colors[0],
        )
        ax3.plot(
            sizes,
            lognormal_distribution(
                sizes,
                self.fit_results["mu"][0],
                self.fit_results["sigma"][0],
            ),
            color=colors[0],
        )
        ax3.set_title(
            f"{self.pars_1['name']}, "
            f"<d> = {self.fit_results['average'][0]:.0f} Å"
        )
        ax3.set_xlabel("Size, Å")
        ax3.set_ylabel("Probability")
        ax3.set_xlim(min(self.sizes_1) - delta_1 / 2, max(self.sizes_1) + delta_1 / 2)
        ax3.ticklabel_format(
            axis="y", style="sci", scilimits=(-1, 1)
        )
        ax3.minorticks_on()

        # Phase 2
        ax4 = axs["SIZE2"]
        delta_2 = self.sizes_2[1] - self.sizes_2[0]
        ax4.bar(
            self.sizes_2,
            lognormal_distribution(
                self.sizes_2,
                self.fit_results["mu"][1],
                self.fit_results["sigma"][1],
            ),
            alpha=0.2,
            width=delta_2 * 0.9,
            color=colors[1],
        )
        ax4.plot(
            sizes,
            lognormal_distribution(
                sizes,
                self.fit_results["mu"][1],
                self.fit_results["sigma"][1],
            ),
            color=colors[1],
        )
        ax4.set_title(
            f"{self.pars_2['name']}, "
            f"<d> = {self.fit_results['average'][1]:.0f} Å"
        )
        ax4.set_xlabel("Size, Å")
        ax4.set_ylabel("Probability")
        ax4.set_xlim(min(self.sizes_2) - delta_2 / 2, max(self.sizes_2) + delta_2 / 2)
        ax4.ticklabel_format(
            axis="y", style="sci", scilimits=(-1, 1)
        )
        ax4.minorticks_on()

        plt.show()


    def get_results(self):
        """
        Return fitting results as a dictionary.
        """
        return self.fit_results



class WeightFractionCalculator:
    """
    Calculation of phase weight fractions using scale factors obtained
    from diffraction profile fitting.
    """

    def __init__(self, config_dict, compton_scattering=True):
        super().__init__()
        self.phase_amount = 2
        self.config_dict = config_dict
        self.qpa_results = {}
        self.compton_scattering = compton_scattering

    def calc_mass_frac(self):
        """
        Calculate weight fractions of phases and their uncertainties.
        """

        cm_list = []
        sum_wl_list = []

        # Calculation of normalization constants
        for i in range(self.phase_amount):

            # Extract s-vector and corrected reference profile
            s = self.config_dict["s"]
            intensity_s = self.config_dict["corrected_reference_profiles"][i]

            # Compositional unit (CM) calculation
            if self.compton_scattering:
                cm = cm_calc(
                    s,
                    intensity_s,
                    self.config_dict["chem_formula"][i],
                )
            else:
                cm = cm_calc_inc(
                    s,
                    intensity_s,
                    self.config_dict["chem_formula"][i],
                )

            cm_list.append(cm)

            # Calculation of weighted atomic mass sum
            sum_wl = calc_sum_wl(self.config_dict["chem_formula"][i])
            sum_wl_list.append(sum_wl)

        # Weight fraction calculation
        weight_list = []
        denominator = [
            cm_list[i] * sum_wl_list[i]
            for i in range(len(cm_list))
        ]

        for i in range(self.phase_amount):
            weight = (
                cm_list[i] * sum_wl_list[i] / sum(denominator)
            )
            weight_list.append(float(weight))

        # Error propagation for weight fractions
        cm_error_list = []
        for i in range(self.phase_amount):
            cm_error = (
                self.config_dict["scale_factor_error"][i]
                * cm_list[i]
                / self.config_dict["scale_factor"][i]
            )
            cm_error_list.append(cm_error)

        weight_error_list = []
        for i in range(self.phase_amount):
            error = error_calc(
                i,
                sum_wl_list,
                cm_list,
                cm_error_list,
            )
            weight_error_list.append(error)

        # Output results
        for i in range(self.phase_amount):
            print(
                f"Weight fraction of phase {i + 1}: "
                f"{format_with_error(weight_list[i], weight_error_list[i])}"
            )

