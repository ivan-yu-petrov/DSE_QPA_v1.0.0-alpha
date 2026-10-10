import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import pandas as pd
from numpy.polynomial.chebyshev import chebval

from .diffraction_pattern_tools import  cut_data, lp, p, pol5, displacement, rp, rwp, xmac_mix, ang2s
from .particle_distribution import lognormal_distribution, average
from pathlib import Path
from scipy.interpolate import interp1d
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

    integral_gas = np.trapezoid(gas_curve, s)
    integral_exp = np.trapezoid(intensity * s ** 2, s)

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

# 'experimental' -- PowderPattern, 'rietveld' -- RietveldProfile,
# 'calculated' -- DSE linear combination
PROFILE_TYPES = ('experimental', 'rietveld')
PHASE_TYPES = PROFILE_TYPES + ('calculated',)

class ProfileOptimizer:

    def __init__(self,
                 mix_pattern,
                 phases,
                 bkg_degree=5,
                 goniometer_radius=225,
                 initial_zero_shift=0.0):
        """
        Parameters
        ----------
        mix_pattern : PowderPattern
            Experimental diffraction pattern of the mixture.
        phases : list of dict
            A list of dictionaries describing each phase.
            See the comments for an example of the dictionary structure.
        bkg_degree : int
            Degree of the Chebyshev polynomial used for the background.
        goniometer_radius : float
            Goniometer radius (used for sample displacement correction).
        initial_zero_shift : float
            Initial value of the zero shift.
        """
        self.mix_pattern = mix_pattern
        self.phases = phases
        self.bkg_degree = bkg_degree
        self.goniometer_radius = goniometer_radius
        self.initial_zero_shift = initial_zero_shift

        # Preparation of experimental data for the mixture
        self.x, self.y = cut_data(
            self.mix_pattern.x,
            self.mix_pattern.y,
            self.mix_pattern.down_limit,
            self.mix_pattern.up_limit,
        )

        # Normalize the X-axis for Chebyshev polynomials (from -1 to 1)
        self.x_min, self.x_max = np.min(self.x), np.max(self.x)

        for phase in self.phases:
            if phase['type'] not in PHASE_TYPES:
                raise ValueError(f"Unknown phase type '{phase['type']}'. Use one of {PHASE_TYPES}")
        
        # Precompute splines for experimental reference patterns
        for phase in self.phases:
            # Iterate over all phases and select the experimental ones
            if phase['type'] in PROFILE_TYPES:
                prof = phase['profile']
                # Add the spline to the phase dictionar
                phase['spline'] = interp1d(
                    prof.ang2ang(self.mix_pattern.wavelength),
                    prof.corrected_intensity,
                    kind='cubic',
                    bounds_error=False,
                    fill_value=0.0
                )

        # Gemeral dict of results
        self.fit_results = {
                            "x": self.x,
                            "y": self.y,
                            "y_calc": [],
                            "y_bkg": [],
                            "s": ang2s(self.x, self.mix_pattern.wavelength),
                            "reference_profiles": [],
                            "corrected_reference_profiles": [],
                            "scale_factor": [],
                            "scale_factor_error": [],
                            "chem_formula": [ph["chem_formula"] for ph in self.phases],
                            "density": [ph["density"] for ph in self.phases],
                            "rp_value": None,
                            "rwp_value": None,
                            "rp_value_bg": None,
                            "rwp_value_bg": None,
                            }

    def _normalize_x(self, x):
            """Normalize angles for numerical stability of Chebyshev polynomials."""
            return (2 * x - (self.x_max + self.x_min)) / (self.x_max - self.x_min)

    # method for creating of initial guess and biubds
    def _build_params(self):
        """Assemble initial parameters and their bounds into flat arrays for curve_fit."""
        p0 = [self.initial_zero_shift] # fist parameter
        lower_bounds = [-1.0]  # Граница для zero_shift
        upper_bounds = [1.0]

        self.param_indices = []
        idx = 1

        # Calculating of spectrum height for initial guess if scale factor
        mix_amplitude = np.max(self.y) - np.min(self.y)

        for phase in self.phases:
            # if experimental: scale factor, alpha
            # if DSE: scale factor, alpha, mu, sigma
            n_params = 2 if phase['type'] in PROFILE_TYPES else 4
            self.param_indices.append((idx, idx + n_params))

            # Copy the initial parameters provided by the user
            phase_p0 = list(phase['p0'])

            # Automatic scale factor estimation
            if phase['type'] in PROFILE_TYPES:
                alpha_init = phase_p0[1]
                dummy_x = theta_shift(self.x, alpha_init)
                phase_max_intensity = np.max(phase['spline'](dummy_x))

            elif phase['type'] == 'calculated':
                mu_init, sigma_init, alpha_init = phase_p0[1], phase_p0[2], phase_p0[3]
                dummy_x = theta_shift(self.x, alpha_init)
                phase_max_intensity = np.max(phase['lin_comb'](dummy_x, mu_init, sigma_init))

            # initial guess for scale factor
            if phase_max_intensity > 0:
                estimated_scale = mix_amplitude / phase_max_intensity
                # Multiply by 0.5, assuming that the phase is not the only component
                phase_p0[0] = estimated_scale * 0.5


            p0.extend(phase_p0)
            lower_bounds.extend(phase['bounds'][0])
            upper_bounds.extend(phase['bounds'][1])

            idx += n_params

        # Background parameters (Chebyshev)
        self.bkg_idx = (idx, idx + self.bkg_degree + 1)
        p0.extend([0.0] * (self.bkg_degree + 1))

        lower_bounds.extend([-np.inf] * (self.bkg_degree + 1))
        upper_bounds.extend([np.inf] * (self.bkg_degree + 1))

        return p0, (lower_bounds, upper_bounds)

    def model_curve(self, x, *params):
            """Universal spectrum modeling function."""
            zero_shift = params[0]
            y_calc = np.zeros_like(x)
            p_contribution = p(x)

            for i, phase in enumerate(self.phases):
                start, end = self.param_indices[i]
                phase_params = params[start:end]

                if phase['type'] in PROFILE_TYPES:
                    scale, alpha = phase_params
                    shifted_x = theta_shift(x, alpha)
                    displaced_x = displacement(shifted_x, zero_shift, self.goniometer_radius)
                    y_calc += p_contribution * scale * phase['spline'](displaced_x)

                elif phase['type'] == 'calculated':
                    scale, mu, sigma, alpha = phase_params
                    shifted_x = theta_shift(x, alpha)
                    displaced_x = displacement(shifted_x, zero_shift, self.goniometer_radius)
                    y_calc += scale * phase['lin_comb'](displaced_x, mu, sigma)

            # Add the background using Chebyshev polynomials
            bkg_params = params[self.bkg_idx[0]:self.bkg_idx[1]]
            y_calc += chebval(self._normalize_x(x), bkg_params)

            return y_calc

    def fit(self):
            p0, bounds = self._build_params()

            # Main fit
            popt, pcov = curve_fit(
                                    self.model_curve,
                                    self.x,
                                    self.y,
                                    p0=p0,
                                    bounds=bounds
                                    )


            # Reduced fit (scale factors and background only) for error estimation
            scale_indices = [idx[0] for idx in self.param_indices]

            def model_curve_reduced(x, *reduced_params):
                full_params = np.copy(popt)
                for i, s_idx in enumerate(scale_indices):
                    full_params[s_idx] = reduced_params[i]
                full_params[self.bkg_idx[0]:self.bkg_idx[1]] = reduced_params[len(scale_indices):]
                return self.model_curve(x, *full_params)

            p0_red = [popt[i] for i in scale_indices] + list(popt[self.bkg_idx[0]:self.bkg_idx[1]])
            popt_red, pcov_red = curve_fit(model_curve_reduced, self.x, self.y, p0=p0_red)

            variances = np.diagonal(pcov_red)
            scale_errors = [np.sqrt(variances[i]) * 3 for i in range(len(scale_indices))]


            # Save results
            y_calc = self.model_curve(self.x, *popt)
            bkg_params = popt[self.bkg_idx[0]:self.bkg_idx[1]]
            y_bkg = chebval(self._normalize_x(self.x), bkg_params)

            self.fit_results["y_calc"] = y_calc
            self.fit_results["y_bkg"] = y_bkg

            # R-factor metrics
            self.fit_results["rp_value"] = rp(y_calc, self.y) * 100.0
            self.fit_results["rwp_value"] = rwp(y_calc, self.y) * 100.0
            self.fit_results["rp_value_bg"] = rp(y_calc - y_bkg, self.y - y_bkg) * 100.0
            self.fit_results["rwp_value_bg"] = rwp(y_calc - y_bkg, self.y - y_bkg) * 100.0

            p_contribution = p(self.x)
            zero_shift = popt[0]

            # Extract individual phase profiles
            for i, phase in enumerate(self.phases):
                start, end = self.param_indices[i]
                phase_params = popt[start:end]

                if phase['type'] in PROFILE_TYPES:
                    scale, alpha = phase_params
                    shifted_x = theta_shift(self.x, alpha)
                    displaced_x = displacement(shifted_x, zero_shift, self.goniometer_radius)
                    ref_profile = p_contribution * scale * phase['spline'](displaced_x)

                elif phase['type'] == 'calculated':
                    scale, mu, sigma, alpha = phase_params
                    shifted_x = theta_shift(self.x, alpha)
                    displaced_x = displacement(shifted_x, zero_shift, self.goniometer_radius)
                    ref_profile = scale * phase['lin_comb'](displaced_x, mu, sigma)

                    # Additionally save log-normal distribution parameters (if needed for viewing)
                    phase['fit_mu'] = mu
                    phase['fit_sigma'] = sigma

                self.fit_results["reference_profiles"].append(ref_profile)
                self.fit_results["corrected_reference_profiles"].append(ref_profile / p_contribution)
                self.fit_results["scale_factor"].append(scale)
                self.fit_results["scale_factor_error"].append(scale_errors[i])

    def get_results(self):
            return self.fit_results

    def view(self):
        """
        Universal visualization of fitting results.
        Dynamically adapts to any number of experimental and calculated phases.
        """
        # 1. Count the calculated phases (distribution plots are needed for them)
        calc_phases = [(i, phase) for i, phase in enumerate(self.phases) if phase['type'] == 'calculated']
        n_calc = len(calc_phases)

        # 2. Set up the canvas. The height depends on whether particle distribution plots are present
        fig_height = 6 if n_calc == 0 else 9
        fig = plt.figure(figsize=(8, fig_height), layout="constrained")

        # Создаем сетку: если есть DSE фазы, будет 3 строки, если нет — 2
        if n_calc > 0:
            gs = GridSpec(3, n_calc, figure=fig, height_ratios=[3, 1, 2])
        else:
            gs = GridSpec(2, 1, figure=fig, height_ratios=[3, 1])

        # Color palette for any number of phases (starting from the second color to avoid blue/red)
        colors = plt.cm.tab10.colors


        # TOP PLOT: Main diffraction pattern (spans the entire first row)
        ax_main = fig.add_subplot(gs[0, :])

        # Experimental data and calculated pattern
        ax_main.plot(self.fit_results["x"], self.fit_results["y"], 'o', color='tab:blue', ms=3,
                     label=r'$I_{\mathrm{exp}}$')
        ax_main.plot(self.fit_results["x"], self.fit_results["y_calc"], color='tab:red', label=r'$I_{\mathrm{calc}}$')

        # Background line
        ax_main.plot(self.fit_results["x"], self.fit_results["y_bkg"], '--', color='gray', label='Background')

        # Fill for each phase
        for i, phase in enumerate(self.phases):
            c_idx = (i + 2) % 10  # Сдвиг по палитре
            name = phase.get("name", f"Phase {i + 1}")

            ax_main.fill_between(
                self.fit_results["x"],
                self.fit_results["reference_profiles"][i],
                0,
                alpha=0.25,
                color=colors[c_idx],
                label=name
            )

        ax_main.set_title(f"Best fit: Rwp = {self.fit_results['rwp_value_bg']:.2f}% (background subtracted)")
        ax_main.legend(ncol=max(1, len(self.phases) // 2 + 1))  # Dynamic number of columns in the legend
        ax_main.set_ylabel("Intensity, a.u.")
        ax_main.minorticks_on()
        ax_main.set_xlim(np.min(self.fit_results["x"]), np.max(self.fit_results["x"]))


        # MIDDLE PLOT: Difference curve (spans the entire second row)

        ax_diff = fig.add_subplot(gs[1, :], sharex=ax_main)
        ax_diff.plot(
            self.fit_results["x"],
            self.fit_results["y"] - self.fit_results["y_calc"],
            color="tab:grey"
        )
        ax_diff.axhline(y=0, color="black", alpha=0.5)
        ax_diff.set_xlabel(r"$2\theta$, deg")
        ax_diff.set_ylabel(r"$I_{\mathrm{exp}} - I_{\mathrm{calc}}$")
        ax_diff.minorticks_on()


        # BOTTOM ROW: Particle size distributions (one column for each calculated phase)

        if n_calc > 0:
            sizes_smooth = np.linspace(1, 1000, 2000)  # Dense grid for a smooth curve

            for plot_idx, (phase_idx, phase) in enumerate(calc_phases):
                ax_size = fig.add_subplot(gs[2, plot_idx])
                c_idx = (phase_idx + 2) % 10

                # Extract the fitted parameters
                mu = phase.get('fit_mu', 0)
                sigma = phase.get('fit_sigma', 1)
                avg_d = average(mu, sigma)

                # If the original size array was provided in the dictionary (for the bar chart)
                if 'sizes' in phase:
                    sizes_arr = phase['sizes']
                    # Calculate the bin width for the bars
                    delta = sizes_arr[1] - sizes_arr[0] if len(sizes_arr) > 1 else 10

                    ax_size.bar(
                        sizes_arr,
                        lognormal_distribution(sizes_arr, mu, sigma),
                        alpha=0.25,
                        width=delta * 0.9,
                        color=colors[c_idx]
                    )

                    ax_size.set_xlim(min(sizes_arr) - delta / 2, max(sizes_arr) + delta / 2)

                # Smooth distribution curve
                ax_size.plot(
                    sizes_smooth,
                    lognormal_distribution(sizes_smooth, mu, sigma),
                    color=colors[c_idx]
                )

                name = phase.get("name", f"Phase {phase_idx + 1}")
                ax_size.set_title(f"{name}\n<d> = {avg_d:.0f} Å")
                ax_size.set_xlabel("Size, Å")
                ax_size.set_ylabel("Probability")
                ax_size.ticklabel_format(axis="y", style="sci", scilimits=(-1, 1))
                ax_size.minorticks_on()

        plt.show()

    def save_fit_to_excel(self, filename="fit_results.xlsx"):
        """
        Saves the fitting results (spectra and phase contributions) to an Excel spreadsheet.
        """
        if self.fit_results["y_calc"] is None or len(self.fit_results["y_calc"]) == 0:
            print("Error: You must run the fitting first (the .fit() method)")
            return

        # Main columns
        data = {
            "2Theta": self.fit_results["x"],
            "I_exp": self.fit_results["y"],
            "I_calc": self.fit_results["y_calc"],
            "Background": self.fit_results["y_bkg"],
            "Difference": self.fit_results["y"] - self.fit_results["y_calc"]
        }

        # Add individual contributions from each phase
        for i, (phase, ref_prof) in enumerate(zip(self.phases, self.fit_results["reference_profiles"])):
            name = phase.get("name", f"Phase_{i + 1}")
            data[f"I_{name}"] = ref_prof

        # Create a DataFrame and save it
        df = pd.DataFrame(data)
        df.to_excel(filename, index=False)
        print(f"Fitting results successfully saved to {filename}")


class WeightFractionCalculator:
    """Calculate mass fractions for any number of phases."""

    def __init__(self, config_dict, compton_scattering=True):
        self.config_dict = config_dict
        self.phase_amount = len(self.config_dict["chem_formula"])
        self.compton_scattering = compton_scattering

    def calc_mass_frac(self):
        cm_list = []
        sum_wl_list = []

        for i in range(self.phase_amount):
            s = self.config_dict["s"]
            intensity_s = self.config_dict["corrected_reference_profiles"][i]

            if self.compton_scattering:
                cm = cm_calc(s, intensity_s, self.config_dict["chem_formula"][i])
            else:
                cm = cm_calc_inc(s, intensity_s, self.config_dict["chem_formula"][i])

            cm_list.append(cm)
            sum_wl_list.append(calc_sum_wl(self.config_dict["chem_formula"][i]))

        denominator = [cm_list[i] * sum_wl_list[i] for i in range(self.phase_amount)]
        weight_list = [cm_list[i] * sum_wl_list[i] / sum(denominator) for i in range(self.phase_amount)]

        cm_error_list = [
            self.config_dict["scale_factor_error"][i] * cm_list[i] / self.config_dict["scale_factor"][i]
            for i in range(self.phase_amount)
        ]

        weight_error_list = [
            error_calc(i, sum_wl_list, cm_list, cm_error_list)
            for i in range(self.phase_amount)
        ]

        self.fractions_results = []
        for i in range(self.phase_amount):
            formatted_res = format_with_error(weight_list[i], weight_error_list[i])
            self.fractions_results.append({
                "weight": weight_list[i],
                "error": weight_error_list[i],
                "formatted": formatted_res
            })
            print(f"Phase {i + 1}: {formatted_res}")

    def get_results(self):
        return self.fractions_results

    def save_quant_to_excel(self, phase_names=None, filename="quant_results.xlsx"):
        """
        Saves quantitative XRD results and fitting metrics to an Excel file.
        """
        if not hasattr(self, 'fractions_results'):
            print("Error: You must calculate the fractions first (the .calc_mass_frac() method)")
            return

        if phase_names is None:
            phase_names = [f"Phase_{i + 1}" for i in range(self.phase_amount)]

        # 1. Prepare mass fraction data
        quant_data = []
        for i, res in enumerate(self.fractions_results):
            name = phase_names[i] if i < len(phase_names) else f"Phase_{i + 1}"
            quant_data.append({
                "Phase": name,
                "Weight_Fraction (Absolute)": res["weight"],
                "Error": res["error"],
                "Formatted_Result": res["formatted"],
                "Scale_Factor": self.config_dict["scale_factor"][i],
                "Scale_Factor_Error": self.config_dict["scale_factor_error"][i]
            })

        df_quant = pd.DataFrame(quant_data)

        # 2. Prepare fitting metric data
        metrics_data = {
            "Metric": ["Rp (%)", "Rwp (%)", "Rp_bg_subtracted (%)", "Rwp_bg_subtracted (%)"],
            "Value": [
                self.config_dict.get("rp_value"),
                self.config_dict.get("rwp_value"),
                self.config_dict.get("rp_value_bg"),
                self.config_dict.get("rwp_value_bg")
            ]
        }
        df_metrics = pd.DataFrame(metrics_data)

        # Save to separate sheets in a single Excel file
        with pd.ExcelWriter(filename) as writer:
            df_quant.to_excel(writer, sheet_name="Mass_Fractions", index=False)
            df_metrics.to_excel(writer, sheet_name="Fit_Metrics", index=False)

        print(f"Quantitative analysis results saved to {filename}")



