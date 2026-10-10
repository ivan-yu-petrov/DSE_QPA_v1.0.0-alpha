# -*- coding: utf-8 -*-
"""
XRD Data Processing Utilities
=============================
A collection of functions for processing X-ray diffraction (XRD) data,
including angle conversions, error metrics, and absorption calculations.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import interpolate
import pandas as pd
from pathlib import Path

# -----------------------------------------------------------------------------
# Data Loading and Setup
# -----------------------------------------------------------------------------

# Define paths for data files
current_dir = Path(__file__).parent
project_root = current_dir.parent.parent

# Load periodic table data
periodic_table_path = Path(project_root / "data/resources/Periodic Table of Elements.csv")
periodic_table = pd.read_csv(periodic_table_path)


# -----------------------------------------------------------------------------
# Data Processing Functions
# -----------------------------------------------------------------------------

def cut_data(x, y, deg_min=0, deg_max=180):
    """
    Cut data to a specified angular range.

    Parameters:
    -----------
    x : array-like
        Independent variable (typically angle values)
    y : array-like
        Dependent variable (typically intensity values)
    deg_min : float
        Minimum angle to include (default: 0)
    deg_max : float
        Maximum angle to include (default: 180)

    Returns:
    --------
    tuple
        Two numpy arrays containing cutted x and y data
    """
    x_new, y_new = [], []

    for i in range(len(x)):
        if deg_min <= x[i] <= deg_max:
            x_new.append(x[i])
            y_new.append(y[i])

    return np.array(x_new), np.array(y_new)

def load_data(filepath):
    """
    Load two-column data from a text file.

    Parameters:
    -----------
    filepath : str or Path
        Path to the data file

    Returns:
    --------
    tuple
        Two arrays containing the first and second columns of data
    """
    data = np.loadtxt(filepath)
    return data[:, 0], data[:, 1]

# -----------------------------------------------------------------------------
# Angle and Scattering Vector Conversions
# -----------------------------------------------------------------------------

def ang2s(two_theta, wavelength):
    """
    Convert diffraction angle to scattering vector magnitude (s).

    Parameters:
    -----------
    two_theta : float or array
        Diffraction angle in degrees
    wavelength : float
        X-ray wavelength in angstroms

    Returns:
    --------
    float or array
        Scattering vector magnitude s = 2 sin(θ)/λ
    """
    return 2 * np.sin(np.radians(two_theta / 2)) / wavelength


def s2ang(s, wl):
    """
    Convert scattering vector magnitude to diffraction angle.

    Parameters:
    -----------
    s : float or array
        Scattering vector magnitude
    wl : float
        X-ray wavelength in angstroms

    Returns:
    --------
    float or array
        Diffraction angle 2θ in degrees
    """
    return np.degrees(np.arcsin(s * wl / 2)) * 2


def ang2q(two_theta, wavelength):
    """
    Convert diffraction angle to q-vector.

    Parameters:
    -----------
    two_theta : float or array
        Diffraction angle in degrees
    wavelength : float
        X-ray wavelength in angstroms

    Returns:
    --------
    float or array
        q = 4π sin(θ)/λ
    """
    return 4 * np.pi * np.sin(np.radians(two_theta / 2)) / wavelength


def q2ang(q, wavelength):
    """
    Convert q-vector to diffraction angle.

    Parameters:
    -----------
    q : float or array
    wavelength : float
        X-ray wavelength in angstroms

    Returns:
    --------
    float or array
        Diffraction angle 2θ in degrees
    """
    return np.degrees(np.arcsin(q * wavelength / 4 / np.pi)) * 2


def ang2ang(two_theta, wavelength_old, wavelength_new):
    """
    Convert diffraction angles between different wavelengths.

    Parameters:
    -----------
    two_theta : float or array
        Original diffraction angle in degrees
    wavelength_old : float
        Original X-ray wavelength in angstroms
    wavelength_new : float
        New X-ray wavelength in angstroms

    Returns:
    --------
    float or array
        Diffraction angle for the new wavelength
    """
    return q2ang(ang2q(two_theta, wavelength_old), wavelength_new)


# -----------------------------------------------------------------------------
# Error Metrics
# -----------------------------------------------------------------------------

def rp(ydata_calc, ydata_obs):
    """
    Calculate the profile R-factor (Rp).

    Parameters:
    -----------
    ydata_calc : array-like
        Calculated intensity values
    ydata_obs : array-like
        Observed intensity values

    Returns:
    --------
    float
        Rp value rounded to 4 decimal places
    """
    num = [((ydata_obs[i] - ydata_calc[i]) ** 2) for i in range(len(ydata_obs))]
    den = [((ydata_obs[i]) ** 2) for i in range(len(ydata_obs))]

    return round(sum(num) ** 0.5 / sum(den) ** 0.5, 4)


def rwp(ydata_calc, ydata_obs):
    """
    Calculate the weighted profile R-factor (Rwp).

    Parameters:
    -----------
    ydata_calc : array-like
        Calculated intensity values
    ydata_obs : array-like
        Observed intensity values

    Returns:
    --------
    float
        Rwp value rounded to 4 decimal places
    """
    num = [(1 / ydata_obs[i] * (ydata_obs[i] - ydata_calc[i]) ** 2)
           for i in range(len(ydata_obs))]
    den = [(1 / ydata_obs[i] * ydata_obs[i] ** 2)
           for i in range(len(ydata_obs))]

    return round((sum(num) / sum(den)) ** 0.5, 4)



# -----------------------------------------------------------------------------
# Instrumental Corrections
# -----------------------------------------------------------------------------

def displacement(deg, shift, radius):
    """
    Correct for XRD zero displacement error.

    Parameters:
    -----------
    deg : float or array
        Measured diffraction angle in degrees
    shift : float
        Zero shift error
    radius : float
        Diffractometer radius

    Returns:
    --------
    float or array
        Corrected diffraction angle
    """
    return deg - 114.59 * shift * np.cos(np.radians(deg / 2)) / radius


def lp(deg):
    """
    Calculate Lorentz polarization factor.

    Parameters:
    -----------
    deg : float or array
        Diffraction angle in degrees

    Returns:
    --------
    float or array
        Lorentz polarization factor
    """
    return ((1 + np.cos(np.radians(deg)) ** 2) /
            (np.sin(np.radians(deg / 2)) ** 2 * np.cos(np.radians(deg / 2))))

def p(deg):
    """
    Calculate  polarization factor.

    Parameters:
    -----------
    deg : float or array
        Diffraction angle in degrees

    Returns:
    --------
    float or array
         polarization factor
    """
    return (1 + np.cos(np.radians(deg)) ** 2) / 2



def a_refl(deg: np.ndarray, eff_mass_abs_coef: float, thickness: float) -> np.ndarray:
    """
    Calculate absorption factor for flat plate reflection geometry.

    Parameters:
    -----------
    deg : np.ndarray
        Diffraction angles in degrees
    eff_mass_abs_coef : float
        Effective mass absorption coefficient in cm^-1
    thickness : float
        Sample thickness in cm

    Returns:
    --------
    np.ndarray
        Absorption factors for each angle
    """

    return (1 / 2 / eff_mass_abs_coef *
            (1 - np.exp(-2 * eff_mass_abs_coef * thickness /
                        np.sin(np.radians(deg / 2)))))


def a_tran(deg: np.ndarray, eff_mass_abs_coef: float, thickness: float) -> np.ndarray:
    """
    Calculate absorption factor for flat plate transmission geometry.

    Parameters:
    -----------
    deg : np.ndarray
        Diffraction angles in degrees
    eff_mass_abs_coef : float
        Effective mass absorption coefficient in cm^-1
    thickness : float
        Sample thickness in cm

    Returns:
    --------
    np.ndarray
        Absorption factors for each angle
    """

    return (2 * eff_mass_abs_coef * thickness *
            np.exp(-eff_mass_abs_coef * thickness / np.cos(np.radians(deg / 2))) /
            np.cos(np.radians(deg / 2)))


# -----------------------------------------------------------------------------
# X-ray Mass Attenuation Coefficient (XMAC) Calculations
# -----------------------------------------------------------------------------


def read_mu_data(atom_symbol: str) -> pd.DataFrame:
    """
    Load mass attenuation coefficient data for an element.

    Data source: NIST X-Ray Mass Attenuation Coefficients
    https://www.nist.gov/pml/x-ray-mass-attenuation-coefficients

    Parameters:
    -----------
    atom_symbol : str
        Chemical symbol of the element

    Returns:
    --------
    pd.DataFrame
        Mass attenuation coefficient data
    """
    required_filepath = Path(project_root/ "data/resources/X-Ray Mass Attenuation Coefficients" / (atom_symbol + ".csv"))
    mu_data = pd.read_csv(required_filepath)
    return mu_data


def xmac(atom_symbol: str, wavelength: float) -> np.ndarray:
    """
    Calculate mass attenuation coefficient (μ/ρ) for an element at given wavelength.

    Parameters:
    -----------
    atom_symbol : str
        Chemical symbol of the element
    wavelength : float
        X-ray wavelength in angstroms

    Returns:
    --------
    np.ndarray
        Mass attenuation coefficient
    """
    # Convert wavelength to energy (MeV)
    energy_value = 12.4 / wavelength / 1e3
    mu_data = read_mu_data(atom_symbol)
    energy, mu_div_rho = mu_data["Energy_MeV"], mu_data["mu_div_rho"]

    # Identify absorption edges
    list_of_idx_edges = []
    for i, value in enumerate(mu_data["Absorption_edge"]):
        if value is not np.nan:
            list_of_idx_edges.append(i)

    edges_x, edges_y = [], []
    for i in list_of_idx_edges:
        edges_x.append(energy[i])
        edges_y.append(mu_div_rho[i])

    # Add small offset to absorption edges for continuous interpolation
    epsilon = 0.001
    energy_new = []
    for i, x in enumerate(energy):
        if i in list_of_idx_edges:
            energy_new.append(np.exp(np.log(x) + epsilon))
        else:
            energy_new.append(x)

    # Interpolate μ/ρ as function of energy
    func = interpolate.interp1d(energy_new, mu_div_rho, kind='linear')
    mass_attenuation_coefficient = func(energy_value)

    return mass_attenuation_coefficient


def rmw(chem_formula: dict) -> float:
    """
    Calculate relative molecular weight of a compound.

    Parameters:
    -----------
    chem_formula : dict
        Dictionary with element symbols as keys and atom counts as values

    Returns:
    --------
    float
        Relative molecular mass
    """
    mr = 0.0
    for element, count in chem_formula.items():
        # Extract atomic weight from periodic table
        ar = list(periodic_table.loc[periodic_table['Symbol'] == element].values)[0][3]
        mr += count * ar
    return mr


def mfe(atom_symbol: str, chem_formula: dict) -> float:
    """
    Calculate mass fraction of an element in a compound.

    Parameters:
    -----------
    atom_symbol : str
        Chemical symbol of the element
    chem_formula : dict
        Dictionary representing the chemical formula

    Returns:
    --------
    float
        Mass fraction of the element
    """
    ar = list(periodic_table.loc[periodic_table['Symbol'] == atom_symbol].values)[0][3]
    w = chem_formula[atom_symbol] * ar / rmw(chem_formula)
    return w


def xmac_mix(chem_formula: dict, wavelength: float) -> float:
    """
    Calculate mass attenuation coefficient for a compound.

    Parameters:
    -----------
    chem_formula : dict
        Dictionary representing the chemical formula
    wavelength : float
        X-ray wavelength in angstroms

    Returns:
    --------
    float
        Mass attenuation coefficient of the compound
    """
    mass_attenuation_coefficient_of_mix = 0.0

    for symbol, count in chem_formula.items():
        mass_attenuation_coefficient_of_mix += (
                xmac(symbol, wavelength) * mfe(symbol, chem_formula)
        )

    return mass_attenuation_coefficient_of_mix


def xmac_view(symbols):
    plt.figure(figsize=(6, 4.5))
    for symbol in symbols:
        data = read_mu_data(symbol)
        plt.plot(data["Energy_MeV"], data["mu_div_rho"], label=symbol)
        plt.xlim(min(data["Energy_MeV"]), max(data["Energy_MeV"]))

    plt.xlabel("Energy[MeV]")
    plt.ylabel(r"$\frac{\mu}{\rho}[cm^2/g]$")
    plt.xscale("log")
    plt.yscale("log")
    plt.legend()
    plt.grid()
    plt.tick_params(direction='in', top=True, right=True)

    plt.show()


# -----------------------------------------------------------------------------
# Background Fitting
# -----------------------------------------------------------------------------

def pol5(x, a0, a1, a2, a3, a4, a5):
    """
    5th degree polynomial for background fitting.

    Parameters:
    -----------
    xdata : array-like
        Independent variable
    a0-a5 : float
        Polynomial coefficients

    Returns:
    --------
    array-like
        Polynomial values at xdata
    """
    return (a0 + a1 * x + a2 * x ** 2 +
            a3 * x ** 3 + a4 * x ** 4 + a5 * x ** 5)

"""
PowderPattern Class
===================
A class for handling and processing X-ray powder diffraction patterns.
Provides methods for data correction, conversion, and analysis.
"""


class PowderPattern:
    """
    Container for powder diffraction data with correction capabilities.

    This class stores diffraction patterns and provides methods for
    applying instrumental corrections, converting between different
    scattering vector representations, and handling sample absorption
    effects.
    """

    def __init__(self,
                 angles,
                 intensities,
                 wavelength=1.5418,
                 down_limit=None,
                 up_limit=None,
                 chem_formula=None,
                 geometry_type="reflection",
                 sample_thickness=None,
                 density=3.5):
        """
        Initialize a PowderPattern object.

        Parameters:
        -----------
        angles : array-like
            Diffraction angles (2θ) in degrees
        intensities : array-like
            Measured intensities (counts or arbitrary units)
        wavelength : float, optional
            X-ray wavelength in angstroms (default: 1.5418, Cu Kα)
        down_limit : float, optional
            Lower angular limit for data analysis (default: minimum angle)
        up_limit : float, optional
            Upper angular limit for data analysis (default: maximum angle)
        chemformula : dict, optional
            Chemical formula as {element: count} dictionary
            (default: Al₂O₃)
        geometry_type : str, optional
            Measurement geometry: "reflection" or "transparent"
            (default: "reflection")
        sample_thickness : float, optional
            Sample thickness in cm (default: 0.1)
        density : float, optional
            Sample density in g/cm³ (default: 3.5)
        """

        # Store raw data
        self.__angles = angles
        self.__intensity = intensities

        # Store experimental parameters
        self.__geometry_type = geometry_type
        self.__density = density

        # Set angular limits for analysis
        if down_limit is None:
            self.__down_limit = np.min(self.__angles)
        else:
            self.__down_limit = down_limit

        if up_limit is None:
            self.__up_limit = np.max(self.__angles)
        else:
            self.__up_limit = up_limit

        # Trim data to specified angular range
        self.__x, self.__y = cut_data(self.__angles, self.__intensity,
                                      self.__down_limit, self.__up_limit)

        # Set wavelength
        self.__wavelength = wavelength

        # Set chemical formula and sample properties
        if chem_formula is None:
            self.__chem_formula = {"Al": 2, "O": 3}  # Default: Al₂O₃
        else:
            self.__chem_formula = chem_formula

        if sample_thickness is None:
            self.__sample_thickness = 0.1  # Default: 1 mm
        else:
            self.__sample_thickness = sample_thickness

    @property
    def xmac(self, wavelength=None):
        """
        Calculate the effective linear absorption coefficient.

        Returns:
        --------
        float
            Linear absorption coefficient in cm⁻¹
        """
        if wavelength is None:
            return float(xmac_mix(self.__chem_formula, self.__wavelength) * self.__density)
        else:
            return float(xmac_mix(self.__chem_formula, wavelength) * self.__density)

    @property
    def x(self):
        """
        Get the trimmed angle data.

        Returns:
        --------
        np.ndarray
            Angles within the analysis range (2θ in degrees)
        """
        return self.__x

    @property
    def y(self):
        """
        Get the trimmed intensity data.

        Returns:
        --------
        np.ndarray
            Intensities within the analysis range
        """
        return self.__y

    @property
    def down_limit(self):
        """
        Get the lower angular limit.

        Returns:
        --------
        float
            Lower angular limit in degrees
        """
        return self.__down_limit

    @down_limit.setter
    def down_limit(self, v):
        """
        Set the lower angular limit and update trimmed data.

        Parameters:
        -----------
        v : float or int
            New lower angular limit in degrees

        Raises:
        -------
        TypeError
            If input is not numeric
        """
        if isinstance(v, (float, int)):
            self.__down_limit = v
            # Recalculate trimmed data with new limits
            self.__x, self.__y = cut_data(self.__angles, self.__intensity,
                                          self.__down_limit, self.__up_limit)
        else:
            print("Error: Use float or int data format for angular limit!")
            raise TypeError

    @property
    def up_limit(self):
        """
        Get the upper angular limit.

        Returns:
        --------
        float
            Upper angular limit in degrees
        """
        return self.__up_limit

    @up_limit.setter
    def up_limit(self, v):
        """
        Set the upper angular limit and update trimmed data.

        Parameters:
        -----------
        v : float or int
            New upper angular limit in degrees

        Raises:
        -------
        TypeError
            If input is not numeric
        """
        if isinstance(v, (float, int)):
            self.__up_limit = v
            # Recalculate trimmed data with new limits
            self.__x, self.__y = cut_data(self.__angles, self.__intensity,
                                          self.__down_limit, self.__up_limit)
        else:
            print("Error: Use float or int data format for angular limit!")
            raise TypeError

    @property
    def corrected_intensity(self):
        """
        Get intensity corrected for Lorentz-polarization and absorption effects.

        Returns:
        --------
        np.ndarray
            Corrected intensity values

        Notes:
        ------
        The correction applies:
        1. Lorentz-polarization factor
        2. Absorption factor based on measurement geometry
        """
        if self.__geometry_type == "reflection":
            # Reflection geometry correction
            return (self.__intensity /
                    p(self.__angles)
                    #/ a_refl(self.__angles, self.xmac, self.__sample_thickness)
                    )

        elif self.__geometry_type == "transparent":
            # Transmission geometry correction
            return (
                    self.__intensity /
                    p(self.__angles) #/
                    #a_tran(self.__angles, self.xmac, self.__sample_thickness)
                    )

    @property
    def s(self):
        """
        Convert angles to scattering vector magnitude (s).

        Returns:
        --------
        np.ndarray
            Scattering vector magnitudes s = 2 sin(θ)/λ
        """
        return ang2s(self.__x, self.__wavelength)

    @property
    def q(self):
        """
        Convert angles to momentum transfer (q).

        Returns:
        --------
        np.ndarray
            Momentum transfer values q = 4π sin(θ)/λ
        """
        return ang2q(self.__x, self.__wavelength)

    def ang2ang(self, required_wavelength):
        """
        Convert angles to a different wavelength.

        Parameters:
        -----------
        required_wavelength : float
            Target wavelength in angstroms

        Returns:
        --------
        np.ndarray
            Equivalent angles for the new wavelength
        """
        return ang2ang(self.__x, self.__wavelength, required_wavelength)

    @property
    def wavelength(self):
        """
        Get the current wavelength.

        Returns:
        --------
        float
            X-ray wavelength in angstroms
        """
        return self.__wavelength

    @wavelength.setter
    def wavelength(self, new_wl):
        """
        Set a new wavelength value.

        Parameters:
        -----------
        new_wl : float
            New X-ray wavelength in angstroms
        """
        self.__wavelength = new_wl

    @property
    def density(self):
        """

        """
        return self.__density

    @density.setter
    def density(self, new_density):
        """

        """
        self.__density = new_density

    @property
    def chem_formula(self):
        """

        """
        return self.__chem_formula

    @chem_formula.setter
    def chem_formula(self, new_chem_formula):
        """

        """
        self.__chem_formula = new_chem_formula

def load_pattern(pattern_path, **kwargs):
    """
    Load diffraction pattern from file and create PowderPattern object.

    Parameters:
    -----------
    pattern_path : str or Path
        Path to the diffraction pattern file
    **kwargs : dict
        Additional keyword arguments passed to PowderPattern constructor

    Returns:
    --------
    PowderPattern
        Initialized PowderPattern object
    """
    angles, intensities = load_data(pattern_path)
    return PowderPattern(angles, intensities, **kwargs)