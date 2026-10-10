from pathlib import Path

import numpy as np
from dse_qpa.diffraction_pattern_tools import load_pattern
from dse_qpa.particle_distribution import create_linear_combination
from dse_qpa.rietveld_profile import RietveldProfile
from dse_qpa.quantitative_phase_analysis import WeightFractionCalculator, ProfileOptimizer

# Project paths
current_dir = Path(__file__).parent
project_root = current_dir.parent.parent
(project_root / "data/outputs").mkdir(parents=True, exist_ok=True)


# 1. Load experimental diffraction pattern of the mixture
xrd_pattern_path = "data/raw/experimental_patterns/exp_pattern_A20G80.txt"
sample_params = {"down_limit": 20, "up_limit": 75, "wavelength": 1.54178}
sample_pattern = load_pattern(xrd_pattern_path, **sample_params,)


# 2. Reference profiles

# Gamma-alumina (γ-Al2O3)
gamma_filedir = "data/raw/distributions/gamma_alumina/DAT/averaged_patterns"
gamma_sizes = np.linspace(30, 140, 12)
gamma_lin_comb = create_linear_combination(gamma_filedir, gamma_sizes,)
gamma = {
        "name": "γ-Al2O3",
        "type": "calculated",
        "lin_comb": gamma_lin_comb,
        "chem_formula":  {"Al": 2, "O": 3},
        "density": 3.2,
        "sizes": gamma_sizes,
        "p0": [1, 3.5, 0.5, 1.0], # Initial params: [scale, mu, sigma, alpha]
        "bounds": ([0, 1, 0.1, 0.99], [np.inf, 5, 1, 1.01])
    }


# Gamma-alumina (γ-Al2O3) -- calculated Rietveld profile (no refinement of its parameters)
alpha_cif = "cif_database/cod_1000017_Al2O3.cif"
alpha_ref_profile = RietveldProfile(
        alpha_cif,
        wavelength=[(1.540598, 1.0), (1.544426, 0.5)],  # Cu Kα1 + Kα2
        crystallite_size=1500,  # Å
        profile_params={"U": 0.0, "V": 0.0, "W": 0.0025, "X": 0.0},  # instrumental profile
        two_theta_range=(5, 150),  # wider than the fitting range
        step=0.01,
        debye_waller={"Al": 0.5, "O": 0.8},
        )

alpha_ref_profile.view()
alpha = {
        "name": "α-Al2O3",
        "type": "rietveld",
        "profile": alpha_ref_profile,  # RietveldProfile object
        "chem_formula": {"Al": 2, "O": 3},
        "density": 3.2,
        "p0": [1e-1, 1.0],  # Initial params: [scale, alpha]
        "bounds": ([0, 0.9999], [np.inf, 1.0001])  # alpha corrects the lattice parameter
        }


# 3. Optimization
phases = [alpha, gamma]

optimizer = ProfileOptimizer(sample_pattern,
                             phases,
                             bkg_degree=3)
optimizer.fit()
# optimizer.save_fit_to_excel(project_root / "data/outputs/test-sample-fit-rietveld.xlsx")
optimizer.view()


# 4. Weight fraction calculation
results = optimizer.get_results()
qpa = WeightFractionCalculator(results)
qpa.calc_mass_frac()
# qpa.save_quant_to_excel(filename=project_root / "data/outputs/test-sample-qpa-rietveld.xlsx")
