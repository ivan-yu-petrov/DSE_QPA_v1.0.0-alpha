from pathlib import Path

import numpy as np
from src.core.diffraction_pattern_tools import load_pattern
from src.core.particle_distribution import create_linear_combination
from src.core.quantitative_phase_analysis import WeightFractionCalculator, ProfileOptimizer

# Project paths
current_dir = Path(__file__).parent
project_root = current_dir.parent.parent


# 1. Load experimental diffraction pattern of the mixture
xrd_pattern_path = (project_root/ "data/raw/experimental_patterns/xrd_pattern_B50G50.txt")
sample_params = {"down_limit": 20, "up_limit": 80,  "wavelength": 1.54178}
sample_pattern = load_pattern(xrd_pattern_path, **sample_params,)


# 2. Construct linear combinations of diffraction patterns

# Boehmite (AlOOH)
alooh_path = (project_root/ "data/raw/experimental_patterns/exp_ref_profile_boehmite.txt")
alooh_profile_params = {"wavelength": 1.54178}
alooh_ref_profile = load_pattern(alooh_path, **alooh_profile_params,)
alooh = {
        "name": "AlOOH",
        "type": "experimental",
        "profile": alooh_ref_profile, # Объект PowderPattern
        "chem_formula": {"Al": 1, "O": 2, "H": 1},
        "density": 3.01,
        "p0": [1, 1.0], # Initial params: [scale, alpha]
        "bounds": ([0, 0.9999], [np.inf, 1.0001])
        }


# Gamma-alumina (γ-Al2O3)
gamma_path = (project_root/ "data/raw/experimental_patterns/exp_ref_profile_gammaAl2O3.txt")
gamma_profile_params = {"wavelength": 1.54178}
gamma_ref_profile = load_pattern(gamma_path, **gamma_profile_params,)
gamma = {
        "name": "γ-Al2O3",
        "type": "experimental",
        "profile": gamma_ref_profile,
        "chem_formula": {"Al": 2, "O": 3},
        "density": 3.2,
        "p0": [1, 1.0], # Initial params: [scale, alpha]
        "bounds": ([0, 0.9999], [np.inf, 1.0001])
        }


# 3. Optimization
phases = [alooh, gamma]
optimizer = ProfileOptimizer(sample_pattern,
                             phases,
                             bkg_degree=7)
optimizer.fit()
optimizer.save_fit_to_excel(project_root/"data/outputs/test-sample-fit.xlsx")
optimizer.view()


# 4. Weight fraction calculation
results = optimizer.get_results()
qpa = WeightFractionCalculator(results)
qpa.calc_mass_frac()
qpa.save_quant_to_excel(filename=project_root/"data/outputs/test-sample-qpa.xlsx")
