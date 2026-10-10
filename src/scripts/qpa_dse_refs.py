from pathlib import Path

import numpy as np
from src.dse_qpa.diffraction_pattern_tools import load_pattern
from src.dse_qpa.particle_distribution import create_linear_combination
from src.dse_qpa.quantitative_phase_analysis import WeightFractionCalculator, ProfileOptimizer

# Project paths
current_dir = Path(__file__).parent
project_root = current_dir.parent.parent

# 1. Load experimental diffraction pattern of the mixture
xrd_pattern_path = (project_root/ "data/raw/experimental_patterns/xrd_pattern_B50G50.txt")
sample_params = {"down_limit": 20, "up_limit": 110,  "wavelength": 1.54178}
sample_pattern = load_pattern(xrd_pattern_path, **sample_params,)


# 2. Construct linear combinations of diffraction patterns

# Boehmite (AlOOH)
alooh_filedir = (project_root/ "data/raw/distributions/boehmite/DAT")
# Particle size along the Y direction multiplied by lattice constant b
alooh_sizes = np.linspace(1, 11, 11) * 12.27254
alooh_lin_comb = create_linear_combination(alooh_filedir, alooh_sizes,)
alooh = {
        "name": "AlOOH",
        "type": "calculated",
        "lin_comb": alooh_lin_comb,
        "chem_formula":  {"Al": 1, "O": 2, "H": 1},
        "density": 3.01,
        "sizes": alooh_sizes,
        "p0": [1, 4.27, 0.7, 1.0], # Initial params: [scale, mu, sigma, alpha]
        "bounds": ([0, 3.5, 0.1, 0.99], [np.inf, 5.0, 0.8, 1.01])
    }


# Gamma-alumina (γ-Al2O3)
gamma_filedir = (project_root/ "data/raw/distributions/gamma_alumina/DAT/averaged_patterns")
gamma_sizes = np.linspace(30, 140, 12)
gamma_lin_comb = create_linear_combination(gamma_filedir, gamma_sizes,)
gamma = {
        "name": "γ-Al2O3",
        "type": "calculated",
        "lin_comb": gamma_lin_comb,
        "chem_formula":  {"Al": 2, "O": 3},
        "density": 3.2,
        "sizes": gamma_sizes,
        "p0": [1, 3.8, 0.5, 1.0], # Initial params: [scale, mu, sigma, alpha]
        "bounds": ([0, 3, 0.1, 0.99], [np.inf, 4.0, 0.8, 1.01])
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
