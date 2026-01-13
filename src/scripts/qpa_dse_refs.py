from pathlib import Path

import numpy as np

from src.core.diffraction_pattern_tools import load_pattern
from src.core.particle_distribution import create_linear_combination
from src.core.quantitative_phase_analysis import (
    CalcProfileOptimizer,
    WeightFractionCalculator,
)

# -----------------------------------------------------------------------------
# Project paths
# -----------------------------------------------------------------------------

current_dir = Path(__file__).parent
project_root = current_dir.parent.parent

# -----------------------------------------------------------------------------
# 1. Load experimental diffraction pattern of the mixture
# -----------------------------------------------------------------------------

xrd_pattern_path = (
    project_root
    / "data/raw/experimental_patterns/xrd_pattern_B50G50.txt"
)

b50g50_params = {
    "down_limit": 22,
    "up_limit": 118,
}

b50g50_pattern = load_pattern(
    xrd_pattern_path,
    **b50g50_params,
)

# -----------------------------------------------------------------------------
# 2. Construct linear combinations of diffraction patterns
# -----------------------------------------------------------------------------

# Boehmite (AlOOH)
alooh_filedir = (
    project_root
    / "data/raw/distributions/boehmite/DAT"
)

# Particle size along the Y direction multiplied by lattice constant b
alooh_sizes = (
    np.linspace(1, 11, 11) * 12.27254
)

alooh_lin_comb = create_linear_combination(
    alooh_filedir,
    alooh_sizes,
)

alooh_params = {
    "chem_formula": {"Al": 1, "O": 2, "H": 1},
    "density": 3.01,
    "name": "AlOOH",
}

# Gamma-alumina (γ-Al2O3)
al2o3_filedir = (
    project_root
    / "data/raw/distributions/gamma_alumina/DAT/averaged_patterns"
)

# Spherical particle diameter
al2o3_sizes = np.linspace(30, 140, 12)

al2o3_lin_comb = create_linear_combination(
    al2o3_filedir,
    al2o3_sizes,
)

al2o3_params = {
    "chem_formula": {"Al": 2, "O": 3},
    "density": 3.20,
    "name": r"$\gamma$-Al$_2$O$_3$",
}

# -----------------------------------------------------------------------------
# 3. Initialize optimizer
# -----------------------------------------------------------------------------

b50g50_sample = CalcProfileOptimizer(
    mix_pattern=b50g50_pattern,
    lin_comb_1=alooh_lin_comb,
    sizes_1=alooh_sizes,
    pars_1=alooh_params,
    lin_comb_2=al2o3_lin_comb,
    sizes_2=al2o3_sizes,
    pars_2=al2o3_params,
)

# -----------------------------------------------------------------------------
# 4. Fit model and visualize results
# -----------------------------------------------------------------------------

b50g50_sample.fit()
b50g50_sample.view()

# -----------------------------------------------------------------------------
# 5. Calculate phase weight fractions
# -----------------------------------------------------------------------------

b50g50_qpa = WeightFractionCalculator(
    b50g50_sample.get_results(),
    compton_scattering=False,
)

b50g50_qpa.calc_mass_frac()
