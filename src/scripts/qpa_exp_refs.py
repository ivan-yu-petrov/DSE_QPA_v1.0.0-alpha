from pathlib import Path

from src.core.diffraction_pattern_tools import load_pattern
from src.core.quantitative_phase_analysis import (
    ExpProfileOptimizer,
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
    "up_limit": 80,
}

b50g50_pattern = load_pattern(
    xrd_pattern_path,
    **b50g50_params,
)

# -----------------------------------------------------------------------------
# 2. Load experimental reference diffraction profiles
# -----------------------------------------------------------------------------

# Boehmite (AlOOH)
boehmite_path = (
    project_root
    / "data/raw/experimental_patterns/exp_ref_profile_boehmite.txt"
)

boehmite_params = {
    "chem_formula": {"Al": 1, "O": 2, "H": 1},
    "density": 3.01,
}

boehmite_ref_profile = load_pattern(
    boehmite_path,
    **boehmite_params,
)

# Gamma-alumina (γ-Al2O3)
gamma_al2o3_path = (
    project_root
    / "data/raw/experimental_patterns/exp_ref_profile_gammaAl2O3.txt"
)

gamma_al2o3_params = {
    "chem_formula": {"Al": 2, "O": 3},
    "density": 3.20,
}

gamma_al2o3_ref_profile = load_pattern(
    gamma_al2o3_path,
    **gamma_al2o3_params,
)

# -----------------------------------------------------------------------------
# 3. Initialize optimizer
# -----------------------------------------------------------------------------

b50g50_fit = ExpProfileOptimizer(
    mix_pattern=b50g50_pattern,
    exp_ref_prof_1=boehmite_ref_profile,
    exp_ref_prof_2=gamma_al2o3_ref_profile,
)

# -----------------------------------------------------------------------------
# 4. Perform fitting and visualize results
# -----------------------------------------------------------------------------

b50g50_fit.fit()
b50g50_fit.view()

# -----------------------------------------------------------------------------
# 5. Calculate phase weight fractions
# -----------------------------------------------------------------------------

b50g50_qpa = WeightFractionCalculator(
    b50g50_fit.get_results()
)

b50g50_qpa.calc_mass_frac()
