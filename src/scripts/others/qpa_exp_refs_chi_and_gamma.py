from pathlib import Path

from src.dse_qpa.diffraction_pattern_tools import load_pattern
from src.dse_qpa.quantitative_phase_analysis import (
    ExpProfileOptimizer,
    WeightFractionCalculator,
)

# Mixture
b50g50_pattern = load_pattern(
                pattern_path=r"C:\Users\ivan7\Documents\XRDQPA\xrd patterns\bruker\CH75G25.dat",
                down_limit = 20,
                up_limit = 80
                )

# Chi-Al2O3
boehmite_ref_profile = load_pattern(
            pattern_path=r"C:\Users\ivan7\Documents\XRDQPA\xrd patterns\bruker\refs\chi_1.dat",
            chem_formula = {"Al": 2, "O": 3},
            density = 3.2
            )

# Gamma-Al2O3
gamma_al2o3_ref_profile = load_pattern(
                pattern_path=r"C:\Users\ivan7\Documents\XRDQPA\xrd patterns\bruker\refs\gamma1_3.dat",
                chem_formula={"Al": 2, "O": 3},
                density=3.2
                )


b50g50_fit = ExpProfileOptimizer(
                                mix_pattern=b50g50_pattern,
                                exp_ref_prof_1=boehmite_ref_profile,
                                exp_ref_prof_2=gamma_al2o3_ref_profile,
                                )

# Fitting
b50g50_fit.fit()

# Plotting
b50g50_fit.view()
b50g50_fit.save_to_excell(r"C:\Users\ivan7\Documents\XRDQPA\results\bruker\CH75G25.xlsx")

#
b50g50_qpa = WeightFractionCalculator(b50g50_fit.get_results())
b50g50_qpa.calc_mass_frac()
