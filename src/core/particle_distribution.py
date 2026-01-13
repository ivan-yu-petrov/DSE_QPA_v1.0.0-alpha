import os
import numpy as np
from scipy.interpolate import CubicSpline

from src.core.diffraction_pattern_tools import (
    load_data,
    cut_data)


def lognormal_distribution(x, mu, sigma):
    """
    Log-normal distribution used as a particle size weighting function.

    Parameters
    ----------
    x : ndarray
        Particle sizes.
    mu : float
        Mean value of ln(x).
    sigma : float
        Standard deviation of ln(x).

    Returns
    -------
    ndarray
        Distribution weights.
    """
    return (
        1.0 / (sigma * x * np.sqrt(2 * np.pi))
        * np.exp(-0.5 * ((np.log(x) - mu) / sigma) ** 2)
    )

def average(mu, sigma):
    return np.exp(mu + sigma**2 / 2.0)

def create_linear_combination(
    db_dir,
    sizes,
    file_extension=".dat",
    min_two_theta=10,
    max_two_theta=180,
):
    """
    Create a linear combination of diffraction patterns weighted
    by a log-normal particle size distribution.

    Parameters
    ----------
    db_dir : str
        Directory containing diffraction pattern files.
    sizes : ndarray
        Particle sizes corresponding to each diffraction pattern.
    file_extension : str, optional
        File extension of diffraction data files.
    min_two_theta : float, optional
        Lower bound of the 2θ range.
    max_two_theta : float, optional
        Upper bound of the 2θ range.

    Returns
    -------
    function
        Function evaluating the weighted diffraction pattern
        for given angles and distribution parameters.
    """
    all_files = os.listdir(db_dir)
    data_files = [f for f in all_files if f.endswith(file_extension)]

    print("The following diffraction pattern files were loaded:")
    for file in data_files:
        print(file)

    angles_list = []
    intensities_list = []

    for file in data_files:
        file_path = os.path.join(db_dir, file)

        local_x, local_y = load_data(file_path)
        local_x, local_y = cut_data(
            local_x, local_y, min_two_theta, max_two_theta
        )

        # Normalize diffraction pattern by its integral
        local_y /= np.trapz(local_y, local_x)

        angles_list.append(local_x)
        intensities_list.append(local_y)

    splines = [
        CubicSpline(x, y)
        for x, y in zip(angles_list, intensities_list)
    ]

    def linear_combination(two_theta, mu, sigma):
        """
        Evaluate the linear combination of diffraction patterns.

        Parameters
        ----------
        two_theta : ndarray
            Diffraction angles (2θ).
        mu : float
            Mean of ln(particle size).
        sigma : float
            Standard deviation of ln(particle size).

        Returns
        -------
        ndarray
            Weighted diffraction intensity.
        """
        weights = lognormal_distribution(sizes, mu, sigma)
        values = np.array([spline(two_theta) for spline in splines])
        return np.dot(weights, values)

    return linear_combination


if __name__ == "__main__":
    from pathlib import Path

    current_dir = Path(__file__).parent
    project_root = current_dir.parent.parent

    # Gamma-alumina
    al2o3_dir = Path( project_root / "data/raw/distributions/gamma_alumina/DAT/averaged_patterns")
    al2o3_sizes = np.arange(15, 75, 5)
    al2o3_linear_combination = create_linear_combination(
        al2o3_dir, al2o3_sizes
    )

    # Pseudoboehmite
    alooh_dir = Path(project_root / "data/raw/distributions/boehmite/DAT")
    alooh_sizes = np.linspace(1, 11, 11) * 12.27254
    alooh_linear_combination = create_linear_combination(
        alooh_dir, alooh_sizes
    )

    two_theta = np.linspace(10, 100, 1000)

    import matplotlib.pyplot as plt

    plt.plot(
        two_theta,
        al2o3_linear_combination(two_theta, mu=3.5, sigma=0.1),
        label="γ-Al2O3",
    )
    plt.plot(
        two_theta,
        alooh_linear_combination(two_theta, mu=5.0, sigma=0.4),
        label="AlOOH",
    )

    plt.xlabel("2θ (degrees)")
    plt.ylabel("Normalized intensity (a.u.)")
    plt.legend()
    plt.tight_layout()
    plt.show()
