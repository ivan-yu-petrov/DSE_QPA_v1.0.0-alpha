"""
Script for processing a gamma-Al2O3 structure by introducing planar defects
via atomic shifts and subsequent cutting along selected crystallographic planes.
"""

from pathlib import Path
from random import choice, sample

import numpy as np

from src.core.particle_builder import read_xyz


def generate_sequence(vectors, n_of_shifts):
    """
    Generate a sequence of shift vectors.

    If the requested number of shifts does not exceed the number of available
    vectors, a random subset is returned. Otherwise, vectors are selected
    sequentially at random with the constraint that the same vector
    cannot be chosen consecutively.

    Parameters
    ----------
    vectors : list
        List of possible shift vectors.
    n_of_shifts : int
        Number of shifts to generate.

    Returns
    -------
    list
        Sequence of shift vectors.
    """
    if n_of_shifts <= len(vectors):
        return sample(vectors, n_of_shifts)

    result = []

    current = choice(vectors)
    result.append(current)

    for _ in range(1, n_of_shifts):
        available = [vec for vec in vectors if vec != current]
        current = choice(available)
        result.append(current)

    return result


def main():
    """Main workflow for gamma-Al2O3 structure processing."""

    # ==========================================================
    # 1. LOAD STRUCTURE
    # ==========================================================

    current_dir = Path(__file__).parent
    project_root = current_dir.parent.parent
    input_path = Path( project_root / "data/raw/initial_structures_for_atomistic_modeling/gamma_alumina.xyz" )

    if not input_path.exists():
        raise FileNotFoundError(f"Input structure file not found: {input_path}")

    print(f"Loading structure from: {input_path}")
    al2o3 = read_xyz(str(input_path))
    print(f"Structure loaded successfully. Number of atoms: {len(al2o3.atoms)}")

    # Adjust site occupancy
    al2o3.change_occupancy("Al", 0.83333)

    # ==========================================================
    # 2. LATTICE AND GEOMETRICAL PARAMETERS
    # ==========================================================
    a = 7.917
    vec_dist = a / 4

    # ==========================================================
    # 3. PARTICLE SHAPE PARAMETERS
    # ==========================================================
    amount_of_cells = 14
    cube_edge = amount_of_cells * a
    cube_diagonal = amount_of_cells * a * np.sqrt(3)

    print(f"Cube edge length: {cube_edge:.2f}")
    print(f"Cube diagonal length: {cube_diagonal:.2f}")

    # ==========================================================
    # 4. PLANAR DEFECT PARAMETERS
    # ==========================================================
    n_apb_111 = 7
    n_apb_1m11 = 7
    n_apb_001 = 7

    possible_vectors_111 = [
        [1, -1, 0],
        [1, 0, -1],
        [0, 1, -1],
    ]

    possible_vectors_1m11 = [
        [-1, -1, 0],
        [1, 0, -1],
        [0, 1, 1],
    ]

    possible_vectors_001 = [
        [1, 0, -1],
        [-1, 0, -1],
        [0, 1, -1],
        [0, -1, -1],
    ]

    current_vectors_111 = generate_sequence(
        possible_vectors_111, n_apb_111
    )
    current_vectors_1m11 = generate_sequence(
        possible_vectors_1m11, n_apb_1m11
    )
    current_vectors_001 = generate_sequence(
        possible_vectors_001, n_apb_001
    )

    dists_111 = (
        np.linspace(
            -amount_of_cells / 2 * 3 * 4,
            amount_of_cells / 2 * 3 * 4,
            n_apb_111 + 2,
            dtype=np.int16,
        )[1:-1] / 4
    )

    dists_1m11 = (
        np.linspace(
            -amount_of_cells / 2 * 3 * 4,
            amount_of_cells / 2 * 3 * 4,
            n_apb_1m11 + 2,
            dtype=np.int16,
        )[1:-1] / 4
    )

    dists_001 = (
        np.linspace(
            -amount_of_cells / 2 * 4,
            amount_of_cells / 2 * 4,
            n_apb_001 + 2,
            dtype=np.int16,
        )[1:-1] / 4
    )

    shifts = {
        "hkl": [],
        "d": [],
        "vec": [],
        "vec_d": [],
    }

    # ==========================================================
    # {111} PLANES
    # ==========================================================
    for i, dist in enumerate(dists_111):
        hkl = [1, 1, 1]
        vec = current_vectors_111[i]
        deviation = choice([-0.75, -0.5, -0.25, 0, 0.25, 0.5, 0.75])

        al2o3.plane_shift_atoms(
            hkl,
            dist * a + deviation + 0.1,
            vec,
            vec_dist,
            ("Al", "Si"),
        )

        shifts["hkl"].append(hkl)
        shifts["d"].append(dist * a)
        shifts["vec"].append(vec)
        shifts["vec_d"].append(vec_dist)

    # ==========================================================
    # {1-11} PLANES
    # ==========================================================
    for i, dist in enumerate(dists_1m11):
        hkl = [1, -1, 1]
        vec = current_vectors_1m11[i]
        deviation = choice([-0.75, -0.5, -0.25, 0, 0.25, 0.5, 0.75])

        al2o3.plane_shift_atoms(
            hkl,
            dist * a + deviation + 0.1,
            vec,
            vec_dist,
            ("Al", "Si"),
        )

        shifts["hkl"].append(hkl)
        shifts["d"].append(dist * a)
        shifts["vec"].append(vec)
        shifts["vec_d"].append(vec_dist)

    # ==========================================================
    # {001} PLANES
    # ==========================================================
    for i, dist in enumerate(dists_001):
        hkl = [0, 0, 1]
        vec = current_vectors_001[i]
        deviation = choice([-0.5, -0.25, 0, 0.25, 0.5])

        al2o3.plane_shift_atoms(
            hkl,
            dist * a + deviation + 0.1,
            vec,
            vec_dist,
            ("Al", "Si"),
        )

        shifts["hkl"].append(hkl)
        shifts["d"].append(dist * a)
        shifts["vec"].append(vec)
        shifts["vec_d"].append(vec_dist)

    # ==========================================================
    # FINAL PROCESSING AND EXPORT
    # ==========================================================


    file_name = Path(project_root / "data/processed/atomistic_models/gamma_alumina_atomistic_model")

    al2o3.cut_to_sphere(a * amount_of_cells / 2)
    al2o3.change_symbol("Si", "Al")
    al2o3.write_cif(f"{file_name}.cif")


if __name__ == "__main__":
    main()
