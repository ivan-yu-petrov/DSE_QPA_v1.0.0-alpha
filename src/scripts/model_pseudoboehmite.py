"""
Script for processing AlOOH (boehmite) structure by cutting along specific planes.
"""

import os
from pathlib import Path
from src.core.particle_builder import read_xyz

current_dir = Path(__file__).parent
project_root = current_dir.parent.parent

def main():
    """Main processing function."""

    # ============================================
    # 1. LOAD STRUCTURE
    # ============================================
    # Path to structure file
    current_dir = Path(__file__).parent
    project_root = current_dir.parent.parent
    input_path = Path(project_root / "data/raw/initial_structures_for_atomistic_modeling/boehmite.xyz")

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    print(f"Loading structure from: {input_path}")
    alooh = read_xyz(str(input_path))
    print(f"Structure loaded successfully. Number of atoms: {len(alooh.atoms)}")

    # ============================================
    # 2. STRUCTURE PARAMETERS
    # ============================================
    # Lattice constants
    a, b, c = 2.875, 12.27, 3.710  # Å

    # Sizes in unit cells
    l = 30  # OX size
    t = 2  # OY size
    w = 14  # OZ size
    d = l  # Diagonal size

    print(f"\nStructure parameters:")
    print(f"  Lattice constants: a={a} Å, b={b} Å, c={c} Å")
    print(f"  Dimensions in unit cells: X={l}, Y={t}, Z={w}, diagonal={d}")

    # ============================================
    # 3. CUTTING OPERATIONS
    # ============================================
    print(f"\nPerforming cutting operations...")

    # Cut along Y-axis
    alooh.cut_along_plane([0, 1, 0], t / 2, [a, b, c])
    alooh.cut_along_plane([0, -1, 0], t / 2, [a, b, c])

    # Cut along Z-axis
    alooh.cut_along_plane([0, 0, 1], w / 2, [a, b, c])
    alooh.cut_along_plane([0, 0, -1], w / 2, [a, b, c])

    # Cut along X-axis
    alooh.cut_along_plane([1, 0, 0], l / 2, [a, b, c])
    alooh.cut_along_plane([-1, 0, 0], l / 2, [a, b, c])

    # Cut along diagonals
    alooh.cut_along_plane([1, 0, 1], d / 2, [a, b, c])
    alooh.cut_along_plane([-1, 0, -1], d / 2, [a, b, c])
    alooh.cut_along_plane([1, 0, -1], d / 2, [a, b, c])
    alooh.cut_along_plane([-1, 0, 1], d / 2, [a, b, c])

    print(f"Cutting operations completed. Remaining atoms: {len(alooh.atoms)}")

    # ============================================
    # 4. SAVE RESULTS
    # ============================================
    # Create output directory if it doesn't exist
    current_dir = Path(__file__).parent
    project_root = current_dir.parent.parent
    output_dir = Path(project_root / "data/processed/atomistic_models")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Generate output filename
    output_filename = output_dir / f"boehmite-{l:.0f}x{t:.0f}x{w:.0f}cells.xyz"

    # Save structure
    alooh.write_xyz(str(output_filename))
    print(f"\nStructure saved to: {output_filename}")
    print(f"File size: {os.path.getsize(output_filename) / 1024:.2f} KB")


if __name__ == "__main__":
    main()