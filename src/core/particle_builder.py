import numpy as np
import pandas as pd
from typing import List,  Tuple
import os


class Atom:
    """Class representing an atom in a molecule."""

    def __init__(self, symbol: str, xyz: tuple[float, float, float],
                 occupancy: float = 1.0, label: str = "") -> None:
        """
        Initialize an Atom object.

        Args:
            symbol: Chemical symbol of the atom (e.g., 'C', 'O', 'H')
            xyz: Tuple with coordinates (x, y, z)
            occupancy: Occupancy factor (default: 1.0)
            label: Additional atom label (default: empty string)
        """
        self.__symbol = symbol
        self.__xyz = xyz
        self.__occupancy = occupancy
        self.__label = label

    @property
    def symbol(self) -> str:
        """Chemical symbol of the atom."""
        return self.__symbol

    @symbol.setter
    def symbol(self, value: str) -> None:
        """Set the chemical symbol of the atom."""
        self.__symbol = value

    @property
    def xyz(self) -> tuple[float, float, float]:
        """Atom coordinates as a tuple (x, y, z)."""
        return self.__xyz

    @xyz.setter
    def xyz(self, value: tuple[float, float, float]) -> None:
        """Set atom coordinates."""
        self.__xyz = value

    @property
    def x(self) -> float:
        """X-coordinate of the atom."""
        return self.__xyz[0]

    @property
    def y(self) -> float:
        """Y-coordinate of the atom."""
        return self.__xyz[1]

    @property
    def z(self) -> float:
        """Z-coordinate of the atom."""
        return self.__xyz[2]

    @property
    def occupancy(self) -> float:
        """Occupancy factor of the atom."""
        return self.__occupancy

    @occupancy.setter
    def occupancy(self, value: float) -> None:
        """Set occupancy factor."""
        self.__occupancy = value

    @property
    def label(self) -> str:
        """Atom label."""
        return self.__label

    @label.setter
    def label(self, value: str) -> None:
        """Set atom label."""
        self.__label = value

    def get_info(self) -> dict:
        """
        Get atom information as a dictionary.

        Returns:
            Dictionary with atom properties
        """
        return {
            'symbol': self.symbol,
            'x': self.x,
            'y': self.y,
            'z': self.z,
            'occupancy': self.occupancy,
            'label': self.label
        }


class Particle:
    """
    Class representing a collection of atoms with various manipulation methods.

    This class provides functionality for cutting, shifting, rotating, and transforming
    collections of atoms, as well as reading/writing to various file formats.
    """

    def __init__(self, atoms: List['Atom']) -> None:
        """
        Initialize a Particle object.

        Args:
            atoms: List of Atom objects
        """
        self.__atoms = atoms

    @property
    def num_of_atoms(self) -> int:
        """Number of atoms in the particle."""
        return len(self.__atoms)

    @property
    def atoms(self) -> List['Atom']:
        """List of atoms in the particle."""
        return self.__atoms

    @atoms.setter
    def atoms(self, value: List['Atom']) -> None:
        """Set the list of atoms."""
        self.__atoms = value

    @property
    def coord(self) -> Tuple[List[float], List[float], List[float]]:
        """
        Get coordinates of all atoms as three separate lists (x, y, z).

        Returns:
            Tuple containing lists of x, y, and z coordinates
        """
        x_coords = []
        y_coords = []
        z_coords = []

        for atom in self.__atoms:
            x_coords.append(atom.x)
            y_coords.append(atom.y)
            z_coords.append(atom.z)

        return [x_coords, y_coords, z_coords]

    def del_part(self, plane: Tuple[int, int, int], distance_from_origin: float) -> None:
        """
        Delete atoms on one side of a plane defined by Miller indices.

        The plane equation is: h*x + k*y + l*z <= distance_from_origin

        Args:
            plane: Miller indices (h, k, l) defining the plane
            distance_from_origin: Distance from origin to the plane
        """
        h, k, l = plane
        filtered_atoms = []

        for atom in self.__atoms:
            if (atom.x * h + atom.y * k + atom.z * l) <= distance_from_origin:
                filtered_atoms.append(atom)

        self.__atoms = filtered_atoms

    def cut_along_plane(self,
                        plane: Tuple[int, int, int],
                        d: float,
                        lattice_parameters: Tuple[float, float, float]) -> None:
        """
        Cut particle using a plane with lattice parameter normalization.

        The cutting condition is: (h*x/a + k*y/b + l*z/c) / d <= 1

        Args:
            plane: Miller indices (h, k, l)
            d: Distance parameter
            lattice_parameters: Lattice constants (a, b, c)
        """
        h, k, l = plane
        a, b, c = lattice_parameters

        filtered_atoms = []
        for atom in self.__atoms:
            condition = (atom.x * h / (a * d) +
                         atom.y * k / (b * d) +
                         atom.z * l / (c * d))
            if condition <= 1:
                filtered_atoms.append(atom)

        self.__atoms = filtered_atoms

    def cut_to_sphere(self,
                      radius: float,
                      center: Tuple[float, float, float] = (0, 0, 0)) -> None:
        """
        Cut particle to a spherical shape.

        Args:
            radius: Radius of the sphere
            center: Center coordinates of the sphere (x0, y0, z0)
        """
        x0, y0, z0 = center
        filtered_atoms = []

        for atom in self.__atoms:
            distance_squared = ((atom.x - x0) ** 2 +
                                (atom.y - y0) ** 2 +
                                (atom.z - z0) ** 2)
            if distance_squared <= radius ** 2:
                filtered_atoms.append(atom)

        self.__atoms = filtered_atoms

    def cut_to_cube(self, edge_length: float) -> None:
        """
        Cut particle to a cube shape centered at origin.

        Args:
            edge_length: Length of the cube edge
        """
        planes = [
            (1, 0, 0), (-1, 0, 0),  # x planes
            (0, 1, 0), (0, -1, 0),  # y planes
            (0, 0, 1), (0, 0, -1)  # z planes
        ]

        for plane in planes:
            self.del_part(plane, edge_length / 2)

    def shift_along_plane(self,
                          plane: Tuple[int, int, int],
                          d: float,
                          vector: Tuple[int, int, int],
                          vector_distance: float,
                          lattice_parameters: Tuple[float, float, float]) -> None:
        """
        Shift atoms along a plane in a specific direction.

        Args:
            plane: Miller indices (h, k, l) of the plane
            d: Distance parameter
            vector: Direction vector (u, v, w)
            vector_distance: Distance to shift
            lattice_parameters: Lattice constants (a, b, c)
        """
        h, k, l = plane
        u, v, w = vector
        a, b, c = lattice_parameters

        shift_vector = np.array([u * a, v * b, w * c]) * vector_distance

        if np.dot(plane, vector) == 0:
            for atom in self.__atoms:
                condition = (atom.x * h / (a * d) +
                             atom.y * k / (b * d) +
                             atom.z * l / (c * d))
                if condition > 1:
                    atom.xyz = np.array(atom.xyz) + shift_vector
        else:
            print("Warning: Non-conservative defect created!")

    def plane_shift_atoms(self,
                          plane: Tuple[int, int, int],
                          distance_from_origin: float,
                          vector: Tuple[int, int, int],
                          vector_distance: float,
                          symbols: List[str]) -> None:
        """
        Shift atoms of specific symbols along a plane.

        Args:
            plane: Miller indices (h, k, l)
            distance_from_origin: Distance parameter
            vector: Direction vector (u, v, w)
            vector_distance: Distance to shift
            symbols: List of chemical symbols to affect
        """
        h, k, l = plane
        u, v, w = vector
        dot_product = np.dot(plane, vector)

        if dot_product == 0:
            # Conservative shift
            shift_vector = vector_distance * np.array([u, v, w])
            for atom in self.__atoms:
                if atom.symbol in symbols:
                    condition = atom.x * h + atom.y * k + atom.z * l
                    if condition > distance_from_origin:
                        atom.xyz = np.array(atom.xyz) + shift_vector

        elif dot_product < 0:
            # Non-conservative shift (creates defects)
            print("Warning: Creating non-conservative defect!")

            shift_vector = vector_distance * np.array([u, v, w])
            epsilon = 0.01

            for atom in self.__atoms:
                if atom.symbol in symbols:
                    condition = atom.x * h + atom.y * k + atom.z * l

                    if (distance_from_origin + epsilon < condition <=
                            distance_from_origin + vector_distance + epsilon):
                        # Mark atom for deletion
                        atom.label = "Del"
                    elif condition > distance_from_origin + vector_distance + epsilon:
                        # Shift atom
                        atom.xyz = np.array(atom.xyz) + shift_vector

            # Remove marked atoms
            self.__atoms = [atom for atom in self.__atoms if atom.label != "Del"]

    def change_occupancy(self, label: str, value: float) -> None:
        """
        Change occupancy for atoms with specific label.

        Args:
            label: Atom label to match
            value: New occupancy value
        """
        for atom in self.__atoms:
            if atom.label == label:
                atom.occupancy = value

    def change_symbol(self, old_symbol: str, new_symbol: str) -> None:
        """
        Change chemical symbol for atoms.

        Args:
            old_symbol: Current symbol to replace
            new_symbol: New symbol to assign
        """
        for atom in self.__atoms:
            if atom.symbol == old_symbol:
                atom.symbol = new_symbol

    def info(self) -> None:
        """Print information about all atoms in the particle."""
        print(f"Particle with {self.num_of_atoms} atoms:")
        print("-" * 60)
        print("Symbol\t  X\t\tY\t\tZ\t\tOccupancy\tLabel")
        print("-" * 60)

        for atom in self.__atoms:
            print(f"{atom.symbol}\t  {atom.x:.4f}\t{atom.y:.4f}\t{atom.z:.4f}\t"
                  f"{atom.occupancy:.4f}\t\t{atom.label}")

    def transform(self, transform_matrix: np.ndarray) -> None:
        """
        Apply linear transformation to all atoms.

        Args:
            transform_matrix: 3x3 transformation matrix
        """
        for atom in self.__atoms:
            atom.xyz = np.matmul(np.array(atom.xyz), transform_matrix)

    def change_lattice_parameters(self,
                                  old_lattice_parameters: Tuple[float, float, float],
                                  new_lattice_parameters: Tuple[float, float, float]) -> None:
        """
        Scale coordinates based on lattice parameter changes.

        Args:
            old_lattice_parameters: Original lattice constants (a, b, c)
            new_lattice_parameters: New lattice constants (a', b', c')
        """
        a_old, b_old, c_old = old_lattice_parameters
        a_new, b_new, c_new = new_lattice_parameters

        transform_matrix = np.array([
            [a_new / a_old, 0, 0],
            [0, b_new / b_old, 0],
            [0, 0, c_new / c_old]
        ])

        self.transform(transform_matrix)

    def write_xyz(self, filepath: str) -> None:
        """
        Write particle to XYZ file format.

        Args:
            filepath: Path to output file
        """
        with open(filepath, "w") as f:
            f.write(f"{self.num_of_atoms}\n")
            f.write("structure\n")

            for atom in self.atoms:
                f.write(f"{atom.symbol}\t{atom.x:.4f}\t{atom.y:.4f}\t{atom.z:.4f}\n")

    def write_cif(self, filepath: str) -> None:
        """
        Write particle to CIF (Crystallographic Information File) format.

        Args:
            filepath: Path to output file
        """
        # Collect atom data
        data = []
        for atom in self.__atoms:
            data.append([atom.symbol, atom.x, atom.y, atom.z, atom.occupancy])

        # Create DataFrame
        structure = pd.DataFrame(data, columns=["Symbol", "X", "Y", "Z", "OCC"])

        # Shift to positive coordinates
        structure["X"] = structure["X"] - structure["X"].min()
        structure["Y"] = structure["Y"] - structure["Y"].min()
        structure["Z"] = structure["Z"] - structure["Z"].min()

        # Determine maximum dimension and scale to fractional coordinates
        max_coord = max(structure["X"].max(), structure["Y"].max(), structure["Z"].max())
        cell_length = max_coord * 1.1  # Add 10% padding

        structure["X_frac"] = structure["X"] / cell_length
        structure["Y_frac"] = structure["Y"] / cell_length
        structure["Z_frac"] = structure["Z"] / cell_length

        # Count symbols for labeling
        symbol_count = {}

        # Write CIF file
        with open(filepath, "w") as f:
            # Write header
            f.write("data_phase_1\n\n")

            # Chemical name
            chemical_name = ""
            for symbol in structure["Symbol"].unique():
                count = (structure["Symbol"] == symbol).sum()
                chemical_name += f"{symbol}{count}"
                symbol_count[symbol] = 0

            f.write(f"{'_chemical_name_common':<39} '{chemical_name}'\n")

            # Cell parameters
            f.write(f"{'_cell_length_a':<39} {cell_length:.6f}\n")
            f.write(f"{'_cell_length_b':<39} {cell_length:.6f}\n")
            f.write(f"{'_cell_length_c':<39} {cell_length:.6f}\n")
            f.write(f"{'_cell_angle_alpha':<39} 90.000000\n")
            f.write(f"{'_cell_angle_beta':<39} 90.000000\n")
            f.write(f"{'_cell_angle_gamma':<39} 90.000000\n")
            f.write(f"{'_cell_volume':<39} {cell_length ** 3:.6f}\n")

            # Space group
            f.write(f"{'_symmetry_space_group_name_H-M':<39} 'P 1'\n")
            f.write(f"{'_symmetry_Int_Tables_number':<39} 1\n\n")

            # Symmetry operations
            f.write("loop_\n")
            f.write("_space_group_symop_operation_xyz\n")
            f.write("   'x, y, z'\n\n")

            # Atom sites
            f.write("loop_\n")
            f.write("   _atom_site_label\n")
            f.write("   _atom_site_occupancy\n")
            f.write("   _atom_site_fract_x\n")
            f.write("   _atom_site_fract_y\n")
            f.write("   _atom_site_fract_z\n")
            f.write("   _atom_site_adp_type\n")
            f.write("   _atom_site_U_iso_or_equiv\n")
            f.write("   _atom_site_type_symbol\n")

            # Atom data
            for _, row in structure.iterrows():
                symbol = row["Symbol"]
                symbol_count[symbol] += 1
                label = f"{symbol}{symbol_count[symbol]}"

                f.write(f"   {label:<11}"
                        f"{row['OCC']:<8.4f}"
                        f"{row['X_frac']:<13.6f}"
                        f"{row['Y_frac']:<13.6f}"
                        f"{row['Z_frac']:<12.6f}"
                        f"{'Uiso':<6}"
                        f"{'1':<2}"
                        f"{symbol}\n")

    # Methods to be implemented
    def rotate(self) -> None:
        """Rotate the particle (to be implemented)."""
        pass

    def rotate_part(self, distance_from_origin: float) -> None:
        """
        Rotate part of the particle (to be implemented).

        Args:
            distance_from_origin: Distance parameter for rotation
        """
        pass


def read_xyz(filepath: str) -> 'Particle':
    """Read XYZ file and return Particle object."""

    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found: {filepath}")

    with open(filepath, 'r') as f:
        lines = [line.strip() for line in f if line.strip()]

    # Skip header (atom count and comment)
    data_lines = lines[2:] if len(lines) >= 2 else []

    atoms = []
    for line in data_lines:
        parts = line.split()
        if len(parts) >= 4:
            symbol = parts[0]
            xyz = list(map(float, parts[1:4]))
            atoms.append(Atom(symbol, xyz, label=symbol))

    return Particle(atoms)
