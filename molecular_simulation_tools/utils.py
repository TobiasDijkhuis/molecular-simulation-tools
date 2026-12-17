"""Collection of utility functions."""

import ast
import itertools
import os
import re
import sys
import warnings
from collections.abc import Iterable, Iterator, Sequence
from itertools import islice
from pathlib import Path
from random import random
from subprocess import run
from typing import Any, TypeVar, overload

import numpy as np
from ase import Atoms
from ase.build import add_vacuum
from ase.calculators.calculator import Calculator, all_changes
from ase.calculators.tip4p import angleHOH, rOH
from ase.neighborlist import build_neighbor_list
from scipy.signal import correlate
from scipy.spatial import ConvexHull
from scipy.stats import norm


def is_valid_python_code(code: str) -> bool:
    """Determine whether the string is valid python code.

    Parameters
    ----------
    code : str
        Python code

    Returns
    -------
    bool
        Whether `code` does not contain any SyntaxError

    """
    try:
        ast.parse(code)
    except SyntaxError:
        return False
    return True


def get_nyquist_frequency(dt: float) -> float:
    """Get the nyquist frequency.

    Parameters
    ----------
    dt : float
        Time between samples in s

    Returns
    -------
    nyquist_frequency : float
        Nyquist frequency in Hz

    """
    return 1.0 / (2.0 * dt)


def get_autocorrelation_function(x: np.ndarray) -> np.ndarray:
    """Get the autocorrelation function of x.

    Parameters
    ----------
    x : np.ndarray
        Array of length N

    Returns
    -------
    np.ndarray
        Array of length N

    """
    return correlate(x, x)[: len(x) + 1]


def get_moving_average(array: np.ndarray, window_size: int) -> np.ndarray:
    """Get the moving average of an array with a certain window size.

    Taken from https://stackoverflow.com/a/14314054.

    Parameters
    ----------
    array : np.ndarray
        array to be smoothed of length ``N``
    window_size : int
        window size

    Returns
    -------
    np.ndarray
        Array of length ``N - window_size + 1``

    """
    array = np.cumsum(array, dtype=float)
    array[window_size:] = array[window_size:] - array[:-window_size]  # noqa: PLR6104
    return array[window_size - 1 :] / window_size


def turn_grid_into_position_vectors(
    grid_matrices: tuple[np.ndarray, ...],
) -> np.ndarray:
    """Turn a grid created by :func:`numpy.meshgrid` into position vectors.

    Taken from https://stackoverflow.com/questions/12864445/how-to-convert-the-output-of-meshgrid-to-the-corresponding-array-of-points

    Parameters
    ----------
    grid_matrices : tuple[np.ndarray, ...]
        Tuple of N grid matrices with M points.

    Returns
    -------
    np.ndarray
        MxN numpy array of the grid positions in N dimensions.

    """
    return np.vstack(list(map(np.ravel, grid_matrices))).T


def correct_distance_for_pbc(distance: np.ndarray, box_length: float) -> np.ndarray:
    """Correct a distance for periodic boundary conditions.

    Parameters
    ----------
    distance : np.ndarray
        Array of distances
    box_length : float
        Length of the periodic box along the dimension of `distance`

    Returns
    -------
    distance : np.ndarray
        Corrected distance

    """
    distance[distance > box_length * 0.5] -= box_length
    distance[distance <= -box_length * 0.5] += box_length
    return distance


def convert_spherical_to_cartesian(r: float, theta: float, phi: float) -> np.ndarray:
    """Convert spherical coordinates to cartesian coordinates.

    See https://en.wikipedia.org/wiki/Spherical_coordinate_system#Cartesian_coordinates

    Parameters
    ----------
    r : float
        Radial distance
    theta : float
        Polar angle in radians
    phi : float
        Azimuthal angle in radians

    Returns
    -------
    np.ndarray
        numpy array containing (x, y, z)

    """
    return np.array(
        [
            r * np.sin(theta) * np.cos(phi),
            r * np.sin(theta) * np.sin(phi),
            r * np.cos(theta),
        ]
    )


def convert_cartesian_to_spherical(position: np.ndarray) -> tuple[float, float, float]:
    """Convert cartesian coordinates to spherical coordinates.

    See https://en.wikipedia.org/wiki/Spherical_coordinate_system#Cartesian_coordinates

    Parameters
    ----------
    position : np.ndarray
        Cartesian coordinate vector

    Returns
    -------
    tuple[float, float, float]
        Tuple containing (r, theta, phi)

    Raises
    ------
    ValueError
        If `position` is not a 3D vector, i.e. does not have shape ``(3,)``.

    """
    if not position.shape == (3,):
        raise ValueError()
    r: float = np.linalg.norm(position)  # type: ignore[assignment]
    theta = np.arccos(position[2] / r)
    phi = np.atan2(position[1], position[0])
    return r, theta, phi


def project_on_unit_sphere(vector: np.ndarray) -> np.ndarray:
    """Project a vector on the unit sphere, by dividing it by its length.

    Parameters
    ----------
    vector : np.ndarray
        N-dimensional vector

    Returns
    -------
    np.ndarray
        Vector projected on N-dimensional unit sphere

    """
    return vector / np.linalg.norm(vector)


def get_random_unit_vector(n: int = 1) -> np.ndarray:
    """Get a random vector on the unit sphere.

    Uses method described in https://mathworld.wolfram.com/SpherePointPicking.html

    Parameters
    ----------
    n : int
        Number of vectors to generate. Default = 1

    Returns
    -------
    vectors : np.ndarray
        Numpy matrix of shape Nx3, or just vector of shape (3,) if
        `n` is 1.

    """
    vectors = norm.rvs(size=(n, 3))
    vectors /= np.linalg.norm(vectors, axis=1)

    if n == 1:
        return vectors[0, :]
    return vectors


def sample_random_rotation() -> tuple[np.ndarray, float]:
    """Get a random rotation axis and rotation angle.

    Uses method described in https://math.stackexchange.com/questions/442418/random-generation-of-rotation-matrices

    Returns
    -------
    rotation_axis : np.ndarray
        3-dimensional rotation axis.
    rotation_angle : float
        Rotation angle in radians.

    """
    rotation_axis = get_random_unit_vector()
    rotation_angle = 2 * np.pi * random()
    return rotation_axis, rotation_angle


def check_same_number_of_atoms(frames: list[Atoms]) -> None:
    """Check that all frames have the same number of atoms.

    Parameters
    ----------
    frames : list[Atoms]
        Frames of the trajectory or calculations

    Raises
    ------
    ValueError
        If not all frames have the same number of atoms as the first frame.

    """
    n_atoms = len(frames[0])
    if not all(len(frame) == n_atoms for frame in frames[1:]):
        raise ValueError


def get_permutations_exchange_identical_atoms(
    atoms: Atoms,
    indices: Sequence[int] | None = None,
) -> list[list[int]]:
    """Get all possible permutations of `indices` that exchange identical atoms.

    Parameters
    ----------
    atoms : Atoms
        Atoms to permute.
    indices : Sequence[int] | None
        Indices of atoms to take into account in the permuting.
        If None, do all atoms. Default = None.

    Returns
    -------
    list[list[int]]
        List of possible correct permutations that exchange identical atoms.

    """
    if indices is None:
        indices = list(range(len(atoms)))
    permutations = [
        list(permutation) for permutation in itertools.permutations(indices)
    ]
    return [
        permutation
        for permutation in permutations
        if np.all(atoms.numbers[permutation] == atoms.numbers[indices])
    ]


def apply_permutation(
    atoms: Atoms,
    permuted_indices: Sequence[int],
    original_indices: Sequence[int] | None = None,
) -> Atoms:
    """Apply a permutatation to the atoms.

    Parameters
    ----------
    atoms : Atoms
        Atoms to permute.
    permuted_indices : Sequence[int]
        Permuted indices.
    original_indices : Sequence[int] | None
        Original indices of the permuted indices.
        If None, assume it is the sorted version of `permuted_indices`.
        Default = None.

    Returns
    -------
    new_atoms : Atoms
        Atoms with the permutation applied (i.e. the positions and numbers changed).

    Raises
    ------
    ValueError
        If `permuted_indices` and `original_indices` are not the same length.

    """
    if original_indices is None:
        original_indices = sorted(permuted_indices)

    if len(permuted_indices) != len(original_indices):
        raise ValueError

    new_atoms = atoms.copy()
    new_atoms.positions[permuted_indices] = atoms.positions[original_indices]
    new_atoms.numbers[permuted_indices] = atoms.numbers[original_indices]
    return new_atoms


def combine_overlapping_sets(list_of_sets: list[set[Any]]) -> list[set[Any]]:
    """Combine sets that have overlapping elements.

    Parameters
    ----------
    list_of_sets : list[set[Any]]
        List of sets with potentially overlapping elements.

    Returns
    -------
    list[set[Any]]
        List of sets, without overlapping elements.

    Examples
    --------
    >>> combine_overlapping_sets([{1,2,3},{3,4}])
    [{1, 2, 3, 4}]
    >>> combine_overlapping_sets([{1,2},{3,4}])
    [{1, 2}, {3, 4}]

    """
    remaining_sets = list_of_sets.copy()
    non_overlapping_sets = []

    while remaining_sets:
        merged = remaining_sets.pop()

        changed = True
        while changed:
            changed = False
            still_remaining = []

            for s in remaining_sets:
                if not merged.isdisjoint(s):
                    merged.update(s)
                    changed = True
                else:
                    still_remaining.append(s)

            remaining_sets = still_remaining

        non_overlapping_sets.append(merged)

    return non_overlapping_sets[::-1]


def sample_random_new_atom_location(
    atoms_to_place: Atoms,
    atoms: Atoms,
    minimum_distance: float,
    initial_spawn_distance: float | None = None,
    rtol: float = 1e-5,
    atol: float = 1e-8,
    n: int = 1,
    max_tries: int = 100,
) -> Atoms:
    """Sample a random new location to place Atoms.

    Parameters
    ----------
    atoms_to_place : Atoms
        Atoms to place. Can be more than one atom (i.e. the geometry is taken
        into account).
    atoms : Atoms
        Atoms to place `atoms_to_place` around.
    minimum_distance : float
        Minimum distance for the newly generated
        point to be from all other points
    initial_spawn_distance : float | None
        Initial distance from origin.
        If None, is the same as minimum_distance. Default = None
    rtol : float
        Relative tolerance. Default: 1e-5
    atol : float
        Absolute tolerance. Default: 1e-8
    n : int
        Number of times to place `atoms_to_place`. Default = 1.
    max_tries : int
        Maximum number of tries to make when placing `atoms_to_place`, i.e.
        random positions to sample. Default = 100.

    Returns
    -------
    atoms : Atoms
        Atoms with `atoms_to_place` placed randomly around `atoms` `n` times.

    Raises
    ------
    RuntimeError
        If the number of tries exceeds `max_tries`.

    """

    def get_all_distances(matrix_1: np.ndarray, matrix_2: np.ndarray) -> np.ndarray:
        n_points_1 = np.shape(matrix_1)[0]
        n_points_2 = np.shape(matrix_2)[0]

        distance_to_points = np.empty(shape=(n_points_1, n_points_2))
        for point in range(n_points_1):
            distance_to_points[point, :] = np.linalg.norm(
                matrix_1[point, :] - matrix_2, axis=1
            )
        return distance_to_points

    if n > 1:
        for _i in range(n):
            atoms = sample_random_new_atom_location(
                atoms_to_place,
                atoms,
                minimum_distance,
                initial_spawn_distance=initial_spawn_distance,
                rtol=rtol,
                atol=atol,
                max_tries=max_tries,
            )
        return atoms

    try_idx = 0
    distances = [sys.float_info.min]
    while try_idx < max_tries and np.min(distances) < minimum_distance:
        new_point = sample_new_point(
            atoms.positions,
            minimum_distance,
            initial_spawn_distance=initial_spawn_distance,
            rtol=rtol,
            atol=atol,
            n=1,
        )

        distances = get_all_distances(
            atoms_to_place.positions + new_point, atoms.positions
        )
        try_idx += 1

    if try_idx == max_tries:
        raise RuntimeError()

    atoms_placed = atoms_to_place.copy()
    atoms_placed.translate(new_point)
    atoms = atoms.copy()
    atoms += atoms_placed
    return atoms


def sample_new_point(
    points: np.ndarray,
    minimum_distance: float,
    initial_spawn_distance: float | None = None,
    rtol: float = 1e-5,
    atol: float = 1e-8,
    n: int = 1,
) -> np.ndarray:
    """Generate a new point in a random direction that is a certain distance from other points.

    Parameters
    ----------
    points : np.ndarray
        NxM array of coordinates of all old points,
        where N is the number of points and M the dimension
    minimum_distance : float
        Minimum distance for the newly generated
        point to be from all other points
    initial_spawn_distance : float | None
        Initial distance from origin.
        If None, is the same as minimum_distance. Default = None
    rtol : float
        Relative tolerance. Default: 1e-5
    atol : float
        Absolute tolerance. Default: 1e-8
    n : int
        number of points to generate. Default: 1

    Returns
    -------
    r_vec : np.ndarray
        Array of length M of coordinates of new point.
        Shape n*M if multiple points are being generated.

    Raises
    ------
    ValueError
        If `minimum_distance` or `initial_spawn_distance` is less or equal to 0

    """
    # If points is only a 1d array (when only one initial point is supplied)
    # make sure it is 2d so we index it correctly.
    points = np.atleast_2d(points)

    if n > 1:
        n_initial_points = np.shape(points)[0]

        new_points = np.zeros((n_initial_points + n, 3), dtype=float)

        # Add original points into this array
        new_points[:n_initial_points, :] = points

        # Overwrite original points
        points = new_points
        for i in range(n):
            new_point = sample_new_point(
                points[: n_initial_points + i, :],
                minimum_distance,
                initial_spawn_distance=initial_spawn_distance,
                rtol=rtol,
                atol=atol,
            )
            points[n_initial_points + i, :] = new_point
        return points[n_initial_points:, :]

    minimum_distance = float(minimum_distance)

    if initial_spawn_distance is None:
        initial_spawn_distance = minimum_distance

    if minimum_distance <= 0.0 or initial_spawn_distance <= 0.0:
        raise ValueError()

    r_unit = get_random_unit_vector()
    r_vec = r_unit * initial_spawn_distance

    distances = np.linalg.norm(points - r_vec, axis=1)
    while not np.isclose(np.min(distances), minimum_distance, rtol=rtol, atol=atol):
        min_distance_position = points[np.argmin(distances), :]
        r_length = np.linalg.norm(r_vec)

        b = 2.0 * r_length - 2.0 * np.dot(min_distance_position, r_unit)
        c = (
            -2.0 * r_length * np.dot(min_distance_position, r_unit)
            + np.linalg.norm(min_distance_position) ** 2
            - minimum_distance**2
            + r_length**2
        )

        roots = np.polynomial.polynomial.polyroots([c, b, 1.0])
        k = (roots[roots >= 0.0]).min()
        r_vec += k * r_unit

        distances = np.linalg.norm(points - r_vec, axis=1)
    return r_vec


def icosahedron_unit_sphere(level: int = 0, subdivision: int = 2) -> np.ndarray:
    """Get vertices of an icosahedron for even sampling of a unit sphere.

    Teanby et al, 2006. https://sci-hub.se/https://doi.org/10.1016/j.cageo.2006.01.007
    Recursive. Might be

    Parameters
    ----------
    level : int
        Level. Default = 1
    subdivision : int
        Prime integer, currently only 2 implemented. Default = 2

    Returns
    -------
    vertices : np.ndarray
        Numpy array of shape Nx3, with N vertices

    Raises
    ------
    NotImplementedError
        If `subdivision` is not 2
    ValueError
        If `level` is less than 0.

    """
    if subdivision != 2:
        msg = f"Only subdivision == 2 (bisection) is implemented at the moment, but was {subdivision}"
        raise NotImplementedError(msg)

    if subdivision not in {2, 3, 5, 7, 11}:
        # Check only up to 11 for now.
        msg = f"Subdivision needs to be a prime integer, but was {subdivision}"
        raise ValueError(msg)

    if level < 0:
        raise ValueError()

    if level == 0:
        phi = 2.0 * np.cos(np.pi / 5.0)
        vertices = np.array(
            [
                [0.0, phi, 1.0],
                [0.0, -phi, 1.0],
                [0.0, phi, -1.0],
                [0.0, -phi, -1.0],
                [1.0, 0.0, phi],
                [-1.0, 0.0, phi],
                [1.0, 0.0, -phi],
                [-1.0, 0.0, -phi],
                [phi, 1.0, 0.0],
                [-phi, 1.0, 0.0],
                [phi, -1.0, 0.0],
                [-phi, -1.0, 0.0],
            ]
        )
        normalization = 1.0 / np.sqrt(1.0 + 4.0 * (np.cos(np.pi / 5.0)) ** 2)
        return vertices * normalization

    vertices_below = icosahedron_unit_sphere(level - 1, subdivision=subdivision)
    hull = ConvexHull(points=vertices_below, incremental=False)
    triangle_indices = hull.simplices

    ntriangles = np.shape(triangle_indices)[0]

    new_points = np.empty(shape=(ntriangles * 3, 3))
    for triangle_idx in range(ntriangles):
        vertices_of_triangle = triangle_indices[triangle_idx, :]

        edges = itertools.combinations(iterable=vertices_of_triangle, r=2)

        new_points[triangle_idx * 3 : triangle_idx * 3 + 3, :] = np.array(
            [
                project_on_unit_sphere(np.sum(vertices_below[edge, :], axis=0))
                for edge in edges
            ]
        )
    vertices = np.unique(np.append(vertices_below, new_points, axis=0), axis=0)
    return vertices


def get_minimum_site_idx_for_binding_sites(
    binding_site_sets: list[set[int]],
    energies: list[float] | np.ndarray,
) -> list[int]:
    """Get the indices with the minimum energy out of sets of binding sites.

    Parameters
    ----------
    binding_site_sets : list[set[int]]
        List of sets of binding sites.
    energies : list[float] | np.ndarray
        Energies of each binding site.

    Returns
    -------
    minimum_for_each_set : list[int]
        Index for each binding site set corresponding to the minimum of that set.

    Raises
    ------
    ValueError
        If the length of `energies` is not the same as the total number of
        indices in `binding_site_sets`.

    """
    total_binding_sites = sum(
        len(binding_site_set) for binding_site_set in binding_site_sets
    )
    if len(energies) != total_binding_sites:
        msg = f"Length of energies ({len(energies)}) was not the same as the length of sites (total_binding_sites)"
        raise ValueError(msg)
    energies = np.asarray(energies)

    minimum_for_each_set = []
    for binding_site_set in binding_site_sets:
        binding_site_list = list(binding_site_set)
        min_index = np.argmin(energies[binding_site_list])
        minimum_for_each_set.append(binding_site_list[min_index])
    return minimum_for_each_set


def unwrap_trajectory_from_displacement(
    positions: np.ndarray, cell: np.ndarray
) -> np.ndarray:
    """Unwrap trajectory based on displacement between frames.

    Parameters
    ----------
    positions : np.ndarray
        Array of shape Nx3 of the wrapped positions over N frames.
    cell : np.ndarray
        3x3 array or 1d array of diagonal of cell lengths.

    Returns
    -------
    unwrapped_positions : np.ndarray
        Unwrapped positions.

    """
    if cell.ndim == 2:
        cell = np.diag(cell)
    diff = np.diff(positions, axis=0)
    diff = np.insert(diff, 0, 0, axis=0)
    is_currently_in_image = np.cumsum(np.sign(np.round(diff / (cell * 0.5))), axis=0)
    unwrapped_positions = positions - cell * is_currently_in_image
    return unwrapped_positions


def unwrap_all_atoms_from_displacement(frames: list[Atoms]) -> list[Atoms]:
    """Unwrap all atoms from a trajectory.

    Parameters
    ----------
    frames : list[Atoms]
        Frames to unwrap.

    Returns
    -------
    frames : list[Atoms]
        Unwrapped frames.

    """
    frames = [frame.copy() for frame in frames]
    for atom_idx in range(len(frames[0])):
        positions = np.asarray([frame.positions[atom_idx, :] for frame in frames])
        unwrapped_positions = unwrap_trajectory_from_displacement(
            positions, frames[0].cell
        )
        for frame_idx, frame in enumerate(frames):
            frame.positions[atom_idx, :] = unwrapped_positions[frame_idx, :]
    return frames


def get_tip4p_water() -> Atoms:
    """Get a water molecule to be used in a TIP4P potential.

    Returns
    -------
    water : Atoms
        Water molecule

    """
    x = angleHOH * np.pi / 180 / 2
    pos = [
        [0, 0, 0],
        [0, rOH * np.cos(x), rOH * np.sin(x)],
        [0, rOH * np.cos(x), -rOH * np.sin(x)],
    ]
    water = Atoms("OH2", positions=pos)
    return water


def get_water_molecule_in_box(repeat: int | tuple[int, int, int] = 1) -> Atoms:
    """Set up water box at 20 deg C density.

    Parameters
    ----------
    repeat : int | tuple[int, int, int]
        How many times to repeat the box. If an integer, repeat the same
        times in all dimensions. Default = 1.

    Returns
    -------
    atoms : Atoms
        Water molecule obtained with :func:`get_tip4p_water` in box with
        dimensions of those at 20 degrees C density.

    """
    water_molecule_axis_length = ((18.01528 / 6.022140857e23) / (0.9982 / 1e24)) ** (
        1 / 3.0
    )
    water_molecule = get_tip4p_water()
    atoms = water_molecule.copy()
    atoms.set_cell(
        (
            water_molecule_axis_length,
            water_molecule_axis_length,
            water_molecule_axis_length,
        )
    )
    atoms.center()
    atoms = atoms.repeat(repeat)
    atoms.set_pbc(True)
    return atoms


def find_all_numbers(string: str) -> dict[int, str]:
    """Find all numbers in a string.

    Parameters
    ----------
    string : str
        String to find numbers for.

    Returns
    -------
    dct : dict[int, str]
        Dictionary with keys the indices of where a number starts,
        and values the string that is that number.

    """
    dct = dict((m.start(), m.group()) for m in re.finditer(r"\d+", string))
    return dct


def convert_species_to_latex(
    species: str | list[str],
) -> str | list[str]:
    """Format a molecular formula as a LaTeX string, with correct sub- and superscripts.

    Parameters
    ----------
    species : str | list[str]
        Molecular formula (or list of formulas) to format.

    Returns
    -------
    formatted_species : str | list[str]
        Molecular formula formatted as LaTeX string.

    """
    if isinstance(species, list):
        formatted_species: list[str] = [
            convert_species_to_latex(spec) for spec in species
        ]  # ty: ignore[invalid-assignment]
        return formatted_species
    numbers = find_all_numbers(species)
    to_skip = 0
    for j, number in numbers.items():
        species = (
            species[: j + to_skip]
            + rf"$_{{{number}}}$"
            + species[j + to_skip + len(number) :]
        )
        to_skip += len(number) + 4

    # Replace all + and - with superscript + and -
    formatted_species = re.sub(r"([^ ])([+-])", r"\1$^{\2}$", species)

    # Correct all strings that have number sign to be correct
    # i.e. $_{number}^{sign}$
    # This would otherwise be wrongly spaced, as
    # $_{number}$$^{sign}$, leading to the sign being placed too far.
    formatted_species = formatted_species.replace(r"$$", "")

    return formatted_species


def convert_reaction_to_latex(
    reaction: str | list[str],
) -> str | list[str]:
    """Format a reaction such that it can nicely be formatted in LaTeX.

    Parameters
    ----------
    reaction : str | list[str]
        String of reagents and products.

    Returns
    -------
    str | list[str]
        Nicely formatted reaction

    """
    if isinstance(reaction, list):
        formatted_reactions: list[str] = [
            convert_reaction_to_latex(react) for react in reaction
        ]  # ty: ignore[invalid-assignment]
        return formatted_reactions
    reaction = reaction.replace("#", r"\#")
    reaction = reaction.replace("->", r"$\rightarrow$")
    return convert_species_to_latex(reaction)


_T = TypeVar("_T")

if sys.version_info >= (3, 12):
    from itertools import batched
else:

    def batched(iterable: Sequence[_T], chunk_size: int) -> Iterator[tuple[_T, ...]]:
        """Batch an iterable.

        Parameters
        ----------
        iterable : Sequence[_T]
            Iterable to chunk
        chunk_size : int
            Size of each batch

        Yields
        ------
        chunk : tuple[_T, ...]
            Chunks with at most `chunk_size` elements. The last chunk might have
            fewer elements.

        Raises
        ------
        ValueError
            If `chunk_size` is 0 or less.

        Notes
        -----
        If using python 3.12 or higher, :func:`itertools.batched` is used instead.

        """
        if chunk_size <= 0:
            msg = f"Batched chunk size needs to be greater than 0, but was {chunk_size}"
            raise ValueError(msg)
        iterator = iter(iterable)
        while chunk := tuple(islice(iterator, chunk_size)):
            yield chunk


def verify_is_water_molecule(
    indices: list[int], symbols: np.typing.NDArray[np.bytes_]
) -> None:
    """Verify that the indices and symbols correspond to a water molecule.

    Parameters
    ----------
    indices : list[int]
        List of indices that should correspond to water
    symbols : np.typing.NDArray[np.bytes_]
        Symbols of the entire structure

    Raises
    ------
    ValueError
        If the length of `indices` is not 3, or it does not correspond to ``"OH2"`` in that order.

    """
    if len(indices) != 3:
        msg = f"Expected number of neighbors of O to be 3 (including O itself), but got {len(indices)} (with symbols '{symbols[indices]}')"
        raise ValueError(msg)
    if not all(symbols[indices] == "OH2"):
        msg = f"Expected symbols 'OH2', got '{symbols[indices]}'"
        raise ValueError(msg)


def unwrap_bulk_water(
    water_bulk: Atoms, cutoffs: list | np.ndarray | None = None
) -> Atoms:
    """Unwrap bulk water along the z-axis.

    Parameters
    ----------
    water_bulk : Atoms
        Water bulk geometry
    cutoffs : list | np.ndarray | None
        Cutoffs for each atom. If None, use the :data:`ase.data.covalent_radii`.
        Default: None

    Returns
    -------
    water_bulk : Atoms
        Water bulk unwrapped along the z-axis.

    """
    water_bulk: Atoms = water_bulk.copy()

    positions = water_bulk.get_positions(wrap=True)
    neighbor_list = build_neighbor_list(
        water_bulk, self_interaction=True, cutoffs=cutoffs, bothways=True
    )
    unwrapped_positions = np.empty((len(water_bulk), 3))
    for atom_idx in range(0, len(water_bulk), 3):
        oxygen_atom_position = positions[atom_idx, :]

        indices, _offsets = neighbor_list.get_neighbors(atom_idx)

        unwrapped_positions[atom_idx, :] = oxygen_atom_position
        for neighboring_atom in indices:
            if neighboring_atom == atom_idx:
                continue
            z_displacement = positions[neighboring_atom, 2] - oxygen_atom_position[2]

            corrected_position = positions[neighboring_atom, :]
            if np.abs(z_displacement) >= water_bulk.cell[2, 2] / 2.0:
                corrected_position[2] -= water_bulk.cell[2, 2] * np.sign(z_displacement)
            unwrapped_positions[neighboring_atom, :] = corrected_position
    water_bulk.set_positions(unwrapped_positions)
    return water_bulk


def create_water_surface_from_bulk(
    water_bulk: Atoms,
    vacuum_height: int | float,
    verify_molecules: bool = True,
    cutoffs: list | np.ndarray | None = None,
) -> Atoms:
    """Create a water surface from a water bulk structure.

    Parameters
    ----------
    water_bulk : Atoms
        Water bulk structure
    vacuum_height : int | float
        Height of vacuum to add
    verify_molecules : bool
        Whether to verify that each formed molecule has the correct neighbors
        to be considered a water molecule using :func:`verify_is_water_molecule`.
        Default = True.
    cutoffs : list | np.ndarray | None
        Cutoffs for each atom. If None, use the :data:`ase.data.covalent_radii`.
        Default: None

    Returns
    -------
    water_surface : Atoms
        Water surface

    """
    unwrapped_water_bulk = unwrap_bulk_water(water_bulk, cutoffs=cutoffs)
    water_surface: Atoms = unwrapped_water_bulk.copy()
    add_vacuum(water_surface, vacuum_height)

    if not verify_molecules:
        return water_surface

    neighbor_list = build_neighbor_list(
        water_surface, self_interaction=True, cutoffs=cutoffs, bothways=True
    )
    for atom_idx in range(0, len(water_surface), 3):
        indices, _offsets = neighbor_list.get_neighbors(atom_idx)
        verify_is_water_molecule(indices, water_surface.symbols)
    return water_surface


def capitalize_each_word(string: str) -> str:
    """Capitalize each word in a string.

    Parameters
    ----------
    string : str
        String to capitalize

    Returns
    -------
    str
        Same string, with each word capitalized.

    Examples
    --------
    >>> capitalize_each_word("Hello world!")
    'Hello World!'

    """
    return " ".join(word.capitalize() for word in string.split())


def get_directory(path: str | Path) -> Path:
    """Get the directory from a filepath or return the directory.

    Parameters
    ----------
    path : str | Path
        Path that is either a directory or a file.

    Returns
    -------
    Path
        Directory

    Raises
    ------
    FileNotFoundError
        If `path` is not a file or a directory.

    """
    path = Path(path)

    if path.is_dir():
        return path
    elif path.is_file():
        return path.parent
    else:
        msg = f"Path '{path}' is not a file and not a directory."
        raise FileNotFoundError(msg)


def is_number(string: str) -> bool:
    """Get whether a number can be converted to a float.

    Parameters
    ----------
    string : str
        String to test

    Returns
    -------
    bool
        Whether the string can be turned into a number.

    """
    try:
        float(string)
        return True
    except ValueError:
        return False


def to_bool(string: str) -> bool:
    """Convert a string to a bool.

    Parameters
    ----------
    string : str
        String to convert.

    Returns
    -------
    bool
        Whet

    Raises
    ------
    ValueError
        When the bool could not be determined.

    """
    string = string.lower()
    if string in {"false", "f", "no", "n"}:
        return False
    if string in {"true", "t", "yes", "y"}:
        return True
    msg = f"Could not determine bool from string {string}"
    raise ValueError(msg)


def atoms_are_almost_equal(atoms: Atoms, other: Atoms, atol: float = 1e-5) -> bool:
    """Test whether the atoms are equal, to some tolerance on the positions.

    Parameters
    ----------
    atoms : Atoms
        Atoms instance to compare
    other : Atoms
        Other atoms to compare to
    atol : float
        Absolute tolerance to compare positions. Default = 1e-5.

    Returns
    -------
    bool
        Whether the atoms have the same number of atoms, symbols and
        (within tolerance) positions.

    """
    return bool(
        len(atoms) == len(other)
        and np.all(atoms.symbols == other.symbols)
        and np.allclose(atoms.positions, other.positions, atol=atol)
    )


class CachedCalculator(Calculator):
    """Calculator instance that takes energies from a cache."""

    implemented_properties = ["energy"]

    def __init__(self, cache_atoms: Iterable[Atoms], atol: float = 1e-5):
        """Initialize the calculator.

        Parameters
        ----------
        cache_atoms : Iterable[Atoms]
            Atoms to put in the cache.
        atol : float
            Absolute tolerance to compare equality of positions between Atoms.
            Default = 1e-5 (good value for reading from ORCA output or xyz files).

        Raises
        ------
        ValueError
            If `cache_atoms` is empty.

        """
        Calculator.__init__(self)
        cache_atoms = list(cache_atoms)
        if not cache_atoms:
            msg = "'cache_atoms' was empty."
            raise ValueError(msg)
        self._cached_atoms = cache_atoms
        self._atol = atol

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: list[str] | None = None,
        system_changes: list[str] = all_changes,
    ) -> None:
        """Calculate the `properties` of the `atoms`, and store it in `self.results`.

        Parameters
        ----------
        atoms : Atoms | None
            Atoms to calculate. If None, use the cached atoms.
            Default = None.
        properties : list[str] | None
            Properties to calculate. If None, use `self.implemented_properties`.
            Default = None.
        system_changes : list[str]
            Changes of the atoms. Default = :data:`ase.calculators.calculator.all_changes`.

        """
        if properties is None:
            properties = self.implemented_properties
        Calculator.calculate(self, atoms, properties, system_changes)
        self.atoms: Atoms

        for cached_atom in self._cached_atoms:
            if atoms_are_almost_equal(cached_atom, self.atoms, atol=self._atol):
                self.results = {
                    "energy": cached_atom.get_potential_energy(),
                }
                return

        self.results["energy"] = 0.0


def get_maximum_num_workers(max_workers: int) -> int:
    """Get the maximum number of workers.

    Parameters
    ----------
    max_workers : int
        Maximum number of workers set by the user. If -1, uses all available cores.

    Returns
    -------
    int
        Maximum number of workers

    Raises
    ------
    RuntimeError
        If :func:`os.cpu_count()` cannot determine the number of cpu cores on the system,
        and `max_workers` is -1.

    """
    cpu_count = os.cpu_count()
    if cpu_count is None:
        if max_workers == -1:
            msg = "`max_workers` was -1, but `os.cpu_count()` returned None. Could not determine number of workers."
            raise RuntimeError(msg)
        warnings.warn(
            f"`os.cpu_count()` returned None, so cannot check number of workers. Using {max_workers=}",
            category=RuntimeWarning,
            stacklevel=2,
        )
        return max_workers

    if max_workers == -1:
        return cpu_count - 1

    if max_workers < cpu_count:
        return max_workers

    warnings.warn(
        f"`max_workers` was larger than or equal to the number of cores on the system ({max_workers}>={cpu_count}). Using {cpu_count - 1} workers instead.",
        category=RuntimeWarning,
        stacklevel=2,
    )
    return cpu_count - 1


def translate_to_center_of_cell(
    atoms: Atoms, position: np.ndarray, which: str = "xyz"
) -> Atoms:
    """Translate a `position` to the center of the cell.

    Parameters
    ----------
    atoms : Atoms
        Atoms to translate.
    position : np.ndarray
        Position to be the new center of the cell.
    which : str
        Which axes to translate. Default = "xyz".

    Returns
    -------
    atoms : Atoms
        Atoms with `position` translated at the center of the cell,
        in dimensions `which`.

    Raises
    ------
    ValueError
        If `atoms.cell` is None, or not all dimensions of the cell are periodic.

    """
    atoms: Atoms = atoms.copy()
    if atoms.cell is None or not all(atoms.pbc):
        msg = f"Atoms are not fully periodic. Cell: {atoms.cell}, pbc: {atoms.pbc}"
        raise ValueError(msg)

    cell = np.diag(atoms.cell)
    which = which.lower()
    if "x" in which:
        x_translation = cell[0] / 2 - position[0]
    else:
        x_translation = 0
    if "y" in which:
        y_translation = cell[1] / 2 - position[1]
    else:
        y_translation = 0
    if "z" in which:
        z_translation = cell[2] / 2 - position[2]
    else:
        z_translation = 0
    translation = np.stack((x_translation, y_translation, z_translation), axis=-1)
    atoms.translate(translation)
    atoms.wrap()
    return atoms


@overload
def get_first(iterable: list[_T]) -> tuple[_T, list[_T]]: ...
@overload
def get_first(iterable: tuple[_T, ...]) -> tuple[_T, tuple[_T, ...]]: ...
@overload
def get_first(iterable: Sequence[_T]) -> tuple[_T, Sequence[_T]]: ...
@overload
def get_first(iterable: Iterator[_T]) -> tuple[_T, Iterator[_T]]: ...
def get_first(
    iterable: Iterator[_T] | Sequence[_T],
) -> tuple[_T, Iterator[_T] | Sequence[_T]]:
    """Get the first item from an iterator, without exhausting it.

    Parameters
    ----------
    iterable : Iterator[_T] | Sequence[_T]
        Iterable. Can be a list, tuple or generator.

    Returns
    -------
    item : _T
        first item in the iterable
    Iterator[_T] | Sequence[_T]
        Unchanged `iterable`.

    """
    if isinstance(iterable, Sequence):
        return iterable[0], iterable

    item = next(iterable)
    return item, itertools.chain([item], iterable)


def is_slurm_active() -> bool:
    """Run a command to find out if slurm is installed and active.

    Returns
    -------
    bool
        whether slurm is installed and active.

    """
    try:
        command = run(["sacct", "--version"], capture_output=True, text=True)
    except FileNotFoundError:
        return False
    return not command.stderr
