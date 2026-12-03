"""Geometry utilities for 3D atomic structure manipulation."""

from __future__ import annotations

import copy
from typing import NamedTuple

import numpy as np
import numpy.typing as npt
from ase.atoms import Atoms
from ase.geometry import find_mic


def rotation_matrix_fixed_axis(axis: int, angle: float) -> npt.NDArray:
    """Generate a 3x3 rotation matrix for a given axis and angle.

    Args:
        axis: The rotation axis (0 for x, 1 for y, 2 for z).
        angle: The rotation angle in radians.

    Returns:
        The 3x3 rotation matrix.

    Raises:
        ValueError: If axis is not 0, 1, or 2.
    """
    c, s = np.cos(angle), np.sin(angle)

    if axis == 0:
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    elif axis == 1:
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    elif axis == 2:
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    else:
        raise ValueError("Axis must be 0 (x), 1 (y), or 2 (z).")


def _rotate_vector(
    vector: npt.NDArray, angle: float, axis: npt.NDArray
) -> npt.NDArray:
    """Rotate a vector by an angle around an arbitrary axis.

    Uses Rodrigues' rotation formula.

    Args:
        vector: The 3D vector to rotate.
        angle: The rotation angle in radians.
        axis: The rotation axis (must be a unit vector).

    Returns:
        The rotated vector.
    """
    k = np.array(
        [
            [0, -axis[2], axis[1]],
            [axis[2], 0, -axis[0]],
            [-axis[1], axis[0], 0],
        ]
    )
    rotation_matrix = (
        np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * (k @ k)
    )
    return rotation_matrix @ vector


def move_points_apart(
    pos1: npt.NDArray,
    pos2: npt.NDArray,
    move_distance: float,
    rng: np.random.Generator,
) -> tuple[npt.NDArray, npt.NDArray]:
    """Move two points apart by applying random rotations to the direction.

    The direction vector between the points is rotated by a random angle
    around a random axis before each point is moved in opposite directions.
    This avoids deterministic lock-in when resolving close contacts.

    Args:
        pos1: Position of the first point.
        pos2: Position of the second point.
        move_distance: The total distance by which the points should
            move apart.
        rng: Seeded random number generator for reproducibility.

    Returns:
        tuple containing

            - Updated position of the first point.
            - Updated position of the second point.

    Raises:
        ValueError: If the two points are identical.
    """
    direction = pos2 - pos1
    norm = np.linalg.norm(direction)
    if norm == 0:
        raise ValueError(
            "The two points are identical; cannot determine direction."
        )
    unit_direction = direction / norm

    angle = rng.uniform(0, np.pi / 6)
    random_axis = rng.random(3) - 0.5
    random_axis /= np.linalg.norm(random_axis)

    rotated1 = _rotate_vector(unit_direction, angle, random_axis)
    axis2 = rng.random(3) - 0.5
    axis2 /= np.linalg.norm(axis2)
    rotated2 = _rotate_vector(unit_direction, rng.uniform(0, np.pi / 6), axis2)

    displacement1 = (move_distance / 2) * rotated1
    displacement2 = (move_distance / 2) * rotated2

    return pos1 - displacement1, pos2 + displacement2


def inversion_about_point(
    atoms: Atoms, center: npt.NDArray | None = None
) -> Atoms:
    """Invert atomic positions about a point in scaled coordinates.

    Each atom's scaled position is reflected through the given center
    point. Positions are wrapped into [0, 1) afterwards.

    Args:
        atoms: The atomic structure to invert.
        center: The inversion center in scaled coordinates.

    Returns:
        A new Atoms object with the inverted positions.
    """
    if center is None:
        center = np.array([0.0, 0.0, 0.0])
    result = copy.deepcopy(atoms)
    frac_positions = atoms.get_scaled_positions()
    frac_positions = (frac_positions - center) * np.array([-1.0, -1.0, -1.0])
    frac_positions += center
    frac_positions %= 1.0
    result.set_scaled_positions(frac_positions)
    return result


def rotate_atoms(atoms: Atoms, axis: int, angle: float) -> Atoms:
    """Rotate atoms around a Cartesian axis.

    Args:
        atoms: The atomic structure to rotate.
        axis: The rotation axis (0 for x, 1 for y, 2 for z).
        angle: The rotation angle in degrees.

    Returns:
        A new Atoms object with rotated positions.
    """
    result = copy.deepcopy(atoms)
    rotation_matrix = rotation_matrix_fixed_axis(axis, np.radians(angle))
    result.set_positions(np.dot(result.positions, rotation_matrix.T))
    return result


def _pair_key(s1: str, s2: str) -> tuple[str, str]:
    a, b = sorted([s1, s2])
    return (a, b)


def resolve_close_points_with_pbc(
    atoms: Atoms,
    min_dists: dict[tuple[str, str], float],
    dampening: float = 0.1,
    seed: int = 0,
    movable: npt.NDArray | None = None,
) -> tuple[Atoms, bool]:
    """Resolve atom pairs that are closer than configured minimum distances.

    For each pair of atoms whose distance is below the threshold for
    their element types, the atoms are moved apart by a randomly
    rotated fraction of the required distance. Pairs of two fixed atoms
    are ignored; in a fixed/movable pair only the movable atom moves,
    by the full distance.

    Args:
        atoms: The atomic structure to adjust.
        min_dists: Minimum allowed distances keyed by sorted pairs of
            element symbols, e.g. ``{("O", "O"): 1.4, ("Ti", "O"): 1.8}``.
        dampening: Fraction of the required distance to move per step.
        seed: Seed for the random number generator.
        movable: Boolean mask of atoms that may move. ``None`` means all.

    Returns:
        tuple containing

            - The adjusted Atoms object.
            - True if at least one pair was modified.
    """
    rng = np.random.default_rng(seed=seed)

    positions = atoms.positions.copy()
    cell = atoms.cell
    pbc = atoms.pbc

    if movable is None:
        movable = np.ones(len(positions), dtype=bool)

    at_least_one = False

    for i in range(len(positions)):
        for j in range(i + 1, len(positions)):
            if not (movable[i] or movable[j]):
                continue
            _, distance = find_mic(positions[j] - positions[i], cell, pbc=pbc)
            pair = _pair_key(atoms.symbols[i], atoms.symbols[j])
            min_dist = min_dists.get(pair)
            if min_dist is None:
                continue

            if distance < min_dist:
                at_least_one = True
                new_i, new_j = move_points_apart(
                    pos1=positions[i],
                    pos2=positions[j],
                    move_distance=dampening * distance,
                    rng=rng,
                )
                if movable[i] and movable[j]:
                    positions[i], positions[j] = new_i, new_j
                elif movable[i]:
                    positions[i] += 2 * (new_i - positions[i])
                else:
                    positions[j] += 2 * (new_j - positions[j])
                for k in (i, j):
                    positions[k] = np.dot(
                        np.mod(np.dot(positions[k], np.linalg.inv(cell)), 1),
                        cell,
                    )

    result = copy.deepcopy(atoms)
    result.set_positions(positions)
    return result, at_least_one


class ZCheck(NamedTuple):
    max_z: float
    exceeds: bool


def check_z_position_exceeds_cutoff(atoms: Atoms, cutoff: float) -> ZCheck:
    """Check whether any atom's z-position exceeds a cutoff.

    Args:
        atoms: The atomic structure to check.
        cutoff: The z-coordinate threshold.

    Returns:
        A ``ZCheck`` NamedTuple with the maximum z-position and
        whether it exceeds the cutoff.
    """
    max_z = float(np.max(atoms.positions[:, 2]))
    return ZCheck(max_z=max_z, exceeds=max_z > cutoff)
