"""Slab construction utilities for founder generation."""

from __future__ import annotations

import numpy as np
from ase.atoms import Atoms
from ase.build import sort
from ase.build.supercells import make_supercell


def _normal_axis(surface_normal: tuple[int, int, int]) -> int:
    return next(i for i, v in enumerate(surface_normal) if v != 0)


def prepare_slab(
    unit_cell: Atoms,
    transformation_matrix: list[list[int]],
    surface_normal: tuple[int, int, int],
    sym_cutoff: float,
) -> Atoms:
    """Build a symmetrized supercell slab from a 1x1 surface unit cell.

    Creates a supercell, strips atoms above the symmetry cutoff along
    the surface normal, and centers the slab at scaled coordinate 0.5.

    Args:
        unit_cell: The 1x1 bulk-cut surface slab with vacuum.
        transformation_matrix: 3x3 integer matrix for supercell generation.
        surface_normal: Unit vector indicating the surface normal
            direction, one of ``(1,0,0)``, ``(0,1,0)``, or ``(0,0,1)``.
        sym_cutoff: Scaled coordinate fraction above which atoms are
            removed to enforce symmetric terminations.

    Returns:
        The symmetrized, centered supercell slab.
    """
    axis = _normal_axis(surface_normal)

    supercell = sort(make_supercell(unit_cell, transformation_matrix))

    del supercell[
        [
            atom.index
            for atom in supercell
            if atom.scaled_position[axis] > sym_cutoff
        ]
    ]

    z_coords = supercell.get_scaled_positions()[:, axis]
    shift = np.min(np.abs(z_coords - 0.5))
    shift_vector = np.zeros(3)
    shift_vector[axis] = shift
    supercell.set_scaled_positions(
        supercell.get_scaled_positions() + shift_vector
    )

    return supercell
