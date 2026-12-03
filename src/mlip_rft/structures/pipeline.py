"""Pipelines for transforming CMA-ES degrees of freedom into structures."""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import numpy as np
import numpy.typing as npt
from ase.atoms import Atoms
from ase.build import sort
from clinamen2.utils.structure_setup import (
    AnchorToImmutable,
    DofToAtoms,
    create_apply_weights,
    create_transform_dof,
)


def get_bulk(
    atoms: Atoms,
    bulk_range: tuple[float, float],
    surface_normal_axis: int,
) -> Atoms:
    """Extract bulk atoms whose scaled coordinate lies within a range.

    Atoms with scaled position along the surface normal axis between
    bulk_range[0] and bulk_range[1] (exclusive) are returned.

    Args:
        atoms: The full slab structure.
        bulk_range: Lower and upper bounds in scaled coordinates.
        surface_normal_axis: The axis index (0, 1, or 2) that corresponds
            to the surface normal direction.

    Returns:
        A copy containing only the bulk atoms.
    """
    bulk = atoms.copy()
    del bulk[
        [
            atom.index
            for atom in bulk
            if atom.scaled_position[surface_normal_axis] > bulk_range[1]
        ]
    ]
    del bulk[
        [
            atom.index
            for atom in bulk
            if atom.scaled_position[surface_normal_axis] < bulk_range[0]
        ]
    ]
    return bulk


def create_apply_mirror_symmetry(
    center: npt.NDArray | None = None,
    sort_atoms: bool = True,
) -> Callable:
    """Closure to create a function that mirrors a half-slab into a full slab.

    Each atom's scaled position is reflected through the given center,
    creating the opposite half of the slab. Positions are wrapped into
    [0, 1).

    Args:
        center: The mirror center in scaled coordinates.
        sort_atoms: If True, the resulting Atoms object is sorted by
            chemical symbol.

    Returns:
        Function that takes an Atoms object and returns the mirrored
        full-slab Atoms object.
    """

    if center is None:
        center = np.array([0.5, 0.5, 0.5])

    def apply_mirror_symmetry(atoms: Atoms) -> Atoms:
        result = atoms.copy()
        mirror = atoms.copy()
        frac = mirror.get_scaled_positions()
        frac = (frac - center) * np.array([-1.0, -1.0, -1.0]) + center
        frac %= 1.0
        mirror.set_scaled_positions(frac)
        result += mirror
        result.wrap()
        if sort_atoms:
            result = sort(result)
        return result

    return apply_mirror_symmetry


class SlabPipeline(NamedTuple):
    """Functions to be applied to CMA samples in reverse order.

    The pipeline is consumed by clinamen2's create_transform_dof, which
    applies each callable in reverse order, threading the output of each
    step as the input to the next.

    Fields are listed in application order (first applied first), so
    they appear reversed in the NamedTuple compared to the physical
    pipeline order.

    Args:
        anchor_to_immutable: Combine the movable atoms with immutable
            bulk atoms.
        apply_slab_symmetry: Build the opposite side of the slab by
            mirroring.
        dof_to_atoms: Construct an Atoms object from a CMA-ES sample
            vector.
        apply_weights: Dampen or amplify variation of CMA-ES variables.
    """

    anchor_to_immutable: Callable
    apply_slab_symmetry: Callable
    dof_to_atoms: Callable
    apply_weights: Callable


def prepare_bulk_dof_and_pipeline(
    founder: Atoms,
) -> tuple[npt.NDArray, Callable]:
    """Return all Cartesian positions and a direct bulk transform.

    Bulk sampling has no surface decomposition, mirroring, or immutable
    anchors. ``DofToAtoms`` is the complete transform from a CMA-ES vector to
    an ASE structure.
    """
    dof = np.asarray(founder.positions, dtype=float).reshape(-1)
    return dof, DofToAtoms(template_atoms=founder)


def prepare_dof_and_pipeline(
    founder: Atoms,
    cutoff: float = 0.6,
    bulk_range: tuple[float, float] = (0.4, 0.6),
    surface_normal_axis: int = 2,
) -> tuple[npt.NDArray, Callable]:
    """Set up the degrees of freedom and transform pipeline from a founder.

    Splits the founder slab into a movable overlayer (atoms above cutoff)
    and an immutable bulk (atoms within bulk_range). The overlayer atom
    positions are flattened into a DOF vector. The pipeline reconstructs
    the full slab by converting DOF to atoms, mirroring for symmetry,
    and anchoring the bulk.

    Args:
        founder: The full founder slab, centered at scaled 0.5 along the
            surface normal.
        cutoff: Scaled coordinate above which atoms belong to the movable
            overlayer.
        bulk_range: Lower and upper scaled-coordinate bounds for immutable
            bulk atoms.
        surface_normal_axis: Axis index corresponding to the surface
            normal direction.

    Returns:
        tuple containing

            - The initial DOF vector (flattened overlayer positions).
            - The transform function (DOF -> full-slab Atoms), compatible
              with clinamen2's CMA-ES evaluation interface.
    """
    slab = founder.copy()
    del slab[
        [
            atom.index
            for atom in slab
            if atom.scaled_position[surface_normal_axis] < cutoff
        ]
    ]
    dof = slab.positions.flatten()

    bulk = get_bulk(
        atoms=founder,
        bulk_range=bulk_range,
        surface_normal_axis=surface_normal_axis,
    )

    anchor_to_immutable = AnchorToImmutable(
        immutable_atoms=bulk, sort_atoms=True
    )
    apply_mirror_symmetry = create_apply_mirror_symmetry(sort_atoms=True)
    dof_to_atoms = DofToAtoms(template_atoms=slab)
    apply_weights = create_apply_weights(weights=np.ones(shape=dof.shape))

    pipeline = SlabPipeline(
        apply_weights=apply_weights,
        dof_to_atoms=dof_to_atoms,
        apply_slab_symmetry=apply_mirror_symmetry,
        anchor_to_immutable=anchor_to_immutable,
    )
    transform_dof = create_transform_dof(pipeline=pipeline)

    return dof, transform_dof
