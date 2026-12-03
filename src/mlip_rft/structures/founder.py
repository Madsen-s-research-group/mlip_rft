"""Loading and generation of founder structures for surface slabs."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import numpy as np
import numpy.typing as npt
from ase.atoms import Atoms
from ase.build import sort
from ase.geometry import find_mic
from ase.io import read

from mlip_rft.structures.config import FounderConfig
from mlip_rft.structures.geometry import (
    check_z_position_exceeds_cutoff,
    inversion_about_point,
    resolve_close_points_with_pbc,
    rotate_atoms,
)
from mlip_rft.structures.slab import _normal_axis, prepare_slab


def load_founder(path: Path) -> Atoms:
    """Load a pre-built founder slab from a file.

    Accepts any format supported by ASE (POSCAR, XYZ, etc.).

    Args:
        path: Path to the structure file.

    Returns:
        The founder structure as an ASE Atoms object.
    """
    return cast(Atoms, read(path))


def _pair_key(s1: str, s2: str) -> tuple[str, str]:
    a, b = sorted([s1, s2])
    return (a, b)


def _map_min_dists(config: FounderConfig) -> dict[tuple[str, str], float]:
    atom_types = config.atom_types
    result: dict[tuple[str, str], float] = {}
    for key, value in config.min_dists.items():
        a_key, b_key = key.split("_")
        elem_a, elem_b = atom_types[a_key], atom_types[b_key]
        result[_pair_key(elem_a, elem_b)] = value
    return result


def _in_placement_region(slab: Atoms, config: FounderConfig) -> npt.NDArray:
    region = config.placement.region
    if region is None:
        return np.ones(len(slab), dtype=bool)

    normal_axis = _normal_axis(config.supercell.surface_normal)
    in_plane_axes = [axis for axis in range(3) if axis != normal_axis]
    scaled = slab.get_scaled_positions(wrap=True)

    mask = np.ones(len(slab), dtype=bool)
    for axis, (lower, upper) in zip(
        in_plane_axes, (region.a, region.b), strict=True
    ):
        mask &= (scaled[:, axis] >= lower) & (scaled[:, axis] < upper)
    return mask


def _find_bridge_indices(slab: Atoms, config: FounderConfig) -> npt.NDArray:
    normal_axis = _normal_axis(config.supercell.surface_normal)
    positions_along_normal = slab.positions[:, normal_axis]
    in_region = _in_placement_region(slab, config)
    if not in_region.any():
        return np.array([], dtype=int)
    # The top layer is measured within the region, so features outside it
    # (e.g. a raised island) cannot hide the region's own terrace.
    max_pos = np.max(positions_along_normal[in_region])

    mask = (
        in_region
        & (np.array(slab.symbols) == config.placement.match_type)
        & (
            max_pos - positions_along_normal
            <= config.placement.layer_tolerance
        )
    )
    return np.where(mask)[0]


def _build_block_list(config: FounderConfig) -> list[str]:
    block_list: list[str] = []
    for block_type in ("BC2", "BC", "B", "C"):
        count = getattr(config.adatoms, block_type)
        block_list.extend([block_type] * count)
    return block_list


def _create_block_template(block_type: str, config: FounderConfig) -> Atoms:
    b_elem = config.atom_types["B"]
    c_elem = config.atom_types["C"]

    if block_type == "BC2":
        bb = config.building_blocks.BC2
        half_angle = np.radians(bb.bond_angle / 2)
        bond_length = bb.bond_length
        dx = bond_length * np.sin(half_angle)
        dz = bond_length * np.cos(half_angle)
        positions = [
            [0.0, 0.0, 0.0],
            [dx, 0.0, dz],
            [-dx, 0.0, dz],
        ]
        symbols = [b_elem, c_elem, c_elem]
    elif block_type == "BC":
        bc_bb = config.building_blocks.BC
        a = bc_bb.bond_length / np.sqrt(2)
        positions = [
            [0.0, 0.0, 0.0],
            [0.0, a, a],
        ]
        symbols = [b_elem, c_elem]
    elif block_type == "B":
        positions = [[0.0, 0.0, 0.0]]
        symbols = [b_elem]
    elif block_type == "C":
        positions = [[0.0, 0.0, 0.0]]
        symbols = [c_elem]
    else:
        raise ValueError(f"Unknown block type: {block_type}")

    return Atoms(symbols=symbols, positions=positions)


def _place_block(
    block_type: str,
    bridge_position: npt.NDArray,
    config: FounderConfig,
    rng: np.random.Generator,
    max_angle: float,
) -> Atoms:
    template = _create_block_template(block_type, config)

    if block_type == "BC2":
        angle_z = rng.uniform(-180, 180)
        template = rotate_atoms(template, axis=2, angle=angle_z)
        max_tilt = min(90.0, max_angle)
        for axis in (0, 1):
            tilt = rng.uniform(-max_tilt, max_tilt)
            template = rotate_atoms(template, axis=axis, angle=tilt)
    elif block_type == "BC":
        angle_z = rng.uniform(-180, 180)
        template = rotate_atoms(template, axis=2, angle=angle_z)
        if rng.random() < 0.5:
            template.positions[1, 1] *= -1

    rattle = config.resolution.rattle
    if rattle is not None and rattle > 0:
        template.positions += rng.normal(0, rattle, template.positions.shape)

    target = bridge_position.copy()
    target[2] += config.placement.distance_to_overlayer
    template.positions += target

    return template


def _has_close_contacts(
    atoms: Atoms,
    min_dists: dict[tuple[str, str], float],
    movable: npt.NDArray,
) -> bool:
    positions = atoms.positions
    cell = atoms.cell
    pbc = atoms.pbc
    symbols = atoms.symbols

    for i in range(len(positions)):
        for j in range(i + 1, len(positions)):
            if not (movable[i] or movable[j]):
                continue
            _, distance = find_mic(positions[j] - positions[i], cell, pbc=pbc)
            pair = _pair_key(symbols[i], symbols[j])
            min_dist = min_dists.get(pair)
            if min_dist is not None and distance < min_dist:
                return True
    return False


def _movable_mask(atoms: Atoms, n_slab: int) -> npt.NDArray:
    """Placed atoms (index >= n_slab) move; slab atoms never do."""
    movable = np.zeros(len(atoms), dtype=bool)
    movable[n_slab:] = True
    return movable


def build_random_founder(
    unit_cell: Atoms, config: FounderConfig, seed: int = 0
) -> tuple[Atoms, bool]:
    """Generate a founder slab by placing adatom building blocks on a surface.

    Args:
        unit_cell: The 1x1 bulk-cut surface slab with vacuum.
        config: Founder generation configuration.
        seed: Seed for the random number generator.

    Returns:
        tuple containing

            - The founder structure (full slab + overlayer + mirrored overlayer).
            - True if generation succeeded.
    """
    rng = np.random.default_rng(seed=seed)

    slab = prepare_slab(
        unit_cell,
        config.supercell.transformation_matrix,
        config.supercell.surface_normal,
        config.slab.sym_cutoff,
    )

    bridge_indices = _find_bridge_indices(slab, config)

    block_list = _build_block_list(config)
    if len(block_list) > len(bridge_indices):
        return slab, False
    if len(block_list) == 0:
        return slab, True

    min_dists = _map_min_dists(config)

    rng.shuffle(bridge_indices)
    bridge_positions = slab.positions[bridge_indices[: len(block_list)]]

    n_slab = len(slab)

    for attempt in range(config.resolution.max_attempts):
        max_angle = 30.0 * (attempt + 1)

        overlayer = Atoms()
        overlayer.cell = slab.cell
        overlayer.pbc = slab.pbc

        for i, block_type in enumerate(block_list):
            block = _place_block(
                block_type,
                bridge_positions[i],
                config,
                rng,
                max_angle,
            )
            overlayer += block

        combined = slab.copy()
        combined += overlayer

        movable = _movable_mask(combined, n_slab)
        inner_seed = seed + attempt
        for _ in range(30):
            combined, modified = resolve_close_points_with_pbc(
                combined,
                min_dists=min_dists,
                dampening=max(0.2, config.resolution.dampening),
                seed=inner_seed,
                movable=movable,
            )
            if not modified:
                break

        resolved_slab = combined[:n_slab]
        resolved_overlayer = combined[n_slab:]

        z_check = check_z_position_exceeds_cutoff(
            resolved_overlayer, config.slab.height_cutoff
        )
        if z_check.exceeds:
            continue

        if _has_close_contacts(combined, min_dists, movable):
            continue

        inverted = inversion_about_point(
            resolved_overlayer, center=np.array([0.5, 0.5, 0.5])
        )
        result = resolved_slab.copy()
        result += resolved_overlayer
        result += inverted

        result_movable = _movable_mask(result, n_slab)
        for _ in range(10):
            result, modified = resolve_close_points_with_pbc(
                result,
                min_dists=min_dists,
                dampening=max(0.2, config.resolution.dampening),
                seed=inner_seed + 100,
                movable=result_movable,
            )
            if not modified:
                break

        result = sort(result)
        return result, True

    return slab, False
