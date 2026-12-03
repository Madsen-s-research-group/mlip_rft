"""Configuration dataclasses and TOML loader for founder generation."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class BC2Config:
    bond_length: float
    bond_angle: float


@dataclass
class BCConfig:
    bond_length: float


@dataclass
class BuildingBlocksConfig:
    BC2: BC2Config
    BC: BCConfig


@dataclass
class AdatomCounts:
    BC2: int = 0
    BC: int = 0
    B: int = 0
    C: int = 0


@dataclass
class SupercellConfig:
    transformation_matrix: list[list[int]]
    surface_normal: tuple[int, int, int]


@dataclass
class SlabConfig:
    sym_cutoff: float
    height_cutoff: float


@dataclass
class PlacementRegion:
    """In-plane box, in scaled coordinates, that restricts placement sites.

    ``a`` and ``b`` are ``[lower, upper)`` bounds along the first and second
    in-plane cell axes (the two axes other than the surface normal).
    """

    a: tuple[float, float]
    b: tuple[float, float]

    def __post_init__(self) -> None:
        for name, (lower, upper) in (("a", self.a), ("b", self.b)):
            if not (0.0 <= lower < upper <= 1.0):
                raise ValueError(
                    f"region.{name} must satisfy 0 <= lower < upper <= 1"
                )


@dataclass
class PlacementConfig:
    layer_tolerance: float = 1.0
    distance_to_overlayer: float = 1.7
    match_type: str = "C"
    random_in_plane: bool = False
    region: PlacementRegion | None = None


@dataclass
class ResolutionConfig:
    max_attempts: int = 15
    dampening: float = 0.05
    rattle: float | None = None


_UNIT_VECTORS = {(1, 0, 0), (0, 1, 0), (0, 0, 1)}


def _validate_surface_normal_preserved(
    matrix: list[list[int]],
    normal: tuple[int, int, int],
) -> None:
    if normal not in _UNIT_VECTORS:
        raise ValueError(
            f"surface_normal must be one of {_UNIT_VECTORS}, got {normal}"
        )

    axis = next(i for i, v in enumerate(normal) if v != 0)
    expected_row = [0, 0, 0]
    expected_row[axis] = 1

    if matrix[axis] != expected_row:
        raise ValueError(
            f"Row {axis} of transformation_matrix must be {expected_row} "
            f"to preserve surface normal axis, got {matrix[axis]}"
        )

    for i in range(3):
        if i != axis and matrix[i][axis] != 0:
            raise ValueError(
                f"Column {axis} in row {i} must be 0 to preserve surface "
                f"normal, got matrix[{i}][{axis}] = {matrix[i][axis]}"
            )


@dataclass
class FounderConfig:
    bulk_cell: Path
    atom_types: dict[str, str]
    min_dists: dict[str, float]
    supercell: SupercellConfig
    building_blocks: BuildingBlocksConfig
    adatoms: AdatomCounts
    slab: SlabConfig
    placement: PlacementConfig
    resolution: ResolutionConfig

    def __post_init__(self) -> None:
        _validate_surface_normal_preserved(
            self.supercell.transformation_matrix,
            self.supercell.surface_normal,
        )
        if self.building_blocks.BC2.bond_length <= 0:
            raise ValueError("bond_length must be > 0")
        if self.building_blocks.BC.bond_length <= 0:
            raise ValueError("bond_length must be > 0")
        if not (0 < self.building_blocks.BC2.bond_angle < 180):
            raise ValueError("bond_angle must be between 0 and 180")


def _parse_supercell(raw: dict[str, Any]) -> SupercellConfig:
    matrix = raw["transformation_matrix"]
    if len(matrix) != 3 or any(len(row) != 3 for row in matrix):
        raise ValueError("transformation_matrix must be a 3x3 matrix")

    normal = tuple(raw["surface_normal"])
    if len(normal) != 3:
        raise ValueError("surface_normal must be a 3-element list")

    return SupercellConfig(
        transformation_matrix=[[int(v) for v in row] for row in matrix],
        surface_normal=normal,
    )


def _parse_building_blocks(raw: dict[str, Any]) -> BuildingBlocksConfig:
    bc2 = raw["BC2"]
    bc = raw["BC"]
    return BuildingBlocksConfig(
        BC2=BC2Config(
            bond_length=float(bc2["bond_length"]),
            bond_angle=float(bc2["bond_angle"]),
        ),
        BC=BCConfig(bond_length=float(bc["bond_length"])),
    )


def _parse_adatoms(raw: dict[str, Any]) -> AdatomCounts:
    return AdatomCounts(
        BC2=int(raw.get("BC2", 0)),
        BC=int(raw.get("BC", 0)),
        B=int(raw.get("B", 0)),
        C=int(raw.get("C", 0)),
    )


def _parse_slab(raw: dict[str, Any]) -> SlabConfig:
    return SlabConfig(
        sym_cutoff=float(raw["sym_cutoff"]),
        height_cutoff=float(raw["height_cutoff"]),
    )


def _parse_bounds(raw: dict[str, Any], name: str) -> tuple[float, float]:
    bounds = raw[name]
    if len(bounds) != 2:
        raise ValueError(f"region.{name} must be [lower, upper]")
    return float(bounds[0]), float(bounds[1])


def _parse_region(raw: dict[str, Any]) -> PlacementRegion:
    return PlacementRegion(
        a=_parse_bounds(raw, "a"), b=_parse_bounds(raw, "b")
    )


def _parse_placement(raw: dict[str, Any]) -> PlacementConfig:
    region = raw.get("region")
    return PlacementConfig(
        layer_tolerance=float(raw.get("layer_tolerance", 1.0)),
        distance_to_overlayer=float(raw.get("distance_to_overlayer", 1.7)),
        match_type=str(raw.get("match_type", "C")),
        random_in_plane=bool(raw.get("random_in_plane", False)),
        region=_parse_region(region) if region is not None else None,
    )


def _parse_resolution(raw: dict[str, Any]) -> ResolutionConfig:
    return ResolutionConfig(
        max_attempts=int(raw.get("max_attempts", 15)),
        dampening=float(raw.get("dampening", 0.05)),
        rattle=float(raw["rattle"]) if "rattle" in raw else None,
    )


def load_founder_config(path: Path) -> FounderConfig:
    with open(path, "rb") as f:
        data = tomllib.load(f)

    bulk_cell = Path(data["bulk_cell"])
    if not bulk_cell.is_absolute():
        bulk_cell = (path.resolve().parent / bulk_cell).resolve()
    atom_types = {str(k): str(v) for k, v in data["atom_types"].items()}
    min_dists = {str(k): float(v) for k, v in data["min_dists"].items()}

    supercell = _parse_supercell(data["supercell"])
    building_blocks = _parse_building_blocks(data["building_blocks"])
    adatoms = _parse_adatoms(data["adatoms"])
    slab = _parse_slab(data["slab"])
    placement = _parse_placement(data["placement"])
    resolution = _parse_resolution(data["resolution"])

    return FounderConfig(
        bulk_cell=bulk_cell,
        atom_types=atom_types,
        min_dists=min_dists,
        supercell=supercell,
        building_blocks=building_blocks,
        adatoms=adatoms,
        slab=slab,
        placement=placement,
        resolution=resolution,
    )
