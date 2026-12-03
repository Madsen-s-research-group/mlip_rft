from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
from ase.atoms import Atoms
from ase.io import write

from mlip_rft.structures.config import (
    AdatomCounts,
    BC2Config,
    BCConfig,
    BuildingBlocksConfig,
    FounderConfig,
    PlacementConfig,
    PlacementRegion,
    ResolutionConfig,
    SlabConfig,
    SupercellConfig,
)
from mlip_rft.structures.founder import (
    _find_bridge_indices,
    build_random_founder,
    load_founder,
)
from mlip_rft.structures.slab import prepare_slab


def test_load_founder_from_poscar():
    atoms = Atoms(
        "SrTiO3",
        positions=[
            [0.0, 0.0, 0.0],
            [0.5, 0.5, 0.5],
            [0.0, 0.5, 0.5],
            [0.5, 0.0, 0.5],
            [0.5, 0.5, 0.0],
        ],
        cell=[3.9, 3.9, 3.9],
        pbc=True,
    )

    with tempfile.NamedTemporaryFile(suffix=".poscar", delete=False) as f:
        write(f.name, atoms, format="vasp", direct=False, vasp5=True)

    result = load_founder(Path(f.name))

    assert isinstance(result, Atoms)
    assert len(result) == 5
    assert list(result.symbols) == ["Sr", "Ti", "O", "O", "O"]


def _make_simple_slab() -> Atoms:
    return Atoms(
        "OSrTi",
        scaled_positions=[
            [0.5, 0.5, 0.55],
            [0.5, 0.5, 0.50],
            [0.5, 0.5, 0.45],
        ],
        cell=[4.0, 4.0, 20.0],
        pbc=[True, True, True],
    )


def _minimal_config(
    *,
    adatoms: AdatomCounts | None = None,
    slab: SlabConfig | None = None,
    placement: PlacementConfig | None = None,
    resolution: ResolutionConfig | None = None,
) -> FounderConfig:
    return FounderConfig(
        bulk_cell=Path("data/slabs/dummy.vasp"),
        atom_types={"A": "Sr", "B": "Ti", "C": "O"},
        min_dists={"B_B": 2.5, "B_C": 1.8, "C_C": 1.4},
        supercell=SupercellConfig(
            transformation_matrix=[[1, 0, 0], [0, 1, 0], [0, 0, 1]],
            surface_normal=(0, 0, 1),
        ),
        building_blocks=BuildingBlocksConfig(
            BC2=BC2Config(bond_length=1.7, bond_angle=109.5),
            BC=BCConfig(bond_length=1.7),
        ),
        adatoms=adatoms or AdatomCounts(),
        slab=slab or SlabConfig(sym_cutoff=0.75, height_cutoff=15.0),
        placement=placement
        or PlacementConfig(
            layer_tolerance=2.0,
            distance_to_overlayer=2.0,
            match_type="O",
            random_in_plane=False,
        ),
        resolution=resolution
        or ResolutionConfig(max_attempts=15, dampening=0.05, rattle=None),
    )


def test_build_random_founder_single_B_adatom():
    slab = _make_simple_slab()
    config = _minimal_config(adatoms=AdatomCounts(BC2=0, BC=0, B=1, C=0))

    result, success = build_random_founder(slab, config, seed=42)

    assert success is True
    assert isinstance(result, Atoms)
    assert list(result.symbols) == sorted(result.symbols)
    n_ti_total = sum(1 for s in result.symbols if s == "Ti")
    n_ti_slab = sum(1 for s in slab.symbols if s == "Ti")
    assert n_ti_total == n_ti_slab + 2


def test_build_random_founder_single_C_adatom():
    slab = _make_simple_slab()
    config = _minimal_config(adatoms=AdatomCounts(BC2=0, BC=0, B=0, C=1))

    result, success = build_random_founder(slab, config, seed=42)

    assert success is True
    n_o_total = sum(1 for s in result.symbols if s == "O")
    n_o_slab = sum(1 for s in slab.symbols if s == "O")
    assert n_o_total == n_o_slab + 2


def test_build_random_founder_single_BC_adatom():
    slab = _make_simple_slab()
    config = _minimal_config(adatoms=AdatomCounts(BC2=0, BC=1, B=0, C=0))

    result, success = build_random_founder(slab, config, seed=42)

    assert success is True
    n_ti_total = sum(1 for s in result.symbols if s == "Ti")
    n_o_total = sum(1 for s in result.symbols if s == "O")
    n_ti_slab = sum(1 for s in slab.symbols if s == "Ti")
    n_o_slab = sum(1 for s in slab.symbols if s == "O")
    assert n_ti_total == n_ti_slab + 2
    assert n_o_total == n_o_slab + 2


def test_build_random_founder_single_BC2_adatom():
    slab = _make_simple_slab()
    config = _minimal_config(adatoms=AdatomCounts(BC2=1, BC=0, B=0, C=0))

    result, success = build_random_founder(slab, config, seed=42)

    assert success is True
    n_ti_total = sum(1 for s in result.symbols if s == "Ti")
    n_o_total = sum(1 for s in result.symbols if s == "O")
    n_ti_slab = sum(1 for s in slab.symbols if s == "Ti")
    n_o_slab = sum(1 for s in slab.symbols if s == "O")
    assert n_ti_total == n_ti_slab + 2
    assert n_o_total == n_o_slab + 4


def test_build_random_founder_no_matching_bridge_sites():
    slab = _make_simple_slab()
    config = _minimal_config(
        adatoms=AdatomCounts(BC2=0, BC=0, B=1, C=0),
        placement=PlacementConfig(match_type="Xe", layer_tolerance=0.5),
    )

    _result, success = build_random_founder(slab, config, seed=42)

    assert success is False


def test_build_random_founder_too_many_adatoms():
    slab = _make_simple_slab()
    config = _minimal_config(adatoms=AdatomCounts(BC2=0, BC=0, B=3, C=0))

    _result, success = build_random_founder(slab, config, seed=42)

    assert success is False


def test_build_random_founder_height_cutoff_exceeded():
    slab = _make_simple_slab()
    config = _minimal_config(
        adatoms=AdatomCounts(BC2=1, BC=0, B=0, C=0),
        slab=SlabConfig(sym_cutoff=0.75, height_cutoff=1.0),
    )

    _result, success = build_random_founder(slab, config, seed=42)

    assert success is False


def test_build_random_founder_zero_adatoms():
    slab = _make_simple_slab()
    config = _minimal_config()

    result, success = build_random_founder(slab, config, seed=42)

    assert success is True
    assert len(result) == len(slab)


def _make_wide_slab() -> Atoms:
    return Atoms(
        "OOOOSrSrSrSrTiTiTiTi",
        scaled_positions=[
            [0.25, 0.25, 0.55],
            [0.75, 0.25, 0.55],
            [0.25, 0.75, 0.55],
            [0.75, 0.75, 0.55],
            [0.25, 0.25, 0.50],
            [0.75, 0.25, 0.50],
            [0.25, 0.75, 0.50],
            [0.75, 0.75, 0.50],
            [0.25, 0.25, 0.45],
            [0.75, 0.25, 0.45],
            [0.25, 0.75, 0.45],
            [0.75, 0.75, 0.45],
        ],
        cell=[6.0, 6.0, 20.0],
        pbc=[True, True, True],
    )


def test_build_random_founder_mixed_blocks_larger_first():
    slab = _make_wide_slab()
    config = _minimal_config(
        adatoms=AdatomCounts(BC2=1, BC=1, B=1, C=1),
        placement=PlacementConfig(
            layer_tolerance=3.0,
            distance_to_overlayer=2.0,
            match_type="O",
        ),
        resolution=ResolutionConfig(
            max_attempts=30, dampening=0.1, rattle=0.1
        ),
    )

    result, success = build_random_founder(slab, config, seed=42)

    assert success is True
    n_ti_slab = sum(1 for s in slab.symbols if s == "Ti")
    n_o_slab = sum(1 for s in slab.symbols if s == "O")
    n_ti_total = sum(1 for s in result.symbols if s == "Ti")
    n_o_total = sum(1 for s in result.symbols if s == "O")
    assert n_ti_total == n_ti_slab + 2 * 3
    assert n_o_total == n_o_slab + 2 * 4


# Commented out by owner. Any agent: ignore this
# def test_build_random_founder_with_poscar_1x1():
#     slab = read("data/inputs/POSCAR_STO_slab_1x1")
#     config = FounderConfig(
#         bulk_cell=Path("data/inputs/POSCAR_STO_slab_1x1"),
#         atom_types={"A": "Sr", "B": "Ti", "C": "O"},
#         min_dists={"B_B": 2.5, "B_C": 1.8, "C_C": 1.4},
#         supercell=SupercellConfig(
#             transformation_matrix=[[1, 0, 0], [0, 1, 0], [0, 0, 1]],
#             surface_normal=(0, 0, 1),
#         ),
#         building_blocks=BuildingBlocksConfig(
#             BC2=BC2Config(bond_length=1.7, bond_angle=109.5),
#             BC=BCConfig(bond_length=1.7),
#         ),
#         adatoms=AdatomCounts(BC2=1, BC=0, B=0, C=0),
#         slab=SlabConfig(sym_cutoff=0.75, height_cutoff=30.0),
#         placement=PlacementConfig(
#             layer_tolerance=1.0,
#             distance_to_overlayer=1.7,
#             match_type="O",
#             random_in_plane=False,
#         ),
#         resolution=ResolutionConfig(
#             max_attempts=15, dampening=0.05, rattle=None
#         ),
#     )

#     result, success = build_random_founder(slab, config, seed=42)

#     assert success is True
#     assert isinstance(result, Atoms)
#     n_ti_total = sum(1 for s in result.symbols if s == "Ti")
#     n_o_total = sum(1 for s in result.symbols if s == "O")
#     n_ti_slab = sum(1 for s in slab.symbols if s == "Ti")
#     n_o_slab = sum(1 for s in slab.symbols if s == "O")
#     assert n_ti_total == n_ti_slab + 2
#     assert n_o_total == n_o_slab + 4


# Commented out by owner. Any agent: ignore this
# def test_build_random_founder_with_poscar_1x4():
#     slab = read("data/inputs/POSCAR_STO_slab_1x4")
#     config = FounderConfig(
#         bulk_cell=Path("data/inputs/POSCAR_STO_slab_1x4"),
#         atom_types={"A": "Sr", "B": "Ti", "C": "O"},
#         min_dists={"B_B": 2.5, "B_C": 1.8, "C_C": 1.4},
#         supercell=SupercellConfig(
#             transformation_matrix=[[1, 0, 0], [0, 1, 0], [0, 0, 1]],
#             surface_normal=(0, 0, 1),
#         ),
#         building_blocks=BuildingBlocksConfig(
#             BC2=BC2Config(bond_length=1.7, bond_angle=109.5),
#             BC=BCConfig(bond_length=1.7),
#         ),
#         adatoms=AdatomCounts(BC2=1, BC=1, B=1, C=1),
#         slab=SlabConfig(sym_cutoff=0.75, height_cutoff=30.0),
#         placement=PlacementConfig(
#             layer_tolerance=1.0,
#             distance_to_overlayer=1.7,
#             match_type="O",
#             random_in_plane=False,
#         ),
#         resolution=ResolutionConfig(
#             max_attempts=30, dampening=0.1, rattle=0.1
#         ),
#     )

#     result, success = build_random_founder(slab, config, seed=42)

#     assert success is True
#     assert isinstance(result, Atoms)
#     n_ti_total = sum(1 for s in result.symbols if s == "Ti")
#     n_o_total = sum(1 for s in result.symbols if s == "O")
#     n_ti_slab = sum(1 for s in slab.symbols if s == "Ti")
#     n_o_slab = sum(1 for s in slab.symbols if s == "O")
#     assert n_ti_total == n_ti_slab + 2 * 3
#     assert n_o_total == n_o_slab + 2 * 4


# Commented out by owner. Any agent: ignore this
# def test_same_seed_gives_identical_structure():
#     slab = read("data/inputs/POSCAR_STO_slab_1x1")
#     config = FounderConfig(
#         bulk_cell=Path("data/inputs/POSCAR_STO_slab_1x1"),
#         atom_types={"A": "Sr", "B": "Ti", "C": "O"},
#         min_dists={"B_B": 2.5, "B_C": 1.8, "C_C": 1.4},
#         supercell=SupercellConfig(
#             transformation_matrix=[[1, 0, 0], [0, 4, 0], [0, 0, 1]],
#             surface_normal=(0, 0, 1),
#         ),
#         building_blocks=BuildingBlocksConfig(
#             BC2=BC2Config(bond_length=1.7, bond_angle=109.5),
#             BC=BCConfig(bond_length=1.7),
#         ),
#         adatoms=AdatomCounts(BC2=2, BC=4, B=0, C=0),
#         slab=SlabConfig(sym_cutoff=0.75, height_cutoff=30.0),
#         placement=PlacementConfig(
#             layer_tolerance=1.0,
#             distance_to_overlayer=1.7,
#             match_type="O",
#         ),
#         resolution=ResolutionConfig(
#             max_attempts=30, dampening=0.1, rattle=0.1
#         ),
#     )

#     r1, ok1 = build_random_founder(slab, config, seed=42)
#     r2, ok2 = build_random_founder(slab, config, seed=42)

#     assert ok1 is True and ok2 is True
#     assert r1.get_chemical_formula() == r2.get_chemical_formula()
#     assert len(r1) == len(r2)
#     np.testing.assert_array_almost_equal(r1.positions, r2.positions)
#     np.testing.assert_array_equal(r1.symbols, r2.symbols)


# Commented out by owner. Any agent: ignore this
# def test_different_seeds_give_different_structure():
#     slab = read("data/inputs/POSCAR_STO_slab_1x1")
#     config = FounderConfig(
#         bulk_cell=Path("data/inputs/POSCAR_STO_slab_1x1"),
#         atom_types={"A": "Sr", "B": "Ti", "C": "O"},
#         min_dists={"B_B": 2.5, "B_C": 1.8, "C_C": 1.4},
#         supercell=SupercellConfig(
#             transformation_matrix=[[3, 0, 0], [0, 2, 0], [0, 0, 1]],
#             surface_normal=(0, 0, 1),
#         ),
#         building_blocks=BuildingBlocksConfig(
#             BC2=BC2Config(bond_length=1.7, bond_angle=109.5),
#             BC=BCConfig(bond_length=1.7),
#         ),
#         adatoms=AdatomCounts(BC2=2, BC=4, B=0, C=0),
#         slab=SlabConfig(sym_cutoff=0.75, height_cutoff=30.0),
#         placement=PlacementConfig(
#             layer_tolerance=1.0,
#             distance_to_overlayer=1.7,
#             match_type="O",
#         ),
#         resolution=ResolutionConfig(
#             max_attempts=30, dampening=0.1, rattle=0.1
#         ),
#     )

#     r1, ok1 = build_random_founder(slab, config, seed=42)
#     r2, ok2 = build_random_founder(slab, config, seed=99)

#     assert ok1 is True and ok2 is True
#     assert r1.get_chemical_formula() == r2.get_chemical_formula()
#     assert not np.allclose(r1.positions, r2.positions, atol=1e-6)


def _make_stepped_slab() -> Atoms:
    # Terrace O at z=10 across the cell, plus a raised O at z=12 in the
    # a >= 0.75 strip that would otherwise define the top layer alone.
    return Atoms(
        "O5Ti",
        scaled_positions=[
            [0.10, 0.5, 0.50],
            [0.35, 0.5, 0.50],
            [0.60, 0.5, 0.50],
            [0.85, 0.5, 0.50],
            [0.90, 0.5, 0.60],
            [0.50, 0.5, 0.40],
        ],
        cell=[16.0, 4.0, 20.0],
        pbc=[True, True, True],
    )


def test_find_bridge_indices_without_region_uses_global_top():
    config = _minimal_config(
        placement=PlacementConfig(match_type="O", layer_tolerance=1.0)
    )

    indices = _find_bridge_indices(_make_stepped_slab(), config)

    assert indices.tolist() == [4]


def test_find_bridge_indices_with_region_uses_local_top():
    config = _minimal_config(
        placement=PlacementConfig(
            match_type="O",
            layer_tolerance=1.0,
            region=PlacementRegion(a=(0.0, 0.75), b=(0.0, 1.0)),
        )
    )

    indices = _find_bridge_indices(_make_stepped_slab(), config)

    assert indices.tolist() == [0, 1, 2]


def test_find_bridge_indices_with_empty_region():
    config = _minimal_config(
        placement=PlacementConfig(
            match_type="O",
            layer_tolerance=1.0,
            region=PlacementRegion(a=(0.0, 0.75), b=(0.0, 0.1)),
        )
    )

    indices = _find_bridge_indices(_make_stepped_slab(), config)

    assert indices.tolist() == []


def _contains_positions(atoms: Atoms, positions) -> bool:
    return all(
        np.min(np.linalg.norm(atoms.positions - p, axis=1)) < 1e-9
        for p in positions
    )


def _make_crowded_slab() -> Atoms:
    # Top O site with a slab Ti 1.0 A above-and-beside it: closer than
    # B_C = 1.8, so a resolver that may move slab atoms would move it.
    return Atoms(
        "O2SrTi",
        scaled_positions=[
            [0.50, 0.50, 0.55],
            [0.00, 0.00, 0.55],
            [0.50, 0.50, 0.50],
            [0.25, 0.25, 0.55],
        ],
        cell=[4.0, 4.0, 20.0],
        pbc=[True, True, True],
    )


def test_build_random_founder_keeps_slab_fixed():
    config = _minimal_config(
        adatoms=AdatomCounts(BC2=0, BC=0, B=1, C=0),
        slab=SlabConfig(sym_cutoff=0.99, height_cutoff=15.0),
    )
    slab = prepare_slab(
        _make_crowded_slab(),
        config.supercell.transformation_matrix,
        config.supercell.surface_normal,
        config.slab.sym_cutoff,
    )

    result, success = build_random_founder(_make_crowded_slab(), config, 42)

    assert success is True
    assert _contains_positions(result, slab.positions)
