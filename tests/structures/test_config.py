from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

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
    _parse_placement,
    load_founder_config,
)


def _write_toml(content: str) -> Path:
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".toml", delete=False
    ) as f:
        f.write(content)
    return Path(f.name)


def test_load_founder_config_minimal():
    toml = """\
bulk_cell = "data/slabs/bto_1x1.vasp"

[atom_types]
A = "Ba"
B = "Ti"
C = "O"

[min_dists]
B_B = 2.5
B_C = 1.8
C_C = 1.4

[supercell]
transformation_matrix = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
surface_normal = [0, 0, 1]

[adatoms]
BC2 = 0
BC = 0
B = 0
C = 0

[building_blocks.BC2]
bond_length = 1.7
bond_angle = 109.5

[building_blocks.BC]
bond_length = 1.7

[slab]
sym_cutoff = 32.0
height_cutoff = 37.5

[placement]
layer_tolerance = 1.0
distance_to_overlayer = 1.7
match_type = "C"
random_in_plane = false

[resolution]
max_attempts = 15
dampening = 0.05
rattle = 1.5
"""
    path = _write_toml(toml)
    config = load_founder_config(path)

    assert isinstance(config, FounderConfig)
    assert isinstance(config.supercell, SupercellConfig)
    assert isinstance(config.building_blocks, BuildingBlocksConfig)
    assert isinstance(config.adatoms, AdatomCounts)
    assert isinstance(config.slab, SlabConfig)
    assert isinstance(config.placement, PlacementConfig)
    assert isinstance(config.resolution, ResolutionConfig)

    assert (
        config.bulk_cell == (path.parent / "data/slabs/bto_1x1.vasp").resolve()
    )
    assert config.atom_types == {"A": "Ba", "B": "Ti", "C": "O"}
    assert config.min_dists == {"B_B": 2.5, "B_C": 1.8, "C_C": 1.4}

    assert config.supercell.transformation_matrix == [
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
    ]
    assert config.supercell.surface_normal == (0, 0, 1)

    assert config.adatoms.BC2 == 0
    assert config.adatoms.BC == 0
    assert config.adatoms.B == 0
    assert config.adatoms.C == 0

    assert isinstance(config.building_blocks.BC2, BC2Config)
    assert config.building_blocks.BC2.bond_length == 1.7
    assert config.building_blocks.BC2.bond_angle == 109.5
    assert isinstance(config.building_blocks.BC, BCConfig)
    assert config.building_blocks.BC.bond_length == 1.7

    assert config.slab.sym_cutoff == 32.0
    assert config.slab.height_cutoff == 37.5

    assert config.placement.layer_tolerance == 1.0
    assert config.placement.distance_to_overlayer == 1.7
    assert config.placement.match_type == "C"
    assert config.placement.random_in_plane is False

    assert config.resolution.max_attempts == 15
    assert config.resolution.dampening == 0.05
    assert config.resolution.rattle == 1.5


def test_load_founder_config_s5xs5_reconstruction():
    toml = """\
bulk_cell = "data/slabs/bto_1x1.vasp"

[atom_types]
A = "Ba"
B = "Ti"
C = "O"

[min_dists]
B_B = 2.5
B_C = 1.8
C_C = 1.4

[supercell]
transformation_matrix = [[2, 1, 0], [-1, 2, 0], [0, 0, 1]]
surface_normal = [0, 0, 1]

[adatoms]
BC2 = 5
BC = 0
B = 0
C = 0

[building_blocks.BC2]
bond_length = 1.7
bond_angle = 109.5

[building_blocks.BC]
bond_length = 1.7

[slab]
sym_cutoff = 32.0
height_cutoff = 37.5

[placement]
layer_tolerance = 1.0
distance_to_overlayer = 1.7
match_type = "C"
random_in_plane = false

[resolution]
max_attempts = 15
dampening = 0.05
rattle = 1.5
"""
    path = _write_toml(toml)
    config = load_founder_config(path)

    assert config.supercell.transformation_matrix == [
        [2, 1, 0],
        [-1, 2, 0],
        [0, 0, 1],
    ]
    assert config.adatoms.BC2 == 5


def test_load_founder_config_4x1_supercell():
    toml = """\
bulk_cell = "data/slabs/bto_1x1.vasp"

[atom_types]
A = "Ba"
B = "Ti"
C = "O"

[min_dists]
B_B = 2.5
B_C = 1.8
C_C = 1.4

[supercell]
transformation_matrix = [[4, 0, 0], [0, 1, 0], [0, 0, 1]]
surface_normal = [0, 0, 1]

[adatoms]
BC2 = 0
BC = 0
B = 0
C = 0

[building_blocks.BC2]
bond_length = 1.7
bond_angle = 109.5

[building_blocks.BC]
bond_length = 1.7

[slab]
sym_cutoff = 32.0
height_cutoff = 37.5

[placement]
layer_tolerance = 1.0
distance_to_overlayer = 1.7
match_type = "C"
random_in_plane = false

[resolution]
max_attempts = 15
dampening = 0.05
rattle = 1.5
"""
    path = _write_toml(toml)
    config = load_founder_config(path)

    assert config.supercell.transformation_matrix == [
        [4, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
    ]


def test_load_founder_config_surface_normal_x():
    toml = """\
bulk_cell = "data/slabs/bto_1x1.vasp"

[atom_types]
A = "Ba"
B = "Ti"
C = "O"

[min_dists]
B_B = 2.5
B_C = 1.8
C_C = 1.4

[supercell]
transformation_matrix = [[1, 0, 0], [0, 2, 0], [0, 0, 2]]
surface_normal = [1, 0, 0]

[adatoms]
BC2 = 0
BC = 0
B = 0
C = 0

[building_blocks.BC2]
bond_length = 1.7
bond_angle = 109.5

[building_blocks.BC]
bond_length = 1.7

[slab]
sym_cutoff = 32.0
height_cutoff = 37.5

[placement]
layer_tolerance = 1.0
distance_to_overlayer = 1.7
match_type = "C"
random_in_plane = false

[resolution]
max_attempts = 15
dampening = 0.05
rattle = 1.5
"""
    path = _write_toml(toml)
    config = load_founder_config(path)

    assert config.supercell.surface_normal == (1, 0, 0)


def test_transform_matrix_must_preserve_surface_normal():
    toml = """\
bulk_cell = "data/slabs/bto_1x1.vasp"

[atom_types]
A = "Ba"
B = "Ti"
C = "O"

[min_dists]
B_B = 2.5
B_C = 1.8
C_C = 1.4

[supercell]
transformation_matrix = [[2, 0, 1], [0, 1, 0], [0, 0, 1]]
surface_normal = [0, 0, 1]

[adatoms]
BC2 = 0
BC = 0
B = 0
C = 0

[building_blocks.BC2]
bond_length = 1.7
bond_angle = 109.5

[building_blocks.BC]
bond_length = 1.7

[slab]
sym_cutoff = 32.0
height_cutoff = 37.5

[placement]
layer_tolerance = 1.0
distance_to_overlayer = 1.7
match_type = "C"
random_in_plane = false

[resolution]
max_attempts = 15
dampening = 0.05
rattle = 1.5
"""
    import pytest

    path = _write_toml(toml)
    with pytest.raises(ValueError, match="surface normal"):
        load_founder_config(path)


def test_parse_placement_region_defaults_to_none():
    placement = _parse_placement({"match_type": "O"})

    assert placement.region is None


def test_parse_placement_region():
    placement = _parse_placement(
        {"match_type": "O", "region": {"a": [0.0, 0.75], "b": [0.0, 1.0]}}
    )

    assert placement.region == PlacementRegion(a=(0.0, 0.75), b=(0.0, 1.0))


@pytest.mark.parametrize(
    "bounds",
    [[0.5, 0.5], [0.6, 0.4], [-0.1, 0.5], [0.5, 1.1], [0.1, 0.2, 0.3]],
)
def test_placement_region_rejects_invalid_bounds(bounds):
    with pytest.raises(ValueError):
        _parse_placement(
            {"match_type": "O", "region": {"a": bounds, "b": [0.0, 1.0]}}
        )
