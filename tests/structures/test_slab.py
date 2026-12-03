from __future__ import annotations

import numpy as np
from ase.atoms import Atoms

from mlip_rft.structures.slab import prepare_slab


def _make_1x1_slab(cell_z: float = 30.0) -> Atoms:
    return Atoms(
        "SrTiSrTi",
        scaled_positions=[
            [0.0, 0.0, 0.2],
            [0.5, 0.5, 0.35],
            [0.0, 0.0, 0.55],
            [0.5, 0.5, 0.70],
        ],
        cell=[4.0, 4.0, cell_z],
        pbc=[True, True, False],
    )


def test_prepare_slab_2x2_supercell():
    unit_cell = _make_1x1_slab()
    transformation_matrix = [[2, 0, 0], [0, 2, 0], [0, 0, 1]]
    surface_normal = (0, 0, 1)
    sym_cutoff = 0.40

    result = prepare_slab(
        unit_cell, transformation_matrix, surface_normal, sym_cutoff
    )

    cell = result.cell
    np.testing.assert_array_almost_equal(cell[0], [8.0, 0.0, 0.0])
    np.testing.assert_array_almost_equal(cell[1], [0.0, 8.0, 0.0])
    np.testing.assert_array_almost_equal(cell[2], [0.0, 0.0, 30.0])


def test_prepare_slab_strips_above_cutoff():
    unit_cell = _make_1x1_slab()
    transformation_matrix = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    surface_normal = (0, 0, 1)
    sym_cutoff = 0.40

    result = prepare_slab(
        unit_cell, transformation_matrix, surface_normal, sym_cutoff
    )

    assert len(result) == 2


def test_prepare_slab_centers_at_0_5():
    unit_cell = _make_1x1_slab()
    transformation_matrix = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    surface_normal = (0, 0, 1)
    sym_cutoff = 0.40

    result = prepare_slab(
        unit_cell, transformation_matrix, surface_normal, sym_cutoff
    )

    z_scaled = result.get_scaled_positions()[:, 2]
    closest = np.min(np.abs(z_scaled - 0.5))
    assert np.isclose(closest, 0.0, atol=1e-10)


def test_prepare_slab_surface_normal_y():
    unit_cell = Atoms(
        "SrTi",
        scaled_positions=[[0.1, 0.2, 0.0], [0.1, 0.35, 0.0]],
        cell=[4.0, 30.0, 4.0],
        pbc=[True, False, True],
    )
    transformation_matrix = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    surface_normal = (0, 1, 0)
    sym_cutoff = 0.40

    result = prepare_slab(
        unit_cell, transformation_matrix, surface_normal, sym_cutoff
    )

    assert len(result) == 2
    y_scaled = result.get_scaled_positions()[:, 1]
    closest = np.min(np.abs(y_scaled - 0.5))
    assert np.isclose(closest, 0.0, atol=1e-10)
