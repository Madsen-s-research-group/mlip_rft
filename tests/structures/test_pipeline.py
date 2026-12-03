from __future__ import annotations

import numpy as np
from ase.atoms import Atoms

from mlip_rft.structures.pipeline import (
    get_bulk,
    prepare_bulk_dof_and_pipeline,
    prepare_dof_and_pipeline,
)


def test_get_bulk_extracts_middle_atoms():
    atoms = Atoms(
        "H3",
        positions=[[0.0, 0.0, 2.0], [0.0, 0.0, 5.0], [0.0, 0.0, 8.0]],
        cell=[10, 10, 10],
    )
    bulk = get_bulk(atoms, bulk_range=(0.3, 0.7), surface_normal_axis=2)

    assert len(bulk) == 1
    np.testing.assert_array_equal(bulk.get_positions(), [[0.0, 0.0, 5.0]])


def test_get_bulk_excludes_outside_range():
    atoms = Atoms(
        "H4",
        positions=[
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 3.0],
            [0.0, 0.0, 6.0],
            [0.0, 0.0, 9.0],
        ],
        cell=[10, 10, 10],
    )
    bulk = get_bulk(atoms, bulk_range=(0.3, 0.7), surface_normal_axis=2)

    assert len(bulk) == 2
    positions = bulk.get_positions()
    assert np.any(np.isclose(positions[:, 2], 3.0))
    assert np.any(np.isclose(positions[:, 2], 6.0))


def test_get_bulk_preserves_chemical_symbols():
    atoms = Atoms(
        "HHe",
        positions=[[0.0, 0.0, 1.0], [0.0, 0.0, 5.0]],
        cell=[10, 10, 10],
    )
    bulk = get_bulk(atoms, bulk_range=(0.3, 0.7), surface_normal_axis=2)

    assert bulk.symbols == ["He"]


def test_prepare_dof_and_pipeline_roundtrip():
    founder = Atoms(
        "SrTiO3",
        positions=[
            [0.0, 0.0, 4.5],  # bulk
            [0.0, 0.0, 5.5],  # bulk
            [0.0, 0.0, 6.5],  # overlayer
            [0.0, 0.0, 7.0],  # overlayer
            [0.0, 0.0, 7.5],  # overlayer
        ],
        cell=[10, 10, 10],
        pbc=True,
    )

    dof, transform_dof = prepare_dof_and_pipeline(
        founder, cutoff=0.6, bulk_range=(0.4, 0.6)
    )

    assert len(dof) == 9

    result = transform_dof(dof)
    assert isinstance(result, Atoms)
    assert len(result) > len(founder)


def test_prepare_bulk_dof_and_pipeline_moves_all_atoms_without_slab_logic():
    founder = Atoms(
        "Si2",
        positions=[[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]],
        cell=[4.0, 4.0, 4.0],
        pbc=True,
    )

    dof, transform_dof = prepare_bulk_dof_and_pipeline(founder)
    result = transform_dof(dof + 0.25)

    assert len(dof) == 6
    assert len(result) == len(founder)
    np.testing.assert_array_equal(result.positions, founder.positions + 0.25)
    np.testing.assert_array_equal(result.pbc, founder.pbc)
    assert result.constraints == []
