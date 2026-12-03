from __future__ import annotations

import numpy as np
import pytest

from mlip_rft.structures.geometry import rotation_matrix_fixed_axis


def test_rotation_x_90():
    result = rotation_matrix_fixed_axis(axis=0, angle=np.pi / 2)
    expected = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    np.testing.assert_array_almost_equal(result, expected)


def test_rotation_y_90():
    result = rotation_matrix_fixed_axis(axis=1, angle=np.pi / 2)
    expected = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
    np.testing.assert_array_almost_equal(result, expected)


def test_rotation_z_90():
    result = rotation_matrix_fixed_axis(axis=2, angle=np.pi / 2)
    expected = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    np.testing.assert_array_almost_equal(result, expected)


def test_rotation_zero_is_identity():
    for axis in (0, 1, 2):
        result = rotation_matrix_fixed_axis(axis=axis, angle=0.0)
        np.testing.assert_array_almost_equal(result, np.eye(3))


def test_invalid_axis_raises():
    with pytest.raises(ValueError, match="Axis must be"):
        rotation_matrix_fixed_axis(axis=3, angle=0.0)


def test_move_points_apart_increases_distance():
    from mlip_rft.structures.geometry import move_points_apart

    rng = np.random.default_rng(seed=42)
    pos1 = np.array([0.0, 0.0, 0.0])
    pos2 = np.array([1.0, 0.0, 0.0])
    move_distance = 0.5
    original_dist = np.linalg.norm(pos2 - pos1)

    new1, new2 = move_points_apart(pos1, pos2, move_distance, rng)
    new_dist = np.linalg.norm(new2 - new1)

    assert new_dist > original_dist


def test_move_points_apart_deterministic():
    from mlip_rft.structures.geometry import move_points_apart

    rng1 = np.random.default_rng(seed=42)
    rng2 = np.random.default_rng(seed=42)
    pos1 = np.array([0.0, 0.0, 0.0])
    pos2 = np.array([1.0, 0.0, 0.0])

    new1_a, new2_a = move_points_apart(pos1, pos2, 0.5, rng1)
    new1_b, new2_b = move_points_apart(pos1, pos2, 0.5, rng2)

    np.testing.assert_array_equal(new1_a, new1_b)
    np.testing.assert_array_equal(new2_a, new2_b)


def test_move_points_apart_same_position_raises():
    from mlip_rft.structures.geometry import move_points_apart

    rng = np.random.default_rng(seed=0)
    pos = np.array([0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="identical"):
        move_points_apart(pos, pos, 1.0, rng)


def test_inversion_about_origin():
    from ase.atoms import Atoms

    from mlip_rft.structures.geometry import inversion_about_point

    atoms = Atoms(
        "H2",
        positions=[[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]],
        cell=[10, 10, 10],
        pbc=True,
    )
    center = np.array([0.0, 0.0, 0.0])
    result = inversion_about_point(atoms, center)

    expected_scaled = np.array([[0.9, 0.0, 0.0], [0.1, 0.0, 0.0]])
    np.testing.assert_array_almost_equal(
        result.get_scaled_positions(), expected_scaled
    )


# --- rotate_atoms ---


def test_rotate_atoms_z_90():
    from ase.atoms import Atoms

    from mlip_rft.structures.geometry import rotate_atoms

    atoms = Atoms(
        "H",
        positions=[[1.0, 0.0, 0.0]],
        cell=[10, 10, 10],
    )
    result = rotate_atoms(atoms, axis=2, angle=90.0)
    np.testing.assert_array_almost_equal(result.positions[0], [0.0, 1.0, 0.0])


def test_rotate_atoms_identity():
    from ase.atoms import Atoms

    from mlip_rft.structures.geometry import rotate_atoms

    atoms = Atoms(
        "H2",
        positions=[[1.0, 0.0, 0.0], [0.0, 2.0, 3.0]],
        cell=[10, 10, 10],
    )
    result = rotate_atoms(atoms, axis=0, angle=0.0)
    np.testing.assert_array_almost_equal(result.positions, atoms.positions)


def test_rotate_atoms_does_not_mutate_input():
    from ase.atoms import Atoms

    from mlip_rft.structures.geometry import rotate_atoms

    atoms = Atoms(
        "H",
        positions=[[1.0, 0.0, 0.0]],
        cell=[10, 10, 10],
    )
    original = atoms.positions.copy()
    rotate_atoms(atoms, axis=2, angle=45.0)
    np.testing.assert_array_equal(atoms.positions, original)


# --- resolve_close_points_with_pbc ---


def test_resolve_close_points_increases_separation():
    from ase.atoms import Atoms

    from mlip_rft.structures.geometry import resolve_close_points_with_pbc

    atoms = Atoms(
        "OO",
        positions=[[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]],
        cell=[10, 10, 10],
        pbc=False,
    )
    # min_dists keyed by sorted tuple of element symbols
    min_dists = {("O", "O"): 1.4}
    original_dist = atoms.get_distance(0, 1)
    result, _ = resolve_close_points_with_pbc(
        atoms, min_dists=min_dists, dampening=1.0, seed=42
    )
    new_dist = result.get_distance(0, 1)
    assert new_dist > original_dist


def test_resolve_close_points_noop_when_already_apart():
    from ase.atoms import Atoms

    from mlip_rft.structures.geometry import resolve_close_points_with_pbc

    atoms = Atoms(
        "OO",
        positions=[[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]],
        cell=[10, 10, 10],
        pbc=False,
    )
    min_dists = {("O", "O"): 1.4}
    result, _ = resolve_close_points_with_pbc(
        atoms, min_dists=min_dists, dampening=1.0, seed=42
    )
    np.testing.assert_array_almost_equal(result.positions, atoms.positions)


def test_resolve_close_points_with_mixed_elements():
    from ase.atoms import Atoms

    from mlip_rft.structures.geometry import resolve_close_points_with_pbc

    atoms = Atoms(
        "TiOO",
        positions=[
            [0.0, 0.0, 0.0],
            [0.1, 0.0, 0.0],
            [0.2, 0.0, 0.0],
        ],
        cell=[10, 10, 10],
        pbc=False,
    )
    min_dists = {("O", "O"): 1.4, ("O", "Ti"): 1.8, ("Ti", "Ti"): 2.5}
    result, _ = resolve_close_points_with_pbc(
        atoms, min_dists=min_dists, dampening=1.0, seed=42
    )
    for i in range(len(result)):
        for j in range(i + 1, len(result)):
            pair = tuple(sorted([result.symbols[i], result.symbols[j]]))
            assert result.get_distance(i, j) >= min_dists[pair]


def test_resolve_close_points_returns_copy():
    from ase.atoms import Atoms

    from mlip_rft.structures.geometry import resolve_close_points_with_pbc

    atoms = Atoms(
        "OO",
        positions=[[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]],
        cell=[10, 10, 10],
    )
    min_dists = {("O", "O"): 1.4}
    result, _ = resolve_close_points_with_pbc(
        atoms, min_dists=min_dists, dampening=1.0, seed=42
    )
    assert result is not atoms
    assert not np.array_equal(result.positions, atoms.positions)


def test_resolve_close_points_moves_only_movable_atoms():
    from ase.atoms import Atoms

    from mlip_rft.structures.geometry import resolve_close_points_with_pbc

    atoms = Atoms(
        "OO",
        positions=[[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]],
        cell=[10, 10, 10],
        pbc=False,
    )
    min_dists = {("O", "O"): 1.4}
    result, modified = resolve_close_points_with_pbc(
        atoms,
        min_dists=min_dists,
        dampening=1.0,
        seed=42,
        movable=np.array([False, True]),
    )
    assert modified
    np.testing.assert_array_equal(result.positions[0], atoms.positions[0])
    assert result.get_distance(0, 1) > atoms.get_distance(0, 1)


def test_resolve_close_points_ignores_pairs_of_fixed_atoms():
    from ase.atoms import Atoms

    from mlip_rft.structures.geometry import resolve_close_points_with_pbc

    atoms = Atoms(
        "OO",
        positions=[[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]],
        cell=[10, 10, 10],
        pbc=False,
    )
    min_dists = {("O", "O"): 1.4}
    result, modified = resolve_close_points_with_pbc(
        atoms,
        min_dists=min_dists,
        dampening=1.0,
        seed=42,
        movable=np.array([False, False]),
    )
    assert not modified
    np.testing.assert_array_equal(result.positions, atoms.positions)


# --- ZCheck ---


def test_z_check_below_cutoff():
    from ase.atoms import Atoms

    from mlip_rft.structures.geometry import check_z_position_exceeds_cutoff

    atoms = Atoms(
        "Ti",
        positions=[[0.0, 0.0, 10.0]],
        cell=[20, 20, 20],
    )
    result = check_z_position_exceeds_cutoff(atoms, cutoff=15.0)
    assert result.exceeds is False
    assert result.max_z == 10.0


def test_z_check_above_cutoff():
    from ase.atoms import Atoms

    from mlip_rft.structures.geometry import check_z_position_exceeds_cutoff

    atoms = Atoms(
        "Ti",
        positions=[[0.0, 0.0, 10.0]],
        cell=[20, 20, 20],
    )
    result = check_z_position_exceeds_cutoff(atoms, cutoff=5.0)
    assert result.exceeds is True
    assert result.max_z == 10.0


def test_z_check_exact_cutoff():
    from ase.atoms import Atoms

    from mlip_rft.structures.geometry import check_z_position_exceeds_cutoff

    atoms = Atoms(
        "Ti",
        positions=[[0.0, 0.0, 10.0]],
        cell=[20, 20, 20],
    )
    result = check_z_position_exceeds_cutoff(atoms, cutoff=10.0)
    assert result.exceeds is False
    assert result.max_z == 10.0
