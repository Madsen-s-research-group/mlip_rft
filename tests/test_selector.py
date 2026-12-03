from pathlib import Path

import pytest
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import read, write

from mlip_rft.selector import AdaptiveEnergyBinSelector, EnergyBinSelectorActor


def candidate(energy_per_atom: float, run_index: int) -> Atoms:
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.75]])
    atoms.calc = SinglePointCalculator(atoms, energy=2 * energy_per_atom)
    atoms.info.update(
        cmaes_role="relaxed_winner",
        cmaes_run_id=f"run-{run_index}",
        stoms_structure_id=f"structure-{run_index}",
    )
    return atoms


def test_selects_lowest_member_of_each_energy_bin():
    energies = [0.00, 0.10, 0.49, 0.50, 0.70, 1.00, 1.10, 1.50, 2.00, 2.50]
    selected = AdaptiveEnergyBinSelector(
        n_configs=5, initial_bin_width=0.5
    ).select([candidate(energy, i) for i, energy in enumerate(energies)])

    assert [
        atoms.get_potential_energy() / len(atoms) for atoms in selected
    ] == [
        0.00,
        0.50,
        1.00,
        1.50,
        2.00,
    ]


def test_width_shrinks_and_degeneracies_fill_deterministically():
    selector = AdaptiveEnergyBinSelector(n_configs=4, initial_bin_width=0.5)
    configs = [candidate(0.0, index) for index in range(4)]

    selected = selector.select(configs)

    assert [atoms.info["cmaes_run_id"] for atoms in selected] == [
        "run-0",
        "run-1",
        "run-2",
        "run-3",
    ]
    assert selector.last_effective_bin_width < 0.5
    assert selector.last_used_degenerate_fill


def test_requires_enough_relaxed_winners():
    selector = AdaptiveEnergyBinSelector(n_configs=2)
    configs = [candidate(0.0, 0), candidate(1.0, 1)]
    configs[0].info["cmaes_role"] = "winner"

    with pytest.raises(ValueError, match="Need at least 2 relaxed winners"):
        selector.select(configs)


def candidate_with_group(
    energy_per_atom: float, run_index: int, group: str
) -> Atoms:
    atoms = candidate(energy_per_atom, run_index)
    atoms.info["cmaes_stoichiometry"] = group
    return atoms


def test_group_key_bins_each_stoichiometry_independently_then_combines():
    energies_a = [0.00, 0.10, 0.49, 0.50, 0.70]
    energies_b = [5.00, 5.10, 5.49, 5.50, 5.70]
    configs = [
        candidate_with_group(energy, index, "A")
        for index, energy in enumerate(energies_a)
    ] + [
        candidate_with_group(energy, 100 + index, "B")
        for index, energy in enumerate(energies_b)
    ]
    selector = AdaptiveEnergyBinSelector(
        n_configs=2, initial_bin_width=0.5, group_key="cmaes_stoichiometry"
    )

    selected = selector.select(configs)

    assert len(selected) == 4
    energies_by_group = {
        group: sorted(
            atoms.get_potential_energy() / len(atoms)
            for atoms in selected
            if atoms.info["cmaes_stoichiometry"] == group
        )
        for group in ("A", "B")
    }
    assert energies_by_group == {"A": [0.00, 0.50], "B": [5.00, 5.50]}
    assert selector.last_effective_bin_width == {"A": 0.5, "B": 0.5}
    assert selector.last_number_of_bins == {"A": 2, "B": 2}


def test_group_key_error_names_the_offending_group():
    configs = [
        candidate_with_group(0.0, 0, "A"),
        candidate_with_group(1.0, 1, "A"),
        candidate_with_group(0.0, 2, "B"),
    ]
    selector = AdaptiveEnergyBinSelector(
        n_configs=2, group_key="cmaes_stoichiometry"
    )

    with pytest.raises(
        ValueError, match=r"Group 'B': Need at least 2 relaxed winners"
    ):
        selector.select(configs)


def test_actor_preserves_transport_ids_and_exposes_metadata(tmp_path: Path):
    artifact = tmp_path / "sampled.extxyz"
    write(
        artifact,
        [candidate(index, index) for index in range(10)],
        format="extxyz",
    )
    actor = EnergyBinSelectorActor(n_configs=6)

    actor.update(tmp_path / "calc", artifact)

    selected = read(actor.get_selected_configs(), index=":")
    assert len(selected) == 6
    assert [frame.info["stoms_structure_id"] for frame in selected]
    assert actor.get_archive_metadata()["n_selected"] == 6
