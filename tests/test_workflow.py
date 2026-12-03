from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from ase.calculators.calculator import Calculator, all_changes
from ase.io import read

from mlip_rft.workflow import (
    EvolutionResult,
    RelaxationResult,
    main,
    run_evolution,
    run_relaxation,
)


class QuadraticCalculator(Calculator):
    implemented_properties = ["energy", "forces"]

    def calculate(
        self,
        atoms=None,
        properties=("energy", "forces"),
        system_changes=all_changes,
    ):
        super().calculate(atoms, properties, system_changes)
        positions = atoms.get_positions()
        self.results["energy"] = float(np.sum(positions**2))
        self.results["forces"] = -2.0 * positions


def _founder():
    from ase import Atoms

    return Atoms(
        "SrTiO3",
        positions=[
            [0.0, 0.0, 4.5],
            [0.0, 0.0, 5.5],
            [0.0, 0.0, 6.5],
            [0.0, 0.0, 7.0],
            [0.0, 0.0, 7.5],
        ],
        cell=[10.0, 10.0, 10.0],
        pbc=[True, True, True],
    )


def test_evolution_keeps_only_latest_generation(tmp_path: Path):
    result = run_evolution(
        founder=_founder(),
        model=tmp_path / "unused.model",
        output_dir=tmp_path,
        random_seed=1,
        label="run",
        population_size=2,
        generations=2,
        calculator=QuadraticCalculator(),
    )

    assert result.last_generation == 2
    assert (tmp_path / "evolution_run.json").exists()
    assert (tmp_path / "generation_run_2.json").exists()
    assert not (tmp_path / "generation_run_1.json").exists()


def test_bulk_evolution_and_relaxation_keep_periodic_cell(tmp_path: Path):
    from ase import Atoms

    founder = Atoms(
        "Si2",
        positions=[[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]],
        cell=[4.0, 4.0, 4.0],
        pbc=True,
    )
    evolution = run_evolution(
        founder=founder,
        model=tmp_path / "unused.model",
        output_dir=tmp_path / "evolution",
        random_seed=1,
        population_size=2,
        generations=1,
        calculator=QuadraticCalculator(),
        geometry_mode="bulk",
    )

    relaxed = run_relaxation(
        founder=founder,
        model=tmp_path / "unused.model",
        evolution_dir=tmp_path / "evolution",
        output_dir=tmp_path / "relaxation",
        generation=evolution.last_generation,
        steps=1,
        calculator=QuadraticCalculator(),
        geometry_mode="bulk",
    )

    frames = read(relaxed.structures_path, index=":")
    assert len(frames) == 3
    assert all(len(frame) == 2 and all(frame.pbc) for frame in frames)


def test_founder_cli_writes_generated_structure(tmp_path: Path):
    unit_cell_path = tmp_path / "unit-cell.vasp"
    founder_config_path = tmp_path / "founder.toml"
    workflow_config_path = tmp_path / "workflow.toml"
    output_path = tmp_path / "run" / "founder.POSCAR"
    model_path = tmp_path / "model.model"

    from ase import Atoms
    from ase.io import write

    write(
        unit_cell_path,
        Atoms(
            "OSrTi",
            scaled_positions=[
                [0.5, 0.5, 0.55],
                [0.5, 0.5, 0.50],
                [0.5, 0.5, 0.45],
            ],
            cell=[4.0, 4.0, 20.0],
            pbc=True,
        ),
        format="vasp",
        direct=True,
        vasp5=True,
    )
    founder_config_path.write_text(f"""bulk_cell = "{unit_cell_path}"

[atom_types]
A = "Sr"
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
sym_cutoff = 0.75
height_cutoff = 15.0

[placement]
layer_tolerance = 2.0
distance_to_overlayer = 2.0
match_type = "O"
random_in_plane = false

[resolution]
max_attempts = 15
dampening = 0.05
""")
    model_path.write_text("")
    workflow_config_path.write_text(f"""schema_version = 1

[run]
iteration_id = "test-iteration"
run_id = "run"

[paths]
founder = "{output_path.relative_to(tmp_path)}"
evolution_dir = "run/evolution"
relaxation_dir = "run/relaxation"

[model]
path = "{model_path.name}"
device = "cpu"
default_dtype = "float32"

[geometry]
cutoff = 0.6
bulk_range = [0.4, 0.6]

[founder]
config = "{founder_config_path.name}"
seed = 42

[evolve]
label = "evolution"
random_seed = 43
step_size = 0.12
population_size = 2
generations = 1
save_nth = 1
loss_threshold = -1000000.0
max_resampling_attempts = 100
keep_history = false

[relax]
fmax = 0.001
steps = 1
reflect_full_slab = false
keep_trajectory = false
    """)

    assert (
        main(
            [
                "founder",
                "--config",
                str(workflow_config_path),
            ]
        )
        == 0
    )
    assert output_path.exists()
    assert len(read(output_path)) == 3


def _write_workflow_config(path: Path) -> None:
    (path.parent / "founder.toml").write_text("")
    (path.parent / "model.model").write_text("")
    path.write_text("""schema_version = 1

[run]
iteration_id = "test-iteration"
run_id = "run"

[paths]
founder = "run/founder.POSCAR"
evolution_dir = "run/evolution"
relaxation_dir = "run/relaxation"

[model]
path = "model.model"
device = "cpu"
default_dtype = "float32"

[geometry]
cutoff = 0.7
bulk_range = [0.3, 0.6]

[founder]
config = "founder.toml"
seed = 11

[evolve]
label = "test-run"
random_seed = 12
step_size = 0.2
population_size = 4
generations = 3
save_nth = 2
loss_threshold = -5.0
max_resampling_attempts = 10
keep_history = true

[relax]
fmax = 0.01
steps = 20
reflect_full_slab = true
keep_trajectory = true
""")


def test_evolve_cli_reads_combined_config(monkeypatch, tmp_path: Path):
    config_path = tmp_path / "workflow.toml"
    _write_workflow_config(config_path)
    captured = {}

    def fake_run_evolution(**kwargs):
        captured.update(kwargs)
        return EvolutionResult(tmp_path, "test-run", 3, -5.0)

    monkeypatch.setattr("mlip_rft.workflow.run_evolution", fake_run_evolution)

    assert main(["evolve", "--config", str(config_path), "--resume"]) == 0
    assert captured["founder"] == tmp_path / "run" / "founder.POSCAR"
    assert captured["bulk_range"] == (0.3, 0.6)
    assert captured["population_size"] == 4
    assert captured["resume"] is True


def test_relax_cli_reads_combined_config(monkeypatch, tmp_path: Path):
    config_path = tmp_path / "workflow.toml"
    _write_workflow_config(config_path)
    captured = {}

    def fake_run_relaxation(**kwargs):
        captured.update(kwargs)
        return RelaxationResult(
            tmp_path / "start",
            tmp_path / "end",
            tmp_path / "structures",
            tmp_path / "trajectory",
            3,
        )

    monkeypatch.setattr(
        "mlip_rft.workflow.run_relaxation", fake_run_relaxation
    )

    assert (
        main(["relax", "--config", str(config_path), "--generation", "3"]) == 0
    )
    assert captured["model"] == tmp_path / "model.model"
    assert captured["generation"] == 3
    assert captured["reflect"] is True
    assert captured["keep_trajectory"] is True


def test_relaxation_reflects_half_and_removes_trajectory(tmp_path: Path):
    evolution = run_evolution(
        founder=_founder(),
        model=tmp_path / "unused.model",
        output_dir=tmp_path,
        random_seed=2,
        label="run",
        population_size=2,
        generations=1,
        calculator=QuadraticCalculator(),
    )

    relaxed = run_relaxation(
        founder=_founder(),
        model=tmp_path / "unused.model",
        evolution_dir=tmp_path,
        output_dir=tmp_path,
        label="run",
        generation=evolution.last_generation,
        steps=1,
        calculator=QuadraticCalculator(),
        reflect=True,
    )

    assert relaxed.end_path.exists()
    assert not relaxed.trajectory_path.exists()
    assert not (tmp_path / "run.FIRE.pckl").exists()
    structures = read(relaxed.structures_path, index=":")
    assert [atoms.info["label"] for atoms in structures] == [
        "initial",
        "best",
        "relaxed_best",
    ]
    assert [len(atoms) for atoms in structures] == [5, 8, 8]
    for atoms in structures:
        assert "REF_energy" in atoms.info
        assert atoms.arrays["REF_forces"].shape == (len(atoms), 3)
        assert atoms.pbc.all()
    assert len(read(relaxed.end_path)) == 8


def test_evolution_resamples_candidates_below_loss_threshold(tmp_path: Path):
    with pytest.raises(OverflowError, match="loss threshold"):
        run_evolution(
            founder=_founder(),
            model=tmp_path / "unused.model",
            output_dir=tmp_path,
            random_seed=3,
            label="run",
            population_size=2,
            generations=1,
            loss_threshold=1e12,
            max_resampling_attempts=3,
            calculator=QuadraticCalculator(),
        )
