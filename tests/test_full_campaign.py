from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import read, write
from stoms.atomsledger import AtomsLedger, EvaluationQuery

from mlip_rft.rft_remote_handler import run_campaign
from mlip_rft.stoms_archive import TrainingVerificationActor


def _write_campaign(tmp_path: Path) -> Path:
    (tmp_path / "model.model").write_text("model")
    (tmp_path / "founder.toml").write_text("")
    (tmp_path / "sampling.toml").write_text(
        """schema_version = 1

[geometry]
cutoff = 0.6
bulk_range = [0.4, 0.6]

[founder]
config = "founder.toml"

[evolve]
step_size = 0.12
population_size = 2
generations = 1
loss_threshold = -1000000.0
max_resampling_attempts = 10

[recording]
save_nth = 1
keep_history = false
keep_trajectory = false

[relax]
fmax = 0.001
steps = 1
reflect_full_slab = false
"""
    )
    (tmp_path / "iteration.toml").write_text(
        """schema_version = 1

[iteration]
id = "iteration_000"
master_seed = 1
sampling_config = "sampling.toml"
output_dir = "results"
label = "evolution"

[execution]
device = "cpu"
default_dtype = "float32"

[[runs]]
id = "run_000"
founder_seed = 1
evolve_seed = 2

[[runs]]
id = "run_001"
founder_seed = 3
evolve_seed = 4
"""
    )
    (tmp_path / "workflow.toml").write_text(
        """schema_version = 1

[workflow]
initial_model = "model.model"

[[stages]]
name = "sampler"
actor = "mock_campaign_actors:Sampler"

[stages.archive]
kind = "sampling"

[[stages]]
name = "selector"
actor = "mlip_rft.selector:EnergyBinSelectorActor"

[stages.settings]
n_configs = 2

[stages.archive]
kind = "selection"

[[stages]]
name = "evaluator"
actor = "mock_campaign_actors:Evaluator"

[stages.archive]
kind = "vasp"
selection_stage = "selector"
method_identifier = "vasp-mock"

[[stages]]
name = "trainer"
actor = "mock_campaign_actors:Trainer"
output_extension = "model"

[stages.training_verification]
evaluator_stage = "evaluator"
"""
    )
    campaign = tmp_path / "campaign.toml"
    campaign.write_text(
        """schema_version = 1

[campaign]
label = "mock-campaign"
ledger = "ledger.sqlite"
working_directory = "work"
iteration_manifests = ["iteration.toml"]
remote_workflow = "workflow.toml"
entry_stage = "sampler"
final_stage = "trainer"
"""
    )
    return campaign


def test_campaign_runs_full_mocked_archival_and_verified_training(
    tmp_path: Path, monkeypatch
):
    class Sampler:
        def update(
            self, calcdir: Path, actor_input: Path, **_: object
        ) -> None:
            del actor_input
            self.output = calcdir / "sampled.extxyz"
            frames: list[Atoms] = []
            for run_index in range(2):
                for role, energy in zip(
                    ("founder", "winner", "relaxed_winner"),
                    (1.0, 0.0, -float(run_index + 1)),
                    strict=True,
                ):
                    frame = Atoms("H", positions=[[run_index, 0.0, 0.0]])
                    frame.info.update(
                        {
                            "cmaes_run_id": f"run_{run_index:03d}",
                            "cmaes_role": role,
                            "REF_energy": energy,
                            "energy": energy,
                        }
                    )
                    frame.arrays["REF_forces"] = np.zeros((1, 3))
                    frames.append(frame)
            write(self.output, frames, format="extxyz")

        def get_sampled_configs(self) -> list[Path]:
            return [self.output]

    class Evaluator:
        def update(
            self, calcdir: Path, actor_input: Path, **_: object
        ) -> None:
            root = calcdir / "dft" / "results"
            frames = read(actor_input, index=":")
            results: list[Atoms] = []
            for index, frame in enumerate(frames):
                result = frame.copy()
                result.info["REF_energy"] = -2.0
                result.arrays["REF_forces"] = np.zeros((len(result), 3))
                job = root / "calcdirs" / str(index)
                job.mkdir(parents=True)
                write(job / "dft.extxyz", frame, format="extxyz")
                write(job / "dft_dft.extxyz", result, format="extxyz")
                results.append(result)
            self.output = root / "evaluated_configs.extxyz"
            write(self.output, results, format="extxyz")

        def get_evaluated_configs(self) -> Path:
            return self.output

    class Trainer:
        instances: list[Trainer] = []

        def __init__(self) -> None:
            self.called = False
            type(self).instances.append(self)

        def update(
            self, calcdir: Path, actor_input: Path, **_: object
        ) -> None:
            self.called = True
            self.output = calcdir / "model.model"
            self.output.write_bytes(Path(actor_input).read_bytes())

        def get_output(self) -> Path:
            return self.output

    module = types.ModuleType("mock_campaign_actors")
    module.__dict__.update(
        {"Sampler": Sampler, "Evaluator": Evaluator, "Trainer": Trainer}
    )
    monkeypatch.setitem(sys.modules, module.__name__, module)

    class Parsed:
        properties = {"energy": -2.0, "forces": np.zeros((1, 3))}
        units = {"energy": "eV", "forces": "eV/Angstrom"}
        vasp_version = pymatgen_version = run_type = None
        explicit_incar: dict[str, object] = {}
        effective_incar: dict[str, object] = {}
        actual_kpoints = actual_kpoint_weights = energy_components = ()
        electronic_converged = ionic_converged = converged = True
        ionic_steps = 1
        file_hashes: dict[str, str] = {}
        source_files = warnings = ()

        def to_method_spec(self, *, method_identifier: str):
            from stoms.atomsledger import MethodSpec

            return MethodSpec(
                method_identifier=method_identifier, family="DFT", name="VASP"
            )

    monkeypatch.setattr(
        "mlip_rft.stoms_archive.parse_vasp", lambda _: Parsed()
    )
    campaign = _write_campaign(tmp_path)

    handler = run_campaign(campaign)

    ledger = AtomsLedger.open(tmp_path / "ledger.sqlite")
    training = ledger.get_aggregation_by_external_key(
        "campaign:mock-campaign:iteration:000:aggregation:training-data"
    )
    assert len(training.members) == 2
    assert {
        record.source_spec.model_identifier
        for record in ledger.find_structures()
    } == {"mace-foundation"}
    assert (
        len(
            list(
                ledger.find_evaluations(
                    EvaluationQuery(method_identifiers=("vasp-mock",))
                )
            )
        )
        == 2
    )
    assert isinstance(handler.stages[-1].actor, TrainingVerificationActor)
    assert Trainer.instances[0].called
    assert handler.outputs["trainer"][0] == [
        "trainer_output/trainer_it0_0.model"
    ]

    progress_path = tmp_path / "work" / "AL_progress.json"
    progress = json.loads(progress_path.read_text())
    del progress["outputs"]["trainer"]
    progress_path.write_text(json.dumps(progress))

    resumed = run_campaign(campaign)

    assert isinstance(resumed.stages[-1].actor, TrainingVerificationActor)
    assert Trainer.instances[1].called
