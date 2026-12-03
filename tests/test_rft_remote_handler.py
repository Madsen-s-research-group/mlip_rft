from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from ase import Atoms
from ase.io import read, write

from mlip_rft.remote_handler import (
    CmaesRoleTripleArrayTask,
    CmaesRoleTripleTask,
    CmaesSampler,
)
from mlip_rft.rft_remote_handler import (
    StageConfig,
    _archive_iterations,
    _validation_split_settings,
    build_campaign_handler,
    load_campaign_config,
    load_remote_workflow_config,
    run_campaign,
)
from mlip_rft.workflow_config import (
    append_iteration_runs,
    load_resolved_workflow_config,
    prepare_iteration_runs,
)


def _iteration(tmp_path: Path, name: str = "iteration.toml") -> Path:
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
    path = tmp_path / name
    path.write_text(
        """schema_version = 1

[iteration]
id = "iteration_000"
master_seed = 1234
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
"""
    )
    return path


def _campaign(tmp_path: Path, *, extra_campaign: str = "") -> Path:
    iteration = _iteration(tmp_path)
    model = tmp_path / "model.model"
    model.write_text("model")
    workflow = tmp_path / "remote.toml"
    workflow.write_text(
        """schema_version = 1

[workflow]
initial_model = "model.model"

[[stages]]
name = "sampler"
actor = "fake:Actor"
"""
    )
    campaign = tmp_path / "campaign.toml"
    campaign.write_text(
        """schema_version = 1

[campaign]
label = "test-campaign"
ledger = "ledger.sqlite"
working_directory = "work"
iteration_manifests = ["iteration.toml"]
remote_workflow = "remote.toml"
entry_stage = "sampler"
final_stage = "sampler"

[campaign.archive_policy]
enabled = true
allow_equivalent_atoms = true
"""
        + extra_campaign
    )
    assert iteration.is_file()
    return campaign


def test_strict_schema_and_declaring_file_path_resolution(tmp_path: Path):
    campaign_path = _campaign(tmp_path)
    campaign = load_campaign_config(campaign_path)
    assert campaign.ledger == tmp_path / "ledger.sqlite"
    assert campaign.working_directory == tmp_path / "work"
    assert campaign.remote_workflow == tmp_path / "remote.toml"
    workflow = load_remote_workflow_config(campaign.remote_workflow)
    assert workflow.initial_model == tmp_path / "model.model"

    campaign_path.write_text(
        campaign_path.read_text()
        + "\n[campaign.training_verification]\n"
        + "energy_tolerance = 0.001\nforces_tolerance = 0.002\n"
    )
    configured = load_campaign_config(campaign_path)
    assert configured.training_verification.energy_tolerance == 0.001
    assert configured.training_verification.forces_tolerance == 0.002

    bad = tmp_path / "bad.toml"
    bad.write_text(
        campaign_path.read_text().replace("label =", "unknown = 1\nlabel =")
    )
    with pytest.raises(ValueError, match="Unknown keys"):
        load_campaign_config(bad)

    for tolerance in ("true", "nan", "inf"):
        invalid_tolerance = tmp_path / f"invalid-tolerance-{tolerance}.toml"
        invalid_tolerance.write_text(
            _campaign(tmp_path).read_text()
            + "\n[campaign.training_verification]\n"
            + f"energy_tolerance = {tolerance}\n"
        )
        with pytest.raises(ValueError, match="training_verification"):
            load_campaign_config(invalid_tolerance)


def test_remote_workflow_preserves_declared_archive_configuration(
    tmp_path: Path,
):
    workflow = tmp_path / "remote.toml"
    workflow.write_text(
        """schema_version = 1

[[stages]]
name = "selector"
actor = "fake:Selector"

[stages.archive]
kind = "selection"
eligible_roles = ["relaxed_winner"]

[[stages]]
name = "evaluator"
actor = "mlip_rft.rft_remote_handler:RemoteVaspEvaluator"

[stages.archive]
kind = "vasp"
selection_stage = "selector"
method_identifier = "vasp-r2scan"
"""
    )

    stages = load_remote_workflow_config(workflow).stages
    assert stages[0].archive == {
        "kind": "selection",
        "eligible_roles": ["relaxed_winner"],
    }
    assert stages[1].archive == {
        "kind": "vasp",
        "selection_stage": "selector",
        "method_identifier": "vasp-r2scan",
    }


def test_sto_2x2_uses_only_the_r2scan_functional_selector():
    workflow_path = (
        Path(__file__).parents[1]
        / "data/configs/remote_workflows/remote-workflow.sto-2x2.toml"
    )

    evaluator = next(
        stage
        for stage in load_remote_workflow_config(workflow_path).stages
        if stage.name == "evaluator"
    )
    incar_kwargs = evaluator.settings["incar_kwargs"]

    assert incar_kwargs["metagga"] == "R2SCAN"
    assert "xc" not in incar_kwargs


def test_lora_trainer_paths_resolve_from_the_workflow_file(tmp_path: Path):
    training = tmp_path / "training.yaml"
    foundation = tmp_path / "foundation.model"
    training.write_text("model: MACE\n")
    foundation.write_text("model")
    workflow = tmp_path / "remote.toml"
    workflow.write_text(
        """schema_version = 1

[[stages]]
name = "trainer"
actor = "mlip_rft.rft_remote_handler:MaceLoraTrainer"

[stages.settings]
config_file = "training.yaml"
foundation_model = "foundation.model"
"""
    )

    settings = load_remote_workflow_config(workflow).stages[0].settings

    assert settings["config_file"] == str(training)
    assert settings["foundation_model"] == str(foundation)


def test_scratch_trainer_config_path_resolves_from_the_workflow_file(
    tmp_path: Path,
):
    training = tmp_path / "training.yaml"
    training.write_text("model: MACE\n")
    workflow = tmp_path / "remote.toml"
    workflow.write_text(
        """schema_version = 1

[[stages]]
name = "trainer"
actor = "mlip_rft.rft_remote_handler:MaceScratchTrainer"

[stages.settings]
config_file = "training.yaml"
"""
    )

    settings = load_remote_workflow_config(workflow).stages[0].settings

    assert settings["config_file"] == str(training)


def test_vasp_singlepoint_script_resolves_from_the_workflow_file(
    tmp_path: Path,
):
    payload = tmp_path / "payload.py"
    payload.write_text("")
    workflow = tmp_path / "remote.toml"
    workflow.write_text(
        """schema_version = 1

[[stages]]
name = "evaluator"
actor = "mlip_rft.rft_remote_handler:RemoteVaspEvaluator"

[stages.settings]
singlepoint_script = "payload.py"
"""
    )

    settings = load_remote_workflow_config(workflow).stages[0].settings

    assert settings["singlepoint_script"] == str(payload)


def test_archive_iterations_resume_from_completed_stage_outputs(
    tmp_path: Path,
):
    (tmp_path / "AL_progress.json").write_text(
        json.dumps(
            {
                "outputs": {
                    "sampler": {"0": ["sampled.extxyz"], "1": ["next.extxyz"]},
                    "selector": {"0": ["selected.extxyz"]},
                }
            }
        )
    )

    assert _archive_iterations(tmp_path) == {"sampler": 2, "selector": 1}


def test_campaign_is_sole_source_of_label_and_stage_choices_are_preflighted(
    tmp_path: Path,
):
    campaign_path = _campaign(tmp_path)
    campaign_path.write_text(
        campaign_path.read_text().replace(
            'entry_stage = "sampler"', 'entry_stage = "missing"'
        )
    )
    with pytest.raises(ValueError, match="stage choices"):
        build_campaign_handler(campaign_path, actor_factory=lambda _: object())

    invalid = tmp_path / "invalid.toml"
    invalid.write_text(
        campaign_path.read_text()
        .replace('entry_stage = "missing"', 'entry_stage = "sampler"')
        .replace('label = "test-campaign"', 'label = "TestCampaign"')
    )
    with pytest.raises(ValueError, match="lowercase"):
        load_campaign_config(invalid)


class _Actor:
    def __init__(self) -> None:
        self.output: Path | None = None

    def update(
        self, calcdir: Path, actor_input: Path | list[Path], **kwargs: object
    ) -> None:
        self.output = calcdir / "artifact.extxyz"
        self.output.write_text(str(actor_input))

    def get_output(self) -> Path:
        assert self.output is not None
        return self.output


def test_snapshots_staged_handler_ledger_reopen_and_normal_resume(
    tmp_path: Path,
):
    campaign_path = _campaign(tmp_path)
    created: list[_Actor] = []

    def factory(_: object) -> _Actor:
        actor = _Actor()
        created.append(actor)
        return actor

    handler = build_campaign_handler(campaign_path, actor_factory=factory)
    assert handler.num_iterations == 1
    assert [stage.name for stage in handler.stages] == ["sampler"]
    assert handler.ledger.repository.path == tmp_path / "ledger.sqlite"
    snapshot = tmp_path / "work" / "snapshots" / "remote.toml"
    manifest_snapshot = (
        tmp_path / "work" / "snapshots" / "iterations" / "iteration.toml"
    )
    assert snapshot.read_text() == (tmp_path / "remote.toml").read_text()
    assert (
        manifest_snapshot.read_text()
        == (tmp_path / "iteration.toml").read_text()
    )

    (tmp_path / "remote.toml").write_text(
        (tmp_path / "remote.toml")
        .read_text()
        .replace('actor = "fake:Actor"', 'actor = "changed:Actor"')
    )
    assert (
        build_campaign_handler(
            campaign_path, actor_factory=factory
        ).remote_workflow_snapshot
        == snapshot
    )
    run_campaign(campaign_path, actor_factory=factory)
    assert (tmp_path / "work" / "AL_progress.json").is_file()
    before = len(created)
    run_campaign(campaign_path, actor_factory=factory)
    assert len(created) == before + 1
    progress = json.loads((tmp_path / "work" / "AL_progress.json").read_text())
    assert progress["num_iterations"] == 1


class _FakeArrayTask:
    created: list[Path] = []
    failed_run: str | None = None
    submit_count = 0

    def __init__(self, configs):
        self.configs = configs
        self.outputs: list[Path] = []
        self.created.extend(config.model.path for config in configs)

    def submit(self) -> None:
        type(self).submit_count += 1
        for config in self.configs:
            if config.identity.run_id == self.failed_run:
                raise RuntimeError("deterministic task failure")
            output = config.paths.relaxation_dir / "fake.extxyz"
            output.parent.mkdir(parents=True, exist_ok=True)
            frames = []
            for role, energy in zip(
                ("founder", "winner", "relaxed_winner"),
                (1.0, 2.0, 3.0),
                strict=True,
            ):
                atoms = Atoms("H", positions=[[energy, 0.0, 0.0]])
                atoms.info.update(
                    {
                        "cmaes_run_id": config.identity.run_id,
                        "cmaes_role": role,
                        "REF_energy": energy,
                        "cmaes_generations": config.evolve.generations,
                    }
                )
                atoms.arrays["REF_forces"] = np.array([[energy, 0.0, 0.0]])
                frames.append(atoms)
            write(output, frames, format="extxyz")
            self.outputs.append(output)

    def collect_results(self) -> list[Path]:
        return self.outputs


def test_cmaes_sampler_shares_model_and_collects_ordered_role_triples(
    tmp_path: Path,
):
    iteration = _iteration(tmp_path)
    append_iteration_runs(iteration, count=1)
    model = tmp_path / "foundation.model"
    model.write_text("model")
    _FakeArrayTask.created = []
    _FakeArrayTask.submit_count = 0
    sampler = CmaesSampler([iteration], array_task_factory=_FakeArrayTask)

    sampler.update(tmp_path / "calc", model)

    assert len(_FakeArrayTask.created) == 2
    staged_model = _FakeArrayTask.created[0]
    assert staged_model == model
    assert _FakeArrayTask.created[1] == model
    artifacts = sampler.get_sampled_configs()
    assert len(artifacts) == 2
    frames = [
        frame
        for artifact in artifacts
        for frame in cast(list[Atoms], read(artifact, index=":"))
    ]
    assert [frame.info["cmaes_role"] for frame in frames] == [
        "founder",
        "winner",
        "relaxed_winner",
        "founder",
        "winner",
        "relaxed_winner",
    ]
    assert frames[1].info["REF_energy"] == 2.0
    assert "REF_forces" in frames[2].arrays
    assert sampler.get_sampled_configs() == artifacts
    assert _FakeArrayTask.submit_count == 1


def test_cmaes_sampler_reports_the_failed_run(tmp_path: Path):
    iteration = _iteration(tmp_path)
    model = tmp_path / "foundation.model"
    model.write_text("model")
    _FakeArrayTask.created = []
    _FakeArrayTask.failed_run = "run_000"
    try:
        sampler = CmaesSampler([iteration], array_task_factory=_FakeArrayTask)
        with pytest.raises(
            RuntimeError, match="array failed.*deterministic task failure"
        ):
            sampler.update(tmp_path / "calc", model)
            sampler.get_sampled_configs()
    finally:
        _FakeArrayTask.failed_run = None


def test_cmaes_sampler_resumes_at_the_persisted_manifest_index(tmp_path: Path):
    first = _iteration(tmp_path)
    second = tmp_path / "iteration_001.toml"
    second.write_text(
        first.read_text()
        .replace('id = "iteration_000"', 'id = "iteration_001"')
        .replace('output_dir = "results"', 'output_dir = "results_001"')
    )
    model = tmp_path / "foundation.model"
    model.write_text("model")
    sampler = CmaesSampler(
        [first, second], array_task_factory=_FakeArrayTask, initial_iteration=1
    )

    sampler.update(tmp_path / "calc", model)

    assert sampler._staged_task is not None
    assert (
        sampler._staged_task.configs[0].identity.iteration_id
        == "iteration_001"
    )


def test_cmaes_sampler_collects_new_output_for_each_iteration(tmp_path: Path):
    first = _iteration(tmp_path)
    second = tmp_path / "iteration_001.toml"
    second.write_text(
        first.read_text()
        .replace('id = "iteration_000"', 'id = "iteration_001"')
        .replace('output_dir = "results"', 'output_dir = "results_001"')
    )
    model = tmp_path / "foundation.model"
    model.write_text("model")
    _FakeArrayTask.submit_count = 0
    sampler = CmaesSampler([first, second], array_task_factory=_FakeArrayTask)

    sampler.update(tmp_path / "calc-0", model)
    first_output = sampler.get_sampled_configs()
    sampler.update(tmp_path / "calc-1", model)
    second_output = sampler.get_sampled_configs()

    assert _FakeArrayTask.submit_count == 2
    assert first_output != second_output


def test_remote_role_triple_array_shares_only_the_model(tmp_path: Path):
    iteration = _iteration(tmp_path)
    append_iteration_runs(iteration, count=1)
    (tmp_path / "founder.toml").write_text('bulk_cell = "bulk.POSCAR"\n')
    (tmp_path / "bulk.POSCAR").write_text("bulk")
    model = tmp_path / "model.model"
    model.write_text("model")
    configs = [
        load_resolved_workflow_config(path)
        for path in prepare_iteration_runs(iteration, current_model_path=model)
    ]

    class FakeRemoteFileSystem:
        copied_directories: list[tuple[Path, Path]] = []

        def put_dir(self, source: Path, destination: Path) -> None:
            self.copied_directories.append((source, destination))

        def exists(self, path: Path) -> bool:
            return False

    class FakeArrayTask:
        instance: FakeArrayTask
        finished = True

        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs
            self.calcdir = Path("remote-array") / "calcdirs"
            self.local_savepath = cast(Path, kwargs["local_savepath"])
            self.events: list[str] = []
            type(self).instance = self

        def allocate_data(self) -> None:
            self.all_calcpaths = [
                self.calcdir / str(index) for index in range(2)
            ]

        def submit(self) -> None:
            self.events.append("submit")

        def finish_check(self) -> bool:
            self.events.append("finish_check")
            return type(self).finished

        def collect_results(self) -> None:
            self.events.append("collect_results")
            for index in range(2):
                artifact = (
                    self.local_savepath
                    / "calcdirs"
                    / str(index)
                    / "bundle"
                    / f"run_{index:03d}"
                    / "cmaes_role_triple.extxyz"
                )
                artifact.parent.mkdir(parents=True, exist_ok=True)
                write(artifact, [Atoms("H")] * 3, format="extxyz")

    remote_fs = FakeRemoteFileSystem()
    task = CmaesRoleTripleArrayTask(
        configs,
        remote_fs=cast(object, remote_fs),
        cluster_config=cast(object, object()),
        remote_savepath=tmp_path / "remote",
        num_parallel=4,
        array_task_factory=FakeArrayTask,
    )

    task.prepare()

    fake = FakeArrayTask.instance
    assert fake.kwargs["shared_ressources"] == [model]
    assert fake.kwargs["num_parallel"] == 4
    assert len(remote_fs.copied_directories) == 2
    for index, (source, _) in enumerate(remote_fs.copied_directories):
        assert (source / "assets" / "bulk.POSCAR").read_text() == "bulk"
        assert not (source / "model.model").exists()
        assert (
            'path = "../../../model.model"'
            in (source / "resolved.toml").read_text()
        )
        assert (
            f'founder = "run_{index:03d}/founder.POSCAR"'
            in (source / "resolved.toml").read_text()
        )

    task.submit()

    assert fake.events == ["submit", "collect_results", "finish_check"]
    assert len(task.collect_results()) == 2
    FakeArrayTask.finished = False
    try:
        with pytest.raises(RuntimeError, match="run_000, run_001"):
            task.submit()
        assert fake.events[-3:] == [
            "submit",
            "collect_results",
            "finish_check",
        ]
    finally:
        FakeArrayTask.finished = True


def test_remote_role_triple_task_rehomes_inputs_and_collects_artifact(
    tmp_path: Path,
):
    iteration = _iteration(tmp_path)
    (tmp_path / "founder.toml").write_text('bulk_cell = "bulk.POSCAR"\n')
    (tmp_path / "bulk.POSCAR").write_text("bulk")
    model = tmp_path / "model.model"
    model.write_text("model")
    resolved_path = prepare_iteration_runs(
        iteration, current_model_path=model
    )[0]
    config = load_resolved_workflow_config(resolved_path)

    class FakeSingleTask:
        instance: FakeSingleTask

        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs
            self.calcdir = Path("remote-calcdir")
            self.allocated = False
            self.copied: Path | None = None
            self.submitted = False
            self.collected = False
            type(self).instance = self

        def allocate_data(self) -> None:
            self.allocated = True

        def copy_path(self, path: Path) -> None:
            self.copied = path

        def submit(self) -> None:
            self.submitted = True

        def finish_check(self) -> bool:
            return True

        def collect_results(self) -> None:
            self.collected = True
            result = (
                cast(Path, self.kwargs["local_savepath"])
                / "bundle"
                / "cmaes_role_triple.extxyz"
            )
            result.parent.mkdir(parents=True)
            write(result, [Atoms("H")] * 3, format="extxyz")

    task = CmaesRoleTripleTask(
        config,
        remote_fs=cast(object, object()),
        cluster_config=cast(object, object()),
        remote_savepath=tmp_path / "remote",
        single_task_factory=FakeSingleTask,
    )

    task.prepare()

    fake = FakeSingleTask.instance
    assert fake.allocated
    assert fake.copied is not None
    assert not fake.submitted
    assert (fake.copied / "model.model").read_text() == "model"
    assert (fake.copied / "assets" / "bulk.POSCAR").read_text() == "bulk"
    assert (
        'config = "founder.toml"'
        in (fake.copied / "resolved.toml").read_text()
    )
    assert (
        'bulk_cell = "assets/bulk.POSCAR"'
        in (fake.copied / "founder.toml").read_text()
    )

    task.submit()

    assert fake.submitted
    assert fake.collected
    assert task.collect_results().is_file()


def _trainer_stage(
    actor: str = "mlip_rft.rft_remote_handler:MaceLoraTrainer",
    **settings: object,
) -> StageConfig:
    return StageConfig(
        name="trainer",
        actor=actor,
        settings=settings,
        combine=False,
        output_extension="model",
        initial_input=None,
        archive=None,
        training_verification=None,
    )


def test_validation_split_settings_are_optional_and_paired():
    stage = _trainer_stage()

    assert _validation_split_settings(stage, {"evaluator_stage": "e"}) is None
    assert _validation_split_settings(
        stage, {"validation_per_stoichiometry": 1, "validation_seed": 5}
    ) == (1, 5)
    with pytest.raises(ValueError, match="requires both"):
        _validation_split_settings(stage, {"validation_seed": 5})


@pytest.mark.parametrize(
    ("stage", "settings", "message"),
    [
        (_trainer_stage(), {"validation_per_stoichiometry": 0}, "positive"),
        (_trainer_stage(), {"validation_per_stoichiometry": True}, "positive"),
        (_trainer_stage(), {"validation_seed": -1}, "non-negative"),
        (
            _trainer_stage("mock:Trainer"),
            {},
            "requires a MACE trainer",
        ),
        (
            _trainer_stage(validation_fraction=0.5),
            {},
            "replaces validation_fraction",
        ),
    ],
)
def test_validation_split_settings_reject_misconfiguration(
    stage: StageConfig, settings: dict[str, object], message: str
):
    combined = {
        "validation_per_stoichiometry": 1,
        "validation_seed": 5,
    } | settings
    with pytest.raises(ValueError, match=message):
        _validation_split_settings(stage, combined)
