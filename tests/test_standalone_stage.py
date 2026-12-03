from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.io import read, write
from remote_handler.core.cluster_config import ClusterConfig
from remote_handler.core.file_handler import LocalFileSystem
from remote_handler.core.manifest import TaskHandle
from remote_handler.workflows.evaluators import VASPEvaluator
from remote_handler.workflows.trainers import MaceModelTrainer
from stoms.atomsledger import (
    AggregationMemberInput,
    AtomsLedger,
    Provenance,
    StructureSourceSpec,
)

from mlip_rft.rft_remote_handler import MaceScratchTrainer, RemoteVaspEvaluator
from mlip_rft.standalone_stage import (
    TaskManifest,
    _import_dft,
    collect,
    export_selection,
    main,
    submit,
)


def _direct_cluster(savepath: Path) -> ClusterConfig:
    return ClusterConfig(
        remote_machine="local",
        partition="p",
        conda_env="",
        conda_source="",
        savepath=str(savepath),
        template="unused.sh.j2",
        executor="direct",
    )


def test_task_manifest_round_trip(tmp_path: Path):
    path = tmp_path / "task.json"
    original = TaskManifest(
        tmp_path / "remote.toml",
        "evaluator",
        tmp_path / "input.extxyz",
        tmp_path / "work",
        "dft",
    )
    original.write(path)
    assert TaskManifest.read(path) == original


def test_export_selection_preserves_order_content_and_ledger(tmp_path: Path):
    ledger_path = tmp_path / "ledger.sqlite"
    ledger = AtomsLedger.open(ledger_path)
    ids = [
        ledger.add_structure(
            Atoms(symbol),
            StructureSourceSpec(kind="test", name=symbol, tool="pytest"),
            Provenance(created_by="test", purpose="test"),
        )
        for symbol in ("H", "He")
    ]
    ledger.create_aggregation(
        name="example/iteration-005/vasp-selection",
        external_key="campaign:example:iteration:005:aggregation:vasp-selection",
        members=[AggregationMemberInput(sid) for sid in reversed(ids)],
    )
    before = ledger_path.read_bytes()
    output = tmp_path / "export" / "selected.extxyz"

    assert (
        main(
            [
                "export-selection",
                str(ledger_path),
                str(output),
                "--campaign",
                "example",
                "--iteration",
                "5",
            ]
        )
        == 0
    )

    frames = read(output, ":")
    assert [frame.info["stoms_structure_id"] for frame in frames] == ids[::-1]
    assert [frame.get_chemical_formula() for frame in frames] == ["He", "H"]
    assert ledger_path.read_bytes() == before
    # This is the same content check used by standalone DFT import.
    from mlip_rft.stoms_archive import clean_atoms

    for frame in frames:
        ledger.validate_structure_content(
            frame.info["stoms_structure_id"], clean_atoms(frame)
        )
    with pytest.raises(FileExistsError):
        export_selection(ledger_path, output, campaign="example", iteration=5)


def test_export_selection_does_not_create_a_missing_ledger(tmp_path: Path):
    ledger_path = tmp_path / "missing.ledger"
    with pytest.raises(FileNotFoundError, match="Ledger does not exist"):
        export_selection(
            ledger_path,
            tmp_path / "output.extxyz",
            campaign="example",
            iteration=5,
        )
    assert not ledger_path.exists()


def test_dft_import_requires_ids_on_every_frame(tmp_path: Path):
    artifact = tmp_path / "results.extxyz"
    write(artifact, [Atoms("H"), Atoms("H")], format="extxyz")
    with pytest.raises(ValueError, match="every frame"):
        _import_dft(artifact, tmp_path / "ledger.sqlite", "vasp")


def test_dft_import_validates_geometry_and_records_evaluation(tmp_path: Path):
    ledger = AtomsLedger.open(tmp_path / "ledger.sqlite")
    source = StructureSourceSpec(kind="test", name="input", tool="pytest")
    provenance = Provenance(created_by="test", purpose="test")
    structure = Atoms("H", positions=[[0.0, 0.0, 0.0]])
    structure_id = ledger.add_structure(structure, source, provenance)
    frame = structure.copy()
    frame.info.update({"stoms_structure_id": structure_id, "REF_energy": -1.0})
    frame.arrays["REF_forces"] = np.zeros((1, 3))
    artifact = tmp_path / "results.extxyz"
    write(artifact, frame, format="extxyz")

    _import_dft(artifact, tmp_path / "ledger.sqlite", "vasp-test")

    assert len(list(ledger.find_evaluations())) == 1


def test_dft_import_ignores_remote_handler_bookkeeping(tmp_path: Path):
    ledger = AtomsLedger.open(tmp_path / "ledger.sqlite")
    source = StructureSourceSpec(kind="test", name="input", tool="pytest")
    provenance = Provenance(created_by="test", purpose="test")
    structure = Atoms("H", positions=[[0.0, 0.0, 0.0]])
    structure_id = ledger.add_structure(structure, source, provenance)
    frame = structure.copy()
    frame.info.update(
        {
            "stoms_structure_id": structure_id,
            "REF_energy": -1.0,
            "file_index": 0,
            "iteration_index": 0,
        }
    )
    frame.arrays["REF_forces"] = np.zeros((1, 3))
    artifact = tmp_path / "results.extxyz"
    write(artifact, frame, format="extxyz")

    _import_dft(artifact, tmp_path / "ledger.sqlite", "vasp-test")

    assert len(list(ledger.find_evaluations())) == 1


def test_base_help_describes_standalone_lifecycle(
    capsys: pytest.CaptureFixture[str],
):
    with pytest.raises(SystemExit) as exc_info:
        main(["--help"])

    assert exc_info.value.code == 0
    help_text = capsys.readouterr().out
    assert "without a campaign" in help_text
    assert "stoms_structure_id" in help_text
    assert "submit" in help_text
    assert "collect" in help_text


def test_collect_rejects_a_manifest_for_the_other_stage(tmp_path: Path):
    manifest = tmp_path / "task.json"
    TaskManifest(
        tmp_path / "remote.toml",
        "evaluator",
        tmp_path / "input.extxyz",
        tmp_path / "work",
        "dft",
    ).write(manifest)

    with pytest.raises(ValueError, match="not training"):
        collect(manifest, requested_kind="training")


def test_scratch_training_stage_supports_standalone_submit_and_collect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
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
    (tmp_path / "training.yaml").write_text("model: MACE\n")
    input_path = tmp_path / "training.extxyz"
    validation_path = tmp_path / "validation.extxyz"
    write(input_path, Atoms("H"), format="extxyz")
    write(validation_path, Atoms("H"), format="extxyz")

    class FakeActor:
        def __init__(self, collect_only: bool):
            self.collect_only = collect_only

        def update(
            self,
            calcdir: Path,
            actor_input: Path,
            validation_input: Path | None = None,
            **kwargs: object,
        ) -> None:
            self.updated = (calcdir, actor_input, validation_input)

        def submit(self) -> None:
            self.submitted = True

        def collect(self, calcdir: Path) -> Path:
            self.collect_calcdir = calcdir
            output = tmp_path / "Model.model"
            output.write_text("model")
            return output

    actors: list[FakeActor] = []

    def make_actor(stage, *, collect_only: bool = False) -> FakeActor:
        actor = FakeActor(collect_only)
        actors.append(actor)
        return actor

    monkeypatch.setattr("mlip_rft.standalone_stage._actor", make_actor)
    manifest_path = tmp_path / "task.json"
    workdir = tmp_path / "work"

    submit(
        manifest_path,
        workflow,
        "trainer",
        input_path,
        workdir,
        requested_kind="training",
        validation_input=validation_path,
    )
    assert actors[0].collect_only is False
    assert actors[0].updated == (
        workdir.resolve() / "calc",
        input_path.resolve(),
        validation_path.resolve(),
    )
    output = collect(manifest_path, requested_kind="training")

    assert actors[1].collect_only is True
    assert actors[1].collect_calcdir == workdir.resolve() / "calc"
    assert output == tmp_path / "Model.model"
    assert TaskManifest.read(manifest_path).output == output


@pytest.mark.parametrize(
    ("actor", "accepted"),
    [
        ("MaceLoraTrainer", True),
        ("MaceScratchTrainer", True),
        ("RemoteVaspEvaluator", False),
    ],
)
def test_validation_input_is_limited_to_mace_trainers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    actor: str,
    accepted: bool,
):
    workflow = tmp_path / "remote.toml"
    workflow.write_text(
        f"""schema_version = 1

[[stages]]
name = "trainer"
actor = "mlip_rft.rft_remote_handler:{actor}"
"""
    )
    input_path = tmp_path / "training.extxyz"
    validation_path = tmp_path / "validation.extxyz"
    write(input_path, Atoms("H"), format="extxyz")
    write(validation_path, Atoms("H"), format="extxyz")
    updates: list[Path | None] = []

    class FakeActor:
        def update(
            self,
            calcdir: Path,
            actor_input: Path,
            validation_input: Path | None = None,
        ) -> None:
            updates.append(validation_input)

        def submit(self) -> None:
            pass

    monkeypatch.setattr(
        "mlip_rft.standalone_stage._actor",
        lambda stage, *, collect_only=False: FakeActor(),
    )
    monkeypatch.setattr(
        "mlip_rft.standalone_stage._kind", lambda stage: "training"
    )

    def run() -> None:
        submit(
            tmp_path / "task.json",
            workflow,
            "trainer",
            input_path,
            tmp_path / "work",
            validation_input=validation_path,
        )

    if accepted:
        run()
        assert updates == [validation_path.resolve()]
    else:
        with pytest.raises(ValueError, match="only valid for MACE"):
            run()
        assert updates == []


def test_training_cli_accepts_validation_input(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    captured: dict[str, object] = {}

    def fake_submit(*args: object, **kwargs: object) -> Path:
        captured["args"] = args
        captured.update(kwargs)
        return tmp_path / "task.json"

    monkeypatch.setattr("mlip_rft.standalone_stage.submit", fake_submit)
    workflow = tmp_path / "workflow.toml"
    input_path = tmp_path / "training.extxyz"
    validation_path = tmp_path / "validation.extxyz"

    assert (
        main(
            [
                "training",
                "submit",
                str(workflow),
                "trainer",
                str(input_path),
                "--workdir",
                str(tmp_path / "work"),
                "--manifest",
                str(tmp_path / "task.json"),
                "--validation-input",
                str(validation_path),
            ]
        )
        == 0
    )

    assert captured["validation_input"] == validation_path
    assert capsys.readouterr().out == f"{tmp_path / 'task.json'}\n"


# ---------------------------------------------------------------------------
# The new remote-handler backbone (DetachableTaskMixin) supports "submit in
# one process, collect from a fresh one" natively: construct the same actor
# twice with identical kwargs, only ``collect_only`` differs. update() then
# either builds+allocates (collect_only=False) or reconstructs the
# already-submitted task from its manifest (collect_only=True) -- no
# hand-rolled manifest reconstruction needed on our side any more. These
# tests exercise our RemoteVaspEvaluator/MaceScratchTrainer wrappers end to
# end against the scheduler-free "direct" executor on a LocalFileSystem.
# ---------------------------------------------------------------------------

_FAKE_DFT_SCRIPT = """
import sys
from pathlib import Path

import ase.io
import numpy as np
from ase.calculators.singlepoint import SinglePointCalculator

calc = Path(sys.argv[1])
atoms = ase.io.read(calc / "dft.extxyz")
if not atoms.info.get("ok", 1):
    raise SystemExit(0)
atoms.calc = SinglePointCalculator(
    atoms, energy=-1.0, forces=np.zeros((len(atoms), 3))
)
ase.io.write(calc / "dft_dft.extxyz", atoms)
(calc / "is_finished.info").write_text("done")
"""

_FAKE_TRAIN_SCRIPT = """
import json
import pickle
import sys
from pathlib import Path

calc = Path(sys.argv[1])
data = json.load(open(calc / "input_train.json"))
models_dir = calc / "models"
models_dir.mkdir(parents=True, exist_ok=True)
with open(models_dir / f"{data['model_name']}.model", "wb") as f:
    pickle.dump({"seed": data["seed"]}, f)
(calc / "is_finished.info").write_text("done")
"""


def _manifest_path_for(results_dir: Path) -> Path:
    return Path(str(results_dir) + ".manifest.json")


def test_vasp_evaluator_submits_detached_and_collects_from_a_fresh_construction(
    tmp_path: Path,
):
    remote = tmp_path / "remote"
    remote.mkdir()
    script = tmp_path / "fake_dft.py"
    script.write_text(_FAKE_DFT_SCRIPT)
    traj = tmp_path / "structures.extxyz"
    write(traj, [Atoms("H2O", cell=[10, 10, 10], pbc=True)], format="extxyz")

    cluster = _direct_cluster(remote)
    fs = LocalFileSystem()
    calcdir = tmp_path / "calc"

    def build(*, collect_only: bool) -> RemoteVaspEvaluator:
        evaluator = object.__new__(RemoteVaspEvaluator)
        evaluator.remote_fs = fs
        evaluator.actor = VASPEvaluator(
            remote_fs=fs,
            cluster_config=cluster,
            remote_savepath=str(remote),
            num_parallel=1,
            singlepoint_script=str(script),
            incar_kwargs={},
            loop_time=0.1,
            collect_only=collect_only,
        )
        evaluator.remote_savepath = remote
        return evaluator

    submitting = build(collect_only=False)
    submitting.update(calcdir, traj)
    submitting.submit()
    TaskHandle.from_file(
        _manifest_path_for(submitting.actor.results_dir)
    ).wait()

    collecting = build(collect_only=True)
    output = collecting.collect(calcdir)

    frames = read(output, index=":")
    assert len(frames) == 1
    assert frames[0].info["REF_energy"] == -1.0


def test_scratch_trainer_submits_detached_and_collects_from_a_fresh_construction(
    tmp_path: Path,
):
    remote = tmp_path / "remote"
    remote.mkdir()
    script = tmp_path / "fake_train.py"
    script.write_text(_FAKE_TRAIN_SCRIPT)
    config_file = tmp_path / "mace.yaml"
    config_file.write_text("dummy: true")
    db_file = tmp_path / "data.extxyz"
    write(db_file, Atoms("H2O"), format="extxyz")

    cluster = _direct_cluster(remote)
    fs = LocalFileSystem()
    calcdir = tmp_path / "calc"

    def build(*, collect_only: bool) -> MaceScratchTrainer:
        trainer = object.__new__(MaceScratchTrainer)
        trainer.remote_fs = fs
        trainer._validation_db_files = None
        trainer.actor = MaceModelTrainer(
            remote_fs=fs,
            cluster_config=cluster,
            config_file=str(config_file),
            training_script=str(script),
            remote_mace_train_runner="unused_run_train.py",
            num_models=1,
            loop_time=0.1,
            collect_only=collect_only,
        )
        trainer.remote_savepath = remote
        return trainer

    submitting = build(collect_only=False)
    submitting.update(calcdir, db_file)
    submitting.submit()
    TaskHandle.from_file(
        _manifest_path_for(submitting.actor.results_dir)
    ).wait()

    collecting = build(collect_only=True)
    output = collecting.collect(calcdir)

    assert output.name == "Model.model"
    assert output.is_file()
