from __future__ import annotations

import hashlib
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import read, write
from stoms.atomsledger import (
    AggregationMemberInput,
    AtomsLedger,
    EvaluationQuery,
    MethodSpec,
    Provenance,
    StructureContentMismatchError,
    StructureQuery,
    StructureSourceSpec,
)

from mlip_rft.stoms_archive import (
    ArchivingActor,
    SamplingArchive,
    SelectionArchive,
    TrainingInputMismatchError,
    TrainingInputVerifier,
    TrainingVerificationActor,
    ValidationSplitter,
    VaspArchive,
    VaspArchivingActor,
    VaspJobResult,
    _validate_result_agreement,
)


def _artifact(path: Path, *, runs: int = 2) -> Path:
    frames: list[Atoms] = []
    for run_index in range(runs):
        for role in ("founder", "winner", "relaxed_winner"):
            atoms = Atoms("H", positions=[[0.0, 0.0, 0.0]])
            atoms.info.update(
                {
                    "cmaes_run_id": f"run_{run_index:03d}",
                    "cmaes_run_index": run_index,
                    "cmaes_role": role,
                    "cmaes_founder_seed": run_index + 1,
                    "cmaes_evolve_seed": run_index + 11,
                    "cmaes_generations": 4,
                    "cmaes_step_size": 0.12,
                }
            )
            if role != "founder":
                atoms.info["REF_energy"] = float(
                    run_index + (role == "relaxed_winner")
                )
                atoms.arrays["REF_forces"] = np.zeros((1, 3))
            frames.append(atoms)
    write(path, frames, format="extxyz")
    return path


def _archive(tmp_path: Path) -> tuple[AtomsLedger, SamplingArchive, Path]:
    ledger = AtomsLedger.open(tmp_path / "ledger.sqlite")
    model = tmp_path / "staged.model"
    model.write_bytes(b"staged-model")
    artifact = _artifact(tmp_path / "sampled.extxyz")
    archive = SamplingArchive(
        ledger,
        campaign_label="test-campaign",
        model_path=model,
        foundation_model_path=model,
        mace_method_identifier_base="mace-omat-medium",
    )
    return ledger, archive, artifact


def _use_rft_model(tmp_path: Path, archive: SamplingArchive) -> None:
    model = tmp_path / "trained.model"
    model.write_bytes(b"trained-model")
    archive.model_path = model


def test_sampling_archive_records_roles_equivalent_runs_and_ordered_aggregations(
    tmp_path: Path,
):
    ledger, archive, artifact = _archive(tmp_path)

    result = archive.archive([artifact], iteration=0)

    records = list(
        ledger.find_structures(
            StructureQuery(
                tags_all=("campaign:test-campaign", "stage:sampling")
            )
        )
    )
    assert len(records) == 6
    assert len({record.id for record in records}) == 6
    assert (
        result.aggregations["founder"].members[0].structure_id
        == result.structure_ids[("run_000", "founder")]
    )
    assert [
        member.structure_id for member in result.aggregations["all"].members
    ] == [
        result.structure_ids[(run_id, role)]
        for run_id in ("run_000", "run_001")
        for role in ("founder", "winner", "relaxed_winner")
    ]
    first_frame = cast(Atoms, read(artifact, index=0))
    assert (
        first_frame.info["stoms_structure_id"]
        == result.structure_ids[("run_000", "founder")]
    )


def test_sampling_archive_stores_mace_properties_method_name_and_model_hash(
    tmp_path: Path,
):
    ledger, archive, artifact = _archive(tmp_path)

    archive.archive([artifact], iteration=0)

    evaluations = list(ledger.find_evaluations())
    assert len(evaluations) == 4
    assert {
        evaluation.method.method_identifier for evaluation in evaluations
    } == {"mace-omat-medium-foundation"}
    expected_hash = hashlib.sha256(b"staged-model").hexdigest()
    assert evaluations[0].method.parameters["model_sha256"] == expected_hash
    assert all(
        set(evaluation.properties) == {"energy", "forces"}
        for evaluation in evaluations
    )


def test_sampling_archive_rejects_partially_available_mace_evaluation(
    tmp_path: Path,
):
    ledger = AtomsLedger.open(tmp_path / "ledger.sqlite")
    model = tmp_path / "model"
    model.write_text("model")
    artifact = _artifact(tmp_path / "sampled.extxyz", runs=1)
    frames = cast(list[Atoms], read(artifact, index=":"))
    frames[1].arrays.pop("REF_forces")
    write(artifact, frames, format="extxyz")

    with pytest.raises(ValueError, match="required properties"):
        SamplingArchive(
            ledger,
            campaign_label="campaign",
            model_path=model,
            foundation_model_path=model,
        ).archive([artifact], iteration=0)


def test_sampling_archive_records_foundation_model_on_sampled_structures(
    tmp_path: Path,
):
    ledger, archive, artifact = _archive(tmp_path)

    archive.archive([artifact], iteration=0)

    assert {
        record.source_spec.model_identifier
        for record in ledger.find_structures()
    } == {"mace-omat-medium-foundation"}
    assert {
        evaluation.method.parameters["model_generation"]
        for evaluation in ledger.find_evaluations()
    } == {"foundation"}


def test_sampling_archive_names_rft_model_after_its_training_iteration(
    tmp_path: Path,
):
    ledger, archive, artifact = _archive(tmp_path)
    _use_rft_model(tmp_path, archive)

    archive.archive([artifact], iteration=1)

    expected = "mace-omat-medium-rft-test-campaign-iteration-000"
    records = list(ledger.find_structures())
    assert {record.source_spec.model_identifier for record in records} == {
        expected
    }
    assert {
        record.source_spec.parameters["cmaes_founder_seed"]
        for record in records
    } == {1, 2}
    evaluations = list(ledger.find_evaluations())
    assert {
        evaluation.method.method_identifier for evaluation in evaluations
    } == {expected}
    assert {
        evaluation.method.parameters["model_generation"]
        for evaluation in evaluations
    } == {"rft"}


def test_sampling_archive_rejects_rft_model_in_iteration_zero(
    tmp_path: Path,
):
    _, archive, artifact = _archive(tmp_path)
    _use_rft_model(tmp_path, archive)

    with pytest.raises(ValueError, match="foundation model"):
        archive.archive([artifact], iteration=0)


class _Selector:
    eligible_roles: tuple[str, ...] = ()

    def __init__(self, input_path: Path, output_path: Path) -> None:
        self.input_path = input_path
        self.output_path = output_path

    def update(
        self, calcdir: Path, actor_input: Path | list[Path], **kwargs: object
    ) -> None:
        frames = read(self.input_path, index=":")
        selected = [
            frame
            for frame in frames
            if frame.info["cmaes_role"] == "relaxed_winner"
        ]
        write(self.output_path, selected, format="extxyz")

    def get_output(self) -> Path:
        return self.output_path

    def get_archive_metadata(self) -> dict[str, object]:
        return {"selector_class": type(self).__name__, "number_selected": 2}


def test_selection_wrapper_preserves_path_roles_and_freezes_selection(
    tmp_path: Path,
):
    ledger, archive, artifact = _archive(tmp_path)
    archive.archive([artifact], iteration=0)
    selected_path = tmp_path / "selected.extxyz"
    selector = _Selector(artifact, selected_path)
    wrapped = ArchivingActor(
        selector,
        SelectionArchive(ledger, campaign_label="test-campaign"),
        iteration=0,
    )

    wrapped.update(tmp_path / "calc", artifact)

    assert wrapped.get_output() == [selected_path]
    assert selector.eligible_roles == ("relaxed_winner",)
    selected = read(selected_path, index=":")
    assert all(frame.info["stoms_structure_id"] for frame in selected)
    assert all(
        frame.info["cmaes_role"] == "relaxed_winner" for frame in selected
    )
    aggregation = ledger.get_aggregation_by_external_key(
        "campaign:test-campaign:iteration:000:aggregation:vasp-selection"
    )
    assert [member.structure_id for member in aggregation.members] == [
        frame.info["stoms_structure_id"] for frame in selected
    ]
    assert aggregation.metadata["selector_class"] == "_Selector"


def test_sampling_and_selection_archival_are_idempotent(tmp_path: Path):
    ledger, archive, artifact = _archive(tmp_path)

    first = archive.archive([artifact], iteration=0)
    second = archive.archive([artifact], iteration=0)

    assert first.structure_ids == second.structure_ids
    assert first.evaluation_ids == second.evaluation_ids
    assert {
        record.source_spec.model_identifier
        for record in ledger.find_structures()
    } == {"mace-omat-medium-foundation"}
    assert len(list(ledger.find_structures())) == 6
    assert len(list(ledger.find_evaluations())) == 4
    assert len(ledger.list_aggregations()) == 4

    selected_path = tmp_path / "selected.extxyz"
    frames = [
        frame
        for frame in read(artifact, index=":")
        if frame.info["cmaes_role"] == "relaxed_winner"
    ]
    write(selected_path, frames, format="extxyz")
    selection = SelectionArchive(ledger, campaign_label="test-campaign")
    first_selection = selection.archive(selected_path, iteration=0)
    second_selection = selection.archive(selected_path, iteration=0)
    assert first_selection.aggregation.id == second_selection.aggregation.id
    assert len(ledger.list_aggregations()) == 5


def _vasp_result(
    path: Path,
    structure_id: str,
    atoms: Atoms | None = None,
    *,
    energy: float = -1.0,
    forces: np.ndarray | None = None,
) -> Path:
    atoms = (
        Atoms("H", positions=[[0.0, 0.0, 0.0]])
        if atoms is None
        else atoms.copy()
    )
    atoms.info["stoms_structure_id"] = structure_id
    atoms.calc = SinglePointCalculator(
        atoms,
        energy=energy,
        forces=np.zeros((len(atoms), 3)) if forces is None else forces,
    )
    write(path, atoms, format="extxyz")
    return path


def test_vasp_archive_parses_and_correlates_exact_results(
    tmp_path: Path, monkeypatch
):
    ledger, sampling, artifact = _archive(tmp_path)
    sampled = sampling.archive([artifact], iteration=0)
    selected_path = tmp_path / "selected.extxyz"
    selected_id = sampled.structure_ids[("run_000", "relaxed_winner")]
    selected_frame = cast(list[Atoms], read(artifact, index=":"))[2]
    selected_frame.info["stoms_structure_id"] = selected_id
    write(selected_path, selected_frame, format="extxyz")
    selection = (
        SelectionArchive(ledger, campaign_label="test-campaign")
        .archive(selected_path, iteration=0)
        .aggregation
    )
    result_path = _vasp_result(
        tmp_path / "dft_dft.extxyz", selected_id, selected_frame, energy=-1.5
    )
    evaluator_result = cast(Atoms, read(result_path))
    evaluator_result.info["file_index"] = 0
    evaluator_result.info["iteration_index"] = 0
    write(result_path, evaluator_result, format="extxyz")

    class Parsed:
        properties = {"energy": -1.5, "forces": np.zeros((1, 3))}
        units = {"energy": "eV", "forces": "eV/Angstrom"}
        vasp_version = "6.5.1"
        pymatgen_version = "1"
        run_type = "static"
        explicit_incar: dict[str, object] = {}
        effective_incar: dict[str, object] = {}
        actual_kpoints = ()
        actual_kpoint_weights = ()
        energy_components: dict[str, float] = {}
        electronic_converged = True
        ionic_converged = True
        converged = True
        ionic_steps = 1
        file_hashes = {"vasprun.xml": "hash"}
        source_files = ("vasprun.xml",)
        warnings = ()

        def to_method_spec(self, *, method_identifier):
            from stoms.atomsledger import MethodSpec

            return MethodSpec(
                method_identifier=method_identifier,
                family="DFT",
                name="r2SCAN",
                code="VASP-6.5.1",
            )

    monkeypatch.setattr(
        "mlip_rft.stoms_archive.parse_vasp", lambda _: Parsed()
    )
    calculation = tmp_path / "vasp-job"
    calculation.mkdir()
    archived = VaspArchive(
        ledger,
        campaign_label="test-campaign",
        method_identifier="vasp-r2scan-production",
    ).archive(
        [VaspJobResult(calculation, result_path, remote_job_id="job-1")],
        selection=selection,
        iteration=0,
    )
    assert archived.training_data is not None
    evaluation = next(
        iter(
            ledger.find_evaluations(
                EvaluationQuery(method_identifiers=("vasp-r2scan-production",))
            )
        )
    )
    assert evaluation.method.method_identifier == "vasp-r2scan-production"
    assert evaluation.units["energy"] == "eV"
    assert evaluation.provenance.metadata["parser"]["file_hashes"] == {
        "vasprun.xml": "hash"
    }
    training_artifact = tmp_path / "training.extxyz"
    training_frame = selected_frame.copy()
    training_frame.info["REF_energy"] = -1.5
    training_frame.arrays["REF_forces"] = np.zeros((1, 3))
    write(training_artifact, training_frame, format="extxyz")
    TrainingInputVerifier(ledger, archived.training_data).verify(
        training_artifact
    )


def test_vasp_archive_rejects_missing_id_and_geometry_without_evaluation(
    tmp_path: Path, monkeypatch
):
    ledger, sampling, artifact = _archive(tmp_path)
    sampled = sampling.archive([artifact], iteration=0)
    selected_id = sampled.structure_ids[("run_000", "relaxed_winner")]
    selected_path = tmp_path / "selected.extxyz"
    frame = cast(list[Atoms], read(artifact, index=":"))[2]
    frame.info["stoms_structure_id"] = selected_id
    write(selected_path, frame, format="extxyz")
    selection = (
        SelectionArchive(ledger, campaign_label="test-campaign")
        .archive(selected_path, iteration=0)
        .aggregation
    )
    missing = tmp_path / "missing.extxyz"
    write(missing, Atoms("H", positions=[[0.0, 0.0, 0.0]]), format="extxyz")
    archive = VaspArchive(
        ledger, campaign_label="test-campaign", method_identifier="vasp"
    )
    with pytest.raises(ValueError, match="missing stoms_structure_id"):
        archive.archive(
            [VaspJobResult(tmp_path, missing)],
            selection=selection,
            iteration=0,
        )
    changed = frame.copy()
    changed.positions[0, 0] += 0.25
    changed_result = _vasp_result(
        tmp_path / "changed.extxyz", selected_id, changed
    )
    with pytest.raises(StructureContentMismatchError):
        archive.archive(
            [VaspJobResult(tmp_path, changed_result)],
            selection=selection,
            iteration=0,
        )
    assert not list(
        ledger.find_evaluations(EvaluationQuery(method_identifiers=("vasp",)))
    )


def test_vasp_archive_rejects_extxyz_parser_energy_disagreement(
    tmp_path: Path, monkeypatch
):
    ledger, sampling, artifact = _archive(tmp_path)
    sampled = sampling.archive([artifact], iteration=0)
    selected_id = sampled.structure_ids[("run_000", "relaxed_winner")]
    selected = cast(list[Atoms], read(artifact, index=":"))[2]
    selected.info["stoms_structure_id"] = selected_id
    selection_path = tmp_path / "selected.extxyz"
    write(selection_path, selected, format="extxyz")
    selection = (
        SelectionArchive(ledger, campaign_label="test-campaign")
        .archive(selection_path, iteration=0)
        .aggregation
    )
    result = _vasp_result(
        tmp_path / "dft_dft.extxyz", selected_id, selected, energy=-1.0
    )

    class Parsed:
        properties = {"energy": -1.5, "forces": np.zeros((1, 3))}
        units: dict[str, str] = {}

        def to_method_spec(self, *, method_identifier):
            raise AssertionError(
                "Parser output must be rejected before archival"
            )

    monkeypatch.setattr(
        "mlip_rft.stoms_archive.parse_vasp", lambda _: Parsed()
    )
    with pytest.raises(ValueError, match="energy disagrees"):
        VaspArchive(
            ledger, campaign_label="test-campaign", method_identifier="vasp"
        ).archive(
            [VaspJobResult(tmp_path, result)], selection=selection, iteration=0
        )


def test_result_agreement_reorders_parser_forces_by_structure():
    remote = Atoms(
        symbols=["O", "Sr", "Ti"],
        positions=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
    )
    remote_forces = np.asarray(
        [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9]]
    )
    remote.calc = SinglePointCalculator(
        remote, energy=-1.5, forces=remote_forces
    )

    parser_structure = Atoms(
        symbols=["Ti", "O", "Sr"],
        positions=[[2.0 + 1e-7, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
    )
    parser_forces = remote_forces[[2, 0, 1]]

    _validate_result_agreement(
        remote,
        {"energy": -1.5, "forces": parser_forces},
        parser_structure=parser_structure,
    )


def test_vasp_archive_stores_forces_in_result_frame_order(
    tmp_path: Path, monkeypatch
):
    remote_forces = np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
    frame = Atoms(
        symbols=["O", "H"],
        positions=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
    )
    ledger = AtomsLedger.open(tmp_path / "ledger.sqlite")
    structure_id = ledger.add_structure(
        frame,
        StructureSourceSpec(kind="test", name="test", tool="pytest"),
        Provenance(created_by="test", purpose="test"),
    )
    selection = ledger.create_aggregation(
        name="test/iteration-000/vasp-selection",
        external_key="test-selection",
        members=[AggregationMemberInput(structure_id)],
    )
    remote = Atoms(
        symbols=["H", "O"],
        positions=[[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
    )
    result = frame.copy()
    result.info["stoms_structure_id"] = structure_id
    result.calc = SinglePointCalculator(
        result, energy=-1.5, forces=remote_forces
    )
    result_path = tmp_path / "result.extxyz"
    write(result_path, result, format="extxyz")

    calculation = tmp_path / "vasp-job"
    calculation.mkdir()
    (calculation / "vasprun.xml").write_text("placeholder")

    class Parsed:
        properties = {
            "energy": -1.5,
            "forces": remote_forces[[1, 0]],
        }
        units = {"energy": "eV", "forces": "eV/Angstrom"}
        vasp_version = pymatgen_version = run_type = None
        explicit_incar = effective_incar = actual_kpoints = None
        actual_kpoint_weights = energy_components = None
        electronic_converged = ionic_converged = converged = True
        ionic_steps = 1
        file_hashes = {}
        source_files = warnings = {}

        def to_method_spec(self, *, method_identifier):
            return MethodSpec(method_identifier, family="DFT", name="VASP")

    monkeypatch.setattr(
        "mlip_rft.stoms_archive.parse_vasp", lambda _: Parsed()
    )
    monkeypatch.setattr(
        "mlip_rft.stoms_archive._load_vasp_final_structure",
        lambda _: remote,
    )
    archive = VaspArchive(
        ledger,
        campaign_label="test-campaign",
        method_identifier="vasp-test",
    )

    archived = archive.archive(
        [VaspJobResult(calculation, result_path)],
        selection=selection,
        iteration=0,
    )
    evaluation = next(
        iter(
            ledger.find_evaluations(
                EvaluationQuery(ids=tuple(archived.evaluation_ids.values()))
            )
        )
    )
    np.testing.assert_allclose(evaluation.properties["forces"], remote_forces)


def test_vasp_archive_replaces_selection_for_failed_job_and_is_idempotent(
    tmp_path: Path, monkeypatch
):
    ledger, sampling, artifact = _archive(tmp_path)
    sampled = sampling.archive([artifact], iteration=0)
    frames = cast(list[Atoms], read(artifact, index=":"))
    selected_ids = [
        sampled.structure_ids[("run_000", "relaxed_winner")],
        sampled.structure_ids[("run_001", "relaxed_winner")],
    ]
    for frame, structure_id in zip(frames[2::3], selected_ids, strict=True):
        frame.info["stoms_structure_id"] = structure_id
    selected_path = tmp_path / "selected.extxyz"
    write(selected_path, frames[2::3], format="extxyz")
    selection = (
        SelectionArchive(ledger, campaign_label="test-campaign")
        .archive(selected_path, iteration=0)
        .aggregation
    )

    class Parsed:
        properties = {"energy": -1.0, "forces": np.zeros((1, 3))}
        units: dict[str, str] = {}
        vasp_version = pymatgen_version = run_type = None
        explicit_incar: dict[str, object] = {}
        effective_incar: dict[str, object] = {}
        actual_kpoints = actual_kpoint_weights = energy_components = ()
        electronic_converged = ionic_converged = converged = True
        ionic_steps = 1
        file_hashes: dict[str, str] = {}
        source_files = warnings = ()

        def to_method_spec(self, *, method_identifier):
            from stoms.atomsledger import MethodSpec

            return MethodSpec(
                method_identifier=method_identifier, family="DFT", name="VASP"
            )

    monkeypatch.setattr(
        "mlip_rft.stoms_archive.parse_vasp", lambda _: Parsed()
    )
    good = _vasp_result(
        tmp_path / "good.extxyz", selected_ids[0], frames[2], energy=-1.0
    )
    failed = tmp_path / "failed.extxyz"
    _vasp_result(failed, selected_ids[1], frames[5])
    archive = VaspArchive(
        ledger,
        campaign_label="test-campaign",
        method_identifier="vasp",
        minimum_successful_count=1,
    )
    first = archive.archive(
        [
            VaspJobResult(tmp_path, good),
            VaspJobResult(
                tmp_path,
                failed,
                structure_id=selected_ids[1],
                failure={"reason": "timeout"},
            ),
        ],
        selection=selection,
        iteration=0,
        attempt=1,
    )
    assert first.selection.supersedes_id == selection.id
    assert first.failed_structure_ids == (selected_ids[1],)
    second = archive.archive(
        [
            VaspJobResult(tmp_path, good),
            VaspJobResult(
                tmp_path,
                failed,
                structure_id=selected_ids[1],
                failure={"reason": "timeout"},
            ),
        ],
        selection=selection,
        iteration=0,
        attempt=1,
    )
    assert second.selection.id == first.selection.id
    assert (
        len(
            list(
                ledger.find_evaluations(
                    EvaluationQuery(method_identifiers=("vasp",))
                )
            )
        )
        == 1
    )


def test_vasp_archiving_actor_uses_collected_directories_and_cross_checks_output(
    tmp_path: Path, monkeypatch
):
    ledger, sampling, artifact = _archive(tmp_path)
    sampled = sampling.archive([artifact], iteration=0)
    selected_id = sampled.structure_ids[("run_000", "relaxed_winner")]
    selected = cast(list[Atoms], read(artifact, index=":"))[2]
    selected.info["stoms_structure_id"] = selected_id
    selection_path = tmp_path / "selected.extxyz"
    write(selection_path, selected, format="extxyz")
    selection = (
        SelectionArchive(ledger, campaign_label="test-campaign")
        .archive(selection_path, iteration=0)
        .aggregation
    )

    calcdir = tmp_path / "iteration-000" / "evaluator"
    job_directory = calcdir / "dft" / "results" / "calcdirs" / "0"
    job_directory.mkdir(parents=True)
    result = _vasp_result(
        job_directory / "dft_dft.extxyz", selected_id, selected, energy=-1.5
    )
    aggregate = calcdir / "dft" / "results" / "evaluated_configs.extxyz"
    aggregate.parent.mkdir(exist_ok=True)
    aggregate_frame = cast(Atoms, read(result))
    assert aggregate_frame.calc is not None
    aggregate_frame.info["REF_energy"] = aggregate_frame.calc.results["energy"]
    aggregate_frame.arrays["REF_forces"] = aggregate_frame.calc.results[
        "forces"
    ]
    aggregate_frame.calc = None
    write(aggregate, aggregate_frame, format="extxyz")

    class Parsed:
        properties = {"energy": -1.5, "forces": np.zeros((1, 3))}
        units = {"energy": "eV", "forces": "eV/Angstrom"}
        vasp_version = pymatgen_version = run_type = None
        explicit_incar: dict[str, object] = {}
        effective_incar: dict[str, object] = {}
        actual_kpoints = actual_kpoint_weights = energy_components = ()
        electronic_converged = ionic_converged = converged = True
        ionic_steps = 1
        file_hashes: dict[str, str] = {}
        source_files = warnings = ()

        def to_method_spec(self, *, method_identifier):
            from stoms.atomsledger import MethodSpec

            return MethodSpec(
                method_identifier=method_identifier, family="DFT", name="VASP"
            )

    monkeypatch.setattr(
        "mlip_rft.stoms_archive.parse_vasp", lambda _: Parsed()
    )

    class Evaluator:
        updated = False
        outputs = 0

        def update(self, *_: object, **__: object) -> None:
            self.updated = True

        def get_evaluated_configs(self) -> Path:
            self.outputs += 1
            return aggregate

    evaluator = Evaluator()
    actor = VaspArchivingActor(
        evaluator,
        VaspArchive(
            ledger, campaign_label="test-campaign", method_identifier="vasp"
        ),
        selection,
    )
    actor.update(calcdir, selection_path)
    assert evaluator.updated
    assert actor.last_result is None

    assert actor.get_output() == aggregate
    assert evaluator.outputs == 1
    assert actor.last_result is not None
    assert actor.last_result.training_data is not None
    assert actor.get_output() == aggregate
    assert evaluator.outputs == 1


def test_cumulative_training_output_does_not_readd_cumulative_outputs(
    tmp_path: Path,
):
    def frame(index: int) -> Atoms:
        return Atoms("H", positions=[[float(index), 0.0, 0.0]])

    output_directory = tmp_path / "evaluator_output"
    output_directory.mkdir()
    write(
        output_directory / "evaluator_it0_0.extxyz",
        [frame(0)],
        format="extxyz",
    )
    write(
        output_directory / "evaluator_it1_0.extxyz",
        [frame(0), frame(1)],
        format="extxyz",
    )
    calcdir = tmp_path / "2"
    calcdir.mkdir()
    current_output = calcdir / "evaluated.extxyz"
    write(current_output, [frame(2)], format="extxyz")

    actor = VaspArchivingActor(
        object(),
        VaspArchive(
            AtomsLedger.open(tmp_path / "ledger.sqlite"),
            campaign_label="test-campaign",
            method_identifier="vasp",
            training_data_iterations=[0, 1, 2],
        ),
        lambda _: None,  # type: ignore[arg-type]
    )
    actor._calcdir = calcdir
    actor._output = current_output

    assert len(read(actor._cumulative_training_output(), index=":")) == 3


def _training_snapshot(tmp_path: Path):
    ledger = AtomsLedger.open(tmp_path / "training.sqlite")
    atoms = Atoms("H", positions=[[0.0, 0.0, 0.0]])
    from stoms.atomsledger import (
        AggregationMemberInput,
        MethodSpec,
        Provenance,
        StructureSourceSpec,
    )

    structure_id = ledger.add_structure(
        atoms,
        StructureSourceSpec(kind="test", name="test", tool="pytest"),
        Provenance(created_by="test", purpose="test"),
    )
    assert isinstance(structure_id, str)
    evaluation_id = ledger.add_evaluation(
        structure_id,
        method=MethodSpec(
            method_identifier="vasp-test", family="DFT", name="VASP"
        ),
        properties={"energy": -2.0, "forces": np.array([[0.1, 0.2, 0.3]])},
        units={"energy": "eV", "forces": "eV/Angstrom"},
        provenance=Provenance(created_by="test", purpose="test"),
    )
    aggregation = ledger.create_aggregation(
        name="campaign/iteration-000/training-data",
        external_key="training-test",
        members=[AggregationMemberInput(structure_id, evaluation_id)],
    )
    return ledger, aggregation, structure_id


def test_training_verifier_checks_ordered_ids_values_and_preserves_artifact(
    tmp_path: Path,
):
    ledger, training, structure_id = _training_snapshot(tmp_path)
    artifact = tmp_path / "evaluator.extxyz"
    frame = Atoms("H", positions=[[0.0, 0.0, 0.0]])
    frame.info.update({"stoms_structure_id": structure_id, "REF_energy": -2.0})
    frame.arrays["REF_forces"] = np.array([[0.1, 0.2, 0.3]])
    write(artifact, frame, format="extxyz")
    before = artifact.read_bytes()
    TrainingInputVerifier(ledger, training).verify(artifact)
    assert artifact.read_bytes() == before

    class Trainer:
        called = False

        def update(self, calcdir, actor_input, **kwargs):
            self.called = True

        def get_output(self):
            return artifact

    trainer = Trainer()
    TrainingVerificationActor(
        trainer, TrainingInputVerifier(ledger, training)
    ).update(tmp_path, artifact)
    assert trainer.called


def test_training_verifier_reports_mismatch_and_blocks_trainer(tmp_path: Path):
    ledger, training, structure_id = _training_snapshot(tmp_path)
    artifact = tmp_path / "bad.extxyz"
    frame = Atoms("H", positions=[[0.0, 0.0, 0.0]])
    frame.info.update({"stoms_structure_id": structure_id, "REF_energy": -1.0})
    frame.arrays["REF_forces"] = np.array([[0.1, 0.2, 0.3]])
    write(artifact, frame, format="extxyz")

    class Trainer:
        called = False

        def update(self, calcdir, actor_input, **kwargs):
            self.called = True

    trainer = Trainer()
    with pytest.raises(TrainingInputMismatchError, match=structure_id):
        TrainingVerificationActor(
            trainer, TrainingInputVerifier(ledger, training)
        ).update(tmp_path, artifact)
    assert not trainer.called


def _split_iteration(
    ledger: AtomsLedger,
    tmp_path: Path,
    iteration: int,
    *,
    per_formula: int = 3,
) -> Path:
    """Add new H and He structures and a cumulative training-data snapshot."""
    prior: list[AggregationMemberInput] = []
    frames: list[Atoms] = []
    if iteration > 0:
        frames = list(
            read(tmp_path / f"training-{iteration - 1}.extxyz", index=":")
        )
        previous = ledger.get_aggregation_by_external_key(
            f"campaign:split:iteration:{iteration - 1:03d}:"
            "aggregation:training-data"
        )
        prior = [
            AggregationMemberInput(member.structure_id, member.evaluation_id)
            for member in previous.members
        ]
    new: list[AggregationMemberInput] = []
    for symbol in ("H", "He"):
        for index in range(per_formula):
            offset = 0.1 * (iteration * per_formula + index)
            atoms = Atoms(symbol, positions=[[offset, 0.0, 0.0]])
            structure_id = ledger.add_structure(
                atoms,
                StructureSourceSpec(kind="test", name="test", tool="pytest"),
                Provenance(created_by="test", purpose="test"),
            )
            assert isinstance(structure_id, str)
            evaluation_id = ledger.add_evaluation(
                structure_id,
                method=MethodSpec(
                    method_identifier="vasp-test", family="DFT", name="VASP"
                ),
                properties={"energy": -offset, "forces": np.zeros((1, 3))},
                units={"energy": "eV", "forces": "eV/Angstrom"},
                provenance=Provenance(created_by="test", purpose="test"),
            )
            new.append(AggregationMemberInput(structure_id, evaluation_id))
            atoms.info["stoms_structure_id"] = structure_id
            frames.append(atoms)
    members = prior + new
    ledger.create_aggregation(
        name=f"split/iteration-{iteration:03d}/training-data",
        external_key=(
            f"campaign:split:iteration:{iteration:03d}:aggregation:training-data"
        ),
        members=members,
    )
    artifact = tmp_path / f"training-{iteration}.extxyz"
    write(artifact, frames, format="extxyz")
    return artifact


def _splitter(
    ledger: AtomsLedger, iteration: int, *, per_stoichiometry: int = 1
) -> ValidationSplitter:
    return ValidationSplitter(
        ledger,
        campaign_label="split",
        iteration=iteration,
        per_stoichiometry=per_stoichiometry,
        seed=7,
    )


def _split_ids(ledger: AtomsLedger, iteration: int, kind: str) -> list[str]:
    aggregation = ledger.get_aggregation_by_external_key(
        f"campaign:split:iteration:{iteration:03d}:aggregation:{kind}"
    )
    return [member.structure_id for member in aggregation.members]


def _frame_ids(path: Path) -> list[str]:
    return [
        frame.info["stoms_structure_id"] for frame in read(path, index=":")
    ]


def test_validation_splitter_takes_per_stoichiometry_count(tmp_path: Path):
    ledger = AtomsLedger.open(tmp_path / "split.sqlite")
    artifact = _split_iteration(ledger, tmp_path, 0)

    training, validation = _splitter(ledger, 0).split(artifact, tmp_path / "0")

    validation_ids = _split_ids(ledger, 0, "validation-split")
    training_ids = _split_ids(ledger, 0, "training-split")
    assert len(validation_ids) == 2
    assert sorted(
        frame.get_chemical_formula() for frame in read(validation, index=":")
    ) == ["H", "He"]
    assert len(training_ids) == 4
    assert set(training_ids).isdisjoint(validation_ids)
    assert _frame_ids(training) == training_ids
    assert _frame_ids(validation) == validation_ids
    metadata = ledger.get_aggregation_by_external_key(
        "campaign:split:iteration:000:aggregation:validation-split"
    ).metadata
    assert metadata["seed"] == 7
    assert metadata["per_stoichiometry"] == 1


def test_validation_splitter_keeps_earlier_assignments(tmp_path: Path):
    ledger = AtomsLedger.open(tmp_path / "split.sqlite")
    _splitter(ledger, 0).split(
        _split_iteration(ledger, tmp_path, 0), tmp_path / "0"
    )
    first_validation = _split_ids(ledger, 0, "validation-split")
    first_training = _split_ids(ledger, 0, "training-split")

    _splitter(ledger, 1).split(
        _split_iteration(ledger, tmp_path, 1), tmp_path / "1"
    )

    validation = _split_ids(ledger, 1, "validation-split")
    training = _split_ids(ledger, 1, "training-split")
    assert validation[:2] == first_validation
    assert len(validation) == 4
    assert set(first_training) <= set(training)
    assert set(training).isdisjoint(validation)
    assert set(training) | set(validation) == set(
        _split_ids(ledger, 1, "training-data")
    )


def test_validation_splitter_is_idempotent(tmp_path: Path):
    ledger = AtomsLedger.open(tmp_path / "split.sqlite")
    artifact = _split_iteration(ledger, tmp_path, 0)

    _splitter(ledger, 0).split(artifact, tmp_path / "0")
    first = _split_ids(ledger, 0, "validation-split")
    count = len(ledger.list_aggregations())
    _splitter(ledger, 0).split(artifact, tmp_path / "0")

    assert _split_ids(ledger, 0, "validation-split") == first
    assert len(ledger.list_aggregations()) == count


def test_validation_splitter_rejects_too_few_new_structures(tmp_path: Path):
    ledger = AtomsLedger.open(tmp_path / "split.sqlite")
    artifact = _split_iteration(ledger, tmp_path, 0, per_formula=2)

    with pytest.raises(ValueError, match="validation needs 3"):
        _splitter(ledger, 0, per_stoichiometry=3).split(
            artifact, tmp_path / "0"
        )
    assert not (tmp_path / "0").exists()


def test_validation_splitter_rejects_continuing_an_unsplit_campaign(
    tmp_path: Path,
):
    ledger = AtomsLedger.open(tmp_path / "split.sqlite")
    _split_iteration(ledger, tmp_path, 0)
    artifact = _split_iteration(ledger, tmp_path, 1)

    with pytest.raises(ValueError, match="without a validation split"):
        _splitter(ledger, 1).split(artifact, tmp_path / "1")


def test_training_verification_passes_split_inputs_to_trainer(
    tmp_path: Path,
):
    ledger = AtomsLedger.open(tmp_path / "split.sqlite")
    artifact = _split_iteration(ledger, tmp_path, 0)

    class Verifier:
        def verify(self, artifact: object) -> None:
            self.artifact = artifact

    class Trainer:
        def update(self, calcdir, actor_input, **kwargs) -> None:
            self.actor_input = actor_input
            self.kwargs = kwargs

    trainer = Trainer()
    actor = TrainingVerificationActor(
        trainer,
        cast(TrainingInputVerifier, Verifier()),
        lambda calcdir: _splitter(ledger, int(calcdir.name)),
    )

    actor.update(tmp_path / "0", artifact)

    assert trainer.actor_input == tmp_path / "0" / "training_split.extxyz"
    assert trainer.kwargs == {
        "validation_input": tmp_path / "0" / "validation_split.extxyz"
    }
