"""STOMS sidecar archival for sampling and selection stage artifacts."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms
from ase.geometry import find_mic
from ase.io import read, write
from stoms.atomsledger import (
    Aggregation,
    AggregationMemberInput,
    AggregationNotFoundError,
    AtomsLedger,
    EvaluationQuery,
    MethodSpec,
    Provenance,
    StructureQuery,
    StructureSourceSpec,
)
from stoms.parsers.vasp import parse_vasp

ROLES = ("founder", "winner", "relaxed_winner")


@dataclass(frozen=True)
class SamplingArchiveResult:
    """IDs produced while archiving one sampling stage."""

    structure_ids: Mapping[tuple[str, str], str]
    evaluation_ids: Mapping[tuple[str, str], str]
    aggregations: Mapping[str, Aggregation]


@dataclass(frozen=True)
class SelectionArchiveResult:
    """The frozen selection aggregation and its ordered members."""

    aggregation: Aggregation
    structure_ids: tuple[str, ...]


@dataclass(frozen=True)
class VaspJobResult:
    """The two artifacts returned for one remote VASP job."""

    calculation_directory: Path
    result_artifact: Path
    structure_id: str | None = None
    remote_job_id: str | None = None
    failure: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class VaspArchiveResult:
    """Results of one VASP ingestion attempt."""

    evaluation_ids: Mapping[str, str]
    selection: Aggregation
    training_data: Aggregation | None
    results: Aggregation | None
    failed_structure_ids: tuple[str, ...]


class TrainingInputMismatchError(ValueError):
    """Raised when the trainer artifact differs from its STOMS snapshot."""


def _iteration_label(iteration: int | str) -> str:
    if isinstance(iteration, int):
        if iteration < 0:
            raise ValueError("iteration must not be negative")
        return f"{iteration:03d}"
    if not iteration:
        raise ValueError("iteration must not be empty")
    return iteration


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def clean_atoms(atoms: Atoms) -> Atoms:
    """Strip evaluation results and remote_handler bookkeeping from a frame."""
    cleaned = atoms.copy()
    cleaned.calc = None
    cleaned.info.pop("stoms_structure_id", None)
    cleaned.info.pop("file_index", None)
    cleaned.info.pop("iteration_index", None)
    cleaned.info.pop("REF_energy", None)
    cleaned.arrays.pop("REF_forces", None)
    return cleaned


def _read_frames(path: Path) -> list[Atoms]:
    frames = read(path, index=":")
    return frames if isinstance(frames, list) else [frames]


def _single_frame(path: Path, description: str) -> Atoms:
    frames = _read_frames(path)
    if len(frames) != 1:
        raise ValueError(f"{description} must contain exactly one frame")
    return frames[0]


def _frame_energy_and_forces(frame: Atoms) -> tuple[float, np.ndarray]:
    results = frame.calc.results if frame.calc is not None else {}
    energy = results.get("energy", frame.info.get("REF_energy"))
    forces = results.get("forces", frame.arrays.get("REF_forces"))
    if energy is None or forces is None:
        raise ValueError(
            "VASP result extxyz is missing stored calculator or REF energy and forces"
        )
    return float(energy), np.asarray(forces)


def _load_vasp_final_structure(directory: Path) -> Atoms | None:
    """Load the final VASP structure when the parser input is available."""
    if not (directory / "vasprun.xml").is_file():
        return None
    from pymatgen.io.ase import AseAtomsAdaptor
    from pymatgen.io.vasp import Vasprun

    vasprun = Vasprun(
        directory / "vasprun.xml",
        parse_dos=False,
        parse_eigen=False,
        parse_projected_eigen=False,
        parse_potcar_file=False,
    )
    return AseAtomsAdaptor.get_atoms(vasprun.final_structure)


def _reorder_parser_forces(
    frame: Atoms,
    parser_structure: Atoms,
    parser_forces: np.ndarray,
) -> np.ndarray:
    """Put parser forces into the transported frame's atom order."""
    if len(frame) != len(parser_structure):
        raise ValueError("VASP result structures have different atom counts")
    if set(frame.numbers) != set(parser_structure.numbers):
        raise ValueError("VASP result structures have different elements")

    displacement = (
        parser_structure.positions[:, None, :] - frame.positions[None, :, :]
    )
    _, distances = find_mic(
        displacement.reshape(-1, 3), cell=frame.cell, pbc=frame.pbc
    )
    distances = distances.reshape(len(parser_structure), len(frame))
    parser_indices_for_frame = np.empty(len(frame), dtype=int)

    for atomic_number in sorted(set(frame.numbers)):
        frame_indices = np.flatnonzero(frame.numbers == atomic_number)
        parser_indices = np.flatnonzero(
            parser_structure.numbers == atomic_number
        )
        available = set(int(index) for index in parser_indices)
        for frame_index in frame_indices:
            parser_index = min(
                available,
                key=lambda index: distances[index, frame_index],
            )
            parser_indices_for_frame[frame_index] = parser_index
            available.remove(parser_index)

    maximum_distance = float(
        np.max(
            distances[
                parser_indices_for_frame,
                np.arange(len(frame)),
            ]
        )
    )
    if maximum_distance > 1e-5:
        raise ValueError(
            "Could not match VASP parser structure to result artifact; "
            f"maximum atom distance is {maximum_distance:.3e} Angstrom"
        )
    return np.asarray(parser_forces)[parser_indices_for_frame]


def _validate_result_agreement(
    frame: Atoms,
    properties: Mapping[str, Any],
    *,
    parser_structure: Atoms | None = None,
) -> None:
    """Require the transported result frame to agree with parsed VASP output."""
    energy, forces = _frame_energy_and_forces(frame)
    parsed_energy = properties.get("energy")
    parsed_forces = properties.get("forces")
    if parsed_energy is None or parsed_forces is None:
        raise ValueError("Parsed VASP result is missing energy or forces")
    if not np.isclose(energy, parsed_energy, rtol=0.0, atol=1e-8):
        raise ValueError(
            "VASP result extxyz energy disagrees with parsed VASP output"
        )
    if parser_structure is not None:
        parsed_forces = _reorder_parser_forces(
            frame,
            parser_structure,
            np.asarray(parsed_forces),
        )
    if not np.allclose(forces, parsed_forces, rtol=0.0, atol=1e-8):
        raise ValueError(
            "VASP result extxyz forces disagree with parsed VASP output"
        )


def _properties_in_frame_order(
    frame: Atoms,
    properties: Mapping[str, Any],
    parser_structure: Atoms | None,
) -> dict[str, Any]:
    """Copy parsed properties, putting forces into result-frame atom order."""
    normalized = dict(properties)
    if parser_structure is not None and "forces" in normalized:
        normalized["forces"] = _reorder_parser_forces(
            frame, parser_structure, np.asarray(normalized["forces"])
        )
    return normalized


def _validate_matching_frames(
    directory_frame: Atoms, aggregate_frame: Atoms
) -> None:
    """Check that per-job and aggregate evaluator artifacts describe one result."""
    if directory_frame.info.get(
        "stoms_structure_id"
    ) != aggregate_frame.info.get("stoms_structure_id"):
        raise ValueError(
            "VASP result artifacts disagree on stoms_structure_id"
        )
    if not np.array_equal(
        directory_frame.numbers, aggregate_frame.numbers
    ) or not np.allclose(
        directory_frame.positions,
        aggregate_frame.positions,
        rtol=0.0,
        atol=1e-8,
    ):
        raise ValueError(
            "VASP result artifacts disagree on structure geometry"
        )
    directory_energy, directory_forces = _frame_energy_and_forces(
        directory_frame
    )
    aggregate_energy, aggregate_forces = _frame_energy_and_forces(
        aggregate_frame
    )
    if not np.isclose(directory_energy, aggregate_energy, rtol=0.0, atol=1e-8):
        raise ValueError("VASP result artifacts disagree on energy")
    if not np.allclose(
        directory_forces, aggregate_forces, rtol=0.0, atol=1e-8
    ):
        raise ValueError("VASP result artifacts disagree on forces")


def _training_frames(artifact: Path | Sequence[Path]) -> list[Atoms]:
    paths = [artifact] if isinstance(artifact, (str, Path)) else artifact
    frames: list[Atoms] = []
    for path in paths:
        frames.extend(_read_frames(Path(path)))
    return frames


def _required_metadata(frame: Atoms, key: str) -> Any:
    try:
        return frame.info[key]
    except KeyError as exc:
        raise ValueError(
            f"Sampling frame is missing {key!r} metadata."
        ) from exc


def _json_value(value: Any) -> Any:
    return value.item() if isinstance(value, np.generic) else value


def _json_compatible(value: Any) -> Any:
    value = _json_value(value)
    if isinstance(value, Mapping):
        return {
            str(key): _json_compatible(item) for key, item in value.items()
        }
    if isinstance(value, (tuple, list)):
        return [_json_compatible(item) for item in value]
    return value


def _archive_properties(
    frame: Atoms,
    required: tuple[str, ...],
) -> dict[str, Any] | None:
    has_energy = "REF_energy" in frame.info
    has_forces = "REF_forces" in frame.arrays
    if not has_energy and not has_forces:
        if required:
            return None
        return {}
    properties: dict[str, Any] = {}
    if has_energy:
        properties["energy"] = float(frame.info["REF_energy"])
    if has_forces:
        properties["forces"] = np.asarray(frame.arrays["REF_forces"]).copy()
    missing = set(required) - set(properties)
    if missing:
        raise ValueError(
            "MACE evaluation is missing required properties: "
            + ", ".join(sorted(missing))
        )
    return properties


def _same_members(
    left: Aggregation, members: Sequence[AggregationMemberInput]
) -> bool:
    return tuple(
        (member.structure_id, member.evaluation_id) for member in left.members
    ) == tuple(
        (member.structure_id, member.evaluation_id) for member in members
    )


def _finite(value: Any, label: str) -> None:
    array = np.asarray(value)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"VASP {label} contains non-finite values.")


def _parser_metadata(parsed: Any) -> dict[str, Any]:
    return {
        "vasp_version": parsed.vasp_version,
        "pymatgen_version": parsed.pymatgen_version,
        "run_type": parsed.run_type,
        "explicit_incar": _json_compatible(parsed.explicit_incar),
        "effective_incar": _json_compatible(parsed.effective_incar),
        "actual_kpoints": _json_compatible(parsed.actual_kpoints),
        "actual_kpoint_weights": _json_compatible(
            parsed.actual_kpoint_weights
        ),
        "energy_components": _json_compatible(parsed.energy_components),
        "electronic_converged": parsed.electronic_converged,
        "ionic_converged": parsed.ionic_converged,
        "converged": parsed.converged,
        "ionic_steps": parsed.ionic_steps,
        "file_hashes": dict(parsed.file_hashes),
        "source_files": _json_compatible(parsed.source_files),
        "warnings": _json_compatible(parsed.warnings),
    }


def _get_or_create_aggregation(
    ledger: AtomsLedger,
    *,
    name: str,
    external_key: str,
    members: Sequence[AggregationMemberInput],
    metadata: Mapping[str, Any],
    supersedes_id: str | None = None,
) -> Aggregation:
    try:
        existing = ledger.get_aggregation_by_external_key(external_key)
    except AggregationNotFoundError:
        return ledger.create_aggregation(
            name=name,
            members=members,
            metadata=metadata,
            external_key=external_key,
            supersedes_id=supersedes_id,
        )
    if not _same_members(existing, members):
        raise ValueError(
            f"Aggregation external key has conflicting membership: {external_key}"
        )
    return existing


class SamplingArchive:
    """Archive sampled role/run frames without replacing their artifact paths."""

    def __init__(
        self,
        ledger: AtomsLedger,
        *,
        campaign_label: str,
        model_path: Path,
        foundation_model_path: Path,
        mace_method_identifier_base: str = "mace",
        required_mace_properties: Sequence[str] = ("energy", "forces"),
        allow_equivalent_atoms: bool = True,
    ) -> None:
        self.ledger = ledger
        self.campaign_label = campaign_label
        self.model_path = Path(model_path).resolve()
        self.foundation_sha256 = _sha256(Path(foundation_model_path))
        self.mace_method_identifier_base = mace_method_identifier_base
        self.required_mace_properties = tuple(required_mace_properties)
        self.allow_equivalent_atoms = allow_equivalent_atoms
        self.last_result: SamplingArchiveResult | None = None

    def _method(self, iteration: str) -> MethodSpec:
        model_sha256 = _sha256(self.model_path)
        if model_sha256 == self.foundation_sha256:
            model_generation = "foundation"
            identifier = f"{self.mace_method_identifier_base}-foundation"
        else:
            # Sampling in iteration n uses the model trained in iteration n-1.
            training_iteration = int(iteration) - 1
            if training_iteration < 0:
                raise ValueError(
                    "Iteration 0 sampling must use the foundation model."
                )
            model_generation = "rft"
            identifier = (
                f"{self.mace_method_identifier_base}-rft-{self.campaign_label}"
                f"-iteration-{training_iteration:03d}"
            )
        return MethodSpec(
            method_identifier=identifier,
            family="MLIP",
            name="MACE",
            code="MACE",
            parameters={
                "model_sha256": model_sha256,
                "model_generation": model_generation,
            },
        )

    def archive(
        self,
        artifacts: Sequence[Path],
        *,
        iteration: int | str,
    ) -> SamplingArchiveResult:
        iteration_id = _iteration_label(iteration)
        structure_ids: dict[tuple[str, str], str] = {}
        evaluation_ids: dict[tuple[str, str], str] = {}
        frames_by_key: dict[tuple[str, str], Atoms] = {}
        for artifact in artifacts:
            for frame in _read_frames(Path(artifact)):
                run_id = str(_required_metadata(frame, "cmaes_run_id"))
                role = str(_required_metadata(frame, "cmaes_role"))
                if role not in ROLES:
                    raise ValueError(f"Unknown CMA-ES sampling role: {role}")
                key = (run_id, role)
                if key in frames_by_key:
                    raise ValueError(
                        f"Duplicate sampled role/run frame: {key}"
                    )
                frames_by_key[key] = frame

        ordered_keys = list(frames_by_key)
        method = self._method(iteration_id)
        for run_id, role in ordered_keys:
            frame = frames_by_key[(run_id, role)]
            tags = (
                f"campaign:{self.campaign_label}",
                f"iteration:{iteration_id}",
                "stage:sampling",
                f"role:{role}",
                f"run:{run_id}",
            )
            parameters = {
                key: _json_value(frame.info[key])
                for key in (
                    "cmaes_step_size",
                    "cmaes_pop_size",
                    "cmaes_generations",
                    "cmaes_founder_seed",
                    "cmaes_evolve_seed",
                )
                if key in frame.info
            }
            source = StructureSourceSpec(
                kind="sampling",
                name="CMA-ES-run",
                tool="clinamen2",
                parameters=parameters,
                model_identifier=method.method_identifier,
            )
            provenance = Provenance(
                created_by="remote-handler",
                purpose="active-learning structure sampling",
                tags=tags,
                metadata={"cmaes_run_id": run_id, "role": role},
            )
            existing = list(
                self.ledger.find_structures(StructureQuery(tags_all=tags))
            )
            if existing:
                structure_id = existing[0].id
            else:
                result = self.ledger.add_structure(
                    clean_atoms(frame),
                    source,
                    provenance,
                    allow_equivalent_atoms=self.allow_equivalent_atoms,
                )
                if not isinstance(result, str):
                    raise ValueError(
                        f"Could not resolve sampled structure: {key}"
                    )
                structure_id = result
            structure_ids[(run_id, role)] = structure_id
            frame.info["stoms_structure_id"] = structure_id
            properties = _archive_properties(
                frame, self.required_mace_properties
            )
            if properties:
                evaluation_tags = (
                    f"campaign:{self.campaign_label}",
                    f"iteration:{iteration_id}",
                    "stage:mace-evaluation",
                    f"run:{run_id}",
                    f"role:{role}",
                )
                existing_evaluations = list(
                    self.ledger.find_evaluations(
                        EvaluationQuery(
                            structure_ids=(structure_id,),
                            method_identifiers=(method.method_identifier,),
                            tags_all=evaluation_tags,
                        )
                    )
                )
                if existing_evaluations:
                    evaluation_id = existing_evaluations[0].id
                else:
                    evaluation_id = self.ledger.add_evaluation(
                        structure_id,
                        method=method,
                        properties=properties,
                        provenance=Provenance(
                            created_by="remote-handler",
                            purpose="MACE sampling evaluation",
                            tags=evaluation_tags,
                            metadata={"model_path": str(self.model_path)},
                        ),
                    )
                evaluation_ids[(run_id, role)] = evaluation_id

        # Rewrite the same actor paths only to add transport IDs; the path contract is unchanged.
        for artifact in artifacts:
            frames = _read_frames(Path(artifact))
            for frame in frames:
                key = (
                    str(_required_metadata(frame, "cmaes_run_id")),
                    str(_required_metadata(frame, "cmaes_role")),
                )
                frame.info["stoms_structure_id"] = structure_ids[key]
            write(artifact, frames, format="extxyz")

        aggregations: dict[str, Aggregation] = {}
        ordered_run_ids = list(
            dict.fromkeys(run_id for run_id, _ in ordered_keys)
        )
        for role in ROLES:
            members = [
                AggregationMemberInput(structure_ids[(run_id, role)])
                for run_id in ordered_run_ids
                if (run_id, role) in structure_ids
            ]
            if not members:
                continue
            kind = {
                "founder": "sampled-founders",
                "winner": "sampled-winners",
                "relaxed_winner": "sampled-relaxed-winners",
            }[role]
            external_key = (
                f"campaign:{self.campaign_label}:iteration:{iteration_id}:"
                f"aggregation:{kind}"
            )
            aggregations[role] = _get_or_create_aggregation(
                self.ledger,
                name=f"{self.campaign_label}/iteration-{iteration_id}/{kind}",
                external_key=external_key,
                members=members,
                metadata={
                    "campaign": self.campaign_label,
                    "iteration": iteration_id,
                    "kind": kind,
                },
            )
        all_members = [
            AggregationMemberInput(structure_ids[key]) for key in ordered_keys
        ]
        aggregations["all"] = _get_or_create_aggregation(
            self.ledger,
            name=f"{self.campaign_label}/iteration-{iteration_id}/sampled-all",
            external_key=(
                f"campaign:{self.campaign_label}:iteration:{iteration_id}:"
                "aggregation:sampled-all"
            ),
            members=all_members,
            metadata={
                "campaign": self.campaign_label,
                "iteration": iteration_id,
                "kind": "sampled-all",
            },
        )
        self.last_result = SamplingArchiveResult(
            structure_ids=structure_ids,
            evaluation_ids=evaluation_ids,
            aggregations=aggregations,
        )
        return self.last_result


class SelectionArchive:
    """Freeze selector output while preserving its actor path and metadata."""

    def __init__(
        self,
        ledger: AtomsLedger,
        *,
        campaign_label: str,
        eligible_roles: Sequence[str] = ("relaxed_winner",),
    ) -> None:
        self.ledger = ledger
        self.campaign_label = campaign_label
        self.eligible_roles = tuple(eligible_roles)

    def archive(
        self,
        artifact: Path,
        *,
        iteration: int | str,
        selector_metadata: Mapping[str, Any] | None = None,
    ) -> SelectionArchiveResult:
        iteration_id = _iteration_label(iteration)
        frames = _read_frames(Path(artifact))
        structure_ids: list[str] = []
        for frame in frames:
            role = str(_required_metadata(frame, "cmaes_role"))
            if role not in self.eligible_roles:
                raise ValueError(f"Selector returned ineligible role: {role}")
            structure_id = _required_metadata(frame, "stoms_structure_id")
            if not isinstance(structure_id, str):
                raise ValueError(
                    "Selector frame has an invalid STOMS structure ID."
                )
            if not list(
                self.ledger.find_structures(
                    StructureQuery(
                        ids=(structure_id,),
                        tags_all=(
                            f"campaign:{self.campaign_label}",
                            f"iteration:{iteration_id}",
                            "stage:sampling",
                            f"role:{role}",
                        ),
                    )
                )
            ):
                raise ValueError(
                    f"Selector structure is not from sampling iteration: {structure_id}"
                )
            structure_ids.append(structure_id)
        if not structure_ids:
            raise ValueError(
                "Selector output must contain at least one frame."
            )
        metadata = {
            "campaign": self.campaign_label,
            "iteration": iteration_id,
            "kind": "vasp-selection",
            "eligible_roles": list(self.eligible_roles),
        }
        if selector_metadata:
            metadata.update(selector_metadata)
        members = [
            AggregationMemberInput(structure_id)
            for structure_id in structure_ids
        ]
        aggregation = _get_or_create_aggregation(
            self.ledger,
            name=f"{self.campaign_label}/iteration-{iteration_id}/vasp-selection",
            external_key=(
                f"campaign:{self.campaign_label}:iteration:{iteration_id}:"
                "aggregation:vasp-selection"
            ),
            members=members,
            metadata=metadata,
        )
        return SelectionArchiveResult(aggregation, tuple(structure_ids))


class VaspArchive:
    """Validate collected single-point results and archive their evaluations."""

    def __init__(
        self,
        ledger: AtomsLedger,
        *,
        campaign_label: str,
        method_identifier: str,
        required_properties: Sequence[str] = ("energy", "forces"),
        minimum_successful_count: int = 1,
        training_data_iterations: Sequence[int] | None = None,
        results_iterations: Sequence[int] = (),
    ) -> None:
        if minimum_successful_count < 1:
            raise ValueError("minimum_successful_count must be positive")
        self.ledger = ledger
        self.campaign_label = campaign_label
        self.method_identifier = method_identifier
        self.required_properties = tuple(required_properties)
        self.minimum_successful_count = minimum_successful_count
        self.training_data_iterations = (
            None
            if training_data_iterations is None
            else frozenset(training_data_iterations)
        )
        self.results_iterations = frozenset(results_iterations)
        self.cumulative_training_output = training_data_iterations is not None

    def archive(
        self,
        jobs: Sequence[VaspJobResult],
        *,
        selection: Aggregation,
        iteration: int | str,
        attempt: int = 1,
        prior_training: Aggregation | None = None,
    ) -> VaspArchiveResult:
        """Archive successful jobs, or raise without creating their records."""
        iteration_id = _iteration_label(iteration)
        selected_ids = tuple(
            member.structure_id for member in selection.members
        )
        if not selected_ids:
            raise ValueError(
                "VASP selection must contain at least one structure"
            )
        by_id: dict[str, VaspJobResult] = {}
        failed: dict[str, Mapping[str, Any]] = {}
        for job in jobs:
            if job.failure is not None:
                if job.structure_id is not None:
                    failed[job.structure_id] = dict(job.failure)
                continue
            frame = _single_frame(
                Path(job.result_artifact), "Each VASP job result artifact"
            )
            structure_id = frame.info.get("stoms_structure_id")
            if not isinstance(structure_id, str):
                raise ValueError("VASP result is missing stoms_structure_id")
            if structure_id in by_id:
                raise ValueError(f"Duplicate VASP result for {structure_id}")
            by_id[structure_id] = job
        # Parse and validate every successful result before writing any evaluation.
        # A later bad job must not leave a partially ingested batch behind.
        for structure_id in selected_ids:
            candidate = by_id.get(structure_id)
            if candidate is None:
                continue
            frame = _single_frame(
                Path(candidate.result_artifact),
                "Each VASP job result artifact",
            )
            self.ledger.validate_structure_content(
                structure_id, clean_atoms(frame)
            )
            parsed = parse_vasp(candidate.calculation_directory)
            parser_structure = _load_vasp_final_structure(
                candidate.calculation_directory
            )
            missing = set(self.required_properties) - set(parsed.properties)
            if missing:
                raise ValueError(
                    "VASP evaluation is missing required properties: "
                    + ", ".join(sorted(missing))
                )
            for name in self.required_properties:
                _finite(parsed.properties[name], name)
            properties = _properties_in_frame_order(
                frame, parsed.properties, parser_structure
            )
            _validate_result_agreement(
                frame,
                properties,
            )
        successful_ids = [
            structure_id
            for structure_id in selected_ids
            if structure_id in by_id
        ]
        if len(successful_ids) < self.minimum_successful_count:
            raise ValueError(
                f"Only {len(successful_ids)} VASP jobs succeeded; "
                f"minimum is {self.minimum_successful_count}"
            )
        evaluation_ids: dict[str, str] = {}
        successful: list[str] = []
        for structure_id in selected_ids:
            candidate = by_id.get(structure_id)
            if candidate is None:
                failed[structure_id] = {"reason": "missing-result"}
                continue
            frame = _single_frame(
                Path(candidate.result_artifact),
                "Each VASP job result artifact",
            )
            checked = clean_atoms(frame)
            self.ledger.validate_structure_content(structure_id, checked)
            parsed = parse_vasp(candidate.calculation_directory)
            parser_structure = _load_vasp_final_structure(
                candidate.calculation_directory
            )
            missing = set(self.required_properties) - set(parsed.properties)
            if missing:
                raise ValueError(
                    "VASP evaluation is missing required properties: "
                    + ", ".join(sorted(missing))
                )
            for name in self.required_properties:
                _finite(parsed.properties[name], name)
            properties = _properties_in_frame_order(
                frame, parsed.properties, parser_structure
            )
            _validate_result_agreement(
                frame,
                properties,
            )
            tags = (
                f"campaign:{self.campaign_label}",
                f"iteration:{iteration_id}",
                "stage:vasp-evaluation",
                f"structure:{structure_id}",
            )
            existing = list(
                self.ledger.find_evaluations(
                    EvaluationQuery(
                        structure_ids=(structure_id,),
                        method_identifiers=(self.method_identifier,),
                        tags_all=tags,
                    )
                )
            )
            if existing:
                evaluation_id = existing[0].id
            else:
                evaluation_id = self.ledger.add_evaluation(
                    structure_id,
                    method=parsed.to_method_spec(
                        method_identifier=self.method_identifier
                    ),
                    properties=properties,
                    units=parsed.units,
                    provenance=Provenance(
                        created_by="remote-handler",
                        purpose="remote single-point evaluation",
                        tags=tags,
                        metadata={
                            "remote_job_id": candidate.remote_job_id,
                            "attempt": attempt,
                            "parser": _parser_metadata(parsed),
                        },
                    ),
                )
            evaluation_ids[structure_id] = evaluation_id
            successful.append(structure_id)
        for job in jobs:
            if job.failure is None:
                continue
            if job.structure_id is not None:
                failed[job.structure_id] = dict(job.failure)
            frames = (
                _read_frames(Path(job.result_artifact))
                if Path(job.result_artifact).is_file()
                else []
            )
            if frames and isinstance(
                frames[0].info.get("stoms_structure_id"), str
            ):
                failed[str(frames[0].info["stoms_structure_id"])] = dict(
                    job.failure
                )
        revision = attempt if failed else 0
        selection_key = (
            f"campaign:{self.campaign_label}:iteration:{iteration_id}:"
            f"aggregation:vasp-selection{f':revision:{revision}' if revision else ''}"
        )
        members = [AggregationMemberInput(item) for item in successful]
        replacement = _get_or_create_aggregation(
            self.ledger,
            name=f"{self.campaign_label}/iteration-{iteration_id}/vasp-selection"
            + (f"-revision-{revision}" if revision else ""),
            external_key=selection_key,
            members=members,
            metadata={
                "campaign": self.campaign_label,
                "iteration": iteration_id,
                "kind": "vasp-selection",
                "failed_structure_ids": list(failed),
                "failure_metadata": failed,
                "supersedes_id": selection.id if failed else None,
            },
            supersedes_id=selection.id if failed else None,
        )
        iteration_number = int(iteration_id)
        training = None
        if len(successful) == len(selected_ids) and (
            self.training_data_iterations is None
            or iteration_number in self.training_data_iterations
        ):
            prior_members = (
                [
                    AggregationMemberInput(
                        member.structure_id, member.evaluation_id
                    )
                    for member in prior_training.members
                ]
                if prior_training
                else []
            )
            training_members = prior_members + [
                AggregationMemberInput(item, evaluation_ids[item])
                for item in successful
            ]
            training = _get_or_create_aggregation(
                self.ledger,
                name=f"{self.campaign_label}/iteration-{iteration_id}/training-data",
                external_key=(
                    f"campaign:{self.campaign_label}:iteration:{iteration_id}:"
                    "aggregation:training-data"
                ),
                members=training_members,
                metadata={
                    "campaign": self.campaign_label,
                    "iteration": iteration_id,
                },
            )
        results = None
        if iteration_number in self.results_iterations:
            if len(successful) != len(selected_ids):
                raise ValueError(
                    "Final results require successful VASP results for every selection."
                )
            results = _get_or_create_aggregation(
                self.ledger,
                name=f"{self.campaign_label}/iteration-{iteration_id}/results",
                external_key=(
                    f"campaign:{self.campaign_label}:iteration:{iteration_id}:"
                    "aggregation:results"
                ),
                members=[
                    AggregationMemberInput(item, evaluation_ids[item])
                    for item in successful
                ],
                metadata={
                    "campaign": self.campaign_label,
                    "iteration": iteration_id,
                    "kind": "results",
                },
            )
        return VaspArchiveResult(
            evaluation_ids, replacement, training, results, tuple(failed)
        )


class VaspArchivingActor:
    """Archive evaluator results collected in the pinned task directory layout."""

    def __init__(
        self,
        actor: object,
        archive: VaspArchive,
        selection: Aggregation | Callable[[int], Aggregation],
        *,
        iteration: int = 0,
        collected_results_directory: Path | None = None,
        allow_recovery: bool = True,
        prior_training: Callable[[int], Aggregation | None] | None = None,
    ) -> None:
        self.actor = actor
        self.archive = archive
        self.selection = selection
        self._next_iteration = iteration
        self.collected_results_directory = collected_results_directory
        self.allow_recovery = allow_recovery
        self.prior_training = prior_training
        self.last_result: VaspArchiveResult | None = None
        self._calcdir: Path | None = None
        self._output: Path | None = None

    def update(
        self, calcdir: Path, actor_input: Path | list[Path], **kwargs: object
    ) -> None:
        update = getattr(self.actor, "update", None)
        if not callable(update):
            raise TypeError("Wrapped evaluator does not expose update().")
        update(calcdir, actor_input, **kwargs)
        self._calcdir = Path(calcdir)
        self._output = None
        self.last_result = None

    def get_output(self) -> Path:
        if self._output is not None:
            return self._output
        getter = getattr(self.actor, "get_evaluated_configs", None)
        if not callable(getter):
            getter = getattr(self.actor, "get_output", None)
        if not callable(getter):
            raise TypeError(
                "Wrapped evaluator exposes no supported output getter."
            )
        output = getter()
        if not isinstance(output, (str, Path)):
            raise TypeError(
                "Wrapped evaluator must return one extxyz artifact."
            )
        self._output = Path(output)
        jobs = self._collected_jobs()
        selection = self._selection()
        if not self.allow_recovery:
            self._require_complete_results(jobs, selection)
        self._validate_aggregate_output(jobs, selection)
        self.last_result = self.archive.archive(
            jobs,
            selection=selection,
            iteration=self._next_iteration,
            prior_training=(
                self.prior_training(self._next_iteration)
                if self.prior_training
                else None
            ),
        )
        self._next_iteration += 1
        if self.last_result.training_data is None:
            if self.last_result.results is not None:
                return self._output
            raise RuntimeError(
                "VASP evaluation has failed jobs; training input was not created."
            )
        return (
            self._cumulative_training_output()
            if self.archive.cumulative_training_output
            else self._output
        )

    get_evaluated_configs = get_output

    def _cumulative_training_output(self) -> Path:
        assert self._calcdir is not None and self._output is not None
        prior_outputs = sorted(
            (self._calcdir.parent / "evaluator_output").glob(
                "evaluator_it*_0.extxyz"
            )
        )
        frames = [
            frame
            for path in prior_outputs[-1:]
            for frame in _read_frames(path)
        ] + _read_frames(self._output)
        output = self._calcdir / "training.extxyz"
        write(output, frames, format="extxyz")
        return output

    def _selection(self) -> Aggregation:
        return (
            self.selection(self._next_iteration)
            if callable(self.selection)
            else self.selection
        )

    def _collected_jobs(self) -> list[VaspJobResult]:
        root = self.collected_results_directory
        if root is None:
            if self._calcdir is None:
                raise RuntimeError(
                    "Evaluator output requested before update()."
                )
            root = self._calcdir / "dft" / "results"
        calcdirs = root / "calcdirs"
        if not calcdirs.is_dir():
            raise ValueError(
                f"Collected VASP calculation directories are missing: {calcdirs}"
            )
        jobs: list[VaspJobResult] = []
        for calculation_directory in sorted(calcdirs.iterdir()):
            if not calculation_directory.is_dir():
                continue
            result = calculation_directory / "dft_dft.extxyz"
            if result.is_file():
                jobs.append(VaspJobResult(calculation_directory, result))
                continue
            structure_id = self._input_structure_id(
                calculation_directory / "dft.extxyz"
            )
            jobs.append(
                VaspJobResult(
                    calculation_directory,
                    result,
                    structure_id=structure_id,
                    failure={"reason": "missing-result-artifact"},
                )
            )
        return jobs

    @staticmethod
    def _input_structure_id(path: Path) -> str | None:
        if not path.is_file():
            return None
        structure_id = _single_frame(path, "VASP job input").info.get(
            "stoms_structure_id"
        )
        return structure_id if isinstance(structure_id, str) else None

    def _validate_aggregate_output(
        self, jobs: Sequence[VaspJobResult], selection: Aggregation
    ) -> None:
        assert self._output is not None
        by_id = {
            _single_frame(
                job.result_artifact, "VASP job result artifact"
            ).info["stoms_structure_id"]: job
            for job in jobs
            if job.failure is None
        }
        selected_ids = {member.structure_id for member in selection.members}
        unexpected_ids = set(by_id) - selected_ids
        if unexpected_ids:
            raise ValueError(
                "Collected VASP results are not part of the archived selection: "
                + ", ".join(sorted(unexpected_ids))
            )
        frames = _read_frames(self._output)
        expected_ids = tuple(
            member.structure_id
            for member in selection.members
            if member.structure_id in by_id
        )
        actual_ids = tuple(
            frame.info.get("stoms_structure_id") for frame in frames
        )
        if actual_ids != expected_ids:
            raise ValueError(
                "Evaluator aggregate output does not match archived VASP selection order"
            )
        for frame in frames:
            structure_id = frame.info["stoms_structure_id"]
            _validate_matching_frames(
                _single_frame(
                    by_id[structure_id].result_artifact,
                    "VASP job result artifact",
                ),
                frame,
            )

    @staticmethod
    def _require_complete_results(
        jobs: Sequence[VaspJobResult], selection: Aggregation
    ) -> None:
        completed_ids = {
            _single_frame(
                job.result_artifact, "VASP job result artifact"
            ).info.get("stoms_structure_id")
            for job in jobs
            if job.failure is None
        }
        missing_ids = [
            member.structure_id
            for member in selection.members
            if member.structure_id not in completed_ids
        ]
        if missing_ids:
            raise RuntimeError(
                "VASP recovery is disabled and selected structures are missing results: "
                + ", ".join(missing_ids)
            )


class TrainingInputVerifier:
    """Verify remote-handler evaluator output against one frozen snapshot."""

    def __init__(
        self,
        ledger: AtomsLedger,
        training_data: Aggregation,
        *,
        energy_tolerance: float = 1e-8,
        forces_tolerance: float = 1e-8,
    ) -> None:
        if energy_tolerance < 0 or forces_tolerance < 0:
            raise ValueError("Training tolerances must not be negative")
        self.ledger = ledger
        self.training_data = training_data
        self.energy_tolerance = energy_tolerance
        self.forces_tolerance = forces_tolerance

    def verify(self, artifact: Path | Sequence[Path]) -> None:
        """Verify IDs and REF properties without rewriting the artifact."""
        frames = _training_frames(artifact)
        members = self.training_data.members
        if len(frames) != len(members):
            raise TrainingInputMismatchError(
                "Training artifact has "
                f"{len(frames)} frames; STOMS snapshot has {len(members)} members."
            )
        evaluation_ids = tuple(member.evaluation_id for member in members)
        if any(evaluation_id is None for evaluation_id in evaluation_ids):
            raise TrainingInputMismatchError(
                "Training snapshot contains a member without an evaluation."
            )
        evaluations = {
            evaluation.id: evaluation
            for evaluation in self.ledger.find_evaluations(
                EvaluationQuery(ids=tuple(evaluation_ids))  # type: ignore[arg-type]
            )
        }
        for index, (frame, member, evaluation_id) in enumerate(
            zip(frames, members, evaluation_ids, strict=True)
        ):
            structure_id = frame.info.get("stoms_structure_id")
            if structure_id != member.structure_id:
                raise TrainingInputMismatchError(
                    f"Training frame {index} has structure ID {structure_id!r}; "
                    f"expected {member.structure_id!r}."
                )
            if evaluation_id not in evaluations:
                raise TrainingInputMismatchError(
                    f"Structure {member.structure_id} references missing "
                    f"evaluation {evaluation_id}."
                )
            evaluation = evaluations[evaluation_id]
            expected_energy = evaluation.properties.get("energy")
            actual_energy = frame.info.get("REF_energy")
            if (
                expected_energy is None
                or actual_energy is None
                or not np.isclose(
                    actual_energy,
                    expected_energy,
                    rtol=0.0,
                    atol=self.energy_tolerance,
                )
            ):
                raise TrainingInputMismatchError(
                    f"Structure {member.structure_id} energy mismatch: "
                    f"artifact={actual_energy!r}, snapshot={expected_energy!r}."
                )
            expected_forces = evaluation.properties.get("forces")
            actual_forces = frame.arrays.get("REF_forces")
            if (
                expected_forces is None
                or actual_forces is None
                or not np.allclose(
                    actual_forces,
                    expected_forces,
                    rtol=0.0,
                    atol=self.forces_tolerance,
                )
            ):
                raise TrainingInputMismatchError(
                    f"Structure {member.structure_id} forces mismatch."
                )


def _iteration_aggregation_key(
    campaign_label: str, iteration: int, kind: str
) -> str:
    return (
        f"campaign:{campaign_label}:iteration:{iteration:03d}:"
        f"aggregation:{kind}"
    )


class ValidationSplitter:
    """Split one iteration's cumulative training data into fit and validation.

    Each iteration moves ``per_stoichiometry`` of its new structures per
    chemical formula into validation. Earlier assignments are carried over
    unchanged, so a structure never switches between the two sets.
    """

    def __init__(
        self,
        ledger: AtomsLedger,
        *,
        campaign_label: str,
        iteration: int,
        per_stoichiometry: int,
        seed: int,
    ) -> None:
        if per_stoichiometry < 1:
            raise ValueError("per_stoichiometry must be positive")
        self.ledger = ledger
        self.campaign_label = campaign_label
        self.iteration = iteration
        self.per_stoichiometry = per_stoichiometry
        self.seed = seed

    def _aggregation(self, iteration: int, kind: str) -> Aggregation | None:
        if iteration < 0:
            return None
        try:
            return self.ledger.get_aggregation_by_external_key(
                _iteration_aggregation_key(
                    self.campaign_label, iteration, kind
                )
            )
        except AggregationNotFoundError:
            return None

    def split(
        self, artifact: Path | Sequence[Path], directory: Path
    ) -> tuple[Path, Path]:
        """Record the split in the ledger and write both ExtXYZ inputs."""
        frames = {
            frame.info["stoms_structure_id"]: frame
            for frame in _training_frames(artifact)
        }
        current = self._aggregation(self.iteration, "training-data")
        if current is None:
            raise ValueError(
                f"Iteration {self.iteration} has no training data to split."
            )
        prior_data = self._aggregation(self.iteration - 1, "training-data")
        prior_validation = self._aggregation(
            self.iteration - 1, "validation-split"
        )
        if prior_data is not None and prior_validation is None:
            raise ValueError(
                f"Iteration {self.iteration - 1} trained without a validation "
                "split; it cannot be continued with one."
            )
        prior_ids = (
            {member.structure_id for member in prior_data.members}
            if prior_data
            else set()
        )
        new_members = [
            member
            for member in current.members
            if member.structure_id not in prior_ids
        ]
        groups: dict[str, list[Any]] = {}
        for member in new_members:
            formula = frames[member.structure_id].get_chemical_formula()
            groups.setdefault(formula, []).append(member)

        rng = np.random.default_rng([self.seed, self.iteration])
        chosen: set[str] = set()
        for formula in sorted(groups):
            members = groups[formula]
            if len(members) < self.per_stoichiometry:
                raise ValueError(
                    f"Iteration {self.iteration} has {len(members)} new "
                    f"{formula} structures; validation needs "
                    f"{self.per_stoichiometry}."
                )
            picks = rng.choice(
                len(members), size=self.per_stoichiometry, replace=False
            )
            chosen.update(members[index].structure_id for index in picks)

        validation = (
            list(prior_validation.members) if prior_validation else []
        ) + [member for member in new_members if member.structure_id in chosen]
        validation_ids = {member.structure_id for member in validation}
        training = [
            member
            for member in current.members
            if member.structure_id not in validation_ids
        ]
        metadata = {
            "campaign": self.campaign_label,
            "iteration": _iteration_label(self.iteration),
            "seed": self.seed,
            "per_stoichiometry": self.per_stoichiometry,
        }
        paths = []
        for kind, members in (
            ("training-split", training),
            ("validation-split", validation),
        ):
            _get_or_create_aggregation(
                self.ledger,
                name=(
                    f"{self.campaign_label}/iteration-"
                    f"{_iteration_label(self.iteration)}/{kind}"
                ),
                external_key=_iteration_aggregation_key(
                    self.campaign_label, self.iteration, kind
                ),
                members=[
                    AggregationMemberInput(
                        member.structure_id, member.evaluation_id
                    )
                    for member in members
                ],
                metadata=metadata | {"kind": kind},
            )
            path = Path(directory) / f"{kind.replace('-', '_')}.extxyz"
            path.parent.mkdir(parents=True, exist_ok=True)
            write(
                path,
                [frames[member.structure_id] for member in members],
                format="extxyz",
            )
            paths.append(path)
        return paths[0], paths[1]


class TrainingVerificationActor:
    """Verify the normal evaluator artifact before invoking the trainer."""

    def __init__(
        self,
        actor: object,
        verifier: TrainingInputVerifier
        | Callable[[Path], TrainingInputVerifier],
        splitter: Callable[[Path], ValidationSplitter] | None = None,
    ) -> None:
        self.actor = actor
        self.verifier = verifier
        self.splitter = splitter

    def update(
        self, calcdir: Path, actor_input: Path | list[Path], **kwargs: object
    ) -> None:
        verifier = (
            self.verifier(Path(calcdir))
            if callable(self.verifier)
            else self.verifier
        )
        verifier.verify(actor_input)
        update = getattr(self.actor, "update", None)
        if not callable(update):
            raise TypeError("Wrapped trainer does not expose update().")
        if self.splitter is None:
            update(calcdir, actor_input, **kwargs)
            return
        training, validation = self.splitter(Path(calcdir)).split(
            actor_input, Path(calcdir)
        )
        update(calcdir, training, validation_input=validation, **kwargs)

    def get_output(self) -> object:
        getter = getattr(self.actor, "get_output", None)
        if not callable(getter):
            raise TypeError("Wrapped trainer exposes no get_output().")
        return getter()


class ArchivingActor:
    """Transparent remote-handler actor wrapper with post-output archival."""

    def __init__(
        self, actor: object, archive: object, *, iteration: int | None = None
    ) -> None:
        self.actor = actor
        self.archive = archive
        self.iteration = iteration
        self._next_iteration = 0 if iteration is None else iteration
        self.last_result: object | None = None
        if isinstance(archive, SelectionArchive) and hasattr(
            actor, "eligible_roles"
        ):
            actor_any: Any = actor
            actor_any.eligible_roles = archive.eligible_roles

    def update(
        self, calcdir: Path, actor_input: Path | list[Path], **kwargs: object
    ) -> None:
        update = getattr(self.actor, "update", None)
        if not callable(update):
            raise TypeError("Wrapped actor does not expose update().")
        update(calcdir, actor_input, **kwargs)
        output = self._output()
        iteration = self._next_iteration
        self._next_iteration += 1
        if isinstance(self.archive, SamplingArchive):
            model = (
                actor_input[0]
                if isinstance(actor_input, list)
                else actor_input
            )
            self.archive.model_path = Path(model).resolve()
            self.last_result = self.archive.archive(
                output, iteration=iteration
            )
        elif isinstance(self.archive, SelectionArchive):
            metadata = self._metadata()
            self.last_result = self.archive.archive(
                output[0], iteration=iteration, selector_metadata=metadata
            )

    def _output(self) -> list[Path]:
        for name in (
            "get_sampled_configs",
            "get_selected_configs",
            "get_output",
        ):
            getter = getattr(self.actor, name, None)
            if callable(getter):
                value = getter()
                return (
                    [Path(value)]
                    if isinstance(value, (str, Path))
                    else [Path(item) for item in value]
                )
        raise TypeError("Wrapped actor exposes no supported output getter.")

    def _metadata(self) -> Mapping[str, Any]:
        getter = getattr(self.actor, "get_archive_metadata", None)
        return getter() if callable(getter) else {}

    def get_sampled_configs(self) -> list[Path]:
        return self._output()

    get_output = get_sampled_configs


__all__ = [
    "ArchivingActor",
    "ROLES",
    "SamplingArchive",
    "SamplingArchiveResult",
    "SelectionArchive",
    "SelectionArchiveResult",
    "VaspArchive",
    "VaspArchiveResult",
    "VaspArchivingActor",
    "VaspJobResult",
    "clean_atoms",
]
