"""Submit and collect one configured remote workflow stage."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, cast

import numpy as np
from ase.io import read, write
from stoms.atomsledger import (
    AtomsLedger,
    EvaluationInput,
    MethodSpec,
    Provenance,
)

from mlip_rft.rft_remote_handler import (
    StageConfig,
    _default_actor_factory,
    load_remote_workflow_config,
)
from mlip_rft.stoms_archive import clean_atoms


class StandaloneActor(Protocol):
    def update(
        self,
        calcdir: Path,
        actor_input: Path,
        validation_input: Path | None = None,
    ) -> None: ...

    def submit(self) -> None: ...

    def collect(self, calcdir: Path) -> Path: ...


@dataclass(frozen=True)
class TaskManifest:
    """Durable description of a submitted standalone stage task."""

    workflow: Path
    stage: str
    input: Path
    workdir: Path
    task_kind: str
    output: Path | None = None

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    k: str(v) if isinstance(v, Path) else v
                    for k, v in self.__dict__.items()
                },
                indent=2,
            )
            + "\n"
        )

    @classmethod
    def read(cls, path: Path) -> TaskManifest:
        data = json.loads(path.read_text())
        return cls(
            workflow=Path(data["workflow"]),
            stage=data["stage"],
            input=Path(data["input"]),
            workdir=Path(data["workdir"]),
            task_kind=data["task_kind"],
            output=None
            if data.get("output") is None
            else Path(data["output"]),
        )


def _stage(workflow: Path, name: str) -> StageConfig:
    config = load_remote_workflow_config(workflow)
    try:
        return next(stage for stage in config.stages if stage.name == name)
    except StopIteration as exc:
        raise ValueError(f"Unknown stage {name!r} in {workflow}") from exc


def _actor(
    stage: StageConfig, *, collect_only: bool = False
) -> StandaloneActor:
    # Standalone operation intentionally does not install campaign archives.
    # collect_only differs between the process that submits (builds and
    # allocates the remote task) and the one that collects later (reconstructs
    # it from the manifest instead) -- everything else about the actor is
    # identical between the two.
    settings = dict(stage.settings)
    settings["collect_only"] = collect_only
    standalone_stage = StageConfig(
        stage.name,
        stage.actor,
        settings,
        stage.combine,
        stage.output_extension,
        stage.initial_input,
        None,
        None,
    )
    return cast(StandaloneActor, _default_actor_factory(standalone_stage))


def _kind(stage: StageConfig) -> str:
    if stage.actor.endswith(":RemoteVaspEvaluator"):
        return "dft"
    if stage.actor.endswith((":MaceLoraTrainer", ":MaceScratchTrainer")):
        return "training"
    raise ValueError(
        "Standalone stages must use the DFT or MACE trainer wrapper."
    )


def _frames(path: Path) -> list[Any]:
    value = read(path, index=":")
    return value if isinstance(value, list) else [value]


def export_selection(
    ledger_path: Path,
    output: Path,
    *,
    campaign: str,
    iteration: int,
) -> Path:
    """Export canonical selected structures, with transport IDs, for DFT."""
    if not ledger_path.is_file():
        raise FileNotFoundError(f"Ledger does not exist: {ledger_path}")
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    if iteration < 0:
        raise ValueError("iteration must be non-negative")
    ledger = AtomsLedger.open(ledger_path)
    selection = ledger.get_aggregation_by_external_key(
        f"campaign:{campaign}:iteration:{iteration:03d}:aggregation:vasp-selection"
    )
    if selection is None or not selection.members:
        raise ValueError("No non-empty selection found for this iteration")
    frames = []
    for member in selection.members:
        frame = ledger.load_atoms(member.structure_id)
        frame.info["stoms_structure_id"] = member.structure_id
        frames.append(frame)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation also guards against overwriting a concurrently created
    # output. No structure/evaluation/aggregation records are written.
    with output.open("x") as handle:
        write(handle, frames, format="extxyz")
    return output


def _import_dft(path: Path, ledger_path: Path, method: str) -> None:
    frames = _frames(path)
    ids = [frame.info.get("stoms_structure_id") for frame in frames]
    if not all(isinstance(value, str) and value for value in ids):
        raise ValueError(
            "DFT import requires stoms_structure_id on every frame."
        )
    ledger = AtomsLedger.open(ledger_path)
    for frame, structure_id in zip(frames, ids, strict=True):
        ledger.validate_structure_content(structure_id, clean_atoms(frame))
    properties: list[tuple[str, float, np.ndarray]] = []
    for frame, structure_id in zip(frames, ids, strict=True):
        energy = frame.info.get("REF_energy")
        forces = frame.arrays.get("REF_forces")
        if energy is None or forces is None:
            raise ValueError("DFT import requires REF_energy and REF_forces.")
        properties.append((structure_id, float(energy), np.asarray(forces)))
    ledger.add_evaluations(
        EvaluationInput(
            structure_id=structure_id,
            method=MethodSpec(
                method_identifier=method, family="DFT", name=method
            ),
            properties={"energy": energy, "forces": forces},
            units={"energy": "eV", "forces": "eV/Angstrom"},
            provenance=Provenance(
                created_by="mlip-rft-stage",
                purpose="standalone DFT evaluation",
            ),
        )
        for structure_id, energy, forces in properties
    )


def submit(
    manifest_path: Path,
    workflow: Path,
    stage_name: str,
    input_path: Path,
    workdir: Path,
    collect_now: bool = False,
    requested_kind: str | None = None,
    validation_input: Path | None = None,
) -> Path:
    stage = _stage(workflow, stage_name)
    kind = _kind(stage)
    if requested_kind is not None and kind != requested_kind:
        raise ValueError(
            f"Stage {stage_name!r} is {kind}, not {requested_kind}."
        )
    input_path = input_path.resolve()
    if input_path.suffix.lower() not in {".xyz", ".extxyz"}:
        raise ValueError("Standalone stage inputs must be ExtXYZ files.")
    if validation_input is not None:
        if kind != "training" or not stage.actor.endswith(
            (":MaceScratchTrainer", ":MaceLoraTrainer")
        ):
            raise ValueError(
                "validation input is only valid for MACE training."
            )
        validation_input = validation_input.resolve()
        if validation_input.suffix.lower() not in {".xyz", ".extxyz"}:
            raise ValueError(
                "Standalone validation inputs must be ExtXYZ files."
            )
    workdir = workdir.resolve()
    actor = _actor(stage)
    workdir.mkdir(parents=True, exist_ok=True)
    if validation_input is None:
        actor.update(workdir / "calc", input_path)
    else:
        actor.update(
            workdir / "calc",
            input_path,
            validation_input=validation_input,
        )
    manifest = TaskManifest(
        workflow.resolve(), stage_name, input_path, workdir, kind
    )
    manifest.write(manifest_path)
    actor.submit()
    if collect_now:
        return collect(manifest_path)
    return manifest_path


def collect(
    manifest_path: Path,
    ledger: Path | None = None,
    method: str | None = None,
    requested_kind: str | None = None,
) -> Path:
    manifest = TaskManifest.read(manifest_path)
    if requested_kind is not None and manifest.task_kind != requested_kind:
        raise ValueError(
            f"Manifest contains a {manifest.task_kind} task, not {requested_kind}."
        )
    actor = _actor(
        _stage(manifest.workflow, manifest.stage), collect_only=True
    )
    output = actor.collect(manifest.workdir / "calc")
    if manifest.task_kind == "dft" and ledger is not None:
        _import_dft(output, ledger, method or "standalone-dft")
    updated = TaskManifest(
        manifest.workflow,
        manifest.stage,
        manifest.input,
        manifest.workdir,
        manifest.task_kind,
        Path(output),
    )
    updated.write(manifest_path)
    return Path(output)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="mlip-rft-stage",
        description=(
            "Run one configured remote stage without a campaign. Submit a DFT "
            "evaluation or MACE training task, then collect it later from "
            "the persisted manifest. DFT collection can optionally import "
            "REF_energy and REF_forces into an AtomsLedger, but every input "
            "frame must carry stoms_structure_id. Use 'dft' or 'training' "
            "followed by 'submit' or 'collect'."
        ),
        epilog=(
            "Typical flow: mlip-rft-stage dft submit WORKFLOW evaluator "
            "selected.extxyz --workdir WORK --manifest WORK/task.json; "
            "then mlip-rft-stage dft collect WORK/task.json. Add --collect "
            "to submit for immediate collection."
        ),
    )
    kinds = parser.add_subparsers(dest="kind", required=True)
    export_parser = kinds.add_parser(
        "export-selection", help="export a ledger selection as DFT input"
    )
    export_parser.add_argument("ledger", type=Path)
    export_parser.add_argument("output", type=Path)
    export_parser.add_argument("--campaign", required=True)
    export_parser.add_argument("--iteration", type=int, required=True)
    for kind in ("dft", "training"):
        kind_parser = kinds.add_parser(kind, help=f"{kind} stage operations")
        operations = kind_parser.add_subparsers(
            dest="operation", required=True
        )
        submit_parser = operations.add_parser(
            "submit", help="prepare and submit a stage"
        )
        submit_parser.add_argument("workflow", type=Path)
        submit_parser.add_argument("stage")
        submit_parser.add_argument("input", type=Path)
        submit_parser.add_argument("--workdir", type=Path, required=True)
        submit_parser.add_argument("--manifest", type=Path, required=True)
        submit_parser.add_argument("--collect", action="store_true")
        if kind == "training":
            submit_parser.add_argument("--validation-input", type=Path)
        collect_parser = operations.add_parser(
            "collect", help="collect a persisted stage task"
        )
        collect_parser.add_argument("manifest", type=Path)
        collect_parser.add_argument("--ledger", type=Path)
        collect_parser.add_argument("--method")
    args = parser.parse_args(argv)
    if args.kind == "export-selection":
        result = export_selection(
            args.ledger,
            args.output,
            campaign=args.campaign,
            iteration=args.iteration,
        )
        print(result)
        return 0
    if args.operation == "submit":
        result = submit(
            args.manifest,
            args.workflow,
            args.stage,
            args.input,
            args.workdir,
            collect_now=args.collect,
            requested_kind=args.kind,
            validation_input=getattr(args, "validation_input", None),
        )
    else:
        result = collect(args.manifest, args.ledger, args.method, args.kind)
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
