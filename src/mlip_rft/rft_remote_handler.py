"""Strict campaign configuration and the remote-handler campaign facade."""

from __future__ import annotations

import importlib
import json
import math
import re
import shutil
import tomllib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from stoms.atomsledger import Aggregation, AtomsLedger

from mlip_rft.stoms_archive import (
    ArchivingActor,
    SamplingArchive,
    SelectionArchive,
    SelectionArchiveResult,
    TrainingInputVerifier,
    TrainingVerificationActor,
    ValidationSplitter,
    VaspArchive,
    VaspArchivingActor,
)
from mlip_rft.workflow_config import load_iteration_config

SCHEMA_VERSION = 1
_LABEL = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")


@dataclass(frozen=True)
class ArchivePolicy:
    """Campaign-owned archive settings reserved for workflow actors."""

    enabled: bool = True
    allow_equivalent_atoms: bool = True


@dataclass(frozen=True)
class RecoveryPolicy:
    """Campaign-owned policy for removing unambiguous VASP job failures."""

    enabled: bool = True
    minimum_successful_count: int = 1


@dataclass(frozen=True)
class TrainingVerificationPolicy:
    """Campaign tolerances for evaluator-to-STOMS verification."""

    energy_tolerance: float = 1e-8
    forces_tolerance: float = 1e-8


@dataclass(frozen=True)
class CampaignConfig:
    """Resolved top-level campaign configuration."""

    path: Path
    label: str
    ledger: Path
    working_directory: Path
    iteration_manifests: tuple[Path, ...]
    remote_workflow: Path
    entry_stage: str
    final_stage: str
    archive_policy: ArchivePolicy
    recovery_policy: RecoveryPolicy
    training_verification: TrainingVerificationPolicy


@dataclass(frozen=True)
class StageConfig:
    """One remote-handler stage declaration."""

    name: str
    actor: str
    settings: Mapping[str, Any]
    combine: bool
    output_extension: str
    initial_input: Path | None
    archive: Mapping[str, Any] | None
    training_verification: Mapping[str, Any] | None


@dataclass(frozen=True)
class RemoteWorkflowConfig:
    """Resolved remote-handler workflow configuration."""

    path: Path
    initial_model: Path | None
    stages: tuple[StageConfig, ...]


class RemoteVaspEvaluator:
    """Configure the pinned VASP evaluator from a campaign TOML stage."""

    def __init__(
        self,
        *,
        remote_alias: str,
        remote_savepath: str,
        cluster: Mapping[str, Any],
        num_parallel: int,
        **settings: Any,
    ) -> None:
        from remote_handler.core.cluster_config import ClusterConfig
        from remote_handler.core.file_handler import RemoteFileSystem
        from remote_handler.workflows.evaluators import VASPEvaluator

        self.remote_fs = RemoteFileSystem(remote_alias)
        self.actor = VASPEvaluator(
            remote_fs=self.remote_fs,
            cluster_config=ClusterConfig(**dict(cluster)),
            remote_savepath=remote_savepath,
            num_parallel=num_parallel,
            **settings,
        )
        self.remote_savepath = Path(remote_savepath)

    def update(
        self, calcdir: Path, actor_input: Path | list[Path], **kwargs: object
    ) -> None:
        self.actor.update(calcdir, actor_input, **kwargs)

    def get_evaluated_configs(self) -> Path:
        return self.actor.get_evaluated_configs()

    def submit(self) -> None:
        if not hasattr(self.actor, "handler"):
            raise RuntimeError("DFT stage has not been prepared.")
        # ``update()`` already built and allocated the array task; detach
        # only starts the job and persists the manifest ``collect()``
        # reconstructs from in a later, separate process.
        self.actor.handler.submit_detached()

    def collect(self, calcdir: Path) -> Path:
        # The evaluator was constructed with collect_only=True, so update()
        # reconstructs the already-submitted handler from its manifest
        # instead of allocating/submitting a new one.
        self.actor.update(calcdir, None)
        return self.actor.get_evaluated_configs()


class MaceLoraTrainer:
    """Train exactly one LoRA-adapted MACE foundation model remotely."""

    def __init__(
        self,
        *,
        remote_alias: str,
        remote_savepath: str,
        cluster: Mapping[str, Any],
        config_file: str,
        foundation_model: str,
        lora_rank: int = 8,
        lora_alpha: float = 2.0,
        E0s: str = "foundation",
        validation_fraction: float = 0.1,
        loop_time: float = 30.0,
        n_processors: int = 1,
        remote_mace_train_runner: str | None = None,
        stub: bool = False,
        collect_only: bool = False,
    ) -> None:
        """Configure remote LoRA finetuning with one output artifact only."""
        if (
            isinstance(lora_rank, bool)
            or not isinstance(lora_rank, int)
            or lora_rank < 1
        ):
            raise ValueError("lora_rank must be a positive integer.")
        if (
            isinstance(lora_alpha, bool)
            or not isinstance(lora_alpha, (int, float))
            or not math.isfinite(lora_alpha)
            or lora_alpha <= 0
        ):
            raise ValueError("lora_alpha must be a positive finite number.")
        if not isinstance(E0s, str) or not E0s:
            raise ValueError("E0s must be non-empty text.")

        from remote_handler.core.cluster_config import ClusterConfig
        from remote_handler.core.file_handler import RemoteFileSystem
        from remote_handler.core.tasks import SHARED_RESOURCE_PREFIX
        from remote_handler.workflows.trainers import MaceFinetuningTrainer

        self.lora_rank = lora_rank
        self.lora_alpha = float(lora_alpha)
        self.E0s = E0s
        self.remote_fs = RemoteFileSystem(remote_alias)
        self.actor = MaceFinetuningTrainer(
            remote_fs=self.remote_fs,
            cluster_config=ClusterConfig(**dict(cluster)),
            config_file=Path(config_file),
            foundation_model=Path(foundation_model),
            training_script=Path(__file__).with_name("mace_lora_training.py"),
            remote_mace_train_runner=(
                None
                if remote_mace_train_runner is None
                else Path(remote_mace_train_runner)
            ),
            num_models=1,
            validation_fraction=validation_fraction,
            remote_savepath=remote_savepath,
            loop_time=loop_time,
            stub=stub,
            n_processors=n_processors,
            collect_only=collect_only,
        )
        self.remote_savepath = Path(remote_savepath)
        self._validation_db_files: list[Path] | None = None
        original_extra_input = self.actor._extra_shared_input
        original_extra_resources = self.actor._extra_shared_resources

        def lora_input() -> dict[str, object]:
            extra = original_extra_input() | {
                "lora_rank": self.lora_rank,
                "lora_alpha": self.lora_alpha,
                "E0s": self.E0s,
            }
            if self._validation_db_files is None:
                return extra
            return extra | {
                "validation_database_files": [
                    f"{SHARED_RESOURCE_PREFIX}/{Path(path).name}"
                    for path in self._validation_db_files
                ]
            }

        def lora_resources() -> list[Path]:
            resources = original_extra_resources()
            if self._validation_db_files is None:
                return resources
            return [*resources, *self._validation_db_files]

        self.actor._extra_shared_input = lora_input
        self.actor._extra_shared_resources = lora_resources

    def update(
        self,
        calcdir: Path,
        actor_input: Path | list[Path],
        validation_input: Path | list[Path] | None = None,
        **kwargs: object,
    ) -> None:
        if validation_input is None:
            self._validation_db_files = None
        elif isinstance(validation_input, Path):
            self._validation_db_files = [validation_input]
        else:
            self._validation_db_files = list(validation_input)
            if not self._validation_db_files:
                raise ValueError("validation_input cannot be empty.")
        self.actor.update(calcdir, actor_input, **kwargs)

    def get_output(self) -> Path:
        """Collect the sole model artifact required by the next sampler."""
        outputs = self.actor.get_trained_model()
        if len(outputs) != 1:
            raise RuntimeError(
                "MACE LoRA training must produce exactly one model artifact."
            )
        return outputs[0]

    def submit(self) -> None:
        task = getattr(self.actor, "training_task", None)
        if task is None:
            raise RuntimeError("Training stage has not been prepared.")
        # update() already allocated the array; detach only starts the job
        # and persists the manifest collect() reconstructs from later.
        task.submit_detached()

    def collect(self, calcdir: Path) -> Path:
        # The trainer was constructed with collect_only=True, so update()
        # reconstructs the already-submitted task from its manifest instead
        # of allocating/submitting a new one.
        self.actor.update(calcdir, None)
        return self.get_output()


class MaceScratchTrainer:
    """Train exactly one MACE model from random initialization remotely."""

    def __init__(
        self,
        *,
        remote_alias: str,
        remote_savepath: str,
        cluster: Mapping[str, Any],
        config_file: str,
        validation_fraction: float = 0.1,
        loop_time: float = 30.0,
        n_processors: int = 1,
        remote_mace_train_runner: str | None = None,
        stub: bool = False,
        collect_only: bool = False,
    ) -> None:
        """Configure remote MACE training without a foundation model."""
        from remote_handler.core.cluster_config import ClusterConfig
        from remote_handler.core.file_handler import RemoteFileSystem
        from remote_handler.core.tasks import SHARED_RESOURCE_PREFIX
        from remote_handler.workflows.trainers import MaceModelTrainer

        self.remote_fs = RemoteFileSystem(remote_alias)
        self.actor = MaceModelTrainer(
            remote_fs=self.remote_fs,
            cluster_config=ClusterConfig(**dict(cluster)),
            config_file=Path(config_file),
            training_script=Path(__file__).with_name(
                "mace_scratch_training.py"
            ),
            remote_mace_train_runner=(
                None
                if remote_mace_train_runner is None
                else Path(remote_mace_train_runner)
            ),
            num_models=1,
            validation_fraction=validation_fraction,
            remote_savepath=remote_savepath,
            loop_time=loop_time,
            stub=stub,
            n_processors=n_processors,
            collect_only=collect_only,
        )
        self.remote_savepath = Path(remote_savepath)
        self._validation_db_files: list[Path] | None = None
        original_extra_input = self.actor._extra_shared_input
        original_extra_resources = self.actor._extra_shared_resources

        def scratch_input() -> dict[str, object]:
            extra = original_extra_input()
            if self._validation_db_files is None:
                return extra
            return extra | {
                "validation_database_files": [
                    f"{SHARED_RESOURCE_PREFIX}/{Path(path).name}"
                    for path in self._validation_db_files
                ]
            }

        def scratch_resources() -> list[Path]:
            resources = original_extra_resources()
            if self._validation_db_files is None:
                return resources
            return [*resources, *self._validation_db_files]

        self.actor._extra_shared_input = scratch_input
        self.actor._extra_shared_resources = scratch_resources

    def update(
        self,
        calcdir: Path,
        actor_input: Path | list[Path],
        validation_input: Path | list[Path] | None = None,
        **kwargs: object,
    ) -> None:
        if validation_input is None:
            self._validation_db_files = None
        elif isinstance(validation_input, Path):
            self._validation_db_files = [validation_input]
        else:
            self._validation_db_files = list(validation_input)
            if not self._validation_db_files:
                raise ValueError("validation_input cannot be empty.")
        self.actor.update(calcdir, actor_input, **kwargs)

    def get_output(self) -> Path:
        """Collect the sole model artifact required by the next sampler."""
        outputs = self.actor.get_trained_model()
        if len(outputs) != 1:
            raise RuntimeError(
                "MACE from-scratch training must produce exactly one model "
                "artifact."
            )
        return outputs[0]

    def submit(self) -> None:
        task = getattr(self.actor, "training_task", None)
        if task is None:
            raise RuntimeError("Training stage has not been prepared.")
        # update() already allocated the array; detach only starts the job
        # and persists the manifest collect() reconstructs from later.
        task.submit_detached()

    def collect(self, calcdir: Path) -> Path:
        # The trainer was constructed with collect_only=True, so update()
        # reconstructs the already-submitted task from its manifest instead
        # of allocating/submitting a new one.
        self.actor.update(calcdir, None)
        return self.get_output()


ActorFactory = Callable[[StageConfig], object]


def _load_toml(path: Path) -> dict[str, Any]:
    try:
        with path.open("rb") as stream:
            data = tomllib.load(stream)
    except FileNotFoundError:
        raise ValueError(f"Configuration does not exist: {path}") from None
    if not isinstance(data, dict):
        raise ValueError(f"Configuration must be a TOML table: {path}")
    return data


def _strict_keys(
    table: Mapping[str, Any], allowed: set[str], location: str
) -> None:
    unknown = sorted(set(table) - allowed)
    if unknown:
        raise ValueError(
            f"Unknown keys in {location}: {', '.join(map(str, unknown))}"
        )


def _table(value: object, location: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"Missing TOML table [{location}].")
    return value


def _schema(data: Mapping[str, Any], path: Path) -> None:
    if data.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported schema_version in {path}; expected {SCHEMA_VERSION}."
        )


def _path(path: Path, value: object, name: str) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty path.")
    candidate = Path(value)
    if not candidate.is_absolute():
        candidate = path.parent / candidate
    return candidate.resolve()


def _required(table: Mapping[str, Any], key: str, location: str) -> Any:
    if key not in table:
        raise ValueError(f"Missing '{key}' in [{location}].")
    return table[key]


def _bool(table: Mapping[str, Any], key: str, location: str) -> bool:
    value = _required(table, key, location)
    if not isinstance(value, bool):
        raise ValueError(f"{location}.{key} must be a boolean.")
    return value


def load_campaign_config(path: Path) -> CampaignConfig:
    """Load a strict campaign TOML file and resolve its declared paths."""
    path = path.resolve()
    data = _load_toml(path)
    _schema(data, path)
    _strict_keys(data, {"schema_version", "campaign"}, str(path))
    campaign = _table(data.get("campaign"), "campaign")
    _strict_keys(
        campaign,
        {
            "label",
            "ledger",
            "working_directory",
            "iteration_manifests",
            "remote_workflow",
            "entry_stage",
            "final_stage",
            "archive_policy",
            "recovery_policy",
            "training_verification",
        },
        "campaign",
    )
    label = _required(campaign, "label", "campaign")
    if not isinstance(label, str) or _LABEL.fullmatch(label) is None:
        raise ValueError(
            "campaign.label must be a lowercase filesystem-safe slug."
        )
    raw_manifests = _required(campaign, "iteration_manifests", "campaign")
    if not isinstance(raw_manifests, list) or not raw_manifests:
        raise ValueError(
            "campaign.iteration_manifests must be a non-empty list."
        )
    if not all(isinstance(item, str) for item in raw_manifests):
        raise ValueError("campaign.iteration_manifests must contain paths.")
    archive_data = _table(
        campaign.get("archive_policy", {}), "campaign.archive_policy"
    )
    _strict_keys(
        archive_data,
        {"enabled", "allow_equivalent_atoms"},
        "campaign.archive_policy",
    )
    archive = ArchivePolicy(
        enabled=archive_data.get("enabled", True),
        allow_equivalent_atoms=archive_data.get(
            "allow_equivalent_atoms", True
        ),
    )
    if not isinstance(archive.enabled, bool) or not isinstance(
        archive.allow_equivalent_atoms, bool
    ):
        raise ValueError("campaign.archive_policy values must be booleans.")
    recovery_data = _table(
        campaign.get("recovery_policy", {}), "campaign.recovery_policy"
    )
    _strict_keys(
        recovery_data,
        {"enabled", "minimum_successful_count"},
        "campaign.recovery_policy",
    )
    recovery = RecoveryPolicy(
        enabled=recovery_data.get("enabled", True),
        minimum_successful_count=recovery_data.get(
            "minimum_successful_count", 1
        ),
    )
    if (
        not isinstance(recovery.enabled, bool)
        or not isinstance(recovery.minimum_successful_count, int)
        or recovery.minimum_successful_count < 1
    ):
        raise ValueError("campaign.recovery_policy values are invalid.")
    verification_data = _table(
        campaign.get("training_verification", {}),
        "campaign.training_verification",
    )
    _strict_keys(
        verification_data,
        {"energy_tolerance", "forces_tolerance"},
        "campaign.training_verification",
    )
    verification = TrainingVerificationPolicy(
        energy_tolerance=verification_data.get("energy_tolerance", 1e-8),
        forces_tolerance=verification_data.get("forces_tolerance", 1e-8),
    )
    if (
        isinstance(verification.energy_tolerance, bool)
        or isinstance(verification.forces_tolerance, bool)
        or not isinstance(verification.energy_tolerance, (int, float))
        or not isinstance(verification.forces_tolerance, (int, float))
        or not math.isfinite(verification.energy_tolerance)
        or not math.isfinite(verification.forces_tolerance)
        or verification.energy_tolerance < 0
        or verification.forces_tolerance < 0
    ):
        raise ValueError("campaign.training_verification values are invalid.")
    entry = campaign.get("entry_stage", "sampler")
    final = campaign.get("final_stage", "sampler")
    if not isinstance(entry, str) or not isinstance(final, str):
        raise ValueError("campaign stage choices must be strings.")
    return CampaignConfig(
        path=path,
        label=label,
        ledger=_path(
            path, _required(campaign, "ledger", "campaign"), "ledger"
        ),
        working_directory=_path(
            path,
            _required(campaign, "working_directory", "campaign"),
            "working_directory",
        ),
        iteration_manifests=tuple(
            _path(path, item, "iteration manifest") for item in raw_manifests
        ),
        remote_workflow=_path(
            path,
            _required(campaign, "remote_workflow", "campaign"),
            "remote_workflow",
        ),
        entry_stage=entry,
        final_stage=final,
        archive_policy=archive,
        recovery_policy=recovery,
        training_verification=verification,
    )


def load_remote_workflow_config(path: Path) -> RemoteWorkflowConfig:
    """Load a strict remote-workflow TOML file."""
    path = path.resolve()
    data = _load_toml(path)
    _schema(data, path)
    _strict_keys(data, {"schema_version", "workflow", "stages"}, str(path))
    workflow = _table(data.get("workflow", {}), "workflow")
    _strict_keys(workflow, {"initial_model"}, "workflow")
    initial_model = (
        None
        if "initial_model" not in workflow
        else _path(path, workflow["initial_model"], "initial_model")
    )
    raw_stages = data.get("stages")
    if not isinstance(raw_stages, list) or not raw_stages:
        raise ValueError("remote workflow must contain [[stages]] entries.")
    stages: list[StageConfig] = []
    for index, raw in enumerate(raw_stages):
        stage = _table(raw, f"stages[{index}]")
        location = f"stages[{index}]"
        _strict_keys(
            stage,
            {
                "name",
                "actor",
                "settings",
                "combine",
                "output_extension",
                "initial_input",
                "archive",
                "training_verification",
            },
            location,
        )
        name = _required(stage, "name", location)
        actor = _required(stage, "actor", location)
        settings = stage.get("settings", {})
        archive = stage.get("archive")
        training_verification = stage.get("training_verification")
        if not isinstance(name, str) or not name:
            raise ValueError(f"{location}.name must be non-empty text.")
        if not isinstance(actor, str) or not actor:
            raise ValueError(f"{location}.actor must be an import path.")
        if not isinstance(settings, dict):
            raise ValueError(f"{location}.settings must be a TOML table.")
        settings = dict(settings)
        path_settings = {
            "mlip_rft.rft_remote_handler:MaceLoraTrainer": (
                "config_file",
                "foundation_model",
            ),
            "mlip_rft.rft_remote_handler:MaceScratchTrainer": (
                "config_file",
                "foundation_model",
            ),
            "mlip_rft.rft_remote_handler:RemoteVaspEvaluator": (
                "singlepoint_script",
            ),
        }.get(actor, ())
        for setting_name in path_settings:
            if setting_name in settings:
                settings[setting_name] = str(
                    _path(
                        path,
                        settings[setting_name],
                        f"{location}.settings.{setting_name}",
                    )
                )
        if archive is not None and not isinstance(archive, dict):
            raise ValueError(f"{location}.archive must be a TOML table.")
        if training_verification is not None and not isinstance(
            training_verification, dict
        ):
            raise ValueError(
                f"{location}.training_verification must be a TOML table."
            )
        combine = stage.get("combine", False)
        if not isinstance(combine, bool):
            raise ValueError(f"{location}.combine must be a boolean.")
        output_extension = stage.get("output_extension", "extxyz")
        if not isinstance(output_extension, str) or not output_extension:
            raise ValueError(f"{location}.output_extension must be text.")
        input_path = (
            None
            if "initial_input" not in stage
            else _path(
                path, stage["initial_input"], f"{location}.initial_input"
            )
        )
        stages.append(
            StageConfig(
                name=name,
                actor=actor,
                settings=settings,
                combine=combine,
                output_extension=output_extension,
                initial_input=input_path,
                archive=archive,
                training_verification=training_verification,
            )
        )
    if len({stage.name for stage in stages}) != len(stages):
        raise ValueError("Remote workflow stage names must be unique.")
    return RemoteWorkflowConfig(path, initial_model, tuple(stages))


def _snapshot(source: Path, destination: Path) -> Path:
    """Copy a first-use input without replacing an existing snapshot."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        shutil.copy2(source, destination)
    return destination


def _validate_references(
    campaign: CampaignConfig, workflow: RemoteWorkflowConfig
) -> None:
    if not campaign.remote_workflow.is_file():
        raise ValueError(
            f"Remote workflow does not exist: {campaign.remote_workflow}"
        )
    if (
        workflow.initial_model is not None
        and not workflow.initial_model.is_file()
    ):
        raise ValueError(
            f"Initial model does not exist: {workflow.initial_model}"
        )
    names = {stage.name for stage in workflow.stages}
    if campaign.entry_stage not in names or campaign.final_stage not in names:
        raise ValueError(
            "Campaign stage choices must name stages in the remote workflow."
        )
    for manifest_path in campaign.iteration_manifests:
        if not manifest_path.is_file():
            raise ValueError(
                f"Iteration manifest does not exist: {manifest_path}"
            )
        load_iteration_config(manifest_path, expected_run_count=None)


def _default_actor_factory(
    stage: StageConfig,
    *,
    iteration_manifests: tuple[Path, ...] = (),
    recovery_policy: RecoveryPolicy | None = None,
    archive_policy: ArchivePolicy | None = None,
    ledger: AtomsLedger | None = None,
    campaign_label: str | None = None,
    training_verification: TrainingVerificationPolicy | None = None,
    actors: Mapping[str, object] | None = None,
    initial_iteration: int = 0,
    foundation_model: Path | None = None,
) -> object:
    module_name, separator, attribute = stage.actor.partition(":")
    if not separator:
        raise ValueError(
            f"Stage actor '{stage.actor}' must use 'module:attribute' syntax."
        )
    target: Any = importlib.import_module(module_name)
    for part in attribute.split("."):
        target = getattr(target, part)
    if not callable(target):
        raise ValueError(f"Stage actor is not callable: {stage.actor}")
    settings = dict(stage.settings)
    if (
        recovery_policy
        and recovery_policy.enabled
        and "required_fraction" in settings
    ):
        # The campaign's count-based recovery decision is authoritative.
        settings["required_fraction"] = 0.0
    if target.__name__ in {"CmaesSampler", "RemoteCmaesSampler"}:
        settings.setdefault("iteration_manifests", iteration_manifests)
        settings.setdefault("initial_iteration", initial_iteration)
    actor = target(**settings)
    if stage.training_verification is not None:
        if ledger is None or actors is None:
            raise ValueError(
                "Training verification stages require campaign context."
            )
        verification_settings = dict(stage.training_verification)
        _strict_keys(
            verification_settings,
            {
                "evaluator_stage",
                "validation_per_stoichiometry",
                "validation_seed",
            },
            f"stage {stage.name} training verification",
        )
        split_settings = _validation_split_settings(
            stage, verification_settings
        )
        evaluator_stage = verification_settings.get("evaluator_stage")
        if not isinstance(evaluator_stage, str) or not evaluator_stage:
            raise ValueError(
                f"stage {stage.name} training verification requires evaluator_stage."
            )
        evaluator = actors.get(evaluator_stage)
        if not isinstance(evaluator, VaspArchivingActor):
            raise ValueError(
                f"stage {stage.name} evaluator_stage must name an archived VASP stage."
            )

        def verifier(calcdir: Path) -> TrainingInputVerifier:
            iteration = _trainer_iteration(calcdir)
            training_key = (
                f"campaign:{campaign_label}:iteration:{iteration:03d}:"
                "aggregation:training-data"
            )
            try:
                training_data = ledger.get_aggregation_by_external_key(
                    training_key
                )
            except Exception as exc:  # noqa: BLE001 - normalize ledger error
                raise RuntimeError(
                    f"VASP stage {evaluator_stage!r} has not produced training data "
                    f"for iteration {iteration}."
                ) from exc
            policy = training_verification or TrainingVerificationPolicy()
            return TrainingInputVerifier(
                ledger,
                training_data,
                energy_tolerance=policy.energy_tolerance,
                forces_tolerance=policy.forces_tolerance,
            )

        splitter = None
        if split_settings is not None:
            per_stoichiometry, seed = split_settings
            split_ledger = ledger
            split_label = campaign_label or ""

            def splitter(calcdir: Path) -> ValidationSplitter:
                return ValidationSplitter(
                    split_ledger,
                    campaign_label=split_label,
                    iteration=_trainer_iteration(calcdir),
                    per_stoichiometry=per_stoichiometry,
                    seed=seed,
                )

        actor = TrainingVerificationActor(actor, verifier, splitter)
    if stage.archive is None or (
        archive_policy and not archive_policy.enabled
    ):
        return actor
    if ledger is None or campaign_label is None or actors is None:
        raise ValueError("Campaign archive stages require campaign context.")
    return _archive_actor(
        stage,
        actor,
        ledger=ledger,
        campaign_label=campaign_label,
        actors=actors,
        recovery_policy=recovery_policy,
        initial_iteration=initial_iteration,
        archive_policy=archive_policy,
        foundation_model=foundation_model,
    )


def _trainer_iteration(calcdir: Path) -> int:
    try:
        return int(Path(calcdir).name)
    except ValueError as exc:
        raise RuntimeError(
            f"Trainer calculation directory has no numeric iteration: {calcdir}"
        ) from exc


def _validation_split_settings(
    stage: StageConfig, settings: Mapping[str, Any]
) -> tuple[int, int] | None:
    keys = {"validation_per_stoichiometry", "validation_seed"}
    present = keys & set(settings)
    if not present:
        return None
    location = f"stage {stage.name} training verification"
    if present != keys:
        raise ValueError(
            f"{location} requires both validation_per_stoichiometry "
            "and validation_seed."
        )
    per_stoichiometry = settings["validation_per_stoichiometry"]
    seed = settings["validation_seed"]
    if (
        not isinstance(per_stoichiometry, int)
        or isinstance(per_stoichiometry, bool)
        or per_stoichiometry < 1
    ):
        raise ValueError(
            f"{location} validation_per_stoichiometry must be a positive integer."
        )
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError(
            f"{location} validation_seed must be a non-negative integer."
        )
    if not stage.actor.endswith((":MaceLoraTrainer", ":MaceScratchTrainer")):
        raise ValueError(
            f"{location} validation split requires a MACE trainer actor."
        )
    if "validation_fraction" in stage.settings:
        raise ValueError(
            f"{location} validation split replaces validation_fraction; "
            "remove it from the stage settings."
        )
    return per_stoichiometry, seed


def _archive_actor(
    stage: StageConfig,
    actor: object,
    *,
    ledger: AtomsLedger,
    campaign_label: str,
    actors: Mapping[str, object],
    recovery_policy: RecoveryPolicy | None,
    initial_iteration: int,
    archive_policy: ArchivePolicy | None,
    foundation_model: Path | None = None,
) -> object:
    """Install campaign-owned archival around one configured stage actor."""
    assert stage.archive is not None
    settings = dict(stage.archive)
    kind = settings.pop("kind", None)
    if kind == "sampling":
        allowed = {
            "mace_method_identifier_base",
            "required_mace_properties",
        }
        _strict_keys(settings, allowed, f"stage {stage.name} sampling archive")
        required_properties = settings.get(
            "required_mace_properties", ["energy", "forces"]
        )
        if not isinstance(required_properties, list) or not all(
            isinstance(name, str) for name in required_properties
        ):
            raise ValueError(
                f"stage {stage.name} sampling required_mace_properties must be a list of text."
            )
        if foundation_model is None:
            raise ValueError(
                f"stage {stage.name} sampling archive requires an initial model."
            )
        return ArchivingActor(
            actor,
            SamplingArchive(
                ledger,
                campaign_label=campaign_label,
                # ArchivingActor replaces this before its first archive call.
                model_path=Path("."),
                foundation_model_path=foundation_model,
                mace_method_identifier_base=settings.get(
                    "mace_method_identifier_base", "mace"
                ),
                required_mace_properties=tuple(required_properties),
                allow_equivalent_atoms=(
                    archive_policy.allow_equivalent_atoms
                    if archive_policy
                    else True
                ),
            ),
            iteration=initial_iteration,
        )
    if kind == "selection":
        allowed = {"eligible_roles"}
        _strict_keys(
            settings, allowed, f"stage {stage.name} selection archive"
        )
        eligible_roles = settings.get("eligible_roles", ["relaxed_winner"])
        if not isinstance(eligible_roles, list) or not all(
            isinstance(role, str) for role in eligible_roles
        ):
            raise ValueError(
                f"stage {stage.name} selection archive eligible_roles must be a list of text."
            )
        return ArchivingActor(
            actor,
            SelectionArchive(
                ledger,
                campaign_label=campaign_label,
                eligible_roles=tuple(eligible_roles),
            ),
            iteration=initial_iteration,
        )
    if kind == "vasp":
        allowed = {
            "selection_stage",
            "method_identifier",
            "required_properties",
            "minimum_successful_count",
            "training_data_iterations",
            "results_iterations",
        }
        _strict_keys(settings, allowed, f"stage {stage.name} VASP archive")
        selection_stage = settings.pop("selection_stage", None)
        method_identifier = settings.pop("method_identifier", None)
        if not isinstance(selection_stage, str) or not selection_stage:
            raise ValueError(
                f"stage {stage.name} VASP archive requires selection_stage."
            )
        if not isinstance(method_identifier, str) or not method_identifier:
            raise ValueError(
                f"stage {stage.name} VASP archive requires method_identifier."
            )
        selection_actor = actors.get(selection_stage)
        if not isinstance(selection_actor, ArchivingActor):
            raise ValueError(
                f"stage {stage.name} selection_stage must name an archived selection stage."
            )

        def selection(iteration: int) -> Aggregation:
            result = selection_actor.last_result
            if not isinstance(result, SelectionArchiveResult):
                selection_key = (
                    f"campaign:{campaign_label}:iteration:{iteration:03d}:"
                    "aggregation:vasp-selection"
                )
                try:
                    return ledger.get_aggregation_by_external_key(
                        selection_key
                    )
                except Exception as exc:  # noqa: BLE001 - normalize ledger error
                    raise RuntimeError(
                        f"Selection stage {selection_stage!r} has not produced an aggregation."
                    ) from exc
            return result.aggregation

        required_properties = settings.pop(
            "required_properties", ["energy", "forces"]
        )
        minimum = settings.pop(
            "minimum_successful_count",
            recovery_policy.minimum_successful_count if recovery_policy else 1,
        )
        if not isinstance(required_properties, list) or not all(
            isinstance(name, str) for name in required_properties
        ):
            raise ValueError(
                f"stage {stage.name} VASP required_properties must be a list of text."
            )
        if not isinstance(minimum, int):
            raise ValueError(
                f"stage {stage.name} VASP minimum_successful_count must be an integer."
            )
        training_iterations = settings.pop("training_data_iterations", None)
        results_iterations = settings.pop("results_iterations", [])
        for value, name in (
            (training_iterations, "training_data_iterations"),
            (results_iterations, "results_iterations"),
        ):
            if value is not None and (
                not isinstance(value, list)
                or any(
                    isinstance(item, bool)
                    or not isinstance(item, int)
                    or item < 0
                    for item in value
                )
            ):
                raise ValueError(
                    f"stage {stage.name} VASP {name} must be a list of non-negative integers."
                )

        def prior_training(iteration: int) -> Aggregation | None:
            if iteration == 0:
                return None
            key = (
                f"campaign:{campaign_label}:iteration:{iteration - 1:03d}:"
                "aggregation:training-data"
            )
            return ledger.get_aggregation_by_external_key(key)

        return VaspArchivingActor(
            actor,
            VaspArchive(
                ledger,
                campaign_label=campaign_label,
                method_identifier=method_identifier,
                required_properties=tuple(required_properties),
                minimum_successful_count=minimum,
                training_data_iterations=training_iterations,
                results_iterations=results_iterations,
            ),
            selection,
            iteration=initial_iteration,
            allow_recovery=recovery_policy.enabled
            if recovery_policy
            else True,
            prior_training=prior_training,
        )
    raise ValueError(
        f"stage {stage.name} archive.kind must be 'sampling', 'selection', or 'vasp'."
    )


def build_campaign_handler(
    campaign_config_path: Path,
    *,
    actor_factory: ActorFactory | None = None,
) -> Any:
    """Validate, snapshot, open the ledger, and construct the staged handler."""
    campaign = load_campaign_config(campaign_config_path)
    workflow = load_remote_workflow_config(campaign.remote_workflow)
    _validate_references(campaign, workflow)
    snapshot_root = campaign.working_directory / "snapshots"
    workflow_snapshot = _snapshot(
        campaign.remote_workflow, snapshot_root / campaign.remote_workflow.name
    )
    for manifest in campaign.iteration_manifests:
        _snapshot(manifest, snapshot_root / "iterations" / manifest.name)

    from remote_handler.workflows.staged_active_learning import (
        Stage,
        StagedActiveLearningHandler,
    )

    ledger = AtomsLedger.open(campaign.ledger)
    archive_iterations = _archive_iterations(campaign.working_directory)
    if actor_factory is None:
        actors_by_stage: dict[str, object] = {}
        actors = []
        for stage in workflow.stages:
            actor = _default_actor_factory(
                stage,
                iteration_manifests=campaign.iteration_manifests,
                recovery_policy=campaign.recovery_policy,
                archive_policy=campaign.archive_policy,
                ledger=ledger,
                campaign_label=campaign.label,
                training_verification=campaign.training_verification,
                actors=actors_by_stage,
                initial_iteration=archive_iterations.get(stage.name, 0),
                foundation_model=_stage_initial_input(
                    stage, workflow, campaign.entry_stage
                ),
            )
            actors.append(actor)
            actors_by_stage[stage.name] = actor
    else:
        actors = [actor_factory(stage) for stage in workflow.stages]
    stages = []
    for config, actor in zip(workflow.stages, actors, strict=True):
        initial_input = _stage_initial_input(
            config, workflow, campaign.entry_stage
        )
        stages.append(
            Stage(
                name=config.name,
                actor=actor,
                combine=config.combine,
                output_extension=config.output_extension,
                initial_input=initial_input,
            )
        )
    handler = StagedActiveLearningHandler(
        stages=stages,
        calchome=campaign.working_directory,
        num_iterations=len(campaign.iteration_manifests),
        entry_stage=campaign.entry_stage,
        exit_stage=campaign.final_stage,
    )
    handler.ledger = ledger  # type: ignore[attr-defined]
    handler.campaign_config = campaign  # type: ignore[attr-defined]
    handler.training_verification = campaign.training_verification  # type: ignore[attr-defined]
    handler.remote_workflow_snapshot = workflow_snapshot  # type: ignore[attr-defined]
    return handler


def _stage_initial_input(
    stage: StageConfig, workflow: RemoteWorkflowConfig, entry_stage: str
) -> Path | None:
    if stage.initial_input is None and stage.name == entry_stage:
        return workflow.initial_model
    return stage.initial_input


def _archive_iterations(working_directory: Path) -> dict[str, int]:
    """Resume archive counters from completed persisted stage outputs."""
    progress_file = working_directory / "AL_progress.json"
    if not progress_file.is_file():
        return {}
    with progress_file.open() as stream:
        progress = json.load(stream)
    outputs = progress.get("outputs", {})
    if not isinstance(outputs, dict):
        return {}
    counts: dict[str, int] = {}
    for stage, iterations in outputs.items():
        if not isinstance(stage, str) or not isinstance(iterations, dict):
            continue
        numeric_iterations = [
            int(iteration)
            for iteration in iterations
            if isinstance(iteration, str) and iteration.isdigit()
        ]
        counts[stage] = max(numeric_iterations, default=-1) + 1
    return counts


def run_campaign(
    campaign_config_path: Path,
    *,
    actor_factory: ActorFactory | None = None,
) -> Any:
    """Run a campaign through remote-handler's persisted progress cursor."""
    handler = build_campaign_handler(
        campaign_config_path, actor_factory=actor_factory
    )
    handler.run()  # type: ignore[attr-defined]
    return handler


def run_campaign_main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for a resumable campaign."""
    import argparse

    parser = argparse.ArgumentParser(description=run_campaign_main.__doc__)
    parser.add_argument("campaign", type=Path)
    args = parser.parse_args(argv)
    run_campaign(args.campaign)
    return 0


__all__ = [
    "ArchivePolicy",
    "CampaignConfig",
    "MaceLoraTrainer",
    "MaceScratchTrainer",
    "RemoteWorkflowConfig",
    "RecoveryPolicy",
    "TrainingVerificationPolicy",
    "StageConfig",
    "build_campaign_handler",
    "load_campaign_config",
    "load_remote_workflow_config",
    "run_campaign",
    "run_campaign_main",
]
