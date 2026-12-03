"""Authored and resolved configuration for the local workflow."""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA_VERSION = 1
RUN_COUNT = 50
MAX_SEED = 2**32 - 1


@dataclass(frozen=True)
class RunIdentity:
    iteration_id: str
    run_id: str


@dataclass(frozen=True)
class RunPaths:
    founder: Path
    evolution_dir: Path
    relaxation_dir: Path


@dataclass(frozen=True)
class ModelConfig:
    path: Path
    device: str
    default_dtype: str


@dataclass(frozen=True)
class GeometryConfig:
    mode: str
    cutoff: float
    bulk_range: tuple[float, float]


@dataclass(frozen=True)
class FounderRunConfig:
    config: Path
    seed: int


@dataclass(frozen=True)
class EvolveRunConfig:
    label: str
    random_seed: int
    step_size: float
    population_size: int | None
    generations: int
    save_nth: int
    loss_threshold: float
    max_resampling_attempts: int
    keep_history: bool


@dataclass(frozen=True)
class RelaxRunConfig:
    fmax: float
    steps: int
    reflect_full_slab: bool
    keep_trajectory: bool


@dataclass(frozen=True)
class ResolvedWorkflowConfig:
    identity: RunIdentity
    paths: RunPaths
    model: ModelConfig
    geometry: GeometryConfig
    founder: FounderRunConfig
    evolve: EvolveRunConfig
    relax: RelaxRunConfig


@dataclass(frozen=True)
class SamplingFounderConfig:
    config: Path


@dataclass(frozen=True)
class SamplingEvolveConfig:
    step_size: float
    population_size: int | None
    generations: int
    loss_threshold: float
    max_resampling_attempts: int


@dataclass(frozen=True)
class RecordingConfig:
    save_nth: int
    keep_history: bool
    keep_trajectory: bool


@dataclass(frozen=True)
class SamplingRelaxConfig:
    fmax: float
    steps: int
    reflect_full_slab: bool


@dataclass(frozen=True)
class SamplingConfig:
    geometry: GeometryConfig
    founder: SamplingFounderConfig
    evolve: SamplingEvolveConfig
    recording: RecordingConfig
    relax: SamplingRelaxConfig


@dataclass(frozen=True)
class ExecutionConfig:
    device: str
    default_dtype: str


@dataclass(frozen=True)
class RunSpec:
    id: str
    founder_seed: int
    evolve_seed: int
    sampling_config: Path | None = None


@dataclass(frozen=True)
class IterationConfig:
    id: str
    master_seed: int
    sampling_config: Path
    output_dir: Path
    label: str
    execution: ExecutionConfig
    runs: tuple[RunSpec, ...]


def resolve_declared_path(config_path: Path, value: object) -> Path:
    """Resolve a path relative to the file in which it was declared."""
    declared = Path(str(value))
    if declared.is_absolute():
        return declared.resolve()
    return (config_path.resolve().parent / declared).resolve()


def _load_toml(path: Path) -> dict[str, Any]:
    with path.open("rb") as stream:
        data = tomllib.load(stream)
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a TOML table.")
    return data


def _section(data: dict[str, Any], name: str) -> dict[str, Any]:
    value = data.get(name)
    if not isinstance(value, dict):
        raise ValueError(f"Missing TOML section [{name}].")
    return value


def _required(section: dict[str, Any], name: str, section_name: str) -> Any:
    if name not in section:
        raise ValueError(f"Missing '{name}' in [{section_name}].")
    return section[name]


def _schema_version(data: dict[str, Any], path: Path) -> None:
    if data.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported schema_version in {path}; expected {SCHEMA_VERSION}."
        )


def _finite_float(value: object, name: str) -> float:
    try:
        result = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number.") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite number.")
    return result


def _positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be a positive integer.")
    if value < 1:
        raise ValueError(f"{name} must be a positive integer.")
    return value


def _boolean(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean.")
    return value


def _contains_key(value: object, forbidden: set[str]) -> str | None:
    if isinstance(value, dict):
        for key, nested in value.items():
            if str(key).lower() in forbidden:
                return str(key)
            found = _contains_key(nested, forbidden)
            if found is not None:
                return found
    elif isinstance(value, list):
        for nested in value:
            found = _contains_key(nested, forbidden)
            if found is not None:
                return found
    return None


def _contains_key_fragment(value: object, fragment: str) -> str | None:
    if isinstance(value, dict):
        for key, nested in value.items():
            if fragment in str(key).lower():
                return str(key)
            found = _contains_key_fragment(nested, fragment)
            if found is not None:
                return found
    elif isinstance(value, list):
        for nested in value:
            found = _contains_key_fragment(nested, fragment)
            if found is not None:
                return found
    return None


def load_sampling_config(path: Path) -> SamplingConfig:
    """Load and validate one reusable sampling protocol."""
    path = path.resolve()
    data = _load_toml(path)
    _schema_version(data, path)
    forbidden = _contains_key_fragment(data, "seed")
    if forbidden is not None:
        raise ValueError(
            f"Sampling configuration cannot contain '{forbidden}'."
        )
    forbidden = _contains_key(
        data,
        {
            "generation",
            "id",
            "label",
            "model",
            "output",
            "output_dir",
            "output_path",
            "resume",
        },
    )
    if forbidden is not None:
        raise ValueError(
            f"Sampling configuration cannot contain '{forbidden}'."
        )

    geometry = _section(data, "geometry")
    founder = _section(data, "founder")
    evolve = _section(data, "evolve")
    recording = _section(data, "recording")
    relax = _section(data, "relax")

    mode = str(geometry.get("mode", "slab"))
    if mode not in {"slab", "bulk"}:
        raise ValueError("geometry.mode must be 'slab' or 'bulk'.")
    if mode == "bulk":
        cutoff = 0.0
        bulk_values = (0.0, 1.0)
    else:
        cutoff = _finite_float(
            _required(geometry, "cutoff", "geometry"), "cutoff"
        )
        if not 0 < cutoff < 1:
            raise ValueError("cutoff must be between 0 and 1.")
        raw_bulk_range = _required(geometry, "bulk_range", "geometry")
        if isinstance(raw_bulk_range, (str, bytes)):
            raise ValueError(
                "bulk_range must contain exactly two finite numbers."
            )
        try:
            parsed_bulk_values = tuple(
                _finite_float(item, "bulk_range")
                for item in raw_bulk_range  # type: ignore[union-attr]
            )
        except TypeError as exc:
            raise ValueError(
                "bulk_range must contain exactly two finite numbers."
            ) from exc
        if (
            len(parsed_bulk_values) != 2
            or parsed_bulk_values[0] >= parsed_bulk_values[1]
        ):
            raise ValueError(
                "bulk_range must contain two increasing finite numbers."
            )
        if not 0 <= parsed_bulk_values[0] < parsed_bulk_values[1] <= 1:
            raise ValueError("bulk_range values must be between 0 and 1.")
        bulk_values = (parsed_bulk_values[0], parsed_bulk_values[1])

    founder_config = resolve_declared_path(
        path, _required(founder, "config", "founder")
    )

    population_raw = _required(evolve, "population_size", "evolve")
    if population_raw is None:
        population_size = None
    else:
        population_size = _positive_int(population_raw, "population_size")
    generations = _positive_int(
        _required(evolve, "generations", "evolve"), "generations"
    )
    max_attempts = _positive_int(
        _required(evolve, "max_resampling_attempts", "evolve"),
        "max_resampling_attempts",
    )
    save_nth = _positive_int(
        _required(recording, "save_nth", "recording"), "save_nth"
    )
    steps = _positive_int(_required(relax, "steps", "relax"), "steps")
    fmax = _finite_float(_required(relax, "fmax", "relax"), "fmax")
    if fmax <= 0:
        raise ValueError("fmax must be greater than zero.")

    return SamplingConfig(
        geometry=GeometryConfig(
            mode=mode, cutoff=cutoff, bulk_range=bulk_values
        ),
        founder=SamplingFounderConfig(config=founder_config),
        evolve=SamplingEvolveConfig(
            step_size=_finite_float(
                _required(evolve, "step_size", "evolve"), "step_size"
            ),
            population_size=population_size,
            generations=generations,
            loss_threshold=_finite_float(
                _required(evolve, "loss_threshold", "evolve"), "loss_threshold"
            ),
            max_resampling_attempts=max_attempts,
        ),
        recording=RecordingConfig(
            save_nth=save_nth,
            keep_history=_boolean(
                _required(recording, "keep_history", "recording"),
                "keep_history",
            ),
            keep_trajectory=_boolean(
                _required(recording, "keep_trajectory", "recording"),
                "keep_trajectory",
            ),
        ),
        relax=SamplingRelaxConfig(
            fmax=fmax,
            steps=steps,
            reflect_full_slab=_boolean(
                _required(relax, "reflect_full_slab", "relax"),
                "reflect_full_slab",
            ),
        ),
    )


def _seed(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer seed.")
    if not 0 <= value <= MAX_SEED:
        raise ValueError(f"{name} is outside the accepted RNG range.")
    return value


def _run_id(value: object, name: str = "run id") -> str:
    result = str(value)
    if not result or result in {".", ".."} or Path(result).name != result:
        raise ValueError(f"{name} must be a non-empty directory name.")
    return result


def load_iteration_config(
    path: Path,
    *,
    expected_run_count: int | None = RUN_COUNT,
) -> IterationConfig:
    """Load and validate one iteration manifest."""
    path = path.resolve()
    data = _load_toml(path)
    _schema_version(data, path)
    iteration = _section(data, "iteration")
    execution = _section(data, "execution")
    raw_runs = data.get("runs")
    if not isinstance(raw_runs, list):
        raise ValueError("iteration.toml must contain [[runs]] entries.")
    if expected_run_count is not None and len(raw_runs) != expected_run_count:
        raise ValueError(
            f"iteration.toml must contain exactly {expected_run_count} runs."
        )
    if not raw_runs:
        raise ValueError("iteration.toml must contain at least one run.")

    iteration_id = str(_required(iteration, "id", "iteration"))
    if not iteration_id:
        raise ValueError("Iteration ID must not be empty.")
    master_seed = _seed(
        _required(iteration, "master_seed", "iteration"), "master_seed"
    )
    sampling_config = resolve_declared_path(
        path, _required(iteration, "sampling_config", "iteration")
    )
    if "model" in iteration:
        raise ValueError(
            "Iteration manifests are model-free; put the current model in "
            "the run-resolution input."
        )
    output_dir = resolve_declared_path(
        path, _required(iteration, "output_dir", "iteration")
    )
    if not sampling_config.is_file():
        raise ValueError(f"Sampling config does not exist: {sampling_config}")

    runs: list[RunSpec] = []
    for index, raw_run in enumerate(raw_runs):
        if not isinstance(raw_run, dict):
            raise ValueError(f"Run {index} must be a TOML table.")
        run_id = _run_id(_required(raw_run, "id", f"runs[{index}]"))
        run_sampling_config: Path | None = None
        if "sampling_config" in raw_run:
            run_sampling_config = resolve_declared_path(
                path, raw_run["sampling_config"]
            )
            if not run_sampling_config.is_file():
                raise ValueError(
                    "Sampling config does not exist: "
                    f"{run_sampling_config}"
                )
        runs.append(
            RunSpec(
                id=run_id,
                founder_seed=_seed(
                    _required(raw_run, "founder_seed", f"runs[{index}]"),
                    "founder_seed",
                ),
                evolve_seed=_seed(
                    _required(raw_run, "evolve_seed", f"runs[{index}]"),
                    "evolve_seed",
                ),
                sampling_config=run_sampling_config,
            )
        )
    if len({run.id for run in runs}) != len(runs):
        raise ValueError("Run IDs must be unique.")
    founder_seeds = {run.founder_seed for run in runs}
    evolve_seeds = {run.evolve_seed for run in runs}
    if len(founder_seeds) != len(runs):
        raise ValueError("Founder seeds must be unique.")
    if len(evolve_seeds) != len(runs):
        raise ValueError("Evolution seeds must be unique.")
    if founder_seeds & evolve_seeds:
        raise ValueError(
            "A seed is reused across founder and evolution domains."
        )

    return IterationConfig(
        id=iteration_id,
        master_seed=master_seed,
        sampling_config=sampling_config,
        output_dir=output_dir,
        label=str(_required(iteration, "label", "iteration")),
        execution=ExecutionConfig(
            device=str(_required(execution, "device", "execution")),
            default_dtype=str(
                _required(execution, "default_dtype", "execution")
            ),
        ),
        runs=tuple(runs),
    )


def resolve_run_config(
    *,
    sampling: SamplingConfig,
    iteration: IterationConfig,
    run: RunSpec,
    current_model_path: Path,
) -> ResolvedWorkflowConfig:
    """Resolve one authored run into one immutable execution config."""
    current_model_path = current_model_path.resolve()
    if not current_model_path.is_file():
        raise ValueError(f"Model does not exist: {current_model_path}")
    run_dir = iteration.output_dir / run.id
    return ResolvedWorkflowConfig(
        identity=RunIdentity(iteration_id=iteration.id, run_id=run.id),
        paths=RunPaths(
            founder=run_dir / "founder.POSCAR",
            evolution_dir=run_dir / "evolution",
            relaxation_dir=run_dir / "relaxation",
        ),
        model=ModelConfig(
            path=current_model_path,
            device=iteration.execution.device,
            default_dtype=iteration.execution.default_dtype,
        ),
        geometry=sampling.geometry,
        founder=FounderRunConfig(
            config=sampling.founder.config,
            seed=run.founder_seed,
        ),
        evolve=EvolveRunConfig(
            label=iteration.label,
            random_seed=run.evolve_seed,
            step_size=sampling.evolve.step_size,
            population_size=sampling.evolve.population_size,
            generations=sampling.evolve.generations,
            save_nth=sampling.recording.save_nth,
            loss_threshold=sampling.evolve.loss_threshold,
            max_resampling_attempts=sampling.evolve.max_resampling_attempts,
            keep_history=sampling.recording.keep_history,
        ),
        relax=RelaxRunConfig(
            fmax=sampling.relax.fmax,
            steps=sampling.relax.steps,
            reflect_full_slab=sampling.relax.reflect_full_slab,
            keep_trajectory=sampling.recording.keep_trajectory,
        ),
    )


def resolve_run_from_iteration(
    iteration_config_path: Path,
    *,
    run_id: str,
    current_model_path: Path,
    expected_run_count: int | None = None,
) -> ResolvedWorkflowConfig:
    """Load both authored configs, select a run, and resolve it."""
    iteration = load_iteration_config(
        iteration_config_path, expected_run_count=expected_run_count
    )
    try:
        run = next(run for run in iteration.runs if run.id == run_id)
    except StopIteration as exc:
        raise ValueError(f"Unknown run ID: {run_id}") from exc
    sampling = load_sampling_config(run.sampling_config or iteration.sampling_config)
    return resolve_run_config(
        sampling=sampling,
        iteration=iteration,
        run=run,
        current_model_path=current_model_path,
    )


def _relative_path(value: Path, relative_to: Path) -> str:
    value = value.resolve()
    return str(Path(os.path.relpath(value, relative_to.resolve())))


def resolved_config_to_dict(
    config: ResolvedWorkflowConfig,
    *,
    relative_to: Path,
) -> dict[str, object]:
    """Convert a resolved config to its explicit TOML representation."""
    return {
        "schema_version": SCHEMA_VERSION,
        "run": {
            "iteration_id": config.identity.iteration_id,
            "run_id": config.identity.run_id,
        },
        "paths": {
            "founder": _relative_path(config.paths.founder, relative_to),
            "evolution_dir": _relative_path(
                config.paths.evolution_dir, relative_to
            ),
            "relaxation_dir": _relative_path(
                config.paths.relaxation_dir, relative_to
            ),
        },
        "model": {
            "path": _relative_path(config.model.path, relative_to),
            "device": config.model.device,
            "default_dtype": config.model.default_dtype,
        },
        "geometry": {
            "mode": config.geometry.mode,
            "cutoff": config.geometry.cutoff,
            "bulk_range": list(config.geometry.bulk_range),
        },
        "founder": {
            "config": _relative_path(config.founder.config, relative_to),
            "seed": config.founder.seed,
        },
        "evolve": {
            "label": config.evolve.label,
            "random_seed": config.evolve.random_seed,
            "step_size": config.evolve.step_size,
            "population_size": config.evolve.population_size,
            "generations": config.evolve.generations,
            "save_nth": config.evolve.save_nth,
            "loss_threshold": config.evolve.loss_threshold,
            "max_resampling_attempts": config.evolve.max_resampling_attempts,
            "keep_history": config.evolve.keep_history,
        },
        "relax": {
            "fmax": config.relax.fmax,
            "steps": config.relax.steps,
            "reflect_full_slab": config.relax.reflect_full_slab,
            "keep_trajectory": config.relax.keep_trajectory,
        },
    }


def _toml_value(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return ""  # None is handled by the table writer.
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, list):
        return "[" + ", ".join(_toml_value(item) for item in value) + "]"
    raise TypeError(f"Unsupported TOML value: {value!r}")


def _serialize_table(table: dict[str, object], prefix: str = "") -> list[str]:
    lines: list[str] = []
    scalar_items = [
        (key, value)
        for key, value in table.items()
        if not isinstance(value, dict) and value is not None
    ]
    nested_items = [
        (key, value) for key, value in table.items() if isinstance(value, dict)
    ]
    for key, value in scalar_items:
        lines.append(f"{key} = {_toml_value(value)}")
    for key, value in nested_items:
        if lines:
            lines.append("")
        section = f"{prefix}.{key}" if prefix else key
        lines.append(f"[{section}]")
        lines.extend(_serialize_table(value, section))  # type: ignore[arg-type]
    return lines


def append_iteration_runs(
    path: Path,
    *,
    count: int,
) -> Path:
    """Append explicit ``[[runs]]`` entries to an existing iteration TOML."""
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError("count must be a positive integer.")

    data = _load_toml(path)
    _schema_version(data, path)
    iteration = _section(data, "iteration")
    _section(data, "execution")
    master_seed = _seed(
        _required(iteration, "master_seed", "iteration"), "master_seed"
    )
    raw_runs = data.get("runs", [])
    if not isinstance(raw_runs, list):
        raise ValueError("iteration.toml must contain [[runs]] entries.")
    existing_ids = {
        str(run["id"])
        for run in raw_runs
        if isinstance(run, dict) and "id" in run
    }
    used_seeds = {
        int(run[key])
        for run in raw_runs
        if isinstance(run, dict)
        for key in ("founder_seed", "evolve_seed")
        if key in run
    }

    rng = np.random.default_rng(master_seed)
    runs: list[tuple[str, int, int]] = []
    next_index = len(raw_runs)
    while len(runs) < count:
        founder_seed = int(rng.integers(0, MAX_SEED + 1))
        evolve_seed = int(rng.integers(0, MAX_SEED + 1))
        if founder_seed == evolve_seed:
            continue
        if founder_seed in used_seeds or evolve_seed in used_seeds:
            continue
        run_id = f"run_{next_index:03d}"
        next_index += 1
        if run_id in existing_ids:
            continue
        existing_ids.add(run_id)
        used_seeds.update((founder_seed, evolve_seed))
        runs.append((run_id, founder_seed, evolve_seed))

    original = path.read_text()
    separator = "" if original.endswith("\n") else "\n"
    blocks = "".join(
        "\n[[runs]]\n"
        f"id = {json.dumps(run_id)}\n"
        f"founder_seed = {founder_seed}\n"
        f"evolve_seed = {evolve_seed}\n"
        for run_id, founder_seed, evolve_seed in runs
    )
    contents = original + separator + blocks

    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary_path = Path(stream.name)
            stream.write(contents)
        load_iteration_config(temporary_path, expected_run_count=None)
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return path


def _campaign_iterations(data: dict[str, Any], path: Path) -> list[str]:
    campaign = _section(data, "campaign")
    raw = campaign.get("iteration_manifests")
    if (
        not isinstance(raw, list)
        or not raw
        or not all(isinstance(item, str) for item in raw)
    ):
        raise ValueError(
            "[iteration_manifests] in "
            f"{path} must be a non-empty list of manifest paths."
        )
    return list(raw)


def _iteration_number(iteration_id: str) -> int:
    match = re.fullmatch(r"iteration_(\d+)", iteration_id)
    if match is None:
        raise ValueError(
            "Iteration IDs must use the iteration_NNN form for campaign growth."
        )
    return int(match.group(1))


def add_iteration(
    campaign_config_path: Path,
    *,
    runs: int,
) -> Path:
    """Create and register the next deterministic model-free iteration."""
    campaign_config_path = campaign_config_path.resolve()
    if isinstance(runs, bool) or not isinstance(runs, int) or runs < 1:
        raise ValueError("runs must be a positive integer.")
    data = _load_toml(campaign_config_path)
    _schema_version(data, campaign_config_path)
    raw_manifest_paths = _campaign_iterations(data, campaign_config_path)
    manifest_paths = [
        resolve_declared_path(campaign_config_path, value)
        for value in raw_manifest_paths
    ]
    first = manifest_paths[0]
    first_config = load_iteration_config(first, expected_run_count=None)
    first_number = _iteration_number(first_config.id)
    if first_number != 0:
        raise ValueError("The first campaign iteration must be iteration_000.")
    next_number = len(manifest_paths)
    next_id = f"iteration_{next_number:03d}"
    if any(
        _iteration_number(
            load_iteration_config(path, expected_run_count=None).id
        )
        == next_number
        for path in manifest_paths
    ):
        raise FileExistsError(f"Campaign already contains {next_id}.")
    master_seed = first_config.master_seed + next_number
    if master_seed > MAX_SEED:
        raise ValueError("Derived master_seed exceeds the accepted RNG range.")

    filename = (
        f"{first.stem}-{next_number:03d}.toml"
        if first.stem.startswith("iteration.")
        else f"{next_id}.toml"
    )
    new_path = first.parent / filename
    if new_path.exists():
        raise FileExistsError(f"Iteration manifest already exists: {new_path}")
    sampling = _relative_path(first_config.sampling_config, new_path.parent)
    output_dir = first_config.output_dir.parent / next_id
    output = _relative_path(output_dir, new_path.parent)
    rng = np.random.default_rng(master_seed)
    generated: list[tuple[int, int]] = []
    used: set[int] = set()
    while len(generated) < runs:
        founder_seed = int(rng.integers(0, MAX_SEED + 1))
        evolve_seed = int(rng.integers(0, MAX_SEED + 1))
        if (
            founder_seed == evolve_seed
            or founder_seed in used
            or evolve_seed in used
        ):
            continue
        used.update((founder_seed, evolve_seed))
        generated.append((founder_seed, evolve_seed))

    lines = [
        "schema_version = 1",
        "",
        "[iteration]",
        f"id = {json.dumps(next_id)}",
        f"master_seed = {master_seed}",
        f"sampling_config = {json.dumps(sampling)}",
        f"output_dir = {json.dumps(output)}",
        f"label = {json.dumps(first_config.label)}",
        "",
        "[execution]",
        f"device = {json.dumps(first_config.execution.device)}",
        f"default_dtype = {json.dumps(first_config.execution.default_dtype)}",
    ]
    for index, (founder_seed, evolve_seed) in enumerate(generated):
        lines.extend(
            [
                "",
                "[[runs]]",
                f"id = {json.dumps(f'run_{index:03d}')}",
                f"founder_seed = {founder_seed}",
                f"evolve_seed = {evolve_seed}",
            ]
        )
    new_path.parent.mkdir(parents=True, exist_ok=True)
    new_path.write_text("\n".join(lines) + "\n")

    campaign_text = campaign_config_path.read_text()
    encoded = (
        "["
        + ", ".join(
            json.dumps(item)
            for item in (
                *raw_manifest_paths,
                _relative_path(new_path, campaign_config_path.parent),
            )
        )
        + "]"
    )
    section_match = re.search(
        r"(?ms)^\[campaign\]\s*(.*?)(?=^\[|\Z)", campaign_text
    )
    if section_match is None:
        raise ValueError(
            f"Missing [campaign] section in {campaign_config_path}."
        )
    section = section_match.group(0)
    updated_section, replacements = re.subn(
        r"(?m)^iteration_manifests\s*=.*$",
        f"iteration_manifests = {encoded}",
        section,
        count=1,
    )
    if replacements != 1:
        raise ValueError("Missing iteration_manifests in [campaign] section.")
    campaign_config_path.write_text(
        campaign_text[: section_match.start()]
        + updated_section
        + campaign_text[section_match.end() :]
    )
    return new_path


def add_iteration_main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for deterministic campaign iteration growth."""
    import argparse

    parser = argparse.ArgumentParser(description=add_iteration_main.__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("--runs", type=int, required=True)
    args = parser.parse_args(argv)
    add_iteration(args.campaign, runs=args.runs)
    return 0


def add_runs_main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for appending generated runs to an iteration TOML."""
    import argparse

    parser = argparse.ArgumentParser(description=add_runs_main.__doc__)
    parser.add_argument("iteration", type=Path)
    parser.add_argument("--count", "--runs", type=int, required=True)
    args = parser.parse_args(argv)
    append_iteration_runs(
        args.iteration,
        count=args.count,
    )
    return 0


def write_resolved_config(config: ResolvedWorkflowConfig, path: Path) -> Path:
    """Serialize one resolved run as TOML without overwriting it."""
    path = path.resolve()
    if path.exists():
        raise FileExistsError(f"Resolved config already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    data = resolved_config_to_dict(config, relative_to=path.parent)
    # Keep the writer explicit and avoid a TOML dependency for this narrow schema.
    path.write_text("\n".join(_serialize_table(data)) + "\n")
    return path


def _validate_resolved_paths(
    config: ResolvedWorkflowConfig, path: Path
) -> None:
    run_dir = config.paths.founder.parent
    if run_dir.name != config.identity.run_id:
        raise ValueError("run_id and run directory naming are inconsistent.")
    if config.paths.founder.name != "founder.POSCAR":
        raise ValueError("Resolved founder path must be named founder.POSCAR.")
    if config.paths.evolution_dir != run_dir / "evolution":
        raise ValueError("Evolution path must be inside the run directory.")
    if config.paths.relaxation_dir != run_dir / "relaxation":
        raise ValueError("Relaxation path must be inside the run directory.")
    if (
        len(
            {
                config.paths.founder,
                config.paths.evolution_dir,
                config.paths.relaxation_dir,
            }
        )
        != 3
    ):
        raise ValueError(
            "Resolved founder, evolution, and relaxation paths collide."
        )
    if not config.model.path.is_file():
        raise ValueError(f"Model does not exist: {config.model.path}")
    if not config.founder.config.is_file():
        raise ValueError(
            f"Founder config does not exist: {config.founder.config}"
        )
    if (
        _contains_key(_load_toml(path), {"generation", "resume", "runs"})
        is not None
    ):
        raise ValueError(
            "Resolved config cannot contain runtime overrides or a run list."
        )


def load_resolved_workflow_config(path: Path) -> ResolvedWorkflowConfig:
    """Load and validate one already-resolved run configuration."""
    path = path.resolve()
    data = _load_toml(path)
    _schema_version(data, path)
    identity = _section(data, "run")
    paths = _section(data, "paths")
    model = _section(data, "model")
    geometry = _section(data, "geometry")
    founder = _section(data, "founder")
    evolve = _section(data, "evolve")
    relax = _section(data, "relax")
    population_size_raw = evolve.get("population_size")

    mode = str(geometry.get("mode", "slab"))
    if mode not in {"slab", "bulk"}:
        raise ValueError("geometry.mode must be 'slab' or 'bulk'.")
    if mode == "bulk":
        cutoff = 0.0
        bulk_range = (0.0, 1.0)
    else:
        cutoff = _finite_float(
            _required(geometry, "cutoff", "geometry"), "cutoff"
        )
        parsed_bulk_range = tuple(
            _finite_float(item, "bulk_range")
            for item in _required(geometry, "bulk_range", "geometry")
        )  # type: ignore[arg-type]
        if (
            len(parsed_bulk_range) != 2
            or not 0 <= parsed_bulk_range[0] < parsed_bulk_range[1] <= 1
        ):
            raise ValueError("bulk_range values must be between 0 and 1.")
        bulk_range = (parsed_bulk_range[0], parsed_bulk_range[1])
    config = ResolvedWorkflowConfig(
        identity=RunIdentity(
            iteration_id=str(_required(identity, "iteration_id", "run")),
            run_id=_run_id(_required(identity, "run_id", "run")),
        ),
        paths=RunPaths(
            founder=resolve_declared_path(
                path, _required(paths, "founder", "paths")
            ),
            evolution_dir=resolve_declared_path(
                path, _required(paths, "evolution_dir", "paths")
            ),
            relaxation_dir=resolve_declared_path(
                path, _required(paths, "relaxation_dir", "paths")
            ),
        ),
        model=ModelConfig(
            path=resolve_declared_path(
                path, _required(model, "path", "model")
            ),
            device=str(_required(model, "device", "model")),
            default_dtype=str(_required(model, "default_dtype", "model")),
        ),
        geometry=GeometryConfig(
            mode=mode,
            cutoff=cutoff,
            bulk_range=bulk_range,
        ),
        founder=FounderRunConfig(
            config=resolve_declared_path(
                path, _required(founder, "config", "founder")
            ),
            seed=_seed(_required(founder, "seed", "founder"), "founder seed"),
        ),
        evolve=EvolveRunConfig(
            label=str(_required(evolve, "label", "evolve")),
            random_seed=_seed(
                _required(evolve, "random_seed", "evolve"), "evolution seed"
            ),
            step_size=_finite_float(
                _required(evolve, "step_size", "evolve"), "step_size"
            ),
            population_size=(
                None
                if population_size_raw is None
                else _positive_int(population_size_raw, "population_size")
            ),
            generations=_positive_int(
                _required(evolve, "generations", "evolve"), "generations"
            ),
            save_nth=_positive_int(
                _required(evolve, "save_nth", "evolve"), "save_nth"
            ),
            loss_threshold=_finite_float(
                _required(evolve, "loss_threshold", "evolve"), "loss_threshold"
            ),
            max_resampling_attempts=_positive_int(
                _required(evolve, "max_resampling_attempts", "evolve"),
                "max_resampling_attempts",
            ),
            keep_history=_boolean(
                _required(evolve, "keep_history", "evolve"), "keep_history"
            ),
        ),
        relax=RelaxRunConfig(
            fmax=_finite_float(_required(relax, "fmax", "relax"), "fmax"),
            steps=_positive_int(_required(relax, "steps", "relax"), "steps"),
            reflect_full_slab=_boolean(
                _required(relax, "reflect_full_slab", "relax"),
                "reflect_full_slab",
            ),
            keep_trajectory=_boolean(
                _required(relax, "keep_trajectory", "relax"),
                "keep_trajectory",
            ),
        ),
    )
    if not config.identity.iteration_id:
        raise ValueError("Iteration ID must not be empty.")
    if config.geometry.mode != "bulk" and not 0 < config.geometry.cutoff < 1:
        raise ValueError("cutoff must be between 0 and 1.")
    if len(config.geometry.bulk_range) != 2:
        raise ValueError("bulk_range must contain exactly two values.")
    if config.geometry.bulk_range[0] >= config.geometry.bulk_range[1]:
        raise ValueError("bulk_range must contain two increasing values.")
    if config.relax.fmax <= 0:
        raise ValueError("fmax must be greater than zero.")
    _validate_resolved_paths(config, path)
    return config


def prepare_iteration_runs(
    iteration_config_path: Path,
    *,
    current_model_path: Path,
    run_ids: Sequence[str] | None = None,
    overwrite: bool = False,
    expected_run_count: int | None = None,
) -> tuple[Path, ...]:
    """Resolve selected runs and write each run's resolved.toml.

    Each run uses its own ``sampling_config`` when the manifest declares one
    (allowing different runs within one iteration to draw from different
    founder stoichiometries), falling back to the iteration-wide default
    otherwise.
    """
    iteration = load_iteration_config(
        iteration_config_path, expected_run_count=expected_run_count
    )
    sampling_by_path: dict[Path, SamplingConfig] = {}

    def _sampling_for(run: RunSpec) -> SamplingConfig:
        sampling_path = run.sampling_config or iteration.sampling_config
        if sampling_path not in sampling_by_path:
            sampling_by_path[sampling_path] = load_sampling_config(
                sampling_path
            )
        return sampling_by_path[sampling_path]

    requested = None if run_ids is None else set(run_ids)
    known = {run.id for run in iteration.runs}
    if requested is not None:
        unknown = requested - known
        if unknown:
            raise ValueError(f"Unknown run IDs: {', '.join(sorted(unknown))}")
    resolved_runs: list[tuple[ResolvedWorkflowConfig, Path]] = []
    for run in iteration.runs:
        if requested is not None and run.id not in requested:
            continue
        resolved = resolve_run_config(
            sampling=_sampling_for(run),
            iteration=iteration,
            run=run,
            current_model_path=current_model_path,
        )
        resolved_path = iteration.output_dir / run.id / "resolved.toml"
        if resolved_path.exists() and not overwrite:
            raise FileExistsError(
                f"Resolved config already exists: {resolved_path}"
            )
        resolved_runs.append((resolved, resolved_path))

    paths: list[Path] = []
    for resolved, resolved_path in resolved_runs:
        if resolved_path.exists():
            resolved_path.unlink()
        paths.append(write_resolved_config(resolved, resolved_path))
    return tuple(paths)


def prepare_iteration_runs_main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for preparing resolved iteration run configurations."""
    import argparse

    parser = argparse.ArgumentParser(
        description=prepare_iteration_runs_main.__doc__
    )
    parser.add_argument("iteration", type=Path)
    parser.add_argument("--current-model", type=Path, required=True)
    parser.add_argument(
        "--run-id",
        dest="run_ids",
        action="append",
        help="Prepare only this run ID; repeat for multiple run IDs.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing resolved run configurations.",
    )
    parser.add_argument("--expected-run-count", type=int, default=None)
    args = parser.parse_args(argv)
    prepare_iteration_runs(
        args.iteration,
        current_model_path=args.current_model,
        run_ids=args.run_ids,
        overwrite=args.overwrite,
        expected_run_count=args.expected_run_count,
    )
    return 0
