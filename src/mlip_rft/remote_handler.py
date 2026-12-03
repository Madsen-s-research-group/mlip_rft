"""Remote-handler sampler for independent CMA-ES role-triple tasks."""

from __future__ import annotations

import json
import re
import shutil
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Protocol

from ase.io import read
from remote_handler.core.cluster_config import ClusterConfig
from remote_handler.core.file_handler import RemoteFileSystem
from remote_handler.core.tasks import (
    ArrayScriptTask,
    DictJSON,
    SingleScriptTask,
)

from mlip_rft.workflow_config import (
    FounderRunConfig,
    ModelConfig,
    ResolvedWorkflowConfig,
    RunPaths,
    load_iteration_config,
    load_resolved_workflow_config,
    prepare_iteration_runs,
    write_resolved_config,
)


class CmaesArrayTask(Protocol):
    """Minimal array-task seam used by the sampler and deterministic fakes."""

    def submit(self) -> None: ...

    def collect_results(self) -> list[Path]: ...


def _copy_founder_inputs(
    config: ResolvedWorkflowConfig, destination: Path, assets: Path
) -> Path:
    source = config.founder.config
    contents = source.read_text()
    bulk_match = re.search(r'(?m)^bulk_cell\s*=\s*"([^"]+)"\s*$', contents)
    if bulk_match is None:
        raise ValueError(f"Founder config has no string bulk_cell: {source}")
    bulk = Path(bulk_match.group(1))
    if not bulk.is_absolute():
        bulk = source.parent / bulk
    if not bulk.is_file():
        raise FileNotFoundError(bulk)
    assets.mkdir()
    bundled_bulk = assets / bulk.name
    shutil.copy2(bulk, bundled_bulk)
    destination.write_text(
        contents[: bulk_match.start(1)]
        + f"assets/{bulk.name}"
        + contents[bulk_match.end(1) :]
    )
    return bundled_bulk


class CmaesRoleTripleTask:
    """Run one resolved CMA-ES configuration through a remote-handler task."""

    def __init__(
        self,
        config: ResolvedWorkflowConfig,
        *,
        remote_fs: RemoteFileSystem,
        cluster_config: ClusterConfig,
        remote_savepath: Path,
        loop_time: float = 30.0,
        n_processors: int = 1,
        single_task_factory: Callable[
            ..., SingleScriptTask
        ] = SingleScriptTask,
    ) -> None:
        self.config = config
        self.remote_fs = remote_fs
        self.cluster_config = cluster_config
        self.remote_savepath = Path(remote_savepath)
        self.loop_time = loop_time
        self.n_processors = n_processors
        self.single_task_factory = single_task_factory
        self.output: Path | None = None
        self._bundle_directory: tempfile.TemporaryDirectory[str] | None = None
        self.task: SingleScriptTask | None = None

    def submit(self) -> None:
        if self.task is None:
            raise RuntimeError("CMA-ES task was not prepared.")
        self.task.submit()
        if not self.task.finish_check():
            raise RuntimeError(
                f"CMA-ES task did not finish successfully: {self.task.calcdir}"
            )
        self.task.collect_results()
        self.output = (
            self.config.paths.relaxation_dir.parent
            / "remote-results"
            / "bundle"
            / "cmaes_role_triple.extxyz"
        )

    def prepare(self) -> None:
        if self.task is not None:
            raise RuntimeError("CMA-ES task has already been prepared.")
        bundle, input_file = self._create_bundle()
        jobname = "cmaes-" + re.sub(
            r"[^a-zA-Z0-9_-]+",
            "-",
            f"{self.config.identity.iteration_id}-{self.config.identity.run_id}",
        )
        local_results = (
            self.config.paths.relaxation_dir.parent / "remote-results"
        )
        self.task = self.single_task_factory(
            script_file=Path(__file__).with_name("remote_role_triple.py"),
            input_file=input_file,
            local_savepath=local_results,
            cluster_config=self.cluster_config,
            remote_fs=self.remote_fs,
            remote_savepath=self.remote_savepath,
            jobname=jobname,
            logfile="cmaes-role-triple.log",
            n_processors=self.n_processors,
            loop_time=self.loop_time,
        )
        self.task.allocate_data()
        self.task.copy_path(bundle)

    def _create_bundle(self) -> tuple[Path, Path]:
        self._bundle_directory = tempfile.TemporaryDirectory(
            prefix=f"cmaes-{self.config.identity.run_id}-"
        )
        root = Path(self._bundle_directory.name)
        bundle = root / "bundle"
        bundle.mkdir()
        model = bundle / self.config.model.path.name
        if self.config.model.path.is_dir():
            shutil.copytree(self.config.model.path, model)
        else:
            shutil.copy2(self.config.model.path, model)
        founder_config = bundle / "founder.toml"
        _copy_founder_inputs(self.config, founder_config, bundle / "assets")
        bundled = replace(
            self.config,
            paths=RunPaths(
                founder=bundle / "founder.POSCAR",
                evolution_dir=bundle / "evolution",
                relaxation_dir=bundle / "relaxation",
            ),
            model=ModelConfig(
                model,
                self.config.model.device,
                self.config.model.default_dtype,
            ),
            founder=FounderRunConfig(founder_config, self.config.founder.seed),
        )
        write_resolved_config(bundled, bundle / "resolved.toml")
        input_file = root / "input.json"
        input_file.write_text(json.dumps({"config": "bundle/resolved.toml"}))
        return bundle, input_file

    def collect_results(self) -> Path:
        if self.output is None:
            raise RuntimeError("Cannot collect a task that was not submitted.")
        return self.output


class CmaesRoleTripleArrayTask:
    """Run resolved CMA-ES role triples through one Slurm array job."""

    def __init__(
        self,
        configs: Sequence[ResolvedWorkflowConfig],
        *,
        remote_fs: RemoteFileSystem,
        cluster_config: ClusterConfig,
        remote_savepath: Path,
        loop_time: float = 300.0,
        n_processors: int = 1,
        num_parallel: int = 8,
        array_task_factory: Callable[..., ArrayScriptTask] = ArrayScriptTask,
    ) -> None:
        if not configs:
            raise ValueError("CMA-ES array tasks require at least one run.")
        self.configs = tuple(configs)
        self.remote_fs = remote_fs
        self.cluster_config = cluster_config
        self.remote_savepath = Path(remote_savepath)
        self.loop_time = loop_time
        self.n_processors = n_processors
        self.num_parallel = num_parallel
        self.array_task_factory = array_task_factory
        self._bundle_directory: tempfile.TemporaryDirectory[str] | None = None
        self.task: ArrayScriptTask | None = None
        self.outputs: list[Path] | None = None

    def prepare(self) -> None:
        if self.task is not None:
            raise RuntimeError("CMA-ES array task has already been prepared.")
        self._bundle_directory = tempfile.TemporaryDirectory(
            prefix="cmaes-array-"
        )
        root = Path(self._bundle_directory.name)
        inputs: list[DictJSON] = []
        for index, config in enumerate(self.configs):
            bundle = root / "calcdirs" / str(index) / "bundle"
            self._create_bundle(config, bundle, root / config.model.path.name)
            inputs.append(
                DictJSON(
                    content={"config": "bundle/resolved.toml"},
                    filename="input.json",
                    remote_fs=self.remote_fs,
                )
            )
        local_results = (
            self.configs[0].paths.relaxation_dir.parent.parent
            / "remote-array-results"
        )
        jobname = "cmaes-" + re.sub(
            r"[^a-zA-Z0-9_-]+", "-", self.configs[0].identity.iteration_id
        )
        self.task = self.array_task_factory(
            python_script_file=Path(__file__).with_name(
                "remote_role_triple.py"
            ),
            individual_ressources=[inputs],
            shared_ressources=[self.configs[0].model.path],
            local_savepath=local_results,
            cluster_config=self.cluster_config,
            remote_fs=self.remote_fs,
            remote_savepath=self.remote_savepath,
            jobname=jobname,
            logfile="cmaes-role-triple.log",
            n_processors=self.n_processors,
            num_parallel=self.num_parallel,
            loop_time=self.loop_time,
        )
        self.task.allocate_data()
        for index, _config in enumerate(self.configs):
            bundle = root / "calcdirs" / str(index) / "bundle"
            self.remote_fs.put_dir(
                bundle, self.task.calcdir / str(index) / "bundle"
            )

    def submit(self) -> None:
        if self.task is None:
            raise RuntimeError("CMA-ES array task was not prepared.")
        self.task.submit()
        # submit() waits for Slurm, so collect logs and partial outputs first.
        self.task.collect_results()
        if not self.task.finish_check():
            calcpaths = getattr(self.task, "all_calcpaths", ())
            unfinished = [
                config.identity.run_id
                for config, calcpath in zip(
                    self.configs, calcpaths, strict=False
                )
                if not self.remote_fs.exists(
                    Path(calcpath) / "is_finished.info"
                )
            ]
            if not unfinished:
                unfinished = [
                    config.identity.run_id for config in self.configs
                ]
            raise RuntimeError(
                "CMA-ES array did not finish successfully; missing completion "
                f"markers for: {', '.join(unfinished)}."
            )
        root = self.task.local_savepath / "calcdirs"
        outputs: list[Path] = []
        for index, config in enumerate(self.configs):
            artifact = (
                root
                / str(index)
                / "bundle"
                / config.identity.run_id
                / "cmaes_role_triple.extxyz"
            )
            if not artifact.is_file():
                raise RuntimeError(
                    f"CMA-ES run {config.identity.run_id} did not produce {artifact}."
                )
            frames = read(artifact, index=":")
            if len(frames) != 3:
                raise RuntimeError(
                    f"CMA-ES run {config.identity.run_id} returned {len(frames)} "
                    "frames; expected 3."
                )
            outputs.append(artifact)
        self.outputs = outputs

    def collect_results(self) -> list[Path]:
        if self.outputs is None:
            raise RuntimeError(
                "Cannot collect a CMA-ES array before submission."
            )
        return self.outputs

    def _create_bundle(
        self,
        config: ResolvedWorkflowConfig,
        bundle: Path,
        shared_model: Path,
    ) -> None:
        bundle.mkdir(parents=True)
        founder_config = bundle / "founder.toml"
        _copy_founder_inputs(config, founder_config, bundle / "assets")
        run_directory = bundle / config.identity.run_id
        bundled = replace(
            config,
            paths=RunPaths(
                founder=run_directory / "founder.POSCAR",
                evolution_dir=run_directory / "evolution",
                relaxation_dir=run_directory / "relaxation",
            ),
            model=ModelConfig(
                shared_model,
                config.model.device,
                config.model.default_dtype,
            ),
            founder=FounderRunConfig(founder_config, config.founder.seed),
        )
        write_resolved_config(bundled, bundle / "resolved.toml")


ArrayTaskFactory = Callable[[Sequence[ResolvedWorkflowConfig]], CmaesArrayTask]


def _run_index(run_id: str) -> int:
    try:
        return int(run_id.rsplit("_", 1)[1])
    except (IndexError, ValueError) as exc:
        raise ValueError(
            f"Run IDs must end in a numeric index: {run_id}"
        ) from exc


def _single_model(model_input: Path | list[Path]) -> Path:
    paths = [model_input] if isinstance(model_input, Path) else model_input
    if len(paths) != 1:
        raise ValueError(
            "CMA-ES sampling requires exactly one model artifact."
        )
    model = Path(paths[0]).resolve()
    if not model.is_file():
        raise ValueError(f"Model does not exist: {model}")
    return model


class CmaesSampler:
    """Run every manifest run as one remote-handler array task."""

    def __init__(
        self,
        iteration_manifests: Sequence[Path],
        *,
        array_task_factory: ArrayTaskFactory | None = None,
        remote_alias: str | None = None,
        remote_savepath: Path | None = None,
        cluster: dict[str, object] | None = None,
        loop_time: float = 300.0,
        n_processors: int = 1,
        num_parallel: int = 8,
        initial_iteration: int = 0,
    ) -> None:
        if not iteration_manifests:
            raise ValueError("At least one iteration manifest is required.")
        self.iteration_manifests = tuple(
            Path(path).resolve() for path in iteration_manifests
        )
        if array_task_factory is None:
            if (
                remote_alias is None
                or remote_savepath is None
                or cluster is None
            ):
                raise ValueError(
                    "CMA-ES remote tasks require remote_alias, remote_savepath, "
                    "and cluster settings."
                )
            remote_fs = RemoteFileSystem(remote_alias)
            cluster_config = ClusterConfig(**cluster)

            def array_task_factory(
                configs: Sequence[ResolvedWorkflowConfig],
            ) -> CmaesRoleTripleArrayTask:
                return CmaesRoleTripleArrayTask(
                    configs,
                    remote_fs=remote_fs,
                    cluster_config=cluster_config,
                    remote_savepath=Path(remote_savepath),
                    loop_time=loop_time,
                    n_processors=n_processors,
                    num_parallel=num_parallel,
                )

        if not 0 <= initial_iteration <= len(self.iteration_manifests):
            raise ValueError(
                "initial_iteration is outside the manifest range."
            )
        self.array_task_factory = array_task_factory
        self._iteration = initial_iteration
        self._output: list[Path] | None = None
        self._staged_task: CmaesArrayTask | None = None

    def update(
        self,
        calcdir: Path,
        sampler_input: Path | list[Path],
        **_: object,
    ) -> None:
        if self._iteration >= len(self.iteration_manifests):
            raise RuntimeError("CMA-ES sampler received too many iterations.")
        manifest = self.iteration_manifests[self._iteration]
        self._iteration += 1
        self._output = None
        model = _single_model(sampler_input)
        iteration = load_iteration_config(manifest, expected_run_count=None)
        configs: list[ResolvedWorkflowConfig] = []
        for run in iteration.runs:
            resolved_paths = prepare_iteration_runs(
                manifest,
                current_model_path=model,
                run_ids=[run.id],
                overwrite=True,
            )
            resolved = load_resolved_workflow_config(resolved_paths[0])
            configs.append(resolved)
        task = self.array_task_factory(configs)
        prepare = getattr(task, "prepare", None)
        if callable(prepare):
            prepare()
        self._staged_task = task

    def get_sampled_configs(self) -> list[Path]:
        if self._staged_task is None:
            raise RuntimeError(
                "Sampling output is not available before update()."
            )
        if self._output is not None:
            return self._output
        try:
            self._staged_task.submit()
            self._output = self._staged_task.collect_results()
        except Exception as exc:
            raise RuntimeError(f"CMA-ES array failed: {exc}") from exc
        return self._output

    get_output = get_sampled_configs


RemoteCmaesSampler = CmaesSampler

__all__ = [
    "CmaesRoleTripleTask",
    "CmaesSampler",
    "RemoteCmaesSampler",
    "prepare_iteration_runs",
]
