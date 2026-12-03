"""Remote payload for one founder, evolution, and relaxation run."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from ase.io import read, write

from mlip_rft.workflow import run_evolution, run_founder, run_relaxation
from mlip_rft.workflow_config import (
    ResolvedWorkflowConfig,
    load_resolved_workflow_config,
)


def run_role_triple(config: ResolvedWorkflowConfig) -> Path:
    """Run all local stages and return one ordered role-triple artifact."""
    run_founder(
        config.founder.config,
        config.paths.founder,
        seed=config.founder.seed,
    )
    run_evolution(
        config.paths.founder,
        config.model.path,
        config.paths.evolution_dir,
        random_seed=config.evolve.random_seed,
        label=config.evolve.label,
        step_size=config.evolve.step_size,
        population_size=config.evolve.population_size,
        generations=config.evolve.generations,
        save_nth=config.evolve.save_nth,
        cutoff=config.geometry.cutoff,
        bulk_range=config.geometry.bulk_range,
        geometry_mode=config.geometry.mode,
        device=config.model.device,
        default_dtype=config.model.default_dtype,
        loss_threshold=config.evolve.loss_threshold,
        max_resampling_attempts=config.evolve.max_resampling_attempts,
        keep_history=config.evolve.keep_history,
        iteration_id=config.identity.iteration_id,
        run_id=config.identity.run_id,
        founder_seed=config.founder.seed,
    )
    result = run_relaxation(
        config.paths.founder,
        config.model.path,
        config.paths.evolution_dir,
        config.paths.relaxation_dir,
        label=config.evolve.label,
        cutoff=config.geometry.cutoff,
        bulk_range=config.geometry.bulk_range,
        geometry_mode=config.geometry.mode,
        device=config.model.device,
        default_dtype=config.model.default_dtype,
        fmax=config.relax.fmax,
        steps=config.relax.steps,
        reflect=config.relax.reflect_full_slab,
        keep_trajectory=config.relax.keep_trajectory,
    )
    frames = read(result.structures_path, index=":")
    if len(frames) != 3:
        raise RuntimeError(
            f"Run {config.identity.run_id} produced {len(frames)} frames; "
            "expected founder, winner, and relaxed_winner."
        )
    roles = ("founder", "winner", "relaxed_winner")
    for frame, role in zip(frames, roles, strict=True):
        frame.info.update(
            {
                "cmaes_run_id": config.identity.run_id,
                "cmaes_run_index": _run_index(config.identity.run_id),
                "cmaes_role": role,
                "cmaes_founder_seed": config.founder.seed,
                "cmaes_evolve_seed": config.evolve.random_seed,
                "cmaes_generations": config.evolve.generations,
                "cmaes_step_size": config.evolve.step_size,
                "cmaes_stoichiometry": frame.get_chemical_formula(),
            }
        )
        if config.evolve.population_size is not None:
            frame.info["cmaes_pop_size"] = config.evolve.population_size
    output = config.paths.relaxation_dir.parent / "cmaes_role_triple.extxyz"
    write(output, frames, format="extxyz")
    return output


def _run_index(run_id: str) -> int:
    try:
        return int(run_id.rsplit("_", 1)[1])
    except (IndexError, ValueError) as exc:
        raise ValueError(
            f"Run IDs must end in a numeric index: {run_id}"
        ) from exc


def main(argv: list[str] | None = None) -> int:
    input_path = Path((sys.argv[1:] if argv is None else argv)[0])
    if input_path.is_dir():
        input_path = input_path / "input.json"
    payload = json.loads(input_path.read_text())
    config_path = input_path.parent / payload["config"]
    run_role_triple(load_resolved_workflow_config(config_path))
    input_path.parent.joinpath("is_finished.info").write_text("completed\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
