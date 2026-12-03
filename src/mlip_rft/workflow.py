"""Local Clinamen2 evolution and ASE relaxation workflow."""

from __future__ import annotations

import argparse
import importlib
import sys
import tomllib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator
from ase.constraints import FixAtoms
from ase.io import read, write
from ase.optimize import FIRE
from clinamen2.cmaes.cmaes_criteria import (
    EqualFunValuesCriterion,
    TolXUpCriterion,
)
from clinamen2.cmaes.params_and_state import (
    AlgorithmParameters,
    AlgorithmState,
    create_sample_from_state,
    create_update_algorithm_state,
)
from clinamen2.cmaes.termination_criterion import (
    CriteriaOr,
    StaleLossCriterion,
    StaleStepCriterion,
)
from clinamen2.utils.file_handling import CMAFileHandler, JSONEncoder
from clinamen2.utils.script_functions import cma_setup
from tqdm.auto import tqdm

from mlip_rft.structures.config import load_founder_config
from mlip_rft.structures.founder import build_random_founder, load_founder
from mlip_rft.structures.pipeline import (
    create_apply_mirror_symmetry,
    get_bulk,
    prepare_bulk_dof_and_pipeline,
    prepare_dof_and_pipeline,
)
from mlip_rft.workflow_config import (
    ResolvedWorkflowConfig,
    load_resolved_workflow_config,
)

FULL_DOF = "full-dof"
CalculatorFactory = Callable[[Path, str, str], Calculator]


@dataclass(frozen=True)
class EvolutionResult:
    """Summary of a completed evolution."""

    output_dir: Path
    label: str
    last_generation: int
    best_loss: float


@dataclass(frozen=True)
class RelaxationResult:
    """Paths and metadata produced by a relaxation."""

    start_path: Path
    end_path: Path
    structures_path: Path
    trajectory_path: Path
    generation: int


def _create_mace_calculator(
    model: Path,
    device: str,
    default_dtype: str,
) -> Calculator:
    """Create the single-model MACE calculator lazily."""
    try:
        mace_calculators = importlib.import_module("mace.calculators")
    except ImportError as exc:
        raise RuntimeError(
            "MACE is required unless a calculator is supplied directly."
        ) from exc

    return mace_calculators.MACECalculator(
        model_paths=[str(model)],
        device=device,
        default_dtype=default_dtype,
    )


def _energy_evaluator(calculator: Calculator) -> Callable[[Atoms], float]:
    def evaluate(atoms: Atoms) -> float:
        candidate = atoms.copy()
        candidate.calc = calculator
        return float(candidate.get_potential_energy())

    return evaluate


def _annotate_model_evaluation(
    atoms: Atoms,
    calculator: Calculator,
    label: str,
) -> Atoms:
    """Evaluate and annotate one structure without calling ``get_forces``."""
    evaluated = atoms.copy()
    evaluated.calc = calculator
    evaluated.get_potential_energy()
    evaluated.info["label"] = label
    evaluated.info["REF_energy"] = float(evaluated.calc.results["energy"])
    # TODO: this works for MACE, make more robust if other models are allowed
    evaluated.arrays["REF_forces"] = np.array(
        evaluated.calc.results["forces"], copy=True
    )
    evaluated.calc = None
    return evaluated


def run_founder(config_path: Path, output_path: Path, *, seed: int) -> Path:
    """Generate a random founder from a TOML config and write a POSCAR."""
    if output_path.exists():
        raise FileExistsError(f"Founder output already exists: {output_path}")
    with config_path.open("rb") as stream:
        authored = tomllib.load(stream)
    mode = authored.get("mode", "slab")
    if mode not in {"slab", "bulk"}:
        raise ValueError("Founder mode must be 'slab' or 'bulk'.")
    if mode == "bulk":
        bulk_cell = Path(authored["bulk_cell"])
        if not bulk_cell.is_absolute():
            bulk_cell = (config_path.resolve().parent / bulk_cell).resolve()
        if not bulk_cell.is_file():
            raise FileNotFoundError(bulk_cell)
        founder = cast(Atoms, read(bulk_cell))
        if not np.all(founder.pbc) or founder.cell.volume <= 0:
            raise ValueError("Bulk founder must have a periodic nonzero cell.")
        displacement = float(authored.get("displacement", 0.0))
        if displacement < 0:
            raise ValueError("Bulk founder displacement must not be negative.")
        if displacement:
            rng = np.random.default_rng(seed)
            founder.positions += rng.normal(
                0.0, displacement, size=founder.positions.shape
            )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        write(output_path, founder, format="vasp", direct=True, vasp5=True)
        return output_path
    config = load_founder_config(config_path)
    unit_cell = load_founder(config.bulk_cell)
    founder, success = build_random_founder(unit_cell, config, seed=seed)
    if not success:
        raise RuntimeError("Random founder generation failed.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    write(output_path, founder, format="vasp", direct=True, vasp5=True)
    return output_path


def _termination_criterion(parameters: AlgorithmParameters):
    criteria = [
        EqualFunValuesCriterion(parameters=parameters, atol=1e-5),
        TolXUpCriterion(parameters=parameters, interpolative=False),
        StaleLossCriterion(
            parameters=parameters, threshold=1e-4, generations=100
        ),
        StaleStepCriterion(
            parameters=parameters, threshold=1e-4, generations=100
        ),
    ]
    return CriteriaOr(parameters=parameters, criteria=criteria)


def _latest_generation(output_dir: Path, label: str) -> int:
    handler = CMAFileHandler(target_dir=output_dir, label=label)
    _, _, _, additional = handler.load_evolution()
    try:
        return int(additional["last_generation"])
    except KeyError:
        generations = output_dir.glob(f"generation_{label}_*.json")
        found = [int(path.stem.rsplit("_", 1)[1]) for path in generations]
        if not found:
            raise FileNotFoundError("No saved generation was found.") from None
        return max(found)


def purge_generations(
    output_dir: Path,
    label: str,
    keep_generation: int,
) -> None:
    """Remove all saved generation files except one selected checkpoint."""
    pattern = f"generation_{label}_*.json"
    for path in output_dir.glob(pattern):
        try:
            generation = int(path.stem.rsplit("_", 1)[1])
        except ValueError:
            continue
        if generation != keep_generation:
            path.unlink()


def _create_threshold_sampler(
    sample_individuals: Callable,
    evaluate: Callable[[Atoms], float],
    transform_dof: Callable,
    population_size: int,
    loss_threshold: float,
    max_attempts: int,
) -> Callable:
    """Sample until a full population passes the lower loss threshold."""

    def sample_and_evaluate(state: AlgorithmState):
        accepted_population: list[np.ndarray] = []
        accepted_loss: list[float] = []
        attempts = 0
        sampled, state = sample_individuals(state, population_size)

        while len(accepted_population) < population_size:
            for individual in sampled:
                attempts += 1
                loss = evaluate(transform_dof(individual))
                if loss >= loss_threshold:
                    accepted_population.append(individual)
                    accepted_loss.append(loss)
                if len(accepted_population) == population_size:
                    break
                if attempts >= max_attempts:
                    raise OverflowError(
                        "The loss threshold rejected too many candidates."
                    )
            if len(accepted_population) < population_size:
                sampled, state = sample_individuals(state, 1)

        return (
            np.asarray(accepted_population),
            state,
            np.asarray(accepted_loss),
        )

    return sample_and_evaluate


def run_evolution(
    founder: Path | Atoms,
    model: Path,
    output_dir: Path,
    *,
    random_seed: int,
    label: str = "evolution",
    step_size: float = 0.12,
    population_size: int | None = None,
    generations: int = 5,
    save_nth: int = 1,
    cutoff: float = 0.6,
    bulk_range: tuple[float, float] = (0.4, 0.6),
    device: str = "cpu",
    default_dtype: str = "float32",
    loss_threshold: float = -1e6,
    max_resampling_attempts: int = 1_000_000,
    geometry_mode: str = "slab",
    calculator: Calculator | None = None,
    calculator_factory: CalculatorFactory | None = None,
    resume: bool = False,
    keep_history: bool = False,
    dof_mode: str = FULL_DOF,
    iteration_id: str | None = None,
    run_id: str | None = None,
    founder_seed: int | None = None,
) -> EvolutionResult:
    """Run a local full-DOF CMA-ES evolution with one MACE model."""
    if dof_mode != FULL_DOF:
        raise ValueError(f"Only '{FULL_DOF}' is supported.")
    if generations < 1:
        raise ValueError("generations must be at least one")
    if save_nth < 1:
        raise ValueError("save_nth must be at least one")
    if max_resampling_attempts < 1:
        raise ValueError("max_resampling_attempts must be at least one")
    if isinstance(founder, Atoms):
        founder_atoms = founder.copy()
    else:
        founder_atoms = read(founder)

    if geometry_mode == "bulk":
        dof, transform_dof = prepare_bulk_dof_and_pipeline(founder_atoms)
    elif geometry_mode == "slab":
        dof, transform_dof = prepare_dof_and_pipeline(
            founder_atoms,
            cutoff=cutoff,
            bulk_range=bulk_range,
        )
    else:
        raise ValueError("geometry_mode must be 'slab' or 'bulk'.")
    if calculator is None:
        if calculator_factory is not None:
            calculator = calculator_factory(model, device, default_dtype)
        else:
            calculator = _create_mace_calculator(model, device, default_dtype)

    output_dir.mkdir(parents=True, exist_ok=True)
    handler = CMAFileHandler(target_dir=output_dir, label=label)

    if resume:
        parameters, _, _, _ = handler.load_evolution()
        last_generation = _latest_generation(output_dir, label)
        state, _, _, _, _ = handler.load_generation(last_generation)
    else:
        if (output_dir / f"evolution_{label}.json").exists():
            raise FileExistsError(
                "Evolution state already exists; use --resume to continue it."
            )
        parameters, state = cma_setup(
            mean=dof,
            step_size=step_size,
            run_seed=random_seed,
            pop_size=population_size,
        )
        handler.save_evolution(
            initial_parameters=parameters,
            initial_state=state,
            additional={
                "iteration_id": iteration_id,
                "run_id": run_id,
                "founder": (
                    str(founder) if not isinstance(founder, Atoms) else None
                ),
                "founder_seed": founder_seed,
                "evolution_seed": random_seed,
                "model": str(model),
                "dof_mode": dof_mode,
                "loss_threshold": loss_threshold,
            },
        )

    update_state = create_update_algorithm_state(parameters)
    sample_individuals = create_sample_from_state(parameters)
    evaluate = _energy_evaluator(calculator)
    sample_and_evaluate = _create_threshold_sampler(
        sample_individuals=sample_individuals,
        evaluate=evaluate,
        transform_dof=transform_dof,
        population_size=parameters.pop_size,
        loss_threshold=loss_threshold,
        max_attempts=max_resampling_attempts,
    )
    termination = _termination_criterion(parameters)
    termination_state = termination.init()

    loss = np.asarray([np.inf])
    for _ in tqdm(range(generations), desc="Evolution"):
        population, state, loss = sample_and_evaluate(state=state)
        state = update_state(state, population[np.argsort(loss)])
        termination_state = termination.update(
            criterion_state=termination_state,
            state=state,
            population=population,
            loss=loss,
        )
        should_stop = termination.met(termination_state)
        if (
            state.generation % save_nth == 0
            or should_stop
            or _ == generations - 1
        ):
            handler.save_generation(
                current_state=state,
                population=population,
                loss=loss,
                termination_state=termination_state,
                json_encoder=JSONEncoder,
            )
        if should_stop:
            break

    last_generation = state.generation
    handler.update_evolution(
        additional={
            "last_generation": last_generation,
            "best_loss": float(np.min(loss)),
        }
    )
    if not keep_history:
        purge_generations(output_dir, label, last_generation)

    return EvolutionResult(
        output_dir=output_dir,
        label=label,
        last_generation=last_generation,
        best_loss=float(np.min(loss)),
    )


def _half_template(
    founder: Atoms,
    cutoff: float,
    bulk_range: tuple[float, float],
) -> tuple[Atoms, int]:
    overlayer = founder.copy()
    del overlayer[
        [atom.index for atom in overlayer if atom.scaled_position[2] < cutoff]
    ]
    bulk = get_bulk(founder, bulk_range=bulk_range, surface_normal_axis=2)
    return overlayer + bulk, len(overlayer)


def _reflect_half_slab(half_slab: Atoms, movable_count: int) -> Atoms:
    overlayer = half_slab[:movable_count]
    bulk = half_slab[movable_count:]
    reflected = create_apply_mirror_symmetry(sort_atoms=True)(overlayer)
    full_slab = bulk.copy()
    full_slab += reflected
    return full_slab


def run_relaxation(
    founder: Path | Atoms,
    model: Path,
    evolution_dir: Path,
    output_dir: Path,
    *,
    label: str = "evolution",
    generation: int | None = None,
    fmax: float = 0.001,
    steps: int = 1000,
    cutoff: float = 0.6,
    bulk_range: tuple[float, float] = (0.4, 0.6),
    geometry_mode: str = "slab",
    device: str = "cpu",
    default_dtype: str = "float32",
    calculator: Calculator | None = None,
    calculator_factory: CalculatorFactory | None = None,
    reflect: bool = False,
    keep_trajectory: bool = False,
) -> RelaxationResult:
    """Relax the best individual on one half of the slab."""
    if isinstance(founder, Atoms):
        founder_atoms = founder.copy()
    else:
        founder_atoms = read(founder)
    if calculator is None:
        if calculator_factory is not None:
            calculator = calculator_factory(model, device, default_dtype)
        else:
            calculator = _create_mace_calculator(model, device, default_dtype)

    output_dir.mkdir(parents=True, exist_ok=True)
    evolution_dir.mkdir(parents=True, exist_ok=True)
    handler = CMAFileHandler(target_dir=evolution_dir, label=label)
    if generation is None:
        generation = _latest_generation(evolution_dir, label)
    _, population, loss, _, _ = handler.load_generation(generation)
    winner_dof = np.asarray(population[np.argmin(loss)])

    if geometry_mode == "bulk":
        _, transform_dof = prepare_bulk_dof_and_pipeline(founder_atoms)
    elif geometry_mode == "slab":
        _, transform_dof = prepare_dof_and_pipeline(
            founder_atoms,
            cutoff=cutoff,
            bulk_range=bulk_range,
        )
    else:
        raise ValueError("geometry_mode must be 'slab' or 'bulk'.")
    # Validate that the saved DOF still reconstructs through the current pipeline.
    best_atoms = transform_dof(winner_dof)
    if geometry_mode == "bulk":
        if reflect:
            raise ValueError("reflect_full_slab must be false in bulk mode.")
        relaxed_atoms = best_atoms.copy()
        movable_count = 0
    else:
        half_slab, movable_count = _half_template(
            founder_atoms, cutoff=cutoff, bulk_range=bulk_range
        )
        half_slab.positions[:movable_count] = winner_dof.reshape((-1, 3))
        half_slab.set_pbc(True)
        half_slab.set_constraint(
            FixAtoms(indices=np.arange(movable_count, len(half_slab)))
        )
        relaxed_atoms = half_slab
    relaxed_atoms.calc = calculator

    start_path = output_dir / f"POSCAR_{label}_relax_start"
    end_path = output_dir / f"POSCAR_{label}_relax_end"
    structures_path = output_dir / f"structures_{label}.extxyz"
    trajectory_path = output_dir / f"{label}.FIRE.traj"
    restart_path = output_dir / f"{label}.FIRE.pckl"
    if any(path.exists() for path in (start_path, end_path, structures_path)):
        raise FileExistsError("Relaxation outputs already exist.")
    write(start_path, relaxed_atoms, format="vasp", direct=True, vasp5=True)

    optimizer = FIRE(
        atoms=relaxed_atoms,
        trajectory=trajectory_path,
        restart=restart_path,
    )
    optimizer.run(fmax=fmax, steps=steps)
    result = (
        _reflect_half_slab(relaxed_atoms, movable_count)
        if geometry_mode == "slab" and reflect
        else relaxed_atoms
    )
    write(end_path, result, format="vasp", direct=True, vasp5=True)
    full_relaxed = (
        _reflect_half_slab(relaxed_atoms, movable_count)
        if geometry_mode == "slab"
        else relaxed_atoms
    )
    structures = [
        _annotate_model_evaluation(founder_atoms, calculator, "initial"),
        _annotate_model_evaluation(best_atoms, calculator, "best"),
        _annotate_model_evaluation(full_relaxed, calculator, "relaxed_best"),
    ]
    write(structures_path, structures, format="extxyz")
    if not keep_trajectory:
        trajectory_path.unlink(missing_ok=True)
    restart_path.unlink(missing_ok=True)

    return RelaxationResult(
        start_path=start_path,
        end_path=end_path,
        structures_path=structures_path,
        trajectory_path=trajectory_path,
        generation=generation,
    )


def _add_config_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Resolved per-run TOML configuration.",
    )


def build_parser(prog: str | None = None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    founder = subparsers.add_parser(
        "founder", help="Generate a random founder structure.", prog=prog
    )
    _add_config_argument(founder)

    evolve = subparsers.add_parser("evolve", prog=prog)
    _add_config_argument(evolve)
    evolve.add_argument(
        "--resume",
        action="store_true",
        help="Resume from the latest saved CMA-ES generation.",
    )

    relax = subparsers.add_parser("relax", prog=prog)
    _add_config_argument(relax)
    relax.add_argument(
        "--generation",
        type=int,
        default=None,
        help="Relax a specific saved generation instead of the latest one.",
    )
    return parser


def main(argv: Sequence[str] | None = None, *, prog: str | None = None) -> int:
    args = build_parser(prog=prog).parse_args(argv)
    config: ResolvedWorkflowConfig = load_resolved_workflow_config(args.config)
    if args.command == "founder":
        run_founder(
            config_path=config.founder.config,
            output_path=config.paths.founder,
            seed=config.founder.seed,
        )
        return 0

    if args.command == "evolve":
        run_evolution(
            founder=config.paths.founder,
            model=config.model.path,
            output_dir=config.paths.evolution_dir,
            label=config.evolve.label,
            cutoff=config.geometry.cutoff,
            bulk_range=config.geometry.bulk_range,
            geometry_mode=config.geometry.mode,
            device=config.model.device,
            default_dtype=config.model.default_dtype,
            random_seed=config.evolve.random_seed,
            step_size=config.evolve.step_size,
            population_size=config.evolve.population_size,
            generations=config.evolve.generations,
            save_nth=config.evolve.save_nth,
            loss_threshold=config.evolve.loss_threshold,
            max_resampling_attempts=config.evolve.max_resampling_attempts,
            resume=args.resume,
            keep_history=config.evolve.keep_history,
            iteration_id=config.identity.iteration_id,
            run_id=config.identity.run_id,
            founder_seed=config.founder.seed,
        )
    else:
        run_relaxation(
            founder=config.paths.founder,
            model=config.model.path,
            evolution_dir=config.paths.evolution_dir,
            output_dir=config.paths.relaxation_dir,
            label=config.evolve.label,
            cutoff=config.geometry.cutoff,
            bulk_range=config.geometry.bulk_range,
            geometry_mode=config.geometry.mode,
            device=config.model.device,
            default_dtype=config.model.default_dtype,
            generation=args.generation,
            fmax=config.relax.fmax,
            steps=config.relax.steps,
            reflect=config.relax.reflect_full_slab,
            keep_trajectory=config.relax.keep_trajectory,
        )
    return 0


def _command_main(command: str, argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    return main([command, *args], prog=f"mlip-rft-{command}")


def founder_main(argv: Sequence[str] | None = None) -> int:
    return _command_main("founder", argv)


def evolve_main(argv: Sequence[str] | None = None) -> int:
    return _command_main("evolve", argv)


def relax_main(argv: Sequence[str] | None = None) -> int:
    return _command_main("relax", argv)


if __name__ == "__main__":
    raise SystemExit(main())
