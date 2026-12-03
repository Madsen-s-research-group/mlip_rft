from __future__ import annotations

from pathlib import Path

import pytest
from ase import Atoms
from ase.io import read, write

from mlip_rft import remote_role_triple
from mlip_rft.workflow import RelaxationResult
from mlip_rft.workflow_config import (
    EvolveRunConfig,
    FounderRunConfig,
    GeometryConfig,
    ModelConfig,
    RelaxRunConfig,
    ResolvedWorkflowConfig,
    RunIdentity,
    RunPaths,
)


def _resolved_config(tmp_path: Path) -> ResolvedWorkflowConfig:
    return ResolvedWorkflowConfig(
        identity=RunIdentity(iteration_id="iteration_000", run_id="run_000"),
        paths=RunPaths(
            founder=tmp_path / "founder.POSCAR",
            evolution_dir=tmp_path / "evolution",
            relaxation_dir=tmp_path / "relaxation",
        ),
        model=ModelConfig(
            path=tmp_path / "model.model", device="cpu", default_dtype="float32"
        ),
        geometry=GeometryConfig(mode="bulk", cutoff=0.0, bulk_range=(0.0, 1.0)),
        founder=FounderRunConfig(config=tmp_path / "founder.toml", seed=1),
        evolve=EvolveRunConfig(
            label="evolution",
            random_seed=2,
            step_size=0.1,
            population_size=None,
            generations=1,
            save_nth=1,
            loss_threshold=-1.0,
            max_resampling_attempts=1,
            keep_history=False,
        ),
        relax=RelaxRunConfig(
            fmax=0.01, steps=1, reflect_full_slab=False, keep_trajectory=False
        ),
    )


def test_run_role_triple_tags_each_frame_with_its_own_stoichiometry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _resolved_config(tmp_path)
    structures_path = tmp_path / "structures.extxyz"
    frame = Atoms("Ti6O8", positions=[[index, 0, 0] for index in range(14)])
    write(structures_path, [frame.copy() for _ in range(3)], format="extxyz")

    monkeypatch.setattr(
        remote_role_triple, "run_founder", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(
        remote_role_triple, "run_evolution", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(
        remote_role_triple,
        "run_relaxation",
        lambda *args, **kwargs: RelaxationResult(
            start_path=tmp_path / "start.extxyz",
            end_path=tmp_path / "end.extxyz",
            structures_path=structures_path,
            trajectory_path=tmp_path / "trajectory.extxyz",
            generation=0,
        ),
    )

    output = remote_role_triple.run_role_triple(config)

    result_frames = read(output, index=":")
    assert [frame.info["cmaes_stoichiometry"] for frame in result_frames] == [
        "O8Ti6",
        "O8Ti6",
        "O8Ti6",
    ]
    assert [frame.info["cmaes_role"] for frame in result_frames] == [
        "founder",
        "winner",
        "relaxed_winner",
    ]
