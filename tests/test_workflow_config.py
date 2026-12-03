from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

from mlip_rft.workflow_config import (
    add_iteration,
    add_runs_main,
    append_iteration_runs,
    load_iteration_config,
    load_resolved_workflow_config,
    load_sampling_config,
    prepare_iteration_runs,
    prepare_iteration_runs_main,
)


def _write_iteration(tmp_path: Path) -> Path:
    (tmp_path / "founder.toml").write_text("")
    (tmp_path / "sampling.toml").write_text(
        """schema_version = 1

[geometry]
cutoff = 0.6
bulk_range = [0.4, 0.6]

[founder]
config = "founder.toml"

[evolve]
step_size = 0.12
population_size = 2
generations = 1
loss_threshold = -1000000.0
max_resampling_attempts = 10

[recording]
save_nth = 1
keep_history = false
keep_trajectory = false

[relax]
fmax = 0.001
steps = 1
reflect_full_slab = false
"""
    )
    model_path = tmp_path / "model.model"
    model_path.write_text("")
    path = tmp_path / "iteration.toml"
    path.write_text(
        """schema_version = 1

[iteration]
id = "iteration_000"
master_seed = 1234
sampling_config = "sampling.toml"
output_dir = "results"
label = "evolution"

[execution]
device = "cpu"
default_dtype = "float32"
"""
    )
    return path


def test_append_iteration_runs_uses_default_rng_and_explicit_entries(
    tmp_path: Path,
):
    path = _write_iteration(tmp_path)

    append_iteration_runs(path, count=3)

    with path.open("rb") as stream:
        data = tomllib.load(stream)
    assert data["runs"] == [
        {
            "id": "run_000",
            "founder_seed": 4206279610,
            "evolve_seed": 4194893555,
        },
        {
            "id": "run_001",
            "founder_seed": 4243172481,
            "evolve_seed": 1632928247,
        },
        {
            "id": "run_002",
            "founder_seed": 735984820,
            "evolve_seed": 3965312380,
        },
    ]

    config = load_iteration_config(path, expected_run_count=3)
    resolved_paths = prepare_iteration_runs(
        path, current_model_path=tmp_path / "model.model"
    )
    assert len(config.runs) == 3
    assert len(resolved_paths) == 3


def test_bulk_resolved_configuration_does_not_require_a_cutoff(tmp_path: Path):
    path = _write_iteration(tmp_path)
    sampling = path.parent / "sampling.toml"
    sampling.write_text(
        sampling.read_text().replace(
            "cutoff = 0.6\nbulk_range = [0.4, 0.6]",
            'mode = "bulk"',
        )
    )
    append_iteration_runs(path, count=1)

    resolved_path = prepare_iteration_runs(
        path, current_model_path=tmp_path / "model.model"
    )[0]

    resolved = load_resolved_workflow_config(resolved_path)
    assert resolved.geometry.mode == "bulk"
    assert resolved.geometry.cutoff == 0.0


def test_add_runs_main_appends_to_existing_file(tmp_path: Path):
    path = _write_iteration(tmp_path)

    assert add_runs_main([str(path), "--count", "1"]) == 0

    with path.open("rb") as stream:
        data = tomllib.load(stream)
    assert len(data["runs"]) == 1


def test_prepare_iteration_runs_main_selects_runs(tmp_path: Path):
    path = _write_iteration(tmp_path)
    append_iteration_runs(path, count=2)

    assert (
        prepare_iteration_runs_main(
            [
                str(path),
                "--current-model",
                str(tmp_path / "model.model"),
                "--run-id",
                "run_001",
                "--expected-run-count",
                "2",
            ]
        )
        == 0
    )
    assert (tmp_path / "results" / "run_001" / "resolved.toml").is_file()
    assert not (tmp_path / "results" / "run_000" / "resolved.toml").exists()


def test_run_can_override_the_iteration_sampling_config(tmp_path: Path):
    path = _write_iteration(tmp_path)
    (tmp_path / "founder_b.toml").write_text("")
    (tmp_path / "sampling_b.toml").write_text(
        (tmp_path / "sampling.toml")
        .read_text()
        .replace("step_size = 0.12", "step_size = 0.34")
        .replace('config = "founder.toml"', 'config = "founder_b.toml"')
    )
    with path.open("a") as stream:
        stream.write(
            "\n[[runs]]\n"
            'id = "run_000"\n'
            "founder_seed = 1\n"
            "evolve_seed = 2\n"
            "\n[[runs]]\n"
            'id = "run_001"\n'
            "founder_seed = 3\n"
            "evolve_seed = 4\n"
            'sampling_config = "sampling_b.toml"\n'
        )

    config = load_iteration_config(path, expected_run_count=2)
    assert config.runs[0].sampling_config is None
    assert (
        config.runs[1].sampling_config
        == (tmp_path / "sampling_b.toml").resolve()
    )

    resolved_paths = prepare_iteration_runs(
        path, current_model_path=tmp_path / "model.model"
    )
    resolved = {
        r.identity.run_id: r
        for r in (load_resolved_workflow_config(p) for p in resolved_paths)
    }
    assert resolved["run_000"].evolve.step_size == 0.12
    assert resolved["run_001"].evolve.step_size == 0.34
    assert resolved["run_000"].founder.config != resolved["run_001"].founder.config
    assert resolved["run_001"].founder.config.name == "founder_b.toml"


def test_run_sampling_config_override_must_exist(tmp_path: Path):
    path = _write_iteration(tmp_path)
    with path.open("a") as stream:
        stream.write(
            "\n[[runs]]\n"
            'id = "run_000"\n'
            "founder_seed = 1\n"
            "evolve_seed = 2\n"
            'sampling_config = "missing.toml"\n'
        )

    with pytest.raises(ValueError, match="Sampling config does not exist"):
        load_iteration_config(path, expected_run_count=1)


def test_append_iteration_runs_is_reproducible_in_pieces(tmp_path: Path):
    path = _write_iteration(tmp_path)

    append_iteration_runs(path, count=1)
    append_iteration_runs(path, count=2)

    with path.open("rb") as stream:
        piecewise = tomllib.load(stream)["runs"]

    other_dir = tmp_path / "other"
    other_dir.mkdir()
    other_path = _write_iteration(other_dir)
    append_iteration_runs(other_path, count=3)
    with other_path.open("rb") as stream:
        all_at_once = tomllib.load(stream)["runs"]

    assert piecewise == all_at_once


def test_add_iteration_is_model_free_deterministic_and_registered(
    tmp_path: Path,
):
    first = _write_iteration(tmp_path)
    campaign = tmp_path / "campaign.toml"
    campaign.write_text(
        "schema_version = 1\n\n[campaign]\n"
        'iteration_manifests = ["iteration.toml"]\n'
    )
    append_iteration_runs(first, count=2)

    new_path = add_iteration(campaign, runs=2)
    data = tomllib.loads(new_path.read_text())
    assert "model" not in data["iteration"]
    assert data["iteration"]["id"] == "iteration_001"
    assert data["iteration"]["master_seed"] == 1235
    assert tomllib.loads(campaign.read_text())["campaign"][
        "iteration_manifests"
    ] == [
        "iteration.toml",
        "iteration_001.toml",
    ]

    other_dir = tmp_path / "independent"
    other_dir.mkdir()
    other_first = _write_iteration(other_dir)
    other_campaign = other_dir / "campaign.toml"
    other_campaign.write_text(
        "schema_version = 1\n\n[campaign]\n"
        'iteration_manifests = ["iteration.toml"]\n'
    )
    append_iteration_runs(other_first, count=2)
    other_path = add_iteration(other_campaign, runs=2)
    assert tomllib.loads(other_path.read_text())["runs"] == data["runs"]


def test_add_iteration_refuses_existing_iteration_and_seed_overflow(
    tmp_path: Path,
):
    first = _write_iteration(tmp_path)
    campaign = tmp_path / "campaign.toml"
    campaign.write_text(
        "schema_version = 1\n\n[campaign]\n"
        'iteration_manifests = ["iteration.toml"]\n'
    )
    append_iteration_runs(first, count=1)
    first_new = add_iteration(campaign, runs=1)
    first_new_contents = first_new.read_text()
    second_new = add_iteration(campaign, runs=1)
    assert second_new != first_new
    assert first_new.read_text() == first_new_contents

    overflow = tmp_path / "overflow.toml"
    overflow.write_text(
        first.read_text().replace(
            "master_seed = 1234", "master_seed = 4294967295"
        )
    )
    overflow_campaign = tmp_path / "overflow-campaign.toml"
    overflow_campaign.write_text(
        "schema_version = 1\n\n[campaign]\n"
        'iteration_manifests = ["overflow.toml"]\n'
    )
    with pytest.raises(ValueError, match="master_seed"):
        add_iteration(overflow_campaign, runs=1)


def test_model_path_is_supplied_and_missing_model_fails_before_preparation(
    tmp_path: Path,
):
    path = _write_iteration(tmp_path)
    append_iteration_runs(path, count=1)
    with pytest.raises(ValueError, match="Model does not exist"):
        prepare_iteration_runs(
            path, current_model_path=tmp_path / "missing.model"
        )
    assert not (tmp_path / "results").exists()


def test_bulk_sampling_mode_does_not_require_slab_geometry(tmp_path: Path):
    sampling = tmp_path / "sampling.toml"
    sampling.write_text(
        """schema_version = 1

[geometry]
mode = "bulk"

[founder]
config = "founder.toml"

[evolve]
step_size = 0.05
population_size = 2
generations = 1
loss_threshold = -1000000.0
max_resampling_attempts = 10

[recording]
save_nth = 1
keep_history = false
keep_trajectory = false

[relax]
fmax = 0.01
steps = 1
reflect_full_slab = false
"""
    )
    (tmp_path / "founder.toml").write_text("")

    config = load_sampling_config(sampling)

    assert config.geometry.mode == "bulk"
    assert config.geometry.cutoff == 0.0
    assert config.geometry.bulk_range == (0.0, 1.0)


def test_resolved_config_materializes_supplied_model_independent_of_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    path = _write_iteration(tmp_path)
    append_iteration_runs(path, count=1)
    model = tmp_path / "model.model"
    monkeypatch.chdir(tmp_path.parent)
    resolved_paths = prepare_iteration_runs(path, current_model_path=model)
    resolved = load_resolved_workflow_config(resolved_paths[0])
    assert resolved.model.path == model.resolve()
    assert resolved_paths[0].parent == tmp_path / "results" / "run_000"
