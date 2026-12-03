from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from remote_handler.core.tasks import SHARED_RESOURCE_PREFIX

from mlip_rft import mace_lora_training, mace_scratch_training
from mlip_rft.rft_remote_handler import (
    MaceLoraTrainer,
    MaceScratchTrainer,
    load_remote_workflow_config,
)


def test_lora_trainer_stages_one_model_with_configurable_parameters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    class RemoteFileSystem:
        def __init__(self, alias: str) -> None:
            assert alias == "datalab"

    class ClusterConfig:
        def __init__(self, **kwargs: object) -> None:
            assert kwargs == {"partition": "gpu"}

    class FinetuningTrainer:
        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs
            self.extra_input = None
            self.extra_resources = None

        def _extra_shared_input(self) -> dict[str, object]:
            return {"foundation_model": "foundation.model"}

        def _extra_shared_resources(self) -> list[Path]:
            return []

        def update(
            self, calcdir: Path, actor_input: Path, **kwargs: object
        ) -> None:
            self.extra_input = self._extra_shared_input()
            self.extra_resources = self._extra_shared_resources()

        def get_trained_model(self) -> list[Path]:
            return [tmp_path / "models" / "Model.model"]

    monkeypatch.setattr(
        "remote_handler.core.cluster_config.ClusterConfig", ClusterConfig
    )
    monkeypatch.setattr(
        "remote_handler.core.file_handler.RemoteFileSystem", RemoteFileSystem
    )
    monkeypatch.setattr(
        "remote_handler.workflows.trainers.MaceFinetuningTrainer",
        FinetuningTrainer,
    )
    trainer = MaceLoraTrainer(
        remote_alias="datalab",
        remote_savepath="/remote",
        cluster={"partition": "gpu"},
        config_file="training.yaml",
        foundation_model="foundation.model",
        lora_rank=4,
        lora_alpha=1.0,
        E0s="foundation",
    )

    trainer.update(tmp_path / "0", tmp_path / "training.extxyz")

    assert trainer.actor.kwargs["num_models"] == 1
    assert trainer.actor.kwargs["foundation_model"] == Path("foundation.model")
    assert trainer.actor.kwargs["remote_savepath"] == "/remote"
    assert trainer.actor.extra_input == {
        "foundation_model": "foundation.model",
        "lora_rank": 4,
        "lora_alpha": 1.0,
        "E0s": "foundation",
    }
    assert trainer.actor.extra_resources == []

    validation_input = tmp_path / "validation.extxyz"
    trainer.update(
        tmp_path / "0",
        tmp_path / "training.extxyz",
        validation_input=validation_input,
    )

    assert trainer.actor.extra_input == {
        "foundation_model": "foundation.model",
        "lora_rank": 4,
        "lora_alpha": 1.0,
        "E0s": "foundation",
        "validation_database_files": [
            f"{SHARED_RESOURCE_PREFIX}/validation.extxyz"
        ],
    }
    assert trainer.actor.extra_resources == [validation_input]
    assert trainer.get_output() == tmp_path / "models" / "Model.model"


def test_scratch_trainer_stages_one_model_without_foundation_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    class RemoteFileSystem:
        def __init__(self, alias: str) -> None:
            assert alias == "GPU_SSH_ALIAS"

    class ClusterConfig:
        def __init__(self, **kwargs: object) -> None:
            assert kwargs == {"partition": "gpu"}

    class ModelTrainer:
        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs
            self.extra_input = None
            self.extra_resources = None

        def _extra_shared_input(self) -> dict[str, object]:
            return {}

        def _extra_shared_resources(self) -> list[Path]:
            return []

        def update(
            self, calcdir: Path, actor_input: Path, **kwargs: object
        ) -> None:
            self.input = actor_input
            self.extra_input = self._extra_shared_input()
            self.extra_resources = self._extra_shared_resources()

        def get_trained_model(self) -> list[Path]:
            return [tmp_path / "models" / "Model.model"]

    monkeypatch.setattr(
        "remote_handler.core.cluster_config.ClusterConfig", ClusterConfig
    )
    monkeypatch.setattr(
        "remote_handler.core.file_handler.RemoteFileSystem", RemoteFileSystem
    )
    monkeypatch.setattr(
        "remote_handler.workflows.trainers.MaceModelTrainer", ModelTrainer
    )
    trainer = MaceScratchTrainer(
        remote_alias="GPU_SSH_ALIAS",
        remote_savepath="/remote",
        cluster={"partition": "gpu"},
        config_file="training.yaml",
    )

    trainer.update(tmp_path / "0", tmp_path / "training.extxyz")

    assert trainer.actor.kwargs["num_models"] == 1
    assert trainer.actor.kwargs["config_file"] == Path("training.yaml")
    assert trainer.actor.kwargs["training_script"] == (
        Path(__file__).parents[1]
        / "src"
        / "mlip_rft"
        / "mace_scratch_training.py"
    )
    assert "foundation_model" not in trainer.actor.kwargs
    assert trainer.actor.input == tmp_path / "training.extxyz"
    assert trainer.actor.extra_input == {}
    assert trainer.actor.extra_resources == []

    validation_input = tmp_path / "validation.extxyz"
    trainer.update(
        tmp_path / "0",
        tmp_path / "training.extxyz",
        validation_input=validation_input,
    )

    assert trainer.actor.extra_input == {
        "validation_database_files": [
            f"{SHARED_RESOURCE_PREFIX}/validation.extxyz"
        ]
    }
    assert trainer.actor.extra_resources == [validation_input]
    assert trainer.get_output() == tmp_path / "models" / "Model.model"


def test_lora_payload_forces_required_mace_configuration():
    payload = (
        Path(__file__).parents[1]
        / "src"
        / "mlip_rft"
        / "mace_lora_training.py"
    ).read_text()

    for setting in (
        "foundation_model=",
        "lora=True",
        "multiheads_finetuning=False",
        "enable_cueq=False",
        "training_seed.json",
    ):
        assert setting in payload


def _lora_payload_inputs(tmp_path: Path, **extra: object) -> Path:
    train_file = tmp_path / "train.extxyz"
    config_file = tmp_path / "training.yaml"
    train_file.write_text("train")
    config_file.write_text("model: ScaleShiftMACE\n")
    (tmp_path / "foundation.model").write_text("model")
    (tmp_path / "input_train.json").write_text(
        json.dumps(
            {
                "database_files": [train_file.name],
                "train_runner": "mace_run_train",
                "config_file": config_file.name,
                "foundation_model": "foundation.model",
                "model_name": "Model",
                "seed": 7,
                "lora_rank": 8,
                "lora_alpha": 4.0,
                "E0s": "foundation",
                **extra,
            }
        )
    )
    return train_file


def _run_lora_payload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    split_db: object,
) -> dict[str, object]:
    calls: dict[str, object] = {}

    def run_training(**kwargs: object) -> None:
        calls.update(kwargs)

    monkeypatch.setattr(
        mace_lora_training,
        "combine_databases",
        lambda files, root: root / files[0],
    )
    monkeypatch.setattr(mace_lora_training, "split_db", split_db)
    monkeypatch.setattr(
        mace_lora_training, "run_training_from_config", run_training
    )
    monkeypatch.setattr(
        mace_lora_training.sys,
        "argv",
        ["mace_lora_training.py", str(tmp_path)],
    )
    (tmp_path / "models").mkdir()
    mace_lora_training.main()
    return calls


def test_lora_payload_uses_explicit_validation_database(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    validation_file = tmp_path / "validation.extxyz"
    validation_file.write_text("validation")
    train_file = _lora_payload_inputs(
        tmp_path, validation_database_files=[validation_file.name]
    )

    def fail_split(*args: object, **kwargs: object) -> None:
        raise AssertionError("explicit validation must not be split")

    calls = _run_lora_payload(tmp_path, monkeypatch, fail_split)

    assert calls["train_file"] == train_file
    assert calls["valid_file"] == validation_file
    assert calls["lora"] is True


def test_lora_payload_retains_random_split_without_validation_database(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    train_file = _lora_payload_inputs(tmp_path, validation_fraction=0.5)
    split_train = tmp_path / "split_train.extxyz"
    split_validation = tmp_path / "split_validation.extxyz"
    split_calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    def split_database(*args: object, **kwargs: object):
        split_calls.append((args, kwargs))
        return split_train, split_validation

    calls = _run_lora_payload(tmp_path, monkeypatch, split_database)

    assert calls["train_file"] == split_train
    assert calls["valid_file"] == split_validation
    ((split_args, split_kwargs),) = split_calls
    assert split_args == (train_file, tmp_path / "db.extxyz")
    assert split_kwargs["validation_fraction"] == 0.5
    assert split_kwargs["seed"] == 7


def test_scratch_payload_uses_explicit_validation_database(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    train_file = tmp_path / "train.extxyz"
    validation_file = tmp_path / "validation.extxyz"
    config_file = tmp_path / "training.yaml"
    train_file.write_text("train")
    validation_file.write_text("validation")
    config_file.write_text("model: MACE\n")
    (tmp_path / "input_train.json").write_text(
        json.dumps(
            {
                "database_files": [train_file.name],
                "validation_database_files": [validation_file.name],
                "train_runner": "mace_run_train",
                "config_file": config_file.name,
                "model_name": "Model",
                "seed": 7,
            }
        )
    )
    calls: dict[str, object] = {}

    def fail_split(*args: object, **kwargs: object) -> None:
        raise AssertionError("explicit validation must not be split")

    def run_training(**kwargs: object) -> None:
        calls.update(kwargs)

    monkeypatch.setattr(mace_scratch_training, "split_db", fail_split)
    monkeypatch.setattr(
        mace_scratch_training, "run_training_from_config", run_training
    )
    monkeypatch.setattr(
        mace_scratch_training.sys,
        "argv",
        ["mace_scratch_training.py", str(tmp_path)],
    )

    mace_scratch_training.main()

    assert calls["train_file"] == train_file
    assert calls["valid_file"] == validation_file
    assert (tmp_path / "is_finished.info").read_text() == (
        "MACE training finished"
    )


def test_scratch_payload_retains_random_split_without_validation_database(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    train_file = tmp_path / "train.extxyz"
    config_file = tmp_path / "training.yaml"
    split_train = tmp_path / "split_train.extxyz"
    split_validation = tmp_path / "split_validation.extxyz"
    train_file.write_text("train")
    config_file.write_text("model: MACE\n")
    (tmp_path / "input_train.json").write_text(
        json.dumps(
            {
                "database_files": [train_file.name],
                "train_runner": "mace_run_train",
                "config_file": config_file.name,
                "model_name": "Model",
                "seed": 11,
                "validation_fraction": 0.2,
            }
        )
    )
    calls: dict[str, object] = {}

    def split_database(*args: object, **kwargs: object):
        calls["split"] = (args, kwargs)
        return split_train, split_validation

    def run_training(**kwargs: object) -> None:
        calls.update(kwargs)

    monkeypatch.setattr(mace_scratch_training, "split_db", split_database)
    monkeypatch.setattr(
        mace_scratch_training, "run_training_from_config", run_training
    )
    monkeypatch.setattr(
        mace_scratch_training.sys,
        "argv",
        ["mace_scratch_training.py", str(tmp_path)],
    )

    mace_scratch_training.main()

    assert calls["train_file"] == split_train
    assert calls["valid_file"] == split_validation
    split_args, split_kwargs = calls["split"]
    assert split_args == (train_file, tmp_path / "db.extxyz")
    assert split_kwargs["validation_fraction"] == 0.2
    assert split_kwargs["seed"] == 11


def test_sto_2x2_training_configuration_has_requested_parameters():
    root = Path(__file__).parents[1]
    config = yaml.safe_load(
        (root / "data/configs/trainings/mace-lora.sto-2x2.yaml").read_text()
    )
    workflow_path = (
        root / "data/configs/remote_workflows/remote-workflow.sto-2x2.toml"
    )

    assert config == {
        "model": "ScaleShiftMACE",
        "device": "cuda",
        "default_dtype": "float64",
        "batch_size": 4,
        "valid_batch_size": 1,
        "max_num_epochs": 100,
        "ema": True,
        "ema_decay": 0.995,
        "energy_weight": 1.0,
        "forces_weight": 1.0,
        "energy_key": "REF_energy",
        "forces_key": "REF_forces",
    }
    stages = load_remote_workflow_config(workflow_path).stages
    sampler, _, evaluator, trainer = stages
    assert trainer.name == "trainer"
    assert "validation_fraction" not in trainer.settings
    assert trainer.training_verification["validation_per_stoichiometry"] == 1
    assert trainer.training_verification["validation_seed"] == 20261013
    assert (
        Path(trainer.settings["foundation_model"]).name
        == "mace-matpes-r2scan-0.model"
    )
    assert (
        sampler.settings["remote_savepath"]
        == trainer.settings["remote_savepath"]
    )
    assert evaluator.settings["incar_kwargs"]["metagga"] == "R2SCAN"
    assert trainer.settings["lora_rank"] == 8
    assert trainer.settings["lora_alpha"] == 4.0


def test_sto_lora_training_uses_foundation_model_dtype():
    root = Path(__file__).parents[1]
    config = yaml.safe_load(
        (root / "data/configs/trainings/mace-lora.sto-2x2.yaml").read_text()
    )

    assert config["default_dtype"] == "float64"


@pytest.mark.parametrize(
    ("rank", "alpha", "E0s"),
    [(0, 1.0, "foundation"), (4, 0.0, "foundation"), (4, 1.0, "")],
)
def test_lora_trainer_rejects_invalid_parameters(
    rank: int, alpha: float, E0s: str
):
    with pytest.raises(ValueError):
        MaceLoraTrainer(
            remote_alias="datalab",
            remote_savepath="/remote",
            cluster={},
            config_file="training.yaml",
            foundation_model="foundation.model",
            lora_rank=rank,
            lora_alpha=alpha,
            E0s=E0s,
        )
