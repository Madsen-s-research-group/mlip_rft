"""Remote payload for one-model MACE LoRA finetuning."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

from remote_handler.exceptions import ScriptInputError
from remote_handler.scripts.input_models import MaceFinetuningInput
from remote_handler.scripts.mace.mace_utils import (
    combine_databases,
    run_training_from_config,
    split_db,
)


def _validation_database(validation_files: list[str], calcpath: Path) -> Path:
    """Resolve or combine an explicit, pre-split validation database."""
    if not validation_files:
        raise ScriptInputError("validation_database_files cannot be empty")
    for database_file in validation_files:
        if not (calcpath / database_file).exists():
            raise ScriptInputError(
                "validation database file does not exist: "
                f"{calcpath / database_file}"
            )
    if len(validation_files) == 1:
        return calcpath / validation_files[0]
    combine_path = calcpath / "validation_database"
    combine_path.mkdir(exist_ok=True)
    return combine_databases(
        [str((calcpath / path).resolve()) for path in validation_files],
        combine_path,
    )


def main() -> None:
    """Train one LoRA-adapted MACE model in a remote-handler calculation."""
    calcpath = Path(sys.argv[1])
    input_path = calcpath / "input_train.json"
    raw_input = json.loads(input_path.read_text())
    input_config = MaceFinetuningInput.from_dict(raw_input)
    input_config.validate(calcpath)

    database_path = combine_databases(input_config.database_files, calcpath)
    validation_files = raw_input.get("validation_database_files")
    if validation_files is None:
        train_path, valid_path = split_db(
            database_path,
            calcpath / "db.extxyz",
            do_return_path=True,
            validation_fraction=input_config.validation_fraction,
            seed=input_config.seed,
        )
    else:
        train_path = database_path
        valid_path = _validation_database(validation_files, calcpath)
    run_training_from_config(
        config_file=calcpath / "mace_config.yaml",
        user_config_file=calcpath / input_config.config_file,
        model_name=input_config.model_name,
        seed=input_config.seed,
        train_file=train_path,
        valid_file=valid_path,
        train_runner=input_config.train_runner,
        storage_dir=calcpath,
        logger=logging.getLogger(),
        foundation_model=str(
            (calcpath / input_config.foundation_model).resolve()
        ),
        lora=True,
        lora_rank=raw_input["lora_rank"],
        lora_alpha=raw_input["lora_alpha"],
        E0s=raw_input["E0s"],
        multiheads_finetuning=False,
        enable_cueq=False,
    )
    (calcpath / "models" / "training_seed.json").write_text(
        json.dumps({"seed": input_config.seed}) + "\n"
    )
    (calcpath / "is_finished.info").write_text("MACE LoRA training finished")


if __name__ == "__main__":
    main()
