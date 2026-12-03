"""Remote payload for one-model MACE training from random initialization."""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from pathlib import Path

from remote_handler.exceptions import ScriptInputError
from remote_handler.scripts.input_models import MaceTrainingInput
from remote_handler.scripts.mace.mace_utils import (
    combine_databases,
    run_training_from_config,
    split_db,
)


@dataclass
class MaceScratchTrainingInput(MaceTrainingInput):
    """Input configuration with an optional pre-split validation database."""

    validation_database_files: list[str] | None = None

    def validate(self, root: Path | None = None) -> None:
        """Validate the training and optional validation database paths."""
        super().validate(root)
        if self.validation_database_files is None:
            return
        if not self.validation_database_files:
            raise ScriptInputError("validation_database_files cannot be empty")
        if root is None:
            return
        for database_file in self.validation_database_files:
            path = Path(database_file)
            resolved = path if path.is_absolute() else root / path
            if not resolved.exists():
                raise ScriptInputError(
                    f"validation database file does not exist: {resolved}"
                )


def _combine_databases(
    database_files: list[str], calcpath: Path, subdirectory: str
) -> Path:
    """Combine a database group without colliding with another group."""
    if len(database_files) == 1:
        return calcpath / database_files[0]

    combine_path = calcpath / subdirectory
    combine_path.mkdir(exist_ok=True)
    absolute_files = [
        str((calcpath / database_file).resolve())
        for database_file in database_files
    ]
    return combine_databases(absolute_files, combine_path)


def main() -> None:
    """Train one MACE model in a remote-handler calculation."""
    calcpath = Path(sys.argv[1])
    input_path = calcpath / "input_train.json"
    input_config = MaceScratchTrainingInput.from_file(input_path)
    input_config.validate(calcpath)

    train_path = _combine_databases(
        input_config.database_files, calcpath, "train_database"
    )
    if input_config.validation_database_files is None:
        train_path, valid_path = split_db(
            train_path,
            calcpath / "db.extxyz",
            do_return_path=True,
            validation_fraction=input_config.validation_fraction,
            seed=input_config.seed,
        )
    else:
        valid_path = _combine_databases(
            input_config.validation_database_files,
            calcpath,
            "validation_database",
        )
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
    )
    (calcpath / "is_finished.info").write_text("MACE training finished")


if __name__ == "__main__":
    main()
