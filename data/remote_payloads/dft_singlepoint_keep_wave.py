"""VASP single point that keeps the wavefunctions out of the collected calcdir.

Same as remote_handler's shipped ``dft_singlepoint.py``, plus one step after a
successful run: ``vaspwave.h5`` is moved to
``$MLIP_RFT_WAVE_KEEP_DIR/<stoms_structure_id>/vaspwave.h5`` so that result
collection, which downloads every calcdir in full, does not copy it. A small
``vaspwave.h5.moved`` file records the new location. If the variable is unset
or the move fails, the file stays in place; the DFT result is never affected.
"""

import os
import shutil
import sys
from pathlib import Path

import ase.io
from ase.calculators.singlepoint import SinglePointCalculator
from ase.calculators.vasp import Vasp
from remote_handler.scripts.input_models import DftSinglepointInput

WAVE_FILE = "vaspwave.h5"
KEEP_DIR_VARIABLE = "MLIP_RFT_WAVE_KEEP_DIR"


def keep_wave_outside(calcpath: Path, atoms) -> None:
    wave = calcpath / WAVE_FILE
    keep_root = os.environ.get(KEEP_DIR_VARIABLE)
    if not keep_root or not wave.is_file():
        print(f"Leaving {wave} in place ({KEEP_DIR_VARIABLE}={keep_root!r}).")
        return
    name = atoms.info.get("stoms_structure_id") or calcpath.name
    target = Path(keep_root) / str(name) / WAVE_FILE
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            raise FileExistsError(f"{target} already exists")
        shutil.move(wave, target)
    except Exception as exc:  # noqa: BLE001 - never fail a finished DFT run
        print(f"Could not move {wave} to {target}: {exc}")
        return
    (calcpath / (WAVE_FILE + ".moved")).write_text(f"{target}\n")
    print(f"Moved {wave} to {target}")


# ----------------------------------------------------------------------
# Load and validate input configuration
# ----------------------------------------------------------------------
calcpath = Path(sys.argv[1])
INPUTFILE = calcpath / "input_dft.json"
input_config = DftSinglepointInput.from_file(INPUTFILE)
input_config.validate(calcpath)
# ----------------------------------------------------------------------

atoms = ase.io.read(calcpath / input_config.DATABASE)

try:
    at = ase.io.read(calcpath / "vasprun.xml")
    repeat_calculation = False
except Exception:
    repeat_calculation = True

if not repeat_calculation:
    raise Exception("Calculation already ran succesfully. Skipping it.")

print(atoms)

VASP_calculator_args = {
    "command": input_config.launch_command,  # TODO: prun?
    "txt": "vasp.out",
}

VASP_config = {**VASP_calculator_args, **input_config.INCAR_kwargs}
paw_path = os.environ.get("VASP_PP_PATH", None)
print(f"Using PAW potentials from: {paw_path}")
Vasp.xc_defaults["r2scan"] = {"metagga": "R2SCAN"}
atoms.calc = Vasp(directory=calcpath, **VASP_config)

energy = atoms.get_potential_energy()
forces = atoms.calc.results["forces"]
atoms.calc = SinglePointCalculator(atoms, energy=energy, forces=forces)

ase.io.write(calcpath / ("dft_" + input_config.DATABASE), atoms)

with open(calcpath / "is_finished.info", "w") as f:
    f.write("I'm a finished DFT run")

keep_wave_outside(calcpath, atoms)
