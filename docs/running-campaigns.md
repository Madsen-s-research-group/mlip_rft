# Running campaigns

Complete the model installation and [remote setup](remote-setup.md) first.
Run commands from the repository root. In an activated Conda installation,
omit `uv run` when invoking installed commands.

## Launch and resume

```bash
uv run mlip-rft-run-campaign data/configs/campaigns/campaign.sto-2x2.toml
```

State is written to `results/sto-2x2.ledger` and
`results/sto-2x2-work/AL_progress.json`. Re-run the same command to resume
incomplete stages. Do not edit the progress file by hand.

Iterations 0–4 train one model each; iteration 5 stops after selecting 50
structures. Collected models are in `results/sto-2x2-work/trainer_output/`,
named `trainer_it0_0.model` through `trainer_it4_0.model`. Each model has its
training seed recorded in a neighboring JSON file.

## Final VASP evaluation

The final evaluation is a separate stage, not part of the campaign loop.
Export the canonical final selection from the existing ledger:

```bash
uv run mlip-rft-stage export-selection results/sto-2x2.ledger \
  results/sto-2x2-final-input.extxyz --campaign sto-2x2 --iteration 5
```

This reads the `vasp-selection` aggregation for iteration 005, preserves its
member order, and attaches `stoms_structure_id` for result matching. It does
not add records to the ledger. The output path must not already exist.

After configuring the final evaluator's remote paths and wavefunction storage:

```bash
uv run mlip-rft-stage dft submit \
  data/configs/remote_workflows/remote-workflow.sto-2x2-final-vasp.toml evaluator \
  results/sto-2x2-final-input.extxyz \
  --workdir results/sto-2x2-final-work \
  --manifest results/sto-2x2-final-work/task.json
```

Collect using the persisted manifest:

```bash
uv run mlip-rft-stage dft collect results/sto-2x2-final-work/task.json
```

The command prints the collected ExtXYZ path. The manifest's `output` records
it. Collection without `--ledger` does not import evaluations into STOMS.
Wavefunctions normally remain remotely under
`$MLIP_RFT_WAVE_KEEP_DIR/<stoms_structure_id>/vaspwave.h5`; a
`vaspwave.h5.moved` marker records the retained path. If moving fails, the
wavefunction remains in the task directory and is collected with it.

To import collected energies/forces, first back up the completed ledger, then
explicitly request import:

```bash
cp results/sto-2x2.ledger results/sto-2x2.before-final-import.ledger
uv run mlip-rft-stage dft collect results/sto-2x2-final-work/task.json \
  --ledger results/sto-2x2.ledger \
  --method vasp/6.5.1-r2scan-normal-2x2x1
```

Use a fresh backup filename if one already exists. Import verifies structure
content and requires `REF_energy` and `REF_forces`. It adds evaluations but
does not create a campaign `results` aggregation or advance the campaign
cursor. Keep the final selection and task manifest as the membership/provenance
references. These commands do not produce STM images.

## Failure handling

Campaign recovery counts successful results but does not automatically retry
or replace failed VASP jobs. Missing IDs, changed structure content, parser
errors, and reference-data mismatches require investigation before resuming.
Preserve the ledger, local work directory, and task manifests. Do not mutate
immutable aggregation membership or edit progress state to bypass a failure.
