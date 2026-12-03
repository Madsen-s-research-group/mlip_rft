# Campaign configuration

The campaign TOML is the composition root. Paths in each authored config are
resolved relative to that config, not the current shell directory.

- **Campaign:** label, ledger/work paths, ordered iteration manifests, remote
  workflow, stage bounds, and archive/recovery policies.
- **Iteration manifests:** deterministic sampling seeds, execution device/dtype,
  and per-run sampling-config overrides.
- **Sampling:** reusable geometry, founder, CMA-ES, recording, and relaxation
  settings. A run's `sampling_config` overrides the iteration default.
- **Founder:** base slab, tiling, building blocks, and placement settings.
- **Remote workflow:** ordered actors, model inputs, training config, remote
  environments, and stage archives.

The supplied [STO 2×2 protocol](sto-2x2-campaign-setup.md) is the worked example.

## Stage bounds

`entry_stage` bounds the first iteration only. `final_stage` bounds the last
iteration only; intermediate iterations run the full workflow. The supplied
campaign ends with `final_stage = "selector"`, so its final winners need the
[separate final evaluation](running-campaigns.md#final-vasp-evaluation).

## Multiple stoichiometries

Each iteration mixes five founder compositions through run-level
`sampling_config` entries. The selector's `group_key = "cmaes_stoichiometry"`
keeps energy-bin selection separate per composition. The trainer still runs
once per iteration, on the combined accumulated data.

## Per-stoichiometry validation sets

The trainer's `training_verification` specifies `validation_per_stoichiometry = 1`
and `validation_seed = 20261013`. One newly evaluated structure per composition
is assigned to validation at each training iteration. Earlier assignments
persist, so structures do not move between training and validation. This mode
must not be combined with `validation_fraction`.

## Recovery count

`campaign.recovery_policy.minimum_successful_count` is one value, not a
per-iteration schedule. It must not exceed the smallest selected count across
iterations. It tolerates a count of failures; it does not retry failed VASP
jobs. The supplied campaign requires all 25 training-iteration selections.

## Slurm array limits

Each sampling iteration submits one Slurm array containing all its runs.
The example has 50 tasks and throttles simultaneous execution to six.
An account submission limit applies to the whole array plus other queued
jobs, not just the throttle. Check your account limits before submission.

## New campaign state

Use distinct ledger, local work, and remote work paths for a new campaign.
Existing progress resumes the previous run. Preserve prior outputs when
changing the protocol; do not reset a campaign by editing its progress JSON.
