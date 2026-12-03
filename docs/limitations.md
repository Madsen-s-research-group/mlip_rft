# Limitations

## Reproducibility

The exact study foundation model differs bytewise from the current official
download. The README records both checksums; the authors can provide the study
model on request. The original download date and reason for the difference
are unknown. Sampling seeds are explicit, but training seeds are generated at
runtime and saved with outputs. GPU/software differences can also affect
numerical results.

## Remote execution

The examples require configured remote Slurm resources, software environments,
and a separate VASP/PAW installation. Scheduler requests, MPI launch commands,
and environment activation must be adapted to the local site.

Each sampling iteration submits one array. Execution throttling does not
reduce the array's account submission count. See [configuration](campaigns.md).

## Failure recovery

`minimum_successful_count` is one campaign-wide threshold, not a per-iteration
schedule. It provides count-based tolerance; it does not automatically retry
or replace failed VASP jobs. See [failure handling](running-campaigns.md#failure-handling).

## Force and validation interpretation

Stored forces are raw calculator forces, including atoms constrained during
relaxation. Filter deliberately when comparing movable-atom forces.
Validation structures are excluded from fitting but used for epoch selection;
they do not constitute an independent test set.

## Final-stage outputs

The campaign ends at selection. Its final VASP evaluation is separate;
standalone result import adds evaluations but does not create a campaign
`results` aggregation. Retained wavefunctions remain remotely unless a move
fails. See [running campaigns](running-campaigns.md#final-vasp-evaluation).
