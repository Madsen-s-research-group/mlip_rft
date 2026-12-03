# Analysing campaigns

## Use ledger membership and provenance

Build datasets from ledger aggregations and tags. Run IDs restart at
`run_000` in every iteration; a run ID alone does not identify a structure.
Use the campaign label, iteration, role, and STOMS structure ID together.

Aggregation external keys have the form
`campaign:sto-2x2:iteration:<nnn>:aggregation:<kind>`. Useful kinds include
`sampled-relaxed-winners`, `vasp-selection`, `training-data`, `training-split`,
and `validation-split`. Training data are cumulative; avoid counting the same
structure repeatedly when combining iteration exports.

The final standalone evaluation adds evaluations only when explicitly imported.
It does not automatically create a `results` aggregation. Use the iteration-005
selection to identify its structures and the DFT method identifier to locate
their reference evaluations.

## Identify models by checksum

Sampling records identify the foundation or trained model and store its SHA-256
in method parameters. Use those hashes when comparing evaluations. A model
filename alone is not a reproducible identifier. The README records the exact
study foundation-model hash and its difference from the current upstream asset.

Each LoRA training call starts from the same foundation model, using a larger
accumulated dataset; it does not continue the previous trained weights.
Training seeds are generated at runtime and recorded with the model outputs.

## Compare like with like

- Compare energies and ranking metrics separately per stoichiometry unless
  composition-dependent reference energies have been defined.
- Structures relaxed under a model favor that model in force comparisons.
  Include structures sampled by different models when assessing transfer.
- The fixed validation split is held out from fitting, but it is used for
  epoch selection and is not an independent test set.
- Recorded forces are raw calculator forces, including fixed atoms. Define
  the movable-atom subset explicitly for overlayer-only force metrics.

## Ledger handling

Check that a ledger exists before opening it: STOMS can create a missing path.
Do not write while a campaign is running. Back up the completed ledger before
imports or other writes. Keep analysis exports separate from the campaign's
working directory.
