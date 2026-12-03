# MLIP RFT

MLIP RFT runs active-learning fine-tuning campaigns for machine-learned
interatomic potentials. The supplied application searches SrTiO3 2×2 surface
structures with CMA-ES and fine-tunes MACE with LoRA using VASP reference data.

The [repository README](https://github.com/Madsen-s-research-group/mlip_rft#setup) describes uv and
Conda installation and the required model download. Model weights are not
distributed with the source code.

## Workflow

```mermaid
flowchart LR
    S[CMA-ES sampler] --> B[Energy-bin selector]
    B --> V[VASP evaluator]
    V --> T[MACE LoRA trainer]
    T --> S
```

Five iterations train models. The sixth samples with the last trained model
and selects all 50 relaxed winners. A separate final VASP stage evaluates
those structures and retains wavefunctions for further analysis.

## Start here

1. Install dependencies and obtain the model using the README.
2. Configure [remote resources](remote-setup.md).
3. Review the [STO 2×2 protocol](sto-2x2-campaign-setup.md).
4. [Run and resume the campaign, then evaluate its final selection](running-campaigns.md).
5. Use [ledger provenance and analysis conventions](analysing-campaigns.md) to
   interpret the results.

The release contains the core campaign and final VASP evaluation. The source
code is MIT-licensed; see the
[license](https://github.com/Madsen-s-research-group/mlip_rft/blob/main/LICENSE).
