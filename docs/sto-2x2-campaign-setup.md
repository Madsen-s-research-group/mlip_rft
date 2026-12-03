# STO 2×2 campaign protocol

The entry point is `data/configs/campaigns/campaign.sto-2x2.toml`.
It combines five sampling → selection → VASP → training cycles with a sixth
sampling → selection cycle. The final selection is evaluated separately.

## Slab and founder compositions

Founders tile `data/inputs/POSCAR_STO_slab_1x1` in plane by 2×2. The resulting
fixed slab core has composition O68 Sr20 Ti20. TiO2 and TiO building blocks are
placed on the top face and inverted onto the bottom face. Founder generation
only moves the added units, never the slab atoms.

| Founder suffix | TiO2 units per face | TiO units per face | Added composition per face | Full composition |
| --- | ---: | ---: | --- | --- |
| `ti6o6` | 0 | 6 | Ti6O6 | O80 Sr20 Ti32 |
| `ti6o7` | 1 | 5 | Ti6O7 | O82 Sr20 Ti32 |
| `ti6o8` | 2 | 4 | Ti6O8 | O84 Sr20 Ti32 |
| `ti7o8` | 1 | 6 | Ti7O8 | O84 Sr20 Ti34 |
| `ti7o9` | 2 | 5 | Ti7O9 | O86 Sr20 Ti34 |

## Schedule

| Iteration | Master seed | Sampling runs | Selected | Next step |
| --- | ---: | ---: | ---: | --- |
| 0 | 9201 | 50 | 25 | VASP and train |
| 1 | 9202 | 50 | 25 | VASP and train |
| 2 | 9203 | 50 | 25 | VASP and train |
| 3 | 9204 | 50 | 25 | VASP and train |
| 4 | 9205 | 50 | 25 | VASP and train |
| 5 | 9206 | 50 | 50 | Separate final VASP evaluation |

Every iteration contains 10 runs per stoichiometry. The manifests preserve
explicit founder/evolution seeds; those are part of the scientific protocol.
Sampling uses CUDA and `float32`, a CMA-ES population of 50, up to 750
generations, and a step size of 0.25. Relaxation uses `fmax = 0.001` and up to
1000 steps. Consult the supplied sampling/founder TOMLs for all settings.

## Selection and reference calculations

Selection uses energy bins independently per `cmaes_stoichiometry`, with
initial width 0.5, shrink factor 0.8, and minimum width 1e-6. Iterations 0–4
select five structures per composition; iteration 5 keeps all ten.

VASP single points use R2SCAN, a non-Gamma-centered 2×2×1 mesh, `ENCUT = 440`,
`EDIFF = 1e-5`, `ISMEAR = 0`, `SIGMA = 0.02`, and `LASPH = true`. The method
identifier is `vasp/6.5.1-r2scan-normal-2x2x1`. The final evaluator adds projected
DOS and HDF5 wavefunctions. See [VASP settings](vasp-settings.md).

## Training

Each iteration fits LoRA on the same static foundation model, using all
reference data collected so far. Weights do not continue from the preceding
trained model. The resulting model drives sampling in the next iteration.

- `ScaleShiftMACE`, LoRA rank 8 and alpha 4.0, `E0s = "foundation"`
- `float64`, training and validation batch sizes 4 and 1
- At most 100 epochs, with EMA and equal energy/force weights
- One new validation structure per stoichiometry per iteration, with fixed
  split seed 20261013; previous assignments are preserved

After iteration `n` (0–4), the training set contains `20 × (n + 1)` structures
and the validation set `5 × (n + 1)`, when all expected evaluations succeed.
Training seeds are generated at runtime and saved beside collected models;
fixed sampling seeds alone do not guarantee identical trained weights.

## Configuration map

```text
campaign.sto-2x2.toml
  -> iteration.sto-2x2[-001 ... -005].toml
       -> sampling.sto_2x2_<composition>.toml
            -> founder.sto_2x2_<composition>.toml
                 -> inputs/POSCAR_STO_slab_1x1
  -> remote-workflow.sto-2x2.toml
       -> mace-lora.sto-2x2.yaml
       -> models/mace-matpes-r2scan-0.model
final selection -> remote-workflow.sto-2x2-final-vasp.toml
                    -> remote_payloads/dft_singlepoint_keep_wave.py
```

Before running, complete [remote setup](remote-setup.md), then follow
[Running campaigns](running-campaigns.md).
