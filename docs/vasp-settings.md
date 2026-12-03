# VASP settings

The supplied STO 2×2 reference calculations use fixed geometries with R2SCAN.
The authoritative settings are in the evaluator stages of the workflow TOMLs.

| Setting | Value |
| --- | --- |
| Functional | `METAGGA = R2SCAN`, no separate `xc` selector |
| Plane-wave cutoff | `ENCUT = 440` eV |
| Electronic convergence | `EDIFF = 1e-5` eV |
| k-point mesh | 2×2×1 Monkhorst–Pack, `gamma = false` |
| Smearing | `ISMEAR = 0`, `SIGMA = 0.02` eV |
| Geometry | `NSW = 0`, `IBRION = -1` |
| SCF controls | `IALGO = 38`, `NELM = 200`, `NELMIN = 6`, `NELMDL = -10` |
| Other controls | `LASPH = true`, `LMIX_TAU = true`, `LREAL = Auto` |
| MPI decomposition | `NCORE = 4`, `KPAR = 2`, 32 ranks in the example |

The study used VASP 6.5.1. Preserve the scientific settings when adapting
machine paths and scheduler settings. PAW potentials and their installation
must be supplied separately; the config uses ASE's `pp = "./PBE"` lookup under
the remote potential installation.

## Final evaluator

The separate final evaluation uses the same energy/force settings and adds
`LORBIT = 11`, `NEDOS = 4001`, `LWAVE = true`, and `LH5 = true`. Its custom
payload moves `vaspwave.h5` out of the collected directory into the configured
wavefunction store. The build must support HDF5 wavefunction output.

## Site-dependent execution

The example uses a pure-MPI 32-rank job and `mpirun -np`. Match the Slurm
allocation and launcher to the site's MPI installation. `NCORE` describes band
parallelism, not the requested CPU count. Do not treat these resource values
as a convergence test or a universal recommendation for other systems.

## References

- [VASP: METAGGA](https://www.vasp.at/wiki/index.php/METAGGA)
- [VASP: NCORE](https://www.vasp.at/wiki/index.php/NCORE)
- [VASP: KPAR](https://www.vasp.at/wiki/index.php/KPAR)
- [VASP: KPOINTS](https://www.vasp.at/wiki/index.php/KPOINTS)
- [VASP: LH5](https://www.vasp.at/wiki/index.php/LH5)
