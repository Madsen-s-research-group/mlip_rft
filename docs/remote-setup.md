# Remote setup

The local process orchestrates the campaign. Sampling and training run on a
GPU Slurm resource, while VASP evaluations run on a CPU/MPI Slurm resource.
They may be on the same cluster if the configuration is adjusted accordingly.

## Local machine

- Install the project and obtain the model as described in the
  [README](https://github.com/Madsen-s-research-group/mlip_rft#setup).
- Configure SSH authentication and the machine aliases used by
  `remote_handler`. Its [public documentation](https://nunglert.github.io/remote_handler/)
  describes the remote configuration and SSH setup.
- The example aliases are `gpu-cluster` and `vasp-cluster`. Map them to your
  hosts, or replace them consistently in the workflow TOMLs and remote-handler
  configuration. Check access with `ssh gpu-cluster` and `ssh vasp-cluster`.

## Remote software

On the GPU resource, install this checkout in a Python 3.11 (or newer) environment named
`mlip-rft`, with the same project/dependency versions as the local installation.
The GPU software stack must support the installed PyTorch and MACE versions.
The Conda installation route in the README is suitable for remote environments;
install CUDA support appropriate to your cluster.

The CPU resource needs the Python packages used by the VASP payloads (including
ASE and `remote_handler`), MPI, and a working VASP executable and PAW potential
installation. The example environment is named `vasp_handler`. VASP 6.5.1 was
used for the study; the final evaluation requires an HDF5-enabled build for
`vaspwave.h5`. VASP and PAW potentials are obtained separately.

## Edit the supplied workflows

Both files need site-specific edits:

```text
data/configs/remote_workflows/remote-workflow.sto-2x2.toml
data/configs/remote_workflows/remote-workflow.sto-2x2-final-vasp.toml
```

Replace every `/path/to/...` value and review:

| Setting | Meaning |
| --- | --- |
| `remote_alias`, `cluster.remote_machine` | Configured remote-handler machine aliases |
| `remote_savepath`, `cluster.savepath` | Matching writable remote work directories for each stage |
| `partition` | GPU/CPU Slurm partitions available to your account |
| `conda_env`, `conda_source`, `conda_env_dir` | Environment name, Conda/Mamba executable location, and environment directory as expected by remote_handler |
| `template` | Slurm template supplied by remote_handler, or your own supported template |
| `slurm_header_add` | Node/rank/CPU/memory/time requests for the selected template and site |
| `cluster.environment.vasp` | VASP module setup and `VASP_PP_PATH` |
| `launcher`, `n_processors`, `num_parallel` | MPI launch command, resource count, and submission throttle |

The built-in `datalab.sh.j2` (GPU) and `dirona.sh.j2` (CPU) templates are shipped
by the public `remote_handler` dependency. These are template names, not a
requirement to use those hosts. Check the rendered job scripts on your site:
GPU requests and MPI layouts are cluster-dependent. The example VASP launch
uses `mpirun -np` with 32 ranks; adapt the launcher if your site requires Slurm
job steps instead.

Create the configured top-level remote work directories before submission.
The final VASP stage also sets `MLIP_RFT_WAVE_KEEP_DIR`; give it a writable,
separate storage path with space for the retained wavefunctions. If moving a
wavefunction fails, the payload leaves it in the task directory and collection
may download it instead.

The model is supplied from the local machine and transferred automatically.
Do not substitute personal paths with environment-variable expressions unless
the receiving configuration field explicitly supports expansion; use concrete
paths in the TOMLs.
