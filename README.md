# MLIP RFT

Active-learning fine-tuning of a machine-learned interatomic potential for
SrTiO3 (STO) 2×2 surfaces. The application combines CMA-ES structure sampling,
energy-bin selection, VASP evaluation, and MACE LoRA training. STOMS records
structures, evaluations, selections, and training provenance in a local ledger;
`remote_handler` runs the computational stages on remote Slurm resources.

The supplied example covers five surface stoichiometries, five training
iterations, a final sampling/selection iteration, and a separate final VASP
evaluation. See the [campaign protocol](docs/sto-2x2-campaign-setup.md).

## Setup

1. Install the software dependencies using uv or Conda below.
2. Obtain and verify the [required foundation model](#required-foundation-model).
3. Configure [SSH, remote environments, and Slurm settings](docs/remote-setup.md).
4. Run the [campaign and final evaluation](docs/running-campaigns.md).

### Install with uv (default)

Requirements: Git, Python 3.11 or newer, and [uv](https://docs.astral.sh/uv/).
From a clone of this repository:

```bash
uv sync
```

This installs the project and its default development dependency group into
`.venv`. For the complete development/documentation environment:

```bash
uv sync --all-groups
uv run pytest
uv run --group docs mkdocs build --strict
```

This project is distributed through GitHub, not PyPI. Its dependencies are
obtained from their public package indexes or Git repositories. Git LFS is not
required. Installation does not download the foundation model or provision the
remote resources.

### Install with Conda instead

Use Conda to provide Python (3.11 or newer) and pip, then install this checkout with pip:

```bash
conda create --name mlip-rft python=3.11 pip
conda activate mlip-rft
pip install -e .
```

For local checks and documentation, also install:

```bash
pip install 'pytest>=9.1.1' 'mkdocs>=1.6' 'mkdocs-mermaid2-plugin>=1.2'
pytest
mkdocs build --strict
```

The pip route resolves the dependency constraints in `pyproject.toml`; it does
not consume `uv.lock`. Use the uv route when the locked environment is needed.
In the Conda environment, run the installed `mlip-rft-*` commands directly,
omitting the `uv run` prefix used in the documentation. Remote Conda environments
are separate installations; see [remote setup](docs/remote-setup.md).

## Required foundation model

**A foundation-model file is necessary to run the STO 2×2 campaign.** Model
weights are not included in this repository. `uv sync` and pip install software
dependencies only; neither downloads this model.

The supplied workflow expects **MACE-MATPES-r2SCAN-0** at:

```text
models/mace-matpes-r2scan-0.model
```

The authors can provide the **exact foundation model used in the study on
request**. Its SHA-256 checksum is:

```text
83a69166ac94daeb1ee35c09794d89cb0ae8a071d2afd9012fb0365a011d7474
```

The original download date is unknown. This file is 79,472,653 bytes and is not
byte-identical to the current official upstream asset. The reason for that
difference has not been established. For exact reproduction, request the study
model, save it at the path above, and verify it:

```bash
sha256sum --check <<'EOF'
83a69166ac94daeb1ee35c09794d89cb0ae8a071d2afd9012fb0365a011d7474  models/mace-matpes-r2scan-0.model
EOF
```

### Official upstream download

The official [release `mace_matpes_0`](https://github.com/ACEsuit/mace-foundations/releases/tag/mace_matpes_0)
provides `MACE-matpes-r2scan-omat-ft.model`. To use that asset, save it under
the filename expected by the supplied configs:

```bash
mkdir -p models
curl --fail --location \
  --output models/mace-matpes-r2scan-0.model \
  https://github.com/ACEsuit/mace-foundations/releases/download/mace_matpes_0/MACE-matpes-r2scan-omat-ft.model
sha256sum --check <<'EOF'
8f147ecffa1d06a696e5648b13b81abda9c96fda9d0fb3faba3cd3fb27d9bba9  models/mace-matpes-r2scan-0.model
EOF
```

This upstream asset is 79,470,738 bytes; its checksum was calculated directly
from the official download. Record your download date and checksum. It is not
a byte-identical substitute for the study model.

The model is distributed under the upstream
[Academic Software License (ASL)](https://github.com/gabor1/ASL), separately from
this project's software license. See the
[upstream model documentation](https://github.com/ACEsuit/mace-foundations#models)
for citation and attribution instructions.

Keep the verified model on the local campaign-driving machine. The sampler
and trainer transfer their model inputs through `remote_handler`; manual
copies to each remote machine are unnecessary.

## Run

After [configuring the remote resources](docs/remote-setup.md):

```bash
uv run mlip-rft-run-campaign data/configs/campaigns/campaign.sto-2x2.toml
```

The last campaign iteration stops at selection. Its separate VASP evaluation
is described in [Running campaigns](docs/running-campaigns.md#final-vasp-evaluation).
Re-running the campaign command resumes incomplete stages from the persisted
progress cursor.

## Documentation and license

- [Documentation overview](docs/index.md)
- [Campaign protocol and configuration](docs/sto-2x2-campaign-setup.md)
- [Limitations](docs/limitations.md)

The source code is licensed under the [MIT License](LICENSE). Foundation
models, VASP, and dependencies retain their respective licenses.
