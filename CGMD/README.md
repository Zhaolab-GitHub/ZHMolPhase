# DDX4N1 MD simulations

## Install

Run these commands from the repository root.

```bash
conda env create -f environment.yml
conda activate calvados
python -m pip install "git+https://github.com/KULL-Centre/CALVADOS.git@dc5beac158b72262f585947487c1dd8ef1602a18"
```

## View or run a simulation

Open `production_start.pdb` (after minimization, t = 0) and
`production_final.pdb` (t = 5 μs) in the corresponding `WT/repN/` or
`CS/repN/` directory, where `N` is 1, 2, or 3.

The corresponding simulation input files, including sequence files, configuration files, and force field parameters, are also provided.

To run a simulation with the supplied starting inputs, use a working copy
and a CUDA-capable NVIDIA GPU. Select `WT` or `CS` and replica 1, 2, or 3.

```bash
python scripts/run_simulation.py --system WT --replica 1
```

The starting-configuration generator is `scripts/generate_initial_configs.py`.

## Reproduce assembly panels

Place the DCD segments and `trajectory_manifest.csv` for all six runs in their
matching replica directories, then run:

```bash
python scripts/make_assembly_abcd_rep3.py
```

The CSV, PNG, and PDF are written to `analysis/`. Use `--plot-only` to redraw
from the generated CSV. Plotting requires Times New Roman.
