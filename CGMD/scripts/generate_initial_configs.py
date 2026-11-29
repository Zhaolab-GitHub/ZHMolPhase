"""Add reproducible, homogeneous, sequence-paired starts without replacing existing ones."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from pilot_config import (
    BASE_CONFORMATION_SEED,
    BOX_LENGTH_NM,
    CHAIN_LENGTH,
    FASTAS,
    GEOMETRY_SEEDS,
    INITIAL_PLACEMENT_CUTOFF_NM,
    N_CHAINS,
    PROJECT,
    RESIDUES,
)
from qc_utils import frame_qc
from sequence_utils import validate_pair


def make_self_avoiding_chain(seed: int) -> np.ndarray:
    """Build one noncompact random-coil backbone with 0.38-nm bonds."""
    rng = np.random.default_rng(seed)
    for attempt in range(500):
        xyz = np.zeros((CHAIN_LENGTH, 3), dtype=float)
        direction = rng.normal(size=3)
        direction /= np.linalg.norm(direction)
        ok = True
        for i in range(1, CHAIN_LENGTH):
            placed = False
            for _ in range(2000):
                trial_direction = 0.30 * direction + rng.normal(size=3)
                trial_direction /= np.linalg.norm(trial_direction)
                candidate = xyz[i - 1] + 0.38 * trial_direction
                if i < 3 or np.min(np.linalg.norm(xyz[: i - 2] - candidate, axis=1)) >= 0.48:
                    xyz[i] = candidate
                    direction = trial_direction
                    placed = True
                    break
            if not placed:
                ok = False
                break
        if ok:
            xyz -= xyz.mean(axis=0)
            return xyz
    raise RuntimeError("could not generate the self-avoiding base conformation")


def stratified_centers(rng: np.random.Generator) -> np.ndarray:
    """One jittered point in each 5x5x4 stratum gives homogeneous coverage."""
    shape = np.array([5, 5, 4])
    cell = BOX_LENGTH_NM / shape
    centers = []
    for ix in range(shape[0]):
        for iy in range(shape[1]):
            for iz in range(shape[2]):
                center = (np.array([ix, iy, iz]) + 0.5) * cell
                center += rng.uniform(-0.18, 0.18, size=3) * cell
                centers.append(center)
    centers = np.asarray(centers)
    return centers[rng.permutation(len(centers))]


def residue_masses(sequence: str) -> np.ndarray:
    table = pd.read_csv(RESIDUES).set_index("one")
    masses = np.array([table.loc[aa, "MW"] for aa in sequence], dtype=float)
    masses[0] += 2.0
    masses[-1] += 16.0
    return masses


def mass_centered(base: np.ndarray, masses: np.ndarray) -> np.ndarray:
    return base - np.average(base, axis=0, weights=masses)


def place_replica(base: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Place rigid copies while rejecting any <1.05-nm interchain approach."""
    rng = np.random.default_rng(seed)
    centers = stratified_centers(rng)
    placed: list[np.ndarray] = []
    quaternions = []
    accepted_centers = []
    tree = None
    for chain_index in range(N_CHAINS):
        nominal = centers[chain_index]
        accepted = False
        for _ in range(20_000):
            rotation = Rotation.random(random_state=rng)
            quaternion = rotation.as_quat()
            target = np.mod(nominal + rng.uniform(-0.05, 0.05, 3), BOX_LENGTH_NM)
            candidate = rotation.apply(base) + target
            wrapped = np.mod(candidate, BOX_LENGTH_NM)
            if tree is not None:
                distances, _ = tree.query(wrapped, k=1)
                if float(np.min(distances)) < INITIAL_PLACEMENT_CUTOFF_NM:
                    continue
            placed.append(candidate)
            quaternions.append(quaternion)
            accepted_centers.append(target)
            all_wrapped = np.mod(np.concatenate(placed, axis=0), BOX_LENGTH_NM)
            tree = cKDTree(all_wrapped, boxsize=BOX_LENGTH_NM)
            accepted = True
            break
        if not accepted:
            raise RuntimeError(f"could not place chain {chain_index} without an interchain clash")
    return np.asarray(placed), np.asarray(accepted_centers), np.asarray(quaternions)


def plot_initial(replica: int, coordinates: np.ndarray, centers: np.ndarray, output: Path) -> None:
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"]})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), constrained_layout=True)
    colors = plt.cm.viridis(np.linspace(0.05, 0.95, N_CHAINS))
    wrapped = np.mod(coordinates, BOX_LENGTH_NM)
    for chain in range(N_CHAINS):
        axes[0].scatter(wrapped[chain, :, 0], wrapped[chain, :, 1], s=0.35, color=colors[chain], alpha=0.45)
        axes[1].scatter(wrapped[chain, :, 0], wrapped[chain, :, 2], s=0.35, color=colors[chain], alpha=0.45)
    axes[0].scatter(centers[:, 0], centers[:, 1], s=4, color="black")
    axes[1].scatter(centers[:, 0], centers[:, 2], s=4, color="black")
    axes[0].set(xlabel="x (nm)", ylabel="y (nm)", title=f"rep{replica}: x-y")
    axes[1].set(xlabel="x (nm)", ylabel="z (nm)", title=f"rep{replica}: x-z")
    for ax in axes:
        ax.set(xlim=(0, BOX_LENGTH_NM), ylim=(0, BOX_LENGTH_NM), aspect="equal")
    fig.savefig(output.with_suffix(".png"), dpi=600)
    fig.savefig(output.with_suffix(".pdf"))
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replica", type=int, choices=tuple(GEOMETRY_SEEDS), nargs="+",
                        default=list(GEOMETRY_SEEDS), help="replicas to generate; existing complete starts are skipped")
    args = parser.parse_args()
    checked = validate_pair()
    initial_dir = PROJECT / "initial_configs"
    initial_dir.mkdir(parents=True, exist_ok=True)
    pending = []
    for replica in dict.fromkeys(args.replica):
        inputs = [initial_dir / f"rep{replica}_{suffix}" for suffix in (
            "coordinates_WT.npy", "coordinates_CS.npy", "placement.json",
        )]
        if all(path.exists() for path in inputs):
            print(f"rep{replica}: initial configuration already exists; skipped")
            continue
        if any(path.exists() for path in inputs) or any(
            (PROJECT / system / f"rep{replica}").exists() for system in ("WT", "CS")
        ):
            parser.error(f"rep{replica}: existing partial start or run directory; refusing to replace initial coordinates")
        pending.append(replica)
    if not pending:
        return
    base_path = initial_dir / "base_single_chain_coordinates.npy"
    if base_path.exists():
        base = np.load(base_path)
    else:
        base = make_self_avoiding_chain(BASE_CONFORMATION_SEED)
        np.save(base_path, base)
    masses = {label: residue_masses(checked[label]) for label in ("WT", "CS")}
    centered = {label: mass_centered(base, masses[label]) for label in ("WT", "CS")}
    rows = []
    for replica in pending:
        seed = GEOMETRY_SEEDS[replica]
        reference, centers, quaternions = place_replica(base, seed)
        coordinates_by_system = {}
        for system in ("WT", "CS"):
            coordinates = np.empty_like(reference)
            for chain in range(N_CHAINS):
                rotation = Rotation.from_quat(quaternions[chain])
                coordinates[chain] = rotation.apply(centered[system]) + centers[chain]
            coordinates_by_system[system] = coordinates
            np.save(initial_dir / f"rep{replica}_coordinates_{system}.npy", coordinates)
            qc = frame_qc(coordinates, N_CHAINS, CHAIN_LENGTH, BOX_LENGTH_NM)
            rows.append({
                "stage": "raw",
                "system": system,
                "replica": replica,
                "box_length_nm": BOX_LENGTH_NM,
                **qc,
            })
        placement = {
            "replica": replica,
            "geometry_seed": seed,
            "base_conformation_seed": BASE_CONFORMATION_SEED,
            "quaternion_order": "x,y,z,w",
            "target_chain_COM_nm": centers.tolist(),
            "chain_quaternions": quaternions.tolist(),
            "box_length_nm": BOX_LENGTH_NM,
            "placement_rejection_cutoff_nm": INITIAL_PLACEMENT_CUTOFF_NM,
        }
        (initial_dir / f"rep{replica}_placement.json").write_text(
            json.dumps(placement, indent=2) + "\n", encoding="utf-8"
        )
        np.savez_compressed(
            initial_dir / f"rep{replica}_coordinates.npz",
            WT=coordinates_by_system["WT"],
            CS=coordinates_by_system["CS"],
            target_chain_COM_nm=centers,
            chain_quaternions=quaternions,
        )
        plot_initial(replica, coordinates_by_system["WT"], centers, initial_dir / f"rep{replica}_t0_snapshot")
    qc_path = PROJECT / "analysis" / "initial_state_QC.csv"
    qc_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(qc_path, mode="a", header=not qc_path.exists(), index=False)
    print(f"box_length_nm={BOX_LENGTH_NM:.12f}")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
