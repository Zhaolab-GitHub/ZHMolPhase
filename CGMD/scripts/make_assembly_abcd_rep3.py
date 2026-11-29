"""Compute and plot Figure_Main_Assembly panels a–d for all six trajectories."""

from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mdtraj as md
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from pilot_config import (
    BOX_LENGTH_NM, CHAIN_LENGTH, CONTACT_CUTOFF_NM, N_CHAINS,
    PROJECT, TOTAL_PRODUCTION_STEPS, ns_from_steps,
)
from plot_style import PALETTE, configure_style, panel_label, verify_figure_text
from qc_utils import UnionFind


PANELS = (
    ("largest_cluster_fraction", "Largest cluster fraction"),
    ("interchain_residue_contacts", "Intermolecular contacts"),
    ("number_of_clusters", "Number of clusters"),
    ("mean_cluster_size", "Mean cluster size"),
)
METRICS = [column for column, _ in PANELS]
SYSTEMS = ("WT", "CS")
REPLICAS = (1, 2, 3)
STEM = "Figure_Main_Assembly_abcd_with_rep3"
OUTPUT = PROJECT / "analysis"
SOURCE = OUTPUT / f"{STEM}_source_data.csv"
CHAIN_IDS = np.repeat(np.arange(N_CHAINS), CHAIN_LENGTH)


def load_manifest(run: Path) -> list[dict[str, str]]:
    with (run / "trajectory_manifest.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return sorted(rows, key=lambda row: int(row["start_step"]))


def frame_metrics(xyz: np.ndarray) -> dict:
    """Measure the original assembly observables using the 1 nm contact graph."""
    wrapped = np.remainder(np.asarray(xyz, dtype=np.float64), BOX_LENGTH_NM)
    wrapped[wrapped >= BOX_LENGTH_NM] = 0.0
    pairs = cKDTree(wrapped, boxsize=BOX_LENGTH_NM).query_pairs(CONTACT_CUTOFF_NM, output_type="ndarray")
    chains = CHAIN_IDS[pairs]
    interchain = chains[chains[:, 0] != chains[:, 1]]
    graph = UnionFind(N_CHAINS)
    for left, right in interchain:
        graph.union(int(left), int(right))
    cluster_sizes = graph.cluster_sizes()
    return {
        "largest_cluster_fraction": float(cluster_sizes.max() / N_CHAINS),
        "number_of_clusters": len(cluster_sizes),
        "mean_cluster_size": N_CHAINS / len(cluster_sizes),
        "interchain_residue_contacts": len(interchain),
    }


def measure_frame(system: str, replica: int, time_ns: float, xyz: np.ndarray) -> dict:
    return {"system": system, "replica": replica, "time_ns": time_ns, **frame_metrics(xyz)}


def analyze_segment(task: tuple[str, int, dict]) -> list[dict]:
    system, replica, segment = task
    run = PROJECT / system / f"rep{replica}"
    rows = []
    start_ns = float(segment["start_ns"])
    stride_ns = float(segment["stride_ns"])
    for chunk in md.iterload(str(run / segment["trajectory"]), top=str(run / "top.pdb"), chunk=10):
        for xyz in chunk.xyz:
            rows.append(measure_frame(system, replica, start_ns + stride_ns * (len(rows) + 1), xyz))
    if len(rows) != int(segment["frames"]):
        raise ValueError(f"{run.name}: unexpected frame count in {segment['trajectory']}")
    return rows


def analyze_trajectories(workers: int) -> pd.DataFrame:
    rows, tasks = [], []
    for system in SYSTEMS:
        for replica in REPLICAS:
            run = PROJECT / system / f"rep{replica}"
            manifest = load_manifest(run)
            end = 0
            for segment in manifest:
                if int(segment["start_step"]) != end:
                    raise ValueError(f"{system} rep{replica}: gap in trajectory manifest")
                end = int(segment["end_step"])
            if end != TOTAL_PRODUCTION_STEPS:
                raise ValueError(f"{system} rep{replica}: 5 μs trajectory required")
            start = md.load(str(run / "production_start.pdb"))
            rows.append(measure_frame(system, replica, 0.0, start.xyz[0]))
            tasks.extend((system, replica, segment) for segment in manifest)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for completed, segment_rows in enumerate(pool.map(analyze_segment, tasks), 1):
            rows.extend(segment_rows)
            if completed % 10 == 0:
                print(f"Analyzed {completed}/{len(tasks)} segments", flush=True)
    data = pd.DataFrame(rows).sort_values(["system", "replica", "time_ns"])
    reference = data.loc[(data.system == "WT") & (data.replica == 1), "time_ns"].to_numpy()
    if reference[-1] != ns_from_steps(TOTAL_PRODUCTION_STEPS) or np.any(np.diff(reference) <= 0):
        raise ValueError("Invalid reference time grid")
    for _, part in data.groupby(["system", "replica"]):
        np.testing.assert_allclose(part.time_ns, reference, rtol=0, atol=1e-9)
    return data


def plot(data: pd.DataFrame) -> None:
    configure_style()
    series = data.set_index(["system", "replica", "time_ns"])
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.8), constrained_layout=True)
    handles = {}
    for panel, axis, (metric, ylabel) in zip("abcd", axes.flat, PANELS):
        for replica in REPLICAS:
            if panel == "d" and replica == 3:
                axis.set_ylim(axis.get_ylim())
            for system in SYSTEMS:
                part = series.loc[(system, replica)]
                (line,) = axis.plot(
                    part.index / 1000,
                    part[metric],
                    color=PALETTE[f"{system}_rep{replica}"],
                    zorder=1 if replica == 3 else 2,
                    label=f"{system} rep{replica}",
                )
                if panel == "a":
                    handles[system, replica] = line
        axis.set(xlabel="Time (μs)", ylabel=ylabel, xlim=(0, 5))
        panel_label(axis, panel)
    axes[0, 0].legend(
        handles=[handles[system, replica] for replica in REPLICAS for system in SYSTEMS],
        ncol=3, loc="lower left", bbox_to_anchor=(0, 1.01), handlelength=1.6, columnspacing=0.9,
    )
    verify_figure_text(fig)
    fig.savefig(OUTPUT / f"{STEM}.png", dpi=600, bbox_inches="tight")
    fig.savefig(OUTPUT / f"{STEM}.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot-only", action="store_true", help="reuse the exported time series")
    parser.add_argument("--workers", type=int, default=8, help="number of trajectory readers")
    args = parser.parse_args()
    if args.plot_only:
        data = pd.read_csv(SOURCE)
    else:
        data = analyze_trajectories(args.workers)
        OUTPUT.mkdir(parents=True, exist_ok=True)
        data.to_csv(SOURCE, index=False)
    plot(data)


if __name__ == "__main__":
    main()
