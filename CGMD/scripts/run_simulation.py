"""Prepare, relax, benchmark, and resume one DDX4 CALVADOS trajectory.

Production is committed as immutable 100-ns segments. An interrupted `.part`
segment is archived and regenerated from the last completed checkpoint, while
completed trajectories are never overwritten.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import mdtraj as md
import numpy as np
import openmm
import pandas as pd
import yaml
from calvados import interactions
from calvados.cfg import Components, Config
from calvados.sim import Sim
from openmm import app, unit

from pilot_config import (
    AH_CUTOFF_NM,
    AVOGADRO_PER_MOL,
    BOND_K_KJ_PER_MOL_NM2,
    BOX_LENGTH_NM,
    BOX_VOLUME_NM3,
    CHAIN_LENGTH,
    CONCENTRATION_MOLAR,
    DH_CUTOFF_NM,
    EPS_LJ_KCAL_PER_MOL,
    FASTAS,
    FASTA_NAMES,
    FRICTION_PER_PS,
    GEOMETRY_SEEDS,
    IONIC_STRENGTH_MOLAR,
    N_CHAINS,
    OUTPUT_STAGES,
    PH,
    PROJECT,
    RELAXATION_STEPS,
    RESIDUES,
    SEGMENT_STEPS,
    SIMULATION_SEEDS,
    TEMPERATURE_K,
    TIMESTEP_PS,
    TOTAL_PRODUCTION_STEPS,
    ns_from_steps,
    stage_for_step,
)
from qc_utils import frame_qc
from sequence_utils import validate_pair


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def actual_config(system_label: str, replica: int) -> tuple[dict, dict]:
    config = Config(
        sysname=f"DDX4N1_{system_label}_rep{replica}",
        box=[BOX_LENGTH_NM] * 3,
        temp=TEMPERATURE_K,
        ionic=IONIC_STRENGTH_MOLAR,
        pH=PH,
        topol="grid",
        eps_lj=EPS_LJ_KCAL_PER_MOL,
        cutoff_lj=AH_CUTOFF_NM,
        cutoff_yu=DH_CUTOFF_NM,
        fixed_lambda=0,
        friction_coeff=FRICTION_PER_PS,
        platform="CUDA",
        gpu_id=0,
        restart="checkpoint",
        frestart="restart.chk",
        steps=TOTAL_PRODUCTION_STEPS,
        wfreq=10_000,
        logfreq=10_000,
        runtime=0,
        random_number_seed=SIMULATION_SEEDS[(system_label, replica)],
        slab_eq=False,
        box_eq=False,
        bilayer_eq=False,
        pressure_coupling=False,
        report_potential_energy=True,
        verbose=False,
    ).config
    component_builder = Components(
        molecule_type="protein",
        nmol=N_CHAINS,
        restraint=False,
        periodic=True,
        charge_termini="both",
        fresidues=str(RESIDUES.resolve()),
        ffasta=str(FASTAS[system_label].resolve()),
        kb=BOND_K_KJ_PER_MOL_NM2,
    )
    component_builder.add(name=FASTA_NAMES[system_label])
    return config, component_builder.components


def save_yaml(path: Path, data: dict) -> None:
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def build_calvados(system_label: str, replica: int, run_dir: Path) -> Sim:
    config, components = actual_config(system_label, replica)
    save_yaml(run_dir / "config.yaml", config)
    save_yaml(run_dir / "components.yaml", components)
    sim_builder = Sim(str(run_dir), config, components)
    sim_builder.build_system()
    coordinates = np.load(PROJECT / "initial_configs" / f"rep{replica}_coordinates_{system_label}.npy")
    trajectory = md.Trajectory(
        coordinates.reshape(1, N_CHAINS * CHAIN_LENGTH, 3),
        sim_builder.top,
        unitcell_lengths=np.array([[BOX_LENGTH_NM] * 3]),
        unitcell_angles=np.array([[90.0, 90.0, 90.0]]),
    )
    trajectory.save_pdb(run_dir / "top.pdb")
    return sim_builder


def new_integrator(seed: int) -> openmm.LangevinMiddleIntegrator:
    integrator = openmm.LangevinMiddleIntegrator(
        TEMPERATURE_K * unit.kelvin,
        FRICTION_PER_PS / unit.picosecond,
        TIMESTEP_PS * unit.picoseconds,
    )
    integrator.setRandomNumberSeed(seed)
    return integrator


def new_simulation(topology, system, seed: int) -> app.Simulation:
    platform = openmm.Platform.getPlatformByName("CUDA")
    properties = {"DeviceIndex": "0", "Precision": "mixed"}
    return app.Simulation(topology, system, new_integrator(seed), platform, properties)


def positions_nm(simulation: app.Simulation) -> np.ndarray:
    state = simulation.context.getState(getPositions=True, enforcePeriodicBox=False)
    return state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)


def potential_kj_mol(simulation: app.Simulation) -> float:
    state = simulation.context.getState(getEnergy=True)
    return float(state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))


def save_pdb(simulation: app.Simulation, path: Path) -> None:
    state = simulation.context.getState(getPositions=True, enforcePeriodicBox=True)
    with path.open("w", encoding="utf-8") as handle:
        app.PDBFile.writeFile(simulation.topology, state.getPositions(), handle, keepIds=True)


def update_initial_qc(system_label: str, replica: int, stage: str, coordinates: np.ndarray) -> dict:
    qc = frame_qc(coordinates, N_CHAINS, CHAIN_LENGTH, BOX_LENGTH_NM)
    path = PROJECT / "analysis" / "initial_state_QC.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(path) if path.exists() else pd.DataFrame()
    if not frame.empty:
        frame = frame[
            ~(
                (frame["system"] == system_label)
                & (frame["replica"] == replica)
                & (frame["stage"] == stage)
            )
        ]
    row = {"stage": stage, "system": system_label, "replica": replica, "box_length_nm": BOX_LENGTH_NM, **qc}
    frame = pd.concat([frame, pd.DataFrame([row])], ignore_index=True)
    frame.to_csv(path, index=False)
    return row


def write_seeds(run_dir: Path, system_label: str, replica: int) -> None:
    placement = json.loads(
        (PROJECT / "initial_configs" / f"rep{replica}_placement.json").read_text(encoding="utf-8")
    )
    values = {
        "system": system_label,
        "replica": replica,
        "geometry_seed": placement["geometry_seed"],
        "base_conformation_seed": placement["base_conformation_seed"],
        "simulation_integrator_seed": SIMULATION_SEEDS[(system_label, replica)],
        "paired_stochastic_seed": True,
        "paired_with": f"{'CS' if system_label == 'WT' else 'WT'}_rep{replica}",
    }
    (run_dir / "seeds.json").write_text(json.dumps(values, indent=2) + "\n", encoding="utf-8")


def write_actual_parameters(builder: Sim, system_label: str, replica: int, run_dir: Path) -> None:
    ah = builder.ah
    yu = builder.yu
    comp = builder.components[0]
    values = {
        "system": system_label,
        "replica": replica,
        "calvados_commit": "dc5beac158b72262f585947487c1dd8ef1602a18",
        "calvados_version": "0.8.0",
        "openmm_version": openmm.__version__,
        "force_field": "CALVADOS2",
        "residue_table": str(RESIDUES.resolve()),
        "residue_table_sha256": sha256(RESIDUES),
        "temperature_K": TEMPERATURE_K,
        "ionic_strength_M": IONIC_STRENGTH_MOLAR,
        "pH": PH,
        "n_chains": N_CHAINS,
        "chain_length": CHAIN_LENGTH,
        "concentration_M": CONCENTRATION_MOLAR,
        "avogadro_per_mol": AVOGADRO_PER_MOL,
        "box_volume_nm3": BOX_VOLUME_NM3,
        "box_length_nm": BOX_LENGTH_NM,
        "pbc": "cubic periodic x/y/z; fixed volume; no barostat",
        "eps_AH_kJ_mol": builder.eps_lj,
        "AH_cutoff_nm": float(ah.getCutoffDistance().value_in_unit(unit.nanometer)),
        "AH_expression": ah.getEnergyFunction(),
        "DH_eps_kJ_nm_mol": builder.eps_yu,
        "DH_kappa_per_nm": builder.k_yu,
        "Debye_length_nm": 1.0 / builder.k_yu,
        "DH_cutoff_nm": float(yu.getCutoffDistance().value_in_unit(unit.nanometer)),
        "DH_expression": yu.getEnergyFunction(),
        "dielectric_treatment": "temperature-dependent water dielectric in calvados.interactions.genParamsDH",
        "force_field_net_charge_e_per_chain": float(np.sum(comp.qs)),
        "charge_termini": "both",
        "timestep_ps": TIMESTEP_PS,
        "friction_per_ps": FRICTION_PER_PS,
        "integrator": "OpenMM LangevinMiddleIntegrator",
        "platform": "CUDA",
        "precision": "mixed",
        "relaxation_steps": RELAXATION_STEPS,
        "production_steps": TOTAL_PRODUCTION_STEPS,
        "production_time_ns": ns_from_steps(TOTAL_PRODUCTION_STEPS),
    }
    (run_dir / "actual_parameters.json").write_text(json.dumps(values, indent=2) + "\n", encoding="utf-8")


def prepare(system_label: str, replica: int, run_dir: Path, builder: Sim) -> None:
    start_checkpoint = run_dir / "production_start.chk"
    if start_checkpoint.exists():
        return
    if (run_dir / "trajectory_manifest.csv").exists() or (run_dir / "restart.chk").exists():
        raise RuntimeError("production artifacts exist without production_start.chk; refusing an ambiguous restart")
    coordinates = np.load(PROJECT / "initial_configs" / f"rep{replica}_coordinates_{system_label}.npy")
    simulation = new_simulation(builder.top.to_openmm(), builder.system, SIMULATION_SEEDS[(system_label, replica)])
    simulation.context.setPositions(coordinates.reshape(-1, 3) * unit.nanometer)
    raw_energy = potential_kj_mol(simulation)
    simulation.minimizeEnergy(tolerance=10.0 * unit.kilojoule_per_mole / unit.nanometer, maxIterations=2000)
    minimized = positions_nm(simulation)
    minimized_energy = potential_kj_mol(simulation)
    save_pdb(simulation, run_dir / "minimized.pdb")
    minimized_qc = update_initial_qc(system_label, replica, "post_minimization", minimized)

    simulation.context.setVelocitiesToTemperature(
        TEMPERATURE_K * unit.kelvin, SIMULATION_SEEDS[(system_label, replica)]
    )
    if RELAXATION_STEPS:
        simulation.step(RELAXATION_STEPS)
    relaxed = positions_nm(simulation)
    relaxed_energy = potential_kj_mol(simulation)
    relaxed_qc = update_initial_qc(system_label, replica, "production_t0", relaxed)
    if relaxed_qc["largest_cluster_size"] > 2:
        raise RuntimeError(f"production t=0 QC failed: {relaxed_qc}")
    save_pdb(simulation, run_dir / "production_start.pdb")
    simulation.context.setTime(0.0 * unit.picosecond)
    simulation.context.setStepCount(0)
    simulation.saveCheckpoint(str(start_checkpoint))
    shutil.copy2(start_checkpoint, run_dir / "restart.chk")
    state = simulation.context.getState(
        getPositions=True, getVelocities=True, getParameters=True, enforcePeriodicBox=False
    )
    (run_dir / "production_start_state.xml").write_text(
        openmm.XmlSerializer.serialize(state), encoding="utf-8"
    )
    preparation = {
        "completed_utc": utc_now(),
        "raw_potential_energy_kJ_mol": raw_energy,
        "minimized_potential_energy_kJ_mol": minimized_energy,
        "relaxed_potential_energy_kJ_mol": relaxed_energy,
        "minimized_qc": minimized_qc,
        "production_t0_qc": relaxed_qc,
        "relaxation_time_ns": ns_from_steps(RELAXATION_STEPS),
    }
    (run_dir / "preparation.json").write_text(json.dumps(preparation, indent=2) + "\n", encoding="utf-8")


MANIFEST_FIELDS = [
    "segment",
    "stage",
    "start_step",
    "end_step",
    "start_ns",
    "end_ns",
    "stride_steps",
    "stride_ns",
    "frames",
    "trajectory",
    "state_log",
    "checkpoint",
    "wall_seconds",
    "completed_utc",
]


def read_manifest(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def append_manifest(path: Path, row: dict) -> None:
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow(row)
        handle.flush()
        os.fsync(handle.fileno())


def archive_partial_files(run_dir: Path) -> None:
    partials = list(run_dir.glob("*.part.*"))
    if not partials:
        return
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    archive = run_dir / "interrupted_segments" / stamp
    archive.mkdir(parents=True, exist_ok=False)
    for path in partials:
        path.rename(archive / path.name)


def completed_step(manifest: list[dict[str, str]]) -> int:
    if not manifest:
        return 0
    ordered = sorted(manifest, key=lambda row: int(row["start_step"]))
    expected = 0
    for row in ordered:
        if int(row["start_step"]) != expected:
            raise RuntimeError("trajectory manifest contains a gap or overlap")
        expected = int(row["end_step"])
    return expected


def segment_filename(stage: str, start_step: int, end_step: int) -> str:
    return f"{stage}_{ns_from_steps(start_step):07.1f}-{ns_from_steps(end_step):07.1f}ns"


def run_production(
    system_label: str,
    replica: int,
    run_dir: Path,
    builder: Sim,
    max_segments: int | None,
) -> None:
    manifest_path = run_dir / "trajectory_manifest.csv"
    archive_partial_files(run_dir)
    manifest = read_manifest(manifest_path)
    start_step = completed_step(manifest)
    if start_step >= TOTAL_PRODUCTION_STEPS:
        print("Production already complete; no trajectory was overwritten.")
        return
    simulation = new_simulation(builder.top.to_openmm(), builder.system, SIMULATION_SEEDS[(system_label, replica)])
    checkpoint = run_dir / "restart.chk"
    if not checkpoint.exists():
        raise FileNotFoundError(f"missing {checkpoint}")
    simulation.loadCheckpoint(str(checkpoint))
    context_step = simulation.context.getStepCount()
    if context_step != start_step:
        raise RuntimeError(f"checkpoint step {context_step} != manifest step {start_step}")

    completed_here = 0
    while start_step < TOTAL_PRODUCTION_STEPS:
        if max_segments is not None and completed_here >= max_segments:
            break
        stage, stride_steps, stride_ns = stage_for_step(start_step)
        stage_end = next(end for label, end, _, _ in OUTPUT_STAGES if label == stage)
        end_step = min(start_step + SEGMENT_STEPS, stage_end, TOTAL_PRODUCTION_STEPS)
        stem = segment_filename(stage, start_step, end_step)
        final_dcd = run_dir / f"{stem}.dcd"
        final_log = run_dir / f"{stem}.tsv"
        final_chk = run_dir / f"{stem}.chk"
        for final in (final_dcd, final_log, final_chk):
            if final.exists():
                raise RuntimeError(f"unmanifested output exists; refusing overwrite: {final}")
        part_dcd = run_dir / f"{stem}.part.dcd"
        part_log = run_dir / f"{stem}.part.tsv"
        part_chk = run_dir / f"{stem}.part.chk"
        simulation.reporters = [
            app.DCDReporter(str(part_dcd), stride_steps, enforcePeriodicBox=True),
            app.StateDataReporter(
                str(part_log),
                stride_steps,
                step=True,
                time=True,
                potentialEnergy=True,
                temperature=True,
                speed=True,
                elapsedTime=True,
                separator="\t",
            ),
        ]
        wall_start = time.perf_counter()
        simulation.step(end_step - start_step)
        wall_seconds = time.perf_counter() - wall_start
        simulation.saveCheckpoint(str(part_chk))
        simulation.reporters = []
        os.replace(part_dcd, final_dcd)
        os.replace(part_log, final_log)
        os.replace(part_chk, final_chk)
        shutil.copy2(final_chk, run_dir / "restart.chk.tmp")
        os.replace(run_dir / "restart.chk.tmp", run_dir / "restart.chk")
        frames = (end_step - start_step) // stride_steps
        row = {
            "segment": len(manifest) + completed_here + 1,
            "stage": stage,
            "start_step": start_step,
            "end_step": end_step,
            "start_ns": f"{ns_from_steps(start_step):.6f}",
            "end_ns": f"{ns_from_steps(end_step):.6f}",
            "stride_steps": stride_steps,
            "stride_ns": stride_ns,
            "frames": frames,
            "trajectory": final_dcd.name,
            "state_log": final_log.name,
            "checkpoint": final_chk.name,
            "wall_seconds": f"{wall_seconds:.6f}",
            "completed_utc": utc_now(),
        }
        append_manifest(manifest_path, row)
        print(json.dumps(row), flush=True)
        start_step = end_step
        completed_here += 1
    if start_step >= TOTAL_PRODUCTION_STEPS:
        save_pdb(simulation, run_dir / "production_final.pdb")
        (run_dir / "COMPLETE").write_text(f"completed_utc={utc_now()}\n", encoding="utf-8")


def benchmark(system_label: str, replica: int, run_dir: Path, builder: Sim, steps: int) -> None:
    simulation = new_simulation(builder.top.to_openmm(), builder.system, SIMULATION_SEEDS[(system_label, replica)])
    simulation.loadCheckpoint(str(run_dir / "production_start.chk"))
    started = time.perf_counter()
    simulation.step(steps)
    elapsed = time.perf_counter() - started
    simulated_ns = ns_from_steps(steps)
    ns_per_day = simulated_ns / elapsed * 86400.0
    estimate_hours = ns_from_steps(TOTAL_PRODUCTION_STEPS) / ns_per_day * 24.0
    result = {
        "steps": steps,
        "simulated_ns": simulated_ns,
        "wall_seconds": elapsed,
        "ns_per_day": ns_per_day,
        "estimated_hours_per_5us_trajectory": estimate_hours,
        "measured_utc": utc_now(),
    }
    (run_dir / "benchmark.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--system", choices=("WT", "CS"), required=True)
    parser.add_argument("--replica", choices=tuple(GEOMETRY_SEEDS), type=int, required=True)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--max-segments", type=int)
    parser.add_argument("--benchmark-steps", type=int)
    args = parser.parse_args()
    validate_pair()
    for name in (f"rep{args.replica}_coordinates_{args.system}.npy", f"rep{args.replica}_placement.json"):
        if not (PROJECT / "initial_configs" / name).exists():
            parser.error(f"missing initial_configs/{name}; run generate_initial_configs.py --replica {args.replica} first")
    run_dir = PROJECT / args.system / f"rep{args.replica}"
    run_dir.mkdir(parents=True, exist_ok=True)
    write_seeds(run_dir, args.system, args.replica)
    print(f"box_length_nm={BOX_LENGTH_NM:.12f}", flush=True)
    builder = build_calvados(args.system, args.replica, run_dir)
    write_actual_parameters(builder, args.system, args.replica, run_dir)
    prepare(args.system, args.replica, run_dir, builder)
    if args.benchmark_steps:
        benchmark(args.system, args.replica, run_dir, builder, args.benchmark_steps)
    elif not args.prepare_only:
        run_production(args.system, args.replica, run_dir, builder, args.max_segments)


if __name__ == "__main__":
    main()
