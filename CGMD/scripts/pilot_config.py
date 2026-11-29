"""Single source of truth for the DDX4 CALVADOS pilot."""

from __future__ import annotations

from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
INPUTS = PROJECT / "inputs"
RESIDUES = INPUTS / "forcefield" / "residues_CALVADOS2.csv"

FASTAS = {
    "WT": INPUTS / "sequences" / "DDX4N1_WT_1-236.fasta",
    "CS": INPUTS / "sequences" / "DDX4N1_CS_1-236.fasta",
}
FASTA_NAMES = {
    "WT": "DDX4N1_WT_1-236",
    "CS": "DDX4N1_CS_1-236",
}

N_CHAINS = 100
CHAIN_LENGTH = 236
CONCENTRATION_MOLAR = 1.0e-3
AVOGADRO_PER_MOL = 6.02214076e23
NM3_PER_LITER = 1.0e24
BOX_VOLUME_NM3 = N_CHAINS / (CONCENTRATION_MOLAR * AVOGADRO_PER_MOL) * NM3_PER_LITER
BOX_LENGTH_NM = BOX_VOLUME_NM3 ** (1.0 / 3.0)

TEMPERATURE_K = 293.0
IONIC_STRENGTH_MOLAR = 0.15
PH = 7.0
EPS_LJ_KCAL_PER_MOL = 0.2
AH_CUTOFF_NM = 2.0
DH_CUTOFF_NM = 4.0
TIMESTEP_PS = 0.01
FRICTION_PER_PS = 0.01
BOND_K_KJ_PER_MOL_NM2 = 8033.0

GEOMETRY_SEEDS = {1: 20260814, 2: 20260815, 3: 20260816}
BASE_CONFORMATION_SEED = 20260813
SIMULATION_SEEDS = {
    ("WT", 1): 20261814,
    ("CS", 1): 20261814,
    ("WT", 2): 20261815,
    ("CS", 2): 20261815,
    ("WT", 3): 20261816,
    ("CS", 3): 20261816,
}

RELAXATION_STEPS = 0
TOTAL_PRODUCTION_STEPS = 500_000_000
SEGMENT_STEPS = 10_000_000

OUTPUT_STAGES = (
    ("early", 20_000_000, 10_000, 0.1),
    ("middle", 100_000_000, 100_000, 1.0),
    ("late", TOTAL_PRODUCTION_STEPS, 500_000, 5.0),
)

CONTACT_CUTOFF_NM = 1.0
INITIAL_PLACEMENT_CUTOFF_NM = 1.05
CONDENSATE_FRACTIONS = (0.4, 0.5, 0.6)
CONDENSATE_PERSISTENCE_NS = 100.0
LATE_FRACTION = 0.20


def stage_for_step(step: int) -> tuple[str, int, float]:
    """Return output stage, stride in steps, and stride in ns at a step."""
    for label, end_step, stride, stride_ns in OUTPUT_STAGES:
        if step < end_step:
            return label, stride, stride_ns
    raise ValueError(f"step {step} lies outside the 5-us production run")


def ns_from_steps(steps: int) -> float:
    return steps * TIMESTEP_PS / 1000.0
