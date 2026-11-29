"""FASTA parsing and mandatory paired-sequence validation."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from pilot_config import CHAIN_LENGTH, FASTAS


STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")


def read_fasta(path: Path) -> tuple[str, str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    headers = [line[1:].strip() for line in lines if line.startswith(">")]
    if len(headers) != 1:
        raise ValueError(f"{path}: expected exactly one FASTA record")
    seq = "".join(line.strip() for line in lines if not line.startswith(">"))
    seq = seq.upper()
    invalid = sorted(set(seq) - STANDARD_AA)
    if invalid:
        raise ValueError(f"{path}: invalid residue codes: {invalid}")
    return headers[0], seq


def validate_pair() -> dict[str, object]:
    wt_name, wt = read_fasta(FASTAS["WT"])
    cs_name, cs = read_fasta(FASTAS["CS"])
    errors = []
    if len(wt) != CHAIN_LENGTH:
        errors.append(f"WT length is {len(wt)}, expected {CHAIN_LENGTH}")
    if len(cs) != CHAIN_LENGTH:
        errors.append(f"CS length is {len(cs)}, expected {CHAIN_LENGTH}")
    if Counter(wt) != Counter(cs):
        errors.append("WT and CS amino-acid compositions differ")
    for aa in "DEKR":
        if wt.count(aa) != cs.count(aa):
            errors.append(f"WT and CS {aa} counts differ")
    if errors:
        raise ValueError("; ".join(errors))
    return {
        "WT_name": wt_name,
        "CS_name": cs_name,
        "WT": wt,
        "CS": cs,
        "composition": Counter(wt),
        "formal_net_charge": sum(wt.count(x) for x in "KR") - sum(wt.count(x) for x in "DE"),
        "differences": [(i + 1, a, b) for i, (a, b) in enumerate(zip(wt, cs)) if a != b],
    }

