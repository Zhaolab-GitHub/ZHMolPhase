"""Initial-state and trajectory-frame structural QC utilities."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


class UnionFind:
    def __init__(self, n: int):
        self.parent = np.arange(n)
        self.size = np.ones(n, dtype=int)

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = int(self.parent[x])
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]

    def cluster_sizes(self) -> np.ndarray:
        roots = np.array([self.find(i) for i in range(len(self.parent))])
        return np.unique(roots, return_counts=True)[1]


def minimum_image_displacements(delta: np.ndarray, box_length_nm: float) -> np.ndarray:
    return delta - box_length_nm * np.rint(delta / box_length_nm)


def frame_qc(
    coordinates_nm: np.ndarray,
    n_chains: int,
    chain_length: int,
    box_length_nm: float,
    cutoff_nm: float = 1.0,
) -> dict[str, float | int]:
    """Compute intermolecular bead contacts and chain contact clusters."""
    xyz = np.asarray(coordinates_nm, dtype=float).reshape(n_chains * chain_length, 3)
    wrapped = np.mod(xyz, box_length_nm)
    chain_ids = np.repeat(np.arange(n_chains), chain_length)
    tree = cKDTree(wrapped, boxsize=box_length_nm)
    raw_pairs = tree.query_pairs(cutoff_nm, output_type="ndarray")
    if raw_pairs.size:
        inter = raw_pairs[chain_ids[raw_pairs[:, 0]] != chain_ids[raw_pairs[:, 1]]]
    else:
        inter = np.empty((0, 2), dtype=int)
    uf = UnionFind(n_chains)
    for i, j in inter:
        uf.union(int(chain_ids[i]), int(chain_ids[j]))
    sizes = uf.cluster_sizes()

    min_inter = np.inf
    k = min(16, len(wrapped))
    distances, neighbors = tree.query(wrapped, k=k)
    if k == 1:
        distances = distances[:, None]
        neighbors = neighbors[:, None]
    for bead in range(len(wrapped)):
        mask = chain_ids[neighbors[bead]] != chain_ids[bead]
        if np.any(mask):
            min_inter = min(min_inter, float(np.min(distances[bead][mask])))
    if not np.isfinite(min_inter):
        for first in range(n_chains - 1):
            a = xyz[first * chain_length : (first + 1) * chain_length]
            for second in range(first + 1, n_chains):
                b = xyz[second * chain_length : (second + 1) * chain_length]
                delta = minimum_image_displacements(a[:, None, :] - b[None, :, :], box_length_nm)
                min_inter = min(min_inter, float(np.sqrt(np.min(np.sum(delta * delta, axis=-1)))))
    return {
        "minimum_interchain_distance_nm": min_inter,
        "number_of_interchain_contacts_lt_1nm": int(len(inter)),
        "largest_cluster_size": int(sizes.max()),
        "largest_cluster_fraction": float(sizes.max() / n_chains),
        "number_of_clusters": int(len(sizes)),
        "mean_cluster_size": float(n_chains / len(sizes)),
    }

