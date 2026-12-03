import numpy as np
from typing import List, Dict, Any, Optional
from .base import BaseClusterer
from .model import Cluster
from ..initialization.sampling import generate_sobol_points


class NBCClusterer(BaseClusterer):
    """
    Nearest-Better Clustering (NBC; Preuss, 2012 — core of NEA2/NEA2+).

    Algorithm:
    1. Generate N Sobol sample points and evaluate their fitness (0 extra FEs during clustering).
    2. Connect each point (except the global best) to its nearest strictly better neighbor.
    3. Cut all edges longer than phi * mean(edge_lengths) to separate distinct basins.
    4. Each resulting connected component becomes one Cluster.
    """

    def __init__(self, phi: Optional[float] = None, tau: Optional[float] = None):
        self.phi = phi
        self.tau = tau

    def cluster(
        self,
        problem: Any,
        params: Dict[str, Any],
        history: Optional[List[Dict[str, Any]]] = None,
    ) -> List[Cluster]:
        n_points = int(params.get("m_cluster", 64))
        phi = float(self.phi if self.phi is not None else params.get("nbc_phi", 2.0))
        tau = float(self.tau if self.tau is not None else params.get("nbc_tau", 1.0))

        n = problem.n_var
        domain = problem.domain

        # 1. Sample initial points with Sobol sequence and evaluate fitness
        points = generate_sobol_points(n_points, n, domain)
        fitness = np.array([problem.evaluate_fitness(p) for p in points], dtype=float)

        # Optional truncation selection (keep top tau fraction)
        order = np.argsort(-fitness)
        n_keep = max(2, int(np.ceil(tau * len(points))))
        points = points[order[:n_keep]]
        fitness = fitness[order[:n_keep]]
        m = len(points)

        # Expected edge length (used as minimum fallback radius for singleton clusters)
        domain_widths = np.array([hi - lo for lo, hi in domain], dtype=float)
        eel = float(np.prod(domain_widths) ** (1.0 / n) / (m ** (1.0 / n)))

        # 2. Pairwise Euclidean distance matrix
        diff = points[:, None, :] - points[None, :, :]
        dist_matrix = np.linalg.norm(diff, axis=2)

        # 3. Nearest-better neighbor for every point i > 0 (points are sorted descending)
        parent = np.full(m, -1, dtype=int)
        edge_len = np.zeros(m, dtype=float)

        for i in range(1, m):
            # Candidates with strictly higher fitness (or earlier index on exact tie)
            better_mask = fitness[:i] > fitness[i]
            if np.any(better_mask):
                better_indices = np.where(better_mask)[0]
            else:
                better_indices = np.arange(i)

            dists_to_better = dist_matrix[i, better_indices]
            nearest_pos = int(np.argmin(dists_to_better))
            parent[i] = int(better_indices[nearest_pos])
            edge_len[i] = float(dists_to_better[nearest_pos])

        # 4. Cut long edges: L_i > phi * mean(L)
        mean_len = float(np.mean(edge_len[1:])) if m > 1 else 0.0
        cutoff = phi * mean_len
        for i in range(1, m):
            if edge_len[i] > cutoff:
                parent[i] = -1

        # 5. Group points by their tree root (connected component)
        groups: Dict[int, List[int]] = {}
        for i in range(m):
            root = i
            while parent[root] != -1:
                root = parent[root]
            groups.setdefault(root, []).append(i)

        # 6. Build Cluster objects (ordered by root fitness descending)
        clusters: List[Cluster] = []
        for root_idx in sorted(groups.keys()):
            member_indices = groups[root_idx]
            member_pts = points[member_indices]
            center = points[root_idx].copy()

            if len(member_pts) > 1:
                dists_from_center = np.linalg.norm(member_pts - center, axis=1)
                radius = max(float(np.max(dists_from_center)), 0.25 * eel)
                lo = np.min(member_pts, axis=0)
                hi = np.max(member_pts, axis=0)
                # Pad degenerate dimensions slightly so local search has room
                pad = np.where((hi - lo) < 1e-9, 0.5 * eel, 0.1 * (hi - lo))
                bounds = [
                    (max(domain[d][0], lo[d] - pad[d]), min(domain[d][1], hi[d] + pad[d]))
                    for d in range(n)
                ]
            else:
                radius = 0.5 * eel
                bounds = [
                    (max(domain[d][0], center[d] - radius), min(domain[d][1], center[d] + radius))
                    for d in range(n)
                ]

            clusters.append(Cluster(center=center, radius=radius, members=member_pts, bounds=bounds))

        if history is not None:
            history.append({
                "method": "nbc",
                "n_points": m,
                "mean_edge_len": mean_len,
                "cutoff": cutoff,
                "n_clusters": len(clusters),
            })

        return clusters
