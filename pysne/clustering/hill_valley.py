import numpy as np
from typing import List, Dict, Any, Optional
from .base import BaseClusterer
from .model import Cluster
from ..initialization.sampling import generate_sobol_points


def hill_valley_test(
    x_a: np.ndarray,
    f_a: float,
    x_b: np.ndarray,
    f_b: float,
    problem: Any,
    n_test_points: int,
) -> bool:
    """
    Hill-Valley Test (Ursem, 1999; Maree et al., 2018).

    Evaluates `n_test_points` interior points along the line segment from x_a to x_b.
    Returns True if both points belong to the same hill (no valley found),
    and False if a lower-fitness valley separates them.
    """
    min_end = min(f_a, f_b)
    for k in range(1, n_test_points + 1):
        t = k / (n_test_points + 1)
        x_mid = x_a + t * (x_b - x_a)
        f_mid = problem.evaluate_fitness(x_mid)
        if f_mid < min_end:
            return False
    return True


class HillValleyClusterer(BaseClusterer):
    """
    Hill-Valley Clustering (HVC; Maree et al., 2018/2019 — core of HillVallEA).

    Algorithm:
    1. Sample N Sobol points and keep the top tau fraction sorted by fitness descending.
    2. Compute the expected edge length EEL = (V_X / |S|)^(1/d).
    3. For each point x_i, test up to gamma = d + 1 nearest fitter neighbors using
       the Hill-Valley test with adaptive check count N_t = 1 + floor(||x_i - x_j|| / EEL).
    4. Assign x_i to the first neighbor sharing the same hill; otherwise start a new cluster.
    """

    def __init__(
        self,
        tau: Optional[float] = None,
        gamma: Optional[int] = None,
        max_check_points: Optional[int] = None,
    ):
        self.tau = tau
        self.gamma = gamma
        self.max_check_points = max_check_points

    def cluster(
        self,
        problem: Any,
        params: Dict[str, Any],
        history: Optional[List[Dict[str, Any]]] = None,
    ) -> List[Cluster]:
        n = problem.n_var
        domain = problem.domain

        n_points = int(params.get("m_cluster", 64))
        tau = float(self.tau if self.tau is not None else params.get("hvc_tau", 0.5))
        gamma = int(self.gamma if self.gamma is not None else params.get("hvc_gamma", n + 1))
        max_nt = int(
            self.max_check_points
            if self.max_check_points is not None
            else params.get("hvc_max_check_points", 10)
        )

        # 1. Sample initial population and keep top tau fraction sorted descending
        points = generate_sobol_points(n_points, n, domain)
        fitness = np.array([problem.evaluate_fitness(p) for p in points], dtype=float)

        order = np.argsort(-fitness)
        n_keep = max(2, int(np.ceil(tau * len(points))))
        points = points[order[:n_keep]]
        fitness = fitness[order[:n_keep]]
        m = len(points)

        # 2. Expected Edge Length: EEL = (Volume / |S|)^(1/n)
        domain_widths = np.array([hi - lo for lo, hi in domain], dtype=float)
        eel = float(np.prod(domain_widths) ** (1.0 / n) / (m ** (1.0 / n)))
        eel_safe = max(eel, 1e-12)

        # Pairwise distances for fast nearest-better lookup
        diff = points[:, None, :] - points[None, :, :]
        dist_matrix = np.linalg.norm(diff, axis=2)

        # 3. Assign each point to a cluster via adaptive Hill-Valley test
        cluster_ids = np.full(m, -1, dtype=int)
        cluster_ids[0] = 0
        n_clusters = 1

        for i in range(1, m):
            # Nearest gamma already-processed (fitter) neighbors
            dists_to_prev = dist_matrix[i, :i]
            k_neighbors = min(i, gamma)
            nearest_neighbors = np.argsort(dists_to_prev)[:k_neighbors]

            assigned = False
            for j in nearest_neighbors:
                dist_ij = float(dists_to_prev[j])
                n_t = min(max_nt, 1 + int(np.floor(dist_ij / eel_safe)))
                if hill_valley_test(points[i], fitness[i], points[j], fitness[j], problem, n_t):
                    cluster_ids[i] = cluster_ids[j]
                    assigned = True
                    break

            if not assigned:
                cluster_ids[i] = n_clusters
                n_clusters += 1

        # 4. Build Cluster objects with members and per-dimension bounds
        clusters: List[Cluster] = []
        for cid in range(n_clusters):
            idx_list = np.where(cluster_ids == cid)[0]
            member_pts = points[idx_list]
            # First index in idx_list has highest fitness (points are sorted descending)
            center = points[idx_list[0]].copy()

            if len(member_pts) > 1:
                dists_from_center = np.linalg.norm(member_pts - center, axis=1)
                radius = max(float(np.max(dists_from_center)), 0.25 * eel)
                lo = np.min(member_pts, axis=0)
                hi = np.max(member_pts, axis=0)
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
                "method": "hill_valley",
                "n_selected": m,
                "eel": eel,
                "n_clusters": len(clusters),
            })

        return clusters
