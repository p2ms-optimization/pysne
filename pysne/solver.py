import numpy as np
import time

from pysne.clustering import get_clusterer, perform_iterative_clustering
from pysne.optimizers import get_optimizer


def run_optimizer_on_clusters(clusters, problem, params, optimizer="spo"):
    """
    Executes the specified local optimizer on each cluster
    to find more precise root or optimal points.

    Uses per-dimension `cluster.bounds` when provided by the clusterer
    (e.g., NBC or Hill-Valley), and otherwise constructs a symmetric hypercube
    around `cluster.center` with `cluster.radius`.
    """
    opt_instance = get_optimizer(optimizer)
    candidates = []
    domain = problem.domain

    is_diophantine = getattr(problem, 'problem_type', None) == 'Diophantine'

    for cluster in clusters:
        cluster_bounds = getattr(cluster, 'bounds', None)

        if cluster_bounds is not None and not is_diophantine:
            cluster_domain = [
                (max(domain[dim][0], cluster_bounds[dim][0]), min(domain[dim][1], cluster_bounds[dim][1]))
                for dim in range(problem.n_var)
            ]
        else:
            effective_radius = max(cluster.radius, 0.5) if is_diophantine else cluster.radius
            cluster_domain = []
            for dim in range(problem.n_var):
                cluster_lo = max(domain[dim][0], cluster.center[dim] - effective_radius)
                cluster_hi = min(domain[dim][1], cluster.center[dim] + effective_radius)

                if is_diophantine and cluster_lo >= cluster_hi:
                    mid = (domain[dim][0] + domain[dim][1]) / 2.0
                    half = max(0.5, (domain[dim][1] - domain[dim][0]) / 2.0)
                    cluster_lo = max(domain[dim][0], mid - half)
                    cluster_hi = min(domain[dim][1], mid + half)

                cluster_domain.append((cluster_lo, cluster_hi))

        if any(hi - lo < 1e-12 for lo, hi in cluster_domain):
            candidates.append(cluster.center.copy())
            continue

        if hasattr(opt_instance, 'optimize'):
            candidate = opt_instance.optimize(problem, cluster, cluster_domain, params)
        else:
            candidate = opt_instance(problem, cluster, cluster_domain, params)

        candidates.append(candidate)

    return np.array(candidates)


def run_spo_on_clusters(clusters, problem, params):
    """
    Backward-compatible alias for running Spiral Optimization on each cluster.
    """
    return run_optimizer_on_clusters(clusters, problem, params, optimizer="spo")


def solve_system(problem, params, optimizer="spo", clustering="spiral", verbose=False):
    """
    Solves an SNE, Multimodal, or Diophantine problem using a modular 3-phase pipeline:
    1. Clustering Phase: Localizes potential optima/root regions (`clustering`).
    2. Optimization Phase: Runs a local optimizer on each cluster (`optimizer`).
    3. Selection Phase: Filters and validates unique final solutions.

    Parameters
    ----------
    problem : BaseProblem
        Problem instance providing domain, evaluate_fitness, and select_final_optimal.
    params : dict
        Hyperparameters for clustering and local optimization.
    optimizer : str, BaseOptimizer, or callable, optional
        Local optimizer (default: "spo").
        Supported strings: "spo", "newton", "scipy_root", "hybr", "lm",
        "cmaes", "cma-es", "amalgam", "amalgam_univariate", "amu".
    clustering : str, BaseClusterer, or callable, optional
        Phase 1 clustering strategy (default: "spiral").
        Supported strings: "spiral", "pysne", "nbc", "hill_valley", "hvc".
    verbose : bool, optional
        If True, prints execution summary (default: False).

    Returns
    -------
    dict
        Dictionary with keys: 'roots', 'optimals', 'clusters', 'time_elapsed'.
    """
    # Backward-compatible handling if verbose was passed as 3rd or 4th positional argument
    if isinstance(optimizer, bool):
        verbose = optimizer
        optimizer = "spo"
    elif isinstance(clustering, bool):
        verbose = clustering
        clustering = "spiral"

    start_time = time.time()

    # PHASE 1: Modular Clustering
    clusterer = get_clusterer(clustering)
    if hasattr(clusterer, 'cluster'):
        clusters = clusterer.cluster(problem, params)
    else:
        clusters = clusterer(problem, params)

    # PHASE 2: Local Optimization on each cluster
    candidates = run_optimizer_on_clusters(clusters, problem, params, optimizer=optimizer)

    # PHASE 3: Final Selection and Validation
    final_roots = problem.select_final_optimal(candidates)

    elapsed_time = time.time() - start_time

    if verbose:
        print(f"Search completed in {elapsed_time:.3f} seconds.")
        solution_label = "roots" if getattr(problem, 'problem_type', '') in ('SNE', 'Diophantine') else "optimal solutions"
        print(f"Found {len(clusters)} clusters and {len(final_roots)} valid {solution_label}.")

    return {
        'roots': np.array(final_roots),
        'optimals': np.array(final_roots),
        'clusters': clusters,
        'time_elapsed': elapsed_time,
    }


# Public alias — more general name, not restricted to "system" semantics.
solve = solve_system
