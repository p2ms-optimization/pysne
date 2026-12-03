import numpy as np
from pysne.problems.base import MultimodalProblem
from pysne.problems.benchmarks_sne import get_problem_set
from pysne.clustering import (
    Cluster,
    SpiralClusterer,
    NBCClusterer,
    HillValleyClusterer,
    get_clusterer,
)
from pysne.optimizers import (
    SPOOptimizer,
    ScipyRootOptimizer,
    CMAESOptimizer,
    AMaLGaMOptimizer,
    get_optimizer,
)
from pysne.solver import solve_system


class HimmelblauTestProblem(MultimodalProblem):
    """2D Inverted Himmelblau with 4 global optima at F* = 200.0."""

    @property
    def name(self):
        return "Inverted Himmelblau (2D)"

    def get_info(self):
        domain = [(-6.0, 6.0), (-6.0, 6.0)]
        params = {
            "m_cluster": 128,
            "k_cluster": 3,
            "r_cl": 0.85,
            "theta_cl": np.pi / 4,
            "gamma": 0.5,
            "num_check_points": 3,
            "spo_m": 16,
            "spo_k_max": 80,
            "r": 0.92,
            "theta": np.pi / 4,
            "delta": 0.2,
            "epsilon": 1e-3,
            "seed": 42,
        }
        return domain, params

    def g_func(self, x):
        x = np.asarray(x, dtype=float)
        if x.ndim == 1:
            x1, x2 = x[0], x[1]
        else:
            x1, x2 = x[:, 0], x[:, 1]
        return 200.0 - (x1**2 + x2 - 11.0) ** 2 - (x1 + x2**2 - 7.0) ** 2


def count_himmelblau_peaks(solutions, tol=0.1):
    """Counts how many of the 4 analytic Himmelblau global optima are matched."""
    optima = np.array([
        [3.0, 2.0],
        [-2.805118, 3.131312],
        [-3.779310, -3.283186],
        [3.584428, -1.848126],
    ])
    if solutions is None or len(solutions) == 0:
        return 0
    found = 0
    for opt in optima:
        dists = np.linalg.norm(solutions - opt, axis=1)
        if np.min(dists) <= tol:
            found += 1
    return found


def test_clusterer_registry_and_custom_callable():
    assert isinstance(get_clusterer("spiral"), SpiralClusterer)
    assert isinstance(get_clusterer("pysne"), SpiralClusterer)
    assert isinstance(get_clusterer("nbc"), NBCClusterer)
    assert isinstance(get_clusterer("hill_valley"), HillValleyClusterer)
    assert isinstance(get_clusterer("hvc"), HillValleyClusterer)

    problem = HimmelblauTestProblem()
    _, params = problem.get_info()

    def custom_clusterer(prob, par):
        return [Cluster(np.array([3.0, 2.0]), 0.5)]

    res = solve_system(problem, params, optimizer="cmaes", clustering=custom_clusterer)
    assert len(res["clusters"]) == 1
    assert count_himmelblau_peaks(res["optimals"]) >= 1


def test_optimizer_registry():
    assert isinstance(get_optimizer("spo"), SPOOptimizer)
    assert isinstance(get_optimizer("newton"), ScipyRootOptimizer)
    assert isinstance(get_optimizer("cmaes"), CMAESOptimizer)
    assert isinstance(get_optimizer("cma-es"), CMAESOptimizer)
    assert isinstance(get_optimizer("amalgam"), AMaLGaMOptimizer)
    assert get_optimizer("amalgam").univariate is False
    assert isinstance(get_optimizer("amalgam_univariate"), AMaLGaMOptimizer)
    assert get_optimizer("amu").univariate is True


def test_modular_grid_on_himmelblau():
    problem = HimmelblauTestProblem()
    _, params = problem.get_info()

    clusterers = ["spiral", "nbc", "hill_valley"]
    optimizers = ["spo", "cmaes", "amalgam", "amalgam_univariate"]

    for cl_name in clusterers:
        for opt_name in optimizers:
            res = solve_system(problem, params, optimizer=opt_name, clustering=cl_name)
            n_peaks = count_himmelblau_peaks(res["optimals"])
            assert len(res["clusters"]) >= 1, f"{cl_name}+{opt_name} produced 0 clusters"
            assert n_peaks >= 3, f"{cl_name}+{opt_name} only found {n_peaks}/4 peaks"


class EqualMaxima1DProblem(MultimodalProblem):
    """1D Equal Maxima: F(x) = sin^6(5 * pi * x), x in [0, 1], 5 global optima."""

    @property
    def name(self):
        return "Equal Maxima (1D)"

    def get_info(self):
        domain = [(0.0, 1.0)]
        params = {
            "m_cluster": 64,
            "k_cluster": 3,
            "r_cl": 0.85,
            "theta_cl": np.pi / 4,
            "gamma": 0.3,
            "num_check_points": 3,
            "delta": 0.05,
            "epsilon": 1e-4,
            "seed": 42,
        }
        return domain, params

    def g_func(self, x):
        x = np.asarray(x, dtype=float)
        val = np.sin(5.0 * np.pi * x) ** 6
        return float(val[0]) if x.ndim == 1 else val[:, 0]


def test_sne_and_1d_support():
    """Verify all 5 optimizers on SNE Problem 1 and genuine 1D support on Equal Maxima."""
    sne_prob = get_problem_set()[1]()
    _, sne_params = sne_prob.get_info()
    sne_params = dict(sne_params)
    sne_params["seed"] = 42

    for opt_name in ["spo", "newton", "cmaes", "amalgam", "amalgam_univariate"]:
        res = solve_system(sne_prob, sne_params, optimizer=opt_name, clustering="spiral")
        assert len(res["roots"]) >= 5, f"SNE failed for spiral+{opt_name}: {len(res['roots'])} roots"

    # Genuine 1D (n = 1) multimodal test across all 3 clusterers & new optimizers
    prob_1d = EqualMaxima1DProblem()
    _, params_1d = prob_1d.get_info()
    for cl_name in ["spiral", "nbc", "hill_valley"]:
        for opt_name in ["cmaes", "amalgam", "amalgam_univariate"]:
            res = solve_system(prob_1d, params_1d, optimizer=opt_name, clustering=cl_name)
            assert len(res["optimals"]) == 5, (
                f"1D Equal Maxima failed for {cl_name}+{opt_name}: got {len(res['optimals'])}/5"
            )


def test_backward_compatibility_positional_verbose():
    problem = HimmelblauTestProblem()
    _, params = problem.get_info()

    res_default = solve_system(problem, params)
    res_pos_verbose = solve_system(problem, params, False)
    res_opt_verbose = solve_system(problem, params, "cmaes", False)

    assert "roots" in res_default and "optimals" in res_default
    assert "roots" in res_pos_verbose
    assert "roots" in res_opt_verbose


if __name__ == "__main__":
    test_clusterer_registry_and_custom_callable()
    test_optimizer_registry()
    test_modular_grid_on_himmelblau()
    test_sne_and_1d_support()
    test_backward_compatibility_positional_verbose()
    print("[ALL TESTS PASSED]")
