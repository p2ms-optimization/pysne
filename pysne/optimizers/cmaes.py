import numpy as np
from typing import List, Tuple, Dict, Any, Optional
from pysne.optimizers.base import BaseOptimizer


class CMAESOptimizer(BaseOptimizer):
    """
    Pure-NumPy Covariance Matrix Adaptation Evolution Strategy (CMA-ES; Hansen, 2006)
    adapted for local maximization inside a cluster domain (supports 1D through nD).
    """

    def __init__(
        self,
        popsize: Optional[int] = None,
        max_gen: Optional[int] = None,
        sigma0: Optional[float] = None,
    ):
        self.popsize = popsize
        self.max_gen = max_gen
        self.sigma0 = sigma0

    def optimize(
        self,
        problem: Any,
        cluster: Any,
        cluster_domain: List[Tuple[float, float]],
        params: Dict[str, Any],
    ) -> np.ndarray:
        n = len(cluster_domain)
        cl_lo = np.array([b[0] for b in cluster_domain], dtype=float)
        cl_hi = np.array([b[1] for b in cluster_domain], dtype=float)
        widths = np.maximum(cl_hi - cl_lo, 1e-12)

        # Clip samples to global problem.domain (not tight cluster box) so optima near cluster edge remain reachable
        prob_domain = getattr(problem, "domain", cluster_domain)
        lo = np.array([b[0] for b in prob_domain], dtype=float)
        hi = np.array([b[1] for b in prob_domain], dtype=float)

        # Hyperparameters
        lam = int(
            self.popsize
            if self.popsize is not None
            else params.get("cma_popsize", max(4, 4 + int(3 * np.log(n + 1))))
        )
        max_gen = int(
            self.max_gen if self.max_gen is not None else params.get("cma_max_gen", 100)
        )
        epsilon = float(params.get("epsilon", 1e-7))
        is_sne = getattr(problem, "equations", None) is not None and len(problem.equations) > 0

        seed = params.get("seed", None)
        rng = np.random.default_rng(seed)

        # Initialize mean m^(0) at cluster center clipped to local bounds
        mean = np.clip(np.array(cluster.center, dtype=float), lo, hi)
        x_best = mean.copy()
        f_best = float(problem.evaluate_fitness(x_best))

        # Initialize step-size sigma^(0) and covariance C^(0)
        members = getattr(cluster, "members", None)
        if self.sigma0 is not None:
            sigma = float(self.sigma0)
        elif "cma_sigma0" in params:
            sigma = float(params["cma_sigma0"])
        elif members is not None and len(members) >= 2:
            mem_std = float(np.mean(np.std(members, axis=0)))
            sigma = float(np.clip(0.5 * mem_std, 1e-3 * np.mean(widths), 0.5 * np.mean(widths)))
        else:
            sigma = float(0.3 * np.mean(widths))
        sigma = max(sigma, 1e-9)

        C = np.eye(n, dtype=float)
        if members is not None and len(members) >= n + 1 and n > 1:
            # Normalize initial covariance by sigma^2 so C starts well-conditioned
            cov_raw = np.cov(members, rowvar=False) / (sigma ** 2 + 1e-24)
            cov_raw = 0.5 * (cov_raw + cov_raw.T)
            eigvals, eigvecs = np.linalg.eigh(cov_raw)
            eigvals = np.clip(eigvals, 1e-4, 1e4)
            C = (eigvecs * eigvals) @ eigvecs.T

        # Selection weights (log-linear recombination)
        mu = max(1, lam // 2)
        raw_weights = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1, dtype=float))
        weights = raw_weights / np.sum(raw_weights)
        mu_eff = 1.0 / np.sum(weights ** 2)

        # Strategy parameters (Hansen, 2006)
        c_sigma = (mu_eff + 2.0) / (n + mu_eff + 5.0)
        d_sigma = 1.0 + 2.0 * max(0.0, np.sqrt((mu_eff - 1.0) / (n + 1.0)) - 1.0) + c_sigma
        c_c = (4.0 + mu_eff / n) / (n + 4.0 + 2.0 * mu_eff / n)
        c_1 = 2.0 / ((n + 1.3) ** 2 + mu_eff)
        c_mu = min(
            1.0 - c_1,
            2.0 * (mu_eff - 2.0 + 1.0 / mu_eff) / ((n + 2.0) ** 2 + mu_eff),
        )
        chi_n = np.sqrt(n) * (1.0 - 1.0 / (4.0 * n) + 1.0 / (21.0 * n * n))

        # Evolution paths
        p_sigma = np.zeros(n, dtype=float)
        p_c = np.zeros(n, dtype=float)

        for gen in range(1, max_gen + 1):
            # Eigendecomposition of symmetric covariance matrix C = B D^2 B^T
            C = 0.5 * (C + C.T)
            eigvals, B = np.linalg.eigh(C)
            eigvals = np.maximum(eigvals, 1e-24)
            D = np.sqrt(eigvals)

            # Sample lambda candidates: x_k = m + sigma * B (D * z_k)
            Z = rng.standard_normal((lam, n))
            Y = (Z * D) @ B.T
            X = np.clip(mean + sigma * Y, lo, hi)

            # Evaluate fitness (maximization)
            fitness = np.array([problem.evaluate_fitness(x) for x in X], dtype=float)
            order = np.argsort(-fitness)

            if fitness[order[0]] > f_best:
                f_best = float(fitness[order[0]])
                x_best = X[order[0]].copy()

            # Early stopping checks
            if is_sne and (1.0 - f_best) <= epsilon:
                break
            if sigma < 1e-12 or float(np.std(fitness)) < 1e-12:
                break

            # Weighted recombination of top mu effective steps
            sel_X = X[order[:mu]]
            Y_eff = (sel_X - mean) / sigma
            y_w = weights @ Y_eff
            mean = np.clip(mean + sigma * y_w, lo, hi)

            # Update isotropic evolution path p_sigma (CSA)
            inv_sqrt_C_yw = B @ ((B.T @ y_w) / D)
            p_sigma = (1.0 - c_sigma) * p_sigma + np.sqrt(c_sigma * (2.0 - c_sigma) * mu_eff) * inv_sqrt_C_yw

            # Heaviside stalling indicator h_sigma
            norm_p_sigma = float(np.linalg.norm(p_sigma))
            denom_h = np.sqrt(max(1e-12, 1.0 - (1.0 - c_sigma) ** (2 * gen)))
            h_sigma = 1.0 if (norm_p_sigma / denom_h) < (1.4 + 2.0 / (n + 1.0)) * chi_n else 0.0

            # Update anisotropic evolution path p_c
            p_c = (1.0 - c_c) * p_c + h_sigma * np.sqrt(c_c * (2.0 - c_c) * mu_eff) * y_w

            # Rank-one + rank-mu covariance matrix update
            delta_h = (1.0 - h_sigma) * c_c * (2.0 - c_c)
            rank_one = np.outer(p_c, p_c) + delta_h * C
            rank_mu = (Y_eff.T * weights) @ Y_eff
            C = (1.0 - c_1 - c_mu) * C + c_1 * rank_one + c_mu * rank_mu

            # Step-size adaptation (capped exponent for numerical safety)
            exponent = np.clip((c_sigma / d_sigma) * (norm_p_sigma / chi_n - 1.0), -1.0, 1.0)
            sigma *= float(np.exp(exponent))

        return x_best
