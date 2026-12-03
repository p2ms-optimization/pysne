import numpy as np
from typing import List, Tuple, Dict, Any, Optional
from pysne.optimizers.base import BaseOptimizer


class AMaLGaMOptimizer(BaseOptimizer):
    """
    Pure-NumPy Adapted Maximum-Likelihood Gaussian Model (AMaLGaM; Bosman et al., 2008/2013;
    Maree et al., 2018 — core local optimizer of HillVallEA).

    Supports both:
    - `univariate=False`: full covariance matrix ("amalgam")
    - `univariate=True`:  diagonal variance vector ("amalgam_univariate" / "amu")
    """

    def __init__(
        self,
        univariate: bool = False,
        popsize: Optional[int] = None,
        max_gen: Optional[int] = None,
        tau: Optional[float] = None,
    ):
        self.univariate = bool(univariate)
        self.popsize = popsize
        self.max_gen = max_gen
        self.tau = tau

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

        # Clip samples to global problem.domain while initializing scale from cluster_domain
        prob_domain = getattr(problem, "domain", cluster_domain)
        lo = np.array([b[0] for b in prob_domain], dtype=float)
        hi = np.array([b[1] for b in prob_domain], dtype=float)

        # Default population sizes following Maree et al. (2018), Table 1
        default_pop = (
            max(6, int(np.ceil(10.0 * np.sqrt(n))))
            if self.univariate
            else max(8, int(np.ceil(17.0 + 3.0 * (n ** 1.5))))
        )
        lam = int(
            self.popsize
            if self.popsize is not None
            else params.get("amalgam_popsize", default_pop)
        )
        max_gen = int(
            self.max_gen
            if self.max_gen is not None
            else params.get("amalgam_max_gen", 100)
        )
        tau = float(self.tau if self.tau is not None else params.get("amalgam_tau", 0.35))
        epsilon = float(params.get("epsilon", 1e-7))
        is_sne = getattr(problem, "equations", None) is not None and len(problem.equations) > 0

        seed = params.get("seed", None)
        rng = np.random.default_rng(seed)

        mu_sel = max(2, min(lam - 1, int(np.floor(tau * lam))))
        n_ams = max(1, int(np.floor(0.5 * tau * lam)))

        # Initialize mean and covariance / variance from cluster members if available
        mean = np.clip(np.array(cluster.center, dtype=float), lo, hi)
        x_best = mean.copy()
        f_best = float(problem.evaluate_fitness(x_best))

        members = getattr(cluster, "members", None)
        min_var = (1e-3 * widths) ** 2
        default_var = (0.3 * widths) ** 2

        if self.univariate:
            if members is not None and len(members) >= 2:
                var = np.maximum(np.var(members, axis=0), min_var)
            else:
                var = default_var.copy()
            cov = None
        else:
            if members is not None and len(members) >= n + 1 and n > 1:
                cov = np.cov(members, rowvar=False)
                cov = 0.5 * (cov + cov.T) + np.diag(min_var)
            elif members is not None and len(members) >= 2:
                cov = np.diag(np.maximum(np.var(members, axis=0), min_var))
            else:
                cov = np.diag(default_var)
            var = None

        # Adaptive Variance Scaling (AVS) & Anticipated Mean Shift (AMS) state
        c_mult = 1.0
        eta_dec = 0.9
        eta_inc = 1.0 / eta_dec
        theta_sdr = 1.0
        no_imp_stretch = 0
        max_nis = 25 + n
        mean_shift = np.zeros(n, dtype=float)

        for _ in range(max_gen):
            # 1. Sample population around current Gaussian model (elitism on slot 0)
            if self.univariate:
                std = np.sqrt(np.maximum(c_mult * var, 1e-24))
                X = mean + rng.standard_normal((lam, n)) * std
            else:
                cov_scaled = 0.5 * c_mult * (cov + cov.T)
                eigvals, B = np.linalg.eigh(cov_scaled)
                eigvals = np.maximum(eigvals, 1e-24)
                X = mean + (rng.standard_normal((lam, n)) * np.sqrt(eigvals)) @ B.T

            X[0] = x_best

            # 2. Apply Anticipated Mean Shift (AMS) to a subset of solutions
            if np.linalg.norm(mean_shift) > 0.0:
                end_ams = min(lam, 1 + n_ams)
                X[1:end_ams] = X[1:end_ams] + 2.0 * c_mult * mean_shift

            X = np.clip(X, lo, hi)

            # 3. Evaluate fitness (maximization)
            fitness = np.array([problem.evaluate_fitness(x) for x in X], dtype=float)
            order = np.argsort(-fitness)

            prev_f_best = f_best
            improved = fitness[order[0]] > f_best
            if improved:
                f_best = float(fitness[order[0]])
                x_best = X[order[0]].copy()

            # Early stopping checks
            if is_sne and (1.0 - f_best) <= epsilon:
                break
            max_std = (
                float(np.max(np.sqrt(np.maximum(c_mult * var, 0.0))))
                if self.univariate
                else float(np.max(np.sqrt(np.maximum(c_mult * np.diag(cov), 0.0))))
            )
            if max_std < 1e-12 or float(np.std(fitness)) < 1e-12:
                break

            # 4. Truncation selection and Maximum-Likelihood parameter estimation
            sel_X = X[order[:mu_sel]]
            old_mean = mean.copy()
            mean = np.mean(sel_X, axis=0)
            mean_shift = mean - old_mean

            centered = sel_X - mean
            if self.univariate:
                var = np.maximum(np.mean(centered ** 2, axis=0), 1e-24)
            else:
                cov = (centered.T @ centered) / mu_sel
                cov = 0.5 * (cov + cov.T) + 1e-24 * np.eye(n)

            # 5. Adaptive Variance Scaling (SDR)
            if improved:
                no_imp_stretch = 0
                better_pts = X[fitness > prev_f_best]
                avg_imp = np.mean(better_pts, axis=0)
                diff_imp = avg_imp - old_mean
                if self.univariate:
                    sdr = float(np.max(np.abs(diff_imp) / np.sqrt(np.maximum(var, 1e-24))))
                else:
                    eigvals_c, B_c = np.linalg.eigh(0.5 * (cov + cov.T))
                    eigvals_c = np.maximum(eigvals_c, 1e-24)
                    sdr = float(np.linalg.norm((B_c.T @ diff_imp) / np.sqrt(eigvals_c)) / np.sqrt(n))

                if sdr > theta_sdr:
                    c_mult = min(10.0, c_mult * eta_inc)
            else:
                no_imp_stretch += 1
                if c_mult > 1.0 or no_imp_stretch >= max_nis:
                    c_mult = max(1e-12, c_mult * eta_dec)

        return x_best
