from typing import List, Dict, Any, Optional
from .base import BaseClusterer
from .model import Cluster
from .modified_clustering_process import perform_iterative_clustering


class SpiralClusterer(BaseClusterer):
    """
    Default PySNE Iterative Function Clustering using Sobol sampling,
    multi-point valley/peak checking, and spiral dynamics contraction.
    """

    def cluster(
        self,
        problem: Any,
        params: Dict[str, Any],
        history: Optional[List[Dict[str, Any]]] = None,
    ) -> List[Cluster]:
        return perform_iterative_clustering(problem, params, history=history)
