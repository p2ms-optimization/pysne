from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
from .model import Cluster


class BaseClusterer(ABC):
    """
    Abstract base class for Phase 1 clustering algorithms in PySNE.

    Each clusterer localizes promising basins of attraction in the search domain
    and returns a list of Cluster objects for Phase 2 local optimization.
    """

    @abstractmethod
    def cluster(
        self,
        problem: Any,
        params: Dict[str, Any],
        history: Optional[List[Dict[str, Any]]] = None,
    ) -> List[Cluster]:
        """
        Partitions the search space into candidate niche clusters.

        Parameters
        ----------
        problem : BaseProblem
            Problem instance providing domain, n_var, and evaluate_fitness.
        params : dict
            Algorithm hyperparameters.
        history : list of dict, optional
            Optional list for recording diagnostic trace information.

        Returns
        -------
        list of Cluster
            Identified clusters representing candidate optima regions.
        """
        pass
