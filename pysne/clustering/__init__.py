from .base import BaseClusterer
from .model import Cluster
from .modified_clustering_process import perform_iterative_clustering
from .spiral import SpiralClusterer
from .nbc import NBCClusterer
from .hill_valley import HillValleyClusterer, hill_valley_test

CLUSTERERS = {
    "spiral": SpiralClusterer,
    "pysne": SpiralClusterer,
    "nbc": NBCClusterer,
    "hill_valley": HillValleyClusterer,
    "hvc": HillValleyClusterer,
}


def get_clusterer(clusterer_input):
    """
    Resolves a Phase 1 clusterer from a string identifier, BaseClusterer class,
    BaseClusterer instance, or a callable.

    Parameters
    ----------
    clusterer_input : str, BaseClusterer, or callable
        The clustering strategy configuration.

    Returns
    -------
    BaseClusterer or callable
        The resolved clusterer instance or function.
    """
    if isinstance(clusterer_input, str):
        key = clusterer_input.lower()
        if key not in CLUSTERERS:
            available = list(CLUSTERERS.keys())
            raise ValueError(f"Unknown clusterer '{clusterer_input}'. Available: {available}")
        return CLUSTERERS[key]()
    elif isinstance(clusterer_input, BaseClusterer):
        return clusterer_input
    elif isinstance(clusterer_input, type) and issubclass(clusterer_input, BaseClusterer):
        return clusterer_input()
    elif callable(clusterer_input):
        return clusterer_input
    else:
        raise TypeError(
            f"Invalid clusterer type: {type(clusterer_input)}. "
            "Must be a string, BaseClusterer subclass/instance, or callable."
        )


__all__ = [
    "BaseClusterer",
    "Cluster",
    "SpiralClusterer",
    "NBCClusterer",
    "HillValleyClusterer",
    "hill_valley_test",
    "perform_iterative_clustering",
    "CLUSTERERS",
    "get_clusterer",
]
