import numpy as np
from typing import Optional, List, Tuple


class Cluster:
    """
    Representation of a localized search region in the domain space.

    Mathematically, a cluster is centered at x with radius p, and may optionally
    store the sample points (`members`) and per-dimension bounding box (`bounds`)
    discovered during Phase 1 clustering.

    Attributes
    ----------
    center : numpy.ndarray
        The coordinate point representing the center (best point) of the cluster.
    radius : float
        The scalar radius defining the cluster's neighborhood.
    members : numpy.ndarray or None
        Optional array of shape (k, n) storing the sample points in this cluster.
    bounds : list of tuple or None
        Optional per-dimension bounds [(lo_1, hi_1), ..., (lo_n, hi_n)].
    """

    def __init__(
        self,
        center: np.ndarray,
        radius: float,
        members: Optional[np.ndarray] = None,
        bounds: Optional[List[Tuple[float, float]]] = None,
    ):
        self.center = np.array(center, dtype=float)
        self.radius = float(radius)
        self.members = None if members is None else np.asarray(members, dtype=float)
        self.bounds = None if bounds is None else [(float(lo), float(hi)) for lo, hi in bounds]

    def __repr__(self) -> str:
        n_mem = 0 if self.members is None else len(self.members)
        return f"Cluster(center={self.center.round(4)}, radius={self.radius:.4f}, members={n_mem})"
