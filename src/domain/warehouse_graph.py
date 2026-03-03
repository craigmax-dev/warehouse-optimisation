"""Warehouse graph domain model."""

import logging
from enum import Enum

import networkx as nx
import numpy as np

logger = logging.getLogger(__name__)


class NodeType(Enum):
    """Enumeration of warehouse node types.

    Attributes:
        STORAGE: A storage location for inventory.
        DOCK: A loading/unloading dock.
        INTERSECTION: A path intersection with no storage.
    """

    STORAGE = "storage"
    DOCK = "dock"
    INTERSECTION = "intersection"


class WarehouseGraph:
    """Directed graph representing the warehouse layout.

    Wraps a :class:`networkx.DiGraph` and provides domain-specific helpers
    for adding waypoints, paths, and querying distances.

    Example:
        >>> g = WarehouseGraph()
        >>> g.add_waypoint("A", (0, 0), NodeType.DOCK)
        >>> g.add_waypoint("B", (1, 0), NodeType.STORAGE)
        >>> g.add_path("A", "B", 1.0)
        >>> g.shortest_path("A", "B")
        ['A', 'B']
    """

    def __init__(self) -> None:
        """Initialise an empty warehouse graph."""
        self._graph: nx.DiGraph = nx.DiGraph()

    # ------------------------------------------------------------------
    # Mutators
    # ------------------------------------------------------------------

    def add_waypoint(
        self,
        node_id: str | int,
        pos: tuple[float, float],
        node_type: NodeType,
        capacity: int = 1,
    ) -> None:
        """Add a waypoint (node) to the warehouse graph.

        Args:
            node_id: Unique identifier for the node.
            pos: (x, y) coordinates used for visualisation.
            node_type: The type of this waypoint.
            capacity: Maximum number of robots that can occupy the node
                simultaneously. Defaults to 1.
        """
        self._graph.add_node(
            node_id, pos=pos, node_type=node_type, capacity=capacity
        )
        logger.debug("Added waypoint %s (%s) at %s", node_id, node_type, pos)

    def add_path(self, u: str | int, v: str | int, distance: float) -> None:
        """Add a directed edge (path segment) between two waypoints.

        Args:
            u: Source node identifier.
            v: Destination node identifier.
            distance: Travel distance (or cost) for this segment.
        """
        self._graph.add_edge(u, v, distance=distance)
        logger.debug("Added path %s -> %s (distance=%.2f)", u, v, distance)

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def shortest_path(self, u: str | int, v: str | int) -> list:
        """Return the shortest path between two nodes.

        Args:
            u: Source node identifier.
            v: Destination node identifier.

        Returns:
            Ordered list of node identifiers from *u* to *v*.

        Raises:
            networkx.NetworkXNoPath: If no path exists.
        """
        return nx.shortest_path(self._graph, u, v, weight="distance")

    def shortest_path_length(self, u: str | int, v: str | int) -> float:
        """Return the total distance of the shortest path between two nodes.

        Args:
            u: Source node identifier.
            v: Destination node identifier.

        Returns:
            Sum of edge distances along the shortest path.

        Raises:
            networkx.NetworkXNoPath: If no path exists.
        """
        return nx.shortest_path_length(self._graph, u, v, weight="distance")

    def get_neighbors(self, node: str | int) -> list:
        """Return the direct successors of *node*.

        Args:
            node: Node identifier.

        Returns:
            List of successor node identifiers.
        """
        return list(self._graph.successors(node))

    def get_edges(self) -> list:
        """Return all edges as (u, v, data) triples.

        Returns:
            List of (u, v, attribute_dict) tuples.
        """
        return list(self._graph.edges(data=True))

    def get_distance_matrix(self) -> np.ndarray:
        """Return an all-pairs shortest-path distance matrix.

        Nodes are ordered by their sorted identifiers.  Unreachable pairs
        receive a value of ``numpy.inf``.

        Returns:
            2-D ndarray of shape ``(n_nodes, n_nodes)``.
        """
        nodes = sorted(self._graph.nodes())
        n = len(nodes)
        idx = {node: i for i, node in enumerate(nodes)}
        matrix = np.full((n, n), np.inf)
        np.fill_diagonal(matrix, 0.0)
        for u, v, data in self._graph.edges(data=True):
            matrix[idx[u], idx[v]] = data.get("distance", 1.0)
        # Floyd-Warshall to fill in multi-hop paths
        for k in range(n):
            for i in range(n):
                for j in range(n):
                    if matrix[i, k] + matrix[k, j] < matrix[i, j]:
                        matrix[i, j] = matrix[i, k] + matrix[k, j]
        return matrix

    def get_node_positions(self) -> dict:
        """Return a mapping of node identifier to (x, y) position.

        Returns:
            Dict mapping node_id to its ``(x, y)`` tuple.
        """
        return {
            node: data["pos"]
            for node, data in self._graph.nodes(data=True)
            if "pos" in data
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @property
    def nodes(self):
        """Expose the underlying networkx node view."""
        return self._graph.nodes

    @property
    def graph(self) -> nx.DiGraph:
        """Return the underlying :class:`networkx.DiGraph`."""
        return self._graph
