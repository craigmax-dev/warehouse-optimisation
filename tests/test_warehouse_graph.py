"""Tests for WarehouseGraph."""

import numpy as np
import pytest

from src.domain.warehouse_graph import NodeType, WarehouseGraph


@pytest.fixture()
def simple_graph() -> WarehouseGraph:
    g = WarehouseGraph()
    g.add_waypoint("A", (0, 0), NodeType.DOCK, capacity=2)
    g.add_waypoint("B", (1, 0), NodeType.INTERSECTION)
    g.add_waypoint("C", (2, 0), NodeType.STORAGE)
    g.add_path("A", "B", 1.0)
    g.add_path("B", "C", 2.0)
    g.add_path("A", "C", 5.0)
    return g


def test_add_waypoint_and_path(simple_graph: WarehouseGraph) -> None:
    nodes = list(simple_graph.nodes)
    assert "A" in nodes
    assert "B" in nodes
    assert "C" in nodes
    edges = [(u, v) for u, v, _ in simple_graph.get_edges()]
    assert ("A", "B") in edges
    assert ("B", "C") in edges


def test_shortest_path(simple_graph: WarehouseGraph) -> None:
    path = simple_graph.shortest_path("A", "C")
    assert path == ["A", "B", "C"]


def test_shortest_path_length(simple_graph: WarehouseGraph) -> None:
    length = simple_graph.shortest_path_length("A", "C")
    assert length == pytest.approx(3.0)


def test_distance_matrix_shape(simple_graph: WarehouseGraph) -> None:
    matrix = simple_graph.get_distance_matrix()
    assert matrix.shape == (3, 3)


def test_get_node_positions(simple_graph: WarehouseGraph) -> None:
    positions = simple_graph.get_node_positions()
    assert positions["A"] == (0, 0)
    assert positions["C"] == (2, 0)


def test_get_neighbors(simple_graph: WarehouseGraph) -> None:
    neighbors = simple_graph.get_neighbors("A")
    assert set(neighbors) == {"B", "C"}
