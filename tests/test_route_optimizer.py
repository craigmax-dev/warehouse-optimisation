"""Tests for RouteOptimizer."""

import pytest

from src.domain.robot import Robot
from src.domain.task import Task
from src.domain.warehouse_graph import NodeType, WarehouseGraph
from src.optimization.route_optimizer import RouteOptimizer


def _build_graph(capacity: int = 2) -> WarehouseGraph:
    """Build a simple 5-node bidirectional path graph for testing."""
    g = WarehouseGraph()
    positions = {
        "0": (0, 0),
        "1": (1, 0),
        "2": (2, 0),
        "3": (3, 0),
        "4": (4, 0),
    }
    node_types = {
        "0": NodeType.DOCK,
        "1": NodeType.STORAGE,
        "2": NodeType.INTERSECTION,
        "3": NodeType.STORAGE,
        "4": NodeType.DOCK,
    }
    for nid, pos in positions.items():
        g.add_waypoint(nid, pos, node_types[nid], capacity=capacity)

    # Forward and reverse edges along the path
    for a, b in [("0", "1"), ("1", "2"), ("2", "3"), ("3", "4")]:
        g.add_path(a, b, 1.0)
        g.add_path(b, a, 1.0)

    # Shortcut
    g.add_path("0", "2", 2.0)
    g.add_path("2", "4", 2.0)

    return g


def _make_robots() -> list[Robot]:
    return [
        Robot(id="R0", start_node="0"),
        Robot(id="R1", start_node="4"),
    ]


def _make_tasks() -> list[Task]:
    return [
        Task(id="T0", pickup_node="1", dropoff_node="3"),
        Task(id="T1", pickup_node="2", dropoff_node="4"),
    ]


def test_feasible_case() -> None:
    graph = _build_graph(capacity=2)
    robots = _make_robots()
    tasks = _make_tasks()

    result = RouteOptimizer(graph, robots, tasks, T_max=8).optimize()

    assert result.status.lower() in ("optimal", "optimal_inaccurate"), (
        f"Expected optimal status, got {result.status!r}"
    )
    # All tasks must be assigned
    assert len(result.task_assignments) == 2
    assert set(result.task_assignments.keys()) == {"T0", "T1"}


def test_congested_case() -> None:
    """All node capacities=1 (bottleneck): must still find an optimal solution."""
    graph = _build_graph(capacity=1)
    robots = _make_robots()
    tasks = _make_tasks()

    result = RouteOptimizer(graph, robots, tasks, T_max=8).optimize()

    assert result.status.lower() in ("optimal", "optimal_inaccurate"), (
        f"Expected optimal status in congested case, got {result.status!r}"
    )


def test_infeasible_case() -> None:
    """1 robot, 3 tasks, T_max=3 is too small to complete all tasks."""
    graph = _build_graph(capacity=2)
    robots = [Robot(id="R0", start_node="0")]
    tasks = [
        Task(id="T0", pickup_node="1", dropoff_node="3"),
        Task(id="T1", pickup_node="2", dropoff_node="4"),
        Task(id="T2", pickup_node="3", dropoff_node="0"),
    ]

    result = RouteOptimizer(graph, robots, tasks, T_max=3).optimize()

    assert result.status.lower() not in ("optimal",), (
        f"Expected non-optimal status for infeasible case, got {result.status!r}"
    )
