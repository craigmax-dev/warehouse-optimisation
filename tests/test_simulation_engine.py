"""Tests for SimulationEngine."""

import pytest

from src.domain.inventory import Inventory
from src.domain.robot import Robot
from src.domain.task import Task
from src.domain.warehouse_graph import NodeType, WarehouseGraph
from src.optimization.route_optimizer import OptimizationResult
from src.simulation.simulation_engine import SimulationEngine


def _make_fixed_result() -> OptimizationResult:
    """Return a hard-coded OptimizationResult for deterministic testing."""
    return OptimizationResult(
        status="optimal",
        objective_value=4.0,
        robot_paths={
            "R0": ["0", "1", "2", "3"],
            "R1": ["4", "3", "2", "4"],
        },
        task_assignments={"T0": "R0"},
        solve_time=0.1,
    )


def _make_graph() -> WarehouseGraph:
    g = WarehouseGraph()
    for nid, pos in [("0", (0, 0)), ("1", (1, 0)), ("2", (2, 0)), ("3", (3, 0)), ("4", (4, 0))]:
        g.add_waypoint(nid, pos, NodeType.INTERSECTION)
    for a, b in [("0", "1"), ("1", "2"), ("2", "3"), ("3", "4"), ("4", "3"), ("3", "2"), ("2", "4")]:
        g.add_path(a, b, 1.0)
    return g


def test_robot_positions_match_paths() -> None:
    graph = _make_graph()
    result = _make_fixed_result()
    robots = [Robot(id="R0", start_node="0"), Robot(id="R1", start_node="4")]
    tasks = [Task(id="T0", pickup_node="1", dropoff_node="3")]
    inventory = Inventory()
    inventory.add_stock("1", 5)

    engine = SimulationEngine(graph, result, robots, tasks, inventory)
    log = engine.run()

    r0_path = result.robot_paths["R0"]
    r1_path = result.robot_paths["R1"]

    for step in log.timesteps:
        t = step.time
        expected_r0 = r0_path[t] if t < len(r0_path) else r0_path[-1]
        expected_r1 = r1_path[t] if t < len(r1_path) else r1_path[-1]
        assert step.robot_positions["R0"] == expected_r0, (
            f"t={t}: R0 at {step.robot_positions['R0']!r}, expected {expected_r0!r}"
        )
        assert step.robot_positions["R1"] == expected_r1, (
            f"t={t}: R1 at {step.robot_positions['R1']!r}, expected {expected_r1!r}"
        )


def test_inventory_updated_after_task() -> None:
    graph = _make_graph()
    result = _make_fixed_result()
    robots = [Robot(id="R0", start_node="0"), Robot(id="R1", start_node="4")]
    tasks = [Task(id="T0", pickup_node="1", dropoff_node="3")]
    inventory = Inventory()
    inventory.add_stock("1", 5)
    inventory.add_stock("3", 0)

    engine = SimulationEngine(graph, result, robots, tasks, inventory)
    log = engine.run()

    # After simulation: node "1" should have lost 1 unit, node "3" should have gained 1
    final_inv = log.timesteps[-1].inventory_snapshot
    assert final_inv.get("1", 0) == 4, f"Expected 4 units at node '1', got {final_inv.get('1')}"
    assert final_inv.get("3", 0) == 1, f"Expected 1 unit at node '3', got {final_inv.get('3')}"
