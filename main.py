"""Warehouse optimisation demo entry point."""

import logging
import sys

import matplotlib
matplotlib.use("Agg")

from src.domain.inventory import Inventory
from src.domain.robot import Robot
from src.domain.task import Task
from src.domain.warehouse_graph import NodeType, WarehouseGraph
from src.optimization.route_optimizer import RouteOptimizer
from src.simulation.simulation_engine import SimulationEngine
from src.visualization.visualizer import Visualizer

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


def build_warehouse() -> WarehouseGraph:
    """Build a ~12-node warehouse graph with mixed node types."""
    g = WarehouseGraph()

    nodes = [
        # id,   pos,        type,                   capacity
        ("D1",  (0, 2),     NodeType.DOCK,           2),
        ("D2",  (0, 0),     NodeType.DOCK,           2),
        ("I1",  (2, 2),     NodeType.INTERSECTION,   2),
        ("I2",  (2, 1),     NodeType.INTERSECTION,   2),
        ("I3",  (2, 0),     NodeType.INTERSECTION,   2),
        ("S1",  (4, 3),     NodeType.STORAGE,        2),
        ("S2",  (4, 2),     NodeType.STORAGE,        2),
        ("S3",  (4, 1),     NodeType.STORAGE,        2),
        ("S4",  (4, 0),     NodeType.STORAGE,        2),
        ("I4",  (6, 2),     NodeType.INTERSECTION,   2),
        ("S5",  (8, 2),     NodeType.STORAGE,        2),
        ("S6",  (8, 0),     NodeType.STORAGE,        2),
    ]
    for nid, pos, ntype, cap in nodes:
        g.add_waypoint(nid, pos, ntype, capacity=cap)

    edges = [
        ("D1", "I1", 2.0), ("I1", "D1", 2.0),
        ("D2", "I3", 2.0), ("I3", "D2", 2.0),
        ("I1", "I2", 1.0), ("I2", "I1", 1.0),
        ("I2", "I3", 1.0), ("I3", "I2", 1.0),
        ("I1", "S1", 2.0), ("S1", "I1", 2.0),
        ("I1", "S2", 2.0), ("S2", "I1", 2.0),
        ("I2", "S3", 2.0), ("S3", "I2", 2.0),
        ("I3", "S4", 2.0), ("S4", "I3", 2.0),
        ("S2", "I4", 2.0), ("I4", "S2", 2.0),
        ("I4", "S5", 2.0), ("S5", "I4", 2.0),
        ("I4", "S6", 2.0), ("S6", "I4", 2.0),
    ]
    for u, v, d in edges:
        g.add_path(u, v, d)

    return g


def main() -> None:
    """Run the warehouse optimisation demo."""
    graph = build_warehouse()

    robots = [
        Robot(id="R0", start_node="D1"),
        Robot(id="R1", start_node="D2"),
    ]

    tasks = [
        Task(id="T0", pickup_node="S1", dropoff_node="D2", priority=2),
        Task(id="T1", pickup_node="S3", dropoff_node="D1", priority=1),
        Task(id="T2", pickup_node="S5", dropoff_node="D2", priority=1),
    ]

    inventory = Inventory()
    for node in ("S1", "S2", "S3", "S4", "S5", "S6"):
        inventory.add_stock(node, 10)

    # ---------------------------------------------------------------
    # Visualise warehouse layout
    # ---------------------------------------------------------------
    viz = Visualizer()
    viz.plot_warehouse(graph, save_path="/tmp/warehouse_layout.png")
    logger.info("Warehouse layout saved to /tmp/warehouse_layout.png")

    # ---------------------------------------------------------------
    # Optimise routes
    # ---------------------------------------------------------------
    logger.info("Running route optimiser (T_max=10)...")
    optimizer = RouteOptimizer(graph, robots, tasks, T_max=10, wait_penalty=0.1)
    result = optimizer.optimize()

    logger.info("Solver status   : %s", result.status)
    logger.info("Objective value : %.4f", result.objective_value)
    logger.info("Solve time      : %.2f s", result.solve_time)
    logger.info("Task assignments: %s", result.task_assignments)
    for rid, path in result.robot_paths.items():
        logger.info("  %s path: %s", rid, path)

    # ---------------------------------------------------------------
    # Simulate
    # ---------------------------------------------------------------
    engine = SimulationEngine(graph, result, robots, tasks, inventory)
    sim_log = engine.run()

    viz.plot_solution(graph, sim_log, save_path="/tmp/warehouse_solution.png")
    logger.info("Solution plot saved to /tmp/warehouse_solution.png")

    # ---------------------------------------------------------------
    # Summary statistics
    # ---------------------------------------------------------------
    print("\n" + "=" * 50)
    print("WAREHOUSE OPTIMISATION SUMMARY")
    print("=" * 50)
    print(f"Solver status     : {result.status}")
    print(f"Objective value   : {result.objective_value:.4f}")
    print(f"Solve time        : {result.solve_time:.2f} s")
    print(f"Total sim steps   : {sim_log.total_time}")
    print(f"Tasks assigned    : {len(result.task_assignments)} / {len(tasks)}")

    final_step = sim_log.timesteps[-1]
    print(f"Tasks completed   : {len(final_step.completed_tasks)}")
    print(f"Final inventory   : {final_step.inventory_snapshot}")
    print("=" * 50)


if __name__ == "__main__":
    main()
