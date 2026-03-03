"""Simulation engine for warehouse task execution."""

import logging
from dataclasses import dataclass, field
from typing import Any

from src.domain.inventory import Inventory
from src.domain.robot import Robot
from src.domain.task import Task
from src.domain.warehouse_graph import WarehouseGraph
from src.optimization.route_optimizer import OptimizationResult

logger = logging.getLogger(__name__)


@dataclass
class TimeStep:
    """Snapshot of the warehouse state at a single simulation step.

    Attributes:
        time: Integer time index.
        robot_positions: Mapping of robot_id to its current node_id.
        inventory_snapshot: Mapping of node_id to current stock level.
        completed_tasks: List of task_ids completed at or before this step.
    """

    time: int
    robot_positions: dict[str, Any]
    inventory_snapshot: dict
    completed_tasks: list[str]


@dataclass
class SimulationLog:
    """Complete log of a simulation run.

    Attributes:
        timesteps: Ordered list of :class:`TimeStep` snapshots.
        total_time: Total number of time steps executed.
    """

    timesteps: list[TimeStep]
    total_time: int


class SimulationEngine:
    """Executes the optimised robot paths and updates inventory state.

    The engine steps through the optimised paths returned by
    :class:`~src.optimization.route_optimizer.RouteOptimizer`, performing
    pickup/dropoff operations as robots visit the relevant nodes.

    Args:
        graph: The warehouse graph (unused for path-following but kept for
            extensibility).
        result: The optimisation result containing robot paths and task
            assignments.
        robots: List of robots participating in the simulation.
        tasks: List of tasks to be executed.
        inventory: Inventory object whose stock levels will be mutated.

    Example:
        >>> engine = SimulationEngine(graph, result, robots, tasks, inventory)
        >>> log = engine.run()
        >>> log.total_time
        10
    """

    def __init__(
        self,
        graph: WarehouseGraph,
        result: OptimizationResult,
        robots: list[Robot],
        tasks: list[Task],
        inventory: Inventory,
    ) -> None:
        self._graph = graph
        self._result = result
        self._robots = {r.id: r for r in robots}
        self._tasks = {t.id: t for t in tasks}
        self._inventory = inventory

    def run(self) -> SimulationLog:
        """Execute the simulation and return a full :class:`SimulationLog`.

        Returns:
            A :class:`SimulationLog` with one :class:`TimeStep` per step.
        """
        paths = self._result.robot_paths
        assignments = self._result.task_assignments  # task_id -> robot_id

        # Reverse assignment: robot_id -> [task_ids]
        robot_tasks: dict[str, list[str]] = {rid: [] for rid in self._robots}
        for task_id, robot_id in assignments.items():
            if robot_id in robot_tasks:
                robot_tasks[robot_id].append(task_id)

        # Track per-task state: "pending" -> "picked_up" -> "done"
        task_state: dict[str, str] = {tid: "pending" for tid in self._tasks}

        max_steps = max((len(p) for p in paths.values()), default=1)
        timesteps: list[TimeStep] = []
        completed_tasks: list[str] = []

        for t in range(max_steps):
            robot_positions: dict[str, Any] = {}

            for robot_id, path in paths.items():
                node = path[t] if t < len(path) else path[-1]
                robot_positions[robot_id] = node

                # Check tasks assigned to this robot
                for task_id in robot_tasks.get(robot_id, []):
                    task = self._tasks[task_id]
                    state = task_state[task_id]

                    if state == "pending" and node == task.pickup_node:
                        # Pickup: remove one unit from inventory
                        try:
                            self._inventory.remove_stock(task.pickup_node, 1)
                            task_state[task_id] = "picked_up"
                            logger.info(
                                "t=%d  Robot %s picked up task %s at node %s",
                                t, robot_id, task_id, node,
                            )
                        except ValueError as exc:
                            logger.warning("Pickup skipped: %s", exc)

                    elif state == "picked_up" and node == task.dropoff_node:
                        # Dropoff: add one unit to inventory
                        self._inventory.add_stock(task.dropoff_node, 1)
                        task_state[task_id] = "done"
                        if task_id not in completed_tasks:
                            completed_tasks.append(task_id)
                        logger.info(
                            "t=%d  Robot %s dropped off task %s at node %s",
                            t, robot_id, task_id, node,
                        )

            timesteps.append(
                TimeStep(
                    time=t,
                    robot_positions=dict(robot_positions),
                    inventory_snapshot=self._inventory.get_all_stock(),
                    completed_tasks=list(completed_tasks),
                )
            )

        return SimulationLog(timesteps=timesteps, total_time=max_steps)
