"""Route optimisation using a Mixed-Integer Quadratic Program (MIQP) via cvxpy."""

import logging
import time
from dataclasses import dataclass, field

import cvxpy as cp
import numpy as np

from src.domain.robot import Robot
from src.domain.task import Task
from src.domain.warehouse_graph import WarehouseGraph

logger = logging.getLogger(__name__)


@dataclass
class OptimizationResult:
    """Result returned by :class:`RouteOptimizer`.

    Attributes:
        status: Solver status string (e.g. ``"optimal"``).
        objective_value: Optimal objective value achieved.
        robot_paths: Mapping of robot_id to ordered list of node_ids visited.
        task_assignments: Mapping of task_id to the robot_id assigned to it.
        solve_time: Wall-clock seconds taken by the solver.
    """

    status: str
    objective_value: float
    robot_paths: dict[str, list]
    task_assignments: dict[str, str]
    solve_time: float = field(default=0.0)


class RouteOptimizer:
    """Solves a multi-robot routing and task-assignment problem as a MIQP.

    The optimiser builds a Mixed-Integer Program using *cvxpy* and attempts
    to solve with SCIP (falling back to GLPK_MI).  Binary variables track
    edge traversals, waiting, occupancy, and task assignments over a discrete
    time horizon ``[0, T_max)``.

    Args:
        graph: Warehouse graph containing nodes and edge distances.
        robots: List of robots to be routed.
        tasks: List of tasks to be assigned and executed.
        T_max: Number of discrete time steps in the planning horizon.
        wait_penalty: Penalty coefficient applied to waiting actions in the
            objective function.

    Example:
        >>> result = RouteOptimizer(graph, robots, tasks, T_max=10).optimize()
        >>> result.status
        'optimal'
    """

    def __init__(
        self,
        graph: WarehouseGraph,
        robots: list[Robot],
        tasks: list[Task],
        T_max: int = 10,
        wait_penalty: float = 0.1,
    ) -> None:
        self._graph = graph
        self._robots = robots
        self._tasks = tasks
        self._T_max = T_max
        self._alpha = wait_penalty

        # Integer node indexing (cvxpy requires integer indices)
        self._nodes: list = sorted(graph.nodes)
        self._n: int = len(self._nodes)
        self._node_idx: dict = {node: i for i, node in enumerate(self._nodes)}

        # Edge list as (i_idx, j_idx) pairs
        self._edges: list[tuple[int, int]] = [
            (self._node_idx[u], self._node_idx[v])
            for u, v, _ in graph.get_edges()
        ]

        # Distance lookup d[i_idx, j_idx]
        self._dist_matrix: np.ndarray = graph.get_distance_matrix()

        # Node capacities
        self._cap: list[int] = [
            graph.nodes[n].get("capacity", 1) for n in self._nodes
        ]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def optimize(self) -> OptimizationResult:
        """Solve the MIQP and return an :class:`OptimizationResult`.

        Returns:
            An :class:`OptimizationResult` with solver status, objective,
            robot paths, and task assignments.
        """
        R = len(self._robots)
        K = len(self._tasks)
        N = self._n
        T = self._T_max
        E = self._edges

        if N == 0 or R == 0:
            return OptimizationResult(
                status="infeasible",
                objective_value=float("inf"),
                robot_paths={r.id: [] for r in self._robots},
                task_assignments={},
            )

        # ------------------------------------------------------------------
        # Decision variables
        # ------------------------------------------------------------------
        # x[r, e, t]: robot r traverses edge e at time t
        x = {}
        for r in range(R):
            for e_idx, (i, j) in enumerate(E):
                for t in range(T):
                    x[r, e_idx, t] = cp.Variable(boolean=True, name=f"x_{r}_{e_idx}_{t}")

        # w[r, i, t]: robot r waits at node i at time t
        w = {}
        for r in range(R):
            for i in range(N):
                for t in range(T):
                    w[r, i, t] = cp.Variable(boolean=True, name=f"w_{r}_{i}_{t}")

        # z[r, i, t]: robot r occupies node i at time t
        z = {}
        for r in range(R):
            for i in range(N):
                for t in range(T):
                    z[r, i, t] = cp.Variable(boolean=True, name=f"z_{r}_{i}_{t}")

        # y[r, k]: robot r is assigned task k
        y = {}
        for r in range(R):
            for k in range(K):
                y[r, k] = cp.Variable(boolean=True, name=f"y_{r}_{k}")

        # ------------------------------------------------------------------
        # Objective
        # ------------------------------------------------------------------
        travel_cost = cp.sum(
            [
                self._dist_matrix[i, j] * x[r, e_idx, t]
                for r in range(R)
                for e_idx, (i, j) in enumerate(E)
                for t in range(T)
            ]
        ) if E else cp.Constant(0)

        wait_cost = cp.sum(
            [w[r, i, t] for r in range(R) for i in range(N) for t in range(T)]
        )

        objective = cp.Minimize(travel_cost + self._alpha * wait_cost)

        # ------------------------------------------------------------------
        # Constraints
        # ------------------------------------------------------------------
        constraints: list = []

        # Helper: edges into node j and out of node i
        def in_edges(j: int) -> list[tuple[int, int]]:
            return [(e_idx, i) for e_idx, (i, jj) in enumerate(E) if jj == j]

        def out_edges(i: int) -> list[tuple[int, int]]:
            return [(e_idx, j) for e_idx, (ii, j) in enumerate(E) if ii == i]

        for r in range(R):
            origin_node = self._robots[r].start_node
            origin_idx = self._node_idx[origin_node]

            # 1. Initial occupancy
            constraints.append(z[r, origin_idx, 0] == 1)
            for i in range(N):
                if i != origin_idx:
                    constraints.append(z[r, i, 0] == 0)

            for t in range(T):
                # 2. Outflow = occupancy
                for i in range(N):
                    out_flow = cp.sum([x[r, e_idx, t] for e_idx, _ in out_edges(i)]) if out_edges(i) else cp.Constant(0)
                    constraints.append(out_flow + w[r, i, t] == z[r, i, t])

                # 3. Flow conservation (for t >= 1)
                if t >= 1:
                    for i in range(N):
                        in_flow = cp.sum([x[r, e_idx, t - 1] for e_idx, _ in in_edges(i)]) if in_edges(i) else cp.Constant(0)
                        constraints.append(z[r, i, t] == in_flow + w[r, i, t - 1])

        # 4. Task assignment: each task assigned to exactly one robot
        for k in range(K):
            constraints.append(cp.sum([y[r, k] for r in range(R)]) == 1)

        # 5. Task execution: if assigned, robot must visit pickup and dropoff
        max_tasks_per_robot = 2
        for r in range(R):
            for k in range(K):
                pickup_idx = self._node_idx[self._tasks[k].pickup_node]
                dropoff_idx = self._node_idx[self._tasks[k].dropoff_node]

                visit_pickup = cp.sum([z[r, pickup_idx, t] for t in range(T)])
                visit_dropoff = cp.sum([z[r, dropoff_idx, t] for t in range(T)])

                constraints.append(visit_pickup >= y[r, k])
                constraints.append(visit_dropoff >= y[r, k])

            # 6b. Robot task capacity
            constraints.append(
                cp.sum([y[r, k] for k in range(K)]) <= max_tasks_per_robot
            )

        # 6a. Node capacity: at most cap[i] robots at node i at time t
        for i in range(N):
            for t in range(T):
                constraints.append(
                    cp.sum([z[r, i, t] for r in range(R)]) <= self._cap[i]
                )

        # ------------------------------------------------------------------
        # Solve
        # ------------------------------------------------------------------
        problem = cp.Problem(objective, constraints)
        t0 = time.perf_counter()
        try:
            problem.solve(solver=cp.SCIP, verbose=False)
        except Exception as exc:
            logger.warning("SCIP failed (%s); falling back to GLPK_MI", exc)
            try:
                problem.solve(solver=cp.GLPK_MI, verbose=False)
            except Exception as exc2:
                logger.error("GLPK_MI also failed: %s", exc2)
        solve_time = time.perf_counter() - t0

        logger.info("Solver status: %s  (%.2fs)", problem.status, solve_time)

        status = problem.status if problem.status else "infeasible"
        obj_val = float(problem.value) if problem.value is not None else float("inf")

        if status not in ("optimal", "optimal_inaccurate"):
            return OptimizationResult(
                status=status,
                objective_value=obj_val,
                robot_paths={r.id: [r.start_node] for r in self._robots},
                task_assignments={},
                solve_time=solve_time,
            )

        # ------------------------------------------------------------------
        # Extract robot paths
        # ------------------------------------------------------------------
        robot_paths = self._extract_paths(x, w, z, R, N, T)

        # Extract task assignments
        task_assignments: dict[str, str] = {}
        for k in range(K):
            for r in range(R):
                if y[r, k].value is not None and round(float(y[r, k].value)) == 1:
                    task_assignments[self._tasks[k].id] = self._robots[r].id
                    break

        return OptimizationResult(
            status=status,
            objective_value=obj_val,
            robot_paths=robot_paths,
            task_assignments=task_assignments,
            solve_time=solve_time,
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _extract_paths(
        self,
        x: dict,
        w: dict,
        z: dict,
        R: int,
        N: int,
        T: int,
    ) -> dict[str, list]:
        """Extract human-readable node paths from solved variable values.

        Args:
            x: Edge-traversal binary variables.
            w: Waiting binary variables.
            z: Occupancy binary variables.
            R: Number of robots.
            N: Number of nodes.
            T: Time horizon.

        Returns:
            Dict mapping robot_id to ordered list of node_ids visited.
        """
        E = self._edges
        paths: dict[str, list] = {}

        for r in range(R):
            robot_id = self._robots[r].id
            path: list = []

            # Find current node at each timestep from z values
            for t in range(T):
                for i in range(N):
                    val = z[r, i, t].value
                    if val is not None and round(float(val)) == 1:
                        path.append(self._nodes[i])
                        break

            # Deduplicate consecutive duplicates while preserving structure
            if not path:
                path = [self._robots[r].start_node]

            paths[robot_id] = path

        return paths
