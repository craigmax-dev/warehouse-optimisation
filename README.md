# Warehouse Optimisation

A warehouse inventory management simulation system that uses Mixed-Integer Quadratic Programming (MIQP) to optimise multi-robot routing and task assignment.

## Description

This project models a warehouse as a directed graph of waypoints (storage locations, docks, and intersections). Autonomous robots must be routed across the graph to execute pick-and-place tasks subject to node capacity and time-horizon constraints. The optimiser minimises total travel distance plus a penalty for waiting, then a discrete-event simulation engine replays the resulting plans while updating inventory levels.

---

## Mathematical Formulation (MIQP)

### Sets & Parameters

| Symbol | Description |
|--------|-------------|
| R | Set of robots |
| K | Set of tasks |
| N | Set of nodes |
| E | Set of directed edges (i,j) |
| T | Discrete time horizon {0,...,T_max-1} |
| d_ij | Distance of edge (i,j) |
| alpha | Waiting penalty coefficient |
| cap_i | Robot capacity of node i |
| origin_r | Start node of robot r |
| pickup_k, dropoff_k | Pickup and dropoff nodes of task k |

### Decision Variables

| Variable | Domain | Description |
|----------|--------|-------------|
| x[r,i,j,t] | Binary | Robot r traverses edge (i,j) at time t |
| w[r,i,t] | Binary | Robot r waits at node i at time t |
| z[r,i,t] | Binary | Robot r occupies node i at time t |
| y[r,k] | Binary | Task k assigned to robot r |

### Objective

Minimise: sum over r,edges,t of d_ij * x[r,i,j,t]  +  alpha * sum over r,i,t of w[r,i,t]

### Constraints

1. **Initial position:** z[r, origin_r, 0] = 1 for all r
2. **Flow conservation** (t >= 1): z[r,i,t] = sum_{j:(j,i) in E} x[r,j,i,t-1] + w[r,i,t-1]
3. **Outflow equals occupancy:** sum_{j:(i,j) in E} x[r,i,j,t] + w[r,i,t] = z[r,i,t]
4. **Task assignment:** sum_r y[r,k] = 1 for each task k
5. **Task execution:** sum_t z[r, pickup_k, t] >= y[r,k]; sum_t z[r, dropoff_k, t] >= y[r,k]
6. **Node capacity:** sum_r z[r,i,t] <= cap_i for all i,t
7. **Robot task capacity:** sum_k y[r,k] <= 2 for all r

---

## Installation

```bash
pip install -r requirements.txt
```

> **Note:** Requires Python 3.10+. The solver backend is SCIP via `PySCIPOpt`, with a fallback to `GLPK_MI`.

---

## Usage

```bash
python main.py
```

Output images are saved to `/tmp/warehouse_layout.png` and `/tmp/warehouse_solution.png`.

---

## Testing

```bash
pytest tests/ -v
```

---

## Project Structure

```
warehouse-optimisation/
├── main.py                          # Demo entry point
├── requirements.txt
├── README.md
├── src/
│   ├── domain/
│   │   ├── warehouse_graph.py       # WarehouseGraph + NodeType
│   │   ├── robot.py                 # Robot dataclass
│   │   ├── task.py                  # Task dataclass
│   │   └── inventory.py             # Inventory class
│   ├── optimization/
│   │   └── route_optimizer.py       # MIQP via cvxpy (SCIP/GLPK_MI)
│   ├── simulation/
│   │   └── simulation_engine.py     # Discrete-event simulation
│   └── visualization/
│       └── visualizer.py            # matplotlib plots
└── tests/
    ├── test_warehouse_graph.py
    ├── test_route_optimizer.py
    └── test_simulation_engine.py
```
