"""Warehouse visualisation utilities."""

import matplotlib
matplotlib.use("Agg")

import logging
from typing import Optional

import matplotlib.pyplot as plt
import networkx as nx

from src.domain.warehouse_graph import NodeType, WarehouseGraph
from src.simulation.simulation_engine import SimulationLog

logger = logging.getLogger(__name__)

# Colour map for node types
_NODE_COLORS: dict[NodeType, str] = {
    NodeType.STORAGE: "steelblue",
    NodeType.DOCK: "mediumseagreen",
    NodeType.INTERSECTION: "lightgray",
}


class Visualizer:
    """Provides static 2-D plots of the warehouse graph and simulation logs.

    Example:
        >>> viz = Visualizer()
        >>> viz.plot_warehouse(graph, save_path="/tmp/warehouse.png")
    """

    @staticmethod
    def plot_warehouse(
        graph: WarehouseGraph,
        save_path: Optional[str] = None,
    ) -> plt.Figure:
        """Plot the warehouse graph with colour-coded node types.

        Nodes are coloured by their :class:`~src.domain.warehouse_graph.NodeType`
        (STORAGE=blue, DOCK=green, INTERSECTION=gray).  Edge labels show
        distances.

        Args:
            graph: The warehouse graph to visualise.
            save_path: If provided, the figure is saved to this path.

        Returns:
            The :class:`matplotlib.figure.Figure` object.
        """
        fig, ax = plt.subplots(figsize=(10, 7))

        g = graph.graph
        pos = graph.get_node_positions()

        # Fall back to spring layout if positions are missing
        if not pos:
            pos = nx.spring_layout(g)

        node_colors = [
            _NODE_COLORS.get(g.nodes[n].get("node_type"), "white")
            for n in g.nodes()
        ]

        nx.draw_networkx_nodes(g, pos, node_color=node_colors, node_size=600, ax=ax)
        nx.draw_networkx_labels(g, pos, ax=ax, font_size=9)
        nx.draw_networkx_edges(
            g, pos, ax=ax, arrows=True,
            arrowstyle="-|>", arrowsize=15,
            connectionstyle="arc3,rad=0.1",
        )
        edge_labels = {
            (u, v): f"{d.get('distance', ''):.1f}"
            for u, v, d in g.edges(data=True)
        }
        nx.draw_networkx_edge_labels(g, pos, edge_labels=edge_labels, ax=ax, font_size=7)

        # Legend
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor=col, label=nt.value.capitalize())
            for nt, col in _NODE_COLORS.items()
        ]
        ax.legend(handles=legend_elements, loc="upper left")
        ax.set_title("Warehouse Graph")
        ax.axis("off")

        if save_path:
            fig.savefig(save_path, bbox_inches="tight", dpi=150)
            logger.info("Warehouse plot saved to %s", save_path)

        return fig

    @staticmethod
    def plot_solution(
        graph: WarehouseGraph,
        sim_log: SimulationLog,
        save_path: Optional[str] = None,
    ) -> plt.Figure:
        """Plot robot positions at multiple simulation time steps.

        Up to 6 equally-spaced frames are shown as subplots.  Robot
        positions are highlighted as red stars.

        Args:
            graph: The warehouse graph.
            sim_log: The simulation log produced by
                :class:`~src.simulation.simulation_engine.SimulationEngine`.
            save_path: If provided, the figure is saved to this path.

        Returns:
            The :class:`matplotlib.figure.Figure` object.
        """
        timesteps = sim_log.timesteps
        total = len(timesteps)
        n_frames = min(6, total)
        indices = [int(i * (total - 1) / max(n_frames - 1, 1)) for i in range(n_frames)]

        fig, axes = plt.subplots(1, n_frames, figsize=(4 * n_frames, 5))
        if n_frames == 1:
            axes = [axes]

        g = graph.graph
        pos = graph.get_node_positions()
        if not pos:
            pos = nx.spring_layout(g)

        node_colors = [
            _NODE_COLORS.get(g.nodes[n].get("node_type"), "white")
            for n in g.nodes()
        ]
        node_list = list(g.nodes())

        for ax, idx in zip(axes, indices):
            step = timesteps[idx]
            nx.draw_networkx_nodes(g, pos, node_color=node_colors, node_size=400, ax=ax)
            nx.draw_networkx_labels(g, pos, ax=ax, font_size=7)
            nx.draw_networkx_edges(g, pos, ax=ax, arrows=True, arrowsize=10,
                                   connectionstyle="arc3,rad=0.1")

            # Highlight robot positions
            for robot_id, node in step.robot_positions.items():
                if node in pos:
                    ax.scatter(*pos[node], s=300, marker="*", color="red", zorder=5)
                    ax.annotate(robot_id, pos[node], textcoords="offset points",
                                xytext=(0, 12), ha="center", fontsize=7, color="red")

            ax.set_title(f"t = {step.time}")
            ax.axis("off")

        fig.suptitle("Simulation: Robot Positions Over Time", fontsize=12)
        plt.tight_layout()

        if save_path:
            fig.savefig(save_path, bbox_inches="tight", dpi=150)
            logger.info("Solution plot saved to %s", save_path)

        return fig
