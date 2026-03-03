"""Inventory domain model."""

import logging

logger = logging.getLogger(__name__)


class Inventory:
    """Tracks stock levels at warehouse storage nodes.

    Example:
        >>> inv = Inventory()
        >>> inv.add_stock("shelf_A", 10)
        >>> inv.get_stock("shelf_A")
        10
        >>> inv.remove_stock("shelf_A", 3)
        >>> inv.get_stock("shelf_A")
        7
    """

    def __init__(self) -> None:
        """Initialise an empty inventory."""
        self._stock: dict[str | int, int] = {}

    def add_stock(self, node: str | int, qty: int) -> None:
        """Increase stock at *node* by *qty* units.

        Args:
            node: Storage node identifier.
            qty: Number of units to add (must be non-negative).
        """
        self._stock[node] = self._stock.get(node, 0) + qty
        logger.debug("Added %d units to node %s (total=%d)", qty, node, self._stock[node])

    def remove_stock(self, node: str | int, qty: int) -> None:
        """Decrease stock at *node* by *qty* units.

        Args:
            node: Storage node identifier.
            qty: Number of units to remove.

        Raises:
            ValueError: If *qty* exceeds the available stock at *node*.
        """
        available = self._stock.get(node, 0)
        if qty > available:
            raise ValueError(
                f"Cannot remove {qty} units from node {node!r}: only {available} available."
            )
        self._stock[node] = available - qty
        logger.debug(
            "Removed %d units from node %s (remaining=%d)", qty, node, self._stock[node]
        )

    def get_stock(self, node: str | int) -> int:
        """Return current stock level at *node*.

        Args:
            node: Storage node identifier.

        Returns:
            Number of units currently stored at *node* (0 if unknown).
        """
        return self._stock.get(node, 0)

    def get_all_stock(self) -> dict:
        """Return a snapshot of all stock levels.

        Returns:
            Dict mapping node_id to current unit count.
        """
        return dict(self._stock)
