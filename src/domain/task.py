"""Task domain model."""

from dataclasses import dataclass, field


@dataclass
class Task:
    """Represents a pick-and-place task in the warehouse.

    Attributes:
        id: Unique string identifier for the task.
        pickup_node: The node identifier where the item is picked up.
        dropoff_node: The node identifier where the item is delivered.
        priority: Scheduling priority (higher value = higher priority).
            Defaults to 1.

    Example:
        >>> t = Task(id="T0", pickup_node="shelf_A", dropoff_node="dock_1")
        >>> t.priority
        1
    """

    id: str
    pickup_node: str | int
    dropoff_node: str | int
    priority: int = field(default=1)
