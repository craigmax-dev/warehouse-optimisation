"""Robot domain model."""

from dataclasses import dataclass, field


@dataclass
class Robot:
    """Represents a warehouse robot.

    Attributes:
        id: Unique string identifier for the robot.
        start_node: The node identifier where the robot begins.
        capacity: Maximum number of tasks the robot can carry at once.
            Defaults to 1.
        velocity: Movement speed in distance-units per time-step.
            Defaults to 1.0.

    Example:
        >>> r = Robot(id="R0", start_node="dock_1")
        >>> r.capacity
        1
    """

    id: str
    start_node: str | int
    capacity: int = field(default=1)
    velocity: float = field(default=1.0)
