"""The MI-MPC benchmarks, by name."""

from .obstacle_avoidance import ObstacleAvoidance
from .soft_walls import SoftWalls

BENCHMARKS = {cls.name: cls for cls in (ObstacleAvoidance, SoftWalls)}
