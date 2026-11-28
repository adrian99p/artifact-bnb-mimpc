"""Node selection strategies (Section 2.4)."""

from abc import ABC, abstractmethod
from heapq import heappop, heappush
from itertools import count
from math import inf

from mibnb.bnb.node import Node

RHO = 0.25  # Plunging ends when (bound - L) > RHO * (prune_at - L)


class Selection(ABC):
    @abstractmethod
    def push(self, children: list[Node]) -> None:
        """Add children, the preferred first."""

    @abstractmethod
    def pop(self) -> Node:
        """Remove and return the next node."""

    @abstractmethod
    def lower_bound(self) -> float:
        """Smallest bound of an open node, or inf if none."""

    def set_incumbent(self, prune_at: float) -> None:
        """Called at each new incumbent."""


class BestFirst(Selection):
    """Smallest bound first, ties in the order of creation."""

    def __init__(self):
        self.heap: list[tuple[float, int, Node]] = []
        self.counter = count()

    def push(self, children: list[Node]) -> None:
        for node in children:
            heappush(self.heap, (node.bound, next(self.counter), node))

    def pop(self) -> Node:
        return heappop(self.heap)[2]

    def lower_bound(self) -> float:
        return self.heap[0][0] if self.heap else inf


class DepthFirst(Selection):
    """The preferred child first, then backtrack."""

    def __init__(self):
        self.stack: list[Node] = []
        self.bounds: list[float] = []       # Running minimum of the bounds on the stack

    def push(self, children: list[Node]) -> None:
        for node in reversed(children):
            self.stack.append(node)
            self.bounds.append(min(node.bound, self.bounds[-1]) if self.bounds else node.bound)

    def pop(self) -> Node:
        self.bounds.pop()
        return self.stack.pop()

    def lower_bound(self) -> float:
        return self.bounds[-1] if self.bounds else inf


class DepthThenBest(Selection):
    """Depth first until the first incumbent, then best first."""

    def __init__(self):
        self.active: DepthFirst | BestFirst = DepthFirst()

    def push(self, children: list[Node]) -> None:
        self.active.push(children)

    def pop(self) -> Node:
        return self.active.pop()

    def lower_bound(self) -> float:
        return self.active.lower_bound()

    def set_incumbent(self, prune_at: float) -> None:
        if isinstance(self.active, DepthFirst):
            best = BestFirst()
            best.push(list(reversed(self.active.stack)))
            self.active = best


class Plunging(BestFirst):
    """A child, then a sibling, otherwise the best open node."""

    def __init__(self):
        super().__init__()
        self.prune_at = inf
        self.children: list[Node] = []
        self.siblings: list[Node] = []

    def push(self, children: list[Node]) -> None:
        self.children.extend(children)

    def pop(self) -> Node:
        lower = self.lower_bound()

        if self.children:
            super().push(self.siblings)
            self.siblings, self.children = self.children, []

        if not self.siblings:
            return super().pop()

        node = self.siblings.pop(0)

        if self.heap and node.bound - lower > RHO * (self.prune_at - lower):
            super().push([node, *self.siblings])
            self.siblings = []
            return super().pop()

        return node

    def lower_bound(self) -> float:
        return min(
            super().lower_bound(),
            min((node.bound for node in self.children), default=inf),
            min((node.bound for node in self.siblings), default=inf),
        )

    def set_incumbent(self, prune_at: float) -> None:
        self.prune_at = prune_at


SELECTION: dict[str, type[Selection]] = {
    "BFS": BestFirst,
    "DFS": DepthFirst,
    "DTB": DepthThenBest,
    "PLG": Plunging,
}
