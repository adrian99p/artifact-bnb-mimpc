"""Decision vector layout and the shared interface of the benchmarks."""

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from mibnb.problem import MIQP


@dataclass(frozen=True, slots=True)
class Layout:
    """Decision vector z = [x_0..x_N, u_0..u_{N-1}, delta_0..delta_{N-1}, chi_0..chi_{N-1}]."""

    N: int
    nx: int
    nu: int
    nd: int
    nchi: int = 0

    @property
    def n(self) -> int:
        return (self.N + 1) * self.nx + self.N * (self.nu + self.nd + self.nchi)

    def x(self, i: int) -> np.ndarray:
        start = i * self.nx
        return np.arange(start, start + self.nx)

    def u(self, i: int) -> np.ndarray:
        start = (self.N + 1) * self.nx + i * self.nu
        return np.arange(start, start + self.nu)

    def delta(self, i: int) -> np.ndarray:
        start = (self.N + 1) * self.nx + self.N * self.nu + i * self.nd
        return np.arange(start, start + self.nd)

    def chi(self, i: int) -> np.ndarray:
        start = (self.N + 1) * self.nx + self.N * (self.nu + self.nd) + i * self.nchi
        return np.arange(start, start + self.nchi)

    @property
    def binary_idx(self) -> np.ndarray:
        return np.concatenate([self.delta(i) for i in range(self.N)])


class Benchmark(ABC):
    """Seeded MI-MPC benchmark."""

    @property
    @abstractmethod
    def layout(self) -> Layout:
        """Decision vector layout."""

    @abstractmethod
    def initial_state(self) -> np.ndarray:
        """Seeded initial state."""

    @abstractmethod
    def problem(self, x0: np.ndarray) -> MIQP:
        """MIQP from the initial state x0."""

    def instance(self) -> MIQP:
        return self.problem(self.initial_state())
