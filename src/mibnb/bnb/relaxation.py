"""Node QP solvers of the branch-and-bound: Gurobi QP and DQP, on the original or the reduced node QP (21)."""

import ctypes
import glob
import os
from abc import ABC, abstractmethod
from functools import cache
from math import inf
from time import perf_counter

import gurobipy as gp
import numpy as np
from gurobipy import GRB

from mibnb.bnb.node import FREE, Node
from mibnb.components.reduction import Reduction
from mibnb.gurobi import gurobi_model, status_from_gurobi
from mibnb.problem import MIQP, SolveStatus
from mibnb.qp.dqp import DQP

PARAMS = {"Method": 1, "Presolve": 0, "Threads": 1, "FeasibilityTol": 1e-9, "OptimalityTol": 1e-9}   # Dual simplex
WARM_ITER = 300     # DQP: a warm-started node that needs more iterations is solved again from an empty working set

VP, INT = ctypes.c_void_p, ctypes.c_int
Basis = tuple[np.ndarray, np.ndarray, int, int]


@cache
def _lib() -> ctypes.CDLL:
    """Gurobi's C library, from the gurobipy package."""
    folder = os.path.dirname(gp.__file__)
    path = next(p for pattern in ("gurobi*.dll", "libgurobi*.so*", "libgurobi*.dylib")
                for p in glob.glob(os.path.join(folder, pattern)))
    lib = ctypes.CDLL(path)
    lib.GRBgetintattrarray.argtypes = [VP, ctypes.c_char_p, INT, INT, VP]
    lib.GRBsetintattrarray.argtypes = [VP, ctypes.c_char_p, INT, INT, VP]
    lib.GRBgetdblattrarray.argtypes = [VP, ctypes.c_char_p, INT, INT, VP]
    lib.GRBsetdblattrlist.argtypes = [VP, ctypes.c_char_p, INT, VP, VP]
    lib.GRBgetintattr.argtypes = [VP, ctypes.c_char_p, VP]
    lib.GRBgetdblattr.argtypes = [VP, ctypes.c_char_p, VP]
    lib.GRBoptimize.argtypes = [VP]
    lib.GRBgetenv.argtypes = [VP]
    lib.GRBgetenv.restype = VP
    lib.GRBsetdblparam.argtypes = [VP, ctypes.c_char_p, ctypes.c_double]
    lib.GRBgeterrormsg.argtypes = [VP]
    lib.GRBgeterrormsg.restype = ctypes.c_char_p

    get_pointer = ctypes.pythonapi.PyCapsule_GetPointer
    get_pointer.restype = VP
    get_pointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
    return lib


class CModel:
    """Gurobi's C API on a gurobipy model, without gurobipy's overhead per node QP."""

    def __init__(self, model: gp.Model):
        self.lib = _lib()
        self.ptr = VP(ctypes.pythonapi.PyCapsule_GetPointer(model._cmodel, None))
        self.env = VP(self.lib.GRBgetenv(self.ptr))
        self.n_vars = model.NumVars
        self.n_constrs = model.NumConstrs

        # Buffers and their addresses, read once
        self.bound_idx = np.empty(self.n_vars, np.int32)
        self.bound_lb = np.empty(self.n_vars)
        self.bound_ub = np.empty(self.n_vars)
        self._x = np.empty(self.n_vars)
        self._int = ctypes.c_int()
        self._dbl = ctypes.c_double()
        self._idx_ref = self.bound_idx.ctypes.data
        self._lb_ref = self.bound_lb.ctypes.data
        self._ub_ref = self.bound_ub.ctypes.data
        self._x_ref = self._x.ctypes.data
        self._int_ref = ctypes.addressof(self._int)
        self._dbl_ref = ctypes.addressof(self._dbl)

    def _check(self, rc: int) -> None:
        if rc:
            raise gp.GurobiError(rc, self.lib.GRBgeterrormsg(self.env).decode())

    def set_bounds(self, k: int) -> None:
        """Apply the first k entries of bound_idx, bound_lb and bound_ub."""
        self._check(self.lib.GRBsetdblattrlist(self.ptr, b"LB", k, self._idx_ref, self._lb_ref))
        self._check(self.lib.GRBsetdblattrlist(self.ptr, b"UB", k, self._idx_ref, self._ub_ref))

    def set_rhs(self, idx: np.ndarray, values: np.ndarray) -> None:
        """Set the right-hand sides of the constraints idx (int32) to values."""
        self._check(self.lib.GRBsetdblattrlist(self.ptr, b"RHS", idx.size, idx.ctypes.data, values.ctypes.data))

    def get_basis(self) -> Basis:
        """Basis arrays with their addresses; keep the tuple alive while the addresses are used."""
        vbasis = np.empty(self.n_vars, np.int32)
        cbasis = np.empty(self.n_constrs, np.int32)
        v_ref, c_ref = vbasis.ctypes.data, cbasis.ctypes.data
        self._check(self.lib.GRBgetintattrarray(self.ptr, b"VBasis", 0, self.n_vars, v_ref))
        self._check(self.lib.GRBgetintattrarray(self.ptr, b"CBasis", 0, self.n_constrs, c_ref))
        return vbasis, cbasis, v_ref, c_ref

    def set_basis(self, basis: Basis) -> None:
        _, _, v_ref, c_ref = basis
        self._check(self.lib.GRBsetintattrarray(self.ptr, b"VBasis", 0, self.n_vars, v_ref))
        self._check(self.lib.GRBsetintattrarray(self.ptr, b"CBasis", 0, self.n_constrs, c_ref))

    def set_param(self, name: bytes, value: float) -> None:
        self._check(self.lib.GRBsetdblparam(self.env, name, value))

    def optimize(self) -> None:
        self._check(self.lib.GRBoptimize(self.ptr))

    def status(self) -> int:
        self._check(self.lib.GRBgetintattr(self.ptr, b"Status", self._int_ref))
        return self._int.value

    def obj_val(self) -> float:
        self._check(self.lib.GRBgetdblattr(self.ptr, b"ObjVal", self._dbl_ref))
        return self._dbl.value

    def iter_count(self) -> int:
        self._check(self.lib.GRBgetdblattr(self.ptr, b"IterCount", self._dbl_ref))
        return int(self._dbl.value)

    def get_x(self) -> np.ndarray:
        """X into the preallocated buffer, then copied: faster than a new array."""
        self._check(self.lib.GRBgetdblattrarray(self.ptr, b"X", 0, self.n_vars, self._x_ref))
        return self._x.copy()


class NodeQP(ABC):
    def __init__(self, miqp: MIQP):
        self.miqp = miqp
        self.binary_idx = miqp.binary_idx.astype(np.int32)
        self.reduction: Reduction | None = None
        self.n_solves, self.n_iterations, self.time = 0, 0, 0.0

    def bounds(self, node: Node) -> tuple[np.ndarray, np.ndarray]:
        """Bounds of the MIQP with the node's fixings, which include the binaries fixed by propagation."""
        lb, ub = self.miqp.lb.astype(float), self.miqp.ub.astype(float)
        fixed = node.fixed != FREE
        lb[self.binary_idx[fixed]] = ub[self.binary_idx[fixed]] = node.fixed[fixed]
        return lb, ub

    @property
    def unfitted(self) -> int:
        """Groups without a fit to the reduced solution, over all solves."""
        return 0 if self.reduction is None else self.reduction.n_unfitted

    @abstractmethod
    def solve(self, node: Node) -> tuple[SolveStatus, float, np.ndarray | None]:
        """Status, objective and solution; inf and None unless optimal."""

    @abstractmethod
    def set_cutoff(self, value: float) -> None:
        """Node QPs above value may stop early."""

    @abstractmethod
    def get_warm_start(self) -> object | None:
        """Warm start from the last solve, for the children."""


class GurobiQP(NodeQP):
    """Gurobi's dual simplex on the node QP, or on the reduced node QP with the removed binaries fitted after."""

    def __init__(self, miqp: MIQP, reduced: bool = False):
        super().__init__(miqp)
        self.reduction = Reduction(miqp) if reduced else None
        qp = self.reduction.reduced if reduced else miqp
        self.model, _ = gurobi_model(qp, PARAMS)
        self.c = CModel(self.model)
        self.last_warm_start: Basis | None = None
        self.lb, self.ub = qp.lb.astype(float), qp.ub.astype(float)
        self.rhs_idx = np.arange(qp.A.shape[0], qp.A.shape[0] + qp.h.size, dtype=np.int32)
        self.rhs = qp.h.astype(float)

    def solve(self, node: Node) -> tuple[SolveStatus, float, np.ndarray | None]:
        start = perf_counter()
        c, reduction = self.c, self.reduction

        # Right-hand sides and bounds of the node; only those that changed are written
        lb, ub = self.bounds(node)
        if reduction is not None:
            arrays = reduction.node_arrays(lb, ub)
            if arrays is None:                          # Infeasible by the bounds of the removed binaries alone
                self.n_solves += 1
                self.time += perf_counter() - start
                return SolveStatus.INFEASIBLE, inf, None
            h_v, lb, ub = arrays
            changed = np.flatnonzero(h_v != self.rhs)
            if changed.size:
                self.rhs[changed] = h_v[changed]
                c.set_rhs(np.ascontiguousarray(self.rhs_idx[changed]), np.ascontiguousarray(self.rhs[changed]))
        changed = np.flatnonzero((lb != self.lb) | (ub != self.ub))
        if changed.size:
            k = changed.size
            c.bound_idx[:k] = changed
            c.bound_lb[:k], c.bound_ub[:k] = lb[changed], ub[changed]
            c.set_bounds(k)
            self.lb[changed], self.ub[changed] = lb[changed], ub[changed]

        # Warm start from the parent's basis, unless the model still holds it
        if node.warm_start is not None and node.warm_start is not self.last_warm_start:
            c.set_basis(node.warm_start)

        # Solve, again from scratch after a numerical failure
        c.optimize()
        if c.status() == GRB.NUMERIC:
            self.model.reset()
            c.optimize()
        self.last_warm_start = None

        status = status_from_gurobi(c.status())
        objective, z = inf, None
        if status is SolveStatus.OPTIMAL:
            objective, z = c.obj_val(), c.get_x()
            if reduction is not None:
                z = reduction.fit(z)
        self.n_solves += 1
        self.n_iterations += c.iter_count()
        self.time += perf_counter() - start
        return status, objective, z

    def get_warm_start(self) -> Basis | None:
        self.last_warm_start = self.c.get_basis()
        return self.last_warm_start

    def set_cutoff(self, value: float) -> None:
        self.c.set_param(b"Cutoff", min(value, GRB.INFINITY))


class DQPQP(NodeQP):
    """DQP on the node QP, or on the reduced node QP with the removed binaries fitted after; a node changes only the
    right-hand side [h; ub; -lb], and starts from the parent's solution and working set."""

    def __init__(self, miqp: MIQP, reduced: bool = False):
        super().__init__(miqp)
        self.reduction = Reduction(miqp) if reduced else None
        self.solver = DQP(self.reduction.reduced if reduced else miqp)
        self.m_G = self.solver.h.size - 2 * self.solver.n
        self.cutoff = inf
        self.last: tuple[np.ndarray, np.ndarray] | None = None

    def solve(self, node: Node) -> tuple[SolveStatus, float, np.ndarray | None]:
        start = perf_counter()
        solver, reduction = self.solver, self.reduction

        # Right-hand side of the node
        lb, ub = self.bounds(node)
        if reduction is not None:
            arrays = reduction.node_arrays(lb, ub)
            if arrays is None:                          # Infeasible by the bounds of the removed binaries alone
                self.n_solves += 1
                self.time += perf_counter() - start
                return SolveStatus.INFEASIBLE, inf, None
            solver.h[:self.m_G], lb, ub = arrays
        solver.h[self.m_G:self.m_G + solver.n] = ub
        solver.h[self.m_G + solver.n:] = -lb

        # From the parent's solution and working set, from scratch if an iteration limit is reached
        z0, W0 = node.warm_start if node.warm_start is not None else (None, None)
        iterations = solver.n_kkt
        status, z, objective = solver.solve(z0, W0, max_iter=WARM_ITER, cutoff=self.cutoff)
        if status in (SolveStatus.MAX_ITER, SolveStatus.MAX_PROX_ITER):
            status, z, objective = solver.solve(cutoff=self.cutoff)

        if status is SolveStatus.OPTIMAL and objective > self.cutoff:
            status = SolveStatus.CUTOFF
        if status is SolveStatus.OPTIMAL:
            self.last = (z, solver.W)
            if reduction is not None:
                z = reduction.fit(z)
        else:
            objective, z = inf, None
        self.n_solves += 1
        self.n_iterations += solver.n_kkt - iterations
        self.time += perf_counter() - start
        return status, objective, z

    def get_warm_start(self) -> tuple[np.ndarray, np.ndarray] | None:
        return self.last

    def set_cutoff(self, value: float) -> None:
        self.cutoff = value


QP_BACKEND = {
    "Gurobi": GurobiQP,
    "GurobiR": lambda miqp: GurobiQP(miqp, reduced=True),
    "DQP": DQPQP,
    "DQPR": lambda miqp: DQPQP(miqp, reduced=True),
}
