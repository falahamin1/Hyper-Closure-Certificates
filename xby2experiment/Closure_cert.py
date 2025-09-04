import gurobipy as gp
from gurobipy import GRB
import numpy as np
from itertools import product

class MonomialTemplate:
    def __init__(self, degree, var_names=["x1", "x3"]):
        self.degree = degree
        self.var_names = var_names
        self.num_vars = len(var_names)
        self.exponents = [
            powers for powers in product(range(degree + 1), repeat=self.num_vars)
            if sum(powers) <= degree
        ]

    def evaluate(self, *inputs):
        assert len(inputs) == self.num_vars
        return [
            np.prod([x ** p for x, p in zip(inputs, powers)])
            for powers in self.exponents
        ]

    def num_terms(self):
        return len(self.exponents)

    def describe(self):
        terms = []
        for powers in self.exponents:
            term = []
            for var, p in zip(self.var_names, powers):
                if p == 0:
                    continue
                elif p == 1:
                    term.append(f"{var}")
                else:
                    term.append(f"{var}^{p}")
            if not term:
                terms.append("1")
            else:
                terms.append(" * ".join(term))
        return terms



class ClosureCertificate:
    def __init__(self, model, monomial_template, epsilon=0.001, M=1e3):
        self.model    = model
        self.template = monomial_template
        self.epsilon  = epsilon
        self.M        = M
        # Make a place to stash the Gurobi coeffs once we solve
        self.coeffs = [
            model.addVar(lb=-10, ub=10, vtype=GRB.CONTINUOUS, name=f"T_c{i}")
            for i in range(self.template.num_terms())
        ]

    def evaluate(self, x1, x3):
        """Symbolic Z-expression for T(x1,x3)."""
        monoms = self.template.evaluate(x1, x3)
        return gp.quicksum(c * m for c, m in zip(self.coeffs, monoms))

    def evaluate_numeric(self, x1, x3):
        """Float‑valued evaluation once the model is solved."""
        vals = [c.X for c in self.coeffs]
        monoms = self.template.evaluate(x1, x3)
        return sum(v*m for v,m in zip(vals, monoms))

    def add_base_constraints(self, reachable_pairs):
        """Condition 1: ∀(x1,x3), x3 ∈ f(x1) ⇒ T(x1,x3) ≥ ε."""
        for x1, x3 in reachable_pairs:
            self.model.addConstr(self.evaluate(x1, x3) >= self.epsilon)

    def add_transitivity_constraints(self, x1_samples, x3_samples, system):
        """
        Condition 2: T(f(x1),x3) ≥ 0  ⇒ T(x1,x3) ≥ 0
        implemented via Big‑M slack variables.
        """
        for x1 in x1_samples:
            for fx in system.f(x1):
                for x3 in x3_samples:
                    s = self.model.addVar(vtype=GRB.BINARY)
                    # if s=1, enforce T(fx,x3) ≥ 0
                    self.model.addConstr(self.evaluate(fx, x3) >= -self.M*(1-s))
                    # if s=0, enforce T(x1,x3) ≥ 0
                    self.model.addConstr(self.evaluate(x1, x3) >= -self.M*s)

    def set_obj_min_norm(self):
        """Minimize ∥coeffs∥² to keep the polynomial small."""
        self.model.setObjective(gp.quicksum(c*c for c in self.coeffs), GRB.MINIMIZE)

    def solve(self, **params):
        """Wrap .optimize() with any tuning params."""
        for k,v in params.items():
            self.model.setParam(k, v)
        self.model.optimize()

    def get_coeffs(self):
        """Return the numeric coefficients after solve."""
        return [c.X for c in self.coeffs]