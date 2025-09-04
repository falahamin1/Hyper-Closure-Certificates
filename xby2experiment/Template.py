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
