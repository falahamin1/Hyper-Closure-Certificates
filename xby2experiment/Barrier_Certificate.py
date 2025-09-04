import gurobipy as gp
from gurobipy import GRB
import numpy as np
from typing import List, Tuple

class BarrierCertificate:
    """
    Barrier certificate B(x1,x2,x3) builder for opacity
    Conditions:
      1) For each initial secret x1 ∈ xs, ∃ x2 ∈ xns s.t. B(x1,x2,x3) ≥ ε
      2) For all (x1,x2,x3) non-opaque (|x1-x2|>δ): B(x1,x2,x3) ≤ -ε
      3) ∀ (x1,x2,x3): if B(x1,x2,x3) ≥ ε then
            ∀ x1'∈f(x1), ∃ x2'∈f(x2) s.t. B(x1',x2',x3) ≥ ε
    """
    def __init__(
        self,
        model: gp.Model,
        monomial_template,
        closure,
        valid_triples: List[Tuple[float,float,float]],
        secret_initials: List[float],
        non_secret_initials: List[float],
        delta: float = 1.0,
        epsilon: float = 0.001,
        M: float = 1e3
    ):
        self.model = model
        self.template = monomial_template
        self.closure = closure
        self.triples = valid_triples
        self.xs = set(secret_initials)
        self.xns = non_secret_initials
        self.delta = delta
        self.epsilon = epsilon
        self.M = M
        # decision variables for B
        self.coeffs = [
            model.addVar(lb=-10, ub=10, vtype=GRB.CONTINUOUS, name=f"B_c{i}")
            for i in range(self.template.num_terms())
        ]

    def evaluate(self, x1: float, x2: float, x3: float):
        """Symbolic linear expression B(x1,x2,x3)."""
        monoms = self.template.evaluate(x1, x2, x3)
        return gp.quicksum(c * m for c, m in zip(self.coeffs, monoms))

    def evaluate_numeric(self, x1: float, x2: float, x3: float) -> float:
        """Float evaluation after solve."""
        vals = [c.X for c in self.coeffs]
        monoms = self.template.evaluate(x1, x2, x3)
        return float(np.dot(vals, monoms))

    def add_condition_1(self):
        """
        Condition 1: For each initial-secret x1 ∈ xs and each x3 reachable from x1,
        there must exist at least one x2 in xns such that B(x1,x2,x3) ≥ ε.
        This version prints constraint counts as it goes.
        """
        # print(">>> add_condition_1:")
        # print(f"    self.model id: {id(self.model)}")
        # print(f"    secret initials xs = {self.xs}")
        # print(f"    total triples   = {len(self.triples)}")

        # 1) build unique (x1,x3) pairs
        unique_pairs = {
            (x1, x3)
            for (x1, x2, x3) in self.triples
            if x1 in self.xs
        }
        # print(f"    filtered unique_pairs = {unique_pairs}")

    # print constraint count before anything
        before = len(self.model.getConstrs())
        # print(f"    constraints before = {before}")

    # 2) for each (x1,x3), add the ∃ x2 constraints
        for idx, (x1, x3) in enumerate(sorted(unique_pairs), start=1):
            # print(f"  Pair #{idx}: (x1={x1}, x3={x3})")
            vs = []
            for x2 in self.xns:
                # add binary selector
                v = self.model.addVar(vtype=GRB.BINARY,
                                      name=f"cond1_bin_{x1}_{x2}_{x3}")
                Bv = self.evaluate(x1, x2, x3)

            # if v==1 ⇒ Bv≥ε
                self.model.addConstr(
                    Bv >= self.epsilon - self.M * (1 - v),
                    name=f"cond1_constr_{x1}_{x2}_{x3}"
                )
                vs.append(v)

                after_bin = len(self.model.getConstrs())
                # print(f"    added bin‑constraint for x2={x2}, total constrs = {after_bin}")

        # require at least one v=1
            self.model.addConstr(
                gp.quicksum(vs) >= 1,
                name=f"cond1_exist_{x1}_{x3}"
            )
            after_exist = len(self.model.getConstrs())
            # print(f"    added existential constraint, total constrs = {after_exist}")

    # final count
        self.model.update()
        final = len(self.model.getConstrs())
        # print(f"    constraints after cond1 = {final}")

    def add_condition_2(self):
        """Non-opacity implies B ≤ -ε."""
        for x1, x2, x3 in self.triples:
            if abs(x1 - x2) > self.delta:
                expr = self.evaluate(x1, x2, x3)
                self.model.addConstr(expr <= -self.epsilon)
        self.model.update()

    def add_condition_3(self, system):
        """
        Condition 3 (Preservation):
        if B(x1,x2,x3) ≥ ε, then for every x1' ∈ f(x1),
        there exists some x2' ∈ f(x2) such that B(x1',x2',x3) ≥ ε.
        """
        for x1, x2, x3 in self.triples:
        # --- premise slack for B_pre ≥ ε iff s_pre = 1 ---
            s_pre = self.model.addVar(vtype=GRB.BINARY,
                                  name=f"cond3_pre_slack_{x1}_{x2}_{x3}")
            B_pre = self.evaluate(x1, x2, x3)

        # Lower‑bound: s_pre=1 ⇒ B_pre ≥ ε
            self.model.addConstr(
                B_pre >= self.epsilon - self.M * (1 - s_pre),
                name=f"cond3_pre_lb_{x1}_{x2}_{x3}"
            )
        # Upper‑bound: B_pre ≥ ε ⇒ s_pre = 1
            self.model.addConstr(
                B_pre <= self.M * s_pre,
                name=f"cond3_pre_ub_{x1}_{x2}_{x3}"
            )

        # For each successor x1', enforce ∃ x2' with B_post ≥ ε
            for x1p in system.f(x1):
                v_vars = []
                for x2p in system.f(x2):
                    v = self.model.addVar(vtype=GRB.BINARY,
                                          name=f"cond3_post_slack_{x1p}_{x2p}_{x3}")
                    B_post = self.evaluate(x1p, x2p, x3)

                # Lower‑bound: v=1 ⇒ B_post ≥ ε
                    self.model.addConstr(
                        B_post >= self.epsilon - self.M * (1 - v),
                        name=f"cond3_post_lb_{x1p}_{x2p}_{x3}"
                )
                # (Optional) Upper‑bound: B_post ≥ ε ⇒ v = 1
                    self.model.addConstr(
                        B_post <= self.M * v,
                        name=f"cond3_post_ub_{x1p}_{x2p}_{x3}"
                )

                    v_vars.append(v)

            # If the premise is true (s_pre=1), at least one v must fire
                self.model.addConstr(
                    gp.quicksum(v_vars) >= s_pre,
                    name=f"cond3_exist_{x1p}_{x2}_{x3}"
            )

    # flush all adds before optimize
        self.model.update()

    def set_obj_min_norm(self):
        self.model.setObjective(gp.quicksum(c*c for c in self.coeffs), GRB.MINIMIZE)

    def solve(self, **params):
        for k, v in params.items():
            self.model.setParam(k, v)
        self.model.optimize()

    def get_coeffs(self) -> List[float]:
        return [c.X for c in self.coeffs]
