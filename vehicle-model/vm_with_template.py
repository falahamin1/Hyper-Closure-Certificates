import numpy as np
import random
import gurobipy as gp
from gurobipy import GRB
from itertools import product
from typing import List, Tuple
import time
import matplotlib.pyplot as plt
import numpy as np
import random
from tqdm import tqdm

# === Vehicle System Dynamics ===
class VehicleDynamicalSystem:
    """
    Discrete‐time vehicle model with non‐deterministic acceleration.
    State: (s,v,w)
      - s ∈ [0,8]
      - v ∈ [0,0.6]
      - w ∈ {-0.04,-0.02,0,0.02,0.04}
    Dynamics:
      s' = s + v + 0.5*w
      v' = v + w
      w' ∈ {-0.04,...,0.04}
    """
    def __init__(self, delta_s= 0.01, delta_v=0.01, max_depth=5):
        self.delta_s = delta_s
        self.delta_v = delta_v
        self.w_values = [-0.04, -0.02, 0.0, 0.02, 0.04]
        self.max_depth = max_depth
        # initial sets
        self.secret_initial_min_v = 0.0
        self.secret_initial_max_v = 0.6
        self.secret_initial_min_s = 0.0
        self.secret_initial_max_s = 1.0
        self.nsecret_initial_min_v = 0.0
        self.nsecret_initial_max_v = 0.6
        self.nsecret_initial_min_s = 1.0
        self.nsecret_initial_max_s = 8.0
        self.initial_min_s = 0.0
        self.initial_max_s = 8.0
        self.initial_min_v = 0.0
        self.initial_max_v = 0.6


    def next_states(self, state, w=None):
        next_states = []
        for w in self.w_values:
            v = state[0]
            # s_n = s + v + 0.5 * w
            v_n = v + w
            if v_n < 0:
                v_n = 0.0
            if v_n > 0.6:
                v_n = 0.6
            next_state = (v_n,)
            next_states.append(next_state)
        # print(f"Next states for {state}: {next_states}")
        return next_states
    def get_next_state(self, x1, w):
        v1 = x1[0] 
        # s1p = s1 + v1 + 0.5 * w
        v1p = v1 + w
        # s1p = min(max(s1p, 0.0), 8.0)
        v1p = min(max(v1p, 0.0), 0.6)
        return (v1p,)


    def sample_secret_path(self, max_steps=None, x1 = None):
        if max_steps is None:
            max_steps = self.max_depth
        if x1 is None:
            # s1 = random.uniform(self.secret_initial_min_s, self.secret_initial_max_s)
            v1 = random.uniform(self.secret_initial_min_v, self.secret_initial_max_v)
            cur = (v1,)
        else:
            cur = x1
        
        path = [cur]
        for _ in range(max_steps):
            nxts = self.next_states(cur)
            if not nxts:
                break
            cur = random.choice(nxts)
            path.append(cur)
        return path

    def get_candidate_non_secret(self, x1: Tuple[float,float,float], vel_thresh=0.15): #match v2 to v1 
        v1 = x1[0]
        v2 = v1
        x2 = (v2,)
        return [x2]
        
    def get_random_x2(self, x1: Tuple[float,float,float], vel_thresh=0.15):
        v = random.uniform(self.initial_min_v, self.initial_max_v)
        return (v,)
    
    def sample_initial_pairs(self, n_pairs: int, max_steps = 5):
        pairs = []
        for _ in range(n_pairs):
            # s1 = random.uniform(self.secret_initial_min_s, self.secret_initial_max_s)
            v1 = random.uniform(self.secret_initial_min_v, self.secret_initial_max_v)
            x1 = (v1)
            path = self.sample_secret_path(max_steps, x1=x1)
            x3 = path[-1]
            pairs.append((x1, x3))
        return pairs
# === Sampling Helpers ===
def sample_closure_pairs(sys: VehicleDynamicalSystem, n_pairs: int, max_steps=None) -> List[Tuple[Tuple,float]]:
    pairs = []
    for _ in range(n_pairs):
        path = sys.sample_secret_path(max_steps)
        L = len(path)
        if L < 3:
            continue
        # pick random i<j
        i = random.randrange(0, L-1)
        j = random.randrange(i+1, L)
        pairs.append((path[i], path[j]))
    return pairs


# === Polynomial Template ===
class MonomialTemplate:
    def __init__(self, degree: int, var_names: List[str]):
        self.degree = degree
        self.var_names = var_names
        self.num_vars = len(var_names)
        self.exponents = [
            exps for exps in product(range(degree+1), repeat=self.num_vars)
            if sum(exps) <= degree
        ]

    def evaluate(self, *xs: float) -> List[float]:
        # print(f"Evaluating polynomial with {len(xs)} variables.")
        assert len(xs) == self.num_vars
        return [np.prod([x**p for x,p in zip(xs, exps)]) for exps in self.exponents]

    def num_terms(self) -> int:
        return len(self.exponents)

    def describe(self) -> List[str]:
        names = []
        for exps in self.exponents:
            term = []
            for v,p in zip(self.var_names, exps):
                if p==0: continue
                term.append(v if p==1 else f"{v}^{p}")
            names.append("1" if not term else "*".join(term))
        return names
    
class MonomialTemplate1:
    def __init__(self, custom_terms: List[str]):
        self.var_names = ["v1", "v2"]  # assumed variables
        self.exponents = []

        # Mapping from term name to exponents
        mapping = {
            "v1^2": (2, 0),
            "v2^2": (0, 2),
            "v1*v2": (1, 1),
            "1": (0, 0),
        }

        for term in custom_terms:
            if term in mapping:
                self.exponents.append(mapping[term])
            else:
                raise ValueError(f"Unsupported term: {term}")

        self.num_vars = 2  # v1, v2

    def evaluate(self, *xs: float) -> List[float]:
        # print(f"Evaluating polynomial with {len(xs)} variables.")
        # print(f" Number of variables: {self.num_vars}")
        assert len(xs) >= self.num_vars
        relevant = xs[:self.num_vars]
        return [np.prod([x**p for x, p in zip(relevant, exps)]) for exps in self.exponents]

    def num_terms(self) -> int:
        return len(self.exponents)

    def describe(self) -> List[str]:
        names = []
        for exps in self.exponents:
            term = []
            for v, p in zip(self.var_names, exps):
                if p == 0: continue
                term.append(v if p == 1 else f"{v}^{p}")
            names.append("1" if not term else "*".join(term))
        return names

# === Closure Certificate ===
class ClosureCertificate:
    def __init__(self, model: gp.Model, templ: MonomialTemplate,
                 epsilon=0.001, M=1e3):
        self.model = model
        self.templ  = templ
        self.epsilon = epsilon
        self.M       = M
        self.coeffs = [
            model.addVar(lb=-GRB.INFINITY, ub=GRB.INFINITY,
                         vtype=GRB.CONTINUOUS, name=f"T_c{i}")
            for i in range(templ.num_terms())
        ]

    def evaluate(self, *xs: float) -> gp.LinExpr:
        mon = self.templ.evaluate(*xs)
        return gp.quicksum(c*m for c,m in zip(self.coeffs, mon))

    def evaluate_numeric(self, *xs: float) -> float:
        vals = [c.X for c in self.coeffs]
        mon  = self.templ.evaluate(*xs)
        return sum(v*m for v,m in zip(vals, mon))

    def add_base_constraints(self, pairs: List[Tuple]):
        for x1,x3 in pairs:
            self.model.addConstr(
                self.evaluate(*(x1 + x3)) >= self.epsilon
            )

    def add_transitivity_constraints(self, x1_samps: List, x3_samps: List,
                                      sys: VehicleDynamicalSystem):
        for x1 in x1_samps:
            for nxt in sys.next_states(x1):
                for x3 in x3_samps:
                    s = self.model.addVar(vtype=GRB.BINARY)
                    self.model.addConstr(
                        self.evaluate(*(nxt + x3)) >= -self.M*(1-s)
                    )
                    self.model.addConstr(
                        self.evaluate(*(x1 + x3))   >= -self.M*s
                    )

    def set_obj_min_norm(self):
        self.model.setObjective(
            gp.quicksum(c*c for c in self.coeffs), GRB.MINIMIZE
        )

    def solve(self, **params):
        for k,v in params.items(): self.model.setParam(k,v)
        self.model.optimize()

    def get_coeffs(self) -> List[float]:
        return [c.X for c in self.coeffs]
    
    def dispose_model(self):
        self.model.dispose()

# === Barrier Certificate ===
class BarrierCertificate:
    """
    Barrier certificate B(x1,x2,x3) builder for opacity
    Conditions:
      1) For each (x1,x3) with T(x1,x3) ≥ 0 and x1 in secret_initials: ∃ x2 in non_secret_initials s.t. B(x1,x2,x3) ≥ ε.
      2) For each triple, if |v1-v2|>δ: B(x1,x2,x3) ≤ -ε.
      3) Preservation: if B ≥ ε, then ∀ successors x1' with closure-positive, ∃ x2' such that B ≥ ε.
    """
    def __init__(
        self,
        model: gp.Model,
        templ: MonomialTemplate,
        closure: ClosureCertificate,
        triples: List[Tuple[Tuple,float]],
        delta: float=0.15,
        epsilon: float=0.001,
        M: float=1e3
    ):
        self.model = model
        self.templ = templ
        self.closure = closure
        self.triples = triples
        self.delta = delta
        self.epsilon = epsilon
        self.M = M
        # decision variables for B
        self.coeffs = [
            model.addVar(lb=-GRB.INFINITY, ub=GRB.INFINITY,
                         vtype=GRB.CONTINUOUS, name=f"B_c{i}")
            for i in range(templ.num_terms())
        ]

    def evaluate(self, *args: float) -> gp.LinExpr:
        mon = self.templ.evaluate(*args)
        return gp.quicksum(c*m for c,m in zip(self.coeffs, mon))

    def evaluate_numeric(self, *args: float) -> float:
        vals = [c.X for c in self.coeffs]
        mon  = self.templ.evaluate(*args)
        return float(np.dot(vals, mon))


    def add_condition_1(self, system: VehicleDynamicalSystem, npairs= 10000):
        """
    Condition 1: For each (x1,x3) in self.triples with closure-positive,
    ∃ x2 = (s2, v1, w1) where s2 is from non-secret set, such that B(x1,x2,x3) ≥ ε.
        """
        unique_pairs = system.sample_initial_pairs(
            n_pairs=npairs, max_steps=5
        )
        # unique_pairs = {
        #     (x1, x3) for (x1, _, x3) in self.triples
        #     if x1 in self.xs and self.closure.evaluate_numeric(*(x1 + x3)) >= 0
        # }
        print(f"Unique pairs for condition 1: {len(unique_pairs)}")
        sys = system
        for x1, x3 in unique_pairs:
            v1 = x1[1]
            x2_rand = sys.get_random_x2(x1)
            s2, v2 = x2_rand
            x2 = (s2, v1)  # construct x2 with same v1 and w1
            Bv = self.evaluate(*(x1 + x2 + x3))
            self.model.addConstr(Bv >= self.epsilon)
        self.model.update()
   

    def add_condition_2(self, system: VehicleDynamicalSystem, npairs=10000):
        """
        Condition 2: For non-opaque triples (|v1-v2|>δ), B ≤ -ε.
        """
        i = 0
        if len(self.triples) > npairs:
            triples = random.sample(self.triples, npairs)
        for x1,x2,x3 in triples:
            flag = 0
            while flag == 0:
                x2 = system.get_random_x2(x1)
                if abs(x1[1] - x2[1]) > self.delta:
                    self.model.addConstr(
                    self.evaluate(*(x1 + x2 + x3)) <= -self.epsilon
                )
                    i += 1
                    flag = 1
        print(f"Sampled {i} pairs for condition 2.")
        self.model.update()
    
    def add_condition_3(self, system: VehicleDynamicalSystem, npairs =10000, max_triples=5000):
        """
    Condition 3 (Simplified): If B(x1,x2,x3) ≥ ε, then for each x1′ ∈ f(x1),
    define x2′ deterministically (same acceleration) ⇒ B(x1′,x2′,x3) ≥ ε.
    Only enforced when T(x1′,x3) ≥ 0 (closure-positive).
        """
        i = 0    
        if len(self.triples) > max_triples:
            self.triples = random.sample(self.triples, max_triples)
        for x1, x2, x3 in self.triples:
        # Binary slack: if spre == 1, then B(x1,x2,x3) ≥ ε must hold
            spre = self.model.addVar(vtype=GRB.BINARY,
                                 name=f"cond3_pre_{x1}_{x2}_{x3}")
            Bpre = self.evaluate(*(x1 + x2 + x3))
            self.model.addConstr(
                Bpre >= self.epsilon - self.M * (1 - spre),
                name=f"cond3_enforce_pre_{x1}_{x2}_{x3}"
            )
            self.model.addConstr(Bpre <= self.M * spre)

        # Now for each successor x1′, enforce implication
            for x1p in system.next_states(x1):

            # Build corresponding x2′ with same acceleration as w1′
                s1p, v1p = x1p
                w2 = v1p - x1[1]
                s2,  v2 = x2
                s2p, v2p = system.get_next_state((s2, v2), w=w2)
                x2p = (s2p, v2p)

                Bpost = self.evaluate(*(x1p + x2p + x3))
                i += 1
                self.model.addConstr(
                    Bpost >= self.epsilon - self.M * (1 - spre),
                    name=f"cond3_enforce_post_{x1p}_{x2p}_{x3}"
                )
        print(f"Added {i} constraints for condition 3.")
        self.model.update()

    def add_easy_conditions(self, system: VehicleDynamicalSystem):
        """
    Add easy conditions for barrier certificate:
    For (x1,x2,x3): if v1 == v2 ⇒ B ≥ ε,
    if |v1 − v2| > δ ⇒ B ≤ −ε
        """
        i =0 
        j = 0
        for x1, x2, x3 in self.triples:
            v1 = x1[0]
            v2 = x2[0]

        # Get monomial descriptions once
            terms = self.templ.describe()

            if abs(v1 - v2) < 1e-5:
                while abs(v1 - v2) < 1e-5:
                    expr = self.evaluate(*(x1 + x2 + x3))
                    mon_vals = self.templ.evaluate(*(x1 + x2 + x3))
                    symbolic_expr = " + ".join(
                    [f"{round(m, 4)}·{t}" for m, t in zip(mon_vals, terms)]
                )
                    # print(f"\n[Condition: B ≥ ε] for x1={x1}, x2={x2}, x3={x3}")
                    # print("→ Monomial expansion:", symbolic_expr)
                    self.model.addConstr(expr >= self.epsilon)
                    i += 1

                    v2 = system.get_random_x2(x1)[0]
                    x2 = (v2,)  # update x2 with new v2
                    if abs(v1 - v2) > self.delta + 1e-5:
                        expr = self.evaluate(*(x1 + x2 + x3))
                        mon_vals = self.templ.evaluate(*(x1 + x2 + x3))
                        symbolic_expr = " + ".join(
                        [f"{round(m, 4)}·{t}" for m, t in zip(mon_vals, terms)]
                    )
                        # print(f"\n[Condition: B ≤ −ε] for x1={x1}, x2={x2}, x3={x3}")
                        # print("→ Monomial expansion:", symbolic_expr)
                        self.model.addConstr(expr <= -self.epsilon)
                        j+= 1

            elif abs(v1 - v2) > self.delta:
            # B ≤ −ε
                expr = self.evaluate(*(x1 + x2 + x3))
                mon_vals = self.templ.evaluate(*(x1 + x2 + x3))
                symbolic_expr = " + ".join(
                [f"{round(m, 4)}·{t}" for m, t in zip(mon_vals, terms)]
            )
                # print(f"\n[Condition: B ≤ −ε] for x1={x1}, x2={x2}, x3={x3}")
                # print("→ Monomial expansion:", symbolic_expr)
                self.model.addConstr(expr <= -self.epsilon)
                j += 1

            # B ≥ ε with v2 = v1
                v2 = v1
                expr = self.evaluate(*(x1 + x2 + x3))
                mon_vals = self.templ.evaluate(*(x1 + x2 + x3))
                symbolic_expr = " + ".join(
                [f"{round(m, 4)}·{t}" for m, t in zip(mon_vals, terms)]
            )
                print(f"\n[Condition: B ≥ ε] for x1={x1}, x2={x2}, x3={x3}")
                print("→ Monomial expansion:", symbolic_expr)
                self.model.addConstr(expr >= self.epsilon)
                i += 1
        print(f"Added {i} conditions for B ≥ ε and {j} conditions for B ≤ −ε.")

        self.model.update()

    def condition_3_valid_triples(self, system: VehicleDynamicalSystem):
        count_should_be_active = 0
        for x1, x2, x3 in self.triples:
            val = self.evaluate_numeric(*(x1 + x2 + x3))
            if val >= self.epsilon:
                count_should_be_active += 1
        print(f"{count_should_be_active} triples have B ≥ ε")

  
    def set_obj_min_norm(self):
    # Replace norm minimization with dummy objective (feasibility only)
        self.model.setObjective(0.0, GRB.MINIMIZE)
    def dispose_model(self):
        self.model.dispose()

    def solve(self, **params):
        for k,v in params.items(): self.model.setParam(k,v)
        self.model.optimize()

    def get_coeffs(self) -> List[float]:
        return [c.X for c in self.coeffs]


def plot_pairs(pairs):
        import matplotlib.pyplot as plt
        colors = plt.cm.rainbow(np.linspace(0, 1, len(pairs[:10])))  # Generate distinct colors
        for i, (x1, x3) in enumerate(pairs[:10]):
            plt.plot([x1[0], x3[0]], [x1[1], x3[1]], 'o-', color=colors[i], label=f"Pair {i+1}")
        plt.title("Closure Pairs: x1 -> x3")
        plt.xlabel("s")
        plt.ylabel("v")
        plt.legend()
        plt.show()
        
def print_polynomial(name, template, coeffs, precision=6):
    terms = template.describe()
    # print(f"\n{name} Certificate (Degree {template.degree}):")
    print("-" * 40)
    for t, c in zip(terms, coeffs):
        print(f"{t:<25} : {c:.{precision}f}")
        
    print("-" * 40)    
# === Main test script ===
if __name__ == "__main__":
    sys = VehicleDynamicalSystem()
    # Sample closure pairs
    sampled_pairs = sample_closure_pairs(sys, n_pairs= 200, max_steps=7)
    # print(f"Sampled pairs: {sampled_pairs}")
    # plot_pairs(sampled_pairs)
    print(f"Sampled {len(sampled_pairs)} closure pairs.")

    # === Closure search ===
    min_deg, max_deg = 2, 5
    eps_c = 0.01
    closure = None
    for deg in range(min_deg, max_deg+1):
        m = gp.Model(f"closure_deg{deg}")
        m.setParam("OutputFlag", 0)
        templ = MonomialTemplate(deg,
                     ["v1","v3"])
        cc = ClosureCertificate(m, templ, eps_c)
        cc.add_base_constraints(sampled_pairs)
        x1s = [p[0] for p in sampled_pairs]
        x3s = [p[1] for p in sampled_pairs]
        cc.add_transitivity_constraints(x1s, x3s, sys)
        cc.set_obj_min_norm()
        cc.solve(TimeLimit=30)
        if m.Status==GRB.OPTIMAL:
            print(f"Closure found at degree {deg}")
            closure = cc
            print_polynomial("Closure", closure.templ, closure.get_coeffs())
            break
        else:
            print(f"No closure at degree {deg}" )
            cc.dispose_model()
    if closure is None:
        print("Failed to find closure.")
        exit(1)

    # Build valid triples for barrier
    triples = []
    sampled_pairs = sample_closure_pairs(sys, n_pairs=1000000, max_steps=8)
    print(f" The sampled pair are: {sampled_pairs[:10]}...")
    for x1, x3 in sampled_pairs:
        # candidate non-secret states for x1
        for x2 in sys.get_candidate_non_secret(x1):
            triples.append((x1, x2, x3))
    
    print(f"Using {len(triples)} triples for barrier.")
    print(f" The triples are: {triples[:10]}...")
    
    # === Barrier search ===
    eps_b = 0.01
    barrier = None
    min_deg, max_deg = 5, 20
    for deg in range(min_deg, max_deg+1):
        m = gp.Model(f"barrier_deg{deg}")
        m.setParam("OutputFlag", 0)
        # templ = MonomialTemplate(deg,
        #              ["v1","v2","v3"])
        templ = MonomialTemplate1(["v1^2", "v2^2", "v1*v2", "1"])
        bc = BarrierCertificate(
            m, templ, closure,
            triples=triples,
            delta=0.15, epsilon=eps_b)
        start_time = time.time()
        bc.triples = triples
        # bc.add_condition_1(sys, npairs=10000)
        # bc.add_condition_2(sys, npairs=10000)
        # bc.add_condition_3(sys, npairs=1000, max_triples=10000)
        bc.add_easy_conditions(sys) # replaces all three conditions with simpler ones
        bc.set_obj_min_norm()
        endtime = time.time()
        print(f"Solving barrier at degree {deg}...")
        print(f"Time to build model: {endtime - start_time:.2f} seconds")
        bc.solve(TimeLimit=60)
        if m.Status==GRB.OPTIMAL:
            print(f" Barrier found at degree {deg}")
            slacks = [v for v in m.getVars() if v.VarName.startswith("cond3_pre")]
            num_activated = sum(1 for s in slacks if s.X > 0.5)
            print(f"{num_activated} implication constraints were active (spre = 1)")
            bc.condition_3_valid_triples(sys)
            barrier = bc
            break
        else:
            print(f" No barrier at degree {deg}" )
            bc.dispose_model()
    if barrier is None:
        print("Failed to find barrier.")
        exit(1)
    else: 
        print_polynomial("Barrier", barrier.templ, barrier.get_coeffs())

    # === Verification on random samples ===
    def sample_random_triples(sys, path_pairs, n=1000):
        out = []
        for _ in range(n):
            x1, x3 = random.choice(path_pairs)
            cands = sys.get_candidate_non_secret(x1)
            if not cands: continue
            x2 = random.choice(cands)
            out.append((x1,x2,x3))
        return out
    

    def test_barrier(bc, sys, path_pairs, num_tests=1000):
        print("Testing barrier certificate conditions...")
        eps   = bc.epsilon
        delta = bc.delta

    # Sample (x1,x3) pairs
        samples = sample_closure_pairs(sys, n_pairs=num_tests, max_steps=5)
        if len(samples) < num_tests:
            print(f"Warning: Only {len(sampled_pairs)} pairs sampled (requested {num_tests})")
        # samples = random.sample(path_pairs, min(len(path_pairs), num_tests))
        print(f"Sampled {len(samples)} pairs for testing.")

        violations = {"cond1": 0, "cond2": 0, "cond3": 0}
        sample_points = {"cond1": 0, "cond2": 0, "cond3": 0}
        eligible_x2 = {}  # maps (x1, x3) → valid x2 (or None)

    # === Condition 1: ∃ x2 s.t. B(x1,x2,x3) ≥ ε
        for x1, x3 in tqdm(samples, desc="Checking Condition 1"):
            # s1 , v1 = x1
            v1 = x1[0]
            # if s1 >= sys.secret_initial_min_s and s1 <= sys.secret_initial_max_s:
            if v1 >= sys.secret_initial_min_v and v1 <= sys.secret_initial_max_v:
                if bc.closure.evaluate_numeric(*(x1 + x3)) < 0:
                    continue  # skip closure-negative
                sample_points["cond1"] += 1
                # s1, v1 = x1
                v1 = x1[0]
                good_x2 = None
                max_val = -1000
                x2 = sys.get_candidate_non_secret(x1)[0]
                Bv = bc.evaluate_numeric(*(x1 + x2 + x3))
                if Bv >= 0:
                    sample_points["cond1"] += 1
                    eligible_x2[(x1, x3)] = x2
                else:
                    violations["cond1"] += 1
        print("✅ Condition 1 checked.")

    # === Conditions 2 and 3
        for (x1, x3), x2 in tqdm(eligible_x2.items(), desc="Checking Cond2 & Cond3"):
            # s1, v1 = x1
            v1 = x1[0]
            flag = 0
            while flag == 0:
                x2_orig = sys.get_random_x2(x1)
                v2 = x2_orig[0]
                # x2_check = (s2, v1, w1)  # consistent construction
                if abs(v1 - v2) > delta:
                    val = bc.evaluate_numeric(*(x1 + x2_orig + x3))
                    sample_points["cond2"] += 1
                    if val > 0:
                        violations["cond2"] += 1
                        print(f"Condition 2 violated. B({x1}, {x2_orig}, {x3}) = {val:.4f} > -ε")
                    flag = 1
            if x2 is None:
                continue  # Cond1 failed, skip Cond3

        # === Condition 3: if B(x1,x2,x3) ≥ ε, successors must preserve
            Bpre = bc.evaluate_numeric(*(x1 + x2 + x3))
            if Bpre >= eps:
                for w in sys.w_values:
                    # s1p = s1 + v1 + 0.5 * w
                    v1p = v1 + w
                    # s1p = min(max(s1p, 0.0), 8.0)
                    v1p = min(max(v1p, 0.0), 0.6)
                    x1p = (v1p,)
                    if bc.closure.evaluate_numeric(*(x1p + x3)) < eps:
                        continue
                    v1p = x1p[0]

                # deterministically construct x2p using same w1p
                    v2 = x2[0]
                    # s2p = s2 + v2 + 0.5 * w
                    v2p = v2 + w
                    # s2p = min(max(s2p, 0.0), 8.0)
                    v2p = min(max(v2p, 0.0), 0.6)   
                    x2p = (v2p,)

                    Bpost = bc.evaluate_numeric(*(x1p + x2p + x3))
                    sample_points["cond3"] += 1
                    if Bpost < -eps:
                        violations["cond3"] += 1
                        print(f"Condition 3 violated. B({x1}, {x2}, {x3}) = {Bpre:.4f} and B({x1p}, {x2p}, {x3}) = {Bpost:.4f}")
                        break  # break on first failed successor

        print("\n📋 Barrier Certificate Verification Summary:")
        for k, v in violations.items():
            print(f"  {k:>6}: {v} violations")
        for k, v in sample_points.items():
            print(f"  {k:>6}: {v} samples")        
    test_barrier(barrier, sys, sampled_pairs, num_tests=1000000)
