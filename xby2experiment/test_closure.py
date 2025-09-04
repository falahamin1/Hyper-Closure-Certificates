# closure_barrier_search.py

import gurobipy as gp
from gurobipy import GRB
from Finitexby2 import FiniteDynamicalSystem
from Template import MonomialTemplate
from Closure_cert import  ClosureCertificate
from Barrier_Certificate  import BarrierCertificate
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

def search_certificates(min_deg=2, max_deg=10,
                        epsilon_closure=0.01, epsilon_barrier=0.01,
                        delta=1.0):
    system = FiniteDynamicalSystem()
    # === Prepare closure reachability ===
    valid_pairs = system.get_all_valid_pairs()            # (x1, x3)
    x1_vals = sorted({x1 for x1, _ in valid_pairs})
    x3_vals = sorted({x3 for _, x3 in valid_pairs})

    # === Search Closure Certificate ===
    closure_solution = None
    print(f"Searching Closure Certificate from degree {min_deg} to {max_deg}...\n")
    for deg in range(min_deg, max_deg + 1):
        print(f"--- Closure Degree {deg} ---")
        model_c = gp.Model(f"closure_deg{deg}")
        model_c.setParam("OutputFlag", 0)
        model_c.setParam("NumericFocus", 2)

        templ_c = MonomialTemplate(degree=deg, var_names=["x1", "x3"])
        cc = ClosureCertificate(model_c, templ_c, epsilon=epsilon_closure)

        cc.add_base_constraints(valid_pairs)
        cc.add_transitivity_constraints(x1_vals, x3_vals, system)

        cc.set_obj_min_norm()
        cc.solve()

        if model_c.Status == GRB.OPTIMAL:
            print(f"✅ Closure found at degree {deg}\n")
            closure_solution = (deg, cc)
            break
        else:
            print("❌ No closure at this degree\n")

    if closure_solution is None:
        print(f"No closure certificate found up to degree {max_deg}.")
        return

    # === Search Barrier Certificate ===
    valid_triples = system.get_all_valid_triples()        # (x1, x2, x3)
    x2_inits = system.get_non_secret_initials()
    # print("→ Number of valid (x1,x2,x3) triples:", len(valid_triples))
    print(valid_triples[:10], "…")
    barrier_solution = None
    print(f"Searching Barrier Certificate from degree {min_deg} to {max_deg}...\n")
    for deg in range(min_deg, max_deg + 1):
        print(f"--- Barrier Degree {deg} ---")
        model_b = gp.Model(f"barrier_deg{deg}")
        model_b.setParam("OutputFlag", 0)
        model_b.setParam("NumericFocus", 2)

        templ_b = MonomialTemplate(degree=deg, var_names=["x1", "x2", "x3"])
        bc = BarrierCertificate(model_b, templ_b,
                                closure=cc,
                                valid_triples=valid_triples,
                                secret_initials=system.secret_initial,
                                non_secret_initials=x2_inits,
                                delta=delta,
                                epsilon=epsilon_barrier)
        print(">>> model_b id before:", id(model_b))

        bc.add_condition_1()
        print("After cond1:", len(model_b.getConstrs()))
        bc.add_condition_2()
        print("After cond2:", len(model_b.getConstrs()))
        bc.add_condition_3(system)
        print("After cond3:", len(model_b.getConstrs()))

        cons = model_b.getConstrs()
        print("Total constraints:", len(cons))
        bc.set_obj_min_norm()
        bc.solve()

        if model_b.Status == GRB.OPTIMAL:
            print(f"✅ Barrier found at degree {deg}\n")
            barrier_solution = (deg, bc)
            break
        else:
            print("❌ No barrier at this degree\n")

    if barrier_solution is None:
        print(f"No barrier certificate found up to degree {max_deg}.")
        return

    # === Report Results ===
    c_deg, c_cert = closure_solution
    b_deg, b_cert = barrier_solution

    print(f"Final Closure Degree: {c_deg}")
    for name, coef in zip(c_cert.template.describe(), c_cert.get_coeffs()):
        print(f"{name:>12} : {coef:.6f}")

    print(f"\nFinal Barrier Degree: {b_deg}")
    for name, coef in zip(b_cert.template.describe(), b_cert.get_coeffs()):
        print(f"{name:>12} : {coef:.6f}")\
        
    # Evaluate specific points
    for x1, x2, x3 in [(5,6,2), (2,4,2), (2,3,2)]:
        val = bc.evaluate_numeric(x1, x2, x3)
        print(f"B({x1}, {x2}, {x3}) = {val:.6f}")
    
    # valid_pairs   = system.get_all_valid_pairs()
    # valid_triples = system.get_all_valid_triples()

    # plot_closure_certificate(cc, valid_pairs)
    # plot_barrier_certificate(bc, valid_triples)
        


def plot_closure_certificate(cc, valid_pairs):
    """
    3D scatter of T(x1, x3) for each valid (x1, x3) pair.
    cc: ClosureCertificate object (already solved).
    valid_pairs: list of (x1, x3) tuples.
    """
    x1s, x3s, vals = [], [], []
    for x1, x3 in valid_pairs:
        x1s.append(x1)
        x3s.append(x3)
        vals.append(cc.evaluate_numeric(x1, x3))
    
    fig = plt.figure()
    ax = fig.add_subplot(projection='3d')
    ax.scatter(x1s, x3s, vals)
    ax.set_xlabel('x1')
    ax.set_ylabel('x3')
    ax.set_zlabel('T(x1, x3)')
    plt.show()

def plot_barrier_certificate(bc, valid_triples):
    """
    For each distinct x3 in valid_triples, create a 3D scatter of B(x1, x2, x3)
    bc: BarrierCertificate object (already solved).
    valid_triples: list of (x1, x2, x3) tuples.
    """
    # Group triples by x3
    triples_by_x3 = {}
    for x1, x2, x3 in valid_triples:
        triples_by_x3.setdefault(x3, []).append((x1, x2))
    
    for x3, pts in sorted(triples_by_x3.items()):
        x1s, x2s, vals = [], [], []
        for x1, x2 in pts:
            x1s.append(x1)
            x2s.append(x2)
            vals.append(bc.evaluate_numeric(x1, x2, x3))
        
        fig = plt.figure()
        ax = fig.add_subplot(projection='3d')
        ax.scatter(x1s, x2s, vals)
        ax.set_xlabel('x1')
        ax.set_ylabel('x2')
        ax.set_zlabel(f'B(x1, x2, {x3})')
        plt.title(f'Barrier at x3 = {x3}')
        plt.show()

if __name__ == "__main__":
    search_certificates()