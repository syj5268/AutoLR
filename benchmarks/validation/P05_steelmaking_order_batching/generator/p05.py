import random
import math
import gurobipy as gp
from gurobipy import GRB

def generate_instance(seed=0, num_orders=100, num_grades=5, gamma=0.75, penalty_scale=1.0):
    random.seed(seed)

    N = list(range(1, num_orders + 1))

    width_levels = [900, 1000, 1100, 1200, 1300, 1400, 1500, 1600, 1700, 1800, 1900, 2000]
    grade_levels = list(range(1, num_grades + 1))

    M = []
    grade_j = {}
    width_j = {}
    
    j_idx = 1
    for g in grade_levels:
        for w in width_levels:
            M.append(j_idx)
            grade_j[j_idx] = g
            width_j[j_idx] = w
            j_idx += 1

    T = 300.0

    wT = {}
    g = {}
    wmin = {}
    wmax = {}
    dmin = {}
    dmax = {}
    t = {}
    p = {}

    for i in N:
        g[i] = random.choice(grade_levels)

        idx1 = random.randint(0, len(width_levels) - 1)
        idx2 = random.randint(idx1, len(width_levels) - 1)
        dmin[i] = width_levels[idx1]
        dmax[i] = width_levels[idx2]

        wT[i] = random.randint(20, 150)

        wmin[i] = float(random.randint(10, 20))
        wmax[i] = float(random.randint(25, 40))

        p[i] = round(random.uniform(5.0, 15.0), 2)
        
        t[i] = 10

    Mi = {i: [] for i in N}
    Nj = {j: [] for j in M}
    
    for i in N:
        for j in M:
            if grade_j[j] >= g[i] and dmin[i] <= width_j[j] <= dmax[i]:
                Mi[i].append(j)
                Nj[j].append(i)


    c = {}
    for j in M:
        for i in Nj[j]:
            grade_penalty = grade_j[j] - g[i]
            width_penalty = (dmax[i] - width_j[j]) / 100.0
            c[i, j] = round(1.0 + grade_penalty * 2.0 + width_penalty * 0.5 + random.uniform(0, 1.0), 2)

    q = {j: round(random.uniform(0.5, 3.0), 2) for j in M}

    total_expected_weight = sum(wT[i] for i in N)
    P = int(math.ceil((gamma * total_expected_weight) / T))

    if penalty_scale != 1.0:
        p = {i: p[i] * penalty_scale for i in N}

    data = {
        "seed": seed,
        "num_orders": num_orders,
        "num_grades": num_grades,
        "gamma": gamma,
        "N": N,
        "M": M,
        "T": T,
        "P": P,
        "grade_j": grade_j,
        "width_j": width_j,
        "wT": wT,
        "g": g,
        "wmin": wmin,
        "wmax": wmax,
        "dmin": dmin,
        "dmax": dmax,
        "t": t,
        "p": p,
        "Mi": Mi,
        "Nj": Nj,
        "c": c,
        "q": q,
    }
    return data

def build_and_solve(data):
    model = gp.Model("MIP")

    N = data["N"]
    M = data["M"]
    T = data["T"]
    P = data["P"]
    wT = data["wT"]
    wmin = data["wmin"]
    wmax = data["wmax"]
    p = data["p"]
    q = data["q"]
    c = data["c"]
    Mi = data["Mi"]
    Nj = data["Nj"]

    x = {}
    z = {}
    for j in M:
        for i in Nj[j]:
            x[i, j] = model.addVar(lb=0.0, ub=wT[i], vtype=GRB.CONTINUOUS,
                                   name=f"x[{i},{j}]")
            z[i, j] = model.addVar(lb=0.0, vtype=GRB.INTEGER,
                                   name=f"z[{i},{j}]")

    y = {j: model.addVar(lb=0.0, vtype=GRB.INTEGER,
                         name=f"y[{j}]") for j in M}

    model.update()

    obj = (
        gp.quicksum(c[i, j] * x[i, j] for j in M for i in Nj[j]) +
        gp.quicksum(q[j] * (T * y[j] - gp.quicksum(x[i, j] for i in Nj[j]))
                    for j in M) +
        gp.quicksum(p[i] * (wT[i] - gp.quicksum(x[i, j] for j in Mi[i]))
                    for i in N)
    )
    model.setObjective(obj, GRB.MINIMIZE)

    for i in N:
        model.addConstr(gp.quicksum(x[i, j] for j in Mi[i]) <= wT[i],
                        name=f"c2_order_weight[{i}]")

    for j in M:
        model.addConstr(gp.quicksum(x[i, j] for i in Nj[j]) <= T * y[j],
                        name=f"c3_lot_capacity[{j}]")

    for j in M:
        for i in Nj[j]:
            model.addConstr(wmin[i] * z[i, j] <= x[i, j],
                            name=f"c4_lb_link[{i},{j}]")
            model.addConstr(x[i, j] <= wmax[i] * z[i, j],
                            name=f"c4_ub_link[{i},{j}]")

    model.addConstr(gp.quicksum(y[j] for j in M) == P,
                    name="c5_total_charges")

    for j in M:
        for i in Nj[j]:
            model.addConstr(x[i, j] <= wT[i],
                            name=f"c6_xub[{i},{j}]")

    model.optimize()

    vars_dict = {"x": x, "z": z, "y": y}
    return model, vars_dict


def to_arrays(data: dict) -> dict:
    import numpy as np

    N = data["N"]
    M = data["M"]
    num_orders = len(N)
    num_lots = len(M)

    wT_arr = np.array([data["wT"][i] for i in N], dtype=np.float64)
    g_arr = np.array([data["g"][i] for i in N], dtype=np.int32)
    wmin_arr = np.array([data["wmin"][i] for i in N], dtype=np.float64)
    wmax_arr = np.array([data["wmax"][i] for i in N], dtype=np.float64)
    dmin_arr = np.array([data["dmin"][i] for i in N], dtype=np.int32)
    dmax_arr = np.array([data["dmax"][i] for i in N], dtype=np.int32)
    t_arr = np.array([data["t"][i] for i in N], dtype=np.int32)
    p_arr = np.array([data["p"][i] for i in N], dtype=np.float64)

    grade_j_arr = np.array([data["grade_j"][j] for j in M], dtype=np.int32)
    width_j_arr = np.array([data["width_j"][j] for j in M], dtype=np.int32)
    q_arr = np.array([data["q"][j] for j in M], dtype=np.float64)

    c_matrix = np.zeros((num_orders, num_lots), dtype=np.float64)
    admissible_matrix = np.zeros((num_orders, num_lots), dtype=np.int32)

    for i_idx, i in enumerate(N):
        for j_idx, j in enumerate(M):
            if j in data["Mi"][i]:
                c_matrix[i_idx, j_idx] = data["c"][i, j]
                admissible_matrix[i_idx, j_idx] = 1

    return {
        "num_orders": np.int32(num_orders),
        "num_lots": np.int32(num_lots),
        "T": np.float64(data["T"]),
        "P": np.int32(data["P"]),
        "wT": wT_arr,
        "g": g_arr,
        "wmin": wmin_arr,
        "wmax": wmax_arr,
        "dmin": dmin_arr,
        "dmax": dmax_arr,
        "t": t_arr,
        "p": p_arr,
        "grade_j": grade_j_arr,
        "width_j": width_j_arr,
        "q": q_arr,
        "c": c_matrix,
        "admissible": admissible_matrix,
    }
