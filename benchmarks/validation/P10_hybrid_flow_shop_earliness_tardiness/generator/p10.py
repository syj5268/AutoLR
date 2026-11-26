import random

import gurobipy as gp
from gurobipy import GRB


def generate_instance(seed=0, N=5, S=2, max_machines=2, common_due_date_fraction=None):
    random.seed(seed)

    I = range(1, N + 1)
    J = range(1, S + 1)
    J_minus = range(1, S)

    p = {}
    s = {}
    for j in J:
        for i in I:
            p[j, i] = random.randint(1, 2)
            s[j, i] = random.randint(0, 1)

    total_load = sum(p[j, i] + s[j, i] for j in J for i in I)
    L = max(1, total_load)
    T = range(1, L + 1)

    M = {}
    for j in J:
        M[j] = random.randint(1, max_machines)

    d = {}
    alpha = {}
    beta = {}
    for i in I:
        d[i] = random.randint(max(1, L // 3), L)
        
        alpha[i] = round(random.uniform(1.0, 5.0), 2)
        beta[i] = round(random.uniform(1.0, 5.0), 2)

    if common_due_date_fraction is not None:
        d = {i: round(common_due_date_fraction * L) for i in I}

    return {
        "N": N,
        "S": S,
        "L": L,
        "I": I,
        "J": J,
        "J_minus": J_minus,
        "T": T,
        "p": p,
        "s": s,
        "M": M,
        "d": d,
        "alpha": alpha,
        "beta": beta,
    }


def to_arrays(data: dict) -> dict:
    import numpy as np

    N = data["N"]
    S = data["S"]
    L = data["L"]

    p_arr = np.zeros((S, N), dtype=np.int32)
    s_arr = np.zeros((S, N), dtype=np.int32)
    for j in range(1, S + 1):
        for i in range(1, N + 1):
            p_arr[j - 1, i - 1] = data["p"][j, i]
            s_arr[j - 1, i - 1] = data["s"][j, i]

    M_arr = np.array([data["M"][j] for j in range(1, S + 1)], dtype=np.int32)
    d_arr = np.array([data["d"][i] for i in range(1, N + 1)], dtype=np.int32)
    alpha_arr = np.array([data["alpha"][i] for i in range(1, N + 1)], dtype=np.float64)
    beta_arr = np.array([data["beta"][i] for i in range(1, N + 1)], dtype=np.float64)

    return {
        "N": np.int32(N),
        "S": np.int32(S),
        "L": np.int32(L),
        "p": p_arr,
        "s": s_arr,
        "M": M_arr,
        "d": d_arr,
        "alpha": alpha_arr,
        "beta": beta_arr,
    }


def build_model(instance):
    N = instance["N"]
    S = instance["S"]
    L = instance["L"]
    I = instance["I"]
    J = instance["J"]
    J_minus = instance["J_minus"]
    T = instance["T"]
    p = instance["p"]
    s = instance["s"]
    M = instance["M"]
    d = instance["d"]
    alpha = instance["alpha"]
    beta = instance["beta"]

    model = gp.Model("P10")

    c = model.addVars(I, J, vtype=GRB.CONTINUOUS, lb=0.0, name="c")
    e = model.addVars(I, vtype=GRB.CONTINUOUS, lb=0.0, name="e")
    t = model.addVars(I, vtype=GRB.CONTINUOUS, lb=0.0, name="t")
    delta = model.addVars(J, I, T, vtype=GRB.BINARY, name="delta")

    model.setObjective(
        gp.quicksum(alpha[i] * e[i] + beta[i] * t[i] for i in I),
        GRB.MINIMIZE,
    )

    model.addConstrs((e[i] >= 0 for i in I), name="c2")
    model.addConstrs((e[i] >= d[i] - c[i, S] for i in I), name="c3")
    model.addConstrs((t[i] >= 0 for i in I), name="c4")
    model.addConstrs((t[i] >= c[i, S] - d[i] for i in I), name="c5")

    model.addConstrs(
        (gp.quicksum(delta[j, i, l] for i in I) <= M[j] for j in J for l in T),
        name="c6",
    )
    model.addConstrs(
        (gp.quicksum(delta[j, i, l] for j in J) <= 1 for i in I for l in T),
        name="c7",
    )
    model.addConstrs(
        (c[i, j] <= c[i, j + 1] - p[j + 1, i] for i in I for j in J_minus),
        name="c8",
    )
    model.addConstrs(
        (gp.quicksum(delta[j, i, l] for l in T) == p[j, i] + s[j, i] for i in I for j in J),
        name="c9",
    )
    model.addConstrs(
        (l * delta[j, i, l] <= c[i, j] for i in I for j in J for l in T),
        name="c10",
    )
    model.addConstrs(
        (c[i, j] - p[j, i] - s[j, i] + 1 <= l + L * (1 - delta[j, i, l])
         for i in I for j in J for l in T),
        name="c11",
    )

    return model, {"c": c, "e": e, "t": t, "delta": delta}


def build_and_solve(instance):
    model, vars_dict = build_model(instance)
    model.optimize()
    return model, vars_dict
