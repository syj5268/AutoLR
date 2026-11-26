import random

import gurobipy as gp
from gurobipy import GRB


def generate_instance(seed=0, n_items=15, n_periods=48, target_utilization=0.90):
    rng = random.Random(seed)

    I = list(range(n_items))
    T = list(range(1, n_periods + 1))

    a = {i: 1 for i in I}

    p = {i: rng.randint(1, 8)      for i in I}
    h = {i: rng.randint(1, 4)      for i in I}
    s = {i: rng.randint(100, 2000) for i in I}

    d = {(i, t): rng.randint(0, 100) for i in I for t in T}

    C_raw = {t: rng.randint(800, 2000) for t in T}

    total_demand       = sum(d[i, t] for i in I for t in T)
    total_capacity_raw = sum(C_raw[t] for t in T)
    raw_util           = total_demand / total_capacity_raw if total_capacity_raw > 0 else 0.0

    scale = raw_util / target_utilization
    C = {t: round(C_raw[t] * scale) for t in T}

    cum_d = cum_c = 0
    for t in T:
        cum_d += sum(d[i, t] for i in I)
        cum_c += C[t]
        if cum_d > cum_c:
            C[t] += cum_d - cum_c
            cum_c  = cum_d

    actual_utilization = total_demand / sum(C[t] for t in T)

    period_demand  = {t: sum(d[i, t] for i in I) for t in T}
    overloaded     = sum(1 for t in T if period_demand[t] > C[t])

    total_demand_i = {i: sum(d[i, t] for t in T) for i in I}
    M_i = {i: max(total_demand_i[i], 1) for i in I}

    return {
        "I": I, "T": T,
        "p": p, "h": h, "s": s, "d": d, "a": a, "C": C,
        "M_i": M_i, "total_demand_i": total_demand_i,
        "utilization": actual_utilization,
        "overloaded_periods": overloaded,
        "seed": seed,
        "n_items": n_items, "n_periods": n_periods,
        "target_utilization": target_utilization,
    }


def to_arrays(data: dict) -> dict:
    import numpy as np

    I = data["I"]
    T = data["T"]

    return {
        "n_items":            np.int32(len(I)),
        "n_periods":          np.int32(len(T)),
        "target_utilization": np.float64(data["target_utilization"]),
        "p": np.array([data["p"][i]    for i in I], dtype=np.int32),
        "h": np.array([data["h"][i]    for i in I], dtype=np.int32),
        "s": np.array([data["s"][i]    for i in I], dtype=np.int32),
        "C": np.array([data["C"][t]    for t in T], dtype=np.int32),
        "d": np.array([[data["d"][i, t] for t in T] for i in I], dtype=np.int32),
    }


def build_and_solve(data, time_limit=180, callback=None):
    I   = data["I"]
    T   = data["T"]
    p   = data["p"]
    h   = data["h"]
    s   = data["s"]
    d   = data["d"]
    a   = data["a"]
    C   = data["C"]
    M_i = data["M_i"]

    model = gp.Model("CLSP")
    model.setParam("OutputFlag", 0)
    model.setParam("TimeLimit", time_limit)

    x   = model.addVars(I, T, vtype=GRB.CONTINUOUS, lb=0.0, name="x")
    Inv = model.addVars(I, range(0, len(T) + 1), vtype=GRB.CONTINUOUS, lb=0.0, name="I")
    y   = model.addVars(I, T, vtype=GRB.BINARY, name="y")

    model.setObjective(
        gp.quicksum(
            p[i] * x[i, t] + h[i] * Inv[i, t] + s[i] * y[i, t]
            for i in I for t in T
        ),
        GRB.MINIMIZE,
    )

    for i in I:
        for t in T:
            model.addConstr(
                Inv[i, t - 1] + x[i, t] - Inv[i, t] == d[i, t],
                name=f"balance_{i}_{t}",
            )

    for t in T:
        model.addConstr(
            gp.quicksum(a[i] * x[i, t] for i in I) <= C[t],
            name=f"capacity_{t}",
        )

    for i in I:
        for t in T:
            model.addConstr(x[i, t] <= M_i[i] * y[i, t], name=f"link_{i}_{t}")

    for i in I:
        model.addConstr(Inv[i, 0]      == 0, name=f"init_inv_{i}")
        model.addConstr(Inv[i, len(T)] == 0, name=f"term_inv_{i}")

    model.optimize(callback)

    return model, {"x": x, "Inv": Inv, "y": y}

