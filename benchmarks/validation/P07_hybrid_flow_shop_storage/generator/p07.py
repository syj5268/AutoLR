import math
import random

import gurobipy as gp
from gurobipy import GRB


def generate_instance(seed=0, n=50, n_b=5, m1=5, m2=2, h=2):
    random.seed(seed)

    if n < n_b:
        raise ValueError("Number of jobs (n) must be greater than or equal to number of batches (n_b).")

    jobs = list(range(1, n + 1))
    batches = list(range(1, n_b + 1))

    shuffled_jobs = jobs[:]
    random.shuffle(shuffled_jobs)
    split_points = sorted(random.sample(range(1, n), n_b - 1))
    parts = []
    prev = 0
    for s in split_points + [n]:
        parts.append(shuffled_jobs[prev:s])
        prev = s
    N_k = {k: parts[k - 1] for k in batches}

    p = {i: random.randint(1, 10) for i in jobs}

    rho = {k: random.randint(1, 10) for k in batches}

    w = {k: random.uniform(0.01, 1.99) for k in batches}

    b = {k: random.randint(100, 1000) for k in batches}

    b_max = max(b.values())
    Omega = h * b_max

    T_expr = (
        sum(rho[k] for k in batches)
        + sum(p[i] for i in jobs) / m1
        + (1 - 1 / m1) * sum(max(p[i] for i in N_k[k]) for k in batches)
    )
    T = math.ceil(T_expr)

    d = {k: random.randint(rho[k] + 10, 2 * (rho[k] + 10)) for k in batches}

    return {
        "n": n,
        "n_b": n_b,
        "m1": m1,
        "m2": m2,
        "N": jobs,
        "B": batches,
        "N_k": N_k,
        "p": p,
        "rho": rho,
        "d": d,
        "w": w,
        "b": b,
        "Omega": Omega,
        "T": T,
    }


def build_model(data):
    n = data["n"]
    n_b = data["n_b"]
    m1 = data["m1"]
    m2 = data["m2"]
    N = data["N"]
    B = data["B"]
    N_k = data["N_k"]
    p = data["p"]
    rho = data["rho"]
    d = data["d"]
    w = data["w"]
    b = data["b"]
    Omega = data["Omega"]
    T = data["T"]

    times = list(range(T))

    model = gp.Model(
        "TwoStageHybridFlowShopWithLimitedStorageAndPredefinedBatches"
    )

    x = model.addVars(N, times, vtype=GRB.BINARY, name="x")
    y = model.addVars(B, times, vtype=GRB.BINARY, name="y")
    z = model.addVars(B, times, vtype=GRB.BINARY, name="z")
    tard = model.addVars(B, lb=0.0, vtype=GRB.CONTINUOUS, name="Tard")

    model.setObjective(gp.quicksum(w[k] * tard[k] for k in B), GRB.MINIMIZE)

    for i in N:
        model.addConstr(gp.quicksum(x[i, t] for t in times) == 1,
                        name=f"c6_start_once_job_{i}")

    for t in times:
        model.addConstr(
            gp.quicksum(
                x[i, tau]
                for i in N
                for tau in range(max(0, t - p[i] + 1), t + 1)
            ) <= m1,
            name=f"c7_stage1_cap_t_{t}"
        )

    for k in B:
        Nk_size = len(N_k[k])
        for t in times:
            lhs = gp.quicksum(x[i, tau] for i in N_k[k] for tau in range(0, t + 1))
            model.addConstr(lhs - z[k, t] * Nk_size <= 0,
                            name=f"c8_link_up_k_{k}_t_{t}")
            model.addConstr(lhs - z[k, t] >= 0,
                            name=f"c9_link_lo_k_{k}_t_{t}")

    for k in B:
        for i in N_k[k]:
            model.addConstr(
                gp.quicksum(t * (y[k, t] - x[i, t]) for t in times) >= p[i],
                name=f"c10_precedence_k_{k}_i_{i}"
            )

    for t in times:
        model.addConstr(
            gp.quicksum(
                b[k] * (
                    z[k, t] -
                    gp.quicksum(y[k, tau] for tau in range(0, t - rho[k] + 1))
                )
                for k in B
            ) <= Omega,
            name=f"c11_storage_t_{t}"
        )

    for t in times:
        model.addConstr(
            gp.quicksum(
                y[k, tau]
                for k in B
                for tau in range(max(0, t - rho[k] + 1), t + 1)
            ) <= m2,
            name=f"c12_stage2_cap_t_{t}"
        )

    for k in B:
        model.addConstr(gp.quicksum(y[k, t] for t in times) == 1,
                        name=f"c13_start_once_batch_{k}")

    for k in B:
        model.addConstr(
            tard[k] >= gp.quicksum(t * y[k, t] for t in times) + rho[k] - d[k],
            name=f"c14_tardiness_k_{k}"
        )

    return model, {"x": x, "y": y, "z": z, "tard": tard}


def build_and_solve(data):
    model, vars_dict = build_model(data)
    model.optimize()
    return model, vars_dict


def to_arrays(data: dict) -> dict:
    import numpy as np

    n = data["n"]
    n_b = data["n_b"]
    m1 = data["m1"]
    m2 = data["m2"]
    Omega = data["Omega"]
    T = data["T"]

    p_arr = np.array([data["p"][i] for i in range(1, n + 1)], dtype=np.int32)
    rho_arr = np.array([data["rho"][k] for k in range(1, n_b + 1)], dtype=np.int32)
    d_arr = np.array([data["d"][k] for k in range(1, n_b + 1)], dtype=np.int32)
    w_arr = np.array([data["w"][k] for k in range(1, n_b + 1)], dtype=np.float64)
    b_arr = np.array([data["b"][k] for k in range(1, n_b + 1)], dtype=np.int32)

    batch_jobs = np.zeros((n_b, n), dtype=np.int32)
    for k in range(1, n_b + 1):
        for i in data["N_k"][k]:
            batch_jobs[k - 1, i - 1] = 1

    return {
        "n": np.int32(n),
        "n_b": np.int32(n_b),
        "m1": np.int32(m1),
        "m2": np.int32(m2),
        "Omega": np.float64(Omega),
        "T": np.int32(T),
        "p": p_arr,
        "rho": rho_arr,
        "d": d_arr,
        "w": w_arr,
        "b": b_arr,
        "batch_jobs": batch_jobs,
    }
