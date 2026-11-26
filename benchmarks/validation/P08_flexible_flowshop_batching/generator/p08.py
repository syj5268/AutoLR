import math
import random

from gurobipy import Model, GRB, quicksum

def generate_instance(seed=0, n=25, n_b=3, M=2, buffer_type=1):
    random.seed(seed)
    
    N = list(range(1, n + 1))
    K = list(range(1, n_b + 1))
    
    jobs = N[:]
    random.shuffle(jobs)
    cut_positions = sorted(random.sample(range(1, n), n_b - 1))
    parts = []
    prev = 0
    for cp in cut_positions:
        parts.append(jobs[prev:cp])
        prev = cp
    parts.append(jobs[prev:])
    
    N_k = {k: parts[k - 1] for k in K}
    
    p = {i: random.randint(1, 10) for i in N}
    rho = {k: random.randint(1, 10) for k in K}
    
    b = {k: random.randint(100, 1000) for k in K}
    
    w = {k: random.uniform(0.01, 2.0) for k in K}
    
    d = {
        k: random.randint(rho[k] + 10, 2 * (rho[k] + 10))
        for k in K
    }
    
    b_max = max(b.values())
    B = buffer_type * b_max
    
    sum_rho = sum(rho[k] for k in K)
    sum_p = sum(p[i] for i in N)
    sum_max_p = sum(max(p[i] for i in N_k[k]) for k in K)
    
    T_upper_bound = sum_rho + (sum_p / M) + (1 - 1/M) * sum_max_p
    T = math.ceil(T_upper_bound)
    TIME = list(range(T))
    
    job_to_batch = {}
    for k in K:
        for i in N_k[k]:
            job_to_batch[i] = k
            
    data = {
        "seed": seed,
        "n": n,
        "n_b": n_b,
        "M": M,
        "B": B,
        "T": T,
        "N": N,
        "K": K,
        "TIME": TIME,
        "N_k": N_k,
        "p": p,
        "rho": rho,
        "b": b,
        "d": d,
        "w": w,
        "job_to_batch": job_to_batch,
    }
    return data

def build_model(data):
    model = Model("P08")

    N = data["N"]
    K = data["K"]
    TIME = data["TIME"]
    M = data["M"]
    B = data["B"]
    p = data["p"]
    rho = data["rho"]
    b = data["b"]
    d = data["d"]
    w = data["w"]
    N_k = data["N_k"]

    x = model.addVars(N, TIME, vtype=GRB.BINARY, name="x")
    y = model.addVars(K, TIME, vtype=GRB.BINARY, name="y")
    z = model.addVars(K, TIME, vtype=GRB.BINARY, name="z")
    Tard = model.addVars(K, lb=0.0, vtype=GRB.CONTINUOUS, name="Tard")

    model.setObjective(quicksum(w[k] * Tard[k] for k in K), GRB.MINIMIZE)

    for i in N:
        model.addConstr(quicksum(x[i, t] for t in TIME) == 1)

    for t in TIME:
        model.addConstr(
            quicksum(x[i, tau] for i in N for tau in range(max(0, t - p[i] + 1), t + 1)) <= M
        )

    for k in K:
        Nk_size = len(N_k[k])
        for t in TIME:
            model.addConstr(
                quicksum(x[i, tau] for i in N_k[k] for tau in range(0, t + 1)) - z[k, t] * Nk_size <= 0
            )
            model.addConstr(
                quicksum(x[i, tau] for i in N_k[k] for tau in range(0, t + 1)) - z[k, t] >= 0
            )

    for k in K:
        for i in N_k[k]:
            model.addConstr(quicksum(t * (y[k, t] - x[i, t]) for t in TIME) >= p[i])

    for t in TIME:
        model.addConstr(
            quicksum(b[k] * (z[k, t] - quicksum(y[k, tau] for tau in range(0, t - rho[k] + 1))) for k in K) <= B
        )
        model.addConstr(
            quicksum(y[k, tau] for k in K for tau in range(max(0, t - rho[k] + 1), t + 1)) <= 1
        )

    for k in K:
        model.addConstr(quicksum(y[k, t] for t in TIME) == 1)
        model.addConstr(Tard[k] >= quicksum(t * y[k, t] for t in TIME) + rho[k] - d[k])

    return model, {"x": x, "y": y, "z": z, "Tard": Tard}

def build_and_solve(data):
    m, vars_dict = build_model(data)
    m.optimize()
    return m, vars_dict

def to_arrays(data: dict) -> dict:
    import numpy as np

    N = data["N"]
    K = data["K"]

    p_arr = np.array([data["p"][i] for i in N], dtype=np.int32)
    rho_arr = np.array([data["rho"][k] for k in K], dtype=np.int32)
    b_arr = np.array([data["b"][k] for k in K], dtype=np.int32)
    d_arr = np.array([data["d"][k] for k in K], dtype=np.int32)
    w_arr = np.array([data["w"][k] for k in K], dtype=np.float64)

    batch_jobs = np.zeros((data["n_b"], data["n"]), dtype=np.int32)
    for k in K:
        for i in data["N_k"][k]:
            batch_jobs[k - 1, i - 1] = 1

    return {
        "n": np.int32(data["n"]),
        "n_b": np.int32(data["n_b"]),
        "M": np.int32(data["M"]),
        "B": np.int32(data["B"]),
        "T": np.int32(data["T"]),
        "p": p_arr,
        "rho": rho_arr,
        "b": b_arr,
        "d": d_arr,
        "w": w_arr,
        "batch_jobs": batch_jobs,
    }
