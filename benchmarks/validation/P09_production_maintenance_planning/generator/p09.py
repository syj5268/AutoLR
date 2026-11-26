import random

import gurobipy as gp
from gurobipy import GRB


def generate_instance(n_items=6, N=15, tightness=0.95, shortage_class='I1', seed=0,
                      setup_cost=30.0, production_cost=10.0, holding_cost=5.0):
    random.seed(seed)

    P = list(range(1, n_items + 1))
    H = list(range(1, N + 1))

    tau = 1
    T = N * tau

    NB_table = {
        1: 0.0157, 2: 0.1095, 3: 0.2970, 4: 0.5782, 5: 0.9532,
        6: 1.4220, 7: 1.9845, 8: 2.6407, 9: 3.3907, 10: 4.2345,
        11: 5.1720, 12: 6.2032, 13: 7.3282, 14: 8.5470, 15: 9.8595,
        16: 11.2657, 17: 12.7657, 18: 14.3595, 19: 16.0470, 20: 17.8282,
        21: 19.7032, 22: 21.6720, 23: 23.7345, 24: 25.8907, 25: 28.1407,
        26: 30.4845, 27: 32.9220, 28: 35.4532, 29: 38.0782, 30: 40.7970
    }
    
    def NB(t):
        if t <= 0: return 0.0
        return NB_table.get(t, 40.7970)

    C_p = 28.0
    C_r = 35.0

    best_CM = float('inf')
    n_star = 1
    for t in range(1, min(N, 30) + 1):
        CM_t = (C_p + C_r * NB(t)) / t
        if CM_t < best_CM:
            best_CM = CM_t
            n_star = t

    T_PM = n_star * tau
    k = int((n_star - 1) / 2)
    NPM = int((T - (k + 1) * tau) / T_PM)

    d = {}
    f = {}
    p_cost = {}
    h = {}
    phi = {}
    rho = {i: 1.0 for i in P}

    if shortage_class == 'I1':
        phi_min, phi_max = 20.0, 60.0
    elif shortage_class == 'I2':
        phi_min, phi_max = 20.0, 100.0
    else:
        phi_min, phi_max = 20.0, 140.0

    for i in P:
        for t in H:
            d[i, t] = random.randint(20, 100)
            f[i, t] = float(setup_cost)
            p_cost[i, t] = float(production_cost)
            h[i, t] = float(holding_cost)
            phi[i, t] = random.uniform(phi_min, phi_max)

    K = {}
    delta_p = {}
    delta_r = {}
    delta_pr = {}
    C_pr = {}

    for t in H:
        expected_load = sum(rho[i] * d[i, t] for i in P)
        K[t] = expected_load / tightness

        delta_p[t] = 0.067 * K[t]
        delta_r[t] = 0.33 * K[t]

        delta_pr[t] = delta_p[t] + delta_r[t] * NB(1)
        C_pr[t] = C_p + C_r * NB(1)

    return {
        "P": P,
        "H": H,
        "N": N,
        "tau": tau,
        "T": T,
        "n_star": n_star,
        "T_PM": T_PM,
        "k": k,
        "NPM": NPM,
        "d": d,
        "K": K,
        "f": f,
        "p_cost": p_cost,
        "h": h,
        "phi": phi,
        "C_r": C_r,
        "C_p": C_p,
        "rho": rho,
        "delta_p": delta_p,
        "delta_r": delta_r,
        "delta_pr": delta_pr,
        "C_pr": C_pr,
        "NB_func": NB
    }

def build_model(data):
    P = data["P"]
    H = data["H"]
    N = data["N"]
    k = data["k"]
    NPM = data["NPM"]
    n_star = data["n_star"]

    d = data["d"]
    K = data["K"]
    f = data["f"]
    p_cost = data["p_cost"]
    h = data["h"]
    phi = data["phi"]
    C_r = data["C_r"]
    rho = data["rho"]
    delta_r = data["delta_r"]
    delta_pr = data["delta_pr"]
    C_pr = data["C_pr"]
    NB = data["NB_func"]

    model = gp.Model("Integrated_production_and_maintenance_planning")

    y = model.addVars(P, H, vtype=GRB.BINARY, name="y")
    x = model.addVars(P, H, lb=0.0, vtype=GRB.CONTINUOUS, name="x")
    I = model.addVars(P, H, lb=0.0, vtype=GRB.CONTINUOUS, name="I")
    rvar = model.addVars(P, H, lb=0.0, vtype=GRB.CONTINUOUS, name="r")
    alpha = model.addVars(H, vtype=GRB.BINARY, name="alpha")

    z_index = [(j, t) for t in H for j in range(1, t)]
    z = model.addVars(z_index, vtype=GRB.BINARY, name="z")

    obj_prod = gp.quicksum(
        f[i, t] * y[i, t]
        + p_cost[i, t] * x[i, t]
        + h[i, t] * I[i, t]
        + phi[i, t] * rvar[i, t]
        for i in P for t in H
    )

    obj_maint = gp.quicksum(
        C_pr[t] * alpha[t]
        + C_r
        * gp.quicksum(NB(t - j + 1) * z[j, t] for j in range(1, t))
        for t in range(2, N + 1)
    ) + C_pr[1] * alpha[1]

    model.setObjective(obj_prod + obj_maint, GRB.MINIMIZE)

    for i in P:
        model.addConstr(
            x[i, 1] + rvar[i, 1] - I[i, 1] == d[i, 1],
            name=f"bal_{i}_1",
        )
        for t in range(2, N + 1):
            model.addConstr(
                x[i, t] + rvar[i, t] + I[i, t - 1] - I[i, t] == d[i, t],
                name=f"bal_{i}_{t}",
            )

    for t in range(2, N + 1):
        model.addConstr(
            gp.quicksum(rho[i] * x[i, t] for i in P)
            + delta_pr[t] * alpha[t]
            + delta_r[t]
            * gp.quicksum(NB(t - j + 1) * z[j, t] for j in range(1, t))
            <= K[t],
            name=f"cap_{t}",
        )

    model.addConstr(
        gp.quicksum(rho[i] * x[i, 1] for i in P) + delta_pr[1] * alpha[1] <= K[1],
        name="cap_1",
    )

    for i in P:
        for t in H:
            M_it = sum(d[i, kk] for kk in range(t, N + 1))
            model.addConstr(x[i, t] <= M_it * y[i, t], name=f"setup_link_{i}_{t}")

    for i in P:
        for t in H:
            model.addConstr(rvar[i, t] <= d[i, t], name=f"shortage_{i}_{t}")

    for p_idx in range(1, NPM + 1):
        lb = p_idx * n_star + 1 - k
        ub = p_idx * n_star + 1 + k
        model.addConstr(
            gp.quicksum(alpha[t] for t in range(lb, ub + 1)) == 1,
            name=f"pm_window_{p_idx}",
        )

    for t in range(2, N + 1):
        model.addConstr(alpha[t] + alpha[t - 1] <= 1, name=f"no_consecutive_pm_{t}")

    for t in H:
        for j in range(1, t):
            for kk in range(j + 1, t + 1):
                model.addConstr(z[j, t] <= 1 - alpha[kk], name=f"z_up1_{j}_{t}_{kk}")

    for t in H:
        for j in range(1, t):
            model.addConstr(z[j, t] <= alpha[j], name=f"z_up2_{j}_{t}")

    for t in H:
        for j in range(1, t):
            model.addConstr(
                z[j, t]
                >= gp.quicksum(1 - alpha[kk] for kk in range(j + 1, t + 1))
                + alpha[j]
                - (t - j),
                name=f"z_low_{j}_{t}",
            )

    model.addConstr(alpha[1] == 1, name="alpha1_fixed")

    return model, {
        "y": y,
        "x": x,
        "I": I,
        "r": rvar,
        "alpha": alpha,
        "z": z,
    }


def build_and_solve(data):
    m, vars_dict = build_model(data)
    m.optimize()
    return m, vars_dict


def to_arrays(data: dict) -> dict:
    import numpy as np

    P = data["P"]
    H = data["H"]
    N = int(data["N"])
    n_items = len(P)

    rho_arr = np.array([data["rho"][i] for i in P], dtype=np.float64)
    K_arr = np.array([data["K"][t] for t in H], dtype=np.float64)
    delta_p_arr = np.array([data["delta_p"][t] for t in H], dtype=np.float64)
    delta_r_arr = np.array([data["delta_r"][t] for t in H], dtype=np.float64)
    delta_pr_arr = np.array([data["delta_pr"][t] for t in H], dtype=np.float64)
    C_pr_arr = np.array([data["C_pr"][t] for t in H], dtype=np.float64)

    d_arr = np.array([[data["d"][i, t] for t in H] for i in P], dtype=np.int32)
    f_arr = np.array([[data["f"][i, t] for t in H] for i in P], dtype=np.float64)
    p_cost_arr = np.array([[data["p_cost"][i, t] for t in H] for i in P], dtype=np.float64)
    h_arr = np.array([[data["h"][i, t] for t in H] for i in P], dtype=np.float64)
    phi_arr = np.array([[data["phi"][i, t] for t in H] for i in P], dtype=np.float64)

    NB_arr = np.zeros(N + 2, dtype=np.float64)
    for t in range(1, N + 2):
        NB_arr[t] = data["NB_func"](t)

    return {
        "n_items": np.int32(n_items),
        "N": np.int32(N),
        "tau": np.int32(data["tau"]),
        "T": np.int32(data["T"]),
        "n_star": np.int32(data["n_star"]),
        "T_PM": np.int32(data["T_PM"]),
        "k": np.int32(data["k"]),
        "NPM": np.int32(data["NPM"]),
        "C_r": np.float64(data["C_r"]),
        "C_p": np.float64(data["C_p"]),
        "rho": rho_arr,
        "K": K_arr,
        "delta_p": delta_p_arr,
        "delta_r": delta_r_arr,
        "delta_pr": delta_pr_arr,
        "C_pr": C_pr_arr,
        "d": d_arr,
        "f": f_arr,
        "p_cost": p_cost_arr,
        "h": h_arr,
        "phi": phi_arr,
        "NB_arr": NB_arr,
    }
