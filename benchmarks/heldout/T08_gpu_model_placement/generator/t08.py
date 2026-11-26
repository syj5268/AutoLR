import random

import gurobipy as gp
from gurobipy import GRB


LAYER_MEM_GB = 1.65
TOKEN_BYTES = 4
ACT_BYTES = 16 * 1024

GPU_TYPES = ["A100", "L4", "T4"]
GPU_VRAM = {"A100": 40.0, "L4": 24.0, "T4": 16.0}
GPU_TAU = {"A100": 3000.0, "L4": 2000.0, "T4": 1000.0}

SRC, SNK = "source", "sink"
COORD_REGION = 0


def generate_instance(seed=5, n_layers=24,
                      node_types=("A100", "L4", "T4", "T4", "L4", "T4"),
                      node_regions=(0, 1, 1, 1, 2, 2),
                      partial_inference=True):
    py = random.Random(seed)

    L = n_layers
    node_type = list(node_types)
    node_region = list(node_regions)
    C = list(range(len(node_type)))

    k = {i: int(0.5 * GPU_VRAM[node_type[i]] / LAYER_MEM_GB) for i in C}
    tau = {i: GPU_TAU[node_type[i]] * py.uniform(0.9, 1.1) for i in C}
    T = {(i, j): tau[i] / j for i in C for j in range(1, k[i] + 1)}

    def bandwidth_bps(r1, r2):
        if r1 == r2:
            return 10e9 * py.uniform(0.9, 1.1)
        return py.uniform(50e6, 200e6)

    S = {}
    for i in C:
        S[SRC, i] = bandwidth_bps(COORD_REGION, node_region[i]) / 8 / TOKEN_BYTES
        S[i, SNK] = bandwidth_bps(node_region[i], COORD_REGION) / 8 / TOKEN_BYTES
    for i in C:
        for j in C:
            if i != j:
                S[i, j] = bandwidth_bps(node_region[i], node_region[j]) / 8 / ACT_BYTES

    E = list(S.keys())
    E_cc = [(i, j) for (i, j) in E if i != SRC and j != SNK]

    assert sum(k.values()) >= L, "instance infeasible: sum_i k_i < L"

    return {
        "L": L, "C": C, "k": k, "tau": tau, "T": T, "S": S, "E": E, "E_cc": E_cc,
        "node_type": node_type, "node_region": node_region,
        "partial_inference": partial_inference,
        "upper_bound": sum(tau.values()) / L,
        "seed": seed, "n_layers": n_layers,
    }


def to_arrays(data: dict) -> dict:
    import numpy as np

    C, k = data["C"], data["k"]
    k_max = max(k.values())
    T = np.zeros((len(C), k_max), dtype=np.float64)
    for (i, j), v in data["T"].items():
        T[i, j - 1] = v
    S_cc = np.zeros((len(C), len(C)), dtype=np.float64)
    for i in C:
        for j in C:
            if i != j:
                S_cc[i, j] = data["S"][i, j]

    return {
        "n_layers":          np.int32(data["L"]),
        "partial_inference": np.int8(1 if data["partial_inference"] else 0),
        "node_type":   np.array([GPU_TYPES.index(t) for t in data["node_type"]], dtype=np.int32),
        "node_region": np.array(data["node_region"], dtype=np.int32),
        "k":     np.array([k[i] for i in C], dtype=np.int32),
        "T":     T,
        "S_src": np.array([data["S"][SRC, i] for i in C], dtype=np.float64),
        "S_snk": np.array([data["S"][i, SNK] for i in C], dtype=np.float64),
        "S_cc":  S_cc,
    }


def build_and_solve(data, time_limit=300, callback=None):
    L, C, k, T, S = data["L"], data["C"], data["k"], data["T"], data["S"]
    E, E_cc = data["E"], data["E_cc"]
    partial_inference = data["partial_inference"]

    m = gp.Model("Helix_model_placement")
    m.setParam("OutputFlag", 0)
    m.setParam("TimeLimit", time_limit)

    s = m.addVars(C, vtype=GRB.INTEGER, lb=0, ub=L - 1, name="s")
    b = m.addVars([(i, j) for i in C for j in range(1, k[i] + 1)], vtype=GRB.BINARY, name="b")
    f = m.addVars(E, lb=0.0, name="f")
    d = m.addVars(E, vtype=GRB.BINARY, name="d")
    if partial_inference:
        cond1 = m.addVars(E_cc, vtype=GRB.BINARY, name="cond1")
        cond2 = m.addVars(E_cc, vtype=GRB.BINARY, name="cond2")

    e = {i: s[i] + gp.quicksum(j * b[i, j] for j in range(1, k[i] + 1)) for i in C}

    m.setObjective(gp.quicksum(f[SRC, i] for i in C), GRB.MAXIMIZE)

    in_edges = {i: [(u, v) for (u, v) in E if v == i] for i in C}
    out_edges = {i: [(u, v) for (u, v) in E if u == i] for i in C}

    for i in C:
        m.addConstr(gp.quicksum(b[i, j] for j in range(1, k[i] + 1)) == 1, name=f"C1a_{i}")
        m.addConstr(e[i] <= L, name=f"C1b_{i}")
        m.addConstr(gp.quicksum(f[a] for a in in_edges[i]) == gp.quicksum(f[a] for a in out_edges[i]),
                    name=f"C2_{i}")
        m.addConstr(gp.quicksum(f[a] for a in in_edges[i])
                    <= gp.quicksum(b[i, j] * T[i, j] for j in range(1, k[i] + 1)), name=f"C3_{i}")
        m.addConstr(s[i] <= L * (1 - d[SRC, i]), name=f"C4a_{i}")
        m.addConstr(L * d[i, SNK] <= e[i], name=f"C4b_{i}")

    for (i, j) in E_cc:
        if partial_inference:
            m.addConstr((L + 1) * (1 - cond1[i, j]) >= s[j] - e[i], name=f"C4c_{i}_{j}")
            m.addConstr(e[j] - e[i] >= 1 - (L + 1) * (1 - cond2[i, j]), name=f"C4d_{i}_{j}")
            m.addConstr(d[i, j] <= 0.5 * cond1[i, j] + 0.5 * cond2[i, j], name=f"C4e_{i}_{j}")
        else:
            m.addConstr(L * d[i, j] <= L + s[j] - e[i], name=f"C4npA_{i}_{j}")
            m.addConstr(L * d[i, j] <= L - s[j] + e[i], name=f"C4npB_{i}_{j}")

    for a in E:
        m.addConstr(f[a] <= d[a] * S[a], name=f"C5_{a[0]}_{a[1]}")

    m.optimize(callback)

    return m, {"s": s, "b": b, "f": f, "d": d}
