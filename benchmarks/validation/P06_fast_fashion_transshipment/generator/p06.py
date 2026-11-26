import math
import random

from gurobipy import GRB, Model, quicksum

TIGHTNESS_LEVELS = {
    "high":   2 / 3,
    "medium": 1 / 2,
    "low":    1 / 3,
}


def _solve_unconstrained(I, P, K, r, c, h, s, d):
    max_outbound = {i: 0.0 for i in I}
    connections  = {i: set() for i in I}

    for p in P:
        for k in K[p]:
            m = Model(f"unc_{p}_{k}")
            m.Params.OutputFlag = 0

            x = m.addVars(I, I, lb=0.0, name="x")
            z = m.addVars(I, lb=0.0, name="z")
            w = m.addVars(I, lb=0.0, name="w")

            m.setObjective(
                quicksum(r[p] * z[i] for i in I)
                - quicksum(c[p] * x[i, j] for i in I for j in I if j != i)
                - quicksum(h[p] * (w[i] - z[i]) for i in I),
                GRB.MAXIMIZE,
            )

            for i in I:
                m.addConstr(quicksum(x[i, j] for j in I) <= s[i, p, k])
                m.addConstr(z[i] <= quicksum(x[j, i] for j in I))
                m.addConstr(z[i] <= d[i, p, k])
                m.addConstr(w[i] == quicksum(x[j, i] for j in I))

            m.optimize()

            if m.Status == GRB.OPTIMAL:
                for i in I:
                    for j in I:
                        if j != i and x[i, j].X > 1e-6:
                            max_outbound[i] += x[i, j].X
                            connections[i].add(j)
            else:
                for i in I:
                    max_outbound[i] += s[i, p, k]
                    connections[i].update(j for j in I if j != i)

    return max_outbound, {i: len(connections[i]) for i in I}


def generate_instance(seed=0, tightness="medium", n_stores=50, n_products=100, n_sizes=5,
                      outbound_fraction=None, connection_fraction=None, holding_cost_scale=1.0):
    random.seed(seed)

    if isinstance(tightness, str):
        fraction = TIGHTNESS_LEVELS[tightness]
    else:
        fraction = float(tightness)
    frac_A = fraction if outbound_fraction   is None else float(outbound_fraction)
    frac_B = fraction if connection_fraction is None else float(connection_fraction)

    I = list(range(n_stores))
    P = list(range(n_products))
    K = {p: list(range(n_sizes)) for p in P}

    r = {p: random.uniform(20, 50)   for p in P}
    c = {p: random.uniform(0.4, 1.5) for p in P}
    h = {p: 0.005 * r[p]             for p in P}

    s = {}
    d = {}
    for i in I:
        for p in P:
            for k in K[p]:
                s[i, p, k] = random.randint(0, 10)
                d[i, p, k] = random.randint(0, 10)

    max_outbound, max_connections = _solve_unconstrained(I, P, K, r, c, h, s, d)

    A = {i: math.floor(max_outbound[i]   * frac_A) for i in I}
    B = {i: math.floor(max_connections[i] * frac_B) for i in I}

    h = {p: h[p] * holding_cost_scale for p in P}

    return {"I": I, "P": P, "K": K, "r": r, "c": c, "h": h, "s": s, "d": d, "A": A, "B": B}


def build_model(data):
    I, P, K = data["I"], data["P"], data["K"]
    r, c, h = data["r"], data["c"], data["h"]
    s, d    = data["s"], data["d"]
    A, B    = data["A"], data["B"]

    m = Model("P06")

    x = m.addVars(I, I, P, vtype=GRB.BINARY, name="x")
    y = m.addVars(((i, j) for i in I for j in I if i != j), vtype=GRB.BINARY, name="y")
    z = m.addVars(((i, p, k) for i in I for p in P for k in K[p]), lb=0.0, name="z")
    w = m.addVars(((i, p, k) for i in I for p in P for k in K[p]), lb=0.0, name="w")

    m.setObjective(
        quicksum(r[p] * z[i, p, k] for i in I for p in P for k in K[p])
        - quicksum(c[p] * s[i, p, k] * x[i, j, p]
                   for i in I for j in I if j != i for p in P for k in K[p])
        - quicksum(h[p] * (w[i, p, k] - z[i, p, k]) for i in I for p in P for k in K[p]),
        GRB.MAXIMIZE,
    )

    for i in I:
        for p in P:
            for k in K[p]:
                m.addConstr(
                    z[i, p, k] <= quicksum(s[j, p, k] * x[j, i, p] for j in I),
                    name=f"c4b_{i}_{p}_{k}",
                )
                m.addConstr(z[i, p, k] <= d[i, p, k], name=f"c4c_{i}_{p}_{k}")
                m.addConstr(
                    w[i, p, k] == quicksum(x[j, i, p] * s[j, p, k] for j in I),
                    name=f"c4d_{i}_{p}_{k}",
                )

    for i in I:
        for p in P:
            m.addConstr(quicksum(x[i, j, p] for j in I) == 1, name=f"c4e_{i}_{p}")

    for i in I:
        m.addConstr(
            quicksum(s[i, p, k] * x[i, j, p]
                     for j in I if j != i for p in P for k in K[p]) <= A[i],
            name=f"c4f_{i}",
        )
        m.addConstr(
            quicksum(y[i, j] for j in I if j != i) <= B[i],
            name=f"c4g_{i}",
        )

    for i in I:
        for j in I:
            if j != i:
                for p in P:
                    m.addConstr(x[i, j, p] <= y[i, j], name=f"c4h_{i}_{j}_{p}")

    return m, {"x": x, "y": y, "z": z, "w": w}


def to_arrays(data: dict) -> dict:
    import numpy as np

    I, P, K = data["I"], data["P"], data["K"]
    n_sizes = len(K[P[0]])

    return {
        "n_stores":          np.int32(len(I)),
        "n_products":        np.int32(len(P)),
        "n_sizes":           np.int32(n_sizes),
        "r": np.array([data["r"][p]   for p in P], dtype=np.float64),
        "c": np.array([data["c"][p]   for p in P], dtype=np.float64),
        "h": np.array([data["h"][p]   for p in P], dtype=np.float64),
        "A": np.array([data["A"][i]   for i in I], dtype=np.float64),
        "B": np.array([data["B"][i]   for i in I], dtype=np.int32),
        "s": np.array([[[data["s"][i, p, k] for k in K[p]] for p in P] for i in I],
                      dtype=np.int32),
        "d": np.array([[[data["d"][i, p, k] for k in K[p]] for p in P] for i in I],
                      dtype=np.int32),
    }


def build_and_solve(data):
    m, vars_dict = build_model(data)
    m.optimize()
    return m, vars_dict
