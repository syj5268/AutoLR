import math

import numpy as np
import gurobipy as gp
from gurobipy import GRB
from sklearn.cluster import KMeans


V_TRUCK     = 40.0
KM_PER_UNIT = 10.0 / 1000.0
P_DRONE     = 1000.0


def generate_instance(seed=7, nc=10, n1=4, n2=3, fleet=2, v_d=60.0):
    rng = np.random.default_rng(seed)

    n = n1 + n2
    P = P_DRONE
    Q = 12500.0 if fleet == 1 else 3500.0

    R_area = 1000.0
    radii = [110, 120, 130, 140, 150]
    n_vict = {110: 80, 120: 90, 130: 100, 140: 120, 150: 130}
    victims, vdem = [], []
    for _ in range(nc):
        rr = 850.0 * math.sqrt(rng.uniform())
        th = rng.uniform(0, 2 * math.pi)
        cx, cy = rr * math.cos(th), rr * math.sin(th)
        rad = radii[rng.integers(len(radii))]
        for _ in range(n_vict[rad]):
            r2 = rad * math.sqrt(rng.uniform())
            t2 = rng.uniform(0, 2 * math.pi)
            victims.append((cx + r2 * math.cos(t2), cy + r2 * math.sin(t2)))
            vdem.append(rng.uniform(0, 25))
    victims = np.array(victims)
    vdem = np.array(vdem)

    depot = (R_area + rng.uniform(2000, 3000), rng.uniform(-500, 500))
    phi = math.atan2(depot[1], depot[0])

    sat = []
    for radius, cnt in ((1000.0, n1), (1200.0, n2)):
        for _ in range(cnt):
            ang = phi + math.radians(rng.uniform(-75, 75))
            sat.append((radius * math.cos(ang), radius * math.sin(ang)))

    km = KMeans(n_clusters=n, n_init=10, random_state=0).fit(victims)
    cent = km.cluster_centers_
    Vs = list(range(1, n + 1))
    M = list(range(1, n + 1))
    d = {j: float(vdem[km.labels_ == (j - 1)].sum()) for j in M}
    mu = {j: tuple(cent[j - 1]) for j in M}

    v_start, v_end = 0, n + 1
    coord = {v_start: depot, v_end: depot}
    for i in Vs:
        coord[i] = sat[i - 1]
    V = [v_start] + Vs + [v_end]

    D = sum(d.values())

    U = 1
    while (D / n) / (U * P) > 0.45 or max(d.values()) > U * P:
        U += 1

    def packable(k):
        items = sorted(d.values(), reverse=True)
        loads = [0.0] * k

        def rec(idx):
            if idx == len(items):
                return all(l > 0 for l in loads)
            if sum(1 for l in loads if l == 0) > len(items) - idx:
                return False
            seen = set()
            for b in range(k):
                if loads[b] in seen or loads[b] + items[idx] > Q:
                    continue
                seen.add(loads[b])
                loads[b] += items[idx]
                if rec(idx + 1):
                    return True
                loads[b] -= items[idx]
            return False
        return rec(0)

    Kn = max(1, math.ceil(D / (0.82 * Q)))
    while Kn <= n and not packable(Kn):
        Kn += 1
    assert Kn <= n, "instance infeasible: demands cannot be packed into <= n trucks"
    K = list(range(1, Kn + 1))

    E1 = [(i, j) for i in V for j in V if i != j]
    E2 = [(i, j) for i in Vs for j in M]
    t = {}
    for (i, j) in E1:
        man = abs(coord[i][0] - coord[j][0]) + abs(coord[i][1] - coord[j][1])
        for k in K:
            t[i, j, k] = man * KM_PER_UNIT / V_TRUCK
    tprime = {}
    for (i, j) in E2:
        euc = math.hypot(coord[i][0] - mu[j][0], coord[i][1] - mu[j][1])
        tprime[i, j] = euc * KM_PER_UNIT / v_d

    H = (n + 1) * max(t.values()) + sum(2 * max(tprime[i, j] for j in M) for i in Vs)

    return {
        "n": n, "V": V, "Vs": Vs, "M": M, "K": K, "E1": E1, "E2": E2,
        "v_start": v_start, "v_end": v_end,
        "U": U, "P": P, "Q": Q, "d": d, "t": t, "tprime": tprime, "H": H, "D": D,
        "coord": coord, "mu": mu,
        "n_victims": len(vdem),
        "seed": seed,
        "nc": nc, "n1": n1, "n2": n2, "fleet": fleet, "v_d": v_d,
    }


def to_arrays(data: dict) -> dict:
    V  = data["V"]
    Vs = data["Vs"]
    M  = data["M"]
    k0 = data["K"][0]

    return {
        "n":        np.int32(data["n"]),
        "n_trucks": np.int32(len(data["K"])),
        "U":        np.int32(data["U"]),
        "P":        np.float64(data["P"]),
        "Q":        np.float64(data["Q"]),
        "H":        np.float64(data["H"]),
        "nc":       np.int32(data["nc"]),
        "n1":       np.int32(data["n1"]),
        "n2":       np.int32(data["n2"]),
        "fleet":    np.int32(data["fleet"]),
        "v_d":      np.float64(data["v_d"]),
        "d": np.array([data["d"][j] for j in M], dtype=np.float64),
        "t": np.array([[data["t"][i, j, k0] if i != j else 0.0 for j in V] for i in V],
                      dtype=np.float64),
        "tprime": np.array([[data["tprime"][i, j] for j in M] for i in Vs], dtype=np.float64),
    }


def build_and_solve(data, time_limit=300, callback=None):
    V, Vs, M, K = data["V"], data["Vs"], data["M"], data["K"]
    E1          = data["E1"]
    v0, vend    = data["v_start"], data["v_end"]
    U, P, Q     = data["U"], data["P"], data["Q"]
    d           = data["d"]
    t           = data["t"]
    tprime      = data["tprime"]
    H           = data["H"]

    m = gp.Model("2E_CTVRP")
    m.setParam("OutputFlag", 0)
    m.setParam("TimeLimit", time_limit)
    m.setParam("MIPGap", 0.0)

    x = m.addVars([(i, j, k) for (i, j) in E1 for k in K], vtype=GRB.BINARY, name="x")
    y = m.addVars(Vs, K, vtype=GRB.BINARY, name="y")
    z = m.addVars(Vs, M, vtype=GRB.BINARY, name="z")
    delta = m.addVars(Vs, M, K, vtype=GRB.BINARY, name="delta")
    a = m.addVars(V, K, lb=0.0, name="a")
    w = m.addVars(Vs, lb=0.0, name="w")

    def w_of(i):
        return 0.0 if i == v0 else w[i]

    m.setObjective(gp.quicksum(a[i, k] for k in K for i in V if i != v0), GRB.MINIMIZE)

    m.addConstrs((gp.quicksum(x[i, v0, k] for i in Vs) == 0 for k in K), name="c2a")
    m.addConstrs((gp.quicksum(x[v0, j, k] for j in Vs) == 1 for k in K), name="c2b")
    m.addConstrs((gp.quicksum(x[i, vend, k] for i in Vs) == 1 for k in K), name="c3a")
    m.addConstrs((gp.quicksum(x[vend, j, k] for j in Vs) == 0 for k in K), name="c3b")
    m.addConstrs((gp.quicksum(x[i, j, k] for k in K for j in V if j != i) == 1 for i in Vs),
                 name="c4")
    m.addConstrs((gp.quicksum(x[i, j, k] for i in V if i != j)
                  == gp.quicksum(x[j, i, k] for i in V if i != j) for j in Vs for k in K),
                 name="c5")
    m.addConstrs((gp.quicksum(x[i, j, k] for i in V if i != j) == y[j, k]
                  for j in Vs for k in K), name="c6")
    m.addConstrs((z[i, j] <= gp.quicksum(y[i, k] for k in K) for i in Vs for j in M), name="c7")
    m.addConstrs((gp.quicksum(z[i, j] for j in M) == gp.quicksum(y[i, k] for k in K)
                  for i in Vs), name="c8")
    m.addConstrs((gp.quicksum(z[i, j] for i in Vs) == 1 for j in M), name="c9")
    m.addConstrs((delta[i, j, k] <= y[i, k] for i in Vs for j in M for k in K), name="c10a")
    m.addConstrs((delta[i, j, k] <= z[i, j] for i in Vs for j in M for k in K), name="c10b")
    m.addConstrs((delta[i, j, k] >= y[i, k] + z[i, j] - 1 for i in Vs for j in M for k in K),
                 name="c10c")
    m.addConstrs((gp.quicksum(d[j] * delta[i, j, k] for i in Vs for j in M) <= Q for k in K),
                 name="c10d")
    m.addConstrs((gp.quicksum(d[j] * z[i, j] for j in M) <= U * P for i in Vs), name="c11")
    m.addConstrs((a[j, k] >= a[i, k] + w_of(i) + t[i, j, k] - H * (1 - x[i, j, k])
                  for i in V if i != vend for j in V if j != v0 and j != i for k in K),
                 name="c12")
    m.addConstrs((a[i, k] <= H * y[i, k] for i in Vs for k in K), name="c13a")
    m.addConstrs((a[v0, k] == 0 for k in K), name="c13b")
    m.addConstrs((w[i] >= 2 * tprime[i, j] * z[i, j] for i in Vs for j in M), name="c14")

    m.optimize(callback)

    return m, {"x": x, "y": y, "z": z, "delta": delta, "a": a, "w": w}
