import itertools
import math
import random

import gurobipy as gp
from gurobipy import GRB


def generate_instance(seed=4, n_nodes=10, n_boxes=20):
    py = random.Random(seed)

    coords = set()
    while len(coords) < n_nodes:
        coords.add((py.randint(0, 100), py.randint(0, 100)))
    coords = list(coords)
    py.shuffle(coords)

    n_F = max(2, int(0.2 * n_nodes))
    n_O = py.randint(2, n_nodes - n_F - 2)
    n_D = n_nodes - n_F - n_O
    O = [f"o{i}" for i in range(n_O)]
    F = [f"f{i}" for i in range(n_F)]
    D = [f"d{i}" for i in range(n_D)]
    pos = dict(zip(O + F + D, coords))


    def distance(a, b):
        return math.hypot(pos[a][0] - pos[b][0], pos[a][1] - pos[b][1])


    t = {(o, f): distance(o, f) for o in O for f in F}
    t.update({(f, d): distance(f, d) for f in F for d in D})
    c = dict(t)

    min_dist = min(distance(a, b) for a, b in itertools.combinations(O + F + D, 2))
    UT_val = ST_val = LT_val = min_dist / 3.0

    AXES = [0, 1, 2]
    L = {0: 587, 1: 233, 2: 220}
    box_types = [tuple(py.randint(math.ceil(0.2 * L[a]), math.floor(0.5 * L[a])) for a in AXES)
                 for _ in range(3)]
    B = list(range(n_boxes))
    ell = {}
    for i in B:
        bt = py.choice(box_types)
        for a in AXES:
            ell[i, a] = bt[a]

    sup_of = {}
    dest_of = {}
    perm = B[:]
    py.shuffle(perm)
    for idx, o in enumerate(O):
        sup_of[perm[idx]] = o
    for i in B:
        if i not in sup_of:
            sup_of[i] = py.choice(O)
    py.shuffle(perm)
    for idx, d in enumerate(D):
        dest_of[perm[idx]] = d
    for i in B:
        if i not in dest_of:
            dest_of[i] = py.choice(D)
    B_d = {d: [i for i in B if dest_of[i] == d] for d in D}

    K_o = {}
    B_k = {}
    sup_of_k = {}
    for o in O:
        boxes = [i for i in B if sup_of[i] == o]
        py.shuffle(boxes)
        n_ship = 2 if (len(boxes) >= 2 and py.random() < 0.5) else 1
        cut = py.randint(1, len(boxes) - 1) if n_ship == 2 else len(boxes)
        parts = [boxes[:cut], boxes[cut:]] if n_ship == 2 else [boxes]
        K_o[o] = []
        for part in parts:
            k = f"k{len(B_k)}"
            K_o[o].append(k)
            B_k[k] = sorted(part)
            sup_of_k[k] = o
    K = [k for o in O for k in K_o[o]]
    ship_of = {i: k for k in K for i in B_k[k]}
    UT = {k: UT_val for k in K}
    ST = {k: ST_val for k in K}

    n_trucks_per_f = sum(math.ceil(len(B_d[d]) / 8) for d in D) + 1
    W_f = {f: [f"{f}_w{q}" for q in range(n_trucks_per_f)] for f in F}
    W = [w for f in F for w in W_f[f]]
    fac_of = {w: f for f in F for w in W_f[f]}
    LT = {w: LT_val for w in W}

    u = {(i, f): t[sup_of_k[ship_of[i]], f] + UT[ship_of[i]] + ST[ship_of[i]] for i in B for f in F}

    tau = {}
    for d in D:
        vals = [u[i, f] + LT_val + c[f, d] for i in B for f in F]
        tL, tH = min(vals), max(vals)
        lo, hi = sorted((1.1 * tL, 0.9 * tH))
        center = py.uniform(lo, hi)
        width = py.uniform(0.3, 0.6) * (tH - tL)
        tau[d] = center + width / 2.0

    R = 10.0

    T = {(d, f, w): max(0.0, max(LT[w] + u[i, f] for i in B) + t[f, d] - tau[d])
         for d in D for f in F for w in W_f[f]}

    PAIRS = [(i, j) for i in B for j in B if i < j]

    return dict(O=O, F=F, D=D, K=K, B=B, W=W, AXES=AXES, K_o=K_o, B_k=B_k, B_d=B_d, W_f=W_f,
                sup_of_k=sup_of_k, ship_of=ship_of, dest_of=dest_of, fac_of=fac_of,
                t=t, c=c, L=L, ell=ell, UT=UT, ST=ST, LT=LT, u=u, tau=tau, R=R, T=T,
                PAIRS=PAIRS, n_trucks_per_f=n_trucks_per_f, box_types=box_types,
                seed=seed, n_nodes=n_nodes, n_boxes=n_boxes)


def to_arrays(data: dict) -> dict:
    import numpy as np

    O, F, D, K, B, W = (data[s] for s in ("O", "F", "D", "K", "B", "W"))
    oi = {o: n for n, o in enumerate(O)}
    fi = {f: n for n, f in enumerate(F)}
    di = {d: n for n, d in enumerate(D)}
    ki = {k: n for n, k in enumerate(K)}
    return {
        "n_trucks_per_f": np.int32(data["n_trucks_per_f"]),
        "R":        np.float64(data["R"]),
        "t_of":     np.array([[data["t"][o, f] for f in F] for o in O], dtype=np.float64),
        "t_fd":     np.array([[data["t"][f, d] for d in D] for f in F], dtype=np.float64),
        "c_of":     np.array([[data["c"][o, f] for f in F] for o in O], dtype=np.float64),
        "c_fd":     np.array([[data["c"][f, d] for d in D] for f in F], dtype=np.float64),
        "L":        np.array([data["L"][a] for a in data["AXES"]], dtype=np.float64),
        "ell":      np.array([[data["ell"][i, a] for a in data["AXES"]] for i in B], dtype=np.float64),
        "box_ship": np.array([ki[data["ship_of"][i]] for i in B], dtype=np.int32),
        "box_dest": np.array([di[data["dest_of"][i]] for i in B], dtype=np.int32),
        "ship_sup": np.array([oi[data["sup_of_k"][k]] for k in K], dtype=np.int32),
        "UT":       np.array([data["UT"][k] for k in K], dtype=np.float64),
        "ST":       np.array([data["ST"][k] for k in K], dtype=np.float64),
        "LT":       np.array([data["LT"][w] for w in W], dtype=np.float64),
        "tau":      np.array([data["tau"][d] for d in D], dtype=np.float64),
    }


def build_and_solve(data, time_limit=300, callback=None):
    O, F, D, K, B, W, AXES = (data[s] for s in ("O", "F", "D", "K", "B", "W", "AXES"))
    K_o, B_k, B_d, W_f = data["K_o"], data["B_k"], data["B_d"], data["W_f"]
    t, c, L, ell = data["t"], data["c"], data["L"], data["ell"]
    LT, u, tau, R, T = data["LT"], data["u"], data["tau"], data["R"], data["T"]
    PAIRS = data["PAIRS"]

    m = gp.Model("NSCD")
    m.setParam("OutputFlag", 0)
    m.setParam("TimeLimit", time_limit)

    Delta = m.addVars(K, F, vtype=GRB.BINARY, name="Delta")
    p = m.addVars(B, W, vtype=GRB.BINARY, name="p")
    v = m.addVars(W, D, vtype=GRB.BINARY, name="v")
    mw = m.addVars(W, lb=0.0, name="m")
    e = m.addVars(W, D, lb=0.0, name="e")
    x = m.addVars(B, AXES, lb=0.0, name="x")
    ra = m.addVars([(i, j, a) for (i, j) in PAIRS for a in AXES], vtype=GRB.BINARY, name="r_after")
    rb = m.addVars([(i, j, a) for (i, j) in PAIRS for a in AXES], vtype=GRB.BINARY, name="r_before")

    first_layer = gp.quicksum(c[o, f] * Delta[k, f] for o in O for k in K_o[o] for f in F)
    second_layer = gp.quicksum(c[f, d] * v[w, d] for f in F for w in W_f[f] for d in D)
    delay = gp.quicksum(e[w, d] for w in W for d in D)
    m.setObjective(first_layer + second_layer + R * delay, GRB.MINIMIZE)

    for k in K:
        m.addConstr(gp.quicksum(Delta[k, f] for f in F) == 1, name=f"c2_{k}")
    for f in F:
        for k in K:
            for i in B_k[k]:
                m.addConstr(Delta[k, f] == gp.quicksum(p[i, w] for w in W_f[f]), name=f"c3_{f}_{k}_{i}")
    for d in D:
        for i in B_d[d]:
            for w in W:
                m.addConstr(v[w, d] >= p[i, w], name=f"c4_{d}_{i}_{w}")
    for w in W:
        m.addConstr(gp.quicksum(v[w, d] for d in D) <= 1, name=f"c5_{w}")
    for f in F:
        for w in W_f[f]:
            for i in B:
                m.addConstr(mw[w] >= (LT[w] + u[i, f]) * p[i, w], name=f"c6_{f}_{w}_{i}")
    for d in D:
        for f in F:
            for w in W_f[f]:
                m.addConstr(mw[w] + t[f, d] - tau[d] - (1 - v[w, d]) * T[d, f, w] <= e[w, d],
                            name=f"c7_{d}_{f}_{w}")
    for (i, j) in PAIRS:
        for a in AXES:
            m.addConstr(x[i, a] + ell[i, a] <= x[j, a] + (1 - rb[i, j, a]) * L[a], name=f"c8_{i}_{j}_{a}")
            m.addConstr(x[j, a] + ell[j, a] <= x[i, a] + (1 - ra[i, j, a]) * L[a], name=f"c9_{i}_{j}_{a}")
    for (i, j) in PAIRS:
        for w in W:
            m.addConstr(gp.quicksum(rb[i, j, a] + ra[i, j, a] for a in AXES) >= p[i, w] + p[j, w] - 1,
                        name=f"c10_{i}_{j}_{w}")
    for i in B:
        for a in AXES:
            m.addConstr(x[i, a] <= L[a] - ell[i, a], name=f"c11_{i}_{a}")

    m.optimize(callback)

    return m, {"Delta": Delta, "p": p, "v": v, "m": mw, "e": e, "x": x, "r_after": ra, "r_before": rb,
               "first_layer": first_layer, "second_layer": second_layer, "delay": delay}
