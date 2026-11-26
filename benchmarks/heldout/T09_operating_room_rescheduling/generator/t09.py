import contextlib
import io
import random

import numpy as np
import gurobipy as gp
from gurobipy import GRB


R = [0, 1]
B = [0, 1, 2, 3]
B_R = {0: [0, 1], 1: [2, 3]}
ROOM_OF = {b: r for r in R for b in B_R[r]}
SPEC_OF_BLOCK = {0: 0, 1: 1, 2: 0, 3: 2}
SURGEONS = list(range(6))
SPEC_OF_SURGEON = {0: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 2}
MODE_SPEC = {0: 40.0, 1: 60.0, 2: 50.0}
PRELIM_TIME_LIMIT = 60.0


def generate_instance(seed=11, n_elective=14, n_nonelective=2):
    rand = random.Random(seed)
    rng = np.random.default_rng(seed)

    S_B = {0: 0.0, 1: 360.0, 2: 0.0, 3: 360.0}
    E_B = {b: S_B[b] + 300.0 for b in B}
    O_max_b = {b: 60.0 for b in B}
    E_R = {r: 660.0 for r in R}
    O_max_r = {r: 60.0 for r in R}
    E_PACU = 660.0
    O_max_PACU = 60.0
    nK = 6
    K = {b: list(range(1, nK + 1)) for b in B}
    M = 2000.0
    m_w = {1: 50.0, 2: 3.0, 3: 2.0, 4: 2.0, 5: 1.0}

    n_P, n_I = n_elective, n_nonelective
    P = list(range(n_P))
    I = list(range(n_P, n_P + n_I))
    Q = P + I

    spec_of_p = {p: (0 if p < n_P // 2 else (1 if p < (n_P * 11) // 14 else 2)) for p in P}
    S_P = {p: rand.choice([s for s in SURGEONS if SPEC_OF_SURGEON[s] == spec_of_p[p]]) for p in P}

    Q_b = {b: set() for b in B}
    for p in P:
        for b in B:
            if SPEC_OF_BLOCK[b] == spec_of_p[p]:
                Q_b[b].add(p)
        if spec_of_p[p] in (1, 2) and rand.random() < 0.3:
            Q_b[1 if spec_of_p[p] == 2 else 3].add(p)
    for i in I:
        for b in B:
            Q_b[b].add(i)

    U, T_pre, T_O, T_post, T_pacu, T_cl, T_S = {}, {}, {}, {}, {}, {}, {}
    for q in Q:
        U[q] = round(rand.uniform(1, 3), 2) if q in P else round(rand.uniform(5, 6), 2)
        mode = MODE_SPEC[spec_of_p[q]] if q in P else 50.0
        T_O[q] = round(float(rng.triangular(25.0, mode, 75.0)), 1)
        T_pre[q] = round(rand.uniform(8, 10), 1)
        T_cl[q] = 10.0
        T_pacu[q] = round(0.15 * T_O[q], 2)
        T_post[q] = round(0.1 * T_O[q], 2)
        T_S[q] = max(T_cl[q], 0.05 * T_O[q])

    data = {
        "P": P, "I": I, "Q": Q, "K": K, "nK": nK,
        "S_B": S_B, "E_B": E_B, "O_max_b": O_max_b, "E_R": E_R, "O_max_r": O_max_r,
        "E_PACU": E_PACU, "O_max_PACU": O_max_PACU, "M": M, "m_w": m_w,
        "spec_of_p": spec_of_p, "S_P": S_P, "Q_b": Q_b,
        "U": U, "T_pre": T_pre, "T_O": T_O, "T_post": T_post, "T_pacu": T_pacu,
        "T_cl": T_cl, "T_S": T_S,
        "S_old": None,
        "seed": seed,
        "n_elective": n_elective,
        "n_nonelective": n_nonelective,
    }

    with contextlib.redirect_stdout(io.StringIO()):
        m0, v0 = build_and_solve(data, time_limit=PRELIM_TIME_LIMIT, preliminary=True)
    D = {q: T_pre[q] + T_O[q] + T_post[q] + T_cl[q] for q in Q}
    S_old = {}
    for p in P:
        if m0.SolCount > 0 and sum(v0["x"][p, b, k].X for b in B for k in K[b]) > 0.5:
            S_old[p] = round(v0["s"][p].X, 2)
        else:
            b0 = min(b for b in B if p in Q_b[b])
            S_old[p] = E_B[b0] - D[p]
    data["S_old"] = S_old
    return data


def to_arrays(data: dict) -> dict:
    Q, P = data["Q"], data["P"]

    return {
        "n_elective":    np.int32(len(P)),
        "n_nonelective": np.int32(len(data["I"])),
        "n_positions":   np.int32(data["nK"]),
        "big_M":         np.float64(data["M"]),
        "m_w":           np.array([data["m_w"][j] for j in range(1, 6)], dtype=np.float64),
        "block_room":    np.array([ROOM_OF[b] for b in B], dtype=np.int32),
        "block_spec":    np.array([SPEC_OF_BLOCK[b] for b in B], dtype=np.int32),
        "S_B":           np.array([data["S_B"][b] for b in B], dtype=np.float64),
        "E_B":           np.array([data["E_B"][b] for b in B], dtype=np.float64),
        "O_max_b":       np.array([data["O_max_b"][b] for b in B], dtype=np.float64),
        "E_R":           np.array([data["E_R"][r] for r in R], dtype=np.float64),
        "O_max_r":       np.array([data["O_max_r"][r] for r in R], dtype=np.float64),
        "E_PACU":        np.float64(data["E_PACU"]),
        "O_max_PACU":    np.float64(data["O_max_PACU"]),
        "surgeon_spec":  np.array([SPEC_OF_SURGEON[s] for s in SURGEONS], dtype=np.int32),
        "spec_of_p":     np.array([data["spec_of_p"][p] for p in P], dtype=np.int32),
        "surgeon_of_p":  np.array([data["S_P"][p] for p in P], dtype=np.int32),
        "S_old":         np.array([data["S_old"][p] for p in P], dtype=np.float64),
        "Q_b":           np.array([[int(q in data["Q_b"][b]) for b in B] for q in Q], dtype=np.int32),
        "U":      np.array([data["U"][q] for q in Q], dtype=np.float64),
        "T_pre":  np.array([data["T_pre"][q] for q in Q], dtype=np.float64),
        "T_O":    np.array([data["T_O"][q] for q in Q], dtype=np.float64),
        "T_post": np.array([data["T_post"][q] for q in Q], dtype=np.float64),
        "T_pacu": np.array([data["T_pacu"][q] for q in Q], dtype=np.float64),
        "T_cl":   np.array([data["T_cl"][q] for q in Q], dtype=np.float64),
        "T_S":    np.array([data["T_S"][q] for q in Q], dtype=np.float64),
    }


def build_and_solve(data, time_limit=300, callback=None, preliminary=False):
    P, K, M, m_w = data["P"], data["K"], data["M"], data["m_w"]
    Q_b, S_P = data["Q_b"], data["S_P"]
    S_B, E_B, O_max_b = data["S_B"], data["E_B"], data["O_max_b"]
    E_R, O_max_r = data["E_R"], data["O_max_r"]
    E_PACU, O_max_PACU = data["E_PACU"], data["O_max_PACU"]
    U, T_pre, T_O, T_post = data["U"], data["T_pre"], data["T_O"], data["T_post"]
    T_pacu, T_cl, T_S = data["T_pacu"], data["T_cl"], data["T_S"]
    D = {q: T_pre[q] + T_O[q] + T_post[q] + T_cl[q] for q in data["Q"]}

    if preliminary:
        Qset, Iset, S_old = list(P), [], None
    else:
        Qset, Iset, S_old = data["Q"], data["I"], data["S_old"]
    Pset = [q for q in Qset if q in P]
    Qbs = {b: [q for q in Qset if q in Q_b[b]] for b in B}

    m = gp.Model("AASP_preliminary" if preliminary else "AASP")
    m.setParam("OutputFlag", 0)
    m.setParam("TimeLimit", time_limit)

    x = m.addVars([(q, b, k) for q in Qset for b in B for k in K[b]], vtype=GRB.BINARY, name="x")
    pairs = [(p, pp) for p in Pset for pp in Pset if pp != p and S_P[p] == S_P[pp]]
    z = m.addVars(pairs, vtype=GRB.BINARY, name="z")
    s = m.addVars(Qset, lb=0.0, name="s")
    g = m.addVars(Pset, lb=0.0, name="g")
    sS = m.addVars(SURGEONS, lb=0.0, name="sS")
    eS = m.addVars(SURGEONS, lb=0.0, name="eS")
    idle = m.addVars(SURGEONS, lb=0.0, name="i")
    cB = m.addVars(B, lb=0.0, name="cB")
    oB = m.addVars(B, lb=0.0, name="oB")
    cR = m.addVars(R, lb=0.0, name="cR")
    oR = m.addVars(R, lb=0.0, name="oR")
    cP = m.addVars(Qset, lb=0.0, name="cPACU")
    oP = m.addVar(lb=0.0, name="oPACU")

    def assigned(q):
        return gp.quicksum(x[q, b, k] for b in B for k in K[b])

    def inblock(q, b):
        return gp.quicksum(x[q, b, k] for k in K[b])

    t1 = gp.quicksum(U[q] - gp.quicksum(U[q] * x[q, b, k] for b in B for k in K[b]) for q in Qset)
    t2 = gp.quicksum(U[p] * g[p] for p in Pset) if S_old is not None else 0
    t3 = oB.sum()
    t4 = idle.sum()
    t5 = gp.quicksum(U[q] * s[q] for q in Iset)
    m.setObjective(m_w[1] * t1 + m_w[2] * t2 + m_w[3] * t3 + m_w[4] * t4 + m_w[5] * t5, GRB.MINIMIZE)

    for b in B:
        for q in Qset:
            if q in Q_b[b]:
                m.addConstr(inblock(q, b) <= 1, name=f"c2_{b}_{q}")
                m.addConstr(s[q] >= S_B[b] * inblock(q, b), name=f"c6_{b}_{q}")
            else:
                m.addConstr(inblock(q, b) == 0, name=f"c3_{b}_{q}")
    for q in Qset:
        m.addConstr(assigned(q) <= 1, name=f"c2_{q}")
    for b in B:
        for k in K[b]:
            m.addConstr(gp.quicksum(x[q, b, k] for q in Qbs[b]) <= 1, name=f"c4_{b}_{k}")
            if k <= len(K[b]) - 1:
                m.addConstr(gp.quicksum(x[q, b, k] for q in Qbs[b])
                            >= gp.quicksum(x[q, b, k + 1] for q in Qbs[b]), name=f"c5_{b}_{k}")
                for q in Qbs[b]:
                    for qq in Qbs[b]:
                        if qq != q:
                            m.addConstr(s[qq] >= s[q] + D[q] - M * (2 - x[q, b, k] - x[qq, b, k + 1]),
                                        name=f"c7_{b}_{q}_{qq}_{k}")
    for (p, pp) in pairs:
        for b in B:
            for bb in B:
                if bb == b:
                    continue
                act = M * (2 - inblock(p, b) - inblock(pp, bb))
                m.addConstr(s[pp] + T_pre[pp] + act >= s[p] + T_pre[p] + T_O[p] + T_S[p] - M * (1 - z[p, pp]),
                            name=f"c8_{p}_{pp}_{b}_{bb}")
                m.addConstr(s[p] + T_pre[p] + act >= s[pp] + T_pre[pp] + T_O[pp] + T_S[pp] - M * z[p, pp],
                            name=f"c9_{p}_{pp}_{b}_{bb}")
    for q in Qset:
        m.addConstr(s[q] <= gp.quicksum((E_B[b] - D[q]) * x[q, b, k] for b in B for k in K[b]), name=f"c10_{q}")
        m.addConstr(cP[q] >= s[q] + (T_pre[q] + T_O[q] + T_post[q] + T_pacu[q]) * assigned(q), name=f"c21_{q}")
        m.addConstr(oP >= cP[q] - E_PACU, name=f"c22_{q}")
    if S_old is not None:
        for p in Pset:
            m.addConstr(g[p] >= s[p] - S_old[p] * assigned(p), name=f"c11_{p}")
    for sg in SURGEONS:
        Ps = [p for p in Pset if S_P[p] == sg]
        for p in Ps:
            m.addConstr(sS[sg] <= s[p] + T_pre[p] + M * (1 - assigned(p)), name=f"c12_{sg}_{p}")
            m.addConstr(eS[sg] >= s[p] + (T_pre[p] + T_O[p]) * assigned(p), name=f"c13_{sg}_{p}")
        m.addConstr(idle[sg] >= (eS[sg] - sS[sg])
                    - gp.quicksum((T_S[p] + T_O[p]) * x[p, b, k] for b in B for k in K[b] for p in Ps),
                    name=f"c14_{sg}")
    for b in B:
        for q in Qbs[b]:
            for k in K[b]:
                m.addConstr(cB[b] >= s[q] + D[q] * x[q, b, k], name=f"c15_{b}_{q}_{k}")
                m.addConstr(cR[ROOM_OF[b]] >= s[q] + D[q] * x[q, b, k], name=f"c18_{b}_{q}_{k}")
        m.addConstr(oB[b] >= cB[b] - E_B[b], name=f"c16_{b}")
        m.addConstr(oB[b] <= O_max_b[b], name=f"c17_{b}")
    for r in R:
        m.addConstr(oR[r] >= cR[r] - E_R[r], name=f"c19_{r}")
        m.addConstr(oR[r] <= O_max_r[r], name=f"c20_{r}")
    m.addConstr(oP <= O_max_PACU, name="c23")

    m.optimize(callback)

    return m, {"x": x, "z": z, "s": s, "g": g, "sS": sS, "eS": eS, "i": idle,
               "cB": cB, "oB": oB, "cR": cR, "oR": oR, "cP": cP, "oP": oP,
               "terms": (t1, t2, t3, t4, t5)}
