import random

import numpy as np
import gurobipy as gp
from gurobipy import GRB


EQUIPMENT = ["e1", "e2"]
MAX_LOAD_BY_SKILL = {0: 10.0, 1: 12.5, 2: 15.0}
WEIGHTS = {1: 11.0, 2: 1.0, 3: 5.0, 4: 5.0, 5: 1.0, 6: 5.0, 7: 5.0, 8: 2.0, 9: 0.05}


def generate_instance(seed=42, n_days=3, beds=(1, 2, 2, 3), nurses=(3, 3, 2),
                      n_initial=3, arrivals_per_day=4, occupancy=0.85):
    py = random.Random(seed)
    rng = np.random.default_rng(seed)

    D = n_days
    S = 3 * D
    SHIFTS = list(range(1, S + 1))
    S_early = [s for s in SHIFTS if s % 3 == 1]
    S_late = [s for s in SHIFTS if s % 3 == 2]
    S_night = [s for s in SHIFTS if s % 3 == 0]
    S_day = S_early + S_late

    num_beds = {r: b for r, b in enumerate(beds)}
    R = list(num_beds)
    A = ["station"]
    total_beds = sum(num_beds.values())

    E = list(EQUIPMENT)
    E_room = {r: {e for e in E if py.random() < 0.5} for r in R}

    room_pos = {r: 4.0 * (r + 1) for r in R}
    station_pos = 0.0
    dist_rr = {(r, rp): abs(room_pos[r] - room_pos[rp]) for r in R for rp in R}
    dist_ar = {(a, r): abs(station_pos - room_pos[r]) for a in A for r in R}

    walk_circ = {s: (3.0 if s in S_early else 2.0 if s in S_late else 1.0) for s in SHIFTS}
    walk_star = {s: (1.0 if s in S_early else 2.0 if s in S_late else 3.0) for s in SHIFTS}

    n_early, n_late, n_night = nurses
    nurse_types = ["early"] * n_early + ["late"] * n_late + ["night"] * n_night
    N = list(range(len(nurse_types)))
    skill_level = {}
    for n in N:
        u = py.random()
        skill_level[n] = 2 if u < 0.2 else (1 if u < 0.8 else 0)
    skill_level[0] = 2
    skill_level[n_early] = 2

    type_offset = {"early": 0, "late": 1, "night": 2}
    S_n = {}
    for n in N:
        off = type_offset[nurse_types[n]]
        work_days = [d for d in range(1, D + 1) if py.random() < 0.75]
        S_n[n] = {3 * d - 2 + off for d in work_days}
    for s in SHIFTS:
        if not any(s in S_n[n] for n in N):
            kind = "early" if s in S_early else ("late" if s in S_late else "night")
            S_n[py.choice([n for n in N if nurse_types[n] == kind])].add(s)
    max_load = {(n, s): MAX_LOAD_BY_SKILL[skill_level[n]] for n in N for s in S_n[n]}

    P = []
    ad_shift, di_shift, age_group, gender = {}, {}, {}, {}
    target = int(occupancy * total_beds)
    p_id = 0
    for _ in range(n_initial):
        los = py.randint(1, 5)
        di = 3 * los
        P.append(p_id)
        ad_shift[p_id], di_shift[p_id] = 0, (di if di <= S else S + 1)
        p_id += 1
    for s0 in S_early:
        for _ in range(arrivals_per_day):
            los = py.randint(1, 5)
            di = s0 + 3 * los - 1
            di = di if di <= S else S + 1
            days = [s for s in S_early if s0 <= s <= di]
            cur = {s: sum(1 for p in P if ad_shift[p] <= s <= di_shift[p]) for s in S_early}
            if all(cur[s] + 1 <= target for s in days):
                P.append(p_id)
                ad_shift[p_id], di_shift[p_id] = s0, di
                p_id += 1
    for p in P:
        age_group[p] = py.randint(2, 9)
        gender[p] = py.choice(["F", "M"])
    F = [p for p in P if gender[p] == "F"]
    M = [p for p in P if gender[p] == "M"]

    def on_ward(p, s):
        return ad_shift[p] <= s <= di_shift[p]

    y_prev = {p: py.choice(R) for p in P if ad_shift[p] == 0}
    N_prev = {p: (set(py.sample(N, 1)) if ad_shift[p] == 0 else set()) for p in P}

    skill_req = {}
    for p in P:
        lvl = py.choice([0, 1, 2])
        for s in sorted(s for s in S_day if on_ward(p, s)):
            skill_req[p, s] = lvl
            if py.random() < 0.3:
                lvl = max(0, lvl - 1)

    w_load = {}
    for p in P:
        prev = None
        for s in sorted(s for s in SHIFTS if on_ward(p, s)):
            val = float(np.clip(rng.gamma(3.0, 0.5 + age_group[p] / 10.0), 1.0, 5.0))
            if prev is not None:
                val = min(val, prev)
            w_load[p, s] = round(val, 2)
            prev = val

    E_pat = {}
    for p in P:
        req = {e for e in E if py.random() < 0.3}
        for s in sorted(s for s in S_early if on_ward(p, s)):
            E_pat[p, s] = set(req)
            if req and py.random() < 0.3:
                req.discard(py.choice(sorted(req)))

    return {
        "D": D, "S": S, "SHIFTS": SHIFTS,
        "S_early": S_early, "S_late": S_late, "S_night": S_night, "S_day": S_day,
        "R": R, "A": A, "E": E, "N": N, "P": P, "F": F, "M": M,
        "num_beds": num_beds, "E_room": E_room, "dist_rr": dist_rr, "dist_ar": dist_ar,
        "walk_circ": walk_circ, "walk_star": walk_star,
        "skill_level": skill_level, "S_n": S_n, "max_load": max_load,
        "ad_shift": ad_shift, "di_shift": di_shift, "age_group": age_group, "gender": gender,
        "y_prev": y_prev, "N_prev": N_prev, "skill_req": skill_req,
        "w_load": w_load, "E_pat": E_pat, "w": dict(WEIGHTS),
        "total_beds": total_beds,
        "seed": seed, "n_days": n_days, "beds": tuple(beds), "nurses": tuple(nurses),
        "n_initial": n_initial, "arrivals_per_day": arrivals_per_day, "occupancy": occupancy,
    }


def to_arrays(data: dict) -> dict:
    S, R, A, E, N, P = data["S"], data["R"], data["A"], data["E"], data["N"], data["P"]
    SHIFTS = data["SHIFTS"]

    works    = np.zeros((len(N), S), dtype=np.int8)
    max_load = np.zeros((len(N), S), dtype=np.float64)
    for n in N:
        for s in data["S_n"][n]:
            works[n, s - 1]    = 1
            max_load[n, s - 1] = data["max_load"][n, s]

    skill_req = np.full((len(P), S), -1, dtype=np.int32)
    w_load    = np.zeros((len(P), S), dtype=np.float64)
    E_pat     = np.zeros((len(P), S, len(E)), dtype=np.int8)
    for (p, s), v in data["skill_req"].items():
        skill_req[p, s - 1] = v
    for (p, s), v in data["w_load"].items():
        w_load[p, s - 1] = v
    for (p, s), req in data["E_pat"].items():
        for ei, e in enumerate(E):
            E_pat[p, s - 1, ei] = 1 if e in req else 0

    return {
        "n_days": np.int32(data["D"]),
        "num_beds": np.array([data["num_beds"][r] for r in R], dtype=np.int32),
        "E_room":   np.array([[1 if e in data["E_room"][r] else 0 for e in E] for r in R],
                             dtype=np.int8),
        "dist_rr":  np.array([[data["dist_rr"][r, rp] for rp in R] for r in R],
                             dtype=np.float64),
        "dist_ar":  np.array([[data["dist_ar"][a, r] for r in R] for a in A],
                             dtype=np.float64),
        "walk_circ": np.array([data["walk_circ"][s] for s in SHIFTS], dtype=np.float64),
        "walk_star": np.array([data["walk_star"][s] for s in SHIFTS], dtype=np.float64),
        "skill_level": np.array([data["skill_level"][n] for n in N], dtype=np.int32),
        "works":       works,
        "max_load":    max_load,
        "ad_shift":  np.array([data["ad_shift"][p] for p in P], dtype=np.int32),
        "di_shift":  np.array([data["di_shift"][p] for p in P], dtype=np.int32),
        "age_group": np.array([data["age_group"][p] for p in P], dtype=np.int32),
        "female":    np.array([1 if data["gender"][p] == "F" else 0 for p in P],
                              dtype=np.int8),
        "y_prev":    np.array([data["y_prev"].get(p, -1) for p in P], dtype=np.int32),
        "N_prev":    np.array([[1 if n in data["N_prev"][p] else 0 for n in N] for p in P],
                              dtype=np.int8),
        "skill_req": skill_req,
        "w_load":    w_load,
        "E_pat":     E_pat,
        "w": np.array([data["w"][k] for k in range(1, 10)], dtype=np.float64),
    }


def build_and_solve(data, time_limit=300, callback=None):
    S, SHIFTS = data["S"], data["SHIFTS"]
    S_early, S_late, S_night, S_day = (data["S_early"], data["S_late"],
                                       data["S_night"], data["S_day"])
    R, A, N, P, F = data["R"], data["A"], data["N"], data["P"], data["F"]
    num_beds, E_room = data["num_beds"], data["E_room"]
    dist_rr, dist_ar = data["dist_rr"], data["dist_ar"]
    walk_circ, walk_star = data["walk_circ"], data["walk_star"]
    skill_level, S_n, max_load = data["skill_level"], data["S_n"], data["max_load"]
    ad_shift, di_shift, age_group = data["ad_shift"], data["di_shift"], data["age_group"]
    y_prev, N_prev, skill_req = data["y_prev"], data["N_prev"], data["skill_req"]
    w_load, E_pat, w = data["w_load"], data["E_pat"], data["w"]

    def on_ward(p, s):
        return ad_shift[p] <= s <= di_shift[p]

    m = gp.Model("IPRNPA")
    m.setParam("OutputFlag", 0)
    m.setParam("TimeLimit", time_limit)

    PS_early = [(p, s) for p in P for s in S_early if on_ward(p, s)]
    trans_idx = [(p, s) for p in P for s in [0] + S_night
                 if s != S and ad_shift[p] <= s <= di_shift[p] - 1]
    x_idx = [(p, n, s) for p in P for n in N for s in sorted(S_n[n]) if on_ward(p, s)]
    skill_idx = [(p, s) for p in P for s in S_day if on_ward(p, s) and skill_req[p, s] >= 1]
    NS = [(n, s) for n in N for s in sorted(S_n[n])]

    y = m.addVars([(p, r, s) for (p, s) in PS_early for r in R], vtype=GRB.BINARY, name="y")
    f_in_room = m.addVars(R, S_early, vtype=GRB.BINARY, name="f_in_room")
    m_in_room = m.addVars(R, S_early, vtype=GRB.BINARY, name="m_in_room")
    vio_gender = m.addVars(R, S_early, vtype=GRB.BINARY, name="vio_gender")
    trans = m.addVars(trans_idx, vtype=GRB.BINARY, name="trans")
    ag_max = m.addVars(R, S_early, lb=0.0, name="age_group_max")
    ag_min = m.addVars(R, S_early, lb=0.0, name="age_group_min")
    x = m.addVars(x_idx, vtype=GRB.BINARY, name="x")
    vio_skill = m.addVars(skill_idx, vtype=GRB.BINARY, name="vio_skill")
    ever = m.addVars(P, N, vtype=GRB.BINARY, name="ever_assigned")
    vio_load = m.addVars(NS, lb=0.0, name="vio_load")
    fair_s_idx = [(n, n2, s) for n in N for n2 in N for s in sorted(S_n[n] & S_n[n2])]
    vio_fair_s = m.addVars(fair_s_idx, lb=0.0, name="vio_fair_shift")
    vio_fair = m.addVars(N, N, lb=0.0, name="vio_fair")
    in_room = m.addVars([(n, r, s) for (n, s) in NS for r in R], vtype=GRB.BINARY,
                        name="in_room")
    dist = m.addVars(NS, lb=0.0, name="dist")
    both = m.addVars([(n, r, rp, s) for (n, s) in NS for r in R for rp in R],
                     vtype=GRB.BINARY, name="both_rooms")

    obj1 = trans.sum()
    obj2 = gp.quicksum(ag_max[r, s] - ag_min[r, s] for r in R for s in S_early)
    obj3 = vio_gender.sum()
    obj4 = gp.quicksum(y[p, r, s] for (p, s) in PS_early for r in R if E_pat[p, s] - E_room[r])
    obj5 = gp.quicksum(ever[p, n] for p in P for n in N if n not in N_prev[p])
    obj6 = vio_skill.sum()
    obj7 = vio_load.sum() + vio_fair.sum() + vio_fair_s.sum()
    obj8 = in_room.sum()
    obj9 = dist.sum()
    m.setObjective(w[1] * obj1 + w[2] * obj2 + w[3] * obj3 + w[4] * obj4 + w[5] * obj5
                   + w[6] * obj6 + w[7] * obj7 + w[8] * obj8 + w[9] * obj9, GRB.MINIMIZE)

    for (p, s) in PS_early:
        m.addConstr(gp.quicksum(y[p, r, s] for r in R) == 1, name=f"c10_{p}_{s}")
    for r in R:
        for s in S_early:
            m.addConstr(gp.quicksum(y[p, r, s] for p in P if on_ward(p, s)) <= num_beds[r],
                        name=f"c11_{r}_{s}")
    for (p, s) in PS_early:
        for r in R:
            if p in F:
                m.addConstr(y[p, r, s] <= f_in_room[r, s], name=f"c12f_{p}_{r}_{s}")
            else:
                m.addConstr(y[p, r, s] <= m_in_room[r, s], name=f"c12m_{p}_{r}_{s}")
    for r in R:
        for s in S_early:
            m.addConstr(f_in_room[r, s] + m_in_room[r, s] <= 1 + vio_gender[r, s],
                        name=f"c13_{r}_{s}")

    for p in P:
        for s in S_night:
            if s != S and ad_shift[p] <= s <= di_shift[p] - 1:
                for r in R:
                    m.addConstr(y[p, r, s + 1] - y[p, r, s - 2] <= trans[p, s],
                                name=f"c14_{p}_{r}_{s}")
    for p in P:
        if ad_shift[p] == 0:
            for r in R:
                if r != y_prev[p]:
                    m.addConstr(y[p, r, 1] <= trans[p, 0], name=f"c15_{p}_{r}")

    for (p, s) in PS_early:
        for r in R:
            m.addConstr(ag_max[r, s] >= age_group[p] * y[p, r, s], name=f"c16_{p}_{r}_{s}")
            m.addConstr(ag_min[r, s] <= age_group[p] + 12 * (1 - y[p, r, s]),
                        name=f"c17_{p}_{r}_{s}")
    for r in R:
        for s in S_early:
            m.addConstr(ag_min[r, s] <= 12 * gp.quicksum(y[p, r, s] for p in P if on_ward(p, s)),
                        name=f"c18_{r}_{s}")
            m.addConstr(ag_min[r, s] <= ag_max[r, s], name=f"c19_{r}_{s}")

    for p in P:
        for s in SHIFTS:
            if on_ward(p, s):
                m.addConstr(gp.quicksum(x[p, n, s] for n in N if s in S_n[n]) == 1,
                            name=f"c20_{p}_{s}")
    for (p, s) in skill_idx:
        m.addConstr(gp.quicksum(x[p, n, s] for n in N
                                if s in S_n[n] and skill_level[n] >= skill_req[p, s])
                    == 1 - vio_skill[p, s], name=f"c21_{p}_{s}")
    for (p, n, s) in x_idx:
        m.addConstr(x[p, n, s] <= ever[p, n], name=f"c22a_{p}_{n}_{s}")
    for p in P:
        for n in N:
            if n in N_prev[p]:
                m.addConstr(ever[p, n] == 1, name=f"c22b_{p}_{n}")
            else:
                m.addConstr(ever[p, n] <= gp.quicksum(x[p, n, s] for s in sorted(S_n[n])
                                                      if on_ward(p, s)),
                            name=f"c22c_{p}_{n}")

    rel = {(n, s): gp.quicksum(x[p, n, s] * (w_load[p, s] / max_load[n, s])
                               for p in P if on_ward(p, s))
           for (n, s) in NS}
    for (n, s) in NS:
        m.addConstr(gp.quicksum(x[p, n, s] * w_load[p, s] for p in P if on_ward(p, s))
                    <= max_load[n, s] + vio_load[n, s], name=f"c23_{n}_{s}")
    for (n, n2, s) in fair_s_idx:
        m.addConstr(rel[n, s] <= rel[n2, s] + vio_fair_s[n, n2, s], name=f"c24_{n}_{n2}_{s}")
    for n in N:
        for n2 in N:
            m.addConstr(gp.quicksum(rel[n, s] for s in sorted(S_n[n]))
                        <= gp.quicksum(rel[n2, s] for s in sorted(S_n[n2])) + vio_fair[n, n2],
                        name=f"c25_{n}_{n2}")

    for (p, n, s) in x_idx:
        s_room = s if s in S_early else (s - 1 if s in S_late else s - 2)
        for r in R:
            m.addConstr(in_room[n, r, s] >= x[p, n, s] + y[p, r, s_room] - 1,
                        name=f"c26_{p}_{n}_{r}_{s}")

    for (n, s) in NS:
        for r in R:
            for rp in R:
                m.addConstr(both[n, r, rp, s] >= in_room[n, r, s] + in_room[n, rp, s] - 1,
                            name=f"c27_{n}_{r}_{rp}_{s}")
    for (n, s) in NS:
        m.addConstr(dist[n, s] == walk_circ[s] * 0.5 * gp.quicksum(both[n, r, rp, s] * dist_rr[r, rp]
                                                                  for r in R for rp in R if rp != r)
                    + walk_star[s] * gp.quicksum(in_room[n, r, s] * dist_ar[a, r]
                                                 for a in A for r in R),
                    name=f"c28_{n}_{s}")

    m.optimize(callback)

    return m, {"y": y, "x": x, "trans": trans, "ever": ever, "in_room": in_room,
               "both": both, "dist": dist,
               "obj_terms": [obj1, obj2, obj3, obj4, obj5, obj6, obj7, obj8, obj9]}
