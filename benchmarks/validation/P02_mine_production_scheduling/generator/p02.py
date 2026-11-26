import random
import math
import gurobipy as gp
from gurobipy import GRB


def generate_instance(seed=0, nx=2, ny=2, nz=2, T=4, D=2,
                      n_clusters=4, cluster_radius=None,
                      ore_ratio=0.40, grade_tightness=0.85,
                      capacity_slack=1.2):
    random.seed(seed)

    N          = nx * ny * nz
    blocks     = list(range(1, N + 1))
    periods    = list(range(1, T + 1))
    proc_types = list(range(1, D + 1))
    target_d   = 1

    coords = {}
    bid = 1
    for iz in range(nz):
        for iy in range(ny):
            for ix in range(nx):
                coords[bid] = (ix, iy, iz)
                bid += 1
    coord_to_block = {v: k for k, v in coords.items()}

    Pred = {}
    for n in blocks:
        ix, iy, iz = coords[n]
        preds = []
        if iz > 0:
            for dx in [-1, 0, 1]:
                for dy in [-1, 0, 1]:
                    p = coord_to_block.get((ix + dx, iy + dy, iz - 1))
                    if p is not None:
                        preds.append(p)
        Pred[n] = preds

    if cluster_radius is None:
        cluster_radius = 0.4 * min(nx, ny, nz)

    sigma2 = max(cluster_radius ** 2, 1e-6)

    centers = [
        (random.uniform(0, nx - 1), random.uniform(0, ny - 1), random.uniform(0, nz - 1))
        for _ in range(n_clusters)
    ]
    cluster_grades = [round(random.uniform(0.8, 2.2), 3) for _ in centers]

    def gw(bx, by, bz, cx, cy, cz):
        return math.exp(-((bx - cx)**2 + (by - cy)**2 + (bz - cz)**2) / (2 * sigma2))

    max_w = {n: max(gw(*coords[n], *c) for c in centers) for n in blocks}

    sorted_blocks = sorted(blocks, key=lambda n: max_w[n], reverse=True)
    ore_target  = int(round(ore_ratio * N))
    fringe_end  = ore_target + max(1, ore_target // 4)
    core_ore    = set(sorted_blocks[:ore_target])
    fringe      = set(sorted_blocks[ore_target:fringe_end])

    is_ore = {}
    for n in blocks:
        if n in core_ore:
            is_ore[n] = True
        elif n in fringe:
            is_ore[n] = random.random() < 0.5
        else:
            is_ore[n] = False

    g = {}
    for n in blocks:
        if not is_ore[n]:
            g[n] = 0.0
            continue
        bx, by, bz = coords[n]
        ws    = [gw(bx, by, bz, *c) for c in centers]
        total = sum(ws) or 1.0
        base  = sum((ws[c] / total) * cluster_grades[c] for c in range(n_clusters))
        noise = random.gauss(0, 0.08)
        g[n]  = max(0.3, round(base + noise, 3))

    Q_o = {}
    Q_w = {}
    for n in blocks:
        if is_ore[n]:
            Q_o[n] = random.randint(10, 30)
            Q_w[n] = random.randint(0, 8)
        else:
            Q_o[n] = 0
            Q_w[n] = random.randint(10, 30)

    discount_rate    = 0.10
    price            = 120.0
    mining_cost      = 20.0
    processing_cost  = 15.0

    V = {}
    for n in blocks:
        material = Q_o[n] + Q_w[n]
        for t in periods:
            discount = 1.0 / (1.0 + discount_rate) ** (t - 1)
            for d in proc_types:
                if d == target_d:
                    revenue = price * g[n] * Q_o[n]
                    cost    = mining_cost * material + processing_cost * Q_o[n]
                else:
                    revenue = 0.0
                    cost    = mining_cost * material
                V[n, t, d] = round((revenue - cost) * discount, 2)

    total_ore  = sum(Q_o.values())
    total_mat  = sum(Q_o[n] + Q_w[n] for n in blocks)

    global_avg_grade = (
        sum(g[n] * Q_o[n] for n in blocks) / total_ore if total_ore > 0 else 1.0
    )
    L_g = {t: grade_tightness * global_avg_grade for t in periods}

    P_max = {t: int(math.ceil(total_ore / T * capacity_slack)) for t in periods}
    M_max = {t: int(math.ceil(total_mat / T * capacity_slack)) for t in periods}

    data = {
        "blocks":     blocks,
        "periods":    periods,
        "proc_types": proc_types,
        "coords":     coords,
        "Pred":       Pred,
        "is_ore":     is_ore,
        "Q_o":        Q_o,
        "Q_w":        Q_w,
        "g":          g,
        "L_g":        L_g,
        "V":          V,
        "P_max":      P_max,
        "M_max":      M_max,
        "target_d":   target_d,
        "total_ore":  total_ore,
        "total_mat":  total_mat,
        "global_avg_grade": global_avg_grade,
    }

    _check_feasibility(data)

    return data


TIGHTNESS_LEVELS = {"low": 0.75, "medium": 0.85, "high": 0.95}


def to_arrays(data: dict) -> dict:
    import numpy as np

    blocks     = data["blocks"]
    periods    = data["periods"]
    proc_types = data["proc_types"]
    N, T, D    = len(blocks), len(periods), len(proc_types)

    Q_o_arr = np.array([data["Q_o"][n]   for n in blocks], dtype=np.float64)
    Q_w_arr = np.array([data["Q_w"][n]   for n in blocks], dtype=np.float64)
    g_arr   = np.array([data["g"][n]     for n in blocks], dtype=np.float64)
    L_g_arr = np.array([data["L_g"][t]   for t in periods], dtype=np.float64)
    P_max_arr = np.array([data["P_max"][t] for t in periods], dtype=np.float64)
    M_max_arr = np.array([data["M_max"][t] for t in periods], dtype=np.float64)

    V_arr = np.array(
        [[[data["V"][n, t, d] for d in proc_types] for t in periods] for n in blocks],
        dtype=np.float64,
    )

    b2i = {n: i for i, n in enumerate(blocks)}
    edges = [
        [b2i[n], b2i[p]]
        for n in blocks
        for p in data["Pred"][n]
    ]
    pred_edges_arr = (
        np.array(edges, dtype=np.int32) if edges else np.empty((0, 2), dtype=np.int32)
    )

    return {
        "N":          np.int32(N),
        "T":          np.int32(T),
        "D":          np.int32(D),
        "target_d":   np.int32(data["target_d"] - 1),
        "Q_o":        Q_o_arr,
        "Q_w":        Q_w_arr,
        "g":          g_arr,
        "L_g":        L_g_arr,
        "P_max":      P_max_arr,
        "M_max":      M_max_arr,
        "V":          V_arr,
        "pred_edges": pred_edges_arr,
    }


def _check_feasibility(data):
    blocks     = data["blocks"]
    periods    = data["periods"]
    Q_o        = data["Q_o"]
    g          = data["g"]
    L_g        = data["L_g"]
    P_max      = data["P_max"]
    M_max      = data["M_max"]
    total_ore  = data["total_ore"]
    total_mat  = data["total_mat"]
    global_avg_grade = data["global_avg_grade"]

    ok = True

    cap_mine = sum(M_max.values())
    if cap_mine < total_mat:
        print(f"  [WARN] mining capacity {cap_mine} < total_mat {total_mat}: "
              f"model is infeasible by construction.")
        ok = False

    cap_proc = sum(P_max.values())
    if cap_proc < total_ore:
        print(f"  [WARN] processing capacity {cap_proc} < total_ore {total_ore}: "
              f"infeasible (all ore must be allocated somewhere).")
        ok = False

    for t in periods:
        if L_g[t] > global_avg_grade + 1e-9:
            print(f"  [WARN] L_g[{t}]={L_g[t]:.4f} > global_avg_grade={global_avg_grade:.4f}: "
                  f"grade constraint may be infeasible.")
            ok = False
            break

    coords   = data["coords"]
    ore_blocks_z0 = [n for n in blocks if coords[n][2] == 0 and Q_o[n] > 0]
    if ore_blocks_z0:
        qo_z0 = sum(Q_o[n] for n in ore_blocks_z0)
        grade_z0 = sum(g[n] * Q_o[n] for n in ore_blocks_z0) / qo_z0
        if grade_z0 < L_g[1] - 1e-9:
            print(f"  [WARN] surface layer (iz=0) avg grade {grade_z0:.4f} < L_g={L_g[1]:.4f}: "
                  f"grade constraint may be tight in early periods.")

    if ok:
        ore_blocks = [n for n in blocks if Q_o[n] > 0]
        ore_pct    = 100 * len(ore_blocks) / len(blocks)


def build_and_solve(data, time_limit=None, output_flag=None, callback=None):
    blocks     = data["blocks"]
    periods    = data["periods"]
    proc_types = data["proc_types"]
    Pred       = data["Pred"]
    Q_o        = data["Q_o"]
    Q_w        = data["Q_w"]
    g          = data["g"]
    L_g        = data["L_g"]
    V          = data["V"]
    P_max      = data["P_max"]
    M_max      = data["M_max"]
    target_d   = data["target_d"]

    model = gp.Model("CLTPSP")
    if time_limit is not None:
        model.Params.TimeLimit = time_limit
    if output_flag is not None:
        model.Params.OutputFlag = output_flag

    b = model.addVars(blocks, periods, proc_types, vtype=GRB.BINARY, name="b")

    model.setObjective(
        gp.quicksum(V[n, t, d] * b[n, t, d]
                    for n in blocks for t in periods for d in proc_types),
        GRB.MAXIMIZE,
    )

    grade_lb = {}
    for t in periods:
        grade_lb[t] = model.addConstr(
            gp.quicksum(
                (g[n] - L_g[t]) * Q_o[n] * b[n, t, target_d]
                for n in blocks
            ) >= 0,
            name=f"c2_t{t}",
        )

    proc_cap = {}
    for t in periods:
        proc_cap[t] = model.addConstr(
            gp.quicksum(Q_o[n] * b[n, t, target_d] for n in blocks) <= P_max[t],
            name=f"c3_t{t}",
        )

    mine_cap = {}
    for t in periods:
        mine_cap[t] = model.addConstr(
            gp.quicksum((Q_o[n] + Q_w[n]) * b[n, t, d]
                        for n in blocks for d in proc_types) <= M_max[t],
            name=f"c4_t{t}",
        )

    assign = {}
    for n in blocks:
        assign[n] = model.addConstr(
            gp.quicksum(b[n, t, d] for t in periods for d in proc_types) == 1,
            name=f"c5_n{n}",
        )

    slope = {}
    for l in blocks:
        preds = Pred[l]
        if not preds:
            continue
        Y = len(preds)
        for t in periods:
            for d in proc_types:
                slope[l, t, d] = model.addConstr(
                    Y * b[l, t, d]
                    - gp.quicksum(
                        b[y, r, d_]
                        for y in preds
                        for r in range(1, t + 1)
                        for d_ in proc_types
                    )
                    <= 0,
                    name=f"c6_l{l}_t{t}_d{d}",
                )

    model.optimize(callback)

    groups = {
        "lr_relax_target": {
            "grade_lb":            grade_lb,
            "processing_capacity": proc_cap,
            "mining_capacity":     mine_cap,
        },
        "kept_constraints": {
            "reserve":    assign,
            "precedence": slope,
        },
    }

    return model, {"b": b}, groups
