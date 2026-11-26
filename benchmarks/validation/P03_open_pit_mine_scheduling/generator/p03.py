import random
import math
from collections import deque
import gurobipy as gp
from gurobipy import GRB


def generate_instance_p03(
    seed=0,
    nx=5,
    ny=5,
    nz=6,
    T=12,
    n_clusters=4,
    cluster_radius=None,
    ore_ratio=0.40,
    capacity_slack=1.5,
    grade_tightness=0.85,
    uncertainty=True,
):
    random.seed(seed)

    N = nx * ny * nz
    blocks = list(range(1, N + 1))
    periods = list(range(1, T + 1))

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
        return math.exp(-((bx - cx) ** 2 + (by - cy) ** 2 + (bz - cz) ** 2) / (2 * sigma2))

    max_w = {n: max(gw(*coords[n], *c) for c in centers) for n in blocks}

    sorted_blocks = sorted(blocks, key=lambda n: max_w[n], reverse=True)
    ore_target = int(round(ore_ratio * N))
    fringe_end = ore_target + max(1, ore_target // 4)
    core_ore = set(sorted_blocks[:ore_target])
    fringe = set(sorted_blocks[ore_target:fringe_end])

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
        ws = [gw(bx, by, bz, *c) for c in centers]
        total = sum(ws) or 1.0
        base = sum((ws[c] / total) * cluster_grades[c] for c in range(n_clusters))
        noise = random.gauss(0, 0.08)
        g[n] = max(0.3, round(base + noise, 3))

    Q_o = {}
    Q_w = {}
    for n in blocks:
        if is_ore[n]:
            Q_o[n] = random.randint(10, 30)
            Q_w[n] = random.randint(0, 8)
        else:
            Q_o[n] = 0
            Q_w[n] = random.randint(10, 30)

    nbrs = {}
    for n in blocks:
        ix, iy, iz = coords[n]
        nbrs[n] = [
            coord_to_block[nb]
            for nb in [
                (ix + dx, iy + dy, iz + dz)
                for dx, dy, dz in ((1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1))
            ]
            if nb in coord_to_block
        ]

    dist_to_waste = {n: math.inf for n in blocks}
    queue = deque()
    for n in blocks:
        if not is_ore[n]:
            dist_to_waste[n] = 0
            queue.append(n)
    while queue:
        cur = queue.popleft()
        for nb in nbrs[cur]:
            if dist_to_waste[nb] == math.inf:
                dist_to_waste[nb] = dist_to_waste[cur] + 1
                queue.append(nb)

    decay_scale = 2.0
    PI = {}
    for n in blocks:
        if is_ore[n]:
            d = dist_to_waste[n]
            PI[n] = round(1.0 - 0.30 * math.exp(-d / decay_scale), 3)
        else:
            PI[n] = 1.0

    total_ore = sum(Q_o.values())
    total_mat = sum(Q_o[n] + Q_w[n] for n in blocks)

    global_avg_grade = (
        sum(g[n] * Q_o[n] for n in blocks) / total_ore if total_ore > 0 else 1.0
    )

    G_min = {t: round(grade_tightness * global_avg_grade, 4) for t in periods}
    G_max = {t: round(1.20 * global_avg_grade, 4) for t in periods}

    P_max = {t: int(math.ceil(total_ore / T * capacity_slack)) for t in periods}
    M_max = {t: int(math.ceil(total_mat / T * capacity_slack)) for t in periods}

    discount_rate = 0.10
    price = 120.0
    mining_cost = 20.0
    processing_cost = 15.0

    NV = {}
    for n in blocks:
        material = Q_o[n] + Q_w[n]
        base_value = (
            price * g[n] * Q_o[n]
            - mining_cost * material
            - processing_cost * Q_o[n]
        )
        if uncertainty:
            base_value *= PI[n]
        for t in periods:
            discount = 1.0 / (1.0 + discount_rate) ** (t - 1)
            NV[n, t] = round(base_value * discount, 2)

    return {
        "blocks": blocks,
        "periods": periods,
        "coords": coords,
        "Pred": Pred,
        "is_ore": is_ore,
        "Q_o": Q_o,
        "Q_w": Q_w,
        "g": g,
        "PI": PI,
        "G_min": G_min,
        "G_max": G_max,
        "P_max": P_max,
        "M_max": M_max,
        "NV": NV,
    }


TIGHTNESS_LEVELS = {"low": 0.75, "medium": 0.85, "high": 0.95}


def to_arrays(data: dict) -> dict:
    import numpy as np

    blocks  = data["blocks"]
    periods = data["periods"]
    N, T    = len(blocks), len(periods)

    coords_arr  = np.array([list(data["coords"][n]) for n in blocks], dtype=np.int32)
    is_ore_arr  = np.array([data["is_ore"][n]        for n in blocks], dtype=bool)
    Q_o_arr     = np.array([data["Q_o"][n]           for n in blocks], dtype=np.float64)
    Q_w_arr     = np.array([data["Q_w"][n]           for n in blocks], dtype=np.float64)
    g_arr       = np.array([data["g"][n]             for n in blocks], dtype=np.float64)
    PI_arr      = np.array([data["PI"][n]            for n in blocks], dtype=np.float64)

    G_min_arr   = np.array([data["G_min"][t] for t in periods], dtype=np.float64)
    G_max_arr   = np.array([data["G_max"][t] for t in periods], dtype=np.float64)
    P_max_arr   = np.array([data["P_max"][t] for t in periods], dtype=np.float64)
    M_max_arr   = np.array([data["M_max"][t] for t in periods], dtype=np.float64)

    NV_arr = np.array(
        [[data["NV"][n, t] for t in periods] for n in blocks], dtype=np.float64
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
        "nx":         np.int32(data["coords"][blocks[0]][0] * 0 + max(data["coords"][n][0] for n in blocks) + 1),
        "ny":         np.int32(max(data["coords"][n][1] for n in blocks) + 1),
        "nz":         np.int32(max(data["coords"][n][2] for n in blocks) + 1),
        "coords":     coords_arr,
        "is_ore":     is_ore_arr,
        "Q_o":        Q_o_arr,
        "Q_w":        Q_w_arr,
        "g":          g_arr,
        "PI":         PI_arr,
        "G_min":      G_min_arr,
        "G_max":      G_max_arr,
        "P_max":      P_max_arr,
        "M_max":      M_max_arr,
        "NV":         NV_arr,
        "pred_edges": pred_edges_arr,
    }


def build_and_solve_p03(data, time_limit=180.0, output_flag=0, callback=None):
    blocks = data["blocks"]
    periods = data["periods"]
    Pred = data["Pred"]

    Q_o = data["Q_o"]
    Q_w = data["Q_w"]
    g = data["g"]

    G_min = data["G_min"]
    G_max = data["G_max"]
    P_max = data["P_max"]
    M_max = data["M_max"]
    NV = data["NV"]

    model = gp.Model("LTPSP_P03")
    model.Params.TimeLimit = time_limit
    model.Params.OutputFlag = output_flag

    x = model.addVars(blocks, periods, vtype=GRB.BINARY, name="x")

    model.setObjective(
        gp.quicksum(NV[n, t] * x[n, t] for n in blocks for t in periods),
        GRB.MAXIMIZE,
    )

    grade_ub = {}
    for t in periods:
        grade_ub[t] = model.addConstr(
            gp.quicksum((g[n] - G_max[t]) * Q_o[n] * x[n, t] for n in blocks) <= 0,
            name=f"grade_ub_t{t}",
        )

    grade_lb = {}
    for t in periods:
        grade_lb[t] = model.addConstr(
            gp.quicksum((g[n] - G_min[t]) * Q_o[n] * x[n, t] for n in blocks) >= 0,
            name=f"grade_lb_t{t}",
        )

    reserve = {}
    for n in blocks:
        reserve[n] = model.addConstr(
            gp.quicksum(x[n, t] for t in periods) <= 1,
            name=f"reserve_n{n}",
        )

    proc_cap = {}
    for t in periods:
        proc_cap[t] = model.addConstr(
            gp.quicksum(Q_o[n] * x[n, t] for n in blocks) <= P_max[t],
            name=f"proc_cap_t{t}",
        )

    mine_cap = {}
    for t in periods:
        mine_cap[t] = model.addConstr(
            gp.quicksum((Q_o[n] + Q_w[n]) * x[n, t] for n in blocks) <= M_max[t],
            name=f"mine_cap_t{t}",
        )

    slope = {}
    for l in blocks:
        preds = Pred[l]
        if not preds:
            continue
        Y = len(preds)
        for t in periods:
            slope[l, t] = model.addConstr(
                Y * x[l, t]
                - gp.quicksum(x[y, r] for y in preds for r in range(1, t + 1))
                <= 0,
                name=f"slope_l{l}_t{t}",
            )

    model.optimize(callback)

    groups = {
        "lr_relax_target": {
            "lower_grade": grade_lb,
            "processing_capacity": proc_cap,
            "mining_capacity": mine_cap,
        },
        "kept_constraints": {
            "upper_grade": grade_ub,
            "reserve": reserve,
            "precedence": slope,
        },
    }

    return model, {"x": x}, groups
